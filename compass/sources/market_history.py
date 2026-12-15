"""全市场历史横截面回补：逐股日K → 按日聚合宽度/集中度/成交额。

为什么需要它：宽度（涨跌家数）与集中度（成交额前 5% 占比）依赖个股横截面，
公开源没有现成的历史聚合值；逐股日K 是唯一可回补的通道。

三条边界：
1. **只落聚合，不落个股明细**：5222 只 × 2500 日 ≈ 1300 万点，落明细会让
   observations 膨胀两个数量级，而赔率体系只用每日聚合值；
2. **成交额是近似**：腾讯日K 只有成交量（手），用 volume×100×收盘价 估算成交额，
   仅用于「前 5% 占比」排序；宽度只用涨跌幅，不受影响；
3. **存在幸存者偏差**：代码表是当前存续股票，历史退市股不在内。回补值用于历史
   区间的位置参考，不能与逐日积累值视为同一精度，报告与 meta 会写明。

通道：腾讯日K（每页 640 根，end 参数向前翻页）。东方财富历史接口在本机易被
限流（push2 系列），因此只作为说明保留，不作为默认通道。
"""
from __future__ import annotations

import json
import os
import pickle
import threading
import time
from array import array
from datetime import datetime

import numpy as np
import pandas as pd

from compass.logging import log
from compass.paths import DATA, UA
from compass.sources.http import parallel_map, session, tls_verify
from compass.storage.repositories import Store

KLINE_URL = "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get"
# 新浪 JSONP 日线：单请求最多 1023 根（约 4 年），连接复用后约 0.1s/只，无反爬挑战。
SINA_KLINE_URL = "https://quotes.sina.cn/cn/api/jsonp_v2.php/=/CN_MarketDataService.getKLineData"
SINA_MAX_LEN = 1023
# 新浪全历史 klc_kl.js：JS 混淆，需 py_mini_racer 解密；一次返回 2001 年至今，
# 含前收与成交额，是最完整的历史通道（约 1.3s/只）。
SINA_FULL_URL = "https://finance.sina.com.cn/realstock/company/{}/hisdata_klc2/klc_kl.js"
PAGE_SIZE = 640
TOP_SHARE = 0.05

# 多源轮换：按「覆盖年限 + 当前健康度」选源；某源连续失败 3 次冷却 5 分钟，
# 避免限流时每个请求都先撞一次墙。
COOLDOWN_SECONDS = 300
MAX_CONSECUTIVE_FAILS = 3
_SOURCE_LOCK = threading.Lock()
_SOURCE_FAILS: dict[str, int] = {}
_SOURCE_COOLDOWN: dict[str, float] = {}
_JS_LOCAL = threading.local()

# 断点续跑：每批 500 只落一次中间聚合（含已完成代码），中断后最多重抓最后一批。
CHECKPOINT_DIR = DATA / "cache"
BACKFILL_BATCH = 500


def _checkpoint_path(years: int):
    return CHECKPOINT_DIR / f"snapshot_backfill_{years}y.pkl"


def _load_checkpoint(years: int) -> dict:
    path = _checkpoint_path(years)
    if not path.exists():
        return {"done": set(), "acc": {}}
    try:
        with path.open("rb") as handle:
            state = pickle.load(handle)
        return {"done": set(state.get("done", [])), "acc": state.get("acc", {})}
    except Exception:  # noqa: BLE001
        log(f"[回补] 断点文件损坏，忽略并重跑：{path.name}")
        return {"done": set(), "acc": {}}


def _save_checkpoint(years: int, done: set[str], acc: dict) -> None:
    path = _checkpoint_path(years)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as handle:
        pickle.dump({"done": sorted(done), "acc": acc}, handle)
    os.replace(temp, path)


def _clear_checkpoint(years: int) -> None:
    _checkpoint_path(years).unlink(missing_ok=True)


def _source_ready(name: str) -> bool:
    with _SOURCE_LOCK:
        until = _SOURCE_COOLDOWN.get(name, 0.0)
    return time.time() >= until


def _note_source(name: str, ok: bool) -> None:
    with _SOURCE_LOCK:
        if ok:
            _SOURCE_FAILS[name] = 0
            _SOURCE_COOLDOWN.pop(name, None)
            return
        fails = _SOURCE_FAILS.get(name, 0) + 1
        _SOURCE_FAILS[name] = fails
        if fails >= MAX_CONSECUTIVE_FAILS:
            _SOURCE_COOLDOWN[name] = time.time() + COOLDOWN_SECONDS


def _js_ctx():
    """线程内复用 MiniRacer：eval 解密函数一次，后续只 call。"""
    ctx = getattr(_JS_LOCAL, "ctx", None)
    if ctx is None:
        import py_mini_racer
        from akshare.stock.cons import hk_js_decode

        ctx = py_mini_racer.MiniRacer()
        ctx.eval(hk_js_decode)
        _JS_LOCAL.ctx = ctx
    return ctx


def _source_chain(years: int) -> tuple[str, ...]:
    """按需要覆盖的年数排序：超过 4 年必须走全历史通道。"""
    if years > 4:
        return ("sina_full", "eastmoney", "tencent", "sina_jsonp")
    return ("sina_jsonp", "sina_full", "eastmoney", "tencent")
HISTORY_DATASET = "market_snapshot_history"

# 回补与实时快照分表存放：实时快照是「当日全市场」，回补是「当前存续股票」，
# 两者精度不同；研究层按「实时优先、回补补空」合并，绝不互相覆盖。
HISTORY_FIELDS = [
    "up_count",
    "down_count",
    "flat_count",
    "breadth_pct",
    "amount_total",
    "concentration",
    "change_median",
]
# 不复权价在除权日会跳空，|涨跌幅| 超过该阈值视为除权/异常，剔除当日样本。
MAX_ABS_CHANGE = 0.25


def _market(code: str) -> str:
    if code.startswith("6"):
        return f"sh{code}"
    if code.startswith(("0", "3")):
        return f"sz{code}"
    if code.startswith(("4", "8", "9")):
        return f"bj{code}"
    return f"sz{code}"


def fetch_kline_sina_jsonp(code: str, start: pd.Timestamp, years: int) -> list[list[str]]:
    """新浪 JSONP 日线（只覆盖最近 1023 根，约 4 年）。

    统一 8 列：[date, prevclose, open, close, high, low, volume(手), amount(元)]；
    JSONP 没有前收与成交额，对应位置留空，由累加器回退到上一行收盘与量×价估算。
    """
    key = _market(code)
    resp = session().get(
        SINA_KLINE_URL,
        params={"symbol": key, "scale": "240", "ma": "no", "datalen": str(SINA_MAX_LEN)},
        headers={"User-Agent": UA, "Referer": "https://finance.sina.com.cn/"},
        timeout=15,
        verify=tls_verify(SINA_KLINE_URL),
    )
    text = resp.text
    left = text.find("=(")
    right = text.rfind(")")
    if left < 0 or right < 0:
        raise RuntimeError(f"[新浪] {code} 返回格式异常")
    payload = json.loads(text[left + 2 : right].strip())
    rows: list[list[str]] = []
    for item in payload:
        try:
            volume_shares = float(item["volume"])
        except (KeyError, TypeError, ValueError):
            continue
        rows.append(
            [
                str(item["day"]),
                "",
                str(item.get("open", "")),
                str(item.get("close", "")),
                str(item.get("high", "")),
                str(item.get("low", "")),
                str(volume_shares / 100.0),
                "",
            ]
        )
    if not rows:
        raise RuntimeError(f"[新浪] {code} 无数据")
    return rows


def fetch_kline_sina_full(code: str, start: pd.Timestamp, years: int) -> list[list[str]]:
    """新浪全历史（2001 年至今）：含交易所前收与精确成交额。

    前收让除权日的涨跌幅仍然正确（不复权价直接用 close/prevclose），
    成交额让集中度不必用量×价估算。
    """
    key = _market(code)
    url = SINA_FULL_URL.format(key)
    resp = session().get(
        url,
        headers={"User-Agent": UA, "Referer": "https://finance.sina.com.cn/"},
        timeout=20,
        verify=tls_verify(url),
    )
    if resp.status_code != 200 or "=" not in resp.text:
        raise RuntimeError(f"[新浪全历史] {code} HTTP {resp.status_code}")
    body = resp.text.split("=")[1].split(";")[0].replace('"', "")
    if not body:
        raise RuntimeError(f"[新浪全历史] {code} 空数据")
    items = _js_ctx().call("d", body)
    rows: list[list[str]] = []
    for item in items:
        date = str(item.get("date", ""))[:10]
        if len(date) != 10:
            continue
        volume = float(item.get("volume") or 0)
        amount = item.get("amount")
        rows.append(
            [
                date,
                str(item.get("prevclose", "")),
                str(item.get("open", "")),
                str(item.get("close", "")),
                str(item.get("high", "")),
                str(item.get("low", "")),
                str(volume / 100.0),
                "" if amount is None else str(amount),
            ]
        )
    if not rows:
        raise RuntimeError(f"[新浪全历史] {code} 无有效行")
    return rows


def fetch_kline_eastmoney(code: str, start: pd.Timestamp, years: int) -> list[list[str]]:
    """东方财富历史日线（push2his）：一次全历史，含成交额。

    该域名与实时 push2 不同，但仍可能被限流；由轮换器负责冷却与切换。
    """
    import akshare as ak

    end = pd.Timestamp.today().strftime("%Y%m%d")
    frame = ak.stock_zh_a_hist_em(
        symbol=code,
        period="daily",
        start_date=start.strftime("%Y%m%d"),
        end_date=end,
        adjust="",
    )
    if frame is None or frame.empty:
        raise RuntimeError(f"[东财] {code} 无数据")
    rows: list[list[str]] = []
    for _, item in frame.iterrows():
        close = float(item["收盘"])
        change = float(item.get("涨跌额") or 0)
        rows.append(
            [
                str(item["日期"]),
                str(close - change),
                str(item["开盘"]),
                str(close),
                str(item["最高"]),
                str(item["最低"]),
                str(item["成交量"]),
                str(item["成交额"]),
            ]
        )
    return rows


def fetch_kline_tencent(code: str, start: pd.Timestamp, years: int) -> list[list[str]]:
    """腾讯日K（每页 640 根，向前翻页）：无前收与成交额，作为最后备通道。"""
    key = _market(code)
    collected: list[list[str]] = []
    end = ""
    for _ in range(max(2, int(years * 12 / 30) + 2)):
        param = f"{key},day,,{end},{PAGE_SIZE},"
        resp = session().get(
            KLINE_URL,
            params={"param": param},
            headers={"User-Agent": UA},
            timeout=15,
            verify=tls_verify(KLINE_URL),
        )
        payload = resp.json() or {}
        block = (payload.get("data") or {}).get(key) or {}
        page = block.get("day") or block.get("qfqday") or []
        if not page:
            break
        collected = page + collected
        earliest = pd.Timestamp(page[0][0])
        if earliest <= start:
            break
        end = page[0][0]
    unique = {row[0]: row for row in collected}
    rows = [
        [r[0], "", r[1], r[2], r[3], r[4], r[5], ""] for _, r in sorted(unique.items())
    ]
    if not rows:
        raise RuntimeError(f"[腾讯] {code} 无数据")
    return rows


FETCHERS = {
    "sina_full": fetch_kline_sina_full,
    "sina_jsonp": fetch_kline_sina_jsonp,
    "eastmoney": fetch_kline_eastmoney,
    "tencent": fetch_kline_tencent,
}


def fetch_any(
    code: str, start: pd.Timestamp, years: int, counter: dict[str, int] | None = None
) -> tuple[str, list[list[str]]]:
    """按覆盖年限与健康度轮换数据源：失败自动换下一个，连续失败 3 次冷却 5 分钟。"""
    errors: list[str] = []
    for name in _source_chain(years):
        if not _source_ready(name):
            errors.append(f"{name}: cooldown")
            continue
        try:
            rows = FETCHERS[name](code, start, years)
            _note_source(name, True)
            if counter is not None:
                with _SOURCE_LOCK:
                    counter[name] = counter.get(name, 0) + 1
            return name, rows
        except Exception as exc:  # noqa: BLE001
            _note_source(name, False)
            errors.append(f"{name}: {type(exc).__name__}")
    raise RuntimeError("全部源失败 -> " + "; ".join(errors))


def _accumulate(acc: dict[str, dict], code: str, rows: list[list[str]], start: pd.Timestamp) -> int:
    """把单只股票的日K累加进按日聚合器；返回计入的样本数。"""
    used = 0
    last_close: float | None = None
    start_text = start.strftime("%Y-%m-%d")  # 字符串比较比逐行构造 Timestamp 快一个量级
    for row in rows:
        try:
            date = str(row[0])
            close = float(row[3])
            volume = float(row[6])
            prev_raw = row[1] if len(row) > 1 else ""
            amount_raw = row[7] if len(row) > 7 else ""
            prev = float(prev_raw) if prev_raw not in ("", None) else None
            amount = float(amount_raw) if amount_raw not in ("", None) else None
        except (ValueError, IndexError):
            last_close = None
            continue
        base = prev if (prev is not None and prev > 0) else (last_close if last_close and last_close > 0 else None)
        if base is not None and close > 0:
            change = close / base - 1.0
            if abs(change) <= MAX_ABS_CHANGE and date >= start_text:
                bucket = acc.setdefault(
                    date,
                    {"up": 0, "down": 0, "flat": 0, "amounts": array("f"), "changes": array("f")},
                )
                if change > 0:
                    bucket["up"] += 1
                elif change < 0:
                    bucket["down"] += 1
                else:
                    bucket["flat"] += 1
                # 有精确成交额就用它；否则回退到「成交量(手) × 100 × 收盘价」
                amount_yi = amount / 1e8 if amount and amount > 0 else volume * 100.0 * close / 1e8
                bucket["amounts"].append(amount_yi)
                bucket["changes"].append(change * 100.0)
                used += 1
        last_close = close
    return used


def aggregate_days(acc: dict[str, dict]) -> pd.DataFrame:
    """按日聚合器 → 与 market_snapshot 同名同口径的字段。"""
    rows: list[dict[str, object]] = []
    for date in sorted(acc):
        bucket = acc[date]
        valid = bucket["up"] + bucket["down"]
        if valid == 0:
            continue
        amounts = np.array(bucket["amounts"], dtype=np.float32)
        changes = np.array(bucket["changes"], dtype=np.float32)
        concentration = float("nan")
        if amounts.size:
            ordered = np.sort(amounts)[::-1]
            top_n = max(1, int(ordered.size * TOP_SHARE))
            concentration = float(ordered[:top_n].sum() / ordered.sum()) if ordered.sum() > 0 else float("nan")
        rows.append(
            {
                "date": pd.Timestamp(date),
                "up_count": float(bucket["up"]),
                "down_count": float(bucket["down"]),
                "flat_count": float(bucket["flat"]),
                "breadth_pct": bucket["up"] / valid,
                "amount_total": float(amounts.sum()),
                "concentration": concentration,
                "change_median": float(np.median(changes)) if changes.size else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def is_backfilled(store: Store) -> bool:
    """历史回补是否已存在（区分「首次回补」与「补缺日」两种模式）。"""
    frame = store.market.load_frame(HISTORY_DATASET)
    return not frame.empty


def recent_missing_days(store: Store, lookback: int = 10) -> list[pd.Timestamp]:
    """最近 N 个交易日中，实时快照与历史回补都没覆盖的日期。

    回补本身不支持「只抓某几天」——逐股历史必须整段取回，但聚合结果可以只写
    缺失日，避免每天缺一天就把四年历史全部重写。
    """
    live = store.market.load_frame("market_snapshot")
    history = store.market.load_frame(HISTORY_DATASET)
    covered = {pd.Timestamp(item) for item in live.index} | {
        pd.Timestamp(item) for item in history.index
    }
    equity = store.market.load_frame("cs_index_long", ref="000985")
    if equity.empty:
        return []
    calendar = pd.DatetimeIndex(pd.to_datetime(equity.index)).sort_values().unique()[-lookback:]
    return [pd.Timestamp(day) for day in calendar if pd.Timestamp(day) not in covered]


def needs_backfill(store: Store, lookback: int = 10) -> bool:
    """是否需要回补：最近交易日存在既无实时快照也无回补的日期。"""
    return bool(recent_missing_days(store, lookback))


def backfill(
    store: Store,
    *,
    years: int = 1,
    workers: int = 6,
    limit: int | None = None,
    rate: float = 8.0,
    only_dates: list[str] | None = None,
) -> dict[str, object]:
    """回补近 N 年全市场横截面聚合，写入 market_snapshot_history（幂等，可重复执行）。

    `only_dates` 给出时只写这些日期（用于「补缺日」）：逐股请求仍是整段拉取
    （接口限制），但不会重写已有历史。
    """
    codes = [str(item) for item in store.market.load_stock_industry().get("stock", [])]
    if not codes:
        raise RuntimeError("[回补] stock_industry 为空，先刷新行业映射")
    if limit:
        codes = codes[:limit]
    start = pd.Timestamp.today().normalize() - pd.Timedelta(days=365 * years)
    log(f"[回补] 股票 {len(codes)} 只，起点 {start.date()}，并发 {workers}，链 {_source_chain(years)}")

    counter: dict[str, int] = {}

    def handle(code: str) -> tuple[str, list[list[str]]]:
        _, rows = fetch_any(code, start, years, counter)
        return code, rows

    # 全量回补启用断点：每 500 只落一次中间聚合，中断后从上次批次继续；
    # 补缺日（only_dates）通常很快，不写断点，避免与全量状态混用。
    resume = only_dates is None
    state = _load_checkpoint(years) if resume else {"done": set(), "acc": {}}
    done: set[str] = state["done"]
    acc: dict[str, dict] = state["acc"]
    pending = [code for code in codes if code not in done]
    if resume and done:
        log(f"[回补] 断点续跑：已完成 {len(done)} 只，本次剩余 {len(pending)} 只")

    samples = 0
    errors: dict[str, str] = {}
    for offset in range(0, len(pending), BACKFILL_BATCH):
        batch = pending[offset : offset + BACKFILL_BATCH]
        results, batch_errors = parallel_map(batch, handle, workers=workers, rate=rate)
        errors.update(batch_errors)
        for code, rows in results:
            samples += _accumulate(acc, code, rows, start)
            done.add(code)
        if resume:
            _save_checkpoint(years, done, acc)
        log(f"[回补] 进度 {min(offset + BACKFILL_BATCH, len(pending))}/{len(pending)}")
    if not acc:
        raise RuntimeError(f"[回补] 未取得任何有效日K：{list(errors.items())[:3]}")

    frame = aggregate_days(acc)
    if only_dates:
        keep = {pd.Timestamp(day) for day in only_dates}
        frame = frame[frame["date"].isin(keep)]
    if frame.empty:
        raise RuntimeError("[回补] 聚合结果为空")
    store.market.register_dataset(
        HISTORY_DATASET,
        "全市场横截面聚合（历史回补）",
        "input",
        provider="新浪/东财/腾讯（多源轮换）",
        frequency="daily",
        notes="基于当前存续股票的逐股日K聚合；存在幸存者偏差；成交额优先用数据源精确值",
    )
    count = store.market.upsert_series(
        HISTORY_DATASET,
        "",
        frame,
        HISTORY_FIELDS,
        name="全市场快照（历史回补）",
        meta={
            "backfilled_years": years,
            "codes": len(codes),
            "survivorship_bias": True,
            "amount_is_estimate": "按源而定：有成交额则精确，否则量×价",
            "sources": counter,
            "top_share": TOP_SHARE,
        },
    )
    store.market.log_fetch(
        HISTORY_DATASET,
        "",
        "ok",
        f"历史回补 years={years} codes={len(codes)} rows={count} samples={samples} sources={counter}",
    )
    if resume:
        _clear_checkpoint(years)
    log(
        f"[回补] 完成：{count} 行（{frame['date'].min().date()} ~ {frame['date'].max().date()}），"
        f"失败 {len(errors)} 只，源分布 {counter}"
    )
    return {
        "rows": count,
        "days": int(len(frame)),
        "first": str(frame["date"].min().date()),
        "last": str(frame["date"].max().date()),
        "codes": len(codes),
        "resumed_skipped": len(codes) - len(pending),
        "failed": len(errors),
        "samples": samples,
        "sources": counter,
        "cover_note": "新浪日线单次最多 1023 根（约 4 年）；请求更早年份请以实际首日为准",
        "errors": dict(list(errors.items())[:10]),
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
