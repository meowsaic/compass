"""主动权益基金季度股票仓位：基金池按份额归并，F10 仓位页解析后落库。

口径说明（必须与前端一致，否则会误读数字）：
- 基金池取东财基金类型中的普通股票型、偏股混合、灵活配置；指数型被单列，
  因此不含指数基金/ETF 联接（后者股票占净比会把所持 ETF 计入基金投资而失真）。
- 同一基金 A/C/E 等份额的仓位页返回的是整只基金合并口径的同一组数字，
  必须按名称归并只取一次，否则同一份资产会被重复计入。
- 报告期为季报/半年报/年报的期末日，频率季度，披露滞后约 1 个月。
"""
from __future__ import annotations

import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

import pandas as pd
import requests

from compass.domain.types import ConfigView
from compass.logging import log
from compass.sources.http import http_get, log_tls_failure, page_headers, tls_verify
from compass.sources.http import session as _session
from compass.sources.http import throttle as _throttle
from compass.storage.repositories import Store

POSITION_URL = "https://fundf10.eastmoney.com/zcpz_{code}.html"
DATASET = "fund_positions"
FIELDS = ["stock_pct", "bond_pct", "cash_pct", "nav_yi"]
CHUNK = 200
FAIL_RATIO_LIMIT = 0.2
DEFAULT_RATE = 5.0
# 东财 F10 单个请求被限流时返回空页/514；单只基金先做几次退避重试，
# 再对尾部失败批次整体冷却降速重试（见 refresh）。
FETCH_ATTEMPTS = 3
RETRY_SLEEP = 1.5
RETRY_ROUND_MIN_BATCH = 10
RETRY_ROUND_MIN_FAILED = 5
RETRY_ROUNDS = 2
RETRY_COOLDOWN = 6.0
# 只回补最近若干季末的“中间期缺失”，避免把十几年历史里的正常空档全部重抓。
GAP_CHECK_PERIODS = 4

_TR_ROW = re.compile(r"<tr[^>]*>(.*?)</tr>", re.S)
_TD = re.compile(r"<td[^>]*>(.*?)</td>", re.S)
_TAG = re.compile(r"<[^>]+>")
_PERIOD = re.compile(r"\d{4}-\d{2}-\d{2}")
# 份额类别后缀：中文/右括号后紧跟 1-2 个字母（A/C/E/I 等）；ETF、LOF、QDII 等
# 三字母以上缩写不会被剥掉，避免把产品名本身当成份额标记。
_SHARE_SUFFIX = re.compile(r"(?<=[\u4e00-\u9fa5)）])[A-Z]{1,2}$")
_CLASS_PAREN = re.compile(r"[（(](?:后端|前端|美元现汇|美元现钞|美元|人民币)[)）]$")


def _cfg(config: ConfigView) -> dict[str, Any]:
    return ((config.flows.get("fund_position")) or {})


def share_base(name: str) -> str:
    """份额归并键：去掉末尾份额类别与币种/收费方式后缀。"""
    s = str(name).strip()
    s = _CLASS_PAREN.sub("", s)
    s = _SHARE_SUFFIX.sub("", s)
    return s.strip()


def _num(text: str) -> float | None:
    s = str(text).replace("%", "").replace(",", "").strip()
    if s in ("", "-", "--", "---"):
        return None
    try:
        return float(s)
    except ValueError:
        return None


def parse_position_table(html: str) -> pd.DataFrame:
    """解析仓位页表格：报告期 / 股票占净比 / 债券占净比 / 现金占净比 / 净资产（亿元）。"""
    out: list[dict[str, Any]] = []
    for tr in _TR_ROW.findall(html or ""):
        cells = [_TAG.sub("", c).strip() for c in _TD.findall(tr)]
        if len(cells) < 5:
            continue
        period = cells[0][:10]
        if not _PERIOD.fullmatch(period):
            continue
        out.append(
            {
                "date": pd.Timestamp(period),
                "stock_pct": _num(cells[1]),
                "bond_pct": _num(cells[2]),
                "cash_pct": _num(cells[3]),
                "nav_yi": _num(cells[4]),
            }
        )
    return pd.DataFrame(out, columns=["date", *FIELDS])


def _fetch_one(code: str, history: int | None, *, rate: float = DEFAULT_RATE) -> pd.DataFrame:
    """抓一只基金的仓位页；页面缺表头说明被限流或异常，退避重试后才回退直连。"""
    url = POSITION_URL.format(code=code)
    text = ""
    for attempt in range(FETCH_ATTEMPTS):
        _throttle(rate)
        try:
            r = _session().get(url, headers=page_headers(), timeout=20, verify=tls_verify(url))
        except requests.RequestException as exc:
            if isinstance(exc, requests.exceptions.SSLError):
                log_tls_failure(url, exc)
            r = None
        if r is not None and r.status_code == 200:
            r.encoding = r.apparent_encoding or "utf-8"
            text = r.text
            # “暂无数据!”是明确的终态，不该再当限流空页重试。
            if "报告期" in text or "tbnull" in text or "暂无数据" in text:
                break
        if attempt < FETCH_ATTEMPTS - 1:
            time.sleep(RETRY_SLEEP * (attempt + 1))
    frame = parse_position_table(text)
    no_data = "tbnull" in text or "暂无数据" in text
    if frame.empty and "报告期" not in text and not no_data:
        r = http_get(url, timeout=20, retries=2, headers=page_headers())
        r.encoding = r.apparent_encoding or "utf-8"
        text = r.text
        no_data = "tbnull" in text or "暂无数据" in text
        frame = parse_position_table(r.text)
    if frame.empty:
        # 页面明确“暂无数据!”说明该基金没有可披露的仓位（如部分后端份额），
        # 不能当成限流失败无限重试；用 attrs 交给 refresh 记为 skipped。
        if no_data:
            frame.attrs["no_data"] = True
        return frame
    frame = frame.sort_values("date").drop_duplicates("date", keep="last")
    if history:
        frame = frame.tail(int(history))
    return frame.reset_index(drop=True)


def fund_pool(config: ConfigView) -> pd.DataFrame:
    """当前主动权益基金池：按份额归并，返回 code/name/type/base 每个产品一行。"""
    import akshare as ak

    types = [str(t) for t in (_cfg(config).get("types") or [])]
    if not types:
        raise RuntimeError("[主动权益] 未配置基金类型，无法建立基金池")
    raw = ak.fund_name_em()
    if raw is None or raw.empty:
        raise RuntimeError("[主动权益] 基金列表抓取为空")
    pool = raw[raw["基金类型"].isin(types)].copy()
    if pool.empty:
        raise RuntimeError(f"[主动权益] 基金类型 {types} 未匹配到任何基金")
    pool["code"] = pool["基金代码"].astype(str).str.extract(r"(\d{6})", expand=False).fillna("")
    pool = pool[pool["code"] != ""]
    pool["name"] = pool["基金简称"].astype(str).str.strip()
    pool["type"] = pool["基金类型"].astype(str)
    pool["base"] = pool["name"].map(share_base)
    # 同一产品的份额代码可能多达 6 个，且仓位页数字完全相同；按代码升序保留一个
    # （通常是成立最早、历史最长的份额），其余份额只用于识别产品归属。
    pool = pool.sort_values("code").drop_duplicates("base", keep="first")
    return pool[["code", "name", "type", "base"]].reset_index(drop=True)


def _probe_latest(codes: list[str], *, rate: float = DEFAULT_RATE) -> str | None:
    """用大基金探测最新已披露报告期；全部失败返回 None（绝不猜测）。"""
    latest: str | None = None
    for code in codes:
        try:
            frame = _fetch_one(code, 1, rate=rate)
        except Exception:  # noqa: BLE001
            continue
        if frame.empty:
            continue
        value = str(pd.Timestamp(frame["date"].max()).date())
        if latest is None or value > latest:
            latest = value
    return latest


def _gap_codes(store: Store) -> set[str]:
    """最近若干季末中，有前后期数据但缺该期的基金代码。

    这类缺口不会被“基金最新日期”发现：例如某基金 06-30、12-31 都有数据，
    只有 09-30 缺失，它的最后日期仍是最新的。
    """
    periods = [
        str(d) for d in store.market.available_dates(DATASET)
        if str(d)[5:] in ("03-31", "06-30", "09-30", "12-31")
    ][-GAP_CHECK_PERIODS:]
    codes: set[str] = set()
    for period in periods:
        codes.update(store.market.refs_missing_period(DATASET, period))
    return codes


def refresh(store: Store, config: ConfigView, *, force: bool = False, full: bool = False) -> dict[str, Any]:
    """目录 -> 待抓清单 -> 限速并发抓取 -> 分块落库；进度可中断恢复。

    单次默认只抓 max_fetch 只（东财对高频访问会返回 514 或空页，全量必须分批），
    full=True 时不限数量（CLI 初始化或 --force 时使用）。
    """
    out: dict[str, Any] = {"counts": {}, "failed": {}}
    try:
        pool = fund_pool(config)
        store.market.upsert_fund_catalog(pool.to_dict("records"))
    except Exception as exc:  # noqa: BLE001
        out["failed"]["catalog"] = f"{type(exc).__name__}: {str(exc)[:160]}"
        log(f"[主动权益] 基金池失败：{type(exc).__name__} {str(exc)[:100]}")
        return out
    out["counts"]["catalog"] = len(pool)

    rate = float(_cfg(config).get("rate_limit", DEFAULT_RATE))
    stored_latest = store.market.latest_date(DATASET)
    probe_codes = [str(c) for c in (_cfg(config).get("probe_codes") or [])]
    probed = _probe_latest(probe_codes, rate=rate) if probe_codes else None
    # 出现新报告期时全量重抓；否则也以库内最新期为基准，把“最新期仍落后”的基金
    # 重新纳入待抓——不能只看数据集水位，否则单只基金掉队后永远补不上。
    new_period = bool(probed and (stored_latest is None or probed > stored_latest))
    target = probed if new_period else stored_latest
    todo = [str(c) for c in pool["code"]] if force else store.market.pending_codes(DATASET, target)
    target_day = str(target)[:10] if target else ""
    # 连续两次确认“页面暂无数据”的基金不再反复入队；新报告期或 force 时重新尝试。
    skip_confirmed = (
        set()
        if (force or new_period or not target_day)
        else store.market.confirmed_skipped_refs(DATASET, target_day, 1)
    )
    if skip_confirmed:
        todo = [c for c in todo if c not in skip_confirmed]
    # 单个报告期缺口：某只基金前后期都有数据但缺中间一期时，它的“最新日期”仍是新的，
    # 只比较最新期会一直掩盖这个洞；按报告期找出缺口并把对应基金重新入队。
    gap_codes = _gap_codes(store) - skip_confirmed
    if gap_codes:
        todo = sorted(gap_codes - set(todo)) + todo
    cap = None if full else max(1, int(_cfg(config).get("max_fetch", 600)))
    batch = todo if cap is None else todo[:cap]
    out["counts"].update(
        {
            "mode": "full" if new_period or force else "new",
            "stored_latest": stored_latest,
            "probed_latest": probed,
            "target_period": target,
            "pending": len(todo),
            "gap_codes": len(gap_codes),
            "target": len(batch),
            "remaining": len(todo) - len(batch),
        }
    )
    if not batch:
        log(f"[主动权益] 无新增待抓（库内最新 {stored_latest or '—'}，探测 {probed or '—'}）")
        return out

    history = int(_cfg(config).get("history_periods", 20))
    workers = int(_cfg(config).get("workers", 8))
    name_of = dict(zip(pool["code"], pool["name"], strict=False))
    type_of = dict(zip(pool["code"], pool["type"], strict=False))
    store.market.register_dataset(
        DATASET, "主动权益基金季度仓位", "input", provider="天天基金", frequency="quarterly",
        notes="股票/债券/现金占净比与净资产；同一基金多份额按名称归并，净资产为基金合并口径",
    )

    pending: dict[str, pd.DataFrame] = {}
    written = 0
    # 成功抓取本身不写日志（一次刷新数百只，会把 fetch_log 挤爆）；
    # 但曾经失败过的标的恢复后必须补一条 ok，否则健康度会永久停在失败。
    failed_before = store.market.latest_failed_refs(DATASET)
    ever_failed: set[str] = set()
    skipped_codes: list[str] = []

    def flush() -> None:
        nonlocal written
        for code, frame in pending.items():
            written += store.market.upsert_series(
                DATASET, code, frame, FIELDS,
                name=name_of.get(code, ""),
                meta={"type": type_of.get(code, ""), "units": "stock/bond/cash=%, nav=亿元"},
            )
        pending.clear()

    def run_batch(codes: list[str], batch_workers: int, batch_rate: float) -> list[str]:
        local_failed: list[str] = []
        with ThreadPoolExecutor(max_workers=max(1, batch_workers)) as executor:
            futures = {executor.submit(_fetch_one, code, history, rate=batch_rate): code for code in codes}
            for done, future in enumerate(as_completed(futures), 1):
                code = futures[future]
                try:
                    frame = future.result()
                except Exception:  # noqa: BLE001
                    local_failed.append(code)
                else:
                    if frame.empty:
                        if bool(frame.attrs.get("no_data")):
                            skipped_codes.append(code)
                        else:
                            local_failed.append(code)
                    else:
                        pending[code] = frame
                if len(pending) >= CHUNK:
                    flush()
                if done % 300 == 0:
                    log(f"[主动权益] 进度 {done}/{len(codes)}，失败 {len(local_failed)}")
        flush()
        return local_failed

    log(f"[主动权益] 待抓 {len(batch)} 只（总待抓 {len(todo)}），并发 {workers}，限速 {rate}/s")
    failed = run_batch(batch, workers, rate)
    ever_failed.update(failed)
    # 东财 F10 连续几百次请求后会对尾部整批返回空页；若直接留给下一轮，
    # 失败标的会按 last_at 排到队尾而被 max_fetch 持续截断。这里冷却后降速重试。
    for round_no in range(1, RETRY_ROUNDS + 1):
        if not failed or len(batch) < RETRY_ROUND_MIN_BATCH:
            break
        if len(failed) < RETRY_ROUND_MIN_FAILED and len(failed) / len(batch) < 0.2:
            break
        pause = RETRY_COOLDOWN * round_no
        log(f"[主动权益] {len(failed)} 只空页/失败，冷却 {pause:.0f}s 后第 {round_no} 轮重试")
        time.sleep(pause)
        failed = run_batch(
            failed,
            max(1, workers // (round_no + 1)),
            max(0.5, rate / (round_no + 1)),
        )
        ever_failed.update(failed)

    failed_set = set(failed)
    # 空页可能是限流或解析回归，也可能是确实没有仓位页；统一记为失败并留在待抓队列，
    # 绝不永久跳过。页面明确“暂无数据”的记 skipped，连续确认后不再重复抓取。
    for code in failed:
        store.market.log_fetch(DATASET, code, "failed", "empty-page")
    skipped_set = set(skipped_codes)
    for code in sorted(skipped_set):
        store.market.log_fetch(DATASET, code, "skipped", target_day or "no-data")
    for code in sorted((ever_failed | failed_before) - failed_set - skipped_set):
        if code in batch:
            store.market.log_fetch(DATASET, code, "ok", "recovered")

    latest = store.market.latest_date(DATASET)
    out["counts"].update(
        {
            "fetched": len(batch) - len(failed) - len(skipped_set),
            "rows": written,
            "failed_count": len(failed),
            "skipped_count": len(skipped_set),
            "failed_sample": failed[:10],
            "latest_period": latest,
        }
    )
    if batch and len(failed) / len(batch) > FAIL_RATIO_LIMIT:
        # 大面积失败（含空页）意味着数字不再是全量口径，必须让上层标记为不完整。
        out["failed"]["fetch"] = f"{len(failed)}/{len(batch)} 只抓取失败或空页，当前聚合不完整"
    # 仓位历史是判断“周期位置”的唯一依据（现在库内有 59 期、覆盖 2015 以来的完整周期），
    # 体积又很小，默认不清理；retain_periods>0 时才按最近若干期裁剪。
    removed = store.market.prune_series(DATASET, int(_cfg(config).get("retain_periods", 0)))
    if removed:
        log(f"[主动权益] 清理 {removed} 行超出保留期的历史")
    log(f"[主动权益] 落库 {written} 行，最新报告期 {latest or '—'}，失败 {len(failed)} 只")
    return out
