"""全市场 ETF 目录与份额：按指数聚合的基础数据。

口径：沪深交易所日频披露的 ETF 总份额；跟踪标的取天天基金基金概况页，
用于把同指数产品归并（名称关键词无法区分华夏300、HS300ETF、国证2000 等）。
只保存配置指数命中代码的份额与最新价，避免全市场明细占用过多空间。
"""
from __future__ import annotations

import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

import pandas as pd

from compass.config import Config
from compass.logging import log
from compass.sources.http import http_get, with_retry
from compass.storage.repositories import Store

SHARE_COLUMNS = ["date", "code", "market", "name", "shares"]
TRACKING_URL = "https://fundf10.eastmoney.com/jbgk_{code}.html"
CHECKPOINT = "etf_universe_checkpoint"
# 单只标的掉队时最多自动回补的日历天数；更长的历史空档需要显式全量刷新。
MAX_GAP_DAYS = 20


def _cfg(config: Config) -> dict[str, Any]:
    return ((config.flows.get("national_team") or {}).get("universe") or {})


def _clean_code(series: pd.Series) -> pd.Series:
    return series.astype(str).str.extract(r"(\d{6})", expand=False).fillna("")


def _tracking(code: str) -> str:
    """从基金概况页解析跟踪标的；缺失返回空串，绝不猜测。"""
    r = http_get(TRACKING_URL.format(code=code), timeout=20, retries=2)
    r.encoding = r.apparent_encoding or "utf-8"
    match = re.search(r"跟踪标的</th>\s*<td[^>]*>([^<]+)", r.text)
    return match.group(1).strip() if match else ""


def _exchange_catalog() -> pd.DataFrame:
    """当前全市场 ETF 代码/简称/市场（以最近可得披露日为准）。"""
    import akshare as ak

    today = pd.Timestamp.today().normalize()
    sse: pd.DataFrame | None = None
    for back in range(0, 8):
        day = today - pd.Timedelta(days=back)
        try:
            raw = ak.fund_etf_scale_sse(date=day.strftime("%Y%m%d"))
        except Exception:  # noqa: BLE001
            continue
        if raw is not None and not raw.empty:
            sse = raw.rename(columns={"基金代码": "code", "基金简称": "name"})
            break
    if sse is None:
        raise RuntimeError("[全市场ETF] 沪市目录抓取失败")

    raw_sz = ak.fund_scale_daily_szse(
        start_date=(today - pd.Timedelta(days=10)).strftime("%Y%m%d"),
        end_date=today.strftime("%Y%m%d"),
        symbol="ETF",
    )
    if raw_sz is None or raw_sz.empty:
        raise RuntimeError("[全市场ETF] 深市目录抓取失败")
    raw_sz = raw_sz.copy()
    raw_sz["日期"] = pd.to_datetime(raw_sz["日期"], errors="coerce")
    latest = raw_sz["日期"].max()
    sz = raw_sz[raw_sz["日期"] == latest].rename(columns={"基金代码": "code", "基金简称": "name"})

    frames = []
    for frame, market in ((sse, "sh"), (sz, "sz")):
        part = frame[["code", "name"]].copy()
        part["code"] = _clean_code(part["code"])
        part["market"] = market
        part = part[part["code"] != ""].drop_duplicates("code")
        frames.append(part[["code", "name", "market"]])
    out = pd.concat(frames, ignore_index=True)
    return out[out["name"].notna()].reset_index(drop=True)


def match_indexes(catalog: pd.DataFrame, config: Config) -> pd.DataFrame:
    """按跟踪标的把 ETF 归入配置指数；名称含增强/联接等策略产品排除。"""
    cfg = _cfg(config)
    rules = cfg.get("indexes") or []
    exclude = [str(x) for x in (cfg.get("exclude_names") or [])]
    out = catalog.copy()
    if out.empty or not rules:
        out["index"] = ""
        return out

    def pick(row: pd.Series) -> str:
        name = str(row.get("name") or "")
        tracking = str(row.get("tracking") or "")
        if not tracking or any(token in name for token in exclude):
            return ""
        for rule in rules:
            if any(str(m) in tracking for m in (rule.get("match") or [])):
                return str(rule.get("name") or "")
        return ""

    out["index"] = out.apply(pick, axis=1)
    return out


def _tracking_batch(codes: list[str], workers: int = 8) -> dict[str, str | None]:
    """并发补跟踪标的；单只失败记为 None，留待下次刷新重试。"""
    out: dict[str, str | None] = {}
    if not codes:
        return out
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = {pool.submit(_tracking, code): code for code in codes}
        for future in as_completed(futures):
            code = futures[future]
            try:
                out[code] = future.result()
            except Exception:  # noqa: BLE001
                out[code] = None
    return out


def sync_catalog(store: Store, config: Config, *, limit: int | None = None) -> dict[str, Any]:
    """刷新 ETF 目录并补查跟踪标的；每次最多补 limit 只，避免首次刷新过久。"""
    names = _exchange_catalog()
    store.market.upsert_etf_catalog(names.to_dict("records"))
    cap = int(limit if limit is not None else _cfg(config).get("catalog_limit", 300))
    missing = store.market.missing_tracking_codes(cap)
    workers = int(_cfg(config).get("catalog_workers", 8))
    fetched = _tracking_batch(missing, workers)
    failed: list[str] = []
    filled = 0
    payload: list[dict[str, Any]] = []
    for code, tracking in fetched.items():
        if tracking:
            payload.append({"code": code, "tracking": tracking})
            filled += 1
        else:
            failed.append(code)
    if payload:
        store.market.upsert_etf_catalog(payload)
    log(f"[全市场ETF] 目录 {len(names)} 只，本次补跟踪标的 {filled} 只，"
        f"累计仍缺 {len(store.market.missing_tracking_codes(100000))} 只")
    return {
        "catalog": len(names),
        "tracking_filled": filled,
        "tracking_failed": [f"{c}(解析为空或失败)" for c in failed[:20]],
    }


def _sse_day(date: pd.Timestamp) -> pd.DataFrame:
    import akshare as ak

    raw = ak.fund_etf_scale_sse(date=date.strftime("%Y%m%d"))
    if raw is None or raw.empty:
        return pd.DataFrame(columns=SHARE_COLUMNS)
    df = raw.rename(columns={"基金代码": "code", "基金简称": "name", "基金份额": "shares"})
    df = df[["code", "name", "shares"]].copy()
    df["code"] = _clean_code(df["code"])
    df["date"] = date
    df["market"] = "sh"
    return df[SHARE_COLUMNS]


def _szse_range(start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    import akshare as ak

    raw = ak.fund_scale_daily_szse(
        start_date=start.strftime("%Y%m%d"), end_date=end.strftime("%Y%m%d"), symbol="ETF"
    )
    if raw is None or raw.empty:
        return pd.DataFrame(columns=SHARE_COLUMNS)
    df = raw.rename(columns={"日期": "date", "基金代码": "code", "基金简称": "name", "基金份额": "shares"})
    df = df[["date", "code", "name", "shares"]].copy()
    df["code"] = _clean_code(df["code"])
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["market"] = "sz"
    return df[SHARE_COLUMNS]


def _checkpoint(store: Store, market: str) -> pd.Timestamp | None:
    value = store.market.latest_date(CHECKPOINT, ref=market)
    return pd.Timestamp(value) if value else None


def _save_checkpoint(store: Store, market: str, date: pd.Timestamp) -> None:
    store.market.register_dataset(CHECKPOINT, "ETF全市场抓取进度", "derived", provider="本地")
    frame = pd.DataFrame({"date": [date], "done": [1.0]})
    store.market.upsert_series(CHECKPOINT, market, frame, ["done"], name="抓取进度")


def _have_dates(cached: pd.DataFrame, codes: set[str]) -> dict[str, set[pd.Timestamp]]:
    """从份额长表提取每个标的已有日期集合，用于按标的查缺口。"""
    if cached.empty:
        return {}
    out: dict[str, set[pd.Timestamp]] = {}
    for ref, sub in cached.groupby("ref"):
        code = str(ref)
        if code in codes:
            out[code] = set(pd.to_datetime(sub["date"]))
    return out


def _gap_days(
    calendar: pd.DatetimeIndex,
    have_by_code: dict[str, set[pd.Timestamp]],
    watermark: pd.Timestamp,
    start: pd.Timestamp,
    today: pd.Timestamp,
) -> set[pd.Timestamp]:
    """最近窗口内单只标的缺失的交易日；长期停更的标的不参与自动回补。"""
    window_start = max(start, watermark - pd.Timedelta(days=MAX_GAP_DAYS))
    expected = [d for d in calendar if window_start <= d <= min(today, watermark)]
    active = {
        code: dates for code, dates in have_by_code.items()
        if dates and max(dates) >= window_start
    }
    gaps: set[pd.Timestamp] = set()
    for dates in active.values():
        # 标的首次出现之前的日期不是缺口（新上市 ETF 不该被当成缺数据）。
        first = min(dates)
        gaps.update(d for d in expected if d >= first and d not in dates)
    return gaps


def fetch_shares(store: Store, config: Config, *, force: bool = False) -> dict[str, Any]:
    """增量抓取全市场 ETF 份额，只落地配置指数命中的代码。"""
    cfg = _cfg(config)
    start = pd.Timestamp(cfg.get("start", "2026-01-01"))
    today = pd.Timestamp.today().normalize()
    prices = store.market.load_wide("nt_prices", "close")
    if prices.empty:
        raise RuntimeError("[全市场ETF] 缺少交易日历，请先刷新国家队价格")
    calendar = pd.DatetimeIndex(prices.index)

    catalog = match_indexes(store.market.load_etf_catalog(), config)
    mapped = catalog[catalog["index"] != ""]
    codes = set(mapped["code"])
    if not codes:
        log("[全市场ETF] 尚无指数映射，跳过份额抓取；请先补跟踪标的")
        return {"rows": 0, "codes": 0, "failed": []}
    index_of = dict(zip(mapped["code"], mapped["index"], strict=False))
    name_of = dict(zip(mapped["code"], mapped["name"], strict=False))
    market_of = dict(zip(mapped["code"], mapped["market"], strict=False))
    # 按标的检查缺口：市场级 checkpoint 已经推进时，单只 ETF 掉队的那几天
    # 仍然要重新抓，否则它的份额会永久停在旧日期。
    cached = pd.DataFrame() if force else store.market.load_series("etf_universe_shares")

    frames: list[pd.DataFrame] = []
    failed: list[str] = []

    sh_done = None if force else _checkpoint(store, "sh")
    sh_last = sh_done or (start - pd.Timedelta(days=1))
    sh_codes = {c for c in codes if market_of.get(c) == "sh"}
    sh_have = _have_dates(cached, sh_codes)
    # 新映射进来的代码在库内完全没有份额记录：checkpoint 已经推进时会漏掉
    # 它们的历史，必须从头回补整段份额。
    sh_missing = sh_codes - set(sh_have)
    if sh_missing:
        log(f"[全市场ETF] 沪市 {len(sh_missing)} 只新映射标的回补历史份额")
        todo = [d for d in calendar if start <= d <= today]
    else:
        todo = [d for d in calendar if start <= d <= today and d > sh_last]
        gap_days = _gap_days(calendar, sh_have, sh_last, start, today)
        if gap_days:
            log(f"[全市场ETF] 沪市 {len(gap_days)} 个交易日存在单只 ETF 缺口，重新回补")
            todo = sorted(set(todo) | gap_days)
    log(f"[全市场ETF] 沪市待补 {len(todo)} 个交易日")
    sh_progress = sh_last
    for i, day in enumerate(todo, 1):
        try:
            frame = with_retry(lambda d=day: _sse_day(d))
        except Exception as exc:  # noqa: BLE001
            failed.append(f"sh@{day.date()}({type(exc).__name__})")
            log(f"[全市场ETF] 沪市 {day.date()} 失败：{type(exc).__name__}")
        else:
            # 只有拿到真实披露才推进进度：盘前/非交易日返回空表必须留待下次重试。
            if not frame.empty:
                frames.append(frame)
                sh_progress = max(sh_progress, day)
        if i % 50 == 0:
            log(f"[全市场ETF] 沪市份额进度 {i}/{len(todo)}")
        time.sleep(0.03)
    if sh_progress > sh_last:
        _save_checkpoint(store, "sh", sh_progress)

    sz_done = None if force else _checkpoint(store, "sz")
    sz_last = sz_done or (start - pd.Timedelta(days=1))
    sz_codes = {c for c in codes if market_of.get(c) == "sz"}
    sz_have = _have_dates(cached, sz_codes)
    sz_missing = sz_codes - set(sz_have)
    if sz_missing:
        log(f"[全市场ETF] 深市 {len(sz_missing)} 只新映射标的回补历史份额")
        sz_first = start
    else:
        sz_gaps = _gap_days(calendar, sz_have, sz_last, start, today)
        sz_first = max(start, (min(sz_gaps) if sz_gaps else sz_last) + pd.Timedelta(days=1))
        if sz_gaps and sz_first <= today:
            log(f"[全市场ETF] 深市 {len(sz_gaps)} 个交易日存在单只 ETF 缺口，从 {sz_first.date()} 重新回补")
    if sz_first <= today:
        for period in pd.period_range(sz_first.to_period("M"), today.to_period("M"), freq="M"):
            seg_start = max(sz_first, period.start_time)
            seg_end = min(today, period.end_time)
            try:
                seg = with_retry(lambda a=seg_start, b=seg_end: _szse_range(a, b))
                if not seg.empty:
                    frames.append(seg)
                    # 进度必须以实际返回的最大日期为准：盘后最新一天可能尚未披露，
                    # 若按查询终点推进，会把“未发布”永久当成“已抓取”。
                    # 回补历史时不能把已有 checkpoint 往回写。
                    seg_max = pd.Timestamp(seg["date"].max())
                    if sz_done is None or seg_max > sz_done:
                        _save_checkpoint(store, "sz", seg_max)
            except Exception as exc:  # noqa: BLE001
                failed.append(f"sz@{period}({type(exc).__name__})")
                log(f"[全市场ETF] 深市 {period} 失败：{type(exc).__name__}")
            time.sleep(0.05)

    fresh = [f for f in frames if not f.empty]
    if not fresh:
        log("[全市场ETF] 份额无新增")
        return {"rows": 0, "codes": 0, "failed": failed}
    all_shares = pd.concat(fresh, ignore_index=True)
    all_shares["shares"] = pd.to_numeric(all_shares["shares"], errors="coerce")
    all_shares = all_shares.dropna(subset=["date", "shares"])

    hit = all_shares[all_shares["code"].isin(codes)].drop_duplicates(["code", "date"], keep="last")
    store.market.register_dataset(
        "etf_universe_shares", "全市场同指数ETF份额", "input", provider="沪深交易所", frequency="daily"
    )
    total = 0
    for code, sub in hit.groupby("code"):
        total += store.market.upsert_series(
            "etf_universe_shares",
            str(code),
            sub[["date", "shares"]],
            ["shares"],
            name=str(name_of.get(code, "")),
            meta={"market": market_of.get(code, ""), "index": index_of.get(code, "")},
        )
    log(f"[全市场ETF] 份额 {total} 行，覆盖 {hit['code'].nunique()} 只 / 映射 {len(codes)} 只")
    return {"rows": total, "codes": int(hit["code"].nunique()), "failed": failed}


def fetch_latest_prices(store: Store, config: Config) -> dict[str, Any]:
    """命中代码的最新收盘价；新浪日线一次返回全历史，只落最后一行。"""
    import akshare as ak

    catalog = match_indexes(store.market.load_etf_catalog(), config)
    mapped = catalog[catalog["index"] != ""]
    if mapped.empty:
        return {"rows": 0, "failed": []}
    # 按标的比较价格与份额日期：数据集级“最新价 >= 最新份额日”会掩盖单只 ETF 缺价。
    shares_last = store.market.latest_dates("etf_universe_shares")
    prices_last = store.market.latest_dates("etf_universe_prices")
    pending = []
    for _, item in mapped.iterrows():
        code = str(item["code"])
        share_date = shares_last.get(code)
        price_date = prices_last.get(code)
        if price_date is None or (share_date is not None and price_date < share_date):
            pending.append(item)
    if not pending:
        log("[全市场ETF] 最新价已覆盖各自份额日，跳过")
        return {"rows": 0, "failed": []}

    store.market.register_dataset(
        "etf_universe_prices", "全市场同指数ETF最新价", "input", provider="新浪财经", frequency="daily"
    )
    rows = 0
    failed: list[str] = []
    for item in pending:
        code, market = str(item["code"]), str(item["market"])
        try:
            raw = ak.fund_etf_hist_sina(symbol=f"{market}{code}")
            if raw is None or raw.empty:
                failed.append(f"{code}(空结果)")
                continue
            raw = raw.copy()
            raw["date"] = pd.to_datetime(raw["date"], errors="coerce")
            last = raw.dropna(subset=["date", "close"]).sort_values("date").iloc[-1]
            frame = pd.DataFrame({"date": [pd.to_datetime(last["date"])], "close": [float(last["close"])]})
            rows += store.market.upsert_series(
                "etf_universe_prices", code, frame, ["close"],
                name=str(item["name"]), meta={"market": market, "index": str(item["index"])},
            )
        except Exception as exc:  # noqa: BLE001
            failed.append(f"{code}({type(exc).__name__})")
        time.sleep(0.03)
    log(f"[全市场ETF] 最新价 {rows} 只" + (f"，失败 {len(failed)} 只" if failed else ""))
    return {"rows": rows, "failed": failed}


def refresh(store: Store, config: Config, *, force: bool = False, catalog_limit: int | None = None) -> dict[str, Any]:
    """目录映射 -> 份额 -> 最新价；单步失败隔离，状态如实返回。"""
    out: dict[str, Any] = {"counts": {}, "failed": {}}
    steps = (
        ("catalog", lambda: sync_catalog(store, config, limit=catalog_limit)),
        ("shares", lambda: fetch_shares(store, config, force=force)),
        ("prices", lambda: fetch_latest_prices(store, config)),
    )
    for name, fn in steps:
        try:
            result = fn()
            out["counts"][name] = result
            if result.get("failed"):
                out["failed"][name] = f"{len(result['failed'])} 个局部失败：" + ", ".join(result["failed"][:8])
        except Exception as exc:  # noqa: BLE001
            out["failed"][name] = f"{type(exc).__name__}: {str(exc)[:160]}"
            log(f"[全市场ETF] {name} 失败：{type(exc).__name__} {str(exc)[:100]}")
    return out
