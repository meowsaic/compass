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

from compass.domain.types import ConfigView
from compass.logging import log
from compass.sources.http import http_get, page_headers, throttle, with_retry
from compass.sources.national_team import fetch_sse_scale
from compass.storage.repositories import Store

SHARE_COLUMNS = ["date", "code", "market", "name", "shares"]
TRACKING_URL = "https://fundf10.eastmoney.com/jbgk_{code}.html"
PROFILE_DATASET = "etf_profile"
PROFILE_FIELDS = [
    "inception_date",
    "inception_scale_yi",
    "aum_yi",
    "fund_shares_yi",
    "mgmt_fee_pct",
    "custody_fee_pct",
    "fee_total_pct",
]
NAV_DATASET = "etf_nav"
NAV_FIELDS = ["nav", "acc_nav"]
NAV_URL = "https://fundmobapi.eastmoney.com/FundMNewApi/FundMNHisNetList"
# 移动端净值接口会拒绝桌面 Chrome UA（返回 ErrCode 61136403 网络繁忙），必须用移动 UA。
NAV_UA = (
    "Mozilla/5.0 (iPhone; CPU iPhone OS 16_0 like Mac OS X) "
    "AppleWebKit/605.1.15 (KHTML, like Gecko) Mobile/15E148"
)
CHECKPOINT = "etf_universe_checkpoint"
# 单只标的掉队时最多自动回补的日历天数；更长的历史空档需要显式全量刷新。
MAX_GAP_DAYS = 20


def _cfg(config: ConfigView) -> dict[str, Any]:
    return ((config.flows.get("national_team") or {}).get("universe") or {})


def _clean_code(series: pd.Series) -> pd.Series:
    return series.astype(str).str.extract(r"(\d{6})", expand=False).fillna("")


def parse_profile(html: str) -> dict[str, Any]:
    """解析天天基金 F10 基本概况：跟踪标的、成立日/成立规模、规模、费率。"""
    text = html or ""
    tracking_match = re.search(r"跟踪标的</th>\s*<td[^>]*>([^<]+)", text)
    tracking = tracking_match.group(1).strip() if tracking_match else ""
    plain = re.sub(r"<[^>]+>", " ", text)
    plain = re.sub(r"\s+", " ", plain)
    if not tracking:
        fallback = re.search(r"跟踪标的\s+([^\s◆]+)", plain)
        tracking = fallback.group(1).strip() if fallback else ""

    def num(pattern: str) -> float | None:
        match = re.search(pattern, plain)
        if not match:
            return None
        try:
            return float(match.group(1).replace(",", ""))
        except (TypeError, ValueError):
            return None

    inception = re.search(
        r"成立日期/规模\s*(\d{4})年(\d{1,2})月(\d{1,2})日\s*/\s*([\d,\.]+)\s*亿份",
        plain,
    )
    inception_date = None
    inception_scale = None
    if inception:
        year, month, day, scale = inception.groups()
        inception_date = int(f"{int(year):04d}{int(month):02d}{int(day):02d}")
        inception_scale = float(scale.replace(",", ""))
    aum = num(r"净资产规模\s*([\d,]+(?:\.\d+)?)\s*亿元")
    fund_shares = num(r"份额规模\s*([\d,]+(?:\.\d+)?)\s*亿份")
    mgmt = num(r"管理费率\s+(\d+(?:\.\d+)?)%")
    custody = num(r"托管费率\s+(\d+(?:\.\d+)?)%")
    total_fee = round(mgmt + custody, 4) if mgmt is not None and custody is not None else None
    return {
        "tracking": tracking,
        "inception_date": inception_date,
        "inception_scale_yi": inception_scale,
        "aum_yi": aum,
        "fund_shares_yi": fund_shares,
        "mgmt_fee_pct": mgmt,
        "custody_fee_pct": custody,
        "fee_total_pct": total_fee,
    }


def _fetch_profile(code: str, *, rate: float = 0.0) -> dict[str, Any]:
    """抓取单只 ETF 概况页；使用浏览器头并在配置限速下请求，避免东财空页。"""
    if rate > 0:
        throttle(rate)
    r = http_get(
        TRACKING_URL.format(code=code),
        timeout=20,
        retries=2,
        headers=page_headers(),
    )
    r.encoding = r.apparent_encoding or "utf-8"
    parsed = parse_profile(r.text)
    parsed["code"] = code
    return parsed


def _tracking(code: str) -> str:
    """从基金概况页解析跟踪标的；缺失返回空串，绝不猜测。"""
    return str(_fetch_profile(code).get("tracking") or "")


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


def match_indexes(catalog: pd.DataFrame, config: ConfigView) -> pd.DataFrame:
    """按跟踪标的把 ETF 归入配置指数；名称含增强/联接等策略产品排除。"""
    cfg = _cfg(config)
    rules = cfg.get("indexes") or []
    exclude = [str(x) for x in (cfg.get("exclude_names") or [])]
    out = catalog.copy()
    if out.empty or not rules:
        out["index"] = ""
        return out

    compiled = [
        (str(rule.get("name") or ""), [str(m) for m in (rule.get("match") or [])])
        for rule in rules
    ]
    names = out["name"] if "name" in out.columns else [""] * len(out)
    trackings = out["tracking"] if "tracking" in out.columns else [""] * len(out)
    picked: list[str] = []
    for name, tracking in zip(names, trackings, strict=False):
        name_text = str(name or "")
        tracking_text = str(tracking or "")
        if not tracking_text or any(token in name_text for token in exclude):
            picked.append("")
            continue
        matched = ""
        for rule_name, tokens in compiled:
            if any(token in tracking_text for token in tokens):
                matched = rule_name
                break
        picked.append(matched)
    out["index"] = picked
    return out


def _profile_batch(
    codes: list[str], workers: int = 8, rate: float = 8.0
) -> dict[str, dict[str, Any] | None]:
    """并发补 ETF 概况；单只失败记为 None，留待下次刷新重试。"""
    out: dict[str, dict[str, Any] | None] = {}
    if not codes:
        return out
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = {pool.submit(_fetch_profile, code, rate=rate): code for code in codes}
        for future in as_completed(futures):
            code = futures[future]
            try:
                out[code] = future.result()
            except Exception:  # noqa: BLE001
                out[code] = None
    return out


def _tracking_batch(codes: list[str], workers: int = 8, rate: float = 8.0) -> dict[str, str | None]:
    """兼容旧调用：只返回跟踪标的；空串/None 都表示未解析成功。"""
    return {code: (profile or {}).get("tracking") or None for code, profile in _profile_batch(codes, workers, rate).items()}


def sync_catalog(
    store: Store, config: ConfigView, *, limit: int | None = None, force_profile: bool = False
) -> dict[str, Any]:
    """刷新 ETF 目录并补查跟踪标的/基金概况；每次最多补 limit 只，避免首次刷新过久。

    概况是抓取日快照：缺失的代码必补；已映射到配置宽基指数的代码按
    ``national_team.universe.profile_refresh_days``（默认 1 天）自动续抓；
    force_profile=True 时重抓全部目录。
    """
    names = _exchange_catalog()
    store.market.upsert_etf_catalog(names.to_dict("records"))
    cap = int(limit if limit is not None else _cfg(config).get("catalog_limit", 300))
    catalog = store.market.load_etf_catalog()
    profile_last = {} if force_profile else store.market.latest_dates(PROFILE_DATASET)
    if catalog.empty:
        pending: list[str] = []
    else:
        codes = catalog["code"].astype(str)
        missing_tracking = catalog["tracking"].astype(str).str.strip() == ""
        missing_profile = ~codes.isin(profile_last)
        if force_profile:
            pending_mask = pd.Series(True, index=catalog.index)
        else:
            mapped = match_indexes(catalog, config)
            mapped_codes = set(mapped.loc[mapped["index"] != "", "code"].astype(str))
            refresh_days = max(1, int(_cfg(config).get("profile_refresh_days", 1)))
            cutoff = pd.Timestamp.today().normalize() - pd.Timedelta(days=refresh_days)
            stale_mapped = pd.Series(
                [
                    code in mapped_codes
                    and pd.Timestamp(profile_last[code]) < cutoff
                    if code in profile_last
                    else False
                    for code in codes
                ],
                index=catalog.index,
            )
            pending_mask = missing_tracking | missing_profile | stale_mapped
        pending = catalog.loc[pending_mask, "code"].astype(str).tolist()[:cap]
    workers = int(_cfg(config).get("catalog_workers", 8))
    rate = float(_cfg(config).get("catalog_rate", 8.0))
    fetched = _profile_batch(pending, workers, rate)
    failed: list[str] = []
    filled = 0
    profile_filled = 0
    payload: list[dict[str, Any]] = []
    snapshot = pd.Timestamp.today().normalize()
    name_of = (
        dict(zip(catalog["code"].astype(str), catalog["name"].astype(str), strict=False))
        if not catalog.empty
        else {}
    )
    for code, profile in fetched.items():
        if not profile:
            failed.append(code)
            continue
        tracking = str(profile.get("tracking") or "")
        if tracking:
            payload.append({"code": code, "tracking": tracking})
            filled += 1
        else:
            failed.append(code)
        frame = pd.DataFrame(
            [
                {
                    "date": snapshot,
                    "release_date": snapshot,
                    **{field: profile.get(field) for field in PROFILE_FIELDS},
                }
            ]
        )
        written = store.market.upsert_series(
            PROFILE_DATASET,
            code,
            frame,
            PROFILE_FIELDS,
            name=name_of.get(code, ""),
            meta={
                "units": "成立规模/净资产/份额规模=亿元（份额为亿份）；费率=%；inception_date=YYYYMMDD",
                "snapshot": "profile_at_fetch_date",
            },
        )
        if written:
            profile_filled += 1
    if payload:
        store.market.upsert_etf_catalog(payload)
    if profile_filled:
        store.market.register_dataset(
            PROFILE_DATASET,
            "ETF 基金概况快照（成立日/规模/费率）",
            "input",
            provider="天天基金 F10 基本概况",
            frequency="snapshot",
            notes=(
                "date=抓取快照日；记录当日可得的成立日/成立规模/净资产规模/基金份额规模/管理托管费率；"
                "缺失字段不入库、不向前填充；inception_date 为 YYYYMMDD 数字"
            ),
        )
    log(
        f"[全市场ETF] 目录 {len(names)} 只，本次补跟踪标的 {filled} 只、概况 {profile_filled} 只，"
        f"累计仍缺 {len(store.market.missing_tracking_codes(100000))} 只"
    )
    return {
        "catalog": len(names),
        "tracking_filled": filled,
        "profile_filled": profile_filled,
        "tracking_failed": [f"{c}(解析为空或失败)" for c in failed[:20]],
    }


def _sse_day(date: pd.Timestamp) -> pd.DataFrame:
    raw = fetch_sse_scale(date)
    if raw.empty:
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
    required = {"日期", "基金代码", "基金简称", "基金份额"}
    missing = required - {str(c) for c in raw.columns}
    if missing:
        raise RuntimeError(f"[深交所ETF] 份额接口字段缺失：{sorted(missing)}")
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


def fetch_shares(store: Store, config: ConfigView, *, force: bool = False) -> dict[str, Any]:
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
        # 有缺口时必须从缺口首日（含）重抓；此前 +1 天会永久跳过最早缺口。
        sz_first = max(start, min(sz_gaps)) if sz_gaps else max(start, sz_last + pd.Timedelta(days=1))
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


def fetch_latest_prices(store: Store, config: ConfigView) -> dict[str, Any]:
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


def parse_nav_payload(payload: Any) -> pd.DataFrame:
    """东财基金净值接口返回 -> date/nav/acc_nav；只保留真实观测，不填充缺失日。"""
    data = payload.get("Datas") if isinstance(payload, dict) else payload
    rows: list[dict[str, Any]] = []
    for item in data or []:
        if not isinstance(item, dict):
            continue
        day = pd.to_datetime(item.get("FSRQ"), errors="coerce")
        nav = pd.to_numeric(item.get("DWJZ"), errors="coerce")
        acc = pd.to_numeric(item.get("LJJZ"), errors="coerce")
        if pd.isna(day) or pd.isna(nav):
            continue
        rows.append(
            {
                "date": day.normalize(),
                "nav": float(nav),
                "acc_nav": None if pd.isna(acc) else float(acc),
            }
        )
    if not rows:
        return pd.DataFrame(columns=["date", *NAV_FIELDS])
    frame = pd.DataFrame(rows).drop_duplicates("date", keep="last").sort_values("date")
    return frame.reset_index(drop=True)


NAV_PAGE_SIZE = 5000
NAV_MAX_PAGES = 50


def _fetch_nav_one(code: str, *, rate: float = 5.0) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    total = 0
    page = 1
    while page <= NAV_MAX_PAGES:
        throttle(rate)
        response = http_get(
            NAV_URL,
            params={
                "FCODE": code,
                "pageIndex": page,
                "pageSize": NAV_PAGE_SIZE,
                "deviceid": "Wap",
                "plat": "Wap",
                "product": "EFund",
                "version": "2.0.0",
            },
            headers={
                "User-Agent": NAV_UA,
                "Referer": f"https://fundf10.eastmoney.com/jjjz_{code}.html",
            },
            timeout=30,
            retries=2,
        )
        payload = response.json() or {}
        err_code = payload.get("ErrCode")
        if payload.get("Success") is False or (err_code not in (0, None)):
            raise RuntimeError(f"ErrCode {err_code}: {payload.get('ErrMsg') or '净值接口返回失败'}")
        data = payload.get("Datas") or []
        rows.extend(data)
        total = int(payload.get("TotalCount") or len(rows))
        if not data or len(rows) >= total:
            break
        page += 1
    if total and len(rows) < total:
        # 不能静默截断历史：分页上限内未取完说明接口翻页异常，显式标记失败。
        raise RuntimeError(f"[净值] {code} 分页未取完：{len(rows)}/{total}")
    return parse_nav_payload({"Datas": rows})


def _nav_targets(store: Store, config: ConfigView) -> tuple[dict[str, pd.Timestamp], dict[str, str]]:
    """核心宽基 ETF 净值范围：配置池 broad + 同指数映射（不含行业/主题）。"""
    nt_cfg = config.flows.get("national_team") or {}
    universe_cfg = _cfg(config)
    starts: dict[str, pd.Timestamp] = {}
    names: dict[str, str] = {}
    pool_start = pd.Timestamp(nt_cfg.get("start", "2023-01-01"))
    for item in nt_cfg.get("etfs") or []:
        if str(item.get("kind") or "broad") != "broad":
            continue
        code = str(item.get("code") or "")
        if not code:
            continue
        starts[code] = pool_start
        names[code] = str(item.get("name") or "")
    catalog = store.market.load_etf_catalog()
    if not catalog.empty:
        mapped = match_indexes(catalog, config)
        active = mapped[mapped["index"] != ""]
        universe_start = pd.Timestamp(universe_cfg.get("start", "2026-01-01"))
        for _, row in active.iterrows():
            code = str(row["code"])
            start = starts.get(code, universe_start)
            starts[code] = min(start, universe_start)
            names.setdefault(code, str(row.get("name") or ""))
    return starts, names


def fetch_navs(
    store: Store, config: ConfigView, *, force: bool = False, codes: list[str] | None = None
) -> dict[str, Any]:
    """核心宽基 ETF 日频单位净值/累计净值；按标的增量，缺数据显式标失败。"""
    starts, names = _nav_targets(store, config)
    if codes is not None:
        wanted = {str(c) for c in codes}
        starts = {c: d for c, d in starts.items() if c in wanted}
    if not starts:
        return {"rows": 0, "codes": 0, "failed": []}
    last_by_code = {} if force else store.market.latest_dates(NAV_DATASET)
    coverage = {} if force else store.market.coverage_map().get(NAV_DATASET, {})
    profile_fields = store.market.latest_field_map().get(PROFILE_DATASET, {})
    inception_by_code: dict[str, pd.Timestamp] = {}
    for code, fields in profile_fields.items():
        raw_inception = (fields.get("inception_date") or (None, None))[1]
        if raw_inception is None:
            continue
        try:
            day = pd.to_datetime(str(int(float(raw_inception))), format="%Y%m%d", errors="coerce")
        except (TypeError, ValueError):
            continue
        if not pd.isna(day):
            inception_by_code[str(code)] = day.normalize()
    latest_dates = [
        value
        for dataset in ("nt_prices", "nt_shares", "etf_universe_shares", "etf_universe_prices")
        if (value := store.market.latest_date(dataset))
    ]
    target = (
        pd.Timestamp(max(latest_dates))
        if latest_dates
        else pd.Timestamp.today().normalize() - pd.Timedelta(days=1)
    )

    def needs_history(code: str) -> bool:
        """判断已存在序列是否只存了最新几行而缺少历史。"""
        info = coverage.get(code) or {}
        rows = int(info.get("rows") or 0)
        if rows == 0:
            return True
        field_count = max(1, int(info.get("fields") or 1))
        if rows / field_count < 2:
            return True
        first_raw = info.get("first_date")
        if not first_raw:
            return True
        expected_start = starts[code]
        if code in inception_by_code:
            expected_start = max(expected_start, inception_by_code[code])
        # 成立日/配置起点后移 15 个自然日作为容错，超出说明历史未完整回补。
        return pd.Timestamp(first_raw) > expected_start + pd.Timedelta(days=15)

    pending = [
        code
        for code in sorted(starts)
        if force
        or code not in last_by_code
        or pd.Timestamp(last_by_code[code]) < target
        or needs_history(code)
    ]
    if not pending:
        log("[全市场ETF] 核心宽基净值已是最新，跳过")
        return {"rows": 0, "codes": 0, "failed": []}
    store.market.register_dataset(
        NAV_DATASET,
        "宽基 ETF 日频净值",
        "input",
        provider="东方财富",
        frequency="daily",
        notes=(
            "核心宽基口径（配置池 broad + 同指数映射）；date=净值日期，当日收盘后可得；"
            "只记录真实披露日，缺失日不向前填充"
        ),
    )
    rate = float(_cfg(config).get("nav_rate", 5.0))
    today = pd.Timestamp.today().normalize()
    rows = 0
    covered = 0
    failed: list[str] = []
    for code in pending:
        try:
            frame = _fetch_nav_one(code, rate=rate)
        except Exception as exc:  # noqa: BLE001
            failed.append(f"{code}({type(exc).__name__})")
            continue
        frame = frame[(frame["date"] >= starts[code]) & (frame["date"] <= today)]
        if frame.empty:
            failed.append(f"{code}(区间无净值)")
            continue
        rows += store.market.upsert_series(
            NAV_DATASET,
            code,
            frame,
            NAV_FIELDS,
            name=names.get(code, ""),
            meta={"unit": "元", "availability": "收盘后当日可得", "source": "东方财富基金净值"},
        )
        covered += 1
    log(
        f"[全市场ETF] 净值 {rows} 行，覆盖 {covered}/{len(pending)} 只"
        + (f"，失败 {len(failed)} 只" if failed else "")
    )
    return {"rows": rows, "codes": covered, "failed": failed}


def refresh(
    store: Store,
    config: ConfigView,
    *,
    force: bool = False,
    catalog_limit: int | None = None,
    force_profile: bool = False,
) -> dict[str, Any]:
    """目录映射 -> 份额 -> 最新价 -> 核心宽基净值；单步失败隔离，状态如实返回。"""
    out: dict[str, Any] = {"counts": {}, "failed": {}}
    steps = (
        (
            "catalog",
            lambda: sync_catalog(
                store, config, limit=catalog_limit, force_profile=force_profile or force
            ),
        ),
        ("shares", lambda: fetch_shares(store, config, force=force)),
        ("prices", lambda: fetch_latest_prices(store, config)),
        ("nav", lambda: fetch_navs(store, config, force=force)),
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
