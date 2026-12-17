"""国家队 ETF：价格、交易所份额、定期报告持有人。"""
from __future__ import annotations

import re
import time
from datetime import datetime
from typing import Any

import pandas as pd

from compass.domain.fund_reports import disclosure_deadline
from compass.domain.types import ConfigView
from compass.logging import log
from compass.sources.http import (
    http_get,
    is_akshare_empty_table_error,
    throttle,
    with_retry,
)
from compass.storage.repositories import Store

SHARE_COLUMNS = ["date", "code", "market", "name", "shares"]
HOLDER_COLUMNS = ["code", "period", "holder", "shares", "pct", "group"]
HOLDER_REPORTS_DATASET = "nt_holder_reports"
HOLDER_REPORT_FIELDS = ["top10_count", "nt_holder_count", "nt_shares", "nt_pct", "publish_date"]
# 单只标的掉队时最多自动回补的日历天数；更早的长期空档需要显式 --backfill-shares，
# 否则一个长期停更的代码会让每次刷新都重放数百个请求。
MAX_GAP_DAYS = 20

HOLDER_API = (
    "https://stock.finance.sina.com.cn/fundInfo/api/openapi.php/"
    "CaihuiFundInfoService.getFundHolder"
)
HOLDER_PAGE = "https://stock.finance.sina.com.cn/fundInfo/view/FundInfo_JJCYR.php"
ANNOUNCEMENT_API = "https://api.fund.eastmoney.com/f10/JJGG"
ANNOUNCEMENT_PAGE_SIZE = 100
ANNOUNCEMENT_MAX_PAGES = 20
ANNOUNCEMENT_RATE = 5.0
# 持有人数据来自半年报/年报前十大持有人；同一报告期末的季报不含十大持有人，
# 不能拿来当可用日，因此只匹配年度/中期/半年度报告标题。
# 标题可能写作“2025年年度报告”“2025年度报告”“二0二五年年度报告”“二〇二六年中期报告”。
_PERIOD_TITLE = re.compile(
    r"([0-9０-９〇零○Oo一二三四五六七八九]{4})\s*年?\s*(年度|半年度|中期)报告"
)
_CN_YEAR_DIGITS = {
    "0": "0", "０": "0", "〇": "0", "零": "0", "○": "0", "O": "0", "o": "0",
    "一": "1", "二": "2", "三": "3", "四": "4", "五": "5",
    "六": "6", "七": "7", "八": "8", "九": "9",
    "１": "1", "２": "2", "３": "3", "４": "4", "５": "5",
    "６": "6", "７": "7", "８": "8", "９": "9",
}

NT_KEYWORDS = [
    ("中央汇金资产管理", "汇金资管"),
    ("中央汇金投资", "汇金投资"),
    ("中国证券金融", "证金公司"),
    ("全国社会保障基金", "社保基金"),
    ("基本养老保险基金", "养老基金"),
    ("社保基金", "社保基金"),
    ("养老保险基金", "养老基金"),
]


def _cfg(config: ConfigView) -> dict[str, Any]:
    return config.flows.get("national_team") or {}


def pool(config: ConfigView) -> list[dict[str, str]]:
    return list(_cfg(config).get("etfs") or [])


def classify_holder(name: str) -> str:
    text = str(name or "").strip()
    if not text or "联接" in text:
        return ""
    for keyword, group in NT_KEYWORDS:
        if keyword in text:
            return group
    return ""


def _clean_code(series: pd.Series) -> pd.Series:
    return series.astype(str).str.extract(r"(\d{6})", expand=False).fillna("")


def _normalize_shares(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"], errors="coerce").dt.normalize()
    out["code"] = _clean_code(out["code"])
    out["shares"] = pd.to_numeric(out["shares"], errors="coerce")
    out = out.dropna(subset=["date", "shares"])
    return out[SHARE_COLUMNS]


def fetch_prices(store: Store, config: ConfigView, *, force: bool = False) -> tuple[int, list[str]]:
    """新浪 ETF 日线收盘价；按标的判断是否已是最新，避免单只 ETF 掉队。"""
    import akshare as ak

    start = pd.Timestamp(_cfg(config).get("start", "2023-01-01"))
    cutoff = pd.Timestamp.today().normalize() - pd.Timedelta(days=1)
    last_by_code = {} if force else store.market.latest_dates("nt_prices")
    frames: list[pd.DataFrame] = []
    failed: list[str] = []
    skipped = 0
    for item in pool(config):
        code = str(item["code"])
        last = last_by_code.get(code)
        # 数据集级最新日期不能代表这只 ETF 已更新：逐只比较自己的最后日期。
        if not force and last and pd.Timestamp(last) >= cutoff:
            skipped += 1
            continue
        symbol = f"{item['market']}{code}"
        try:
            raw = ak.fund_etf_hist_sina(symbol=symbol)
            df = raw[["date", "close"]].copy()
            df["date"] = pd.to_datetime(df["date"], errors="coerce")
            df["close"] = pd.to_numeric(df["close"], errors="coerce")
            df["code"] = code
            frames.append(df.dropna(subset=["date", "close"]))
        except Exception as exc:  # noqa: BLE001
            failed.append(f"{symbol}({type(exc).__name__})")
        time.sleep(0.03)
    if not frames:
        if failed:
            raise RuntimeError(f"[国家队] ETF 价格抓取失败 {len(failed)} 只")
        log(f"[国家队] 价格已是最新，跳过 {skipped} 只")
        return 0, []
    out = pd.concat(frames, ignore_index=True)
    out = out[out["date"] >= start].drop_duplicates(["code", "date"], keep="last")
    store.market.register_dataset("nt_prices", "国家队ETF价格", "input", provider="新浪财经", frequency="daily")
    total = 0
    for code, sub in out.groupby("code"):
        total += store.market.upsert_series("nt_prices", str(code), sub, ["close"], name=str(code))
    msg = f"[国家队] 价格 {len(out)} 行，最新 {out['date'].max().date()}"
    if failed:
        msg += f"；失败 {len(failed)} 只"
    log(msg)
    return total, failed


def fetch_sse_scale(date: pd.Timestamp) -> pd.DataFrame:
    """上交所 ETF 份额原始表。

    仅把 akshare 对空 result 抛出的缺列 KeyError 识别为“当日未披露”并返回空表；
    其他异常与真实字段缺失一律上抛，避免字段改名被静默当成空日。
    """
    import akshare as ak

    try:
        raw = ak.fund_etf_scale_sse(date=date.strftime("%Y%m%d"))
    except Exception as exc:  # noqa: BLE001
        if is_akshare_empty_table_error(exc):
            return pd.DataFrame()
        raise
    if raw is None or raw.empty:
        return pd.DataFrame()
    required = {"基金代码", "基金简称", "基金份额"}
    missing = required - {str(c) for c in raw.columns}
    if missing:
        raise RuntimeError(f"[上交所ETF] 份额接口字段缺失：{sorted(missing)}")
    return raw


def _sse_shares(date: pd.Timestamp, codes: set[str]) -> pd.DataFrame:
    raw = fetch_sse_scale(date)
    if raw.empty:
        return pd.DataFrame(columns=SHARE_COLUMNS)
    df = raw.rename(columns={"基金代码": "code", "基金简称": "name", "基金份额": "shares"})[
        ["code", "name", "shares"]
    ].copy()
    df["code"] = _clean_code(df["code"])
    df = df[df["code"].isin(codes)]
    if df.empty:
        return pd.DataFrame(columns=SHARE_COLUMNS)
    df["date"] = date
    df["market"] = "sh"
    return df[SHARE_COLUMNS]


def _szse_shares(start: pd.Timestamp, end: pd.Timestamp, codes: set[str]) -> pd.DataFrame:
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
    df = raw.rename(columns={"日期": "date", "基金代码": "code", "基金简称": "name", "基金份额": "shares"})[
        ["date", "code", "name", "shares"]
    ].copy()
    df["code"] = _clean_code(df["code"])
    df = df[df["code"].isin(codes)]
    if df.empty:
        return pd.DataFrame(columns=SHARE_COLUMNS)
    df["market"] = "sz"
    return df[SHARE_COLUMNS]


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
    """最近窗口内单只标的缺失的交易日。

    长期停更的标的（最后日期早于窗口）不参与自动回补，避免每次刷新重放数百天。
    """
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


def fetch_shares(store: Store, config: ConfigView, *, force: bool = False) -> tuple[int, list[str]]:
    """交易所日频 ETF 份额，增量补齐到最新交易日。"""
    items = pool(config)
    if not items:
        return 0, []
    start = pd.Timestamp(_cfg(config).get("start", "2023-01-01"))
    today = pd.Timestamp(datetime.now().date())
    prices = store.market.load_wide("nt_prices", "close")
    if prices.empty:
        raise RuntimeError("[国家队] 缺少价格数据，无法确定交易日；请先刷新价格")
    calendar = pd.DatetimeIndex(prices.index)
    frames: list[pd.DataFrame] = []
    failed: list[str] = []

    sh_codes = {i["code"] for i in items if i["market"] == "sh"}
    sz_codes = {i["code"] for i in items if i["market"] == "sz"}
    # 按标的而不是数据集水位判断进度：某只 ETF 某天抓取失败后，全市场水位已经
    # 推进，只看全局最大日期会让它的缺口永远补不上。
    cached = pd.DataFrame() if force else store.market.load_series("nt_shares", fields=["shares"])
    last_by_ref = {} if force else store.market.latest_dates("nt_shares")
    sh_last_by_code = {c: pd.Timestamp(last_by_ref[c]) for c in sh_codes if last_by_ref.get(c)}
    sz_last_by_code = {c: pd.Timestamp(last_by_ref[c]) for c in sz_codes if last_by_ref.get(c)}
    sh_last = max(sh_last_by_code.values(), default=start - pd.Timedelta(days=1))
    sz_last = max(sz_last_by_code.values(), default=start - pd.Timedelta(days=1))

    if sh_codes:
        todo = [d for d in calendar if start <= d <= today and d > sh_last]
        gap_days = _gap_days(calendar, _have_dates(cached, sh_codes), sh_last, start, today)
        if gap_days:
            log(f"[国家队] 沪市 {len(gap_days)} 个交易日存在单只 ETF 缺口，重新回补")
            todo = sorted(set(todo) | gap_days)
        log(f"[国家队] 沪市份额待补 {len(todo)} 个交易日")
        for i, d in enumerate(todo, 1):
            try:
                frames.append(with_retry(lambda d=d: _sse_shares(d, sh_codes)))
            except Exception as exc:  # noqa: BLE001
                failed.append(f"shares_sh@{d.date()}({type(exc).__name__})")
                log(f"[国家队] 沪市 {d.date()} 失败：{type(exc).__name__} {str(exc)[:60]}")
            if i % 50 == 0:
                log(f"[国家队] 沪市份额进度 {i}/{len(todo)}")
            time.sleep(0.03)

    if sz_codes:
        sz_gaps = _gap_days(calendar, _have_dates(cached, sz_codes), sz_last, start, today)
        # 有缺口时必须从缺口首日（含）重抓；此前 +1 天会永久跳过最早的那一天。
        first = max(start, min(sz_gaps)) if sz_gaps else max(start, sz_last + pd.Timedelta(days=1))
        if sz_gaps:
            log(f"[国家队] 深市 {len(sz_gaps)} 个交易日存在单只 ETF 缺口，从 {first.date()} 重新回补")
        if first <= today:
            months = pd.period_range(first.to_period("M"), today.to_period("M"), freq="M")
            log(f"[国家队] 深市份额待补 {len(months)} 个月")
            for m in months:
                seg_start = max(first, m.start_time)
                seg_end = min(today, m.end_time)
                try:
                    frames.append(
                        with_retry(lambda a=seg_start, b=seg_end: _szse_shares(a, b, sz_codes))
                    )
                except Exception as exc:  # noqa: BLE001
                    failed.append(f"shares_sz@{m}({type(exc).__name__})")
                    log(f"[国家队] 深市 {m} 失败：{type(exc).__name__} {str(exc)[:60]}")
                time.sleep(0.05)

    fresh = [f for f in frames if not f.empty]
    if not fresh:
        log("[国家队] 份额无新增")
        return 0, failed
    out = _normalize_shares(pd.concat(fresh, ignore_index=True))
    store.market.register_dataset("nt_shares", "国家队ETF份额", "input", provider="沪深交易所", frequency="daily")
    total = 0
    for code, sub in out.groupby("code"):
        name = str(sub["name"].dropna().iloc[-1]) if sub["name"].notna().any() else ""
        market = str(sub["market"].iloc[-1])
        total += store.market.upsert_series("nt_shares", str(code), sub, ["shares"], name=name, meta={"market": market})
    log(f"[国家队] 份额新增 {len(out)} 行，最新 {out['date'].max().date()}")
    return total, failed


def _recent_standard_periods(today: Any = None, count: int = 2) -> list[str]:
    """按披露截止日推导最近已披露的标准报告期，补齐上游页面漏列的期末。"""
    ref = (pd.Timestamp.today() if today is None else pd.Timestamp(today)).date()
    candidate: list[str] = []
    for year in (ref.year, ref.year - 1):
        for month_day in ("06-30", "12-31"):
            period = f"{year}-{month_day}"
            if disclosure_deadline(pd.Timestamp(period).date()) <= ref:
                candidate.append(period)
    return sorted(set(candidate), reverse=True)[:count]


def _holder_periods(code: str) -> list[str]:
    r = http_get(
        HOLDER_PAGE,
        params={"symbol": code},
        headers={"Referer": f"{HOLDER_PAGE}?symbol={code}"},
        timeout=25,
    )
    r.encoding = r.apparent_encoding or "utf-8"
    found = set(re.findall(r'<option value="(\d{4}-\d{2}-\d{2})"', r.text))
    # 新浪页面 option 可能滞后于接口实际已披露的最新报告期；合并按截止日推导的
    # 最近标准期，由上层实际请求接口验证，空响应仍按失败上报。
    found.update(_recent_standard_periods())
    return sorted(found, reverse=True)


def _holder_rows(code: str, period: str) -> list[dict[str, Any]]:
    r = http_get(
        HOLDER_API,
        params={"symbol": code, "date": period},
        headers={"Referer": f"{HOLDER_PAGE}?symbol={code}"},
        timeout=25,
    )
    data = ((r.json() or {}).get("result") or {}).get("data") or []
    rows = []
    for x in data:
        name = str(x.get("cyrmc") or "").strip()
        rows.append(
            {
                "code": code,
                "period": period,
                "holder": name,
                "shares": pd.to_numeric(x.get("cyfe"), errors="coerce"),
                "pct": pd.to_numeric(x.get("zfeb"), errors="coerce"),
                "group": classify_holder(name),
            }
        )
    return rows


def _parse_year(token: str) -> int | None:
    """把年份 token（阿拉伯数字或二0二五/二〇二五等中文数字）归一为整数。"""
    digits: list[str] = []
    for ch in str(token or ""):
        if "0" <= ch <= "9":
            digits.append(ch)
        elif ch in _CN_YEAR_DIGITS:
            digits.append(_CN_YEAR_DIGITS[ch])
        elif ch in "０１２３４５６７８９":
            digits.append(str("０１２３４５６７８９".index(ch)))
        else:
            return None
    if len(digits) != 4:
        return None
    year = int("".join(digits))
    return year if 1990 <= year <= 2100 else None


def parse_report_period(title: str) -> str | None:
    """从基金年度/中期/半年度报告标题解析报告期末日；季报与其他公告返回 None。"""
    match = _PERIOD_TITLE.search(str(title or ""))
    if not match:
        return None
    year = _parse_year(match.group(1))
    if year is None:
        return None
    kind = match.group(2)
    return f"{year}-12-31" if kind == "年度" else f"{year}-06-30"


def _is_standard_period(period: Any) -> bool:
    return str(period)[5:10] in ("06-30", "12-31")


def parse_report_publish_dates(payload: Any, periods: list[str] | None = None) -> dict[str, str]:
    """东财基金公告列表 -> {报告期: 实际公告日}。同一报告期取最早公告日。"""
    data = payload.get("Data") if isinstance(payload, dict) else payload
    wanted = set(periods or [])
    out: dict[str, str] = {}
    for item in data or []:
        if not isinstance(item, dict):
            continue
        period = parse_report_period(str(item.get("TITLE") or ""))
        published = str(item.get("PUBLISHDATE") or "")[:10]
        if not period or not published:
            continue
        if wanted and period not in wanted:
            continue
        if period not in out or published < out[period]:
            out[period] = published
    return out


def _holder_publish_dates(code: str, periods: list[str]) -> dict[str, str]:
    """获取指定报告期的实际公告日；持续翻页直到目标标准期齐全或列表结束。

    找不到的标准报告期由调用方显式记为失败（不回退法定截止日而不告警）；
    非标准期（如基金转型临时披露日）没有对应定期报告，不期待公告日。
    """
    out: dict[str, str] = {}
    standard_target = {str(p) for p in periods if _is_standard_period(p)}
    if not periods:
        return out
    for page in range(1, ANNOUNCEMENT_MAX_PAGES + 1):
        throttle(ANNOUNCEMENT_RATE)
        response = http_get(
            ANNOUNCEMENT_API,
            params={"fundcode": code, "pageIndex": page, "pageSize": ANNOUNCEMENT_PAGE_SIZE, "type": 3},
            headers={"Referer": f"https://fundf10.eastmoney.com/jjgg_{code}.html"},
            timeout=20,
            retries=2,
        )
        payload = response.json() or {}
        err_code = payload.get("ErrCode")
        if err_code not in (0, None):
            raise RuntimeError(f"公告接口错误 ErrCode={err_code}: {payload.get('ErrMsg') or ''}")
        rows = payload.get("Data") or []
        out.update(parse_report_publish_dates(payload, periods))
        remaining = standard_target - set(out)
        if not rows or len(rows) < ANNOUNCEMENT_PAGE_SIZE or not remaining:
            break
    return out


def publish_value_to_date(value: Any) -> str | None:
    """库内 publish_date 字段（YYYYMMDD 数值或日期串）-> YYYY-MM-DD；非法值返回 None。"""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    try:
        numeric = int(float(value))
    except (TypeError, ValueError):
        day = pd.to_datetime(value, errors="coerce")
    else:
        day = pd.to_datetime(str(numeric), format="%Y%m%d", errors="coerce")
    return None if pd.isna(day) else str(day.date())


def _stored_publish_dates(store: Store) -> dict[str, dict[str, str]]:
    """读取已落库的实际公告日映射：{code: {period: YYYY-MM-DD}}。"""
    long = store.market.load_series(HOLDER_REPORTS_DATASET, fields=["publish_date"])
    out: dict[str, dict[str, str]] = {}
    if long.empty:
        return out
    for _, row in long.iterrows():
        day = publish_value_to_date(row["value"])
        if not day:
            continue
        out.setdefault(str(row["ref"]), {})[str(pd.Timestamp(row["date"]).date())] = day
    return out


def _report_meta_frame(
    rows: list[dict[str, Any]], period: str, publish_date: str | None
) -> pd.DataFrame:
    """报告期 -> 可用日/汇总元数据；release_date 与 publish_date 成对一致。

    实际公告日已知时 release_date=publish_date；未知时 release_date 退化为法定
    披露截止日上界且不写 publish_date，避免二者矛盾。
    """
    period_ts = pd.Timestamp(period)
    actual = pd.Timestamp(publish_date).normalize() if publish_date else None
    available = actual if actual is not None else pd.Timestamp(disclosure_deadline(period_ts.date()))
    recognized = [r for r in rows if classify_holder(str(r.get("holder") or ""))]
    nt_shares = sum(float(r["shares"]) for r in recognized if pd.notna(r.get("shares")))
    nt_pct = sum(float(r["pct"]) for r in recognized if pd.notna(r.get("pct")))
    return pd.DataFrame(
        [
            {
                "date": period_ts,
                "release_date": available,
                "top10_count": len(rows),
                "nt_holder_count": len(recognized),
                "nt_shares": nt_shares,
                "nt_pct": nt_pct,
                "publish_date": (
                    int(actual.strftime("%Y%m%d")) if actual is not None else float("nan")
                ),
            }
        ]
    )


def fetch_holders(store: Store, config: ConfigView, *, force: bool = False) -> tuple[int, list[str]]:
    """定期报告前十大持有人；只补抓数据库里没有的 (代码, 报告期)。

    - 公告实际公告日优先取东财公告接口；接口失败或解析不到标准报告期公告日时
      保留库内已有实际公告日，不降级覆盖，并把缺失的标准报告期记为失败。
    - 持有人响应行数少于库内同报告期行数时视为疑似截断：按 holder 主键差量合并，
      不删除旧行；只有完整响应才整期替换。
    """
    items = pool(config)
    periods_wanted = int(_cfg(config).get("holder_periods", 6))
    cached = store.market.load_nt_holders()
    have = set(zip(cached["code"], cached["period"], strict=True)) if not cached.empty else set()
    existing_counts = (
        cached.groupby(["code", "period"]).size().to_dict() if not cached.empty else {}
    )
    stored_publish = _stored_publish_dates(store)
    name_of = {str(item["code"]): str(item.get("name") or "") for item in items}
    rows: list[dict[str, Any]] = []
    failed: list[str] = []
    wanted: dict[str, list[str]] = {}
    publish_map: dict[tuple[str, str], str] = {}
    for item in items:
        code = str(item["code"])
        try:
            periods = _holder_periods(code)[:periods_wanted]
        except Exception as exc:  # noqa: BLE001
            failed.append(f"{code}({type(exc).__name__})")
            continue
        if not periods:
            # 页面没有报告期选项说明上游改版或被拦截，不能静默当成“无新增”。
            failed.append(f"{code}(无报告期)")
            continue
        wanted[code] = periods
        announcement_ok = True
        try:
            pub = _holder_publish_dates(code, periods)
        except Exception as exc:  # noqa: BLE001
            pub = {}
            announcement_ok = False
            failed.append(f"{code}@announcement({type(exc).__name__})")
            log(f"[国家队] {code} 公告日抓取失败：{type(exc).__name__}（保留已有元数据）")
        for period, day in pub.items():
            publish_map[(code, period)] = day
        if announcement_ok:
            missing_standard = [
                p for p in periods if _is_standard_period(p) and p not in pub
            ]
            for period in missing_standard:
                failed.append(f"{code}@{period}(公告日缺失)")
            if missing_standard:
                log(f"[国家队] {code} 有 {len(missing_standard)} 个标准报告期未解析到公告日")
        for period in periods:
            if not force and (code, period) in have:
                continue
            try:
                period_rows = _holder_rows(code, period)
            except Exception as exc:  # noqa: BLE001
                failed.append(f"{code}@{period}({type(exc).__name__})")
                continue
            if not period_rows:
                failed.append(f"{code}@{period}(空持有人列表)")
                continue
            rows.extend(period_rows)
            time.sleep(0.03)
    total = 0
    if rows:
        fresh = pd.DataFrame(rows)[HOLDER_COLUMNS].drop_duplicates(
            ["code", "period", "holder"], keep="last"
        )
        replace_keys: set[tuple[str, str]] = set()
        for (code, period), group in fresh.groupby(["code", "period"]):
            key = (str(code), str(period))
            existing = int(existing_counts.get(key, 0))
            if len(group) >= existing:
                replace_keys.add(key)
            else:
                failed.append(f"{code}@{period}(疑似部分响应 {len(group)}<{existing})")
                log(f"[国家队] {code}@{period} 仅返回 {len(group)}/<{existing} 行，按差量合并，不删除旧行")
        total = store.market.upsert_nt_holders(fresh, replace_keys=replace_keys)
    # 报告期元数据：保留已有实际公告日，只覆盖为本次拿到的公告日；release_date 与
    # publish_date 成对写入。整代码替换保证旧库中不一致的字段被清理。
    all_holders = store.market.load_nt_holders()
    if not all_holders.empty:
        store.market.register_dataset(
            HOLDER_REPORTS_DATASET,
            "ETF定期报告持有人可用日与汇总",
            "derived",
            provider="基金定期报告",
            frequency="半年 / 年度",
            notes=(
                "date=报告期末；release_date=最早可用日：优先取东财公告接口的实际公告日，"
                "取不到时退化为法定披露截止日上界；publish_date 仅在实际公告日已知时写入（YYYYMMDD），"
                "与 release_date 成对一致；公告接口失败时保留已有实际公告日"
            ),
        )
        merged_publish: dict[str, dict[str, str]] = {
            code: dict(periods) for code, periods in stored_publish.items()
        }
        for (code, period), day in publish_map.items():
            merged_publish.setdefault(code, {})[period] = day
        for code in sorted(set(all_holders["code"].astype(str))):
            sub_code = all_holders[all_holders["code"].astype(str) == code]
            frames: list[pd.DataFrame] = []
            for period, group in sub_code.groupby("period"):
                period_s = str(period)
                frames.append(
                    _report_meta_frame(
                        group.to_dict("records"),
                        period_s,
                        merged_publish.get(code, {}).get(period_s),
                    )
                )
            if not frames:
                continue
            frame = pd.concat(frames, ignore_index=True)
            store.market.replace_series(
                HOLDER_REPORTS_DATASET,
                code,
                frame,
                HOLDER_REPORT_FIELDS,
                name=name_of.get(code, ""),
                meta={"release_date_basis": "actual_publish_date_if_known_else_statutory_deadline"},
            )
    if not rows:
        log("[国家队] 持有人无新增")
        return total, failed
    msg = f"[国家队] 持有人新增 {total} 行"
    if failed:
        msg += f"；失败 {len(failed)} 项"
    log(msg)
    return total, failed


def refresh(store: Store, config: ConfigView, *, force: bool = False) -> dict[str, Any]:
    """依次刷新价格/份额/持有人；单步失败不影响后续，但状态不得报全成功。"""
    out: dict[str, Any] = {"counts": {}, "failed": {}}
    for name, dataset, fn in (
        ("prices", "nt_prices", lambda: fetch_prices(store, config, force=force)),
        ("shares", "nt_shares", lambda: fetch_shares(store, config, force=force)),
        ("holders", "nt_holders", lambda: fetch_holders(store, config, force=force)),
    ):
        try:
            count, partial_failures = fn()
            out["counts"][name] = count
            if partial_failures:
                message = f"{len(partial_failures)} 个局部失败：" + ", ".join(partial_failures[:10])
                out["failed"][name] = message
                store.market.log_fetch(dataset, "", "failed", f"{name}: {message}"[:200])
            else:
                # 成功也要写日志：否则历史失败会永久停留在质量清单里。
                store.market.log_fetch(dataset, "", "ok", f"{name}: {count} 条")
        except Exception as exc:  # noqa: BLE001
            out["failed"][name] = f"{type(exc).__name__}: {str(exc)[:200]}"
            log(f"[国家队] {name} 刷新失败：{type(exc).__name__} {str(exc)[:100]}")
            # 失败必须记到真实数据集名下，质量清单才能按数据集定位；旧代码记在
            # 合并源 national_team 上，导致 nt_holders 永远看不到抓取失败。
            store.market.log_fetch(dataset, "", "failed", f"{name}: {str(exc)[:180]}")
    return out
