"""融资融券日频数据（沪深京合计口径）。"""
from __future__ import annotations

import numpy as np
import pandas as pd

from compass.logging import log
from compass.sources.http import http_get
from compass.storage.repositories import Store

COLUMNS = [
    "date",
    "fin_balance",
    "loan_balance",
    "margin_balance",
    "balance_ratio",
    "fin_buy_amt",
    "loan_sell_amt",
    "margin_trade_amt",
    "trade_amt_ratio",
    "security_org_num",
    "operate_dept_num",
    "personal_investor_num",
    "org_investor_num",
    "investor_num",
    "margin_liab_investor_num",
    "total_guarantee",
    "avg_guarantee_ratio",
    "sci_close",
    "sci_change_rate",
]

_FIELD_MAP = {
    "STATISTICS_DATE": "date",
    "FIN_BALANCE": "fin_balance",
    "LOAN_BALANCE": "loan_balance",
    "MARGIN_BALANCE": "margin_balance",
    "BALANCE_RATIO": "balance_ratio",
    "FIN_BUY_AMT": "fin_buy_amt",
    "LOAN_SELL_AMT": "loan_sell_amt",
    "MARGIN_TRADE_AMT": "margin_trade_amt",
    "TRADE_AMT_RATIO": "trade_amt_ratio",
    "SECURITY_ORG_NUM": "security_org_num",
    "OPERATEDEPT_NUM": "operate_dept_num",
    "PERSONAL_INVESTOR_NUM": "personal_investor_num",
    "ORG_INVESTOR_NUM": "org_investor_num",
    "INVESTOR_NUM": "investor_num",
    "MARGINLIAB_INVESTOR_NUM": "margin_liab_investor_num",
    "TOTAL_GUARANTEE": "total_guarantee",
    "AVG_GUARANTEE_RATIO": "avg_guarantee_ratio",
    "SCI_CLOSE_PRICE": "sci_close",
    "SCI_CHANGE_RATE": "sci_change_rate",
}

_REQUIRED = ["date", "margin_balance", "balance_ratio", "trade_amt_ratio"]


def _normalize(df: pd.DataFrame) -> pd.DataFrame:
    out = df.rename(columns=_FIELD_MAP).copy()
    missing = [c for c in _REQUIRED if c not in out.columns]
    if missing:
        raise RuntimeError(f"[两融] 接口缺少核心字段：{missing}")
    for c in COLUMNS:
        if c not in out.columns:
            out[c] = pd.NA
    out["date"] = pd.to_datetime(out["date"], errors="coerce").dt.normalize()
    for c in COLUMNS[1:]:
        out[c] = pd.to_numeric(out[c], errors="coerce")
    return out[COLUMNS].dropna(subset=["date"])


def _fetch_page(since: str, page: int, page_size: int = 500) -> tuple[list[dict], int]:
    url = "https://datacenter-web.eastmoney.com/api/data/v1/get"
    params = {
        "reportName": "RPTA_WEB_MARGIN_DAILYTRADE",
        "columns": "ALL",
        "pageNumber": str(page),
        "pageSize": str(page_size),
        "sortColumns": "STATISTICS_DATE",
        "sortTypes": "-1",
        "filter": f"(STATISTICS_DATE>='{since}')",
    }
    r = http_get(url, params=params, timeout=30, retries=3)
    result = (r.json() or {}).get("result") or {}
    return list(result.get("data") or []), int(result.get("pages") or 1)


def fetch_margin(store: Store, *, force: bool = False, start: str = "2012-09-27") -> int:
    """增量抓取两融日频数据；从最后一个缓存日回看 10 天。"""
    latest = store.market.latest_date("margin")
    since = start if force or not latest else (
        pd.Timestamp(latest) - pd.Timedelta(days=10)
    ).strftime("%Y-%m-%d")
    rows: list[dict] = []
    page = 1
    while True:
        data, pages = _fetch_page(since, page)
        rows.extend(data)
        if page >= pages or not data:
            break
        page += 1
    if not rows:
        raise RuntimeError("[两融] 接口返回空")
    fresh = _normalize(pd.DataFrame(rows))
    fresh = fresh[fresh["date"] >= pd.Timestamp(start)]
    if fresh.empty:
        raise RuntimeError("[两融] 接口没有有效日期")
    store.market.register_dataset(
        "margin", "两融日频（沪深京）", "input", provider="东方财富", frequency="daily"
    )
    total = store.market.upsert_series("margin", "", fresh, COLUMNS[1:], name="两融")
    log(f"[两融] 本次 {len(fresh)} 行，最新 {fresh['date'].max().date()}")
    return total


def fetch_pre_2012() -> pd.DataFrame:
    """用沪深交易所公开的 2010-03 起两融汇总补 2012-09 之前的余额（仅余额字段）。

    东方财富的日频两融明细从 2012-09-27 开始；交易所公开历史到 2010-03-31。
    只补 `fin_balance` / `loan_balance` / `margin_balance`（单位统一为亿元），
    维持担保比例等字段在 2012-09 前没有公开日频来源，保持缺失。
    """
    import akshare as ak

    frames: list[pd.DataFrame] = []
    for name, fn in (("sse", ak.stock_margin_sse_js), ("szse", ak.stock_margin_szse_js)):
        raw = fn()
        if raw is None or raw.empty:
            raise RuntimeError(f"[两融-历史] {name} 返回空")
        raw = raw.copy()
        raw["date"] = pd.to_datetime(raw["日期"], errors="coerce").dt.normalize()
        raw = raw.dropna(subset=["date"])
        for label, field in (("融资余额", "fin_balance"), ("融券余额", "loan_balance"), ("融资融券余额", "margin_balance")):
            vals = pd.to_numeric(raw[label], errors="coerce") / 1e8 if label in raw.columns else np.nan
            raw[field] = vals
        frames.append(raw[["date", "fin_balance", "loan_balance", "margin_balance"]].set_index("date"))
    sse, szse = frames
    # 两所各自缺失的日期不互相顶替：同一天至少有一所数据才合计
    merged = sse.add(szse, fill_value=0.0)
    merged["date"] = merged.index
    merged = merged[merged["date"] < pd.Timestamp("2012-09-27")].reset_index(drop=True)
    return merged.sort_values("date")


def backfill_pre_2012(store: Store) -> int:
    """补写 2010-03 ~ 2012-09 的两融余额到 margin（不覆盖 2012-09 之后的东财明细）。"""
    frame = fetch_pre_2012()
    if frame.empty:
        raise RuntimeError("[两融-历史] 无 2012-09 前的有效数据")
    store.market.register_dataset(
        "margin", "两融日频（沪深京）", "input", provider="东方财富", frequency="daily"
    )
    count = store.market.upsert_series(
        "margin",
        "",
        frame,
        ["fin_balance", "loan_balance", "margin_balance"],
        name="两融",
        meta={"pre_2012_source": "上交所/深交所经 jin10 汇总"},
    )
    log(f"[两融-历史] 补写 {count} 行，{frame['date'].min().date()} ~ {frame['date'].max().date()}")
    return count
