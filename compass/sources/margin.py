"""融资融券日频数据（沪深京合计口径）。"""
from __future__ import annotations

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
