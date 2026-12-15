"""中证指数历史与股息率。"""
from __future__ import annotations

import pandas as pd

from compass.sources.http import http_get
from compass.storage.repositories import Store

# 中证 index-perf 接口的滚动市盈率字段名是 peg（历史约定，不是 PEG 指标）。
REQUIRED_FIELDS = ("tradeDate", "close", "peg")


def refresh_history(store: Store, code: str, *, start: str = "20140101") -> int:
    url = "https://www.csindex.com.cn/csindex-home/perf/index-perf"
    params = {"indexCode": code, "startDate": start, "endDate": "20991231"}
    r = http_get(url, params=params, timeout=60, retries=3)
    r.encoding = r.apparent_encoding or "utf-8"
    rows = (r.json() or {}).get("data") or []
    if not rows:
        raise RuntimeError(f"[中证] {code} 无数据")
    df = pd.DataFrame(rows)
    missing = [name for name in REQUIRED_FIELDS if name not in df.columns]
    if missing:
        # 缺列时 pd.to_numeric(df.get(...)) 会得到整列 NaN，静默写 0 行 PE，
        # 让 ERP 与时效检查都看不到缺口。这里必须直接失败。
        raise RuntimeError(
            f"[中证] {code} 返回缺少字段 {missing}（实际字段 {sorted(map(str, df.columns))}），"
            "拒绝写入全空 PE；请检查接口字段是否改名"
        )
    df["date"] = pd.to_datetime(df["tradeDate"].astype(str), format="%Y%m%d", errors="coerce")
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    df["pe"] = pd.to_numeric(df["peg"], errors="coerce")
    df = df[["date", "close", "pe"]].dropna(subset=["date"]).sort_values("date")
    store.market.register_dataset("cs_index", "中证指数历史", "input", provider="中证指数", frequency="daily")
    return store.market.upsert_series("cs_index", code, df, ["close", "pe"], name=code)


def refresh_dividend(store: Store, code: str) -> int:
    import akshare as ak

    df = ak.index_value_csindex(symbol=code)
    if df is None or df.empty:
        raise RuntimeError(f"[中证股息] {code} 返回空")
    df = df.rename(
        columns={"日期": "date", "市盈率1": "pe1", "市盈率2": "pe2", "股息率1": "dy1", "股息率2": "dy2"}
    )
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    for c in ("pe1", "pe2", "dy1", "dy2"):
        df[c] = pd.to_numeric(df.get(c), errors="coerce")
    df = df[["date", "pe1", "pe2", "dy1", "dy2"]].dropna(subset=["date"]).sort_values("date")
    store.market.register_dataset("cs_dividend", "中证指数股息率", "input", provider="中证指数", frequency="daily")
    return store.market.upsert_series("cs_dividend", code, df, ["pe1", "pe2", "dy1", "dy2"])
