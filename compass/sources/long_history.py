"""长历史快照：中证长史、国债、黄金、美股、豆粕、乐咕 PE。"""
from __future__ import annotations

import pandas as pd

from compass.config import Config
from compass.engine.panels import CS_CODES
from compass.logging import log
from compass.sources.http import http_get
from compass.sources.legulegu import load_lg_pe
from compass.storage.repositories import Store


def _cs_long(code: str) -> pd.DataFrame:
    url = "https://www.csindex.com.cn/csindex-home/perf/index-perf"
    params = {"indexCode": code, "startDate": "20050101", "endDate": "20991231"}
    r = http_get(url, params=params, timeout=60, retries=3)
    r.encoding = r.apparent_encoding or "utf-8"
    rows = (r.json() or {}).get("data") or []
    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError(f"[中证长史] {code} 接口返回空")
    df["date"] = pd.to_datetime(df["tradeDate"].astype(str), format="%Y%m%d", errors="coerce")
    df["close"] = pd.to_numeric(df.get("close"), errors="coerce")
    df["pe"] = pd.to_numeric(df.get("peg"), errors="coerce")
    return df[["date", "close", "pe"]].dropna(subset=["date"]).sort_values("date")


def _treasury_long() -> pd.DataFrame:
    import akshare as ak

    df = ak.bond_zh_us_yield_em(start_date="20050101")
    df = df.rename(columns={"日期": "date", "中国国债收益率2年": "cn2y", "中国国债收益率10年": "cn10y"})
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    for c in ("cn2y", "cn10y"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df[["date", "cn2y", "cn10y"]].dropna(subset=["date"]).sort_values("date")


def _gold() -> pd.DataFrame:
    import akshare as ak

    df = ak.spot_hist_sge().rename(columns={"date": "date", "close": "close"})
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    return df[["date", "close"]].dropna().sort_values("date")


def _us_index(symbol: str) -> pd.DataFrame:
    import akshare as ak

    df = ak.index_us_daily_sina(symbol=symbol)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    return df[["date", "close"]].dropna().sort_values("date")


def _soybean() -> pd.DataFrame:
    import akshare as ak

    df = ak.futures_main_sina(symbol="M0").rename(columns={"日期": "date", "收盘价": "close"})
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    return df[["date", "close"]].dropna().sort_values("date")


def refresh_long(store: Store, config: Config | None = None) -> dict[str, int]:
    """强制刷新长历史；单源失败不影响其他源。"""
    out: dict[str, int] = {}
    for code in CS_CODES:
        try:
            df = _cs_long(code)
            store.market.register_dataset("cs_index_long", "中证指数长历史", "input", provider="中证指数")
            out[f"cs_index_long/{code}"] = store.market.upsert_series("cs_index_long", code, df, ["close", "pe"], name=code)
        except Exception as exc:  # noqa: BLE001
            log(f"[中证长史] {code} 失败：{exc}")
    tasks = [
        ("treasury_long", "", _treasury_long, ["cn2y", "cn10y"], "国债长历史", "东方财富"),
        ("gold", "", _gold, ["close"], "黄金", "上海黄金交易所"),
        ("spx", "", lambda: _us_index(".INX"), ["close"], "标普500", "新浪财经"),
        ("ndx", "", lambda: _us_index(".NDX"), ["close"], "纳斯达克100", "新浪财经"),
        ("soybean", "", _soybean, ["close"], "豆粕主力连续", "新浪财经"),
    ]
    for dataset, ref, fn, fields, title, provider in tasks:
        try:
            df = fn()
            store.market.register_dataset(dataset, title, "input", provider=provider)
            out[dataset] = store.market.upsert_series(dataset, ref, df, fields)
        except Exception as exc:  # noqa: BLE001
            log(f"[{title}] 刷新失败：{exc}")
    try:
        out["legulegu_pe"] = len(load_lg_pe(refresh=True, store=store))
    except Exception as exc:  # noqa: BLE001
        log(f"[乐咕] 刷新失败：{exc}")
    return out
