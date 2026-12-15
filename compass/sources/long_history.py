"""长历史快照：中证长史、国债、黄金、美股、豆粕、乐咕 PE。"""
from __future__ import annotations

import pandas as pd

from compass.config import Config
from compass.domain.universes import cs_codes_from_config
from compass.logging import log
from compass.sources.csindex import REQUIRED_FIELDS, _extract_pe
from compass.sources.http import http_get
from compass.sources.legulegu import load_lg_pe
from compass.storage.repositories import Store

CS_LONG_DATASET = "cs_index_long"


def _cs_long(code: str) -> pd.DataFrame:
    url = "https://www.csindex.com.cn/csindex-home/perf/index-perf"
    params = {"indexCode": code, "startDate": "20050101", "endDate": "20991231"}
    r = http_get(url, params=params, timeout=60, retries=3)
    r.encoding = r.apparent_encoding or "utf-8"
    rows = (r.json() or {}).get("data") or []
    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError(f"[中证长史] {code} 接口返回空")
    missing = [name for name in REQUIRED_FIELDS if name not in df.columns]
    if missing:
        # 缺日期/收盘价会让序列整列为空却照常返回行数，回测只会看到“没有数据”。
        raise RuntimeError(
            f"[中证长史] {code} 返回缺少字段 {missing}（实际字段 {sorted(map(str, df.columns))}），"
            "拒绝写入空序列；请检查接口字段是否改名"
        )
    df["date"] = pd.to_datetime(df["tradeDate"].astype(str), format="%Y%m%d", errors="coerce")
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    pe = _extract_pe(df, code, label="[中证长史]")
    df["pe"] = pe if pe is not None else float("nan")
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


LONG_ASSETS: dict[str, dict] = {
    "gold": {"title": "黄金", "provider": "上海黄金交易所", "ref": "", "fields": ["close"], "name": "黄金", "fn": _gold},
    "spx": {
        "title": "标普500",
        "provider": "新浪财经",
        "ref": "",
        "fields": ["close"],
        "name": "标普500",
        "fn": lambda: _us_index(".INX"),
    },
    "ndx": {
        "title": "纳斯达克100",
        "provider": "新浪财经",
        "ref": "",
        "fields": ["close"],
        "name": "纳斯达克100",
        "fn": lambda: _us_index(".NDX"),
    },
    "soybean": {
        "title": "豆粕主力连续",
        "provider": "新浪财经",
        "ref": "",
        "fields": ["close"],
        "name": "豆粕主力连续",
        "fn": _soybean,
    },
    "treasury_long": {
        "title": "国债长历史",
        "provider": "东方财富",
        "ref": "",
        "fields": ["cn2y", "cn10y"],
        "name": "国债长历史",
        "fn": _treasury_long,
    },
}


def refresh_long(store: Store, config: Config | None = None) -> dict[str, int]:
    """强制刷新长历史；单源失败不影响其他源。"""
    out: dict[str, int] = {}
    for code in configured_cs_codes(config):
        try:
            out[f"cs_index_long/{code}"] = refresh_cs_long(store, code)
        except Exception as exc:  # noqa: BLE001
            log(f"[中证长史] {code} 失败：{exc}")
    for dataset, spec in LONG_ASSETS.items():
        try:
            out[dataset] = refresh_asset(store, dataset)
        except Exception as exc:  # noqa: BLE001
            log(f"[{spec['title']}] 刷新失败：{exc}")
    try:
        out["legulegu_pe"] = len(load_lg_pe(refresh=True, store=store, raise_on_failure=True))
    except Exception as exc:  # noqa: BLE001
        log(f"[乐咕] 刷新失败：{exc}")
    return out


def configured_cs_codes(config: Config | dict | None = None) -> list[str]:
    """长历史中证代码：配置里的 cs 成员与默认长历史代码的并集。"""
    raw = config.raw if isinstance(config, Config) else config
    return cs_codes_from_config(raw)


def refresh_cs_long(store: Store, code: str) -> int:
    """刷新单个中证指数长历史；失败直接抛出，由调用方记失败状态。"""
    df = _cs_long(code)
    store.market.register_dataset(CS_LONG_DATASET, "中证指数长历史", "input", provider="中证指数")
    return store.market.upsert_series(CS_LONG_DATASET, code, df, ["close", "pe"], name=code)


def refresh_asset(store: Store, dataset: str) -> int:
    """刷新单条非中证长历史（黄金/标普/纳指/豆粕/国债）。"""
    spec = LONG_ASSETS[dataset]
    df = spec["fn"]()
    store.market.register_dataset(dataset, spec["title"], "input", provider=spec["provider"])
    return store.market.upsert_series(dataset, spec["ref"], df, spec["fields"], name=spec["name"])
