"""长历史行情：中证指数（cs_index，2005 起）、黄金、标普500、纳指100 与乐咕 PE。

v7 合并后不再有 cs_index_long / treasury_long / etf_real / soybean 数据集：
- 中证长历史直接写入 `cs_index`（与 csindex.refresh_history 共用同一数据集）
- 国债长历史由 treasury.refresh 统一维护 `treasury`
"""
from __future__ import annotations

import pandas as pd

from compass.domain.types import ConfigView
from compass.logging import log
from compass.sources.csindex import (
    CSINDEX_HEADERS,
    CSINDEX_HOST_INTERVAL,
    REQUIRED_FIELDS,
    _extract_pe,
    pseudo_row_mask,
)
from compass.sources.http import http_get
from compass.sources.legulegu import load_lg_pe
from compass.storage.repositories import Store

CS_LONG_DATASET = "cs_index"
CS_LONG_BASE_DATE = "2005-01-01"
# 综合赔率研究的主口径指数：中证全指（全A）。由刷新编排单独调用。
ODDS_INDEXES = ("000985",)


def _cs_long(code: str, *, start: str = "20050101") -> pd.DataFrame:
    url = "https://www.csindex.com.cn/csindex-home/perf/index-perf"
    params = {"indexCode": code, "startDate": start, "endDate": "20991231"}
    r = http_get(
        url, params=params, timeout=60, retries=4,
        headers=CSINDEX_HEADERS, host_interval=CSINDEX_HOST_INTERVAL,
    )
    r.encoding = r.apparent_encoding or "utf-8"
    rows = (r.json() or {}).get("data") or []
    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError(f"[中证长史] {code} 接口返回空")
    missing = [name for name in REQUIRED_FIELDS if name not in df.columns]
    if missing:
        raise RuntimeError(
            f"[中证长史] {code} 返回缺少字段 {missing}（实际字段 {sorted(map(str, df.columns))}），"
            "拒绝写入空序列；请检查接口字段是否改名"
        )
    df["date"] = pd.to_datetime(df["tradeDate"].astype(str), format="%Y%m%d", errors="coerce")
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    df["amount"] = pd.to_numeric(df.get("tradingValue"), errors="coerce")
    pe = _extract_pe(df, code, label="[中证长史]")
    df["pe"] = pe if pe is not None else float("nan")
    return df[["date", "close", "pe", "amount"]].dropna(subset=["date"]).sort_values("date")


def _gold() -> pd.DataFrame:
    """黄金长历史：优先上金所现货，TLS 不可用时降级新浪沪金主力连续（AU0）。"""
    import akshare as ak

    errors: list[str] = []
    try:
        raw = ak.spot_hist_sge()
        if raw is not None and not raw.empty:
            df = raw.rename(columns={"date": "date", "close": "close"})
            df["date"] = pd.to_datetime(df["date"], errors="coerce")
            df["close"] = pd.to_numeric(df["close"], errors="coerce")
            out = df[["date", "close"]].dropna().sort_values("date")
            if not out.empty:
                return out
        errors.append("上金所现货返回空")
    except Exception as exc:  # noqa: BLE001
        errors.append(f"上金所现货={type(exc).__name__}")
    try:
        raw = ak.futures_main_sina(symbol="AU0")
        if raw is not None and not raw.empty:
            df = raw.rename(columns={"日期": "date", "收盘价": "close"})
            df["date"] = pd.to_datetime(df["date"], errors="coerce")
            df["close"] = pd.to_numeric(df["close"], errors="coerce")
            out = df[["date", "close"]].dropna().sort_values("date")
            if not out.empty:
                log(f"[黄金] 上金所不可用（{errors[-1]}），降级新浪财经沪金主力连续 AU0：{len(out)} 行")
                return out
        errors.append("新浪沪金主力返回空")
    except Exception as exc:  # noqa: BLE001
        errors.append(f"新浪沪金主力={type(exc).__name__}")
    raise RuntimeError(f"[黄金] 可用来源均失败：{'; '.join(errors)}")


def _us_index(symbol: str) -> pd.DataFrame:
    import akshare as ak

    df = ak.index_us_daily_sina(symbol=symbol)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    return df[["date", "close"]].dropna().sort_values("date")


LONG_ASSETS: dict[str, dict] = {
    "gold": {
        "title": "黄金", "provider": "上海黄金交易所 / 新浪财经（沪金主力连续 AU0）",
        "ref": "", "fields": ["close"], "name": "黄金", "fn": _gold,
    },
    "spx": {
        "title": "标普500", "provider": "新浪财经",
        "ref": "", "fields": ["close"], "name": "标普500", "fn": lambda: _us_index(".INX"),
    },
    "ndx": {
        "title": "纳斯达克100", "provider": "新浪财经",
        "ref": "", "fields": ["close"], "name": "纳斯达克100", "fn": lambda: _us_index(".NDX"),
    },
}


def configured_cs_codes(config: ConfigView | dict | None = None) -> list[str]:
    """长历史中证代码：核心配置引用的中证指数 + 赔率研究主口径 000985。"""
    codes: set[str] = set(ODDS_INDEXES)
    if config is None:
        try:
            from compass.config import load_config

            config = load_config()
        except Exception:  # noqa: BLE001
            config = {}
    if hasattr(config, "cs_codes"):
        codes.update(str(code) for code in config.cs_codes)
    else:
        raw = config if isinstance(config, dict) else {}
        for ins in raw.get("instruments") or []:
            ref = str(ins.get("ref") or "")
            if ref.startswith("cs:"):
                codes.add(ref.split(":", 1)[1])
        for exposure in (raw.get("research") or {}).get("cs_research_codes") or []:
            codes.add(str(exposure))
    return sorted(c for c in codes if c)


def refresh_cs_long(store: Store, code: str) -> int:
    """刷新单个中证指数长历史；已有历史时只拉取最近一段做增量覆盖。"""
    latest = store.market.latest_date(CS_LONG_DATASET, code)
    if latest:
        start = (pd.Timestamp(latest) - pd.Timedelta(days=7)).strftime("%Y%m%d")
        df = _cs_long(code, start=start)
    else:
        df = _cs_long(code)
    pseudo = pseudo_row_mask(df, protect_dates={CS_LONG_BASE_DATE})
    if bool(pseudo.any()):
        log(f"[中证长史] {code} 过滤 {int(pseudo.sum())} 行非交易日伪行")
        df = df.loc[~pseudo].copy()
    store.market.register_dataset(
        CS_LONG_DATASET, "中证指数长历史（行情与 PE）", "input", provider="中证指数 / 历史归档"
    )
    return store.market.upsert_series(CS_LONG_DATASET, code, df, ["close", "pe", "amount"], name=code)


def refresh_asset(store: Store, dataset: str) -> int:
    spec = LONG_ASSETS[dataset]
    df = spec["fn"]()
    store.market.register_dataset(dataset, spec["title"], "input", provider=spec["provider"])
    return store.market.upsert_series(dataset, spec["ref"], df, spec["fields"], name=spec["name"])


def refresh_long(store: Store, config: ConfigView | None = None) -> dict[str, int]:
    """强制刷新长历史；单源失败不影响其他源。"""
    out: dict[str, int] = {}
    for code in configured_cs_codes(config):
        try:
            out[f"{CS_LONG_DATASET}/{code}"] = refresh_cs_long(store, code)
        except Exception as exc:  # noqa: BLE001
            log(f"[中证长史] {code} 失败：{exc}")
    for dataset in LONG_ASSETS:
        try:
            out[dataset] = refresh_asset(store, dataset)
        except Exception as exc:  # noqa: BLE001
            log(f"[{LONG_ASSETS[dataset]['title']}] 刷新失败：{exc}")
    try:
        out["legulegu_pe"] = len(load_lg_pe(refresh=True, store=store, raise_on_failure=True))
    except Exception as exc:  # noqa: BLE001
        log(f"[乐咕] 刷新失败：{exc}")
    return out
