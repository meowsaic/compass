"""长历史快照：中证长史、国债、黄金、美股、豆粕、乐咕 PE。"""
from __future__ import annotations

import time
from typing import Any

import pandas as pd

from compass.domain.types import ConfigView
from compass.domain.universes import cs_codes_from_config
from compass.logging import log
from compass.sources.csindex import (
    CS_LONG_BASE_DATE,
    CSINDEX_HEADERS,
    CSINDEX_HOST_INTERVAL,
    REQUIRED_FIELDS,
    _extract_pe,
    pseudo_row_mask,
)
from compass.sources.http import http_get
from compass.sources.kline import fetch_daily as fetch_kline_daily
from compass.sources.legulegu import load_lg_pe
from compass.storage.repositories import Store

CS_LONG_DATASET = "cs_index_long"
ETF_REAL_DATASET = "etf_real"

# 综合赔率研究的主口径指数：中证全指（全A）。刻意不放进 config 的 cs 成员，
# 避免改变现有面板/回测口径；由刷新编排单独调用。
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
        # 缺日期/收盘价会让序列整列为空却照常返回行数，回测只会看到“没有数据”。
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


def _treasury_long() -> pd.DataFrame:
    import akshare as ak

    df = ak.bond_zh_us_yield_em(start_date="20050101")
    df = df.rename(columns={"日期": "date", "中国国债收益率2年": "cn2y", "中国国债收益率10年": "cn10y"})
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    for c in ("cn2y", "cn10y"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df[["date", "cn2y", "cn10y"]].dropna(subset=["date"]).sort_values("date")


def _gold() -> pd.DataFrame:
    """黄金长历史：优先上金所现货，TLS 不可用时降级新浪沪金主力连续（AU0）。

    两者都是人民币计价黄金（元/克），仅用于黄金长历史对照；降级时在日志中
    明确标注来源。若两者都不可用则抛错，由面板层保持「gold 缺失按契约降级」。
    """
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


def _soybean() -> pd.DataFrame:
    import akshare as ak

    df = ak.futures_main_sina(symbol="M0").rename(columns={"日期": "date", "收盘价": "close"})
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    return df[["date", "close"]].dropna().sort_values("date")


LONG_ASSETS: dict[str, dict] = {
    "gold": {
        "title": "黄金",
        "provider": "上海黄金交易所 / 新浪财经（沪金主力连续 AU0）",
        "ref": "",
        "fields": ["close"],
        "name": "黄金",
        "fn": _gold,
    },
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


def refresh_long(store: Store, config: ConfigView | None = None) -> dict[str, int]:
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
        etf_real = refresh_etf_real(store)
        out["etf_real"] = int((etf_real.get("counts") or {}).get("rows", 0))
        for detail in (etf_real.get("failed") or {}).values():
            log(f"[ETF真实] 部分失败：{detail}")
    except Exception as exc:  # noqa: BLE001
        log(f"[ETF真实] 刷新失败：{exc}")
    try:
        out["legulegu_pe"] = len(load_lg_pe(refresh=True, store=store, raise_on_failure=True))
    except Exception as exc:  # noqa: BLE001
        log(f"[乐咕] 刷新失败：{exc}")
    return out


def configured_cs_codes(config: ConfigView | dict | None = None) -> list[str]:
    """长历史中证代码：配置里的 cs 成员与默认长历史代码的并集。"""
    if config is None or isinstance(config, dict):
        raw = config
    else:
        raw = config.raw
    return cs_codes_from_config(raw)


def refresh_cs_long(store: Store, code: str) -> int:
    """刷新单个中证指数长历史；失败直接抛出，由调用方记失败状态。

    已有历史时只拉取最近一段做增量覆盖，避免每天重复下载 20 年全量数据：
    全量查询体量大又频繁，容易被中证官网 WAF 以 403 限流。
    """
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
    store.market.register_dataset(CS_LONG_DATASET, "中证指数长历史", "input", provider="中证指数")
    return store.market.upsert_series(CS_LONG_DATASET, code, df, ["close", "pe", "amount"], name=code)


def refresh_asset(store: Store, dataset: str) -> int:
    """刷新单条非中证长历史（黄金/标普/纳指/豆粕/国债）。"""
    spec = LONG_ASSETS[dataset]
    df = spec["fn"]()
    store.market.register_dataset(dataset, spec["title"], "input", provider=spec["provider"])
    return store.market.upsert_series(dataset, spec["ref"], df, spec["fields"], name=spec["name"])


def refresh_etf_real(store: Store) -> dict[str, Any]:
    """用备用 K 线源补齐 etf_real 的场内价格序列（仅 ``*_sina`` 结尾的 ref）。

    etf_real 是历史迁移数据：同一代码同时存了 ``*_sina``（场内收盘价）与
    ``*_nav``（净值），两者量纲不同，价格 K 线只能续写 ``*_sina``，绝不能写入
    ``*_nav``；场外基金代码没有交易所 K 线也跳过。只追加库内最新日期之后的
    新行，不覆盖历史归档值。
    """
    out: dict[str, Any] = {"counts": {}, "failed": {}}
    last_by_ref = store.market.latest_dates(ETF_REAL_DATASET)
    targets = sorted(ref for ref in last_by_ref if str(ref).endswith("_sina"))
    out["counts"]["refs"] = len(targets)
    if not targets:
        return out
    rows = 0
    updated = 0
    failed: list[str] = []
    for ref in targets:
        code = str(ref).split("_", 1)[0]
        last = pd.Timestamp(last_by_ref[ref])
        try:
            start = (last + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
            frame = fetch_kline_daily(code, start=start)
        except Exception as exc:  # noqa: BLE001
            failed.append(f"{ref}({type(exc).__name__})")
            continue
        tail = frame[frame["date"] > last][["date", "close"]]
        if tail.empty:
            continue
        rows += store.market.upsert_series(ETF_REAL_DATASET, str(ref), tail, ["close"], name="")
        updated += 1
        time.sleep(0.05)
    out["counts"].update({"updated": updated, "rows": rows})
    if failed:
        out["failed"]["etf_real"] = f"{len(failed)} 个标的失败：" + ", ".join(failed[:8])
    log(f"[ETF真实] 补齐 {updated}/{len(targets)} 条价格序列，新增 {rows} 行")
    return out
