# -*- coding: utf-8 -*-
"""月度回测面板：抓取、拼接、派生与可用性过滤。"""
from __future__ import annotations

import copy
from typing import Any

import numpy as np
import pandas as pd

from core.io import http_get, read_csv, write_csv
from core.paths import DATA
from datasource import sources as fetch
from datasource.validate import validate_treasury_long
import model

LONG_DIR = DATA / "csindex_long"
CS_CODES = ["000300", "000905", "000852", "930955", "H30269"]
DY_CONST = {"000300": 2.5, "000905": 1.5, "000852": 1.2, "930955": 4.5, "H30269": 4.5}
BUCKET_RET = {"overseas": "overseas", "gold": "gold", "commodity": "soybean", "defensive": "defensive"}


def fetch_cs_long(code: str) -> pd.DataFrame:
    cache = LONG_DIR / f"{code}.csv"
    if cache.exists():
        df = read_csv(cache)
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        return df
    url = "https://www.csindex.com.cn/csindex-home/perf/index-perf"
    params = {"indexCode": code, "startDate": "20050101", "endDate": "20991231"}
    r = http_get(url, params=params, timeout=60, retries=3)
    r.encoding = r.apparent_encoding or "utf-8"
    rows = (r.json() or {}).get("data") or []
    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame()
    df["date"] = pd.to_datetime(df["tradeDate"].astype(str), format="%Y%m%d", errors="coerce")
    df["close"] = pd.to_numeric(df.get("close"), errors="coerce")
    df["pe"] = pd.to_numeric(df.get("peg"), errors="coerce")
    df["name"] = df.get("indexNameCn", code)
    out = df[["date", "close", "pe", "name"]].dropna(subset=["date"]).sort_values("date")
    write_csv(out, cache)
    _log(f"[中证长史] {code} {len(out)} 行，{out['date'].min().date()} → {out['date'].max().date()}")
    return out


def fetch_treasury_long() -> pd.DataFrame:
    cache = DATA / "treasury_long.csv"
    if cache.exists():
        df = read_csv(cache)
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        return df
    import akshare as ak

    df = ak.bond_zh_us_yield_em(start_date="20050101")
    df = df.rename(columns={"日期": "date", "中国国债收益率2年": "cn2y", "中国国债收益率10年": "cn10y"})
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    for c in ["cn2y", "cn10y"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    out = df[["date", "cn2y", "cn10y"]].dropna(subset=["date"]).sort_values("date")
    write_csv(out, cache)
    _log(f"[国债长史] {len(out)} 行，{out['date'].min().date()} → {out['date'].max().date()}")
    return out


def fetch_gold() -> pd.DataFrame:
    cache = DATA / "gold.csv"
    if cache.exists():
        df = read_csv(cache)
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        return df
    import akshare as ak

    df = ak.spot_hist_sge()
    df = df.rename(columns={"date": "date", "close": "close"})
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    out = df[["date", "close"]].dropna().sort_values("date")
    write_csv(out, cache)
    _log(f"[黄金] {len(out)} 行，{out['date'].min().date()} → {out['date'].max().date()}")
    return out


def fetch_us_index(symbol: str, name: str) -> pd.DataFrame:
    cache = DATA / f"{name}.csv"
    if cache.exists():
        df = read_csv(cache)
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        return df
    import akshare as ak

    df = ak.index_us_daily_sina(symbol=symbol)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    out = df[["date", "close"]].dropna().sort_values("date")
    write_csv(out, cache)
    _log(f"[美股] {name} {len(out)} 行，{out['date'].min().date()} → {out['date'].max().date()}")
    return out


def to_monthly(df: pd.DataFrame, value: str = "close") -> pd.Series:
    x = df[["date", value]].dropna().copy()
    x["date"] = pd.to_datetime(x["date"])
    x = x.set_index("date").sort_index()
    s = x[value].resample("ME").last()
    s.index = s.index.to_period("M").to_timestamp("M")
    return s


def _patch_pe_with_lg(cs: dict[str, pd.DataFrame]) -> tuple[dict[str, pd.DataFrame], str]:
    """用乐咕静态 PE 补齐 000300 在 2011-06 之前的缺失段。

    中证官网 PE 从 2011-06 才有；主回测若直接用空值会退化成默认 ERP。
    这里只补“中证 PE 起点之前”的区间，之后仍用中证口径，并在结果里注明。
    """
    cache = LONG_DIR / "000300_pe_lg.csv"
    if not cache.exists() or "000300" not in cs:
        return cs, "csindex"
    pe = read_csv(cache)
    if pe.empty:
        return cs, "csindex"
    pe["date"] = pd.to_datetime(pe["date"]).dt.to_period("M").dt.to_timestamp("M")
    col = "static_pe" if "static_pe" in pe.columns else "rolling_pe"
    m = pe[["date", col]].rename(columns={col: "pe_lg"}).dropna().sort_values("date")
    out = {k: v.copy() for k, v in cs.items()}
    x = out["000300"].copy()
    x["date"] = pd.to_datetime(x["date"])
    x = x.sort_values("date")
    x = pd.merge_asof(x, m, on="date", direction="backward")
    first_cs = x.loc[x["pe"].notna(), "date"].min()
    mask = (x["date"] < first_cs) & x["pe"].isna() & x["pe_lg"].notna()
    x.loc[mask, "pe"] = x.loc[mask, "pe_lg"]
    out["000300"] = x[["date", "close", "pe", "name"]].copy()
    return out, "legulegu_static_pe_until_2011-06 + csindex_pe"


def build_panels(
    sw_monthly: pd.DataFrame | None = None,
    sw_file: Path | None = None,
    patch_pe: bool = True,
) -> dict[str, Any]:
    """构建回测面板。

    sw_monthly / sw_file 显式指定申万月度数据源，供回测与研究脚本复用；
    不再通过 monkeypatch fetch.fetch_sw_monthly 传递上下文。
    """
    if sw_monthly is None and sw_file is not None:
        sw_monthly = read_csv(sw_file)
    sw = sw_monthly if sw_monthly is not None else fetch.fetch_sw_monthly(years=20)
    sw = sw.copy()
    sw["date"] = pd.to_datetime(sw["date"]).dt.to_period("M").dt.to_timestamp("M")
    sw = sw.sort_values(["date", "code"])
    cs = {code: fetch_cs_long(code) for code in CS_CODES}
    pe_source = "csindex"
    if patch_pe:
        cs, pe_source = _patch_pe_with_lg(cs)
    treasury = fetch_treasury_long()
    validate_treasury_long(treasury)
    gold = fetch_gold()
    spx = fetch_us_index(".INX", "spx")
    ndx = fetch_us_index(".NDX", "ndx")

    sw_close = sw.pivot_table(index="date", columns="code", values="close").sort_index()
    sw_close.index = sw_close.index.to_period("M").to_timestamp("M")
    sw_dy = sw.pivot_table(index="date", columns="code", values="dy").sort_index()
    sw_dy.index = sw_dy.index.to_period("M").to_timestamp("M")
    sw_ret = sw_close.pct_change() + sw_dy.shift(1) / 100.0 / 12.0

    cs_ret = {}
    for code, df in cs.items():
        s = to_monthly(df, "close")
        cs_ret[code] = s.pct_change() + DY_CONST[code] / 100.0 / 12.0

    tr = treasury.copy()
    tr["date"] = pd.to_datetime(tr["date"])
    tr = tr.set_index("date").sort_index().resample("ME").last()
    tr.index = tr.index.to_period("M").to_timestamp("M")
    y2 = tr["cn2y"]
    short_ret = y2 / 100.0 / 12.0 - 1.0 * (y2.diff() / 100.0)
    money_ret = y2 / 100.0 / 12.0
    def_ret = 0.6 * short_ret + 0.4 * money_ret

    spx_ret = to_monthly(spx, "close").pct_change()
    ndx_ret = to_monthly(ndx, "close").pct_change()
    ov = pd.DataFrame({"spx": spx_ret, "ndx": ndx_ret}).sort_index().ffill()
    ov_ret = 0.5 * ov["spx"] + 0.5 * ov["ndx"]
    ov_ret = ov_ret.where(ov["ndx"].notna(), ov["spx"])

    gold_ret = to_monthly(gold, "close").pct_change()
    soy_ret = to_monthly(fetch.fetch_soybean(), "close").pct_change()

    all_dates = sw_close.index
    ret = pd.DataFrame(index=all_dates)
    for code in sw_ret.columns:
        ret[f"sw:{code}"] = sw_ret[code]
    for code in cs_ret:
        ret[f"cs:{code}"] = cs_ret[code]
    ret["overseas"] = ov_ret
    ret["spx"] = spx_ret
    ret["defensive"] = def_ret
    ret["gold"] = gold_ret
    ret["soybean"] = soy_ret
    ret = ret.reindex(all_dates)
    # 黄金 2016 年前没有数据，用货币收益代替；其他缺口用 0
    ret["gold"] = ret["gold"].fillna(money_ret.reindex(all_dates))
    ret = ret.fillna(0.0)

    return {
        "sw": sw,
        "sw_close": sw_close,
        "sw_first": sw.groupby("code")["date"].min(),
        "cs": cs,
        "cs_ret": cs_ret,
        "cs_first": {code: df["date"].min() for code, df in cs.items() if not df.empty},
        "treasury": treasury,
        "ret": ret,
        "money_ret": money_ret,
        "def_ret": def_ret,
        "all_dates": all_dates,
        "pe_source": pe_source,
    }


# ---------------------------------------------------------------------------
# 每期重建组合
# ---------------------------------------------------------------------------
def available_refs(sw_slice: pd.DataFrame, cs_slice: dict[str, pd.DataFrame]) -> set[str]:
    refs = {f"sw:{c}" for c in sw_slice["code"].astype(str).unique()}
    for code, df in cs_slice.items():
        if not df.empty:
            refs.add(f"cs:{code}")
    return refs


def filter_config(config: dict, refs: set[str]) -> dict:
    cfg = copy.deepcopy(config)
    for b in cfg["buckets"]:
        b["members"] = [m for m in b.get("members", []) if m["ref"] in refs]
    cfg["instruments"] = [
        i for i in cfg["instruments"]
        if (not i.get("ref")) or i["ref"] in refs
    ]
    return cfg



def erp_panel(panels: dict) -> pd.Series:
    """沪深300 股权风险溢价：1/PE - 10Y 国债（%）。"""
    cs = panels["cs"]["000300"].copy()
    cs["date"] = pd.to_datetime(cs["date"])
    pe = cs.set_index("date")["pe"].resample("ME").last()
    tr = panels["treasury"].copy()
    tr["date"] = pd.to_datetime(tr["date"])
    y10 = tr.set_index("date")["cn10y"].resample("ME").last()
    df = pd.DataFrame({"pe": pe, "y10": y10}).ffill()
    return model.erp_series(df["pe"], df["y10"])


