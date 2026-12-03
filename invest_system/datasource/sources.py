# -*- coding: utf-8 -*-
"""数据采集：申万行业、CSI 指数、国债收益率、ETF 行情"""
from __future__ import annotations

import time
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from core.io import (
    http_get,
    now_str,
    parse_tencent_quotes,
    read_csv,
    read_json,
    write_csv,
    write_json,
)
from core.paths import DATA
from datasource.validate import validate_raw

SW_MONTHLY = DATA / "sw_monthly.csv"
SW_DAILY = DATA / "sw_daily.csv"
TREASURY = DATA / "treasury.csv"
ETF_QUOTES = DATA / "etf_quotes.json"


def _log(msg: str) -> None:
    print(msg, flush=True)


def fetch_sw_monthly(force: bool = False, years: int = 10) -> pd.DataFrame:
    """申万一级行业月度估值，增量缓存。"""
    import akshare as ak

    old = pd.DataFrame() if force else read_csv(SW_MONTHLY)
    have = set(old["date"].astype(str).unique()) if not old.empty else set()

    dates_df = ak.index_analysis_week_month_sw(symbol="month")
    all_dates = pd.to_datetime(dates_df["date"]).sort_values()
    latest = all_dates.iloc[-1]
    cutoff = latest - pd.DateOffset(years=years)
    use_dates = [d for d in all_dates if d >= cutoff]
    _log(f"[申万] 月度序列 {len(use_dates)} 期：{use_dates[0].date()} → {use_dates[-1].date()}")

    rows: list[pd.DataFrame] = []
    if not old.empty:
        rows.append(old)

    fetched = 0
    for i, d in enumerate(use_dates):
        ds = d.strftime("%Y-%m-%d")
        if ds in have:
            continue
        try:
            df = ak.index_analysis_monthly_sw(symbol="一级行业", date=d.strftime("%Y%m%d"))
            if df is None or df.empty:
                continue
            df = df.copy()
            df["date"] = ds
            df = df.rename(
                columns={
                    "指数代码": "code",
                    "指数名称": "name",
                    "市盈率": "pe",
                    "市净率": "pb",
                    "股息率": "dy",
                    "收盘指数": "close",
                }
            )
            rows.append(df[["date", "code", "name", "close", "pe", "pb", "dy"]])
            fetched += 1
            if fetched % 20 == 0:
                _log(f"[申万] 已补 {fetched} 期（{ds}）")
        except Exception as e:  # noqa: BLE001
            _log(f"[申万] {ds} 失败：{type(e).__name__} {str(e)[:80]}")
        time.sleep(0.06)

    if not rows:
        raise RuntimeError("[申万] 月度数据为空：接口失败且没有缓存")
    out = pd.concat(rows, ignore_index=True)
    out["code"] = out["code"].astype(str)
    out = out.drop_duplicates(["date", "code"]).sort_values(["date", "code"])
    write_csv(out, SW_MONTHLY)
    _log(f"[申万] 月度缓存 {out.shape[0]} 行，新增 {fetched} 期")
    return out


def fetch_sw_daily(days: int = 25) -> pd.DataFrame:
    """申万一级行业最新日度估值。"""
    import akshare as ak

    today = datetime.now()
    start = (today - pd.Timedelta(days=days)).strftime("%Y%m%d")
    end = today.strftime("%Y%m%d")
    df = None
    for attempt in range(3):
        try:
            df = ak.index_analysis_daily_sw(symbol="一级行业", start_date=start, end_date=end)
            if df is not None and not df.empty:
                break
        except Exception as e:  # noqa: BLE001
            _log(f"[申万日度] 第 {attempt+1} 次失败：{type(e).__name__} {str(e)[:80]}")
        time.sleep(1)
    if df is None or df.empty:
        cached = read_csv(SW_DAILY)
        if cached.empty:
            raise RuntimeError("[申万日度] 数据为空：接口失败且没有缓存")
        _log("[申万日度] 接口失败，使用缓存（可能已过期）")
        return cached

    df = df.copy()
    df = df.rename(
        columns={
            "指数代码": "code",
            "指数名称": "name",
            "市盈率": "pe",
            "市净率": "pb",
            "股息率": "dy",
            "收盘指数": "close",
            "发布日期": "date",
        }
    )
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    df["code"] = df["code"].astype(str)
    out = df[["date", "code", "name", "close", "pe", "pb", "dy"]].sort_values(["date", "code"])
    write_csv(out, SW_DAILY)
    _log(f"[申万日度] {out['date'].max()}，{out.shape[0]} 行")
    return out


def fetch_csindex_history(code: str, force: bool = False) -> pd.DataFrame:
    """中证指数官网估值历史（收盘 + PE）。"""
    cache = DATA / "csindex" / f"{code}.csv"
    if cache.exists() and not force:
        age_h = (time.time() - cache.stat().st_mtime) / 3600
        if age_h < 24 * 5:
            return read_csv(cache)

    url = "https://www.csindex.com.cn/csindex-home/perf/index-perf"
    params = {"indexCode": code, "startDate": "20140101", "endDate": "20991231"}
    r = http_get(url, params=params, timeout=60, retries=3)
    r.encoding = r.apparent_encoding or "utf-8"
    rows = (r.json() or {}).get("data") or []
    if not rows:
        if cache.exists():
            _log(f"[中证] {code} 返回空，使用缓存（可能已过期）")
            return read_csv(cache)
        raise RuntimeError(f"[中证] {code} 无历史数据且没有缓存")
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["tradeDate"].astype(str), format="%Y%m%d", errors="coerce")
    df["close"] = pd.to_numeric(df.get("close"), errors="coerce")
    df["pe"] = pd.to_numeric(df.get("peg"), errors="coerce")
    df["name"] = df.get("indexNameCn", code)
    out = df[["date", "close", "pe", "name"]].dropna(subset=["date"]).sort_values("date")
    write_csv(out, cache)
    return out


def fetch_csindex_dy(code: str, force: bool = False) -> pd.DataFrame:
    """中证指数估值 XLS（PE1/PE2 + 股息率1/2），用于股息率历史分位。"""
    import akshare as ak

    cache = DATA / "csindex_dy" / f"{code}.csv"
    if cache.exists() and not force:
        age_h = (time.time() - cache.stat().st_mtime) / 3600
        if age_h < 24 * 5:
            return read_csv(cache)

    try:
        df = ak.index_value_csindex(symbol=code)
        if df is None or df.empty:
            raise RuntimeError("empty")
        df = df.rename(
            columns={
                "日期": "date",
                "市盈率1": "pe1",
                "市盈率2": "pe2",
                "股息率1": "dy1",
                "股息率2": "dy2",
            }
        )
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        for c in ["pe1", "pe2", "dy1", "dy2"]:
            df[c] = pd.to_numeric(df.get(c), errors="coerce")
        out = df[["date", "pe1", "pe2", "dy1", "dy2"]].dropna(subset=["date"]).sort_values("date")
        write_csv(out, cache)
        return out
    except Exception as e:  # noqa: BLE001
        _log(f"[中证股息] {code} 失败：{type(e).__name__} {str(e)[:80]}")
        if cache.exists():
            _log(f"[中证股息] {code} 使用缓存（可能已过期）")
            return read_csv(cache)
        raise RuntimeError(f"[中证股息] {code} 无数据且没有缓存") from e


def fetch_treasury(force: bool = False) -> dict[str, Any]:
    """中国 10 年期国债收益率。"""
    import akshare as ak

    cached = read_csv(TREASURY)
    if not force and not cached.empty:
        age_h = (time.time() - TREASURY.stat().st_mtime) / 3600
        if age_h < 24 * 2:
            last = cached.dropna(subset=["cn10y"]).iloc[-1]
            return {"value": float(last["cn10y"]), "date": str(last["date"])}

    try:
        df = ak.bond_zh_us_yield_em(start_date="20240101")
        df = df.rename(columns={"日期": "date", "中国国债收益率10年": "cn10y"})
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df["cn10y"] = pd.to_numeric(df["cn10y"], errors="coerce")
        out = df[["date", "cn10y"]].dropna(subset=["date"]).sort_values("date")
        write_csv(out, TREASURY)
        last = out.dropna(subset=["cn10y"]).iloc[-1]
        return {"value": float(last["cn10y"]), "date": str(last["date"].date())}
    except Exception as e:  # noqa: BLE001
        _log(f"[国债] 更新失败：{type(e).__name__} {str(e)[:80]}")
        if not cached.empty:
            last = cached.dropna(subset=["cn10y"]).iloc[-1]
            _log(f"[国债] 使用缓存 {last['date']}（可能已过期）")
            return {"value": float(last["cn10y"]), "date": str(last["date"])}
        raise RuntimeError("[国债] 无可用数据：接口失败且没有缓存") from e


def fetch_soybean(force: bool = False) -> pd.DataFrame:
    """豆粕主力连续：作为商品卫星的回测代理，缓存到 data/soybean.csv。"""
    cache = DATA / "soybean.csv"
    if cache.exists() and not force:
        df = read_csv(cache)
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        return df
    import akshare as ak

    df = ak.futures_main_sina(symbol="M0")
    df = df.rename(columns={"日期": "date", "收盘价": "close"})
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    out = df[["date", "close"]].dropna().sort_values("date")
    write_csv(out, cache)
    _log(f"[豆粕] {len(out)} 行，{out['date'].min().date()} → {out['date'].max().date()}")
    return out


def fetch_etf_quotes(instruments: list[dict]) -> dict[str, dict]:
    """腾讯行情：ETF 最新价、涨跌幅、规模。"""
    codes = []
    for x in instruments:
        mkt = x.get("market", "sh")
        codes.append(f"{mkt}{x['code']}")
    if not codes:
        return {}
    url = "https://qt.gtimg.cn/q=" + ",".join(codes)
    try:
        r = http_get(url, timeout=20, retries=2)
        r.encoding = "gbk"
        quotes = parse_tencent_quotes(r.text)
        write_json(ETF_QUOTES, quotes)
        return quotes
    except Exception as e:  # noqa: BLE001
        _log(f"[ETF行情] 失败：{type(e).__name__} {str(e)[:80]}")
        return read_json(ETF_QUOTES, {}) or {}


def build_raw(config: dict) -> dict[str, Any]:
    """全量采集，返回内存数据包。"""
    _log("=" * 60)
    _log("开始更新数据")
    _log("=" * 60)
    sw_monthly = fetch_sw_monthly()
    sw_daily = fetch_sw_daily()

    # 需要历史数据的指数（宽基 + 红利 + AI观察）
    cs_codes: list[str] = []
    for b in config["buckets"]:
        for m in b.get("members", []):
            if m["ref"].startswith("cs:"):
                cs_codes.append(m["ref"].split(":", 1)[1])
    cs_codes = sorted(set(cs_codes))

    cs_hist: dict[str, pd.DataFrame] = {}
    cs_dy: dict[str, pd.DataFrame] = {}
    for code in cs_codes:
        try:
            cs_hist[code] = fetch_csindex_history(code)
            _log(f"[中证] {code} 历史 {0 if cs_hist[code].empty else len(cs_hist[code])} 行")
        except Exception as e:  # noqa: BLE001
            _log(f"[中证] {code} 历史失败：{type(e).__name__} {str(e)[:80]}")
            cs_hist[code] = pd.DataFrame()
        try:
            cs_dy[code] = fetch_csindex_dy(code)
            _log(f"[中证] {code} 股息 {0 if cs_dy[code].empty else len(cs_dy[code])} 行")
        except Exception as e:  # noqa: BLE001
            _log(f"[中证] {code} 股息失败：{type(e).__name__} {str(e)[:80]}")
            cs_dy[code] = pd.DataFrame()
        time.sleep(0.2)

    treasury = fetch_treasury()
    _log(f"[国债] 10Y = {treasury['value']:.4f}% ({treasury['date']})")

    quotes = fetch_etf_quotes(config.get("instruments", []))
    _log(f"[ETF行情] {len(quotes)} 只")

    write_json(
        DATA / "raw_summary.json",
        {
            "generated_at": now_str(),
            "sw_monthly_rows": int(len(sw_monthly)),
            "sw_daily_rows": int(len(sw_daily)),
            "sw_latest": str(sw_daily["date"].max()) if not sw_daily.empty else None,
            "cs_codes": cs_codes,
            "cs_hist_rows": {k: int(len(v)) for k, v in cs_hist.items()},
            "cs_dy_rows": {k: int(len(v)) for k, v in cs_dy.items()},
            "treasury": treasury,
            "etf_quotes": len(quotes),
        },
    )

    result = {
        "generated_at": now_str(),
        "sw_monthly": sw_monthly,
        "sw_daily": sw_daily,
        "cs_hist": cs_hist,
        "cs_dy": cs_dy,
        "treasury": treasury,
        "etf_quotes": quotes,
    }
    validate_raw(result, config, warn=_log)
    _log("[校验] 输入数据通过")
    return result
