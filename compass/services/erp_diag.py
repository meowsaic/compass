"""ERP 盈利端诊断：把 ERP 变化拆成价格、盈利与利率三部分。

只用于展示与风险提示，不进入正式权重计算。核心用途是暴露 ERP 的结构盲区：
分母 E 是已实现盈利，价格下跌会先推高 ERP，而盈利恶化要滞后才能看到。
"""

from __future__ import annotations

import math

import pandas as pd

from compass.storage.repositories import Store


def monthly_erp_frame(cs: pd.DataFrame, treasury: pd.DataFrame, *, pe_col: str = "pe") -> pd.DataFrame:
    """把日频收盘价/PE 与国债收益率对齐成月末序列，并派生 ERP 与盈利指数。"""
    if cs.empty or treasury.empty or pe_col not in cs.columns:
        return pd.DataFrame()
    c = cs[["date", "close", pe_col]].dropna().copy()
    c["date"] = pd.to_datetime(c["date"])
    c = c.set_index("date").sort_index()
    # 月末标签不等于数据可用到月末：保留该月最后一个真实观测日。
    last_obs = c.index.to_series().resample("ME").max()
    c = c.resample("ME").last()
    c["last_obs"] = last_obs
    c = c[c[pe_col] > 0]
    t = treasury[["date", "cn10y"]].dropna().copy()
    t["date"] = pd.to_datetime(t["date"])
    t = t.set_index("date").sort_index().resample("ME").last()
    df = c.join(t, how="inner").dropna()
    if df.empty:
        return pd.DataFrame()
    df["erp"] = 100.0 / df[pe_col] - df["cn10y"]
    # 盈利指数 E = P / PE，单位任意；只比较变化率，不比较水平。
    df["earnings"] = df["close"] / df[pe_col]
    return df[["close", pe_col, "cn10y", "erp", "earnings", "last_obs"]].rename(columns={pe_col: "pe"})


def recent_diagnostics(frame: pd.DataFrame, *, months: int = 3) -> dict:
    """最新一期 ERP 变化分解与“盈利端是否确认”标记。"""
    if frame.empty or len(frame) < max(months + 1, 13):
        return {}
    now = frame.iloc[-1]
    then = frame.iloc[-1 - months]
    erp_change = float(now["erp"] - then["erp"])
    # y = E/P（小数）。Δy 的一阶分解：Δy ≈ y0·(ΔlnE − ΔlnP)。
    # 必须乘基期 y0，否则得到的是 E/P 的百分比变化，而不是 ERP 的百分点贡献。
    y0 = float(then["earnings"] / then["close"])
    price_contrib = float(-100.0 * y0 * math.log(now["close"] / then["close"]))
    earnings_contrib = float(100.0 * y0 * math.log(now["earnings"] / then["earnings"]))
    rate_contrib = float(-(now["cn10y"] - then["cn10y"]))
    earnings_3m = float(now["earnings"] / then["earnings"] - 1.0)
    earnings_yoy = float(now["earnings"] / frame["earnings"].iloc[-13] - 1.0)
    # 价格贡献至少 0.5pp，且是这轮变化的主要来源；盈利贡献 ≤ 0 表示“便宜”
    # 没有盈利改善支撑：盈利持平或下滑，正是“价格先跌、盈利后跌”的盲区形态。
    price_driven = bool(price_contrib >= 0.5 and price_contrib >= 0.5 * abs(erp_change))
    earnings_support = earnings_contrib > 0
    confirmed = not (price_driven and not earnings_support)
    if not confirmed:
        note = (
            f"ERP 近 {months} 个月变化 {erp_change:+.2f}pp，价格下跌贡献 {price_contrib:.2f}pp，"
            f"盈利贡献 {earnings_contrib:+.2f}pp、同比 {earnings_yoy:+.1%}。"
            "价格下跌带来的便宜没有盈利改善支撑，盈利端尚未确认，不宜直接当作加仓理由。"
        )
    elif price_driven:
        note = (
            f"ERP 近 {months} 个月变化 {erp_change:+.2f}pp，价格下跌贡献 {price_contrib:.2f}pp，"
            f"但盈利贡献 {earnings_contrib:+.2f}pp，盈利端仍在改善；仍需下期确认。"
        )
    else:
        note = f"ERP 近 {months} 个月变化 {erp_change:+.2f}pp，未见“价格下跌 + 盈利不支撑”组合。"
    as_of = frame.index[-1]
    if "last_obs" in frame.columns and pd.notna(frame["last_obs"].iloc[-1]):
        as_of = frame["last_obs"].iloc[-1]
    return {
        "as_of": str(pd.Timestamp(as_of).date()),
        "erp": float(now["erp"]),
        "erp_change": erp_change,
        "price_contrib": price_contrib,
        "earnings_contrib": earnings_contrib,
        "rate_contrib": rate_contrib,
        "earnings_3m": earnings_3m,
        "earnings_yoy": earnings_yoy,
        "price_driven": price_driven,
        "earnings_support": bool(earnings_support),
        "confirmed": confirmed,
        "months": months,
        "note": note,
    }


def _load_cs(store: Store) -> pd.DataFrame:
    for dataset in ("cs_index", "cs_index_long"):
        df = store.market.load_frame(dataset, ref="000300")
        if not df.empty and "pe" in df.columns and "close" in df.columns:
            return df.reset_index()
    return pd.DataFrame()


def erp_diagnostics(store: Store) -> dict:
    """从库内数据生成诊断；数据不足时返回空对象，不阻断分析。"""
    cs = _load_cs(store)
    treasury = store.market.load_frame("treasury_long", ref="").reset_index()
    frame = monthly_erp_frame(cs, treasury)
    return recent_diagnostics(frame) if not frame.empty else {}
