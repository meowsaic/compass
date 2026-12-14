"""回测指标：唯一实现。"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd


def metrics(ret: pd.Series, periods_per_year: int = 12) -> dict[str, float]:
    """按给定周期频率计算指标；默认月频，周频传 52。"""
    ret = ret.dropna()
    # 回撤必须从初始净值 1.0 起算；否则区间首月的亏损会被漏掉
    vals = np.concatenate(([1.0], (1 + ret).to_numpy(dtype=float)))
    nav = np.cumprod(vals)
    n = len(ret)
    years = max(n / float(periods_per_year), 1e-9)
    cagr = nav[-1] ** (1 / years) - 1 if nav[-1] > 0 else -1
    vol = ret.std() * math.sqrt(periods_per_year)
    sharpe = (ret.mean() * periods_per_year - 0.02) / vol if vol > 0 else 0
    dd = nav / np.maximum.accumulate(nav) - 1
    maxdd = float(dd.min()) if len(dd) else 0
    calmar = cagr / abs(maxdd) if maxdd < 0 else 0
    return {
        "total_return": float(nav[-1] - 1),
        "cagr": float(cagr),
        "vol": float(vol),
        "sharpe": float(sharpe),
        "max_drawdown": float(maxdd),
        "calmar": float(calmar),
        "months": int(n),
    }


def slice_period(ret: pd.Series, start, end) -> pd.Series:
    return ret.loc[(ret.index >= pd.Timestamp(start)) & (ret.index <= pd.Timestamp(end))]


def period_metrics(df: pd.DataFrame, start, end) -> dict[str, dict]:
    return {c: metrics(slice_period(df[c], start, end)) for c in df.columns}


def yearly_returns(ret: pd.Series) -> pd.Series:
    return (1 + ret).resample("YE").prod() - 1


def alpha_beta(y: pd.Series, x: pd.Series) -> dict[str, float]:
    """月度超额回归：y = alpha + beta*x + eps，返回年化 alpha 与 t 值。"""
    d = pd.DataFrame({"y": y, "x": x}).dropna()
    if len(d) < 24:
        return {"alpha_annual": 0.0, "alpha_t": 0.0, "beta": 0.0, "n": len(d)}
    xv = d["x"].to_numpy(dtype=float)
    yv = d["y"].to_numpy(dtype=float)
    xbar, ybar = xv.mean(), yv.mean()
    sxx = float(((xv - xbar) ** 2).sum())
    beta = float(((xv - xbar) * (yv - ybar)).sum() / sxx) if sxx > 0 else 0.0
    alpha_m = ybar - beta * xbar
    resid = yv - (alpha_m + beta * xv)
    n = len(d)
    s2 = float((resid**2).sum() / max(n - 2, 1))
    se = math.sqrt(s2 * (1 / n + xbar**2 / sxx)) if sxx > 0 else float("inf")
    t = alpha_m / se if se > 0 else 0.0
    return {
        "alpha_annual": float((1 + alpha_m) ** 12 - 1),
        "alpha_t": float(t),
        "beta": beta,
        "n": n,
    }


def excess_stats(strat: pd.Series, bench: pd.Series) -> dict[str, float]:
    d = pd.DataFrame({"s": strat, "b": bench}).dropna()
    ex = d["s"] - d["b"]
    n = len(ex)
    if n < 12:
        return {"excess_annual": 0.0, "excess_t": 0.0, "win_rate": 0.0}
    ann = (1 + ex.mean()) ** 12 - 1
    t = ex.mean() / (ex.std(ddof=1) / math.sqrt(n)) * math.sqrt(12) if ex.std(ddof=1) > 0 else 0.0
    return {
        "excess_annual": float(ann),
        "excess_t": float(t),
        "win_rate": float((ex > 0).mean()),
    }


def nav_series(s: pd.Series, start: str, end: str) -> pd.Series:
    x = s.loc[start:end]
    return (1 + x).cumprod()


def drawdown_detail(s: pd.Series) -> dict:
    """全期净值回撤峰谷（从 1.0 起算）。"""
    if s.empty:
        return {"peak": "", "trough": "", "dd": 0.0}
    nav = pd.concat([pd.Series([1.0], index=[s.index[0] - pd.offsets.MonthEnd(1)]), (1 + s).cumprod()])
    dd = nav / nav.cummax() - 1
    trough = dd.idxmin()
    peak = nav.loc[:trough].idxmax()
    return {"peak": str(peak.date()), "trough": str(trough.date()), "dd": float(dd.min())}
