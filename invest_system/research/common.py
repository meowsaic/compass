# -*- coding: utf-8 -*-
"""研究脚本的共享实现：行业状态、季度日期、调仓循环与季度统计。"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from core.metrics import metrics
from model.industries import all_states, exclusion_reason, industry_state
from model import erp_value

__all__ = [
    "all_states",
    "erp_at",
    "exclusion_reason",
    "industry_state",
    "period_return",
    "qstats",
    "quarter_dates",
    "run_schedule",
]


def erp_at(panels: dict, t: pd.Timestamp) -> float:
    """t 时点 ERP：取 t 之前最后一个有效沪深300 PE 与 10Y 国债。"""
    cs = panels["cs"]["000300"]
    sub = cs[cs["date"] <= t].dropna(subset=["pe"])
    if sub.empty:
        raise ValueError(f"{t.date()} 缺少沪深300 PE，无法计算 ERP")
    pe = float(pd.to_numeric(sub.iloc[-1]["pe"], errors="coerce"))
    tr = panels["treasury"]
    trs = tr[tr["date"] <= t].dropna(subset=["cn10y"])
    if trs.empty:
        raise ValueError(f"{t.date()} 缺少 10Y 国债收益率，无法计算 ERP")
    return erp_value(pe, float(trs.iloc[-1]["cn10y"]))


def quarter_dates(panels: dict, start: str) -> list[pd.Timestamp]:
    return [d for d in panels["ret"].index if d >= pd.Timestamp(start) and d.month in (3, 6, 9, 12)]


def run_schedule(
    schedule: dict[pd.Timestamp, dict],
    panels: dict,
    fee_fn: Callable[[str], float],
    fee: bool = True,
) -> tuple[pd.Series, list[dict], list[tuple]]:
    """按季度目标权重运行；所有研究脚本共用同一费用/换手口径。"""
    ret = panels["ret"]
    qs = sorted(schedule)
    vals: list[float] = []
    idx: list[pd.Timestamp] = []
    logs: list[dict] = []
    turnover_log: list[tuple] = []
    cur: dict[str, float] = {"defensive": 1.0}
    for qi, t in enumerate(qs):
        tgt = schedule[t]
        turnover = sum(abs(tgt.get(k, 0) - cur.get(k, 0)) for k in set(tgt) | set(cur))
        turnover_log.append((t, turnover))
        logs.append({"date": t.strftime("%Y-%m-%d"), "weights": dict(tgt), "turnover": turnover})
        cur = dict(tgt)
        nxt = qs[qi + 1] if qi + 1 < len(qs) else ret.index.max() + pd.offsets.MonthEnd(1)
        months = [d for d in ret.index if d > t and d <= nxt]
        for mi, m in enumerate(months):
            r = sum(w * float(ret.loc[m, k]) for k, w in cur.items() if k in ret.columns)
            if fee:
                r -= sum(w * fee_fn(k) / 12.0 for k, w in cur.items() if k in ret.columns)
                if mi == 0:
                    r -= 0.001 * turnover
            vals.append(r)
            idx.append(m)
            den = 1 + r
            if den:
                cur = {
                    k: w * (1 + float(ret.loc[m, k])) / den
                    for k, w in cur.items() if k in ret.columns
                }
    series = pd.Series(vals, index=pd.DatetimeIndex(idx)).sort_index()
    return series, logs, turnover_log


def period_return(series: pd.Series, start, end) -> float:
    ms = [d for d in series.index if d > pd.Timestamp(start) and d <= pd.Timestamp(end)]
    return float(np.prod([1 + float(series.loc[d]) for d in ms]) - 1)


def qstats(series: pd.Series, bench: pd.Series, rows: list[dict], label: str) -> dict:
    """季度超额、年胜率、TE/IR 与逐季明细。"""
    qs = [period_return(series, r["date"], r["end"]) for r in rows]
    qb = [period_return(bench, r["date"], r["end"]) for r in rows]
    ex = np.array(qs) - np.array(qb)
    te = float(np.std(ex, ddof=1) * np.sqrt(4)) if len(ex) > 2 else None
    m = metrics(series)
    total = float(np.prod(1 + series) - 1)
    btotal = float(np.prod(1 + bench) - 1)
    ys = (1 + series).groupby(series.index.year).prod() - 1
    yb = (1 + bench).groupby(bench.index.year).prod() - 1
    ywin = int(sum(1 for y in ys.index if y in yb.index and ys[y] > yb[y]))
    cum = 1.0
    qrows = []
    for r, a, b in zip(rows, qs, qb):
        cum *= (1 + a) / (1 + b)
        qrows.append(
            {
                "date": r["date"],
                "end": r["end"],
                "strategy": float(a),
                "benchmark": float(b),
                "excess": float(a - b),
                "cum_excess": float(cum - 1),
            }
        )
    return {
        "label": label,
        "total": total,
        "cagr": float(m["cagr"]),
        "vol": float(m["vol"]),
        "sharpe": float(m["sharpe"]),
        "mdd": float(m["max_drawdown"]),
        "calmar": float(m["calmar"]),
        "excess_total": float((1 + total) / (1 + btotal) - 1),
        "excess_cagr": float(m["cagr"] - metrics(bench)["cagr"]),
        "win": int((ex > 0).sum()),
        "n": len(ex),
        "win_rate": float((ex > 0).mean()),
        "te": te,
        "ir": float(np.mean(ex) * 4 / te) if te and te > 0 else None,
        "year_win": ywin,
        "year_n": int(len(ys)),
        "yearly": {str(y): float(ys[y]) for y in ys.index},
        "quarters": qrows,
    }
