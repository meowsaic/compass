# -*- coding: utf-8 -*-
"""行业元数据与行业状态：周期属性、名称映射、估值/盈利状态。

这是 theme / satellite 等研究脚本的唯一行业状态实现。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SCHEMA_VERSION = 2


def cyclical_codes(config: dict) -> set[str]:
    """周期行业代码的唯一来源：config.industry_meta.cyclical。"""
    return {str(x) for x in (config.get("industry_meta") or {}).get("cyclical", [])}


def name_overrides(config: dict) -> dict[str, str]:
    return {
        str(k): str(v)
        for k, v in ((config.get("industry_meta") or {}).get("name_overrides") or {}).items()
    }


def is_cyclical(code: str, config: dict) -> bool:
    return str(code) in cyclical_codes(config)


def _last_on_or_before(s: pd.Series, d: pd.Timestamp):
    s = s[s.index <= d]
    return float(s.iloc[-1]) if len(s) else None


def exclusion_reason(state: dict) -> str | None:
    """盈利持续下修/结构性衰退只作为排除条件，不作为加分项。"""
    reasons = []
    e12, e24, e36, roe3 = state.get("e12"), state.get("e24"), state.get("e36"), state.get("roe3")
    if e12 is not None and e24 is not None and e12 < -0.10 and e24 < -0.05:
        reasons.append("盈利持续下修")
    if e36 is not None and e36 < -0.10:
        reasons.append("3年盈利萎缩")
    if roe3 is not None and roe3 < 0.04 and (e36 is None or e36 < 0):
        reasons.append("ROE代理偏低")
    return "；".join(reasons) if reasons else None


def industry_state(
    g: pd.DataFrame,
    t: pd.Timestamp,
    config: dict,
    ret: pd.DataFrame | None = None,
) -> dict | None:
    """单个行业在 t 时点的估值分位、盈利趋势与可选安全指标。"""
    g = g.sort_values("date")
    g = g[g["date"] <= t]
    if len(g) < 36:
        return None
    g = g.tail(120)
    last = g.iloc[-1]
    pe, pb, close = float(last["pe"]), float(last["pb"]), float(last["close"])
    if pe <= 0 or pb <= 0 or close <= 0:
        return None
    code = str(last["code"])
    cyclical = is_cyclical(code, config)

    pct_series = pd.to_numeric(g["pb" if cyclical else "pe"], errors="coerce").dropna()
    if len(pct_series) < 36:
        return None
    cur = pb if cyclical else pe
    val_pct = float((pct_series <= cur).mean() * 100)

    gg = g.copy()
    gg["E"] = pd.to_numeric(gg["close"], errors="coerce") / pd.to_numeric(gg["pe"], errors="coerce")
    gg["ROE"] = pd.to_numeric(gg["pb"], errors="coerce") / pd.to_numeric(gg["pe"], errors="coerce")
    E = gg.set_index("date")["E"].replace([np.inf, -np.inf], np.nan).dropna()
    if len(E) < 37 or E.iloc[-1] <= 0:
        return None
    et = float(E.iloc[-1])

    def growth(months: int):
        e0 = _last_on_or_before(E, t - pd.DateOffset(months=months))
        return (et / e0 - 1) if e0 and e0 > 0 else None

    roe_recent = (
        gg.set_index("date")["ROE"].replace([np.inf, -np.inf], np.nan).dropna().tail(36)
    )
    roe3 = float(roe_recent.mean()) if len(roe_recent) >= 24 else None

    vol3 = None
    mdd3 = None
    if ret is not None and f"sw:{code}" in ret.columns:
        r = ret[f"sw:{code}"].loc[:t].tail(36)
        vol3 = float(r.std() * np.sqrt(12)) if len(r) >= 24 else None
        cum = (1 + r).cumprod()
        dd = cum / cum.cummax() - 1
        mdd3 = float(-dd.min()) if len(dd) else None

    return {
        "code": code,
        "name": name_overrides(config).get(code, str(last["name"])),
        "ref": f"sw:{code}",
        "val_pct": val_pct,
        "cyclical": cyclical,
        "pe": pe,
        "pb": pb,
        "e12": growth(12),
        "e24": growth(24),
        "e36": growth(36),
        "roe3": roe3,
        "vol3": vol3,
        "mdd3": mdd3,
    }


def all_states(
    panels: dict,
    t: pd.Timestamp,
    config: dict,
    with_safety: bool = False,
) -> list[dict]:
    """t 时点全部可用行业；with_safety 时补充波动/回撤分位与安全分。"""
    ret = panels.get("ret") if with_safety else None
    out = []
    for _, g in panels["sw"].groupby("code"):
        st = industry_state(g, t, config, ret)
        if st is not None:
            out.append(st)
    if with_safety:
        vols = [s["vol3"] for s in out if s["vol3"] is not None]
        mdds = [s["mdd3"] for s in out if s["mdd3"] is not None]
        for s in out:
            sv = sum(v < s["vol3"] for v in vols) / len(vols) * 100 if s["vol3"] is not None and vols else None
            sm = sum(v < s["mdd3"] for v in mdds) / len(mdds) * 100 if s["mdd3"] is not None and mdds else None
            s["safety"] = (sv + sm) / 2 if sv is not None and sm is not None else None
    for s in out:
        s["exclusion"] = exclusion_reason(s)
    return out
