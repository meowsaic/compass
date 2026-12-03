# -*- coding: utf-8 -*-
"""ERP 与桶/成员权重分配。"""
from __future__ import annotations

import numpy as np
import pandas as pd

from core.format import clamp, safe_float


def erp_value(pe: float | None, y10: float | None) -> float:
    """ERP = 1/PE − 10Y 国债（%）。缺数据时显式报错，不编造默认值。"""
    try:
        pe_f = float(pe) if pe is not None else float("nan")
        y10_f = float(y10) if y10 is not None else float("nan")
    except (TypeError, ValueError) as exc:
        raise ValueError(f"ERP 输入非法：PE={pe!r}，10Y={y10!r}") from exc
    if not np.isfinite(pe_f) or pe_f <= 0:
        raise ValueError(f"无法计算 ERP：沪深300 PE 非法（{pe!r}）")
    if not np.isfinite(y10_f):
        raise ValueError(f"无法计算 ERP：10Y 国债收益率缺失（{y10!r}）")
    return 100.0 / pe_f - y10_f


def erp_series(pe: pd.Series, y10: pd.Series) -> pd.Series:
    """按日期对齐的 ERP 序列；缺失值由调用方显式 ffill 后传入。"""
    df = pd.DataFrame({"pe": pd.to_numeric(pe, errors="coerce"), "y10": pd.to_numeric(y10, errors="coerce")}).dropna()
    if df.empty:
        return pd.Series(dtype="float64")
    bad = df[(df["pe"] <= 0) | ~np.isfinite(df["pe"]) | ~np.isfinite(df["y10"])]
    if len(bad):
        raise ValueError(f"ERP 序列存在非法值：{bad.head(3).to_dict('index')}")
    return 100.0 / df["pe"] - df["y10"]



def _mult(score: float, bands: list) -> float:
    for threshold, mult in bands:
        if score >= threshold:
            return float(mult)
    return float(bands[-1][1]) if bands else 1.0


def allocate_with_caps(
    raw: dict[str, float],
    total: float,
    mins: dict[str, float],
    maxs: dict[str, float],
) -> dict[str, float]:
    keys = list(raw.keys())
    if total <= 0:
        return {k: 0.0 for k in keys}
    w = {k: max(float(raw[k]), 1e-9) for k in keys}
    s = sum(w.values())
    if s <= 0:
        w = {k: 1.0 / len(keys) for k in keys}
        s = 1.0
    w = {k: v / s * total for k, v in w.items()}

    for _ in range(20):
        excess = 0.0
        free = []
        for k in keys:
            if w[k] > maxs.get(k, 1.0):
                excess += w[k] - maxs[k]
                w[k] = maxs[k]
            elif w[k] < mins.get(k, 0.0):
                excess -= mins[k] - w[k]
                w[k] = mins[k]
            else:
                free.append(k)
        if abs(excess) < 1e-9 or not free:
            break
        free_sum = sum(w[k] for k in free)
        if free_sum <= 0:
            for k in free:
                w[k] += excess / len(free)
        else:
            for k in free:
                w[k] += excess * (w[k] / free_sum)
        for k in keys:
            w[k] = max(0.0, w[k])
    return w


def _erp_from_raw(raw: dict) -> float:
    """沪深300 股权风险溢价：1/PE - 10Y 国债（%）。缺数据时显式报错，不编造默认值。"""
    if raw.get("erp") is not None:
        return float(raw["erp"])
    h = (raw.get("cs_hist") or {}).get("000300")
    tr = raw.get("treasury") or {}
    if h is None or not len(h):
        raise ValueError("无法计算 ERP：缺少沪深300 PE 历史")
    h = h.sort_values("date")
    return erp_value(safe_float(h.iloc[-1].get("pe")), safe_float(tr.get("value")))


def _pe_pct(hist, months: int = 120) -> float | None:
    """当前 PE 在近 N 个月中的分位（0-100）。"""
    if hist is None or len(hist) < 24:
        return None
    h = hist.copy()
    h["date"] = pd.to_datetime(h["date"])
    h = h.sort_values("date").set_index("date")
    pe = pd.to_numeric(h["pe"], errors="coerce").dropna()
    if len(pe) < 24:
        return None
    pe_m = pe.resample("ME").last().dropna()
    if len(pe_m) < 12:
        return None
    cur = float(pe_m.iloc[-1])
    recent = pe_m.iloc[-months:]
    return float((recent <= cur).mean() * 100)


