# -*- coding: utf-8 -*-
"""数值格式化与分位工具：唯一实现。"""
from __future__ import annotations

import math
import re
from typing import Any

import numpy as np
import pandas as pd


def clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def pct_rank(series: pd.Series, current: float | None) -> float | None:
    if current is None or (isinstance(current, float) and math.isnan(current)):
        return None
    if isinstance(series, pd.Series):
        s = pd.to_numeric(series, errors="coerce").to_numpy(dtype="float64")
    else:
        s = np.asarray(series, dtype="float64")
    s = s[~np.isnan(s)]
    if len(s) < 12:
        return None
    return round(float((s <= current).mean() * 100), 1)


def safe_float(v: Any) -> float | None:
    try:
        if v is None or (isinstance(v, float) and math.isnan(v)):
            return None
        return float(v)
    except Exception:
        return None


def band_lookup(score: float | None, bands: list) -> tuple:
    if score is None:
        return bands[-1]
    for item in bands:
        if score >= item[0]:
            return item
    return bands[-1]


def fmt_money(x: float | None) -> str:
    if x is None:
        return "—"
    x = float(x)
    if abs(x) >= 1e8:
        return f"{x/1e8:.2f}亿"
    if abs(x) >= 1e4:
        return f"{x/1e4:.1f}万"
    return f"{x:,.0f}"


def fmt_pct(x: float | None, digits: int = 1) -> str:
    if x is None:
        return "—"
    return f"{x*100:.{digits}f}%"


def slug_ref(ref: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", ref)
