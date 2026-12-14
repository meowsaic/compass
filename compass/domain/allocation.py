"""ERP 与桶/成员权重分配。"""
from __future__ import annotations

import numpy as np

from compass.domain.format import safe_float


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


def installment_plan(target_amount: float, monthly_new: float, months: int) -> dict[str, float]:
    """存量目标按 months 等额铺开；months=1 时首月一次投入、后续存量为 0。"""
    if months < 1:
        raise ValueError("建仓月数必须大于等于 1")
    first = float(target_amount) / months
    lump = 0.0 if months == 1 else first
    return {
        "target_amount": float(target_amount),
        "first_month": first,
        "monthly_lump": lump,
        "monthly_new": float(monthly_new),
        "monthly_total_first_year": lump + float(monthly_new),
    }


def instrument_amounts(target_amount: float, monthly_new: float, months: int, capital: float) -> dict[str, float]:
    """标的金额计划字段：分析流水线与当前 profile 重算共用同一口径与舍入。"""
    plan = installment_plan(target_amount, monthly_new, months)
    return {
        "target_amount": round(target_amount, 2),
        "first_month": round(plan["first_month"], 2),
        "monthly_lump": round(plan["monthly_lump"], 2),
        "monthly_new": round(plan["monthly_new"], 2),
        "monthly_total_first_year": round(plan["monthly_total_first_year"], 2),
        "monthly_total_after": round(plan["monthly_new"], 2),
        "first_month_ratio": round(plan["first_month"] / capital, 8) if capital else 0,
        "monthly_lump_ratio": round(plan["monthly_lump"] / capital, 8) if capital else 0,
    }


def _erp_from_raw(raw: dict) -> float:
    """沪深300 股权风险溢价：盈利收益率 - 10Y 国债（%）。

    raw 里带 pe_erp 时用分段口径（2011-06 起中证滚动 PE，更早乐咕静态 PE）；
    否则退回中证 PE。缺数据时显式报错。
    """
    if raw.get("erp") is not None:
        return float(raw["erp"])
    h = (raw.get("cs_hist") or {}).get("000300")
    tr = raw.get("treasury") or {}
    if h is None or not len(h):
        raise ValueError("无法计算 ERP：缺少沪深300 PE 历史")
    h = h.sort_values("date")
    col = "pe_erp" if "pe_erp" in h.columns else "pe"
    return erp_value(safe_float(h.iloc[-1].get(col)), safe_float(tr.get("value")))


