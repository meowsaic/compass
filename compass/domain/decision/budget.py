"""核心权益风险预算、三级回撤护栏与再入场滞回。"""
from __future__ import annotations

from typing import Any

EPS = 1e-9


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(value)))


def _core_bounds(policy: dict[str, Any]) -> tuple[float, float]:
    core = policy.get("core_equity") or {}
    return float(core.get("min", 0.0)), float(core.get("max", 0.8))


def evaluate_guardrail(drawdown: float | None, policy: dict[str, Any]) -> dict[str, Any]:
    """按当前回撤匹配 12%/18%/20% 三级护栏；回撤缺失按 0 权益处理。"""
    budget_cfg = policy.get("budget") or {}
    levels = sorted(
        list(budget_cfg.get("guardrails") or []),
        key=lambda item: float(item.get("threshold", 0.0)),
    )
    _, max_equity = _core_bounds(policy)
    if drawdown is None:
        return {
            "level": 0,
            "name": "回撤数据缺失",
            "active": True,
            "threshold": None,
            "cap": 0.0,
            "reason": "无法评估回撤，核心权益按 0 处理",
        }
    dd = max(0.0, abs(float(drawdown)))
    matched: dict[str, Any] | None = None
    for level in levels:
        threshold = float(level.get("threshold", 1.0))
        if dd + EPS >= threshold:
            matched = level
    if matched is None:
        return {
            "level": 0,
            "name": "无护栏",
            "active": False,
            "threshold": None,
            "cap": max_equity,
            "reason": "回撤未触及护栏阈值",
        }
    return {
        "level": int(matched.get("level", 0)),
        "name": str(matched.get("name") or f"护栏 {matched.get('level', '')}"),
        "active": True,
        "threshold": float(matched.get("threshold", 0.0)),
        "cap": float(matched.get("cap", 0.0)),
        "reason": f"回撤 {dd:.1%} 触发{matched.get('name') or '回撤护栏'}（上限 {float(matched.get('cap', 0.0)):.0%}）",
    }


def evaluate_budget(
    risk_score: float | None,
    drawdown: float | None,
    policy: dict[str, Any],
) -> dict[str, Any]:
    """风险预算 = 0.8×风险分数，再按压力容量、剩余回撤预算与三级护栏压缩。"""
    min_equity, max_equity = _core_bounds(policy)
    core = policy.get("core_equity") or {}
    budget_cfg = policy.get("budget") or {}
    max_dd = float(core.get("max_drawdown", 0.2))
    risk = _clamp(float(risk_score), 0.0, 1.0) if risk_score is not None else 0.0
    raw_budget = max_equity * risk

    stress_shock = float(budget_cfg.get("stress_shock", 0.25))
    stress_capacity = min(max_equity, max_dd / stress_shock) if stress_shock > 0 else 0.0

    guard = evaluate_guardrail(drawdown, policy)
    if drawdown is None:
        dd = None
        remaining_budget = 0.0
        remaining_ratio = 0.0
        remaining_capacity = 0.0
    else:
        dd = max(0.0, abs(float(drawdown)))
        remaining_budget = max(0.0, max_dd - dd)
        remaining_ratio = remaining_budget / max_dd if max_dd > 0 else 0.0
        # 剩余回撤预算 / 压力情景跌幅 = 还能承受的权益上限
        remaining_capacity = min(max_equity, remaining_budget / stress_shock) if stress_shock > 0 else 0.0

    caps = {
        "raw_budget": raw_budget,
        "stress_capacity": stress_capacity,
        "remaining_drawdown_budget": remaining_capacity,
        "guardrail": float(guard["cap"]),
    }
    after_caps = min(caps.values())
    target = _clamp(after_caps, min_equity, max_equity)
    binding = [name for name, value in caps.items() if abs(value - after_caps) <= EPS]
    reasons: list[str] = [
        f"风险预算 = {max_equity:.0%} × 风险分数 {risk:.3f} = {raw_budget:.1%}",
        f"压力容量（最大回撤 {max_dd:.0%} / 压力跌幅 {stress_shock:.0%}）= {stress_capacity:.1%}",
    ]
    if dd is None:
        reasons.append("缺少回撤数据，剩余回撤预算按 0 处理")
    else:
        reasons.append(
            f"当前回撤 {dd:.1%} → 剩余回撤预算 {remaining_budget:.1%}，对应容量 {remaining_capacity:.1%}"
        )
    reasons.append(guard["reason"])
    reasons.append(f"压缩后核心权益目标 {target:.1%}（约束：{'、'.join(binding)}）")
    return {
        "risk_score": risk,
        "base_multiplier": max_equity,
        "raw_budget": round(raw_budget, 6),
        "stress_shock": stress_shock,
        "stress_capacity": round(stress_capacity, 6),
        "drawdown": round(dd, 6) if dd is not None else None,
        "remaining_drawdown_budget": round(remaining_budget, 6),
        "remaining_drawdown_ratio": round(remaining_ratio, 6),
        "remaining_drawdown_capacity": round(remaining_capacity, 6),
        "guardrail": guard,
        "caps": {key: round(value, 6) for key, value in caps.items()},
        "binding_constraints": binding,
        "target": round(target, 6),
        "reasons": reasons,
    }


def apply_reentry(
    desired_target: float,
    current_equity: float | None,
    *,
    drawdown: float | None,
    risk_score: float | None,
    policy: dict[str, Any],
) -> dict[str, Any]:
    """再入场/滞回：减仓立即执行；加仓需全部条件满足且每月最多 +10pp。"""
    min_equity, max_equity = _core_bounds(policy)
    cfg = policy.get("reentry") or {}
    dd_limit = float(cfg.get("max_drawdown", 0.10))
    risk_limit = float(cfg.get("min_risk_score", 0.50))
    min_gap = float(cfg.get("min_gap", 0.05))
    max_increase = float(cfg.get("max_increase_per_month", 0.10))
    desired = _clamp(desired_target, min_equity, max_equity)

    if current_equity is None:
        return {
            "applicable": False,
            "applied": False,
            "current_equity": None,
            "desired_target": round(desired, 6),
            "target": round(desired, 6),
            "conditions": {
                "drawdown_below_threshold": {
                    "passed": None,
                    "value": round(drawdown, 6) if drawdown is not None else None,
                    "threshold": dd_limit,
                },
                "risk_score_above_threshold": {
                    "passed": None,
                    "value": round(risk_score, 6) if risk_score is not None else None,
                    "threshold": risk_limit,
                },
                "gap_at_least_min": {"passed": None, "value": None, "threshold": min_gap},
            },
            "reason": "未提供当前核心权益仓位，不应用再入场步长约束",
        }

    current = float(current_equity)
    if current < 0 or current > 1:
        raise ValueError("当前权益仓位必须在 0–1 之间")
    current = _clamp(current, min_equity, max_equity)
    gap = desired - current
    dd_value = max(0.0, abs(float(drawdown))) if drawdown is not None else None
    dd_ok = dd_value is not None and dd_value < dd_limit - EPS
    risk_ok = risk_score is not None and float(risk_score) > risk_limit + EPS
    gap_ok = gap >= min_gap - EPS
    conditions = {
        "drawdown_below_threshold": {
            "passed": bool(dd_ok),
            "value": round(dd_value, 6) if dd_value is not None else None,
            "threshold": dd_limit,
        },
        "risk_score_above_threshold": {
            "passed": bool(risk_ok),
            "value": round(float(risk_score), 6) if risk_score is not None else None,
            "threshold": risk_limit,
        },
        "gap_at_least_min": {
            "passed": bool(gap_ok),
            "value": round(gap, 6),
            "threshold": min_gap,
        },
    }
    if desired <= current + EPS:
        applied = False
        target = desired
        if desired < current - EPS:
            reason = "目标低于当前：直接减仓，不设月度步长限制"
            status = "decrease"
        else:
            status = "hold"
            reason = "目标与当前一致，维持现有核心权益仓位"
    elif dd_ok and risk_ok and gap_ok:
        applied = True
        status = "reentry"
        allowed = current + max_increase
        target = _clamp(min(desired, allowed), min_equity, max_equity)
        reason = (
            f"满足再入场条件：回撤 {dd_value:.1%} < {dd_limit:.0%}、风险分数 {float(risk_score):.3f} > {risk_limit:.2f}、"
            f"目标高出 {gap:.1%} ≥ {min_gap:.0%}；本月最多加 {max_increase:.0%} → {target:.1%}"
        )
    else:
        applied = False
        status = "hysteresis_hold"
        target = current
        failed: list[str] = []
        if not dd_ok:
            failed.append(f"回撤未低于 {dd_limit:.0%}")
        if not risk_ok:
            failed.append(f"风险分数未高于 {risk_limit:.2f}")
        if not gap_ok:
            failed.append(f"目标高出当前不足 {min_gap:.0%}")
        reason = f"再入场条件未全部满足（{'；'.join(failed)}），维持当前仓位（滞回）"
    return {
        "applicable": True,
        "status": status,
        "applied": applied,
        "current_equity": round(current, 6),
        "desired_target": round(desired, 6),
        "target": round(_clamp(target, min_equity, max_equity), 6),
        "monthly_increase_cap": max_increase,
        "conditions": conditions,
        "reason": reason,
    }
