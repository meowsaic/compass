"""核心权益风险预算、组合回撤三级护栏与再入场滞回。

护栏只使用组合（或核心权益 sleeve）flow-adjusted 净值回撤；市场指数回撤只进入
风险状态信号，不单独触发硬清仓。20% 组合回撤上限是硬约束，默认触发后目标归零
（`hard_constraint_mode="zero"`）；也支持显式配置为 `gradual` 逐月降仓。
"""
from __future__ import annotations

from typing import Any

EPS = 1e-9


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(value)))


def _core_bounds(policy: dict[str, Any]) -> tuple[float, float]:
    core = policy.get("core_equity") or {}
    return float(core.get("min", 0.0)), float(core.get("max", 0.8))


def initial_buildup_cap(policy: dict[str, Any]) -> float:
    """首次建仓临时上限：取 policy.initial_buildup.cap 且不超过 core_equity.max。"""
    cfg = policy.get("initial_buildup") or {}
    try:
        cap = float(cfg.get("cap", 0.40))
    except (TypeError, ValueError):
        cap = 0.40
    _, max_equity = _core_bounds(policy)
    return max(0.0, min(cap, max_equity))


def evaluate_guardrail(portfolio_drawdown: float | None, policy: dict[str, Any]) -> dict[str, Any]:
    """按当前组合回撤匹配 12%/18%/20% 三级护栏；无组合数据时返回 unavailable。"""
    budget_cfg = policy.get("budget") or {}
    levels = sorted(
        list(budget_cfg.get("guardrails") or []),
        key=lambda item: float(item.get("threshold", 0.0)),
    )
    _, max_equity = _core_bounds(policy)
    if portfolio_drawdown is None:
        return {
            "status": "unavailable",
            "level": 0,
            "name": "guardrail unavailable",
            "active": False,
            "threshold": None,
            "cap": None,
            "action": "restrict_new_buys",
            "hard_constraint": False,
            "hard_constraint_triggered": False,
            "reason": (
                "缺少组合净值/持仓历史，无法计算 flow-adjusted 组合回撤；"
                "不启用组合回撤护栏，也不使用市场指数回撤替代，仅限制新增买入"
            ),
        }
    dd = max(0.0, abs(float(portfolio_drawdown)))
    matched: dict[str, Any] | None = None
    for level in levels:
        threshold = float(level.get("threshold", 1.0))
        if dd + EPS >= threshold:
            matched = level
    if matched is None:
        return {
            "status": "ok",
            "level": 0,
            "name": "无护栏",
            "active": False,
            "threshold": None,
            "cap": max_equity,
            "action": "none",
            "hard_constraint": False,
            "hard_constraint_triggered": False,
            "reason": "组合回撤未触及护栏阈值",
        }
    level_no = int(matched.get("level", 0))
    action = str(matched.get("action") or ("hard_constraint" if level_no >= 3 else "stop_new_buys"))
    hard = bool(level_no >= 3 or action == "hard_constraint")
    return {
        "status": "triggered",
        "level": level_no,
        "name": str(matched.get("name") or f"组合回撤护栏 {level_no}"),
        "active": True,
        "threshold": float(matched.get("threshold", 0.0)),
        "cap": float(matched.get("cap", 0.0)),
        "action": action,
        "hard_constraint": hard,
        "hard_constraint_triggered": hard,
        "max_decrease_per_month": float(budget_cfg.get("guardrail_max_decrease_per_month", 0.10)),
        "hard_constraint_mode": str(budget_cfg.get("hard_constraint_mode", "zero")),
        "reason": (
            f"组合回撤 {dd:.1%} 触发{matched.get('name') or '组合回撤护栏'}"
            f"（上限 {float(matched.get('cap', 0.0)):.0%}）"
        ),
    }


def evaluate_budget(
    risk_score: float | None,
    portfolio_drawdown: float | None,
    policy: dict[str, Any],
) -> dict[str, Any]:
    """风险预算 = 0.8×风险分数，再按压力容量、剩余组合回撤预算与三级护栏压缩。"""
    min_equity, max_equity = _core_bounds(policy)
    core = policy.get("core_equity") or {}
    budget_cfg = policy.get("budget") or {}
    max_dd = float(core.get("max_drawdown", 0.2))
    risk = _clamp(float(risk_score), 0.0, 1.0) if risk_score is not None else 0.0
    raw_budget = max_equity * risk

    stress_shock = float(budget_cfg.get("stress_shock", 0.25))
    stress_capacity = min(max_equity, max_dd / stress_shock) if stress_shock > 0 else 0.0
    guard = evaluate_guardrail(portfolio_drawdown, policy)
    reasons = [
        f"风险预算 = {max_equity:.0%} × 风险分数 {risk:.3f} = {raw_budget:.1%}",
        f"压力容量（最大组合回撤 {max_dd:.0%} / 压力跌幅 {stress_shock:.0%}）= {stress_capacity:.1%}",
    ]

    if portfolio_drawdown is None:
        dd = None
        remaining_budget = None
        remaining_ratio = None
        remaining_capacity = None
        caps = {
            "raw_budget": raw_budget,
            "stress_capacity": stress_capacity,
        }
        after_caps = min(caps.values())
        target = _clamp(after_caps, min_equity, max_equity)
        reasons.append(
            "组合净值/持仓历史缺失：guardrail unavailable；不使用市场指数回撤，"
            "不应用剩余回撤预算压缩，仅限制新增买入"
        )
        binding = [name for name, value in caps.items() if abs(value - after_caps) <= EPS]
    else:
        dd = max(0.0, abs(float(portfolio_drawdown)))
        remaining_budget = max(0.0, max_dd - dd)
        remaining_ratio = remaining_budget / max_dd if max_dd > 0 else 0.0
        # 剩余组合回撤预算 / 压力情景跌幅 = 还能承受的权益上限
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
        reasons.append(
            f"组合回撤 {dd:.1%} → 剩余组合回撤预算 {remaining_budget:.1%}，"
            f"对应容量 {remaining_capacity:.1%}"
        )
        reasons.append(guard["reason"])
        reasons.append(f"封顶前核心权益目标 {target:.1%}（约束：{'、'.join(binding)}）")

    return {
        "risk_score": risk,
        "base_multiplier": max_equity,
        "raw_budget": round(raw_budget, 6),
        "stress_shock": stress_shock,
        "stress_capacity": round(stress_capacity, 6),
        "drawdown": round(dd, 6) if dd is not None else None,
        "portfolio_drawdown": round(dd, 6) if dd is not None else None,
        "remaining_drawdown_budget": round(remaining_budget, 6) if remaining_budget is not None else None,
        "remaining_drawdown_ratio": round(remaining_ratio, 6) if remaining_ratio is not None else None,
        "remaining_drawdown_capacity": round(remaining_capacity, 6) if remaining_capacity is not None else None,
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
    """再入场/滞回：减仓立即执行；加仓需全部条件满足且每月最多 +10pp。

    `drawdown` 为组合（或核心权益 sleeve）flow-adjusted 回撤；缺失时不满足再入场。
    """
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
            "status": "not_applicable",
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
    # 保留真实仓位（可高于 80% 上限），仅最终目标做上下限约束，避免 85% 被当成 80% 计算降仓步长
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
            f"满足再入场条件：组合回撤 {dd_value:.1%} < {dd_limit:.0%}、"
            f"风险分数 {float(risk_score):.3f} > {risk_limit:.2f}、"
            f"目标高出 {gap:.1%} ≥ {min_gap:.0%}；本月最多加 {max_increase:.0%} → {target:.1%}"
        )
    else:
        applied = False
        status = "hysteresis_hold"
        target = current
        failed: list[str] = []
        if not dd_ok:
            failed.append(f"组合回撤未低于 {dd_limit:.0%}" if dd_value is not None else "缺少组合回撤数据")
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


def apply_guardrail_control(
    desired_target: float,
    current_equity: float | None,
    guardrail: dict[str, Any],
    policy: dict[str, Any],
    *,
    initial_buildup: bool = False,
) -> dict[str, Any]:
    """把护栏状态落到本期目标：unavailable 仅限新增；触发时停止新增/逐步降/硬约束。"""
    min_equity, max_equity = _core_bounds(policy)
    budget_cfg = policy.get("budget") or {}
    desired = _clamp(desired_target, min_equity, max_equity)
    current: float | None = None
    if current_equity is not None:
        value = float(current_equity)
        if value < 0 or value > 1:
            raise ValueError("当前权益仓位必须在 0–1 之间")
        current = value
    status = str(guardrail.get("status") or "ok")
    hard_mode = str(budget_cfg.get("hard_constraint_mode", "zero"))
    max_decrease = float(budget_cfg.get("guardrail_max_decrease_per_month", 0.10))

    base = {
        "status": status,
        "level": int(guardrail.get("level") or 0),
        "name": str(guardrail.get("name") or ""),
        "hard_constraint_triggered": bool(guardrail.get("hard_constraint_triggered")),
        "forced_zero": False,
        "current_equity": round(current, 6) if current is not None else None,
        "target": round(desired, 6),
        "execution_target": round(desired, 6),
    }

    if status == "unavailable" and initial_buildup and (current is None or current <= EPS):
        cap = initial_buildup_cap(policy)
        upper = min(cap, max_equity)
        capped = max(0.0, min(float(desired_target), upper))
        reason = (
            "guardrail unavailable：全新账户无交易、无持仓、无组合净值，"
            f"按首次建仓规则允许新增买入（权益总仓位临时上限 {upper:.0%}，"
            "有组合净值/持仓历史后恢复 0–80% 护栏）；卖出逻辑不变"
        )
        return {
            **base,
            "action": "initial_buildup",
            "new_buys_allowed": True,
            "applied": capped > EPS,
            "target": round(capped, 6),
            "execution_target": round(capped, 6),
            "initial_buildup": True,
            "initial_buildup_cap": round(upper, 6),
            "reason": reason,
        }

    if status == "unavailable":
        new_buys_allowed = False
        if current is not None and desired > current + EPS:
            execution_target = current
            applied = True
            reason = (
                "guardrail unavailable：缺少组合净值/持仓历史，不启用回撤护栏；"
                f"仅限制新增买入（目标 {desired:.1%} 压回当前 {current:.1%}）"
            )
        else:
            execution_target = desired
            applied = False
            scope = "未提供当前仓位，仅标记禁止新增买入" if current is None else "当前目标不高于现有仓位，限制新增买入"
            reason = f"guardrail unavailable：缺少组合净值/持仓历史，不启用回撤护栏；{scope}"
        clamped_target = _clamp(execution_target, min_equity, max_equity)
        return {
            **base,
            "action": "restrict_new_buys",
            "new_buys_allowed": new_buys_allowed,
            "applied": applied,
            "target": round(clamped_target, 6),
            "execution_target": round(clamped_target, 6),
            "reason": reason,
        }

    if status != "triggered":
        return {
            **base,
            "action": "none",
            "new_buys_allowed": True,
            "applied": False,
            "reason": "组合回撤护栏未触发",
        }

    hard = bool(guardrail.get("hard_constraint"))
    name = str(guardrail.get("name") or "组合回撤护栏")
    cap = guardrail.get("cap")
    if hard:
        # 20% 硬约束：目标始终封顶 0；gradual 只影响执行步长，不能抬高目标
        policy_target = 0.0
        if hard_mode == "zero":
            execution_target = 0.0
            action = "hard_zero"
            reason = (
                f"{name}触发：组合回撤达到 20% 硬约束，目标封顶 0；"
                "已有持仓的实际卖出执行不在本块生成调仓单"
            )
            return {
                **base,
                "action": action,
                "new_buys_allowed": False,
                "applied": abs(desired) > EPS or (current is not None and current > EPS),
                "forced_zero": True,
                "target": policy_target,
                "execution_target": 0.0,
                "requires_current_equity": False,
                "reason": reason,
            }
        if current is None:
            # gradual 必须知道当前仓位才能按月降仓；不可推导时阻断订单，不得静默全额清仓
            return {
                **base,
                "action": "blocked_gradual_missing_current_equity",
                "new_buys_allowed": False,
                "applied": False,
                "forced_zero": True,
                "requires_current_equity": True,
                "target": policy_target,
                "execution_target": 0.0,
                "reason": (
                    f"{name}触发：组合回撤达到 20% 硬约束，目标封顶 0；"
                    "hard_constraint_mode=gradual 需要当前仓位才能计算逐月降仓步长，"
                    "但当前仓位不可推导：已阻断订单，请显式传入 --current-equity"
                ),
            }
        execution_target = _clamp(max(0.0, current - max_decrease), min_equity, max_equity)
        action = "stop_new_buys_and_gradual_reduce"
        reason = (
            f"{name}触发：组合回撤达到 20% 硬约束，目标封顶 0；"
            f"gradual 仅逐步执行（当前 {current:.1%} → 本月执行 {execution_target:.1%}，每月最多降 {max_decrease:.0%}）"
        )
        return {
            **base,
            "action": action,
            "new_buys_allowed": False,
            "applied": current > EPS,
            "forced_zero": True,
            "requires_current_equity": False,
            "target": policy_target,
            "execution_target": round(execution_target, 6),
            "reason": reason,
        }

    # 一级/二级护栏：目标按护栏上限压缩；执行上优先停止新增、逐步降
    policy_target = _clamp(desired, min_equity, max_equity)
    if current is None:
        execution_target = policy_target
        return {
            **base,
            "action": str(guardrail.get("action") or "stop_new_buys"),
            "new_buys_allowed": False,
            "applied": False,
            "target": round(policy_target, 6),
            "execution_target": round(execution_target, 6),
            "reason": f"{name}触发：未提供当前仓位，按护栏上限 {policy_target:.1%} 压缩并禁止新增买入",
        }
    if policy_target > current + EPS:
        execution_target = current
        return {
            **base,
            "action": "stop_new_buys",
            "new_buys_allowed": False,
            "applied": False,
            "target": round(policy_target, 6),
            "execution_target": round(execution_target, 6),
            "reason": (
                f"{name}触发：停止新增买入，执行目标维持当前仓位 {current:.1%}"
                f"（风险预算/护栏上限 {policy_target:.1%} 高于当前）"
            ),
        }
    if policy_target < current - EPS:
        execution_target = _clamp(max(policy_target, current - max_decrease), min_equity, max_equity)
        reason = (
            f"{name}触发：停止新增，按每月最多降 {max_decrease:.0%} 逐步降仓"
            f"（当前 {current:.1%} → 本月执行 {execution_target:.1%}，护栏上限 {float(cap):.1%}）"
        )
        return {
            **base,
            "action": "stop_new_buys_and_gradual_reduce",
            "new_buys_allowed": False,
            "applied": True,
            "target": round(policy_target, 6),
            "execution_target": round(execution_target, 6),
            "reason": reason,
        }
    return {
        **base,
        "action": "stop_new_buys",
        "new_buys_allowed": False,
        "applied": False,
        "target": round(policy_target, 6),
        "execution_target": round(policy_target, 6),
        "reason": f"{name}触发：目标与当前一致，停止新增买入",
    }


def apply_position_controls(
    desired_target: float,
    current_equity: float | None,
    *,
    portfolio_drawdown: float | None,
    risk_score: float | None,
    guardrail: dict[str, Any],
    policy: dict[str, Any],
    initial_buildup: bool = False,
) -> dict[str, Any]:
    """组合护栏控制与再入场/滞回的统一入口；护栏触发或不可用时禁止加仓（全新账户首次建仓除外）。"""
    status = str(guardrail.get("status") or "ok")
    if status == "unavailable" or guardrail.get("active"):
        control = apply_guardrail_control(
            desired_target, current_equity, guardrail, policy, initial_buildup=initial_buildup
        )
        reentry_cfg = policy.get("reentry") or {}
        control_reason = (
            "guardrail unavailable"
            if status == "unavailable"
            else f"护栏 {guardrail.get('name')} 触发"
        )
        initial_control = status == "unavailable" and control.get("action") == "initial_buildup"
        reentry = {
            "applicable": False if initial_control else current_equity is not None,
            "status": (
                "initial_buildup"
                if initial_control
                else ("blocked_guardrail_unavailable" if status == "unavailable" else "blocked_by_guardrail")
            ),
            "applied": False,
            "current_equity": round(float(current_equity), 6) if current_equity is not None else None,
            "desired_target": round(_clamp(desired_target, *_core_bounds(policy)), 6),
            "target": control["execution_target"],
            "monthly_increase_cap": float(reentry_cfg.get("max_increase_per_month", 0.10)),
            "conditions": {
                "drawdown_below_threshold": {
                    "passed": False,
                    "value": round(portfolio_drawdown, 6) if portfolio_drawdown is not None else None,
                    "threshold": float(reentry_cfg.get("max_drawdown", 0.10)),
                },
                "risk_score_above_threshold": {
                    "passed": False,
                    "value": round(float(risk_score), 6) if risk_score is not None else None,
                    "threshold": float(reentry_cfg.get("min_risk_score", 0.50)),
                },
                "gap_at_least_min": {
                    "passed": False,
                    "value": None,
                    "threshold": float(reentry_cfg.get("min_gap", 0.05)),
                },
            },
            "reason": (
                "首次建仓按临时权益上限直接执行，不应用再入场/滞回加仓步长"
                if initial_control
                else f"{control_reason}期间不应用再入场加仓，目标由护栏控制决定"
            ),
        }
        return {
            "target": control["target"],
            "execution_target": control["execution_target"],
            "guardrail_control": control,
            "reentry": reentry,
        }
    reentry = apply_reentry(
        desired_target,
        current_equity,
        drawdown=portfolio_drawdown,
        risk_score=risk_score,
        policy=policy,
    )
    control = {
        "status": "ok",
        "level": int(guardrail.get("level") or 0),
        "name": str(guardrail.get("name") or ""),
        "action": "none",
        "new_buys_allowed": True,
        "applied": False,
        "forced_zero": False,
        "hard_constraint_triggered": False,
        "current_equity": reentry.get("current_equity"),
        "target": reentry["target"],
        "execution_target": reentry["target"],
        "reason": "组合回撤护栏未触发，按再入场/滞回规则执行",
    }
    return {
        "target": reentry["target"],
        "execution_target": reentry["target"],
        "guardrail_control": control,
        "reentry": reentry,
    }
