"""决策层参数文件加载与校验。"""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

from compass.paths import ROOT

DEFAULT_POLICY_PATH = ROOT / "decision_policy.json"


class PolicyError(ValueError):
    """决策层参数不合法。"""


def _validate_weights(where: str, weights: dict[str, Any]) -> None:
    if not isinstance(weights, dict) or not weights:
        raise PolicyError(f"{where}: 权重必须是非空对象")
    total = 0.0
    for key, value in weights.items():
        try:
            number = float(value)
        except (TypeError, ValueError) as exc:
            raise PolicyError(f"{where}.{key}: 必须是数字") from exc
        if number < 0:
            raise PolicyError(f"{where}.{key}: 权重不能为负")
        total += number
    if total <= 0:
        raise PolicyError(f"{where}: 权重之和必须大于 0")


def validate_policy(policy: dict[str, Any]) -> dict[str, Any]:
    """校验并返回原字典（浅层检查，保持参数可读）。"""
    if not isinstance(policy, dict):
        raise PolicyError("决策层参数必须是对象")
    core = policy.get("core_equity") or {}
    lo, hi = float(core.get("min", 0.0)), float(core.get("max", 0.8))
    if lo < 0 or hi > 1 or lo > hi:
        raise PolicyError("core_equity: 需满足 0 <= min <= max <= 1")
    max_dd = float(core.get("max_drawdown", 0.2))
    if not (0 < max_dd <= 1):
        raise PolicyError("core_equity.max_drawdown: 必须在 (0, 1] 内")
    weights = policy.get("signal_weights") or {}
    _validate_weights("signal_weights", weights)
    expected = {"odds", "erp", "trend", "risk_state"}
    if set(weights) != expected:
        raise PolicyError(f"signal_weights: 必须且只能包含 {sorted(expected)}")
    odds = policy.get("odds") or {}
    indicators = odds.get("indicators") or []
    if not indicators:
        raise PolicyError("odds.indicators: 不能为空")
    keys = [str(item.get("key", "")) for item in indicators]
    if len(set(keys)) != len(keys) or any(not key for key in keys):
        raise PolicyError("odds.indicators: key 必须非空且唯一")
    _validate_weights(
        "odds.indicators",
        {str(item["key"]): item.get("weight", 1.0) for item in indicators},
    )
    if int(odds.get("min_months", 36)) < 2:
        raise PolicyError("odds.min_months: 至少为 2")
    guardrails = ((policy.get("budget") or {}).get("guardrails") or [])
    last_threshold = -1.0
    for idx, level in enumerate(guardrails):
        threshold = float(level.get("threshold"))
        cap = float(level.get("cap"))
        if not (0 <= threshold <= 1):
            raise PolicyError(f"budget.guardrails[{idx}].threshold: 超出 0–1")
        if threshold < last_threshold:
            raise PolicyError("budget.guardrails: 阈值必须按升序排列")
        last_threshold = threshold
        if not (0 <= cap <= 1):
            raise PolicyError(f"budget.guardrails[{idx}].cap: 超出 0–1")
    budget = policy.get("budget") or {}
    stress_shock = float(budget.get("stress_shock", 0.25))
    if stress_shock <= 0:
        raise PolicyError("budget.stress_shock: 必须大于 0")
    hard_mode = str(budget.get("hard_constraint_mode", "zero"))
    if hard_mode not in ("zero", "gradual"):
        raise PolicyError("budget.hard_constraint_mode: 只能是 zero 或 gradual")
    max_decrease = float(budget.get("guardrail_max_decrease_per_month", 0.1))
    if not (0 <= max_decrease <= 1):
        raise PolicyError("budget.guardrail_max_decrease_per_month: 必须在 0–1 内")
    portfolio = policy.get("portfolio") or {}
    buckets = portfolio.get("sleeve_buckets")
    if buckets is not None and (not isinstance(buckets, list) or not all(isinstance(x, str) for x in buckets)):
        raise PolicyError("portfolio.sleeve_buckets: 必须是字符串列表")
    if int(portfolio.get("min_history_points", 2)) < 2:
        raise PolicyError("portfolio.min_history_points: 至少为 2")
    _validate_core(policy)
    _validate_rebalance(policy)
    return policy


def _validate_core(policy: dict[str, Any]) -> None:
    core = policy.get("core")
    if not isinstance(core, dict):
        raise PolicyError("core: 必须存在核心层配置")
    a_cfg = core.get("a_share_broad")
    if not isinstance(a_cfg, dict) or not a_cfg.get("etfs"):
        raise PolicyError("core.a_share_broad.etfs: 不能为空")
    seen_codes: set[str] = set()
    for bucket_id in ("a_share_broad", "overseas_broad", "gold_commodity"):
        cfg = core.get(bucket_id)
        if not isinstance(cfg, dict):
            raise PolicyError(f"core.{bucket_id}: 必须是对象")
        for key in ("target_weight", "default_weight", "max_weight"):
            if key in cfg:
                value = float(cfg[key])
                if not (0 <= value <= 1):
                    raise PolicyError(f"core.{bucket_id}.{key}: 必须在 0–1 内")
        if float(cfg.get("max_weight", 1.0)) < float(cfg.get("target_weight", cfg.get("default_weight", 0.0))):
            raise PolicyError(f"core.{bucket_id}: target_weight 不能超过 max_weight")
        etfs = cfg.get("etfs") or []
        if not isinstance(etfs, list):
            raise PolicyError(f"core.{bucket_id}.etfs: 必须是列表")
        for item in etfs:
            code = str(item.get("code") or "")
            if not (code.isdigit() and len(code) == 6):
                raise PolicyError(f"core.{bucket_id}.etfs: 非法 ETF 代码 {code!r}")
            if code in seen_codes:
                raise PolicyError(f"core: ETF 代码重复 {code}")
            seen_codes.add(code)
            market = str(item.get("market") or "")
            if market not in ("sh", "sz", "bj"):
                raise PolicyError(f"core.{bucket_id}.etfs[{code}].market: 必须是 sh/sz/bj")
            subs = item.get("substitutes") or []
            if not isinstance(subs, list) or any(not (str(s).isdigit() and len(str(s)) == 6) for s in subs):
                raise PolicyError(f"core.{bucket_id}.etfs[{code}].substitutes: 必须是 6 位代码列表")


def _validate_rebalance(policy: dict[str, Any]) -> None:
    cfg = policy.get("rebalance")
    if not isinstance(cfg, dict):
        raise PolicyError("rebalance: 必须存在调仓配置")
    if int(cfg.get("lot_size", 100)) <= 0:
        raise PolicyError("rebalance.lot_size: 必须大于 0")
    if float(cfg.get("min_trade_amount", 0)) < 0:
        raise PolicyError("rebalance.min_trade_amount: 不能为负")
    if float(cfg.get("fee_rate", 0)) < 0 or float(cfg.get("min_fee", 0)) < 0:
        raise PolicyError("rebalance.fee_rate/min_fee: 不能为负")
    if int(cfg.get("window_days", 0)) < 0:
        raise PolicyError("rebalance.window_days: 不能为负")
    if str(cfg.get("frequency", "quarterly")) not in ("quarterly", "monthly"):
        raise PolicyError("rebalance.frequency: 只支持 quarterly / monthly")
    if str(cfg.get("outside_window_policy", "risk_reduction_only")) not in (
        "risk_reduction_only",
        "allow_all",
        "block",
    ):
        raise PolicyError("rebalance.outside_window_policy: 取值不合法")


def load_decision_policy(source: dict[str, Any] | str | Path | None = None) -> dict[str, Any]:
    """加载决策参数；source 可为路径、字典或 None（默认仓库根 decision_policy.json）。"""
    if isinstance(source, dict):
        return validate_policy(copy.deepcopy(source))
    path = Path(source) if source is not None else DEFAULT_POLICY_PATH
    if not path.exists():
        raise PolicyError(f"决策层参数文件不存在：{path}")
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    return validate_policy(raw)
