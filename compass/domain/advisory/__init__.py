"""建议层 MVP：纯计算的研究建议，不生成订单、不占核心权重、不进核心回测。"""
from __future__ import annotations

from compass.domain.advisory.policy import (
    ADVISORY_SCHEMA,
    DEFAULT_ADVISORY_POLICY_PATH,
    AdvisoryPolicyError,
    advisory_policy_fingerprint,
    load_advisory_policy,
    validate_advisory_policy,
)
from compass.domain.advisory.selection import parse_inception_date, select_vehicles
from compass.domain.advisory.signals import (
    COMPONENT_ORDER,
    FLAG_ORDER,
    collect_item_reasons_risks_flags,
    compose_components,
    expanding_percentile,
    missing_component,
    month_completed,
    monthly_series,
    prepare_observation,
    score_flow,
    score_relative_strength,
    score_trend,
    score_valuation,
    sort_flags,
)

__all__ = [
    "ADVISORY_SCHEMA",
    "DEFAULT_ADVISORY_POLICY_PATH",
    "AdvisoryPolicyError",
    "advisory_policy_fingerprint",
    "load_advisory_policy",
    "validate_advisory_policy",
    "COMPONENT_ORDER",
    "FLAG_ORDER",
    "collect_item_reasons_risks_flags",
    "compose_components",
    "expanding_percentile",
    "missing_component",
    "month_completed",
    "monthly_series",
    "prepare_observation",
    "score_flow",
    "score_relative_strength",
    "score_trend",
    "score_valuation",
    "sort_flags",
    "parse_inception_date",
    "select_vehicles",
]
