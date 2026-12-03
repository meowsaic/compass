# -*- coding: utf-8 -*-
"""模型层：行业元数据、估值、分配与分析流水线。"""
from model.allocation import (
    _erp_from_raw,
    _mult,
    _pe_pct,
    allocate_with_caps,
    erp_series,
    erp_value,
)
from model.industries import (
    SCHEMA_VERSION,
    all_states,
    cyclical_codes,
    exclusion_reason,
    industry_state,
    is_cyclical,
    name_overrides,
)
from model.pipeline import build_analysis
from model.valuation import (
    attach_certainty,
    build_index_metrics,
    build_industry_metrics,
    score_asset,
)

__all__ = [
    "SCHEMA_VERSION",
    "_erp_from_raw",
    "_mult",
    "_pe_pct",
    "all_states",
    "allocate_with_caps",
    "attach_certainty",
    "build_analysis",
    "build_index_metrics",
    "build_industry_metrics",
    "cyclical_codes",
    "erp_series",
    "erp_value",
    "exclusion_reason",
    "industry_state",
    "is_cyclical",
    "name_overrides",
    "score_asset",
]
