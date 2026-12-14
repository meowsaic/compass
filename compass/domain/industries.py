"""行业元数据：周期行业代码的唯一来源。"""
from __future__ import annotations


def cyclical_codes(config: dict) -> set[str]:
    return {str(x) for x in (config.get("industry_meta") or {}).get("cyclical", [])}
