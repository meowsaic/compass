"""序列化工具：时间戳与可 JSON 化的值清洗。"""
from __future__ import annotations

import math
from datetime import datetime
from typing import Any

import pandas as pd


def now_str() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M")


def clean_json(value: Any) -> Any:
    """把 pandas/numpy 标量与 NaN/Inf 转成可 JSON 化的值。"""
    if isinstance(value, dict):
        return {str(k): clean_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean_json(x) for x in value]
    if hasattr(value, "item"):
        try:
            value = value.item()
        except Exception:
            pass
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    if isinstance(value, (pd.Timestamp, datetime)):
        return value.strftime("%Y-%m-%d")
    return value
