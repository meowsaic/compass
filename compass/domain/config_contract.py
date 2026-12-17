"""策略配置的纯契约：桶枚举与策略指纹（不读写配置文件）。"""
from __future__ import annotations

import hashlib
import json
from typing import Any

# 分析流水线认识的桶 id；其余 id 必须显式声明为自定义桶，避免拼错后静默失效。
EXPECTED_BUCKET_IDS = (
    "broad",
    "resources",
    "dividend",
    "value",
    "overseas",
    "gold",
    "commodity",
    "defensive",
    "ai_watch",
)
KNOWN_BUCKET_IDS = frozenset(EXPECTED_BUCKET_IDS)
# 参与权益预算分配的战术桶：桶内权重来自 members，固定桶（防御/海外/黄金等）
# 直接按 instruments 权重分配。members 缺失时战术桶目标会被静默算成 0。
TACTICAL_BUCKET_IDS = ("broad", "resources", "dividend", "value")
POLICY_KEYS = ("rules", "buckets", "instruments", "engine", "industry_meta")


def policy_fingerprint(raw: dict[str, Any]) -> str:
    """正式策略与计算假设的稳定指纹；个人金额和展示信息不参与。"""
    policy = {key: raw.get(key) for key in POLICY_KEYS}
    canonical = json.dumps(policy, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()
