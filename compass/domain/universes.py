"""中证指数代码集合：配置 → 代码的唯一来源。"""
from __future__ import annotations

CS_CODES = ["000300", "000905", "000852", "930955", "H30269"]


def cs_codes_from_config(config: dict | None) -> list[str]:
    """配置中出现的中证代码与默认长历史代码的并集，避免新增标的被静默排除。"""
    codes = set(CS_CODES)
    for bucket in (config or {}).get("buckets", []):
        for member in bucket.get("members", []):
            ref = str(member.get("ref") or "")
            if ref.startswith("cs:"):
                codes.add(ref.split(":", 1)[1])
    return sorted(codes)
