"""统一配置：configs/ 下按域拆分，单一 ETF 登记表，统一校验与指纹。

文件划分：
- profile.json      个人金额与展示信息（不进入策略指纹）
- etf_registry.json 唯一 ETF 登记表（核心/替代/防御/建议层/资金面）
- decision.json     核心层决策参数（信号、预算、护栏、调仓约束）
- advisory.json     建议层参数（只给研究建议，无权重/无订单/不进回测）
- research.json     研究/展示参数与核心回测样本切分
- sources.json      数据源抓取参数与 TLS 例外

运行期 `Config.raw` 是由以上文件派生的只读兼容视图（flows/instruments 等），
不再作为事实来源。所有写配置的入口都只改对应域文件。
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from compass.paths import CONFIGS

__all__ = [
    "Config",
    "ConfigError",
    "DOMAIN_FILES",
    "config_fingerprint",
    "load_config",
    "policy_fingerprint",
    "save_json_atomic",
]

DOMAIN_FILES = {
    "profile": "profile.json",
    "registry": "etf_registry.json",
    "decision": "decision.json",
    "advisory": "advisory.json",
    "research": "research.json",
    "sources": "sources.json",
}

_LAYER_ORDER = ("core", "advisory", "monitor")
_SLEEVE_TO_BUCKET = {
    "a_share_broad": "broad",
    "overseas_broad": "overseas",
    "gold_commodity": "gold",
    "defensive": "defensive",
}


class ConfigError(ValueError):
    """配置结构或取值不合法。"""


def _fail(where: str, msg: str) -> None:
    raise ConfigError(f"{where}: {msg}")


def _canonical(obj: Any) -> bytes:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")


def _sha(obj: Any) -> str:
    return hashlib.sha256(_canonical(obj)).hexdigest()


def save_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise ConfigError(f"配置文件不存在：{path}")
    try:
        with open(path, encoding="utf-8") as f:
            raw = json.load(f)
    except json.JSONDecodeError as exc:
        raise ConfigError(f"{path.name}: JSON 解析失败：{exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError(f"{path.name}: 必须是 JSON 对象")
    return raw


def _validate_profile(profile: dict[str, Any]) -> None:
    for key in ("capital", "monthly"):
        value = profile.get(key, 0.0)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
            _fail(f"profile.{key}", f"必须是非负数字：{value!r}")
    if not str(profile.get("version") or "").strip():
        _fail("profile", "缺少 version")


def _validate_registry(registry: dict[str, Any]) -> None:
    if not str(registry.get("version") or "").strip():
        _fail("etf_registry", "缺少 version")
    etfs = registry.get("etfs")
    if not isinstance(etfs, list) or not etfs:
        _fail("etf_registry.etfs", "必须是非空列表")
    seen: set[str] = set()
    core_sleeves = set(_SLEEVE_TO_BUCKET)
    for idx, item in enumerate(etfs):
        where = f"etf_registry.etfs[{idx}]"
        if not isinstance(item, dict):
            _fail(where, "必须是对象")
        code = str(item.get("code") or "")
        if not (code.isdigit() and len(code) == 6):
            _fail(where, f"非法 ETF 代码：{code!r}")
        if code in seen:
            _fail(where, f"ETF 代码重复：{code}")
        seen.add(code)
        if item.get("market") not in ("sh", "sz", "bj"):
            _fail(where, f"{code} market 必须是 sh/sz/bj")
        if item.get("layer") not in _LAYER_ORDER:
            _fail(where, f"{code} layer 必须是 {_LAYER_ORDER}")
        sleeve = item.get("sleeve")
        if item["layer"] == "core":
            if sleeve not in core_sleeves:
                _fail(where, f"{code} 核心层 sleeve 必须是 {sorted(core_sleeves)}")
        elif sleeve not in (None, ""):
            _fail(where, f"{code} 非核心层 sleeve 必须为空")
        if not str(item.get("name") or "").strip():
            _fail(where, f"{code} 缺少 name")
        subs = item.get("substitutes") or []
        if not isinstance(subs, list):
            _fail(where, "substitutes 必须是列表")
        for sub in subs:
            if not (isinstance(sub, str) and sub.isdigit() and len(sub) == 6):
                _fail(where, f"substitutes 必须是 6 位代码：{sub!r}")
    by_code = {str(item["code"]): item for item in etfs}
    for item in etfs:
        code = str(item["code"])
        for sub in item.get("substitutes") or []:
            target = by_code.get(str(sub))
            if target is None:
                _fail("etf_registry", f"{code} 的替代标的 {sub} 未登记")
            if target.get("sleeve") != item.get("sleeve") or target.get("exposure") != item.get("exposure"):
                _fail("etf_registry", f"{code} 的替代标的 {sub} 必须同 sleeve/exposure")


def _validate_research_domains(research: dict[str, Any], sources: dict[str, Any]) -> None:
    if not str(research.get("version") or "").strip():
        _fail("research.json", "缺少 version")
    if not str(sources.get("version") or "").strip():
        _fail("sources.json", "缺少 version")
    for name, doc in (("research", research), ("sources", sources)):
        flows = doc.get("flows")
        if flows is not None and not isinstance(flows, dict):
            _fail(f"{name}.flows", "必须是对象")


@dataclass
class Config:
    """拆分后配置的统一运行期视图。"""

    path: Path
    profile_raw: dict[str, Any]
    registry_raw: dict[str, Any]
    decision_raw: dict[str, Any]
    advisory_raw: dict[str, Any]
    research: dict[str, Any]
    sources: dict[str, Any]
    decision_policy: dict[str, Any]
    advisory_policy: dict[str, Any]
    raw: dict[str, Any] = field(default_factory=dict)
    fingerprints: dict[str, str] = field(default_factory=dict)
    policy_hash: str = ""

    @property
    def meta(self) -> dict[str, Any]:
        return self.raw.get("meta") or {}

    @property
    def profile(self) -> dict[str, Any]:
        return self.raw.get("profile") or {}

    @property
    def flows(self) -> dict[str, Any]:
        return self.raw.get("flows") or {}

    @property
    def version(self) -> str:
        return str(self.meta.get("version", "unknown"))

    @property
    def instruments(self) -> list[dict[str, Any]]:
        return list(self.raw.get("instruments") or [])

    @property
    def registry(self) -> list[dict[str, Any]]:
        return list(self.registry_raw.get("etfs") or [])

    @property
    def registry_by_code(self) -> dict[str, dict[str, Any]]:
        return {str(item["code"]): item for item in self.registry_raw.get("etfs") or []}

    @property
    def cs_codes(self) -> list[str]:
        refs = []
        for bucket_id in ("a_share_broad", "overseas_broad", "gold_commodity"):
            for etf in ((self.decision_policy.get("core") or {}).get(bucket_id) or {}).get("etfs") or []:
                refs.append(str(etf.get("ref") or ""))
        codes = {ref.split(":", 1)[1] for ref in refs if ref.startswith("cs:")}
        codes.add("000985")
        return sorted(codes)

    @property
    def artifact_runs_keep(self) -> int | None:
        return None

    def save_profile(self, capital: float, monthly: float, *, name: str | None = None) -> None:
        if capital < 0 or monthly < 0:
            raise ConfigError("本金与月结余不能为负")
        updated = copy.deepcopy(self.profile_raw)
        updated["capital"] = float(capital)
        updated["monthly"] = float(monthly)
        if name is not None:
            updated["name"] = name
        save_json_atomic(self.path / DOMAIN_FILES["profile"], updated)
        self.profile_raw = updated
        self.raw["profile"] = {k: updated.get(k) for k in ("capital", "monthly", "note")}

    def fingerprints_report(self) -> dict[str, Any]:
        return {"overall": self.policy_hash, "domains": dict(self.fingerprints)}


def _load_domain_dir(config_dir: Path) -> dict[str, dict[str, Any]]:
    docs: dict[str, dict[str, Any]] = {}
    for domain, filename in DOMAIN_FILES.items():
        docs[domain] = _read_json(config_dir / filename)
    return docs


def _build_config(config_dir: Path) -> Config:
    docs = _load_domain_dir(config_dir)
    profile = docs["profile"]
    registry = docs["registry"]
    decision_raw = docs["decision"]
    advisory_raw = docs["advisory"]
    research = docs["research"]
    sources = docs["sources"]

    _validate_profile(profile)
    _validate_registry(registry)
    _validate_research_domains(research, sources)

    from compass.domain.advisory.policy import advisory_policy_fingerprint, validate_advisory_policy
    from compass.domain.decision.policy import (
        decision_policy_fingerprint,
        resolve_core_from_registry,
        validate_policy,
    )

    try:
        decision_policy = validate_policy(resolve_core_from_registry(copy.deepcopy(decision_raw), registry))
    except ValueError as exc:
        raise ConfigError(f"decision.json: {exc}") from exc
    try:
        advisory_policy = validate_advisory_policy(copy.deepcopy(advisory_raw))
    except ValueError as exc:
        raise ConfigError(f"advisory.json: {exc}") from exc

    def fingerprint_etfs() -> list[dict[str, Any]]:
        keep = ("code", "market", "layer", "sleeve", "exposure", "preferred", "enabled", "substitutes", "tags")
        return [{k: item.get(k) for k in keep} for item in registry.get("etfs") or []]

    fingerprints = {
        "registry": _sha(fingerprint_etfs()),
        "decision": decision_policy_fingerprint(decision_policy),
        "advisory": advisory_policy_fingerprint(advisory_policy),
        "research": _sha(research),
        "sources": _sha(sources),
    }
    policy_hash = _sha(fingerprints)

    # ---- 运行期派生视图 ----
    flow_etfs = [
        {
            "code": item["code"],
            "market": item.get("market") or "sh",
            "name": item.get("name") or item["code"],
            "group": str(item.get("flow_group") or item.get("group") or ""),
            "kind": str(item.get("flow_kind") or item.get("kind") or "broad"),
        }
        for item in registry.get("etfs") or []
        if "flows" in (item.get("tags") or [])
    ]
    research_flows = copy.deepcopy(research.get("flows") or {})
    source_flows = copy.deepcopy(sources.get("flows") or {})
    flows: dict[str, Any] = dict(research_flows)
    for key in ("national_team", "fund_position", "fund_industry"):
        merged = {**(research_flows.get(key) or {}), **(source_flows.get(key) or {})}
        if key == "national_team":
            merged["etfs"] = flow_etfs
            universe = dict(merged.get("universe") or {})
            exclude = source_flows.get("national_team", {}).get("exclude_names")
            if exclude is not None:
                universe["exclude_names"] = exclude
            merged["universe"] = universe
        flows[key] = merged

    instruments: list[dict[str, Any]] = []
    for item in registry.get("etfs") or []:
        sleeve = item.get("sleeve") or ""
        bucket = _SLEEVE_TO_BUCKET.get(sleeve) or str(item.get("layer") or "monitor")
        instruments.append(
            {
                "code": item["code"],
                "name": item.get("name") or item["code"],
                "market": item.get("market") or "sh",
                "bucket": bucket,
                "ref": item.get("exposure") or "",
                "weight": 1.0,
                "active": bool(item.get("enabled", True)),
                "otc": "",
            }
        )

    raw: dict[str, Any] = {
        "meta": {
            "name": profile.get("name") or "个人投资罗盘",
            "version": str(profile.get("version") or "7.0.0"),
            "description": profile.get("note") or "",
        },
        "profile": {k: profile.get(k) for k in ("capital", "monthly", "note")},
        "industry_meta": research.get("industry_meta") or {},
        "research": research,
        "flows": flows,
        "instruments": instruments,
        "sources": sources,
        "registry": registry,
        "config_fingerprint": policy_hash,
    }

    # TLS 策略属于进程级抓取设置：每次加载配置都刷新。
    from compass.sources.http import configure_tls_policy

    configure_tls_policy(raw)

    return Config(
        path=config_dir,
        profile_raw=profile,
        registry_raw=registry,
        decision_raw=decision_raw,
        advisory_raw=advisory_raw,
        research=research,
        sources=sources,
        decision_policy=decision_policy,
        advisory_policy=advisory_policy,
        raw=raw,
        fingerprints=fingerprints,
        policy_hash=policy_hash,
    )


def load_config(path: Path | None = None) -> Config:
    """加载 configs 目录（或其下任一文件所在的目录）。"""
    target = Path(path) if path is not None else CONFIGS
    if target.is_file():
        target = target.parent
    if not target.is_dir():
        raise ConfigError(f"配置目录不存在：{target}")
    return _build_config(target)


def config_fingerprint(config: Config | dict[str, Any] | None = None) -> str:
    if isinstance(config, Config):
        return config.policy_hash
    if isinstance(config, dict):
        value = config.get("config_fingerprint")
        if value:
            return str(value)
        return _sha(config)
    return load_config().policy_hash


def policy_fingerprint(raw: dict[str, Any] | None) -> str:
    """兼容旧调用：优先取统一配置指纹，自定义字典退回规范化哈希。"""
    return config_fingerprint(raw)
