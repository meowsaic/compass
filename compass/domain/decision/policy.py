"""决策层参数文件加载与校验。"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

from compass.paths import ROOT

DEFAULT_POLICY_PATH = ROOT / "configs" / "decision.json"
DEFAULT_REGISTRY_PATH = ROOT / "configs" / "etf_registry.json"
CORE_BUCKETS = ("a_share_broad", "overseas_broad", "gold_commodity")
FIXED_SIGNAL_WEIGHTS = {
    "odds": 0.30,
    "erp": 0.20,
    "trend": 0.25,
    "risk_state": 0.25,
}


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
    if lo < 0 or hi > 0.8 + 1e-12 or lo > hi:
        raise PolicyError("core_equity: 需满足 0 <= min <= max <= 0.8")
    if "max_drawdown" in core:
        max_dd = float(core["max_drawdown"])
        if not (0.0 < max_dd <= 0.5 + 1e-12):
            raise PolicyError("core_equity.max_drawdown: 必须在 (0, 0.5] 内")
    else:
        max_dd = 0.25

    weights = policy.get("signal_weights") or {}
    _validate_weights("signal_weights", weights)
    expected = set(FIXED_SIGNAL_WEIGHTS)
    if set(weights) != expected:
        raise PolicyError(f"signal_weights: 必须且只能包含 {sorted(expected)}")
    for key, value in weights.items():
        if float(value) < 0:
            raise PolicyError(f"signal_weights.{key}: 权重不能为负")
    if abs(sum(float(value) for value in weights.values()) - 1.0) > 1e-9:
        raise PolicyError("signal_weights: 权重和必须严格为 1")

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

    budget = policy.get("budget") or {}
    guardrails = list(budget.get("guardrails") or [])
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
        if threshold >= max_dd - 1e-12 and abs(cap) > 1e-12:
            raise PolicyError(
                f"budget.guardrails: {max_dd:.0%} 最大回撤硬约束对应的上限必须封顶 0"
            )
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
    if int(portfolio.get("min_history_points", 2)) < 2:
        raise PolicyError("portfolio.min_history_points: 至少为 2")
    initial_buildup = policy.get("initial_buildup")
    if initial_buildup is None:
        initial_buildup = {}
    if not isinstance(initial_buildup, dict):
        raise PolicyError("initial_buildup: 必须是对象")
    # 未配置 initial_buildup 时仍按默认 cap=0.40 校验：若 core_equity.min > 0.40 会因
    # 首次建仓上限冲突直接 PolicyError；如需更高下限，请显式配置 initial_buildup.cap >= min。
    raw_cap = initial_buildup.get("cap", 0.40)
    try:
        buildup_cap = float(raw_cap)
    except (TypeError, ValueError) as exc:
        raise PolicyError("initial_buildup.cap: 必须是数字") from exc
    if not (0.0 < buildup_cap <= 0.8 + 1e-12):
        raise PolicyError("initial_buildup.cap: 需满足 0 < cap <= 0.8")
    if buildup_cap < lo - 1e-12:
        raise PolicyError("initial_buildup.cap: 不能小于 core_equity.min（否则首次建仓上限会被抬高）")
    prices = policy.get("prices") or {}
    if int(prices.get("max_age_days", 5)) < 0:
        raise PolicyError("prices.max_age_days: 不能为负")
    basis = str(prices.get("max_age_basis", "calendar_days"))
    if basis not in ("calendar_days",):
        raise PolicyError("prices.max_age_basis: 当前仅支持 calendar_days（自然日，明确口径）")
    datasets = prices.get("history_datasets") or []
    if (
        not isinstance(datasets, list)
        or not datasets
        or any(not isinstance(item, str) or not item for item in datasets)
    ):
        raise PolicyError("prices.history_datasets: 必须是非空字符串列表")

    for bucket_id in CORE_BUCKETS:
        cfg = (policy.get("core") or {}).get(bucket_id)
        if isinstance(cfg, dict) and "codes" in cfg and "etfs" not in cfg:
            raise PolicyError(f"core.{bucket_id}.codes: 必须先经 resolve_core_from_registry 解析")
    _validate_core(policy)
    _validate_rebalance(policy)
    return policy


def resolve_core_from_registry(
    policy: dict[str, Any],
    registry: dict[str, Any] | list[dict[str, Any]],
) -> dict[str, Any]:
    """把 core.*.codes 解析为运行期 etfs 清单（单一 ETF 登记表在此生效）。"""
    entries = registry.get("etfs") if isinstance(registry, dict) else registry
    if not isinstance(entries, list):
        raise PolicyError("etf_registry: 缺少 etfs 列表")
    by_code = {str(item.get("code")): item for item in entries if isinstance(item, dict)}
    core = policy.get("core")
    if not isinstance(core, dict):
        return policy
    for bucket_id in CORE_BUCKETS:
        cfg = core.get(bucket_id)
        if not isinstance(cfg, dict) or "codes" not in cfg:
            continue
        etfs: list[dict[str, Any]] = []
        for raw_code in cfg.get("codes") or []:
            code = str(raw_code)
            entry = by_code.get(code)
            if entry is None:
                raise PolicyError(f"core.{bucket_id}: ETF {code} 未在 etf_registry.json 登记")
            if entry.get("layer") != "core" or entry.get("sleeve") != bucket_id:
                raise PolicyError(
                    f"core.{bucket_id}: ETF {code} 在登记表中不是该核心子仓（layer={entry.get('layer')}, sleeve={entry.get('sleeve')}）"
                )
            etfs.append(
                {
                    "code": code,
                    "market": str(entry.get("market") or "sh"),
                    "name": str(entry.get("name") or code),
                    "ref": str(entry.get("exposure") or code),
                    "substitutes": [str(sub) for sub in entry.get("substitutes") or []],
                    "enabled": bool(entry.get("enabled", True)),
                }
            )
        cfg.pop("codes", None)
        cfg["etfs"] = etfs
    return policy


def _validate_core(policy: dict[str, Any]) -> None:
    core = policy.get("core")
    if not isinstance(core, dict):
        raise PolicyError("core: 必须存在核心层配置")
    a_cfg = core.get("a_share_broad")
    if not isinstance(a_cfg, dict) or not a_cfg.get("etfs"):
        raise PolicyError("core.a_share_broad.etfs: 不能为空")
    seen_codes: set[str] = set()
    all_codes: set[str] = set()
    for bucket_id in ("a_share_broad", "overseas_broad", "gold_commodity"):
        cfg = core.get(bucket_id)
        # a_share_broad 必填；overseas_broad/gold_commodity 为历史可选子仓，
        # 未配置即视为不使用（当前正式核心层只配置沪深300）。
        if cfg is None and bucket_id != "a_share_broad":
            continue
        if not isinstance(cfg, dict):
            raise PolicyError(f"core.{bucket_id}: 必须是对象")
        for key in ("target_weight", "default_weight", "max_weight"):
            if key in cfg:
                value = float(cfg[key])
                if not (0 <= value <= 1):
                    raise PolicyError(f"core.{bucket_id}.{key}: 必须在 0–1 内")
        if float(cfg.get("max_weight", 1.0)) < float(cfg.get("target_weight", cfg.get("default_weight", 0.0))):
            raise PolicyError(f"core.{bucket_id}: target_weight 不能超过 max_weight")
        if bucket_id == "overseas_broad" and float(cfg.get("max_weight", 0.15)) > 0.15 + 1e-12:
            raise PolicyError("core.overseas_broad.max_weight: 不得超过 15%")
        if bucket_id == "gold_commodity" and float(cfg.get("max_weight", 0.10)) > 0.10 + 1e-12:
            raise PolicyError("core.gold_commodity.max_weight: 不得超过 10%")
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
            all_codes.add(code)
            market = str(item.get("market") or "")
            if market not in ("sh", "sz", "bj"):
                raise PolicyError(f"core.{bucket_id}.etfs[{code}].market: 必须是 sh/sz/bj")
    seen_subs: set[str] = set()
    for bucket_id in ("a_share_broad", "overseas_broad", "gold_commodity"):
        cfg = core.get(bucket_id)
        if not isinstance(cfg, dict):
            continue
        for item in cfg.get("etfs") or []:
            code = str(item.get("code") or "")
            subs = item.get("substitutes") or []
            if not isinstance(subs, list):
                raise PolicyError(f"core.{bucket_id}.etfs[{code}].substitutes: 必须是列表")
            for sub in subs:
                sub_code = str(sub)
                if not (sub_code.isdigit() and len(sub_code) == 6):
                    raise PolicyError(f"core.{bucket_id}.etfs[{code}].substitutes: 必须是 6 位代码列表")
                if sub_code in all_codes:
                    raise PolicyError(f"core.substitutes: {sub_code} 与核心 ETF 清单冲突")
                if sub_code in seen_subs or sub_code == code:
                    raise PolicyError(f"core.substitutes: 替代代码重复或与自身冲突 {sub_code}")
                seen_subs.add(sub_code)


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
    outside_policy = str(cfg.get("outside_window_policy", "risk_reduction_only"))
    if outside_policy not in ("risk_reduction_only", "block"):
        raise PolicyError("rebalance.outside_window_policy: 窗口外仅允许风险递减卖出(risk_reduction_only)或 block")


def load_decision_policy(source: dict[str, Any] | str | Path | None = None) -> dict[str, Any]:
    """加载决策参数；source 可为路径、字典或 None（默认 configs/decision.json）。

    当策略文件的核心子仓使用 `codes` 引用 ETF 登记表时，自动从同目录
    etf_registry.json（不存在时退回默认 configs/etf_registry.json）解析。
    """
    if isinstance(source, dict):
        raw = copy.deepcopy(source)
        core = raw.get("core") if isinstance(raw, dict) else None
        needs_registry = isinstance(core, dict) and any(
            isinstance(core.get(bucket), dict) and "codes" in core[bucket] and "etfs" not in core[bucket]
            for bucket in CORE_BUCKETS
        )
        if needs_registry:
            if not DEFAULT_REGISTRY_PATH.exists():
                raise PolicyError(f"ETF 登记表不存在：{DEFAULT_REGISTRY_PATH}")
            with open(DEFAULT_REGISTRY_PATH, encoding="utf-8") as f:
                raw = resolve_core_from_registry(raw, json.load(f))
        return validate_policy(raw)
    path = Path(source) if source is not None else DEFAULT_POLICY_PATH
    if not path.exists():
        raise PolicyError(f"决策层参数文件不存在：{path}")
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    core = raw.get("core") if isinstance(raw, dict) else None
    needs_registry = isinstance(core, dict) and any(
        isinstance(core.get(bucket), dict) and "codes" in core[bucket] and "etfs" not in core[bucket]
        for bucket in CORE_BUCKETS
    )
    if needs_registry:
        registry_path = path.parent / "etf_registry.json"
        if not registry_path.exists():
            registry_path = DEFAULT_REGISTRY_PATH
        if not registry_path.exists():
            raise PolicyError(f"ETF 登记表不存在：{registry_path}")
        with open(registry_path, encoding="utf-8") as f:
            registry = json.load(f)
        raw = resolve_core_from_registry(raw, registry)
    return validate_policy(raw)


def _fingerprint_payload(policy: dict[str, Any]) -> dict[str, Any]:
    """只剔除明确路径的纯展示字段，避免误删未来新增的语义字段。"""
    payload = copy.deepcopy(policy)
    payload.pop("description", None)
    core = payload.get("core")
    if isinstance(core, dict):
        for bucket in core.values():
            if not isinstance(bucket, dict):
                continue
            bucket.pop("name", None)
            for etf in bucket.get("etfs") or []:
                if isinstance(etf, dict):
                    etf.pop("name", None)
    odds = payload.get("odds")
    if isinstance(odds, dict):
        for item in odds.get("indicators") or []:
            if isinstance(item, dict):
                item.pop("name", None)
    trend = payload.get("trend")
    if isinstance(trend, dict):
        for item in trend.get("components") or []:
            if isinstance(item, dict):
                item.pop("name", None)
    return payload


def decision_policy_fingerprint(policy: dict[str, Any] | str | Path | None = None) -> str:
    """决策参数稳定指纹：剔除明确路径的展示字段后做规范化 JSON 并取 SHA-256。"""
    if not isinstance(policy, dict):
        policy = load_decision_policy(policy)
    canonical = json.dumps(
        _fingerprint_payload(policy),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


_POLICY_CORE_BUCKETS = ("a_share_broad", "overseas_broad", "gold_commodity")
_CONFIG_POLICY_BUCKET = {
    "broad": "a_share_broad",
    "overseas": "overseas_broad",
    "gold": "gold_commodity",
    "defensive": "defensive",
}


def detect_config_conflicts(
    config: dict[str, Any] | None,
    policy: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    """检测 config.json 与 decision_policy.json 的跨配置冲突；只报告、不自动修改。"""
    conflicts: list[dict[str, Any]] = []
    cfg = config if isinstance(config, dict) else {}
    pol = policy if isinstance(policy, dict) else {}

    rules = cfg.get("rules") if isinstance(cfg.get("rules"), dict) else {}
    core_equity = pol.get("core_equity") if isinstance(pol.get("core_equity"), dict) else {}
    if "max_equity" in rules:
        try:
            config_max = float(rules["max_equity"])
            policy_max = float(core_equity.get("max", 0.8))
        except (TypeError, ValueError):
            config_max = policy_max = None
        if config_max is not None and policy_max is not None and abs(config_max - policy_max) > 1e-9:
            if policy_max < config_max:
                detail = (
                    f"decision_policy.json core_equity.max={policy_max:g} 比 config.json "
                    f"rules.max_equity={config_max:g} 更保守"
                )
            else:
                detail = (
                    f"config.json rules.max_equity={config_max:g} 与 decision_policy.json "
                    f"core_equity.max={policy_max:g} 不一致"
                )
            conflicts.append(
                {
                    "severity": "warning",
                    "code": "equity_cap_mismatch",
                    "message": (
                        f"{detail}；仅影响旧分析/回测，新决策不使用旧值，如需统一请改 config"
                    ),
                    "details": {
                        "config_max_equity": config_max,
                        "policy_core_equity_max": policy_max,
                        "policy_max_omitted_default": "max" not in core_equity,
                    },
                }
            )

    exposure: dict[str, dict[str, str]] = {}
    core = pol.get("core") if isinstance(pol.get("core"), dict) else {}
    for bucket_id in _POLICY_CORE_BUCKETS:
        bucket = core.get(bucket_id) if isinstance(core.get(bucket_id), dict) else {}
        if not bool(bucket.get("enabled", True)):
            continue
        for etf in bucket.get("etfs") or []:
            if not isinstance(etf, dict):
                continue
            code = str(etf.get("code") or "").strip()
            if not code:
                continue
            exposure.setdefault(code, {"bucket": bucket_id, "kind": "core", "via": code})
            for sub in etf.get("substitutes") or []:
                sub_code = str(sub).strip()
                if sub_code:
                    exposure.setdefault(
                        sub_code, {"bucket": bucket_id, "kind": "substitute", "via": code}
                    )

    config_entries: list[tuple[str, str]] = []
    for ins in cfg.get("instruments") or []:
        if not isinstance(ins, dict):
            continue
        code = str(ins.get("code") or "").strip()
        if not code:
            continue
        config_entries.append((code, str(ins.get("bucket") or "")))

    buckets_by_code: dict[str, list[str]] = {}
    for code, bucket in config_entries:
        buckets_by_code.setdefault(code, []).append(bucket)
    for code, buckets in sorted(buckets_by_code.items()):
        unique_buckets = list(dict.fromkeys(buckets))
        if len(unique_buckets) > 1:
            conflicts.append(
                {
                    "severity": "blocker",
                    "code": "config_duplicate_code",
                    "message": (
                        f"config.json 中 ETF {code} 重复出现在不同桶："
                        f"{'、'.join(unique_buckets)}；会导致桶归属不确定"
                    ),
                    "details": {"code": code, "config_buckets": unique_buckets},
                }
            )

    seen_codes: set[str] = set()
    for code, config_bucket in config_entries:
        if code in seen_codes:
            continue
        seen_codes.add(code)
        match = exposure.get(code)
        if not match:
            continue
        policy_bucket = match["bucket"]
        if config_bucket == "defensive" and policy_bucket != "defensive":
            conflicts.append(
                {
                    "severity": "blocker",
                    "code": "defensive_mapping_conflict",
                    "message": (
                        f"ETF {code} 在 config.json 中属于 defensive，但在 decision_policy.json 中"
                        f"映射到 {policy_bucket}；防御工具映射会被核心 exposure 覆盖"
                    ),
                    "details": {
                        "code": code,
                        "config_bucket": config_bucket,
                        "policy_bucket": policy_bucket,
                        "policy_kind": match["kind"],
                    },
                }
            )
            continue
        mapped_config_bucket = _CONFIG_POLICY_BUCKET.get(config_bucket)
        if mapped_config_bucket != policy_bucket:
            conflicts.append(
                {
                    "severity": "blocker",
                    "code": "etf_bucket_mismatch",
                    "message": (
                        f"ETF {code} 的桶不一致：config.json={config_bucket or '—'}，"
                        f"decision_policy.json={policy_bucket}"
                    ),
                    "details": {
                        "code": code,
                        "config_bucket": config_bucket,
                        "policy_bucket": policy_bucket,
                        "policy_kind": match["kind"],
                    },
                }
            )
        else:
            conflicts.append(
                {
                    "severity": "warning",
                    "code": "etf_duplicate_same_bucket",
                    "message": (
                        f"ETF {code} 同时出现在 config.json（{config_bucket}）与 "
                        f"decision_policy.json（{policy_bucket}，{match['kind']}），需保持两处定义同步"
                    ),
                    "details": {
                        "code": code,
                        "config_bucket": config_bucket,
                        "policy_bucket": policy_bucket,
                        "policy_kind": match["kind"],
                    },
                }
            )

    order = {"blocker": 0, "warning": 1}
    conflicts.sort(
        key=lambda item: (
            order.get(str(item.get("severity")), 9),
            str(item.get("code")),
            str((item.get("details") or {}).get("code", "")),
        )
    )
    return conflicts
