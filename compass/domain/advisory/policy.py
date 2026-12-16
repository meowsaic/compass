"""建议层参数文件加载与校验（纯计算，不依赖存储/服务/框架）。"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

from compass.paths import ROOT

ADVISORY_SCHEMA = "advisory_snapshot.v1"
DEFAULT_ADVISORY_POLICY_PATH = ROOT / "advisory_policy.json"
REQUIRED_WEIGHTS = {
    "valuation": 0.35,
    "trend": 0.25,
    "relative_strength": 0.25,
    "flow": 0.15,
}
ALLOWED_GROUPS = {"dividend_value", "industry", "theme"}
ALLOWED_BENCHMARK_TYPES = {"cs", "sw"}


class AdvisoryPolicyError(ValueError):
    """建议层参数不合法。"""


def _require_number(where: str, value: Any, *, minimum: float | None = None) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise AdvisoryPolicyError(f"{where}: 必须是数字") from exc
    if minimum is not None and number < minimum:
        raise AdvisoryPolicyError(f"{where}: 不能小于 {minimum}")
    return number


def _require_int(where: str, value: Any, *, minimum: int = 0) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError) as exc:
        raise AdvisoryPolicyError(f"{where}: 必须是整数") from exc
    if number < minimum:
        raise AdvisoryPolicyError(f"{where}: 不能小于 {minimum}")
    return number


def _validate_scope(policy: dict[str, Any]) -> None:
    scope = policy.get("scope")
    if not isinstance(scope, dict):
        raise AdvisoryPolicyError("scope: 必须存在对象")
    for key in ("produces_orders", "affects_core_weight", "enters_core_backtest"):
        if scope.get(key) is not False:
            raise AdvisoryPolicyError(f"scope.{key}: 必须固定为 false（建议层只给研究建议）")


def _validate_weights(policy: dict[str, Any]) -> None:
    weights = policy.get("weights")
    if not isinstance(weights, dict):
        raise AdvisoryPolicyError("weights: 必须存在对象")
    if set(weights) != set(REQUIRED_WEIGHTS):
        raise AdvisoryPolicyError(
            f"weights: 必须且只能包含 {sorted(REQUIRED_WEIGHTS)}"
        )
    for key, required in REQUIRED_WEIGHTS.items():
        value = _require_number(f"weights.{key}", weights.get(key), minimum=0.0)
        if abs(value - required) > 1e-9:
            raise AdvisoryPolicyError(f"weights.{key}: 固定为 {required:.2f}")
    if abs(sum(float(value) for value in weights.values()) - 1.0) > 1e-9:
        raise AdvisoryPolicyError("weights: 权重和必须严格为 1")


def _validate_grades(policy: dict[str, Any]) -> None:
    grades = policy.get("grades")
    if not isinstance(grades, dict):
        raise AdvisoryPolicyError("grades: 必须存在对象")
    attention = grades.get("attention") or {}
    not_now = grades.get("not_now") or {}
    insufficient = grades.get("insufficient") or {}
    _require_number("grades.attention.score_min", attention.get("score_min", 0.60), minimum=0.0)
    _require_number("grades.attention.coverage_min", attention.get("coverage_min", 0.75), minimum=0.0)
    _require_number("grades.not_now.score_max", not_now.get("score_max", 0.40), minimum=0.0)
    _require_number("grades.not_now.coverage_min", not_now.get("coverage_min", 0.50), minimum=0.0)
    _require_number(
        "grades.insufficient.coverage_below", insufficient.get("coverage_below", 0.50), minimum=0.0
    )


def _validate_valuation(policy: dict[str, Any]) -> None:
    cfg = policy.get("valuation")
    if not isinstance(cfg, dict):
        raise AdvisoryPolicyError("valuation: 必须存在对象")
    if _require_int("valuation.min_months", cfg.get("min_months", 36), minimum=2) < 36:
        raise AdvisoryPolicyError("valuation.min_months: 至少为 36 个月")
    for kind in ("sw", "cs"):
        block = cfg.get(kind)
        if not isinstance(block, dict):
            raise AdvisoryPolicyError(f"valuation.{kind}: 必须存在对象")
        metrics = block.get("metrics")
        if not isinstance(metrics, list) or not metrics:
            raise AdvisoryPolicyError(f"valuation.{kind}.metrics: 不能为空")
        total = 0.0
        fields: set[str] = set()
        for idx, metric in enumerate(metrics):
            if not isinstance(metric, dict):
                raise AdvisoryPolicyError(f"valuation.{kind}.metrics[{idx}]: 必须是对象")
            field = str(metric.get("field") or "").strip()
            if not field:
                raise AdvisoryPolicyError(f"valuation.{kind}.metrics[{idx}].field: 不能为空")
            if field in fields:
                raise AdvisoryPolicyError(f"valuation.{kind}.metrics: 字段重复 {field}")
            fields.add(field)
            weight = _require_number(
                f"valuation.{kind}.metrics[{idx}].weight", metric.get("weight", 1.0), minimum=0.0
            )
            if weight <= 0:
                raise AdvisoryPolicyError(f"valuation.{kind}.metrics[{idx}].weight: 必须大于 0")
            total += weight
            direction = int(metric.get("direction", -1))
            if direction not in (-1, 1):
                raise AdvisoryPolicyError(
                    f"valuation.{kind}.metrics[{idx}].direction: 只能是 -1 或 1"
                )
        if abs(total - 1.0) > 1e-9:
            raise AdvisoryPolicyError(f"valuation.{kind}.metrics: 权重和必须为 1")
    sw_fields = {str(m.get("field")) for m in cfg["sw"]["metrics"]}
    if not {"pe", "pb", "dy"}.issubset(sw_fields):
        raise AdvisoryPolicyError("valuation.sw.metrics: 必须包含 pe/pb/dy")
    if {str(m.get("field")) for m in cfg["cs"]["metrics"]} != {"pe"}:
        raise AdvisoryPolicyError("valuation.cs.metrics: 只允许 pe")


def _validate_trend(policy: dict[str, Any]) -> None:
    cfg = policy.get("trend")
    if not isinstance(cfg, dict):
        raise AdvisoryPolicyError("trend: 必须存在对象")
    fast = _require_int("trend.fast_ma_months", cfg.get("fast_ma_months", 6), minimum=2)
    slow = _require_int("trend.slow_ma_months", cfg.get("slow_ma_months", 12), minimum=fast + 1)
    min_months = _require_int("trend.min_months", cfg.get("min_months", 12), minimum=slow)
    if min_months < slow:
        raise AdvisoryPolicyError("trend.min_months: 不能小于 slow_ma_months")


def _validate_relative_strength(policy: dict[str, Any]) -> None:
    cfg = policy.get("relative_strength")
    if not isinstance(cfg, dict):
        raise AdvisoryPolicyError("relative_strength: 必须存在对象")
    benchmark = cfg.get("benchmark")
    if not isinstance(benchmark, dict) or not str(benchmark.get("ref") or "").strip():
        raise AdvisoryPolicyError("relative_strength.benchmark: 必须指定基准")
    _require_int("relative_strength.lookback_months", cfg.get("lookback_months", 6), minimum=1)
    if _require_int("relative_strength.min_months", cfg.get("min_months", 24), minimum=2) < 24:
        raise AdvisoryPolicyError("relative_strength.min_months: 至少为 24 个月")


def _validate_flow(policy: dict[str, Any]) -> None:
    cfg = policy.get("flow")
    if not isinstance(cfg, dict):
        raise AdvisoryPolicyError("flow: 必须存在对象")
    datasets = cfg.get("datasets")
    if not isinstance(datasets, list) or not datasets or any(not str(item) for item in datasets):
        raise AdvisoryPolicyError("flow.datasets: 必须是非空字符串列表")
    window = _require_int("flow.window_days", cfg.get("window_days", 20), minimum=1)
    min_points = _require_int("flow.min_points", cfg.get("min_points", 21), minimum=2)
    if min_points < window + 1:
        raise AdvisoryPolicyError("flow.min_points: 不能小于 window_days + 1")
    _require_int("flow.max_age_days", cfg.get("max_age_days", 10), minimum=0)
    _require_int("flow.available_lag_days", cfg.get("available_lag_days", 1), minimum=0)
    scale = _require_number("flow.score_scale_pct", cfg.get("score_scale_pct", 0.10), minimum=0.0)
    if scale <= 0:
        raise AdvisoryPolicyError("flow.score_scale_pct: 必须大于 0")


def _validate_vehicle(policy: dict[str, Any]) -> None:
    cfg = policy.get("vehicle")
    if not isinstance(cfg, dict):
        raise AdvisoryPolicyError("vehicle: 必须存在对象")
    _require_number("vehicle.min_aum_yi", cfg.get("min_aum_yi", 5.0), minimum=0.0)
    _require_int("vehicle.min_listed_days", cfg.get("min_listed_days", 180), minimum=0)
    _require_int("vehicle.max_price_age_days", cfg.get("max_price_age_days", 10), minimum=0)
    _require_int("vehicle.max_alternatives", cfg.get("max_alternatives", 2), minimum=0)
    if str(cfg.get("liquidity_basis") or "") != "aum_proxy":
        raise AdvisoryPolicyError("vehicle.liquidity_basis: 固定为 aum_proxy")
    if cfg.get("liquidity_verified") is not False:
        raise AdvisoryPolicyError("vehicle.liquidity_verified: 固定为 false")


def _validate_exposures(policy: dict[str, Any]) -> None:
    exposures = policy.get("exposures")
    if not isinstance(exposures, list) or not exposures:
        raise AdvisoryPolicyError("exposures: 白名单不能为空")
    seen_ids: set[str] = set()
    seen_tracking: dict[str, str] = {}
    for idx, item in enumerate(exposures):
        where = f"exposures[{idx}]"
        if not isinstance(item, dict):
            raise AdvisoryPolicyError(f"{where}: 必须是对象")
        exposure_id = str(item.get("id") or "").strip()
        if not exposure_id:
            raise AdvisoryPolicyError(f"{where}.id: 不能为空")
        if exposure_id in seen_ids:
            raise AdvisoryPolicyError(f"{where}.id: 重复 {exposure_id}")
        seen_ids.add(exposure_id)
        if not str(item.get("name") or "").strip():
            raise AdvisoryPolicyError(f"{where}.name: 不能为空")
        group = str(item.get("group") or "")
        if group not in ALLOWED_GROUPS:
            raise AdvisoryPolicyError(f"{where}.group: 只能是 {sorted(ALLOWED_GROUPS)}")
        watch_only = bool(item.get("watch_only", False))
        benchmark = item.get("benchmark")
        if benchmark is None:
            if not watch_only:
                raise AdvisoryPolicyError(f"{where}.benchmark: 非观察名单标的必须指定基准")
        else:
            if not isinstance(benchmark, dict):
                raise AdvisoryPolicyError(f"{where}.benchmark: 必须是对象或 null")
            kind = str(benchmark.get("type") or "")
            if kind not in ALLOWED_BENCHMARK_TYPES:
                raise AdvisoryPolicyError(f"{where}.benchmark.type: 只能是 cs / sw")
            if not str(benchmark.get("ref") or "").strip():
                raise AdvisoryPolicyError(f"{where}.benchmark.ref: 不能为空")
        tracking = item.get("tracking_exact")
        if (
            not isinstance(tracking, list)
            or not tracking
            or any(not isinstance(value, str) or not value.strip() for value in tracking)
        ):
            raise AdvisoryPolicyError(f"{where}.tracking_exact: 必须是非空字符串列表")
        for value in tracking:
            key = value.strip()
            owner = seen_tracking.get(key)
            if owner is not None:
                raise AdvisoryPolicyError(
                    f"{where}.tracking_exact: 跟踪标的 {key!r} 已映射到 {owner}"
                )
            seen_tracking[key] = exposure_id


def validate_advisory_policy(policy: dict[str, Any]) -> dict[str, Any]:
    """校验建议层参数并返回原字典（保持可读）。"""
    if not isinstance(policy, dict):
        raise AdvisoryPolicyError("建议层参数必须是对象")
    if not str(policy.get("version") or "").strip():
        raise AdvisoryPolicyError("version: 不能为空")
    _validate_scope(policy)
    _validate_weights(policy)
    _validate_grades(policy)
    _validate_valuation(policy)
    _validate_trend(policy)
    _validate_relative_strength(policy)
    _validate_flow(policy)
    _validate_vehicle(policy)
    _validate_exposures(policy)
    return policy


def load_advisory_policy(source: dict[str, Any] | str | Path | None = None) -> dict[str, Any]:
    """加载建议层参数；source 可为路径、字典或 None（仓库根 advisory_policy.json）。"""
    if isinstance(source, dict):
        return validate_advisory_policy(copy.deepcopy(source))
    path = Path(source) if source is not None else DEFAULT_ADVISORY_POLICY_PATH
    if not path.exists():
        raise AdvisoryPolicyError(f"建议层参数文件不存在：{path}")
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    return validate_advisory_policy(raw)


def _fingerprint_payload(policy: dict[str, Any]) -> dict[str, Any]:
    payload = copy.deepcopy(policy)
    payload.pop("description", None)
    return payload


def advisory_policy_fingerprint(policy: dict[str, Any] | str | Path | None = None) -> str:
    """建议层参数稳定指纹：剔除 description 后规范化 JSON 取 SHA-256。"""
    if not isinstance(policy, dict):
        policy = load_advisory_policy(policy)
    canonical = json.dumps(
        _fingerprint_payload(policy),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()
