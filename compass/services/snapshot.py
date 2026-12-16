"""将本地 Web 读模型导出为可静态托管的只读 JSON 快照。

导出只打开只读 SQLite 连接，不运行迁移、联网抓取或策略重算。输出面向浏览器，
因此交易备注、凭据字段和本机路径不会进入快照。
"""
from __future__ import annotations

import json
import math
import re
from datetime import date, datetime
from pathlib import Path
from typing import Any

from compass import SCHEMA_VERSION, __version__
from compass.config import POLICY_KEYS, load_config, policy_fingerprint
from compass.paths import CONFIG, DB
from compass.services import frame_cache
from compass.services.advisory import cached_advisory_snapshot
from compass.services.decision import cached_decision_snapshot
from compass.services.flows import fund_industry_view
from compass.services.queries import Queries
from compass.storage.repositories import Store

FLOW_RANGES = ("1y", "3y", "5y", "all")
FLOW_GRANULARITIES = ("day", "week", "month")
QUALITY_KEYS = (
    "checked_at",
    "analysis_ready",
    "decision_ready",
    "blockers",
    "warnings",
    "decision_issues",
    "status",
    "analysis_status",
    "decision_status",
    "issue_count",
    "blocking_issue_count",
    "decision_blocker_count",
    "decision_warning_count",
    "issues",
    "readiness_note",
)
TRANSACTION_KEYS = (
    "id",
    "date",
    "side",
    "code",
    "market",
    "name",
    "bucket",
    "shares",
    "price",
    "fee",
    "seq",
)
SENSITIVE_KEY_RE = re.compile(
    r"(password|passwd|secret|token|cookie|authorization|api[_-]?key|"
    r"db_path|config_path|cache_dir|log_file|credential)",
    re.IGNORECASE,
)
WINDOWS_PATH_RE = re.compile(r"(?:[A-Za-z]:[\\/]|\\\\)[^\s\"'<>]+")
POSIX_PATH_RE = re.compile(r"(?<![:\w])/(?:home|Users|mnt|tmp|var/folders)/[^\s\"'<>]+")


def _normalize(value: Any) -> Any:
    """把 numpy/pandas/日期等运行时值转换为严格 JSON 值，并处理非有限数。"""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    item = getattr(value, "item", None)
    if callable(item):
        try:
            return _normalize(item())
        except (TypeError, ValueError):
            pass
    if isinstance(value, dict):
        return {str(k): _normalize(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_normalize(v) for v in value]
    return str(value)


class _Sanitizer:
    def __init__(self, extra_roots: tuple[Path, ...] = ()) -> None:
        roots = (Path.cwd(), Path.home(), DB.parent, CONFIG.parent, *extra_roots)
        replacements: set[str] = set()
        for root in roots:
            text = str(root.resolve())
            replacements.add(text)
            replacements.add(text.replace("\\", "/"))
        self.replacements = sorted((r for r in replacements if len(r) >= 3), key=len, reverse=True)

    def clean(self, value: Any) -> Any:
        value = _normalize(value)
        return self._clean_normalized(value)

    def _clean_normalized(self, value: Any) -> Any:
        if isinstance(value, str):
            text = value
            for root in self.replacements:
                text = text.replace(root, "[本地路径]")
            text = WINDOWS_PATH_RE.sub("[本地路径]", text)
            text = POSIX_PATH_RE.sub("[本地路径]", text)
            return text
        if isinstance(value, list):
            return [self._clean_normalized(item) for item in value]
        if isinstance(value, dict):
            result = {}
            for key, item in value.items():
                if SENSITIVE_KEY_RE.search(str(key)):
                    continue
                result[key] = self._clean_normalized(item)
            return result
        return value


def _artifact_info(info: Any) -> dict[str, Any] | None:
    return info.__dict__ if info is not None else None


def export_snapshot(
    output_dir: Path,
    *,
    db_path: Path | str | None = None,
    config_path: Path | str | None = None,
) -> dict[str, Any]:
    """导出全部只读页面所需 JSON，返回不含个人明细的文件统计。"""
    # 先解析为绝对路径：相对路径（如 data/compass.db）的 parent 只是 "data"，
    # 直接作为隐私检查 forbidden 子串会把快照里的正常词误判为本机路径。
    database = Path(db_path or DB).resolve()
    if not database.exists():
        raise FileNotFoundError(f"数据库不存在：{database}")
    config_file = Path(config_path).resolve() if config_path else None

    # 视图缓存默认会写入 data/cache；快照导出不需要更新任何缓存文件。
    frame_cache._dump = lambda *args, **kwargs: None  # type: ignore[method-assign]

    store = Store(database, readonly=True)
    config = load_config(config_file)
    queries = Queries(store, config)
    sanitizer_roots = [database.parent]
    if config_file is not None:
        sanitizer_roots.append(config_file.parent)
    sanitize = _Sanitizer(tuple(sanitizer_roots)).clean
    fingerprint = policy_fingerprint(config.raw)

    analysis = queries.analysis()
    quality = queries.quality()
    analysis_info = store.artifacts.info("analysis")
    overview = {
        "analysis": analysis,
        "portfolio": queries.portfolio_view(analysis),
        "freshness": queries.freshness(),
        "quality": {k: quality.get(k) for k in QUALITY_KEYS},
        "config_hash": fingerprint,
        # 静态快照没有后台任务，保持与实时 API 相同的字段形状。
        "analysis_status": {
            "task": None,
            "artifact_generated_at": analysis_info.generated_at if analysis_info else None,
        },
    }

    portfolio = queries.portfolio_view()
    portfolio["transactions"] = [
        {key: tx.to_dict().get(key) for key in TRANSACTION_KEYS}
        for tx in store.portfolio.transactions()
    ]
    portfolio["has_account"] = store.portfolio.has_account()

    backtest = {
        "backtest": store.artifacts.get("backtest") or {},
        "info": _artifact_info(store.artifacts.info("backtest")),
        "history": store.artifacts.history("backtest", 10),
        "config_hash": fingerprint,
        "engine_version": __version__,
    }

    safe_config = {
        "meta": config.raw.get("meta") or {},
        "profile": config.raw.get("profile") or {},
        **{key: config.raw.get(key) for key in POLICY_KEYS if key in config.raw},
    }
    from compass.domain.decision import (
        decision_policy_fingerprint,
        detect_config_conflicts,
        load_decision_policy,
    )

    decision_policy_error: str | None = None
    decision_fingerprint: str | None = None
    config_conflicts: list[dict[str, Any]] = []
    try:
        decision_policy = load_decision_policy()
        decision_fingerprint = decision_policy_fingerprint(decision_policy)
        config_conflicts = detect_config_conflicts(config.raw, decision_policy)
    except Exception as exc:  # noqa: BLE001
        decision_policy_error = str(exc)

    files: dict[str, Any] = {
        "health": {
            "ok": True,
            "version": __version__,
            "schema_version": SCHEMA_VERSION,
            "mode": "snapshot",
            "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "analysis_generated_at": analysis.get("generated_at"),
        },
        "overview": overview,
        "config": {
            "config": safe_config,
            "policy_hash": fingerprint,
            "decision_policy_fingerprint": decision_fingerprint,
            "decision_policy_error": decision_policy_error,
            "config_conflicts": config_conflicts,
            "config_conflicts_blocking": any(
                item.get("severity") == "blocker" for item in config_conflicts
            ),
        },
        "industries": {
            "industries": analysis.get("industries", []),
            "indices": analysis.get("indices", []),
            "ai_assets": analysis.get("ai_assets", []),
            "as_of": analysis.get("as_of"),
        },
        "portfolio": portfolio,
        "backtest": backtest,
        "decision": cached_decision_snapshot(store, config=config.raw),
        "advisory": cached_advisory_snapshot(store, config=config.raw),
        "decision-snapshots": queries.decision_snapshots(limit=12),
        "industry-position": fund_industry_view(store, config),
    }

    for trend_range in FLOW_RANGES:
        for granularity in FLOW_GRANULARITIES:
            key = f"flows-{trend_range}-{granularity}"
            files[key] = queries.flows(trend_range=trend_range, granularity=granularity)

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    for old in output.glob("*.json"):
        old.unlink()

    manifest = []
    for stem, payload in files.items():
        target = output / f"{stem}.json"
        temporary = target.with_suffix(".json.tmp")
        text = json.dumps(sanitize(payload), ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        temporary.write_text(text, encoding="utf-8")
        temporary.replace(target)
        manifest.append({"file": target.name, "bytes": target.stat().st_size})

    # 在构建前再次检查落盘文本，避免本机路径因字符串形式变化而泄露。
    forbidden = [str(Path.cwd().resolve()), str(Path.home().resolve()), str(database.parent)]
    if config_file is not None:
        forbidden.append(str(config_file.parent))
    for item in manifest:
        path = output / item["file"]
        text = path.read_text(encoding="utf-8")
        for value in forbidden:
            if value and value in text:
                raise RuntimeError(f"快照隐私检查未通过：{item['file']} 含未清理的本机路径")
        json.loads(text)

    return {
        "output_dir": str(output),
        "file_count": len(manifest),
        "total_bytes": sum(item["bytes"] for item in manifest),
        "files": sorted(manifest, key=lambda item: item["bytes"], reverse=True),
        "transaction_count": len(portfolio["transactions"]),
    }
