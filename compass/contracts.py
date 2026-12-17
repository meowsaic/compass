"""Web API 与静态快照共用的响应契约：字段清单、路由 payload 与快照文件清单。"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from compass import SCHEMA_VERSION, __version__
from compass.config import POLICY_KEYS, Config, policy_fingerprint
from compass.services.advisory import cached_advisory_snapshot
from compass.services.data_service import DataService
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


@dataclass
class RouteContext:
    """payload builder 的只读上下文；snapshot=True 时按静态快照口径降级。"""

    store: Store
    config: Config
    queries: Queries
    snapshot: bool = False
    latest_task: Callable[[], dict[str, Any] | None] | None = None
    verify: Callable[[], dict[str, Any]] | None = None
    data: DataService | None = None

    @property
    def data_service(self) -> DataService:
        if self.data is None:
            self.data = DataService(self.store)
        return self.data


def health_payload(ctx: RouteContext) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "ok": True,
        "version": __version__,
        "schema_version": SCHEMA_VERSION,
    }
    if ctx.snapshot:
        analysis = ctx.queries.analysis()
        payload.update(
            {
                "mode": "snapshot",
                "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                "analysis_generated_at": analysis.get("generated_at"),
            }
        )
    return payload


def overview_payload(ctx: RouteContext) -> dict[str, Any]:
    analysis = ctx.queries.analysis()
    quality = ctx.queries.quality()
    info = ctx.data_service.artifact_info("analysis")
    task = ctx.latest_task() if ctx.latest_task is not None else None
    return {
        "analysis": analysis,
        "portfolio": ctx.queries.portfolio_view(analysis),
        "freshness": ctx.queries.freshness(),
        "quality": {key: quality.get(key) for key in QUALITY_KEYS if key in quality},
        "config_hash": policy_fingerprint(ctx.config.raw),
        # 静态快照没有后台任务，保持与实时 API 相同的字段形状。
        "analysis_status": {
            "task": task,
            "artifact_generated_at": info.generated_at if info else None,
        },
    }


def config_payload(ctx: RouteContext) -> dict[str, Any]:
    raw = ctx.config.raw
    if ctx.snapshot:
        config_data: dict[str, Any] = {
            "meta": raw.get("meta") or {},
            "profile": raw.get("profile") or {},
            **{key: raw.get(key) for key in POLICY_KEYS if key in raw},
        }
    else:
        config_data = raw
    from compass.domain.decision import (
        decision_policy_fingerprint,
        detect_config_conflicts,
        load_decision_policy,
    )

    decision_policy_error: str | None = None
    decision_fingerprint: str | None = None
    conflicts: list[dict[str, Any]] = []
    try:
        decision_policy = load_decision_policy()
        decision_fingerprint = decision_policy_fingerprint(decision_policy)
        conflicts = detect_config_conflicts(raw, decision_policy)
    except Exception as exc:  # noqa: BLE001 - 决策参数不可用时接口仍需可读
        decision_policy_error = str(exc)
    return {
        "config": config_data,
        "policy_hash": policy_fingerprint(raw),
        "decision_policy_fingerprint": decision_fingerprint,
        "decision_policy_error": decision_policy_error,
        "config_conflicts": conflicts,
        "config_conflicts_blocking": any(
            item.get("severity") == "blocker" for item in conflicts
        ),
    }


def industries_payload(ctx: RouteContext) -> dict[str, Any]:
    analysis = ctx.queries.analysis()
    return {
        "industries": analysis.get("industries", []),
        "indices": analysis.get("indices", []),
        "ai_assets": analysis.get("ai_assets", []),
        "as_of": analysis.get("as_of"),
    }


def flows_payload(
    ctx: RouteContext,
    *,
    range: str = "3y",
    granularity: str = "week",
) -> dict[str, Any]:
    return ctx.queries.flows(trend_range=range, granularity=granularity)


def industry_position_payload(ctx: RouteContext) -> dict[str, Any]:
    return fund_industry_view(ctx.store, ctx.config)


def decision_payload(ctx: RouteContext, *, as_of: str | None = None) -> dict[str, Any]:
    return cached_decision_snapshot(
        ctx.store,
        as_of=as_of,
        config=ctx.config.raw,
    )


def decision_snapshots_payload(ctx: RouteContext, *, limit: int = 12) -> dict[str, Any]:
    return ctx.queries.decision_snapshots(limit=max(1, min(60, limit)))


def advisory_payload(ctx: RouteContext, *, as_of: str | None = None) -> dict[str, Any]:
    return cached_advisory_snapshot(
        ctx.store,
        as_of=as_of,
        config=ctx.config.raw,
    )


def source_health_payload(ctx: RouteContext) -> dict[str, Any]:
    return ctx.queries.source_health()


def backtest_payload(ctx: RouteContext) -> dict[str, Any]:
    info = ctx.data_service.artifact_info("backtest")
    return {
        "backtest": ctx.data_service.artifact_payload("backtest") or {},
        "info": info.__dict__ if info is not None else None,
        "history": ctx.data_service.artifact_history("backtest", 10),
        "config_hash": policy_fingerprint(ctx.config.raw),
        "engine_version": __version__,
    }


def portfolio_payload(ctx: RouteContext) -> dict[str, Any]:
    view = ctx.queries.portfolio_view()
    transactions = ctx.queries.portfolio.transactions()
    if ctx.snapshot:
        # 静态快照面向浏览器托管，交易备注与内部字段不进入快照。
        view["transactions"] = [
            {key: tx.to_dict().get(key) for key in TRANSACTION_KEYS}
            for tx in transactions
        ]
    else:
        view["transactions"] = [tx.to_dict() for tx in transactions]
    view["has_account"] = ctx.queries.portfolio.has_account()
    return view


def data_payload(ctx: RouteContext) -> dict[str, Any]:
    if ctx.verify is None:
        raise RuntimeError("数据质量接口需要数据库校验回调")
    quality = ctx.queries.quality()
    return {
        **quality,
        "fetch_log": ctx.data_service.fetch_log(100),
        "artifacts": [artifact.__dict__ for artifact in ctx.data_service.artifact_list()],
        "verification": ctx.verify(),
    }


# 路径 → payload builder（GET 读模型统一入口）。
API_ROUTES: dict[str, Callable[..., Any]] = {
    "/api/health": health_payload,
    "/api/overview": overview_payload,
    "/api/config": config_payload,
    "/api/industries": industries_payload,
    "/api/flows": flows_payload,
    "/api/industry-position": industry_position_payload,
    "/api/decision": decision_payload,
    "/api/decision-snapshots": decision_snapshots_payload,
    "/api/advisory": advisory_payload,
    "/api/source-health": source_health_payload,
    "/api/backtest": backtest_payload,
    "/api/portfolio": portfolio_payload,
    "/api/data": data_payload,
}

# 静态快照 JSON 文件清单由同一张路由表派生，避免前后端映射漂移。
SNAPSHOT_ROUTE_FILES: dict[str, str] = {
    "/api/health": "health",
    "/api/overview": "overview",
    "/api/config": "config",
    "/api/industries": "industries",
    "/api/portfolio": "portfolio",
    "/api/backtest": "backtest",
    "/api/decision": "decision",
    "/api/advisory": "advisory",
    "/api/decision-snapshots": "decision-snapshots",
    "/api/industry-position": "industry-position",
    "/api/source-health": "source-health",
}
FLOW_ROUTE = "/api/flows"
# 明确不进入静态快照的路由（前端调用时返回 snapshot_unavailable）。
SNAPSHOT_UNAVAILABLE_ROUTES = frozenset({"/api/data"})


def snapshot_file_keys() -> list[str]:
    keys = list(SNAPSHOT_ROUTE_FILES.values())
    for trend_range in FLOW_RANGES:
        for granularity in FLOW_GRANULARITIES:
            keys.append(f"flows-{trend_range}-{granularity}")
    return keys
