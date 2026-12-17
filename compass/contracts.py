"""Web API 读模型契约：路由、payload builder 与字段裁切。"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from compass import SCHEMA_VERSION, __version__
from compass.config import Config
from compass.registry import COLD_ARCHIVE_SPECS, api_dataset_definitions
from compass.services.advisory import cached_advisory_snapshot
from compass.services.data_service import DataService
from compass.services.decision import cached_decision_snapshot, cached_signal_history
from compass.services.flows import fund_industry_view
from compass.services.holdings import build_holdings_view
from compass.services.queries import Queries
from compass.storage.repositories import Store

FLOW_RANGES = ("1y", "3y", "5y", "all")
FLOW_GRANULARITIES = ("day", "week", "month")
QUALITY_KEYS = (
    "checked_at",
    "decision_ready",
    "blockers",
    "warnings",
    "decision_issues",
    "status",
    "decision_status",
    "issue_count",
    "blocking_issue_count",
    "decision_blocker_count",
    "decision_warning_count",
    "issues",
    "readiness_note",
)


@dataclass
class RouteContext:
    store: Store
    config: Config
    queries: Queries
    verify: Callable[[], dict[str, Any]] | None = None
    data: DataService | None = None

    @property
    def data_service(self) -> DataService:
        if self.data is None:
            self.data = DataService(self.store)
        return self.data


def health_payload(ctx: RouteContext) -> dict[str, Any]:
    return {
        "ok": True,
        "version": __version__,
        "schema_version": SCHEMA_VERSION,
        "time": datetime.now().astimezone().isoformat(timespec="seconds"),
    }


def config_payload(ctx: RouteContext) -> dict[str, Any]:
    cfg = ctx.config
    return {
        "meta": cfg.meta,
        "profile": cfg.profile,
        "policy_hash": cfg.policy_hash,
        "fingerprints": cfg.fingerprints_report(),
        "registry_count": len(cfg.registry),
        "core_etfs": {
            bucket: [etf["code"] for etf in ((cfg.decision_policy.get("core") or {}).get(bucket) or {}).get("etfs") or []]
            for bucket in ("a_share_broad", "overseas_broad", "gold_commodity")
        },
        "decision_policy": {
            "version": cfg.decision_policy.get("version"),
            "core_equity": cfg.decision_policy.get("core_equity"),
            "signal_weights": cfg.decision_policy.get("signal_weights"),
        },
        "config_dir": str(cfg.path),
        "domains": {
            "profile": cfg.profile,
            "research": {k: v for k, v in cfg.research.items() if k != "flows"},
            "sources": cfg.sources,
            "advisory_scope": cfg.advisory_policy.get("scope"),
        },
    }


def decision_payload(ctx: RouteContext, *, as_of: str | None = None) -> dict[str, Any]:
    snapshot = cached_decision_snapshot(ctx.store, as_of=as_of, config=ctx.config.raw)
    latest = ctx.store.decisions.latest()
    if latest is not None:
        snapshot["latest_run"] = {
            "id": latest["id"],
            "as_of": latest["as_of"],
            "generated_at": latest["generated_at"],
            "status": latest["status"],
            "policy_hash": latest["policy_hash"],
        }
    snapshot["config_fingerprint"] = ctx.config.policy_hash
    return snapshot


def decision_history_payload(ctx: RouteContext, *, limit: int = 12) -> dict[str, Any]:
    return {"snapshots": ctx.store.decisions.history(limit=max(1, min(60, int(limit))))}


def signal_history_payload(ctx: RouteContext, *, months: int = 24, as_of: str | None = None) -> dict[str, Any]:
    return cached_signal_history(ctx.store, months=months, as_of=as_of)


def advisory_payload(ctx: RouteContext, *, as_of: str | None = None) -> dict[str, Any]:
    return cached_advisory_snapshot(ctx.store, as_of=as_of, config=ctx.config.raw)


def flows_payload(ctx: RouteContext, *, range: str = "3y", granularity: str = "week") -> dict[str, Any]:
    return ctx.queries.flows(trend_range=range, granularity=granularity)


def industry_position_payload(ctx: RouteContext) -> dict[str, Any]:
    return fund_industry_view(ctx.store, ctx.config)


def holdings_payload(ctx: RouteContext, *, as_of: str | None = None) -> dict[str, Any]:
    return build_holdings_view(ctx.store, ctx.config, as_of=as_of)


def backtest_payload(ctx: RouteContext) -> dict[str, Any]:
    latest = ctx.store.backtests.latest()
    return {
        "backtest": latest["payload"] if latest else None,
        "info": (
            {k: latest[k] for k in ("id", "generated_at", "policy_hash", "data_as_of")}
            if latest is not None
            else None
        ),
        "history": ctx.store.backtests.history(10),
        "policy_hash": ctx.config.policy_hash,
    }


def source_health_payload(ctx: RouteContext) -> dict[str, Any]:
    return ctx.queries.source_health()


def data_payload(ctx: RouteContext) -> dict[str, Any]:
    if ctx.verify is None:
        raise RuntimeError("数据质量接口需要数据库校验回调")
    quality = ctx.queries.quality()
    return {
        **quality,
        "fetch_log": ctx.data_service.fetch_log(150),
        "verification": ctx.verify(),
        "definitions": api_dataset_definitions(),
        "cold_archive": COLD_ARCHIVE_SPECS,
        "config_fingerprints": ctx.config.fingerprints_report(),
    }


def data_summary_payload(ctx: RouteContext) -> dict[str, Any]:
    quality = ctx.queries.quality()
    return {
        "checked_at": quality.get("checked_at"),
        "decision_ready": quality.get("decision_ready"),
        "decision_status": quality.get("decision_status"),
        "blockers": quality.get("blockers", []),
        "warnings": quality.get("warnings", []),
        "issue_count": quality.get("issue_count", 0),
        "decision_blocker_count": quality.get("decision_blocker_count", 0),
        "decision_warning_count": quality.get("decision_warning_count", 0),
    }


API_ROUTES: dict[str, Callable[..., Any]] = {
    "/api/health": health_payload,
    "/api/config": config_payload,
    "/api/decision": decision_payload,
    "/api/decision/history": decision_history_payload,
    "/api/decision/signal-history": signal_history_payload,
    "/api/advisory": advisory_payload,
    "/api/flows": flows_payload,
    "/api/industry-position": industry_position_payload,
    "/api/holdings": holdings_payload,
    "/api/backtest": backtest_payload,
    "/api/source-health": source_health_payload,
    "/api/data": data_payload,
}
