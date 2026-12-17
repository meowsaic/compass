"""更新编排：抓取 -> 数据质量 -> 核心决策快照 -> 决策日志。"""
from __future__ import annotations

from typing import Any

from compass import __version__
from compass.config import Config
from compass.services.data_quality import assess_data_quality
from compass.storage.repositories import Store

DECISION_DATASETS = (
    "cs_index",
    "treasury",
    "legulegu_pe",
    "lg_valuation",
    "market_monthly",
    "fund_issuance",
    "fund_issuance_daily",
    "margin",
    "sw_monthly",
    "etf_nav",
    "nt_prices",
    "gold",
)


def decision_status(snapshot: dict[str, Any], quality: dict[str, Any]) -> str:
    """核心决策快照状态：blocked / degraded / ready。"""
    if snapshot.get("data_quality_blocked") or snapshot.get("decision_policy_error"):
        return "blocked"
    if (
        not quality.get("decision_ready", True)
        or snapshot.get("orders_blocked_reason")
        or snapshot.get("config_load_error")
        or str((snapshot.get("guardrail") or {}).get("status") or "") == "unavailable"
    ):
        return "degraded"
    return "ready"


def persist_decision(
    store: Store,
    config: Config,
    snapshot: dict[str, Any],
    quality: dict[str, Any],
) -> dict[str, Any]:
    """把一次核心决策快照写入不可变日志；返回摘要。"""
    status = decision_status(snapshot, quality)
    run_id = store.decisions.save_run(
        snapshot,
        as_of=str(snapshot.get("as_of") or ""),
        generated_at=str(snapshot.get("generated_at") or ""),
        status=status,
        policy_version=str(config.version),
        policy_hash=config.policy_hash,
        decision_policy_fingerprint=str(snapshot.get("decision_policy_fingerprint") or ""),
        data_fingerprint=store.data_fingerprint(DECISION_DATASETS),
    )
    return {
        "run_id": run_id,
        "status": status,
        "as_of": snapshot.get("as_of"),
        "equity_target": snapshot.get("equity_target"),
        "execution_target": snapshot.get("execution_target"),
        "current_equity": snapshot.get("current_equity"),
        "risk_score": snapshot.get("risk_score"),
        "guardrail": (snapshot.get("guardrail") or {}).get("status"),
        "orders_count": len(snapshot.get("orders") or []),
    }


def run_update(
    store: Store,
    config: Config,
    *,
    fetch: bool = True,
    force: bool = False,
    backfill: bool = False,
    log=print,
) -> dict[str, Any]:
    """刷新数据并生成/写入核心决策快照；fetch=False 时只重算。"""
    refresh = None
    if fetch:
        from compass.services.refresh import refresh_all

        refresh = refresh_all(store, config, force=force, backfill=backfill, log=log)
    quality = assess_data_quality(store, config)
    from compass.services.decision import build_decision_snapshot

    snapshot = build_decision_snapshot(store, config=config.raw, data_quality=quality)
    summary = persist_decision(store, config, snapshot, quality)
    log(
        f"决策已更新：状态 {summary['status']}，权益目标 {summary['equity_target']}，"
        f"订单 {summary['orders_count']} 笔（run #{summary['run_id']}）"
    )
    return {
        "version": __version__,
        "refresh": {
            "status": refresh.status if refresh else "skipped",
            "sources": refresh.steps if refresh else {},
            "failures": refresh.failures if refresh else {},
            "run_id": refresh.run_id if refresh else "",
        },
        "quality": {
            "decision_ready": quality.get("decision_ready"),
            "decision_status": quality.get("decision_status"),
            "blocker_count": quality.get("decision_blocker_count"),
            "warning_count": quality.get("decision_warning_count"),
        },
        "decision": summary,
    }
