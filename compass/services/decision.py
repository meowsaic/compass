"""决策层编排：从本地库读取公开观测，计算核心权益仓位快照（只读、不写库）。"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from compass.domain.decision import (
    apply_reentry,
    build_erp_score,
    build_odds_score,
    build_risk_state_score,
    build_trend_score,
    combine_risk_score,
    evaluate_budget,
    load_decision_policy,
)
from compass.storage.repositories import Store


def _load_field(store: Store, dataset: str, ref: str, field: str) -> pd.DataFrame:
    """读取单个字段的 date/value/available_date；无数据返回空表。"""
    long = store.market.load_series(dataset, ref=ref, fields=[field], with_release=True)
    if long is None or long.empty:
        return pd.DataFrame(columns=["date", "value", "available_date"])
    out = long.rename(columns={"available_date": "available_date"})[["date", "value", "available_date"]].copy()
    out["date"] = pd.to_datetime(out["date"], errors="coerce")
    out["available_date"] = pd.to_datetime(out["available_date"], errors="coerce")
    out["value"] = pd.to_numeric(out["value"], errors="coerce")
    return out.dropna(subset=["date", "value"]).reset_index(drop=True)


def _aggregate_daily_to_monthly(frame: pd.DataFrame) -> pd.DataFrame:
    """日频发行份额按自然月求和，供月度发行量使用。"""
    if frame is None or frame.empty:
        return pd.DataFrame(columns=["date", "value", "available_date"])
    work = frame.copy()
    work["date"] = pd.to_datetime(work["date"], errors="coerce")
    work = work.dropna(subset=["date"])
    if work.empty:
        return pd.DataFrame(columns=["date", "value", "available_date"])
    work["month"] = work["date"].dt.to_period("M").dt.to_timestamp("M")
    grouped = work.groupby("month", as_index=False)["value"].sum()
    grouped = grouped.rename(columns={"month": "date"})
    # 不写 available_date：让领域层按 policy.lag_days 统一加保守滞后
    return grouped[["date", "value"]]


def _load_odds_inputs(store: Store, policy: dict[str, Any]) -> dict[str, pd.DataFrame]:
    raw: dict[str, pd.DataFrame] = {}
    for spec in (policy.get("odds") or {}).get("indicators") or []:
        key = str(spec["key"])
        frame = _load_field(store, str(spec["dataset"]), str(spec.get("ref", "")), str(spec["field"]))
        if frame.empty and spec.get("fallback_dataset"):
            fallback = _load_field(
                store,
                str(spec["fallback_dataset"]),
                str(spec.get("fallback_ref", "")),
                str(spec.get("fallback_field", spec["field"])),
            )
            if not fallback.empty:
                frame = _aggregate_daily_to_monthly(fallback)
        raw[key] = frame
    return raw


def _load_index_inputs(store: Store, cfg: dict[str, Any]) -> tuple[pd.DataFrame, str]:
    source = str(cfg.get("source") or "cs_index_long")
    field = str(cfg.get("field") or "close")
    primary_ref = str(cfg.get("ref") or "000985")
    frame = _load_field(store, source, primary_ref, field)
    if not frame.empty:
        return frame, primary_ref
    fallback_ref = cfg.get("fallback_ref")
    if fallback_ref:
        fallback = _load_field(store, source, str(fallback_ref), field)
        if not fallback.empty:
            return fallback, str(fallback_ref)
    return frame, primary_ref


def _default_as_of(store: Store) -> pd.Timestamp:
    candidates: list[str] = []
    for dataset, ref in (
        ("cs_index_long", "000985"),
        ("cs_index_long", "000300"),
        ("cs_index", "000300"),
        ("treasury_long", ""),
        ("treasury", ""),
    ):
        latest = store.market.latest_date(dataset, ref)
        if latest:
            candidates.append(str(latest))
    if not candidates:
        raise ValueError("数据库没有可用于决策的核心行情数据（需要指数/国债观测）")
    return pd.Timestamp(max(candidates)).normalize()


def _signal_envelope(
    key: str,
    result: dict[str, Any],
    *,
    weight: float,
    data_age_days: int | None,
) -> dict[str, Any]:
    out = dict(result)
    out["key"] = key
    out["weight"] = float(weight)
    out["data_age_days"] = data_age_days
    return out


def build_decision_snapshot(
    store: Store,
    *,
    as_of: str | datetime | pd.Timestamp | None = None,
    current_equity: float | None = None,
    policy: dict[str, Any] | str | Path | None = None,
) -> dict[str, Any]:
    """生成 DecisionSnapshot；只读存储层，不写库、不联网。"""
    policy_obj = load_decision_policy(policy)
    if as_of is None:
        ts = _default_as_of(store)
    else:
        ts = pd.Timestamp(as_of).normalize()

    weights = policy_obj.get("signal_weights") or {}
    odds = build_odds_score(_load_odds_inputs(store, policy_obj), ts, policy_obj)

    erp_cfg = policy_obj.get("erp") or {}
    pe_frame = _load_field(
        store, str(erp_cfg.get("pe_dataset") or "cs_index_long"), str(erp_cfg.get("pe_ref") or "000300"), str(erp_cfg.get("pe_field") or "pe")
    )
    pe_fallback = pd.DataFrame()
    if erp_cfg.get("pe_fallback_dataset"):
        pe_fallback = _load_field(
            store,
            str(erp_cfg["pe_fallback_dataset"]),
            str(erp_cfg.get("pe_fallback_ref") or erp_cfg.get("pe_ref") or "000300"),
            str(erp_cfg.get("pe_fallback_field") or "static_pe"),
        )
    y10_frame = _load_field(
        store, str(erp_cfg.get("y10_dataset") or "treasury_long"), str(erp_cfg.get("y10_ref") or ""), str(erp_cfg.get("y10_field") or "cn10y")
    )
    erp = build_erp_score(pe_frame, y10_frame, ts, policy_obj, pe_fallback_frame=pe_fallback)

    trend_cfg = policy_obj.get("trend") or {}
    trend_index, trend_ref = _load_index_inputs(store, trend_cfg)
    trend = build_trend_score(trend_index, ts, policy_obj)
    trend["index_ref"] = trend_ref

    risk_cfg = policy_obj.get("risk_state") or {}
    risk_index, risk_ref = _load_index_inputs(store, risk_cfg)
    risk_state = build_risk_state_score(risk_index, ts, policy_obj)
    risk_state["index_ref"] = risk_ref

    odds_age = max(
        [int(item["age_days"]) for item in odds.get("indicators") or [] if item.get("age_days") is not None],
        default=None,
    )
    signals = {
        "odds": _signal_envelope("odds", odds, weight=float(weights.get("odds", 0.0)), data_age_days=odds_age),
        "erp": _signal_envelope("erp", erp, weight=float(weights.get("erp", 0.0)), data_age_days=erp.get("age_days")),
        "trend": _signal_envelope("trend", trend, weight=float(weights.get("trend", 0.0)), data_age_days=trend.get("age_days")),
        "risk_state": _signal_envelope(
            "risk_state", risk_state, weight=float(weights.get("risk_state", 0.0)), data_age_days=risk_state.get("age_days")
        ),
    }
    combined = combine_risk_score(signals, policy_obj)
    risk_score = float(combined["score"])
    drawdown = risk_state.get("drawdown")
    budget = evaluate_budget(risk_score, drawdown, policy_obj)
    reentry = apply_reentry(
        float(budget["target"]),
        current_equity,
        drawdown=drawdown,
        risk_score=risk_score,
        policy=policy_obj,
    )
    target = float(reentry["target"])

    data_ages: dict[str, Any] = {
        "odds_indicators": {
            item["key"]: {
                "data_date": item.get("data_date"),
                "available_date": item.get("available_date"),
                "age_days": item.get("age_days"),
                "status": item.get("status"),
            }
            for item in odds.get("indicators") or []
        },
        "erp": {"data_date": erp.get("data_date"), "age_days": erp.get("age_days")},
        "trend": {"data_date": trend.get("data_date"), "age_days": trend.get("age_days")},
        "risk_state": {"data_date": risk_state.get("data_date"), "age_days": risk_state.get("age_days")},
    }

    reasons: list[str] = []
    for key in ("odds", "erp", "trend", "risk_state"):
        for reason in signals[key].get("reasons") or []:
            reasons.append(f"[{key}] {reason}")
    reasons.extend(combined.get("reasons") or [])
    reasons.extend(budget.get("reasons") or [])
    reasons.append(f"[reentry] {reentry['reason']}")

    return {
        "schema": "decision_snapshot.v1",
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "as_of": str(ts.date()),
        "policy_version": str(policy_obj.get("version") or ""),
        "scope": {
            "layer": "core_equity",
            "includes": ["核心权益总仓位"],
            "excludes": ["红利", "价值", "行业", "主题", "具体 ETF 选择", "调仓单"],
            "note": "本快照只计算核心层权益总仓位（0–80%），不选具体 ETF，不生成调仓单。",
        },
        "equity_target": round(target, 6),
        "equity_target_pct": round(target * 100.0, 2),
        "risk_score": round(risk_score, 6),
        "signal_coverage": combined["coverage"],
        "confidence": combined["confidence"],
        "drawdown": round(float(drawdown), 6) if drawdown is not None else None,
        "guardrail": budget["guardrail"],
        "signals": signals,
        "budget": budget,
        "reentry": reentry,
        "data_ages": data_ages,
        "reasons": reasons,
    }
