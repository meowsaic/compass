"""决策层编排：从本地库读取公开观测，计算核心权益仓位快照（只读、不写库）。"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from compass.domain import ledger
from compass.domain.decision import (
    apply_position_controls,
    build_core_rebalance,
    build_erp_score,
    build_odds_score,
    build_risk_state_score,
    build_trend_score,
    combine_risk_score,
    evaluate_budget,
    flow_adjusted_drawdown,
    load_decision_policy,
    sleeve_nav_from_transactions,
)
from compass.storage.repositories import Store


def _load_field(store: Store, dataset: str, ref: str, field: str) -> pd.DataFrame:
    """读取单个字段的 date/value/available_date；无数据返回空表。"""
    long = store.market.load_series(dataset, ref=ref, fields=[field], with_release=True)
    if long is None or long.empty:
        return pd.DataFrame(columns=["date", "value", "available_date"])
    out = long[["date", "value", "available_date"]].copy()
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


def _coerce_nav_input(value: Any) -> Any:
    if isinstance(value, (str, Path)):
        path = Path(value)
        if not path.exists():
            raise ValueError(f"组合净值文件不存在：{path}")
        suffix = path.suffix.lower()
        if suffix == ".csv":
            return pd.read_csv(path)
        if suffix in (".json", ".js"):
            raw = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                return raw.get("nav") or raw.get("data") or raw.get("series") or raw
            return raw
        raise ValueError(f"不支持组合净值文件类型：{suffix}（支持 .csv / .json）")
    if isinstance(value, dict):
        # 允许 {"2026-01-01": 1.0, ...} 或 {"data": [...]}
        if {"nav", "data", "series"} & set(value):
            return value.get("nav") or value.get("data") or value.get("series")
        return pd.Series(value)
    return value


def _load_portfolio_drawdown(
    store: Store,
    policy: dict[str, Any],
    as_of: pd.Timestamp,
    *,
    portfolio_nav: Any = None,
    price_history: Any = None,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """按优先级获取组合/核心权益 sleeve 的 flow-adjusted 回撤；缺失返回 unavailable。"""
    portfolio_cfg = policy.get("portfolio") or {}
    min_points = int(portfolio_cfg.get("min_history_points", 2))

    if portfolio_nav is not None:
        return flow_adjusted_drawdown(
            _coerce_nav_input(portfolio_nav),
            as_of,
            min_points=min_points,
            source="explicit_portfolio_nav",
        )

    # 可选：库内 observations 的 portfolio_nav 数据集（date, nav/value），按 available_date 截断
    try:
        long = store.market.load_series("portfolio_nav", with_release=True)
    except Exception:  # noqa: BLE001 - 可选数据集读取失败按不可用降级
        long = pd.DataFrame()
    if long is not None and not long.empty:
        frame = long.copy()
        frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
        frame["available_date"] = pd.to_datetime(frame.get("available_date"), errors="coerce")
        if "field" in frame.columns:
            preferred = frame[frame["field"].astype(str).isin(["nav", "value", "close"])]
            if not preferred.empty:
                frame = preferred
        cutoff = as_of.normalize()
        mask = frame["date"].notna() & (frame["date"] <= cutoff)
        if "available_date" in frame.columns:
            mask &= frame["available_date"].notna() & (frame["available_date"] <= cutoff)
        frame = frame.loc[mask]
        if not frame.empty:
            series_frame = frame[["date", "value"]].copy()
            series_frame["value"] = pd.to_numeric(series_frame["value"], errors="coerce")
            series_frame = series_frame.dropna()
            if not series_frame.empty:
                return flow_adjusted_drawdown(
                    series_frame,
                    as_of,
                    min_points=min_points,
                    source="observations:portfolio_nav",
                )

    # 兜底：从交易记录 + 价格序列重建核心权益 sleeve 的 flow-adjusted 净值
    transactions = [tx.to_dict() for tx in store.portfolio.transactions()]
    if not transactions:
        return {
            "status": "unavailable",
            "drawdown": None,
            "source": "unavailable",
            "points": 0,
            "reason": "缺少组合净值/持仓历史：未提供 portfolio_nav，且账本无交易记录",
        }
    instrument_buckets: dict[str, str] = {}
    for ins in (config or {}).get("instruments") or []:
        code = str(ins.get("code") or "")
        if code:
            instrument_buckets[code] = str(ins.get("bucket") or "")
    quotes: dict[str, dict[str, Any]] = {}
    for key, quote in store.portfolio.quotes().items():
        item = quote.to_dict()
        item["time"] = item.pop("updated_at", "")
        quotes[key] = item
    sleeve_buckets = portfolio_cfg.get("sleeve_buckets", ["broad"])
    nav_frame = sleeve_nav_from_transactions(
        transactions,
        as_of=as_of,
        sleeve_buckets=sleeve_buckets,
        instrument_buckets=instrument_buckets,
        price_history=price_history,
        quotes=quotes,
    )
    if nav_frame.empty:
        return {
            "status": "unavailable",
            "drawdown": None,
            "source": "unavailable",
            "points": 0,
            "reason": f"缺少核心权益 sleeve 持仓历史（sleeve_buckets={sleeve_buckets}）",
        }
    result = flow_adjusted_drawdown(
        nav_frame[["date", "nav"]],
        as_of,
        min_points=min_points,
        source="ledger_core_equity_sleeve",
    )
    result["transactions"] = int(len(transactions))
    return result


def _load_rebalance_context(
    store: Store,
    as_of: pd.Timestamp,
    config: dict[str, Any] | None,
    policy: dict[str, Any],
) -> tuple[list[dict[str, Any]], float, dict[str, float], dict[str, str]]:
    """读取当前持仓、现金、PIT 价格与代码到暴露的映射。"""
    transactions = [tx.to_dict() for tx in store.portfolio.transactions()]
    cash = float(store.portfolio.cash())
    pf = ledger.portfolio_from_rows(transactions, cash)
    positions = ledger.position_map(pf, config or {}) if transactions else {}

    last_trade_price: dict[str, float] = {}
    sorted_txs = sorted(
        transactions,
        key=lambda tx: (str(tx.get("date") or ""), tx.get("seq") if tx.get("seq") is not None else 2**63 - 1),
    )
    for tx in sorted_txs:
        date = pd.to_datetime(tx.get("date"), errors="coerce")
        if pd.isna(date) or pd.Timestamp(date).normalize() > as_of:
            continue
        price = float(tx.get("price") or 0.0)
        if price > 0:
            last_trade_price[str(tx.get("code"))] = price

    quote_prices: dict[str, float] = {}
    for _key, quote in store.portfolio.quotes().items():
        price = float(quote.price) if quote.price is not None and quote.price > 0 else 0.0
        if price <= 0:
            continue
        when = pd.to_datetime(quote.updated_at, errors="coerce") if quote.updated_at else pd.NaT
        if pd.notna(when) and pd.Timestamp(when).normalize() > as_of:
            continue
        quote_prices[str(quote.code)] = price

    config_instruments: dict[str, dict[str, Any]] = {}
    for ins in (config or {}).get("instruments") or []:
        code = str(ins.get("code") or "")
        if code:
            config_instruments[code] = ins

    holdings: list[dict[str, Any]] = []
    for _key, pos in positions.items():
        shares = float(pos.get("shares") or 0.0)
        if shares <= 1e-9:
            continue
        code = str(pos.get("code") or "")
        avg_cost = float(pos.get("cost") or 0.0) / shares if shares > 0 else 0.0
        price = quote_prices.get(code) or last_trade_price.get(code) or avg_cost
        ins = config_instruments.get(code) or {}
        holdings.append(
            {
                "code": code,
                "market": str(pos.get("market") or ins.get("market") or ""),
                "name": str(pos.get("name") or ins.get("name") or code),
                "shares": shares,
                "price": float(price or 0.0),
                "value": shares * float(price or 0.0),
                "avg_cost": avg_cost,
                "bucket": str(pos.get("bucket") or ins.get("bucket") or ""),
                "ref": str(ins.get("ref") or ""),
            }
        )

    prices = dict(last_trade_price)
    prices.update(quote_prices)
    for item in holdings:
        if item["price"] > 0:
            prices.setdefault(item["code"], float(item["price"]))

    exposure_map: dict[str, str] = {}
    core_refs = {
        str(etf.get("ref") or etf["code"])
        for bucket_id in ("a_share_broad", "overseas_broad", "gold_commodity")
        for etf in ((policy.get("core") or {}).get(bucket_id) or {}).get("etfs") or []
        if etf.get("enabled", True)
    }
    for code, ins in config_instruments.items():
        ref = str(ins.get("ref") or "")
        if ref and ref in core_refs:
            exposure_map[code] = ref
    return holdings, cash, prices, exposure_map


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
    portfolio_nav: Any = None,
    price_history: Any = None,
    config: dict[str, Any] | None = None,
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

    portfolio = _load_portfolio_drawdown(
        store,
        policy_obj,
        ts,
        portfolio_nav=portfolio_nav,
        price_history=price_history,
        config=config,
    )
    portfolio_dd = float(portfolio["drawdown"]) if portfolio.get("status") == "ok" and portfolio.get("drawdown") is not None else None
    market_dd = risk_state.get("market_drawdown")
    budget = evaluate_budget(risk_score, portfolio_dd, policy_obj)
    controls = apply_position_controls(
        float(budget["target"]),
        current_equity,
        portfolio_drawdown=portfolio_dd,
        risk_score=risk_score,
        guardrail=budget["guardrail"],
        policy=policy_obj,
    )
    target = float(controls["target"])
    control = controls["guardrail_control"]
    reentry = controls["reentry"]
    guardrail = {
        **budget["guardrail"],
        "executed_action": control.get("action"),
        "new_buys_allowed": control.get("new_buys_allowed"),
        "applied": control.get("applied"),
        "forced_zero": control.get("forced_zero"),
        "control_reason": control.get("reason"),
    }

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
        "portfolio": {
            "status": portfolio.get("status"),
            "source": portfolio.get("source"),
            "latest_date": portfolio.get("latest_date"),
            "peak_date": portfolio.get("peak_date"),
            "points": portfolio.get("points"),
        },
    }

    reasons: list[str] = []
    for key in ("odds", "erp", "trend", "risk_state"):
        for reason in signals[key].get("reasons") or []:
            reasons.append(f"[{key}] {reason}")
    reasons.extend(combined.get("reasons") or [])
    if market_dd is not None:
        reasons.append(f"[budget] 市场指数回撤 {float(market_dd):.1%} 仅作为风险状态信号输入，不触发组合回撤护栏")
    if portfolio.get("status") == "ok":
        reasons.append(
            f"[portfolio] 组合回撤 {float(portfolio_dd):.1%}（来源 {portfolio.get('source')}，"
            f"峰值 {portfolio.get('peak_date')}，最新 {portfolio.get('latest_date')}）"
        )
    else:
        reasons.append(f"[portfolio] {portfolio.get('reason') or '组合回撤不可用'}")
    reasons.extend(budget.get("reasons") or [])
    reasons.append(f"[guardrail] {control.get('reason')}")
    reasons.append(f"[reentry] {reentry['reason']}")

    holdings, cash, prices, exposure_map = _load_rebalance_context(store, ts, config, policy_obj)
    rebalance_result = build_core_rebalance(
        target,
        policy_obj,
        ts,
        holdings=holdings,
        cash=cash,
        prices=prices,
        exposure_map=exposure_map,
        allow_buys=bool(control.get("new_buys_allowed", True)),
    )
    core_allocations = rebalance_result["core_allocations"]
    orders = rebalance_result["orders"]
    rebalance = rebalance_result["rebalance"]
    buckets = core_allocations["buckets"]
    reasons.append(
        f"[alloc] 核心权益 {target:.1%} 分配："
        f"A股宽基 {buckets['a_share_broad']['target_weight']:.1%}、"
        f"海外宽基 {buckets['overseas_broad']['target_weight']:.1%}、"
        f"黄金商品 {buckets['gold_commodity']['target_weight']:.1%}、"
        f"防御 {buckets['defensive']['target_weight']:.1%}"
    )
    reasons.append(
        f"[orders] 生成 {len(orders)} 笔订单（卖 {sum(1 for o in orders if o['side'] == 'sell')} / "
        f"买 {sum(1 for o in orders if o['side'] == 'buy')}），T+1 执行日 {rebalance['trade_date']}，"
        f"再平衡窗口内={rebalance['in_rebalance_window']}，现金 {rebalance['cash_before']:.2f} → {rebalance['cash_after']:.2f}"
    )

    return {
        "schema": "decision_snapshot.v1",
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "as_of": str(ts.date()),
        "policy_version": str(policy_obj.get("version") or ""),
        "scope": {
            "layer": "core_equity",
            "includes": ["核心权益总仓位"],
            "excludes": ["红利", "价值", "行业", "主题", "具体 ETF 选择", "调仓单"],
            "note": "本快照只计算核心层权益总仓位（0–80%），不选具体 ETF，不生成调仓单；护栏使用组合/核心权益 sleeve 的 flow-adjusted 净值回撤。",
        },
        "equity_target": round(target, 6),
        "equity_target_pct": round(target * 100.0, 2),
        "risk_score": round(risk_score, 6),
        "signal_coverage": combined["coverage"],
        "confidence": combined["confidence"],
        "drawdown": round(portfolio_dd, 6) if portfolio_dd is not None else None,
        "portfolio_drawdown": round(portfolio_dd, 6) if portfolio_dd is not None else None,
        "market_drawdown": round(float(market_dd), 6) if market_dd is not None else None,
        "drawdown_source": portfolio.get("source") if portfolio.get("status") == "ok" else "unavailable",
        "portfolio": portfolio,
        "guardrail": guardrail,
        "guardrail_control": control,
        "signals": signals,
        "budget": budget,
        "reentry": reentry,
        "core_allocations": core_allocations,
        "orders": orders,
        "rebalance": rebalance,
        "data_ages": data_ages,
        "reasons": reasons,
    }
