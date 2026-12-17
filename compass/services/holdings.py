"""持仓视图：账本持仓估值、核心/非核心/无法映射分层与目标偏离。"""
from __future__ import annotations

from typing import Any

from compass.config import Config
from compass.domain import ledger
from compass.services.decision import cached_decision_snapshot
from compass.storage.repositories import Store


def _classify(code: str, config: Config, core_etfs: dict[str, dict], subs: dict[str, dict], defensive: set[str]) -> dict[str, Any]:
    registry = {str(item["code"]): item for item in config.registry}
    entry = registry.get(code) or {}
    layer = str(entry.get("layer") or "")
    sleeve = str(entry.get("sleeve") or "")
    if code in core_etfs:
        return {
            "classification": "core",
            "layer": "core",
            "role": "core_target",
            "sleeve": sleeve,
            "group": entry.get("group") or "",
            "note": "核心层目标标的",
        }
    if code in subs:
        return {
            "classification": "core",
            "layer": "core",
            "role": "core_substitute",
            "sleeve": sleeve,
            "group": entry.get("group") or "",
            "note": "同暴露替代持仓，不强制换仓",
        }
    if code in defensive or sleeve == "defensive":
        return {
            "classification": "core",
            "layer": "core",
            "role": "defensive",
            "sleeve": "defensive",
            "group": "防御",
            "note": "防御现金/债券工具",
        }
    if layer == "core":
        return {
            "classification": "core",
            "layer": "core",
            "role": "core_other",
            "sleeve": sleeve,
            "group": entry.get("group") or "",
            "note": "核心登记表标的",
        }
    if entry:
        return {
            "classification": "non_core",
            "layer": layer or "non_core",
            "role": "advisory" if layer == "advisory" else "monitor",
            "sleeve": sleeve,
            "group": entry.get("group") or "",
            "note": "建议层/观察标的或非核心持仓：只展示，不自动调仓",
        }
    return {
        "classification": "unmapped",
        "layer": "unmapped",
        "role": "unmapped",
        "sleeve": "",
        "group": "",
        "note": "未登记标的：只展示，不自动清仓",
    }


def build_holdings_view(store: Store, config: Config, *, as_of: str | None = None) -> dict[str, Any]:
    snapshot = cached_decision_snapshot(store, as_of=as_of, config=config.raw)
    alloc = snapshot.get("core_allocations") or {}
    core_etfs = {str(item["code"]): item for item in alloc.get("etfs") or []}
    sub_list = {str(item["code"]): item for item in alloc.get("substitutes") or []}
    defensive_codes = {str(item["code"]) for item in alloc.get("defensive_holdings") or []}

    transactions = [tx.to_dict() for tx in store.portfolio.transactions()]
    cash = store.portfolio.cash()
    pf = ledger.portfolio_from_rows(transactions, cash)
    positions = ledger.position_map(pf, config.raw)
    quotes = store.portfolio.quotes()
    quote_by_code = {str(q.code): q for q in quotes.values()}

    holdings: list[dict[str, Any]] = []
    holdings_value = 0.0
    for _key, pos in sorted(positions.items(), key=lambda kv: str(kv[1].get("code") or "")):
        shares = float(pos.get("shares") or 0.0)
        if shares <= 1e-9:
            continue
        code = str(pos.get("code") or "")
        quote = quote_by_code.get(code)
        price = float(quote.price) if quote is not None and quote.price is not None and quote.price > 0 else None
        avg_cost = float(pos.get("cost") or 0.0) / shares if shares > 0 else 0.0
        value = round(shares * price, 2) if price is not None else 0.0
        holdings_value += value
        meta = _classify(code, config, core_etfs, sub_list, defensive_codes)
        target = core_etfs.get(code) or {}
        target_weight = float(target.get("target_weight") or 0.0) if meta["classification"] == "core" else 0.0
        target_amount = float(target.get("target_amount") or 0.0) if meta["classification"] == "core" else 0.0
        quote_time = str(quote.updated_at) if quote is not None else ""
        holdings.append(
            {
                "code": code,
                "market": str(pos.get("market") or ""),
                "name": str(pos.get("name") or code),
                "shares": shares,
                "avg_cost": round(avg_cost, 4),
                "price": price,
                "price_time": quote_time,
                "price_missing": price is None,
                "value": value,
                "cost_value": round(float(pos.get("cost") or 0.0), 2),
                "pnl": round(value - float(pos.get("cost") or 0.0), 2) if price is not None else None,
                "pnl_pct": (
                    round((value / float(pos["cost"]) - 1.0) * 100.0, 2)
                    if price is not None and float(pos.get("cost") or 0.0) > 0
                    else None
                ),
                **meta,
                "target_weight": round(target_weight, 6),
                "target_amount": round(target_amount, 2),
                "deviation_amount": round(target_amount - value, 2) if meta["classification"] == "core" and target else None,
                "weight": None,  # 下方按总资产回填
                "exposure": str((config.registry_by_code.get(code, {}) or {}).get("exposure") or target.get("ref") or ""),
            }
        )

    total_assets = round(cash + holdings_value, 2)
    for item in holdings:
        item["weight"] = round(item["value"] / total_assets, 6) if total_assets > 0 else 0.0

    core_value = sum(item["value"] for item in holdings if item["classification"] == "core" and item["role"] != "defensive")
    non_core_value = sum(item["value"] for item in holdings if item["classification"] == "non_core")
    unmapped_value = sum(item["value"] for item in holdings if item["classification"] == "unmapped")
    equity_value = sum(
        item["value"]
        for item in holdings
        if item["classification"] == "core" and item["role"] in ("core_target", "core_substitute", "core_other")
        and str(item.get("sleeve") or "") in ("a_share_broad", "overseas_broad")
    )

    return {
        "as_of": snapshot.get("as_of"),
        "generated_at": snapshot.get("generated_at"),
        "total_assets": total_assets,
        "cash": round(cash, 2),
        "holdings_value": round(holdings_value, 2),
        "core_value": round(core_value, 2),
        "non_core_value": round(non_core_value, 2),
        "unmapped_value": round(unmapped_value, 2),
        "equity_value": round(equity_value, 2),
        "equity_weight": round(equity_value / total_assets, 6) if total_assets > 0 else None,
        "current_equity": snapshot.get("current_equity"),
        "equity_target": snapshot.get("equity_target"),
        "execution_target": snapshot.get("execution_target"),
        "guardrail": snapshot.get("guardrail"),
        "portfolio": snapshot.get("portfolio"),
        "drawdown": snapshot.get("drawdown"),
        "holdings": holdings,
        "targets": alloc.get("etfs") or [],
        "buckets": alloc.get("buckets") or {},
        "orders": snapshot.get("orders") or [],
        "transactions": transactions,
        "flows": store.portfolio.flows(),
        "has_account": store.portfolio.has_account(),
        "valuation_incomplete": snapshot.get("valuation_incomplete"),
    }
