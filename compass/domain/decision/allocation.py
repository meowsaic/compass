"""核心层资产配置与持仓感知调仓单。

口径：
- 核心层只包含 A 股宽基、海外宽基（可选，默认 0、上限 15%）、黄金商品（可选，默认 0）、
  防御现金/债券（承接剩余）；红利/价值/行业/主题不进入核心层。
- A 股宽基内部按 policy 清单等权（MVP 透明规则，不做全市场优化）。
- 订单只针对 policy 清单中的核心 ETF；同指数/同暴露的非清单 ETF 视为替代，不强制换仓；
  非核心持仓不自动清仓；先卖后买、现金不为负、100 份取整、计费用与最小交易额；
  订单默认 T+1 执行，并且只在季度再平衡窗口内买入（窗口外仅允许风险递减卖出）。
"""
from __future__ import annotations

import math
from typing import Any

import pandas as pd

EPS = 1e-9
BUCKET_ORDER = ("a_share_broad", "overseas_broad", "gold_commodity", "defensive")
LEDGER_BUCKET_MAP = {
    "broad": "a_share_broad",
    "overseas": "overseas_broad",
    "gold": "gold_commodity",
    "commodity": "gold_commodity",
    "defensive": "defensive",
}


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(value)))


def _core_bounds(policy: dict[str, Any]) -> tuple[float, float]:
    core = policy.get("core_equity") or {}
    return float(core.get("min", 0.0)), float(core.get("max", 0.8))


def _within_weights(etfs: list[dict[str, Any]], rule: str) -> list[float]:
    if not etfs:
        return []
    if rule in ("equal_weight", "equal", "equal-weight"):
        return [1.0 / len(etfs)] * len(etfs)
    raw = [max(0.0, float(item.get("weight", 1.0))) for item in etfs]
    total = sum(raw)
    if total <= 0:
        return [1.0 / len(etfs)] * len(etfs)
    return [value / total for value in raw]


def allocate_core_weights(equity_target: float, policy: dict[str, Any]) -> dict[str, Any]:
    """给定权益目标（0–80%），计算核心层 bucket 与 ETF 目标权重。"""
    min_equity, max_equity = _core_bounds(policy)
    target = _clamp(float(equity_target), min_equity, max_equity)
    cfg = policy.get("core") or {}

    def bucket_cfg(bucket_id: str) -> dict[str, Any]:
        return cfg.get(bucket_id) or {}

    a_cfg = bucket_cfg("a_share_broad")
    ov_cfg = bucket_cfg("overseas_broad")
    gold_cfg = bucket_cfg("gold_commodity")

    ov_enabled = bool(ov_cfg.get("enabled", True))
    ov_configured = float(ov_cfg.get("target_weight", ov_cfg.get("default_weight", 0.0)))
    ov_cap = float(ov_cfg.get("max_weight", 0.15))
    ov_weight = min(max(0.0, ov_configured), ov_cap, target) if ov_enabled else 0.0

    a_enabled = bool(a_cfg.get("enabled", True))
    a_weight = max(0.0, target - ov_weight) if a_enabled else 0.0

    gold_enabled = bool(gold_cfg.get("enabled", True))
    gold_configured = float(gold_cfg.get("target_weight", gold_cfg.get("default_weight", 0.0)))
    gold_cap = float(gold_cfg.get("max_weight", 0.10))
    non_equity_room = max(0.0, 1.0 - a_weight - ov_weight)
    gold_weight = min(max(0.0, gold_configured), gold_cap, non_equity_room) if gold_enabled else 0.0
    defensive_weight = max(0.0, 1.0 - a_weight - ov_weight - gold_weight)

    bucket_weights = {
        "a_share_broad": a_weight,
        "overseas_broad": ov_weight,
        "gold_commodity": gold_weight,
        "defensive": defensive_weight,
    }
    bucket_meta: dict[str, dict[str, Any]] = {
        "a_share_broad": {
            "id": "a_share_broad",
            "name": str(a_cfg.get("name") or "A股宽基"),
            "enabled": a_enabled,
            "target_weight": a_weight,
            "allocation_rule": str(a_cfg.get("allocation_rule") or "equal_weight"),
        },
        "overseas_broad": {
            "id": "overseas_broad",
            "name": str(ov_cfg.get("name") or "海外宽基（可选）"),
            "enabled": ov_enabled,
            "target_weight": ov_weight,
            "configured_weight": ov_configured,
            "default_weight": float(ov_cfg.get("default_weight", 0.0)),
            "max_weight": ov_cap,
            "capped": bool(ov_configured > ov_weight + EPS),
            "allocation_rule": str(ov_cfg.get("allocation_rule") or "equal_weight"),
        },
        "gold_commodity": {
            "id": "gold_commodity",
            "name": str(gold_cfg.get("name") or "黄金商品（可选）"),
            "enabled": gold_enabled,
            "target_weight": gold_weight,
            "configured_weight": gold_configured,
            "default_weight": float(gold_cfg.get("default_weight", 0.0)),
            "max_weight": gold_cap,
            "capped": bool(gold_configured > gold_weight + EPS),
            "allocation_rule": str(gold_cfg.get("allocation_rule") or "equal_weight"),
        },
        "defensive": {
            "id": "defensive",
            "name": "防御现金/债券",
            "enabled": True,
            "target_weight": defensive_weight,
            "instrument": "cash_or_bond",
            "allocation_rule": "residual",
        },
    }

    etfs_out: list[dict[str, Any]] = []
    for bucket_id in ("a_share_broad", "overseas_broad", "gold_commodity"):
        cfg_bucket = a_cfg if bucket_id == "a_share_broad" else (ov_cfg if bucket_id == "overseas_broad" else gold_cfg)
        if not bool(cfg_bucket.get("enabled", True)):
            continue
        enabled_etfs = [item for item in (cfg_bucket.get("etfs") or []) if item.get("enabled", True)]
        weights = _within_weights(enabled_etfs, str(cfg_bucket.get("allocation_rule") or "equal_weight"))
        for item, within in zip(enabled_etfs, weights, strict=True):
            code = str(item["code"])
            ref = str(item.get("ref") or code)
            etfs_out.append(
                {
                    "code": code,
                    "market": str(item.get("market") or "sh"),
                    "name": str(item.get("name") or code),
                    "bucket": bucket_id,
                    "ref": ref,
                    "exposure": ref,
                    "target_weight": bucket_weights[bucket_id] * within,
                    "weight_in_bucket": within,
                    "substitutes": [str(s) for s in (item.get("substitutes") or [])],
                }
            )
    return {
        "equity_target": round(target, 6),
        "buckets": bucket_meta,
        "etfs": etfs_out,
        "defensive_weight": defensive_weight,
        "excluded_sleeves": [str(s) for s in (cfg.get("excluded_sleeves") or [])],
        "allocation_rule": "equal_weight",
    }


def rebalance_window(as_of: pd.Timestamp | str, policy: dict[str, Any]) -> dict[str, Any]:
    """计算季度/月度再平衡窗口与 T+1 执行日。"""
    ts = pd.Timestamp(as_of).normalize()
    cfg = policy.get("rebalance") or {}
    frequency = str(cfg.get("frequency") or "quarterly")
    window_days = int(cfg.get("window_days", 10))
    if frequency == "monthly":
        months = pd.period_range(ts.to_period("M") - 1, ts.to_period("M") + 1, freq="M")
        anchor_dates = [period.to_timestamp("M") for period in months]
    else:
        anchor_dates = [
            pd.Timestamp(f"{year}-{month:02d}-{day:02d}")
            for year in (ts.year - 1, ts.year, ts.year + 1)
            for month, day in ((3, 31), (6, 30), (9, 30), (12, 31))
        ]
    nearest = min(anchor_dates, key=lambda day: abs((day - ts).days))
    difference = abs((nearest - ts).days)
    in_window = difference <= window_days
    next_day = pd.bdate_range(ts + pd.Timedelta(days=1), periods=1)[0]
    t_plus = int(cfg.get("t_plus", 1))
    if t_plus > 1:
        next_day = pd.bdate_range(ts + pd.Timedelta(days=1), periods=t_plus)[-1]
    return {
        "as_of": str(ts.date()),
        "frequency": frequency,
        "in_rebalance_window": bool(in_window),
        "window_days": window_days,
        "nearest_anchor": str(nearest.date()),
        "days_to_anchor": int((nearest - ts).days),
        "window_start": str((nearest - pd.Timedelta(days=window_days)).date()),
        "window_end": str((nearest + pd.Timedelta(days=window_days)).date()),
        "trade_date": str(next_day.date()),
        "settlement": str(cfg.get("settlement") or "T+1"),
        "t_plus": t_plus,
        "outside_window_policy": str(cfg.get("outside_window_policy") or "risk_reduction_only"),
    }


def _normalize_holdings(holdings: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for item in holdings or []:
        shares = float(item.get("shares") or 0.0)
        if shares <= EPS:
            continue
        price = float(item.get("price") or 0.0)
        value = item.get("value")
        value_f = float(value) if value is not None else shares * price
        if value_f <= 0 and price > 0:
            value_f = shares * price
        out.append(
            {
                **item,
                "code": str(item.get("code") or ""),
                "market": str(item.get("market") or ""),
                "name": str(item.get("name") or item.get("code") or ""),
                "shares": shares,
                "price": price,
                "value": value_f,
                "bucket": str(item.get("bucket") or ""),
                "ref": str(item.get("ref") or ""),
            }
        )
    return out


def build_core_rebalance(
    equity_target: float,
    policy: dict[str, Any],
    as_of: pd.Timestamp | str,
    *,
    holdings: list[dict[str, Any]] | None = None,
    cash: float = 0.0,
    prices: dict[str, float] | None = None,
    exposure_map: dict[str, str] | None = None,
    allow_buys: bool = True,
) -> dict[str, Any]:
    """生成 core_allocations 与持仓感知的调仓单。"""
    ts = pd.Timestamp(as_of).normalize()
    alloc = allocate_core_weights(equity_target, policy)
    rebalance_cfg = policy.get("rebalance") or {}
    lot = int(rebalance_cfg.get("lot_size", 100))
    min_trade_amount = float(rebalance_cfg.get("min_trade_amount", 500.0))
    fee_rate = float(rebalance_cfg.get("fee_rate", 0.0003))
    min_fee = float(rebalance_cfg.get("min_fee", 0.0))
    window = rebalance_window(ts, policy)

    core_etfs = list(alloc["etfs"])
    core_codes = {str(item["code"]) for item in core_etfs}
    exposure_bucket: dict[str, str] = {}
    core_by_code: dict[str, dict[str, Any]] = {}
    for item in core_etfs:
        core_by_code[str(item["code"])] = item
        exposure_bucket.setdefault(str(item["exposure"]), str(item["bucket"]))

    exp_map: dict[str, str] = {}
    for code, value in (exposure_map or {}).items():
        exp_map[str(code)] = str(value)
    for item in core_etfs:
        exp_map[str(item["code"])] = str(item["exposure"])
    policy_substitute_to: dict[str, str] = {}
    for item in core_etfs:
        for sub in item.get("substitutes") or []:
            sub_code = str(sub)
            policy_substitute_to[sub_code] = str(item["exposure"])
            exp_map[sub_code] = str(item["exposure"])

    normalized = _normalize_holdings(holdings)
    prices_map: dict[str, float] = {}
    for code, value in (prices or {}).items():
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if number > 0:
            prices_map[str(code)] = number
    for item in normalized:
        if item["price"] > 0 and item["code"] not in prices_map:
            prices_map[item["code"]] = item["price"]

    holdings_by_code: dict[str, dict[str, Any]] = {}
    for item in normalized:
        code = item["code"]
        if code in holdings_by_code:
            merged = holdings_by_code[code]
            merged["shares"] += item["shares"]
            merged["value"] += item["value"]
        else:
            holdings_by_code[code] = dict(item)
    holdings_list = list(holdings_by_code.values())
    cash = max(0.0, float(cash))
    cash_before = cash
    holdings_value = sum(item["value"] for item in holdings_list)
    total_assets = cash + holdings_value

    # 当前桶市值：只把核心层代码/同暴露替代及防御桶计入核心，其余列为非核心
    bucket_current = {bucket_id: 0.0 for bucket_id in BUCKET_ORDER}
    substitutes: list[dict[str, Any]] = []
    non_core_holdings: list[dict[str, Any]] = []
    non_core_value = 0.0
    for item in holdings_list:
        code = item["code"]
        exposure = exp_map.get(code)
        bucket_id = exposure_bucket.get(exposure) if exposure else None
        if bucket_id is None:
            bucket_id = LEDGER_BUCKET_MAP.get(item.get("bucket") or "")
        if bucket_id is None:
            non_core_value += item["value"]
            non_core_holdings.append(
                {
                    "code": code,
                    "name": item["name"],
                    "bucket": item.get("bucket") or "",
                    "ref": item.get("ref") or "",
                    "shares": item["shares"],
                    "value": round(item["value"], 2),
                    "action": "no_order",
                    "reason": "非核心层持仓不自动清仓、不生成订单",
                }
            )
            continue
        bucket_current[bucket_id] += item["value"]
        if exposure and exposure in exposure_bucket and code not in core_codes:
            matched = next(
                (str(etf["code"]) for etf in core_etfs if str(etf["exposure"]) == exposure),
                "",
            )
            substitutes.append(
                {
                    "code": code,
                    "name": item["name"],
                    "bucket": bucket_id,
                    "ref": exposure,
                    "matched_core_code": matched,
                    "shares": item["shares"],
                    "value": round(item["value"], 2),
                    "action": "hold_substitute",
                    "reason": "同指数/同暴露替代持仓，不强制换仓",
                }
            )
    bucket_current["defensive"] += cash

    buckets_out: dict[str, dict[str, Any]] = {}
    for bucket_id in BUCKET_ORDER:
        meta = dict(alloc["buckets"][bucket_id])
        weight = float(meta["target_weight"])
        target_amount = total_assets * weight
        current_value = bucket_current.get(bucket_id, 0.0)
        meta.update(
            {
                "target_weight": round(weight, 6),
                "target_amount": round(target_amount, 2),
                "current_value": round(current_value, 2),
                "current_weight": round(current_value / total_assets, 6) if total_assets > 0 else 0.0,
                "delta_amount": round(target_amount - current_value, 2),
            }
        )
        buckets_out[bucket_id] = meta

    substitutes_by_exposure: dict[str, list[dict[str, Any]]] = {}
    for item in substitutes:
        substitutes_by_exposure.setdefault(str(item["ref"]), []).append(item)
    etfs_out: list[dict[str, Any]] = []
    for item in core_etfs:
        code = str(item["code"])
        exposure = str(item["exposure"])
        target_weight = float(item["target_weight"])
        target_amount = total_assets * target_weight
        listed = holdings_by_code.get(code)
        listed_value = float(listed["value"]) if listed else 0.0
        sub_items = substitutes_by_exposure.get(exposure, [])
        sub_value = sum(float(sub["value"]) for sub in sub_items)
        etfs_out.append(
            {
                "code": code,
                "market": item["market"],
                "name": item["name"],
                "bucket": item["bucket"],
                "ref": item["ref"],
                "weight_in_bucket": round(float(item["weight_in_bucket"]), 6),
                "target_weight": round(target_weight, 6),
                "target_amount": round(target_amount, 2),
                "listed_current_value": round(listed_value, 2),
                "substitute_value": round(sub_value, 2),
                "current_exposure_value": round(listed_value + sub_value, 2),
                "exposure_delta_amount": round(target_amount - listed_value - sub_value, 2),
                "substitute_codes": [str(sub["code"]) for sub in sub_items],
                "price": prices_map.get(code),
            }
        )

    # 交易意图：只针对 policy 清单核心 ETF；替代持仓先满足同暴露目标
    intents: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    for item in core_etfs:
        code = str(item["code"])
        exposure = str(item["exposure"])
        target_weight = float(item["target_weight"])
        target_amount = total_assets * target_weight
        listed = holdings_by_code.get(code)
        listed_value = float(listed["value"]) if listed else 0.0
        sub_items = substitutes_by_exposure.get(exposure, [])
        sub_value = sum(float(sub["value"]) for sub in sub_items)
        effective_target = max(0.0, target_amount - sub_value)
        delta = effective_target - listed_value
        if abs(delta) <= EPS:
            continue
        side = "buy" if delta > 0 else "sell"
        desired_notional = abs(delta)
        price = prices_map.get(code)
        if listed and listed.get("price", 0) > 0 and not price:
            price = float(listed["price"])
        if side == "sell" and (listed is None or listed["shares"] <= EPS or listed_value <= EPS):
            skipped.append({"code": code, "side": side, "reason": "无清单内核心 ETF 持仓可卖（替代持仓不强制换仓）"})
            continue
        if side == "buy" and not allow_buys:
            skipped.append({"code": code, "side": side, "reason": "护栏控制禁止新增买入（guardrail unavailable/触发）"})
            continue
        if price is None or price <= 0:
            skipped.append({"code": code, "side": side, "reason": "缺少有效价格，跳过订单"})
            continue
        if not window["in_rebalance_window"]:
            outside_policy = window["outside_window_policy"]
            if outside_policy == "block" or (outside_policy == "risk_reduction_only" and side == "buy"):
                skipped.append(
                    {
                        "code": code,
                        "side": side,
                        "reason": f"不在再平衡窗口内（{window['window_start']}~{window['window_end']}），"
                        f"窗口外策略={outside_policy}",
                    }
                )
                continue
        intents.append(
            {
                "public_item": item,
                "code": code,
                "side": side,
                "desired_notional": desired_notional,
                "price": float(price),
                "target_weight": target_weight,
                "target_amount": target_amount,
                "listed_value": listed_value,
                "listed_shares": float(listed["shares"]) if listed else 0.0,
                "substitute_value": sub_value,
                "effective_target": effective_target,
                "exposure": exposure,
            }
        )

    orders: list[dict[str, Any]] = []
    sell_notional_total = 0.0
    buy_notional_total = 0.0
    total_fees = 0.0

    def make_order(intent: dict[str, Any], qty: int, price: float, notional: float, fee: float, reason: str) -> dict[str, Any]:
        item = intent["public_item"]
        cash_flow = notional - fee if intent["side"] == "sell" else -(notional + fee)
        return {
            "side": intent["side"],
            "code": intent["code"],
            "market": item["market"],
            "name": item["name"],
            "bucket": item["bucket"],
            "ref": item["ref"],
            "shares": int(qty),
            "price": round(price, 4),
            "notional": round(notional, 2),
            "fee": round(fee, 2),
            "cash_flow": round(cash_flow, 2),
            "target_weight": round(intent["target_weight"], 6),
            "target_amount": round(intent["target_amount"], 2),
            "current_value": round(intent["listed_value"], 2),
            "substitute_value": round(intent["substitute_value"], 2),
            "trade_date": window["trade_date"],
            "settlement": window["settlement"],
            "reason": reason,
        }

    # 先卖：释放现金，且不受窗口外卖出限制（风险递减）
    for intent in [i for i in intents if i["side"] == "sell"]:
        price = intent["price"]
        desired_shares = intent["desired_notional"] / price
        sellable = min(desired_shares, intent["listed_shares"])
        qty = int(math.floor((sellable + EPS) / lot)) * lot
        if qty <= 0:
            skipped.append({"code": intent["code"], "side": "sell", "reason": f"不足一手（{lot} 份），跳过"})
            continue
        notional = qty * price
        if notional < min_trade_amount - EPS:
            skipped.append(
                {
                    "code": intent["code"],
                    "side": "sell",
                    "reason": f"成交额 {notional:.2f} 低于最小交易额 {min_trade_amount:.2f}",
                }
            )
            continue
        fee = max(notional * fee_rate, min_fee)
        cash += notional - fee
        sell_notional_total += notional
        total_fees += fee
        orders.append(
            make_order(
                intent,
                qty,
                price,
                notional,
                fee,
                f"超配减仓：目标 {intent['effective_target']:.2f}，清单内现有 {intent['listed_value']:.2f}"
                + (f"（同暴露替代 {intent['substitute_value']:.2f} 不强制换仓）" if intent["substitute_value"] > 0 else ""),
            )
        )

    # 后买：只使用卖出后现金，费用计入现金约束
    for intent in [i for i in intents if i["side"] == "buy"]:
        price = intent["price"]
        qty = int(math.floor((intent["desired_notional"] + EPS) / price / lot)) * lot
        if qty <= 0:
            skipped.append({"code": intent["code"], "side": "buy", "reason": f"不足一手（{lot} 份），跳过"})
            continue
        notional = qty * price
        if notional < min_trade_amount - EPS:
            skipped.append(
                {
                    "code": intent["code"],
                    "side": "buy",
                    "reason": f"成交额 {notional:.2f} 低于最小交易额 {min_trade_amount:.2f}",
                }
            )
            continue
        while qty > 0:
            notional = qty * price
            if notional < min_trade_amount - EPS:
                qty = 0
                break
            fee = max(notional * fee_rate, min_fee)
            if notional + fee <= cash + EPS:
                break
            qty -= lot
        if qty <= 0:
            skipped.append(
                {
                    "code": intent["code"],
                    "side": "buy",
                    "reason": "现金不足（含费用）或低于最小交易额，跳过买入",
                }
            )
            continue
        notional = qty * price
        fee = max(notional * fee_rate, min_fee)
        cash -= notional + fee
        buy_notional_total += notional
        total_fees += fee
        orders.append(
            make_order(
                intent,
                qty,
                price,
                notional,
                fee,
                f"低配买入：目标 {intent['effective_target']:.2f}，清单内现有 {intent['listed_value']:.2f}"
                + (f"（同暴露替代 {intent['substitute_value']:.2f} 已计入）" if intent["substitute_value"] > 0 else ""),
            )
        )

    core_allocations = {
        "equity_target": round(float(alloc["equity_target"]), 6),
        "total_assets": round(total_assets, 2),
        "cash": round(cash_before, 2),
        "holdings_value": round(holdings_value, 2),
        "non_core_value": round(non_core_value, 2),
        "buckets": buckets_out,
        "etfs": etfs_out,
        "substitutes": substitutes,
        "non_core_holdings": non_core_holdings,
        "excluded_sleeves": alloc["excluded_sleeves"],
        "allocation_rule": alloc["allocation_rule"],
        "notes": [
            "核心层仅包含 A 股宽基、海外宽基（可选）、黄金商品（可选）与防御现金/债券；"
            "红利/价值/行业/主题不进入核心层。",
            "A 股宽基内部按 policy 清单等权，不做全市场优化；同指数/同暴露非清单 ETF 视为替代，不强制换仓。",
            "非核心持仓不自动清仓；订单只针对核心清单 ETF。",
        ],
    }
    rebalance_meta = {
        "as_of": str(ts.date()),
        "window": window,
        "in_rebalance_window": window["in_rebalance_window"],
        "trade_date": window["trade_date"],
        "settlement": window["settlement"],
        "t_plus": window["t_plus"],
        "lot_size": lot,
        "min_trade_amount": min_trade_amount,
        "fee_rate": fee_rate,
        "min_fee": min_fee,
        "cash_before": round(cash_before, 2),
        "cash_after": round(cash, 2),
        "cash_never_negative": bool(cash >= -EPS),
        "sell_notional": round(sell_notional_total, 2),
        "buy_notional": round(buy_notional_total, 2),
        "total_fees": round(total_fees, 2),
        "orders_count": len(orders),
        "buys_allowed": bool(allow_buys),
        "skipped": skipped,
    }
    return {
        "core_allocations": core_allocations,
        "orders": orders,
        "rebalance": rebalance_meta,
    }
