"""核心层资产配置与持仓感知调仓单。

口径：
- 核心层只包含 A 股宽基、海外宽基（可选，默认 0、上限 15%）、黄金商品（可选，默认 0）、
  防御现金/债券（承接剩余）；映射不到核心 exposure 的持仓一律归非核心，不进入目标、不下单。
- A 股宽基内部按 policy 清单等权（MVP 透明规则，不做全市场优化）。
- 同指数/同暴露的非清单 ETF 视为替代：同暴露未超目标时不强制换仓；但同暴露总目标低于
  替代持仓市值（含 target=0 / hard_zero / 窗口外风险递减）时必须对替代持仓生成卖出。
- 非核心持仓不自动清仓；先卖后买、现金不为负、100 份取整、费用与最小交易额按展示精度一致；
- 订单 T+1 执行，交易日优先取库内交易日历，取不到退回工作日并标注；
  窗口外仅允许风险递减卖出。
"""
from __future__ import annotations

import math
from typing import Any

import pandas as pd

EPS = 1e-9
BUCKET_ORDER = ("a_share_broad", "overseas_broad", "gold_commodity", "defensive")


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(value)))


def _core_bounds(policy: dict[str, Any]) -> tuple[float, float]:
    core = policy.get("core_equity") or {}
    return float(core.get("min", 0.0)), float(core.get("max", 0.8))


def _bucket_configured_weight(bucket_cfg: dict[str, Any]) -> float:
    """target_weight 优先（显式 0 即禁用），缺省才回退 default_weight。"""
    if "target_weight" in bucket_cfg and bucket_cfg.get("target_weight") is not None:
        return float(bucket_cfg.get("target_weight"))
    return float(bucket_cfg.get("default_weight", 0.0))


def _bucket_cap(bucket_cfg: dict[str, Any], cap_default: float) -> float:
    return min(float(cap_default), float(bucket_cfg.get("max_weight", cap_default)))


def effective_bucket_configured_weight(bucket_cfg: dict[str, Any], cap_default: float) -> float:
    """策略里某可选桶可配置的正权重：受 enabled 与 max_weight 约束。"""
    if not bool(bucket_cfg.get("enabled", True)):
        return 0.0
    configured = _bucket_configured_weight(bucket_cfg)
    cap = _bucket_cap(bucket_cfg, cap_default)
    return min(max(0.0, configured), max(0.0, cap))


def gold_commodity_target_weight(policy: dict[str, Any] | None) -> float:
    """决策 policy 中黄金商品（gold_commodity）桶的有效配置权重。

    与 ``allocate_core_weights`` 共用 enabled / target_weight-default_weight 优先级 /
    max_weight 上限口径；不包含独立的商品（豆粕）桶，也不把 bucket 内 ETF weight
    当成组合权重。返回 0 表示该策略不会配置黄金。
    """
    gold_cfg = ((policy or {}).get("core") or {}).get("gold_commodity") or {}
    return effective_bucket_configured_weight(gold_cfg, 0.10)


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


def allocate_core_weights(
    equity_target: float,
    policy: dict[str, Any],
    *,
    initial_buildup_cap: float | None = None,
) -> dict[str, Any]:
    """给定权益目标（0–80%），计算核心层 bucket 与 ETF 目标权重。

    分配层只向下封顶、不因 `core_equity.min` 抬高给定目标；首次建仓时上界取
    `min(initial_buildup_cap, core_equity.max)`。
    """
    _min_equity, max_equity = _core_bounds(policy)
    upper = max_equity
    if initial_buildup_cap is not None:
        upper = max(0.0, min(float(initial_buildup_cap), max_equity))
    target = _clamp(float(equity_target), 0.0, upper)
    cfg = policy.get("core") or {}

    def bucket_cfg(bucket_id: str) -> dict[str, Any] | None:
        value = cfg.get(bucket_id)
        return value if isinstance(value, dict) else None

    a_cfg = bucket_cfg("a_share_broad") or {}
    ov_cfg = bucket_cfg("overseas_broad")
    gold_cfg = bucket_cfg("gold_commodity")

    ov_enabled = bool(ov_cfg.get("enabled", True)) if ov_cfg is not None else False
    ov_configured = _bucket_configured_weight(ov_cfg) if ov_cfg is not None else 0.0
    ov_cap = _bucket_cap(ov_cfg, 0.15) if ov_cfg is not None else 0.0
    ov_weight = min(max(0.0, ov_configured), ov_cap, target) if ov_cfg is not None and ov_enabled else 0.0

    a_enabled = bool(a_cfg.get("enabled", True))
    a_weight = max(0.0, target - ov_weight) if a_enabled else 0.0

    gold_enabled = bool(gold_cfg.get("enabled", True)) if gold_cfg is not None else False
    gold_configured = _bucket_configured_weight(gold_cfg) if gold_cfg is not None else 0.0
    gold_cap = _bucket_cap(gold_cfg, 0.10) if gold_cfg is not None else 0.0
    non_equity_room = max(0.0, 1.0 - a_weight - ov_weight)
    gold_weight = (
        min(max(0.0, gold_configured), gold_cap, non_equity_room)
        if gold_cfg is not None and gold_enabled
        else 0.0
    )
    defensive_weight = max(0.0, 1.0 - a_weight - ov_weight - gold_weight)

    bucket_cfgs: dict[str, dict[str, Any]] = {"a_share_broad": a_cfg}
    bucket_weights: dict[str, float] = {"a_share_broad": a_weight}
    bucket_meta: dict[str, dict[str, Any]] = {
        "a_share_broad": {
            "id": "a_share_broad",
            "name": str(a_cfg.get("name") or "A股宽基"),
            "enabled": a_enabled,
            "target_weight": a_weight,
            "allocation_rule": str(a_cfg.get("allocation_rule") or "equal_weight"),
        },
    }
    if ov_cfg is not None:
        bucket_cfgs["overseas_broad"] = ov_cfg
        bucket_weights["overseas_broad"] = ov_weight
        bucket_meta["overseas_broad"] = {
            "id": "overseas_broad",
            "name": str(ov_cfg.get("name") or "海外宽基（可选）"),
            "enabled": ov_enabled,
            "target_weight": ov_weight,
            "configured_weight": ov_configured,
            "default_weight": float(ov_cfg.get("default_weight", 0.0)),
            "max_weight": ov_cap,
            "capped": bool(ov_configured > ov_weight + EPS),
            "allocation_rule": str(ov_cfg.get("allocation_rule") or "equal_weight"),
        }
    if gold_cfg is not None:
        bucket_cfgs["gold_commodity"] = gold_cfg
        bucket_weights["gold_commodity"] = gold_weight
        bucket_meta["gold_commodity"] = {
            "id": "gold_commodity",
            "name": str(gold_cfg.get("name") or "黄金商品（可选）"),
            "enabled": gold_enabled,
            "target_weight": gold_weight,
            "configured_weight": gold_configured,
            "default_weight": float(gold_cfg.get("default_weight", 0.0)),
            "max_weight": gold_cap,
            "capped": bool(gold_configured > gold_weight + EPS),
            "allocation_rule": str(gold_cfg.get("allocation_rule") or "equal_weight"),
        }
    bucket_meta["defensive"] = {
        "id": "defensive",
        "name": "防御现金/债券",
        "enabled": True,
        "target_weight": defensive_weight,
        "instrument": "cash_or_bond",
        "allocation_rule": "residual",
    }

    etfs_out: list[dict[str, Any]] = []
    for bucket_id, cfg_bucket in bucket_cfgs.items():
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
        "allocation_rule": "equal_weight",
    }


def rebalance_window(
    as_of: pd.Timestamp | str,
    policy: dict[str, Any],
    *,
    trading_dates: list[Any] | tuple[Any, ...] | pd.DatetimeIndex | None = None,
) -> dict[str, Any]:
    """计算季度/月度再平衡窗口与 T+1 真实交易日（无日历时退回工作日并标注）。"""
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
    t_plus = int(cfg.get("t_plus", 1))

    calendar_dates: list[pd.Timestamp] = []
    for value in ([] if trading_dates is None else trading_dates):
        parsed = pd.to_datetime(value, errors="coerce")
        if pd.notna(parsed):
            calendar_dates.append(pd.Timestamp(parsed).normalize())
    future_dates = sorted({day for day in calendar_dates if day > ts})
    if future_dates:
        if len(future_dates) >= t_plus:
            next_day = future_dates[t_plus - 1]
        else:
            next_day = future_dates[-1]
        source = "market_calendar"
    else:
        next_day = pd.bdate_range(ts + pd.Timedelta(days=1), periods=t_plus)[-1]
        source = "fallback_weekday"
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
        "trade_date_source": source,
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
        price_value = item.get("price")
        price_missing = price_value is None or float(price_value) <= 0
        price = 0.0 if price_missing else float(price_value)
        value = item.get("value")
        value_f = float(value) if value is not None else (shares * price if price > 0 else 0.0)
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
                "price_missing": bool(price_missing),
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
    trading_dates: list[Any] | tuple[Any, ...] | pd.DatetimeIndex | None = None,
    block_reason: str | None = None,
    guardrail_triggered: bool = False,
    orders_blocked_reason: str | None = None,
    reserve_buy_fee_buffer: bool = False,
    initial_buildup_cap: float | None = None,
) -> dict[str, Any]:
    """生成 core_allocations 与持仓感知的调仓单。"""
    ts = pd.Timestamp(as_of).normalize()
    alloc_cap: float | None = None
    if initial_buildup_cap is not None:
        _, max_equity = _core_bounds(policy)
        alloc_cap = max(0.0, min(float(initial_buildup_cap), max_equity))
    requested_alloc = allocate_core_weights(equity_target, policy, initial_buildup_cap=alloc_cap)
    requested_target = float(requested_alloc["equity_target"])
    rebalance_cfg = policy.get("rebalance") or {}
    lot = int(rebalance_cfg.get("lot_size", 100))
    min_trade_amount = float(rebalance_cfg.get("min_trade_amount", 500.0))
    fee_rate = float(rebalance_cfg.get("fee_rate", 0.0003))
    min_fee = float(rebalance_cfg.get("min_fee", 0.0))
    window = rebalance_window(ts, policy, trading_dates=trading_dates)

    core_defs = list(requested_alloc["etfs"])
    core_codes = {str(item["code"]) for item in core_defs}
    exposure_bucket: dict[str, str] = {}
    for item in core_defs:
        exposure_bucket.setdefault(str(item["exposure"]), str(item["bucket"]))
    exposure_bucket.setdefault("defensive", "defensive")

    exp_map: dict[str, str] = {}
    for code, value in (exposure_map or {}).items():
        exp_map[str(code)] = str(value)
    for item in core_defs:
        exp_map[str(item["code"])] = str(item["exposure"])
    for item in core_defs:
        for sub in item.get("substitutes") or []:
            exp_map[str(sub)] = str(item["exposure"])

    normalized = _normalize_holdings(holdings)
    prices_map: dict[str, float] = {}
    for code, value in (prices or {}).items():
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if number > 0:
            prices_map[str(code)] = number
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
    cash = round(max(0.0, float(cash)), 2)
    cash_before = cash
    holdings_value = sum(item["value"] for item in holdings_list)
    total_assets = cash + holdings_value

    # 只按 exposure 映射归类：映射不到核心 exposure 的持仓一律非核心
    substitutes: list[dict[str, Any]] = []
    non_core_holdings: list[dict[str, Any]] = []
    unrecognized_equity_holdings: list[dict[str, Any]] = []
    defensive_holdings: list[dict[str, Any]] = []
    non_core_value = 0.0
    for item in holdings_list:
        code = item["code"]
        exposure = exp_map.get(code)
        bucket_id = exposure_bucket.get(exposure) if exposure else None
        if bucket_id is None:
            non_core_value += item["value"]
            holding_bucket = item.get("bucket") or ""
            entry = {
                "code": code,
                "name": item["name"],
                "bucket": holding_bucket,
                "ref": item.get("ref") or exposure or "",
                "shares": item["shares"],
                "price": item["price"] if item["price"] > 0 else None,
                "value": round(item["value"], 2),
                "action": "no_order",
                "reason": "无法映射到核心 exposure，归非核心；不进入核心目标、不生成订单",
            }
            non_core_holdings.append(entry)
            if holding_bucket == "broad":
                unrecognized_equity_holdings.append(
                    {
                        **entry,
                        "reason": "不在 policy 白名单且无法按 ref 识别为核心 exposure；"
                        "归非核心，硬约束下无法减仓",
                    }
                )
            continue
        if bucket_id == "defensive":
            defensive_holdings.append(
                {
                    "code": code,
                    "name": item["name"],
                    "bucket": "defensive",
                    "ref": item.get("ref") or exposure or "",
                    "shares": item["shares"],
                    "value": round(item["value"], 2),
                }
            )
            continue
        if code not in core_codes:
            matched = next(
                (str(etf["code"]) for etf in core_defs if str(etf["exposure"]) == exposure),
                "",
            )
            substitutes.append(
                {
                    "code": code,
                    "market": item.get("market") or "",
                    "name": item["name"],
                    "bucket": bucket_id,
                    "ref": exposure,
                    "matched_core_code": matched,
                    "shares": item["shares"],
                    "price": item["price"] if item["price"] > 0 else None,
                    "value": round(item["value"], 2),
                    "action": "hold_or_reduce_by_target",
                    "reason": "同指数/同暴露替代持仓：同暴露未超目标不强制换仓；超目标时按风险递减减仓",
                }
            )

    investable_assets = max(0.0, total_assets - non_core_value)
    investable_ratio = (investable_assets / total_assets) if total_assets > 0 else requested_target
    effective_target = min(requested_target, investable_ratio) if total_assets > 0 else requested_target
    alloc = allocate_core_weights(effective_target, policy, initial_buildup_cap=alloc_cap)
    for _ in range(5):
        trial = allocate_core_weights(effective_target, policy, initial_buildup_cap=alloc_cap)
        core_weight = sum(
            float(meta["target_weight"])
            for bucket_id, meta in trial["buckets"].items()
            if bucket_id != "defensive"
        )
        if core_weight <= investable_ratio + 1e-9:
            alloc = trial
            break
        effective_target = max(0.0, effective_target - (core_weight - investable_ratio))
        alloc = allocate_core_weights(effective_target, policy, initial_buildup_cap=alloc_cap)
    core_etfs = list(alloc["etfs"])
    target_by_code = {str(item["code"]): float(item["target_weight"]) for item in core_etfs}

    def holding_bucket(item: dict[str, Any]) -> str | None:
        exposure = exp_map.get(str(item["code"]))
        return exposure_bucket.get(exposure) if exposure else None

    core_missing_price_codes = sorted(
        str(item["code"])
        for item in holdings_list
        if item.get("price_missing") and holding_bucket(item) is not None
    )
    non_core_missing_price_codes = sorted(
        str(item["code"])
        for item in holdings_list
        if item.get("price_missing") and holding_bucket(item) is None
    )
    core_valuation_incomplete = bool(core_missing_price_codes)
    non_core_valuation_incomplete = bool(non_core_missing_price_codes)
    valuation_incomplete = core_valuation_incomplete or non_core_valuation_incomplete

    bucket_current = {bucket_id: 0.0 for bucket_id in alloc["buckets"]}
    for item in holdings_list:
        bucket_id = holding_bucket(item)
        if bucket_id is not None:
            bucket_current[bucket_id] = bucket_current.get(bucket_id, 0.0) + item["value"]
    bucket_current["defensive"] = bucket_current.get("defensive", 0.0) + cash

    buckets_out: dict[str, dict[str, Any]] = {}
    for bucket_id, bucket_meta in alloc["buckets"].items():
        meta = dict(bucket_meta)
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
    for item in core_defs:
        code = str(item["code"])
        exposure = str(item["exposure"])
        target_weight = float(target_by_code.get(code, 0.0))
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

    intents: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    valuation_warnings: list[str] = []
    defensive_codes = {str(item["code"]) for item in defensive_holdings}
    has_defensive_missing = any(code in defensive_codes for code in core_missing_price_codes)
    core_valuation_label = "核心/防御" if has_defensive_missing else "核心"
    if core_valuation_incomplete:
        valuation_warnings.extend(
            f"{core_valuation_label}持仓 {code} 缺少有效价格（{core_valuation_label}估值不完整，买入/目标差额单停用）"
            for code in core_missing_price_codes
        )
    if non_core_valuation_incomplete:
        valuation_warnings.extend(
            f"非核心持仓 {code} 缺少有效价格（非核心缺价仅告警：允许目标差额买入，停用正常目标差额卖出）"
            for code in non_core_missing_price_codes
        )
    if block_reason:
        skipped.append({"code": "*", "side": "buy", "reason": str(block_reason)})
        allow_buys = False
    if orders_blocked_reason:
        skipped.append({"code": "*", "side": "*", "reason": str(orders_blocked_reason)})
        orders_blocked = True
    else:
        orders_blocked = False
    # 清算语义以执行目标（本函数 equity_target）为准，而不是决策目标
    execution_target = float(equity_target)
    if alloc_cap is not None:
        execution_target = min(max(0.0, execution_target), alloc_cap)
    # 非核心缺价：正常目标差额卖出停用；执行目标为 0 的全额清算或护栏触发的风险递减减仓仍放行
    allow_risk_reduction_sells = bool(execution_target <= EPS or guardrail_triggered)
    exposures: list[str] = []
    seen_exp: set[str] = set()
    for item in core_etfs:
        exp = str(item["exposure"])
        if exp not in seen_exp:
            seen_exp.add(exp)
            exposures.append(exp)
    if core_valuation_incomplete and not orders_blocked:
        core_defs_by_code = {str(item["code"]): item for item in core_etfs}
        # 已定价核心持仓：主力 + 替代；缺价持仓跳过并保留警告
        priced_core: list[tuple[dict[str, Any], dict[str, Any], float, str]] = []
        for holding in holdings_list:
            code = str(holding["code"])
            exposure = exp_map.get(code)
            bucket_id = exposure_bucket.get(exposure) if exposure else None
            if bucket_id is None or bucket_id == "defensive":
                continue
            if holding.get("price_missing"):
                skipped.append(
                    {
                        "code": code,
                        "side": "sell",
                        "reason": "核心持仓缺有效价格，跳过目标单/卖出并保留警告（核心估值不完整）",
                    }
                )
                continue
            price = prices_map.get(code) or (
                float(holding["price"]) if holding.get("price", 0) > 0 else None
            )
            if price is None or price <= 0:
                skipped.append(
                    {
                        "code": code,
                        "side": "sell",
                        "reason": "核心持仓缺有效价格，跳过目标单/卖出并保留警告（核心估值不完整）",
                    }
                )
                continue
            priced_core.append((holding, core_defs_by_code.get(code, {}), float(price), bucket_id or ""))
        priced_total = sum(float(holding["value"]) for holding, _item, _price, _bucket in priced_core)
        if execution_target <= EPS:
            sell_plan = {str(holding["code"]): float(holding["shares"]) for holding, _i, _p, _b in priced_core}
            target_mode = "full_liquidation"
        else:
            target_value = execution_target * total_assets
            excess = max(0.0, priced_total - target_value)
            sell_plan = {}
            for holding, _item, price, _bucket in priced_core:
                share_of_core = (float(holding["value"]) / priced_total) if priced_total > 0 else 0.0
                sell_amount = min(float(holding["value"]), excess * share_of_core)
                shares_to_sell = min(
                    float(holding["shares"]),
                    (sell_amount / price) if price > 0 else 0.0,
                )
                lot = int((policy.get("rebalance") or {}).get("lot_size", 100))
                qty = int(math.floor((shares_to_sell + EPS) / lot)) * lot
                if qty > 0:
                    sell_plan[str(holding["code"])] = float(qty)
            target_mode = "reduce_to_execution_target"
        if target_mode == "reduce_to_execution_target":
            skipped.append(
                {
                    "code": "*",
                    "side": "buy",
                    "reason": (
                        "核心估值不完整，买入/目标差额单停用；按 execution_target "
                        f"{execution_target:.1%} 比例减仓已定价核心持仓"
                    ),
                }
            )
        for holding, core_item, price, bucket_id in priced_core:
            code = str(holding["code"])
            qty = sell_plan.get(code, 0.0)
            if qty <= EPS:
                continue
            exposure = str(exp_map.get(code) or "")
            if code in core_defs_by_code:
                target_weight = float(target_by_code.get(code, 0.0))
                target_amount = total_assets * target_weight
                item_meta = {
                    "code": code,
                    "market": core_item["market"],
                    "name": core_item["name"],
                    "bucket": core_item["bucket"],
                    "ref": core_item["ref"],
                }
            else:
                target_weight = 0.0
                target_amount = total_assets * sum(
                    float(target_by_code[str(etf["code"])])
                    for etf in core_etfs
                    if str(etf["exposure"]) == exposure
                )
                item_meta = {
                    "code": code,
                    "market": holding.get("market") or ("sh" if code.startswith("5") else "sz"),
                    "name": holding["name"],
                    "bucket": bucket_id,
                    "ref": exposure,
                }
            intents.append(
                {
                    "public_item": item_meta,
                    "code": code,
                    "side": "sell",
                    "desired_notional": qty * float(price),
                    "price": round(float(price), 4),
                    "target_weight": target_weight,
                    "target_amount": target_amount,
                    "current_value": float(holding["value"]),
                    "listed_shares": float(holding["shares"]),
                    "substitute_value": 0.0,
                    "effective_target": 0.0 if target_mode == "full_liquidation" else execution_target,
                    "is_substitute": code not in core_defs_by_code,
                    "is_liquidation": target_mode == "full_liquidation",
                    "is_core_incomplete_reduce": target_mode == "reduce_to_execution_target",
                }
            )
    for exposure in ([] if (core_valuation_incomplete or orders_blocked) else exposures):
        group = [item for item in core_etfs if str(item["exposure"]) == exposure]
        group_target = sum(total_assets * float(target_by_code[str(item["code"])]) for item in group)
        sub_items = substitutes_by_exposure.get(exposure, [])
        sub_value = sum(float(sub["value"]) for sub in sub_items)
        # 替代持仓按目标权重的比例占用同暴露目标，剩余由各清单 ETF 各自对账
        effective_by_code: dict[str, float] = {}
        for item in group:
            code = str(item["code"])
            target_i = total_assets * float(target_by_code[code])
            if group_target > EPS and sub_value > EPS:
                eff_i = max(0.0, target_i - sub_value * (target_i / group_target))
            else:
                eff_i = target_i
            effective_by_code[code] = eff_i
        for item in group:
            code = str(item["code"])
            listed = holdings_by_code.get(code)
            listed_value = float(listed["value"]) if listed else 0.0
            delta_i = effective_by_code[code] - listed_value
            target_i = total_assets * float(target_by_code[code])
            if abs(delta_i) <= EPS:
                continue
            if delta_i > 0:
                # 同暴露低配：用清单内核心 ETF 补齐；替代持仓不卖出、不强制换仓
                if not allow_buys:
                    skipped.append(
                        {
                            "code": code,
                            "side": "buy",
                            "reason": "护栏/买入阻断控制禁止新增买入（guardrail/opening-cash/price）",
                        }
                    )
                    continue
                if not window["in_rebalance_window"] and window["outside_window_policy"] == "block":
                    skipped.append(
                        {
                            "code": code,
                            "side": "buy",
                            "reason": f"不在再平衡窗口内（{window['window_start']}~{window['window_end']}）",
                        }
                    )
                    continue
                if not window["in_rebalance_window"] and window["outside_window_policy"] == "risk_reduction_only":
                    skipped.append(
                        {
                            "code": code,
                            "side": "buy",
                            "reason": f"不在再平衡窗口内（{window['window_start']}~{window['window_end']}），窗口外仅允许风险递减卖出",
                        }
                    )
                    continue
                price = prices_map.get(code)
                if price is None or price <= 0:
                    skipped.append({"code": code, "side": "buy", "reason": "缺少有效价格（报价超龄或缺失），跳过订单"})
                    continue
                desired_notional = delta_i
                if reserve_buy_fee_buffer:
                    # 预留买入费用，确保成交后权益占比（按成交后扣费总资产）不超过目标上限
                    fee_rate_buf = max(0.0, float(fee_rate))
                    notional_cap = (
                        desired_notional / (1.0 + fee_rate_buf) if fee_rate_buf > 0 else desired_notional
                    )
                    notional_cap = min(notional_cap, max(0.0, desired_notional - max(0.0, float(min_fee))))
                    desired_notional = max(0.0, notional_cap)
                    if desired_notional <= EPS:
                        skipped.append(
                            {"code": code, "side": "buy", "reason": "预留交易费用后买入额度不足，跳过订单"}
                        )
                        continue
                intents.append(
                    {
                        "public_item": {
                            "code": code,
                            "market": item["market"],
                            "name": item["name"],
                            "bucket": item["bucket"],
                            "ref": item["ref"],
                        },
                        "code": code,
                        "side": "buy",
                        "desired_notional": desired_notional,
                        "price": round(float(price), 4),
                        "target_weight": float(target_by_code[code]),
                        "target_amount": target_i,
                        "current_value": listed_value,
                        "substitute_value": sub_value,
                        "effective_target": effective_by_code[code],
                    }
                )
            else:
                if non_core_valuation_incomplete and not allow_risk_reduction_sells:
                    skipped.append(
                        {
                            "code": code,
                            "side": "sell",
                            "reason": "非核心持仓缺有效价格（仅告警）：停用正常目标差额卖出，避免按低估总资产超卖",
                        }
                    )
                    continue
                if non_core_valuation_incomplete and allow_risk_reduction_sells and execution_target <= EPS:
                    # 目标为 0 的全额清算按实际份额放行
                    sell_amount = listed_value
                else:
                    sell_amount = min(-delta_i, listed_value)
                if sell_amount <= EPS:
                    continue
                price = prices_map.get(code) or (float(listed["price"]) if listed and listed["price"] > 0 else None)
                if price is None or price <= 0:
                    skipped.append({"code": code, "side": "sell", "reason": "缺少有效价格（报价超龄或缺失），跳过订单"})
                    continue
                intents.append(
                    {
                        "public_item": {
                            "code": code,
                            "market": item["market"],
                            "name": item["name"],
                            "bucket": item["bucket"],
                            "ref": item["ref"],
                        },
                        "code": code,
                        "side": "sell",
                        "desired_notional": sell_amount,
                        "price": round(float(price), 4),
                        "target_weight": float(target_by_code[code]),
                        "target_amount": target_i,
                        "current_value": listed_value,
                        "listed_shares": float(listed["shares"]) if listed else 0.0,
                        "substitute_value": sub_value,
                        "effective_target": effective_by_code[code],
                        "is_substitute": False,
                    }
                )
        # 替代持仓：仅当同暴露替代市值超过该暴露总目标时，才对替代持仓做风险递减减仓
        sub_excess = sub_value if group_target <= EPS else max(0.0, sub_value - group_target)
        remaining = sub_excess
        if remaining <= EPS:
            continue
        if non_core_valuation_incomplete and not allow_risk_reduction_sells:
            skipped.append(
                {
                    "code": "*",
                    "side": "sell",
                    "reason": "非核心持仓缺有效价格（仅告警）：停用正常目标差额卖出（含替代减仓），避免按低估总资产超卖",
                }
            )
            continue
        for sub in sub_items:
            if remaining <= EPS:
                break
            code = str(sub["code"])
            sell_amount = min(remaining, float(sub["value"]))
            if sell_amount <= EPS:
                continue
            price = prices_map.get(code) or (float(sub["price"]) if sub.get("price") else None)
            if price is None or price <= 0:
                skipped.append({"code": code, "side": "sell", "reason": "缺少有效价格（报价超龄或缺失），跳过替代持仓减仓"})
                remaining -= sell_amount
                continue
            intents.append(
                {
                    "public_item": {
                        "code": code,
                        "market": sub.get("market") or ("sh" if code.startswith("5") else "sz"),
                        "name": sub["name"],
                        "bucket": sub["bucket"],
                        "ref": sub["ref"],
                    },
                    "code": code,
                    "side": "sell",
                    "desired_notional": sell_amount,
                    "price": round(float(price), 4),
                    "target_weight": 0.0,
                    "target_amount": group_target,
                    "current_value": float(sub["value"]),
                    "listed_shares": float(sub["shares"]),
                    "substitute_value": float(sub["value"]),
                    "effective_target": group_target,
                    "matched_core_code": sub.get("matched_core_code") or "",
                    "is_substitute": True,
                }
            )
            remaining -= sell_amount

    orders: list[dict[str, Any]] = []
    sell_notional_total = 0.0
    buy_notional_total = 0.0
    total_fees = 0.0
    # 非核心缺价时：买入受剩余核心权益预算封顶（跨 exposure 共用），避免低估总资产导致破 80% 上限
    if non_core_valuation_incomplete:
        core_target_value = sum(
            total_assets * float(target_by_code[str(item["code"])]) for item in core_etfs
        )
        current_core_known = sum(
            float(item["value"])
            for item in holdings_list
            if holding_bucket(item) is not None
        )
        remaining_buy_budget = max(0.0, core_target_value - current_core_known)
    else:
        remaining_buy_budget = float("inf")

    def make_order(intent: dict[str, Any], qty: int, price: float, notional: float, fee: float, reason: str) -> dict[str, Any]:
        item = intent["public_item"]
        cash_flow = round(notional - fee, 2) if intent["side"] == "sell" else round(-(notional + fee), 2)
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
            "cash_flow": cash_flow,
            "target_weight": round(intent["target_weight"], 6),
            "target_amount": round(intent["target_amount"], 2),
            "current_value": round(intent["current_value"], 2),
            "substitute_value": round(intent["substitute_value"], 2),
            "trade_date": window["trade_date"],
            "trade_date_source": window["trade_date_source"],
            "settlement": window["settlement"],
            "reason": reason,
        }

    for intent in [i for i in intents if i["side"] == "sell"]:
        price = round(float(intent["price"]), 4)
        desired_shares = intent["desired_notional"] / price if price > 0 else 0.0
        sellable = min(desired_shares, intent["listed_shares"])
        qty = int(math.floor((sellable + EPS) / lot)) * lot
        if qty <= 0:
            skipped.append({"code": intent["code"], "side": "sell", "reason": f"不足一手（{lot} 份），跳过"})
            continue
        notional = round(qty * price, 2)
        if notional < min_trade_amount - EPS:
            skipped.append(
                {
                    "code": intent["code"],
                    "side": "sell",
                    "reason": f"成交额 {notional:.2f} 低于最小交易额 {min_trade_amount:.2f}",
                }
            )
            continue
        fee = round(max(notional * fee_rate, min_fee), 2)
        cash = round(cash + notional - fee, 2)
        sell_notional_total += notional
        total_fees += fee
        if intent.get("is_core_incomplete_reduce"):
            reason = (
                "核心估值不完整，买入/目标差额单停用；按 execution_target 比例减仓已定价核心持仓（100 份向下取整）"
            )
        elif intent.get("is_liquidation"):
            reason = "核心估值不完整且执行目标为 0：对已定价核心持仓全额卖出（缺价持仓跳过并保留警告）"
        elif intent.get("is_substitute"):
            reason = (
                f"同暴露总目标 {intent['effective_target']:.2f} 低于替代持仓/当前暴露，风险递减减仓"
                f"{'（目标归零/hard_zero）' if intent['effective_target'] <= EPS else ''}；非强制换仓"
            )
        else:
            reason = f"超配减仓：目标 {intent['effective_target']:.2f}，清单内现有 {intent['current_value']:.2f}" + (
                f"（同暴露替代 {intent['substitute_value']:.2f} 先保留/后减）" if intent["substitute_value"] > 0 else ""
            )
        orders.append(make_order(intent, qty, price, notional, fee, reason))

    for intent in [i for i in intents if i["side"] == "buy"]:
        price = round(float(intent["price"]), 4)
        allowed_notional = min(float(intent["desired_notional"]), remaining_buy_budget)
        if allowed_notional <= EPS:
            skipped.append(
                {
                    "code": intent["code"],
                    "side": "buy",
                    "reason": "剩余核心权益预算不足（非核心缺价下按执行目标封顶），跳过买入",
                }
            )
            continue
        qty = int(math.floor((allowed_notional + EPS) / price / lot)) * lot
        if qty <= 0:
            skipped.append({"code": intent["code"], "side": "buy", "reason": f"不足一手（{lot} 份），跳过"})
            continue
        notional = round(qty * price, 2)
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
            notional = round(qty * price, 2)
            if notional < min_trade_amount - EPS:
                qty = 0
                break
            fee = round(max(notional * fee_rate, min_fee), 2)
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
        notional = round(qty * price, 2)
        fee = round(max(notional * fee_rate, min_fee), 2)
        cash = round(cash - notional - fee, 2)
        remaining_buy_budget = max(0.0, remaining_buy_budget - notional)
        buy_notional_total += notional
        total_fees += fee
        orders.append(
            make_order(
                intent,
                qty,
                price,
                notional,
                fee,
                f"低配买入：目标 {intent['effective_target']:.2f}，清单内现有 {intent['current_value']:.2f}"
                + (f"（同暴露替代 {intent['substitute_value']:.2f} 已计入）" if intent["substitute_value"] > 0 else ""),
            )
        )

    core_allocations = {
        "equity_target": round(effective_target, 6),
        "execution_target": round(execution_target, 6),
        "policy_equity_target": round(requested_target, 6),
        "effective_equity_target": round(effective_target, 6),
        "requested_equity_target": round(requested_target, 6),
        "target_capped_by_investable": bool(effective_target < requested_target - EPS),
        "valuation_incomplete": bool(valuation_incomplete),
        "core_valuation_incomplete": bool(core_valuation_incomplete),
        "non_core_valuation_incomplete": bool(non_core_valuation_incomplete),
        "core_valuation_label": core_valuation_label,
        "core_missing_prices": core_missing_price_codes,
        "non_core_missing_prices": non_core_missing_price_codes,
        "valuation_missing_prices": core_missing_price_codes + non_core_missing_price_codes,
        "valuation_warnings": valuation_warnings,
        "total_assets": round(total_assets, 2),
        "investable_assets": round(investable_assets, 2),
        "cash": round(cash_before, 2),
        "holdings_value": round(holdings_value, 2),
        "non_core_value": round(non_core_value, 2),
        "buckets": buckets_out,
        "etfs": etfs_out,
        "substitutes": substitutes,
        "defensive_holdings": defensive_holdings,
        "non_core_holdings": non_core_holdings,
        "unrecognized_equity_holdings": unrecognized_equity_holdings,
        "allocation_rule": alloc["allocation_rule"],
        "notes": [
            "核心层仅包含 policy 配置的核心子仓（当前为沪深300：510300 主标的 + 同指数替代）与防御现金/债券；其他宽基、海外、黄金等映射不到核心 exposure 的持仓一律归非核心，仅作研究/资金面展示。",
            "核心子仓内部按 policy 清单等权；同指数/同暴露非清单 ETF 当同暴露未超目标时不强制换仓，超目标时按风险递减减仓。",
            "非核心持仓不自动清仓；核心目标金额不超过总资产减非核心市值（investable_assets）。",
            "config 防御工具（如 511360/511990）映射到 defensive 桶，计入当前市值且不压低 investable_assets。",
        ],
    }
    rebalance_meta = {
        "as_of": str(ts.date()),
        "window": window,
        "in_rebalance_window": window["in_rebalance_window"],
        "trade_date": window["trade_date"],
        "trade_date_source": window["trade_date_source"],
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
        "blocked_reason": block_reason,
        "buys_blocked_reason": block_reason,
        "orders_blocked_reason": orders_blocked_reason,
        "valuation_incomplete": bool(valuation_incomplete),
        "core_valuation_incomplete": bool(core_valuation_incomplete),
        "non_core_valuation_incomplete": bool(non_core_valuation_incomplete),
        "skipped": skipped,
    }
    return {
        "core_allocations": core_allocations,
        "orders": orders,
        "rebalance": rebalance_meta,
    }
