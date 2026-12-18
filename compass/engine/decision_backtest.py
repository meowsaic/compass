"""核心层回测引擎：只覆盖核心 ETF + 现金，与实盘共用核心决策领域函数。

口径：
- 信号：赔率 6 项 / ERP / 趋势 / 风险状态全部复用 `domain.decision.signals`，按月末 PIT 计算；
- 预算：`evaluate_budget` + `apply_position_controls`（0–80% 权益、组合净值回撤护栏、滞回再入场）；
- 订单：`build_core_rebalance`（季度窗口、100 份手数、最小交易额、费用、先卖后买）；
- 执行：信号月末收盘生成订单，下一交易日收盘执行（T+1），现金/份额/费用完整记录；
- 资产：核心 ETF 使用标的价格指数代理（扣除年化费率拖动），上市日前不可交易；现金收益 0；
- 净值：按资金流调整的时间加权净值（外部入金不改变净值与回撤），回撤护栏只读组合净值回撤。
"""
from __future__ import annotations

import copy
import math
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

from compass.decision_inputs import (
    load_field,
    load_index_inputs,
    load_odds_inputs,
    load_trading_dates,
)
from compass.domain.decision import (
    apply_position_controls,
    build_core_rebalance,
    build_erp_score,
    build_odds_score,
    build_risk_state_score,
    build_trend_score,
    combine_risk_score,
    decision_policy_fingerprint,
    evaluate_budget,
)
from compass.storage.repositories import Store

EPS = 1e-9
TRADING_DAYS = 252
SIGNAL_KEYS = ("odds", "erp", "trend", "risk_state")

EXPOSURE_PROXY = {
    "cs:000300": ("cs_index", "000300"),
    "cs:000510": ("cs_index", "000510"),
    "cs:000905": ("cs_index", "000905"),
    "cs:000852": ("cs_index", "000852"),
    "spx": ("spx", ""),
    "ndx": ("ndx", ""),
    "gold": ("gold", ""),
}


def _index_close(store: Store, dataset: str, ref: str, calendar: pd.DatetimeIndex) -> pd.Series:
    frame = load_field(store, dataset, ref, "close")
    if frame is None or frame.empty:
        return pd.Series(index=calendar, dtype=float)
    dates = pd.to_datetime(frame["date"], errors="coerce").dt.normalize()
    values = pd.to_numeric(frame["value"], errors="coerce")
    series = pd.Series(values.to_numpy(), index=dates).dropna()
    series = series[~series.index.duplicated(keep="last")].sort_index()
    return series.reindex(calendar).ffill()


def _field_series(
    store: Store,
    dataset: str,
    ref: str,
    field: str,
    calendar: pd.DatetimeIndex,
    *,
    scale: float = 1.0,
    fallback: float = 0.0,
) -> pd.Series:
    """读取单字段序列并对齐到交易日：优先前值填充，完全缺失时退回 fallback。"""
    frame = load_field(store, dataset, ref, field)
    if frame is None or frame.empty:
        return pd.Series(fallback, index=calendar, dtype=float)
    dates = pd.to_datetime(frame["date"], errors="coerce").dt.normalize()
    values = pd.to_numeric(frame["value"], errors="coerce") * scale
    series = pd.Series(values.to_numpy(), index=dates).dropna()
    series = series[~series.index.duplicated(keep="last")].sort_index()
    return series.reindex(calendar).ffill().fillna(fallback)


def _buy_hold_level(
    close: pd.Series,
    fee_annual: float,
    listing_date: pd.Timestamp | None,
    calendar: pd.DatetimeIndex,
    *,
    dividend_yield_annual: float = 0.0,
) -> pd.Series:
    """把价格指数转为可交易 ETF 的代理净值：扣年化费率 + 计入固定股息再投资 + 上市日前不可交易。"""
    close = close.astype(float)
    net_carry = float(dividend_yield_annual) - float(fee_annual)
    returns = close.pct_change().fillna(0.0) + net_carry / TRADING_DAYS
    first = close.first_valid_index()
    if first is None:
        return pd.Series(index=calendar, dtype=float)
    returns.loc[:first] = 0.0
    level = close.loc[first] * (1.0 + returns).cumprod()
    level = level.where(level.index >= first, np.nan)
    if listing_date is not None and pd.notna(listing_date):
        level = level.where(level.index >= listing_date, np.nan)
    return level.reindex(calendar)


def _build_prices(
    store: Store,
    config,
    policy: dict[str, Any],
    calendar: pd.DatetimeIndex,
    proxy_fee_annual: float,
    *,
    dividend_yield_annual: float = 0.0,
) -> dict[str, pd.Series]:
    registry = {str(item["code"]): item for item in config.registry}
    codes: list[str] = []
    for bucket_id in ("a_share_broad", "overseas_broad", "gold_commodity"):
        for etf in ((policy.get("core") or {}).get(bucket_id) or {}).get("etfs") or []:
            codes.append(str(etf["code"]))
    out: dict[str, pd.Series] = {}
    cache: dict[tuple[str, str], pd.Series] = {}
    anchors: dict[str, float] = {}
    try:
        for quote in store.portfolio.quotes().values():
            if quote.price is not None and quote.price > 0:
                anchors[str(quote.code)] = float(quote.price)
    except Exception:  # noqa: BLE001 - 报价缺失时退回 1.0 锚点
        anchors = {}
    for code in dict.fromkeys(codes):
        entry = registry.get(code) or {}
        exposure = str(entry.get("exposure") or "")
        proxy = EXPOSURE_PROXY.get(exposure)
        if proxy is None and exposure.startswith("cs:"):
            proxy = ("cs_index", exposure.split(":", 1)[1])
        if proxy is None:
            continue
        if proxy not in cache:
            cache[proxy] = _index_close(store, proxy[0], proxy[1], calendar)
        listing_text = entry.get("listing_date")
        listing_date = pd.Timestamp(listing_text) if listing_text else None
        fee = float(entry.get("fee_rate") or 0.0)
        # 固定股息率仅用于 A 股中证价格指数代理；黄金/海外等不套用该假设
        div_yield = float(dividend_yield_annual) if exposure.startswith("cs:") else 0.0
        level = _buy_hold_level(
            cache[proxy],
            fee + proxy_fee_annual,
            listing_date,
            calendar,
            dividend_yield_annual=div_yield,
        )
        # 将代理净值按最新真实 ETF 价格缩放，使历史价格量级与 100 份手数约束一致
        anchor = anchors.get(code, 1.0)
        valid = level.dropna()
        if anchor > 0 and len(valid) and float(valid.iloc[-1]) > 0:
            level = level * (anchor / float(valid.iloc[-1]))
        out[code] = level
    return out


def _decision_dates(calendar: pd.DatetimeIndex, start: pd.Timestamp, end: pd.Timestamp) -> list[pd.Timestamp]:
    days = calendar[(calendar >= start) & (calendar <= end)]
    if len(days) == 0:
        return []
    dates: list[pd.Timestamp] = []
    for period in pd.Series(days).dt.to_period("M").unique():
        part = days[pd.Series(days).dt.to_period("M").to_numpy() == period]
        if len(part):
            dates.append(pd.Timestamp(part[-1]))
    return dates


def _signal_for_date(
    ts: pd.Timestamp,
    policy: dict[str, Any],
    odds_raw: dict[str, pd.DataFrame],
    pe_frame: pd.DataFrame,
    pe_fallback: pd.DataFrame,
    y10_frame: pd.DataFrame,
    trend_index: pd.DataFrame,
    risk_index: pd.DataFrame,
) -> dict[str, dict[str, Any]]:
    return {
        "odds": build_odds_score(odds_raw, ts, policy),
        "erp": build_erp_score(pe_frame, y10_frame, ts, policy, pe_fallback_frame=pe_fallback),
        "trend": build_trend_score(trend_index, ts, policy),
        "risk_state": build_risk_state_score(risk_index, ts, policy),
    }


def build_signal_bank(
    store: Store,
    policy: dict[str, Any],
    dates: list[pd.Timestamp],
    *,
    progress=None,
) -> dict[str, dict[str, dict[str, Any]]]:
    """预计算给定月末日期的四个原始信号读数（与实盘快照同一函数）。

    信号权重只在 `combine_risk_score` 中使用，因此仅调整信号权重时可复用同一 bank。
    """
    calendar = load_trading_dates(store)
    odds_raw = load_odds_inputs(store, policy, trading_dates=calendar)
    erp_cfg = policy.get("erp") or {}
    pe_frame = load_field(
        store,
        str(erp_cfg.get("pe_dataset") or "cs_index"),
        str(erp_cfg.get("pe_ref") or "000300"),
        str(erp_cfg.get("pe_field") or "pe"),
    )
    pe_fallback = pd.DataFrame()
    if erp_cfg.get("pe_fallback_dataset"):
        pe_fallback = load_field(
            store,
            str(erp_cfg["pe_fallback_dataset"]),
            str(erp_cfg.get("pe_fallback_ref") or erp_cfg.get("pe_ref") or "000300"),
            str(erp_cfg.get("pe_fallback_field") or "static_pe"),
        )
    y10_frame = load_field(
        store,
        str(erp_cfg.get("y10_dataset") or "treasury"),
        str(erp_cfg.get("y10_ref") or ""),
        str(erp_cfg.get("y10_field") or "cn10y"),
    )
    trend_index, _ = load_index_inputs(store, policy.get("trend") or {})
    risk_index, _ = load_index_inputs(store, policy.get("risk_state") or {})
    bank: dict[str, dict[str, dict[str, Any]]] = {}
    for idx, ts in enumerate(dates, start=1):
        bank[str(ts.date())] = _signal_for_date(
            ts, policy, odds_raw, pe_frame, pe_fallback, y10_frame, trend_index, risk_index
        )
        if progress is not None and (idx % 24 == 0 or idx == len(dates)):
            progress(f"信号预计算 {idx}/{len(dates)}")
    return bank


def _policy_for_date(
    policy: dict[str, Any],
    date: pd.Timestamp,
    prices: dict[str, pd.Series],
    registry: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """按可得性过滤核心 ETF（上市日之前不得买入/持有）。"""
    pol = copy.deepcopy(policy)
    for bucket_id in ("a_share_broad", "overseas_broad", "gold_commodity"):
        cfg = (pol.get("core") or {}).get(bucket_id)
        if not isinstance(cfg, dict):
            continue
        available = []
        for etf in cfg.get("etfs") or []:
            code = str(etf["code"])
            entry = registry.get(code) or {}
            listing = entry.get("listing_date")
            if listing and pd.Timestamp(listing) > date:
                continue
            series = prices.get(code)
            if series is None:
                continue
            value = series.get(date)
            if value is None or pd.isna(value) or float(value) <= 0:
                continue
            available.append(etf)
        cfg["etfs"] = available
    return pol


def _fee(notional: float, fee_rate: float, min_fee: float) -> float:
    if notional <= 0:
        return 0.0
    return round(max(notional * fee_rate, min_fee), 2)


def _metrics_from_series(nav: pd.Series, dd: pd.Series, equity_weight: pd.Series | None = None) -> dict[str, Any]:
    nav = nav.dropna().astype(float)
    if len(nav) < 2:
        return {
            "days": int(len(nav)), "total_return": 0.0, "cagr": 0.0, "vol": 0.0, "sharpe": 0.0,
            "max_drawdown": 0.0, "calmar": 0.0, "drawdown_duration_days": 0, "worst_12m": None,
            "avg_equity_weight": None, "pct_months_zero_equity": None, "pct_months_cap_equity": None,
            "yearly_returns": {},
        }
    returns = nav.pct_change().dropna()
    start, end = nav.index[0], nav.index[-1]
    years = max((end - start).days / 365.25, 1e-9)
    total = float(nav.iloc[-1] / nav.iloc[0] - 1.0)
    cagr = float((nav.iloc[-1] / nav.iloc[0]) ** (1.0 / years) - 1.0) if nav.iloc[-1] > 0 else -1.0
    vol = float(returns.std() * math.sqrt(TRADING_DAYS)) if len(returns) > 1 else 0.0
    sharpe = float(returns.mean() * TRADING_DAYS / vol) if vol > 1e-12 else 0.0
    max_dd = float(dd.reindex(nav.index).max()) if len(dd) else 0.0
    calmar = float(cagr / max_dd) if max_dd > 1e-12 else 0.0
    # 回撤持续期：从峰值到恢复的最长自然日
    running_max = nav.cummax()
    underwater = nav < running_max - 1e-12
    longest = 0
    if bool(underwater.any()):
        block = 0
        start_day = None
        for day, flag in underwater.items():
            if flag:
                if start_day is None:
                    start_day = day
                block = (day - start_day).days
                longest = max(longest, block)
            else:
                start_day = None
    monthly = nav.resample("ME").last().pct_change().dropna()
    rolling_12m = nav.pct_change(TRADING_DAYS).dropna()
    if len(rolling_12m):
        worst_12m = float(rolling_12m.min())
    else:
        # 样本不足一年时用首尾年化之外的总收益代替
        worst_12m = float(monthly.min()) if len(monthly) else None
    yearly = {}
    if len(monthly):
        for year, group in monthly.groupby(monthly.index.year):
            yearly[str(year)] = float((1.0 + group).prod() - 1.0)
    out = {
        "days": int(len(nav)),
        "total_return": round(total, 6),
        "cagr": round(cagr, 6),
        "vol": round(vol, 6),
        "sharpe": round(sharpe, 4),
        "max_drawdown": round(max_dd, 6),
        "calmar": round(calmar, 4),
        "drawdown_duration_days": int(longest),
        "worst_12m": round(worst_12m, 6) if worst_12m is not None else None,
        "yearly_returns": {k: round(v, 6) for k, v in yearly.items()},
    }
    if equity_weight is not None and len(equity_weight):
        ew = equity_weight.reindex(nav.index).dropna()
        monthly_ew = ew.resample("ME").last().dropna()
        out["avg_equity_weight"] = round(float(ew.mean()), 6)
        if len(monthly_ew):
            out["pct_months_zero_equity"] = round(float((monthly_ew <= 1e-6).mean()), 4)
            out["pct_months_cap_equity"] = round(float((monthly_ew >= 0.80 - 1e-6).mean()), 4)
        else:
            out["pct_months_zero_equity"] = None
            out["pct_months_cap_equity"] = None
    return out


def _slice_nav(nav: pd.Series, start: pd.Timestamp | None, end: pd.Timestamp | None) -> pd.Series:
    if nav.empty:
        return nav
    mask = pd.Series(True, index=nav.index)
    if start is not None:
        mask &= nav.index >= start
    if end is not None:
        mask &= nav.index <= end
    part = nav.loc[mask]
    if part.empty:
        return part
    return part / part.iloc[0]


def _benchmark_nav(
    returns: pd.Series,
    calendar: pd.DatetimeIndex,
    weights: tuple[float, float] | None = None,
    defensive_returns: pd.Series | None = None,
) -> pd.Series:
    """由每日收益构造净值；weights 给出时按月初再平衡的股/防御权重合成。"""
    idx = calendar
    r = returns.reindex(idx).fillna(0.0)
    if weights is None:
        return (1.0 + r).cumprod()
    r_def = (
        defensive_returns.reindex(idx).fillna(0.0)
        if defensive_returns is not None
        else pd.Series(0.0, index=idx)
    )
    eq_w, def_w = weights
    nav = 1.0
    values: dict[pd.Timestamp, float] = {}
    current_eq_w = eq_w
    current_def_w = def_w
    current_month = None
    for day in idx:
        if current_month is None or day.to_period("M") != current_month:
            current_month = day.to_period("M")
            current_eq_w, current_def_w = eq_w, def_w
        g_eq = 1.0 + float(r.loc[day])
        g_def = 1.0 + float(r_def.loc[day])
        growth = current_eq_w * g_eq + current_def_w * g_def
        nav *= growth
        if growth > 0:
            current_eq_w = current_eq_w * g_eq / growth
            current_def_w = current_def_w * g_def / growth
        values[day] = nav
    return pd.Series(values, dtype=float)


def run_core_backtest(
    store: Store,
    config,
    *,
    policy: dict[str, Any] | None = None,
    start: str | None = None,
    end: str | None = None,
    design_end: str | None = None,
    valid_start: str | None = None,
    initial_capital: float = 100_000.0,
    monthly_contribution: float = 0.0,
    proxy_fee_annual: float | None = None,
    cash_yield_annual: float | None = None,
    dividend_yield_annual: float | None = None,
    cost_multiplier: float = 1.0,
    fee_rate_override: float | None = None,
    min_fee_override: float | None = None,
    external_flows: list[dict[str, Any]] | None = None,
    signal_bank: dict[str, dict[str, dict[str, Any]]] | None = None,
    progress=None,
) -> dict[str, Any]:
    """运行核心层回测并返回可序列化 payload。"""
    policy_obj = copy.deepcopy(policy if isinstance(policy, dict) else config.decision_policy)
    research_bt = (config.research.get("backtest") or {}) if hasattr(config, "research") else {}
    start_ts = pd.Timestamp(start or research_bt.get("start") or "2013-01-01").normalize()
    proxy_fee = float(
        proxy_fee_annual if proxy_fee_annual is not None else research_bt.get("proxy_fee_annual", 0.005)
    )
    dividend_yield = float(
        dividend_yield_annual
        if dividend_yield_annual is not None
        else research_bt.get("dividend_yield_annual", 0.025)
    )
    cash_fallback = float(research_bt.get("cash_yield_fallback", 0.0))
    registry = {str(item["code"]): item for item in config.registry} if hasattr(config, "registry") else {}
    if not registry:
        registry = {str(item["code"]): item for item in (config.raw.get("registry") or {}).get("etfs") or []}

    calendar_all = pd.DatetimeIndex(load_trading_dates(store))
    if len(calendar_all) == 0:
        raise ValueError("数据库没有交易日历（cs_index 无数据），无法回测")
    end_ts = pd.Timestamp(end).normalize() if end else pd.Timestamp(calendar_all[-1]).normalize()
    calendar = calendar_all[(calendar_all >= start_ts) & (calendar_all <= end_ts)]
    if len(calendar) < 60:
        raise ValueError(f"回测区间交易日不足：{start_ts.date()} ~ {end_ts.date()} 仅 {len(calendar)} 天")
    if cash_yield_annual is not None:
        cash_yield_all = pd.Series(float(cash_yield_annual), index=calendar_all, dtype=float).clip(lower=0.0)
    else:
        cash_yield_all = _field_series(
            store, "treasury", "", "cn2y", calendar_all, scale=0.01, fallback=cash_fallback
        ).clip(lower=0.0)
    cash_yield = cash_yield_all.reindex(calendar).ffill().fillna(cash_fallback).clip(lower=0.0)
    raw_decision_dates = _decision_dates(calendar, start_ts, end_ts)
    # 第一月不作为信号决策月：需要先有至少一个完整月净值路径；仍允许在首月末决策。
    prices = _build_prices(
        store, config, policy_obj, calendar_all, proxy_fee, dividend_yield_annual=dividend_yield
    )
    missing_codes = [
        str(etf["code"])
        for bucket in ("a_share_broad", "overseas_broad", "gold_commodity")
        for etf in (policy_obj.get("core") or {}).get(bucket, {}).get("etfs") or []
        if str(etf["code"]) not in prices
    ]
    if missing_codes:
        raise ValueError(f"核心 ETF 缺少可用的价格代理：{sorted(set(missing_codes))}")

    if signal_bank is None:
        signal_bank = build_signal_bank(store, policy_obj, raw_decision_dates, progress=progress)
    else:
        missing_signal_dates = [str(d.date()) for d in raw_decision_dates if str(d.date()) not in signal_bank]
        if missing_signal_dates:
            extra = build_signal_bank(
                store, policy_obj, [pd.Timestamp(x) for x in missing_signal_dates], progress=progress
            )
            signal_bank = {**signal_bank, **extra}

    # 核心代码 → sleeve 映射（用于当前权益口径）
    code_sleeve: dict[str, str] = {}
    for bucket_id in ("a_share_broad", "overseas_broad", "gold_commodity"):
        for etf in ((policy_obj.get("core") or {}).get(bucket_id) or {}).get("etfs") or []:
            code_sleeve[str(etf["code"])] = bucket_id
    for code, entry in registry.items():
        if code not in code_sleeve and entry.get("layer") == "core":
            code_sleeve[code] = str(entry.get("sleeve") or "")

    rebalance_cfg = policy_obj.get("rebalance") or {}
    lot = int(rebalance_cfg.get("lot_size", 100))
    min_trade_amount = float(rebalance_cfg.get("min_trade_amount", 500.0))
    base_fee_rate = float(rebalance_cfg.get("fee_rate", 0.0003))
    fee_rate = float(fee_rate_override if fee_rate_override is not None else base_fee_rate) * cost_multiplier
    min_fee = float(min_fee_override if min_fee_override is not None else rebalance_cfg.get("min_fee", 0.0)) * cost_multiplier
    max_drawdown_limit = float((policy_obj.get("core_equity") or {}).get("max_drawdown", 0.25))
    max_equity_cap = float((policy_obj.get("core_equity") or {}).get("max", 0.80))

    month_groups: list[tuple[pd.Period, list[pd.Timestamp]]] = []
    periods = pd.Series(calendar).dt.to_period("M")
    for period in periods.unique():
        days = [pd.Timestamp(d) for d in calendar[periods.to_numpy() == period]]
        month_groups.append((period, days))

    flow_schedule: dict[str, float] = {}
    if external_flows:
        for item in external_flows:
            day = str(item.get("date") or "")[:10]
            amount = float(item.get("amount") or 0.0)
            if day and amount:
                flow_schedule[day] = flow_schedule.get(day, 0.0) + amount
    elif monthly_contribution > 0:
        for _period, days in month_groups:
            flow_schedule[str(days[0].date())] = float(monthly_contribution)

    shares: dict[str, int] = {}
    cash = float(initial_capital)
    nav = 1.0
    peak_nav = 1.0
    prev_value = float(initial_capital)
    pending_orders: list[dict[str, Any]] = []
    nav_rows: list[dict[str, Any]] = []
    trades: list[dict[str, Any]] = []
    decisions: list[dict[str, Any]] = []
    guardrail_events: list[dict[str, Any]] = []
    violations: list[dict[str, Any]] = []
    skipped_orders: list[dict[str, Any]] = []
    total_fees = 0.0
    turnover_notional = 0.0
    reentry_count = 0
    guardrail_active_months = 0
    breached_months = 0
    prev_guardrail_level = 0

    def portfolio_holdings(day: pd.Timestamp) -> list[dict[str, Any]]:
        out = []
        for code, qty in shares.items():
            if qty <= 0:
                continue
            px_series = prices.get(code)
            px = float(px_series.loc[day]) if px_series is not None and pd.notna(px_series.get(day)) else None
            entry = registry.get(code) or {}
            out.append(
                {
                    "code": code,
                    "market": entry.get("market") or ("sh" if code.startswith(("5", "6")) else "sz"),
                    "name": entry.get("name") or code,
                    "shares": float(qty),
                    "price": px,
                    "value": float(qty) * px if px is not None else 0.0,
                    "bucket": code_sleeve.get(code, ""),
                    "ref": entry.get("exposure") or "",
                    "price_missing": px is None,
                }
            )
        return out

    def value_on(day: pd.Timestamp) -> float:
        total = float(cash)
        for code, qty in shares.items():
            if qty <= 0:
                continue
            px = prices[code].get(day)
            if px is not None and pd.notna(px):
                total += float(qty) * float(px)
        return total

    def equity_value_on(day: pd.Timestamp) -> float:
        total = 0.0
        for code, qty in shares.items():
            if qty <= 0 or code_sleeve.get(code) not in ("a_share_broad", "overseas_broad"):
                continue
            px = prices[code].get(day)
            if px is not None and pd.notna(px):
                total += float(qty) * float(px)
        return total

    def execute_pending(orders: list[dict[str, Any]], day: pd.Timestamp) -> None:
        nonlocal cash, total_fees, turnover_notional
        # 先卖后买
        for side in ("sell", "buy"):
            for order in [item for item in orders if item.get("side") == side]:
                code = str(order.get("code") or "")
                px_series = prices.get(code)
                px = float(px_series.loc[day]) if px_series is not None and pd.notna(px_series.get(day)) else None
                if px is None or px <= 0:
                    skipped_orders.append({"date": str(day.date()), "code": code, "side": side, "reason": "执行日缺少有效价格"})
                    continue
                qty = int(order.get("shares") or 0)
                if qty <= 0:
                    continue
                if side == "sell":
                    held = int(shares.get(code, 0))
                    qty = min(qty, held)
                    if qty <= 0:
                        skipped_orders.append({"date": str(day.date()), "code": code, "side": "sell", "reason": "无可用持仓"})
                        continue
                    notional = round(qty * px, 2)
                    if notional < min_trade_amount - EPS:
                        skipped_orders.append({"date": str(day.date()), "code": code, "side": "sell", "reason": "低于最小交易额"})
                        continue
                    fee = _fee(notional, fee_rate, min_fee)
                    shares[code] = held - qty
                    if shares[code] <= 0:
                        shares.pop(code, None)
                    cash += notional - fee
                    total_fees += fee
                    turnover_notional += notional
                    trades.append(
                        {
                            "date": str(day.date()), "side": "sell", "code": code, "shares": qty,
                            "price": round(px, 4), "notional": round(notional, 2), "fee": fee,
                            "reason": order.get("reason") or "",
                        }
                    )
                else:
                    # 买入：按执行日价格重新约束现金、最小交易额与 80% 权益上限
                    while qty > 0:
                        notional = round(qty * px, 2)
                        if notional < min_trade_amount - EPS:
                            qty = 0
                            break
                        fee = _fee(notional, fee_rate, min_fee)
                        total_after = value_on(day)
                        eq_after = equity_value_on(day) + (notional if code_sleeve.get(code) in ("a_share_broad", "overseas_broad") else 0.0)
                        cap_ok = True
                        if total_after + fee > 0 and code_sleeve.get(code) in ("a_share_broad", "overseas_broad"):
                            cap_ok = (eq_after / (total_after + fee)) <= max_equity_cap + 1e-6
                        if notional + fee <= cash + EPS and cap_ok:
                            break
                        qty -= lot
                    if qty <= 0:
                        skipped_orders.append(
                            {"date": str(day.date()), "code": code, "side": "buy",
                             "reason": "执行日现金不足/超权益上限/低于最小交易额"}
                        )
                        continue
                    notional = round(qty * px, 2)
                    fee = _fee(notional, fee_rate, min_fee)
                    shares[code] = int(shares.get(code, 0)) + qty
                    cash -= notional + fee
                    total_fees += fee
                    turnover_notional += notional
                    trades.append(
                        {
                            "date": str(day.date()), "side": "buy", "code": code, "shares": qty,
                            "price": round(px, 4), "notional": round(notional, 2), "fee": fee,
                            "reason": order.get("reason") or "",
                        }
                    )

    prev_day: pd.Timestamp | None = None
    for _period, days in month_groups:
        first_day = days[0]
        if pending_orders:
            execute_pending(pending_orders, first_day)
            pending_orders = []

        flow_today = float(flow_schedule.get(str(first_day.date()), 0.0))

        month_dd = 0.0
        month_eq_weight = 0.0
        for day in days:
            # 现金按前一日年化利率逐交易日计息；先于当日外部资金流入入账
            if prev_day is not None and cash > 0:
                rate = float(cash_yield.get(prev_day, 0.0))
                if rate > 0:
                    cash *= 1.0 + rate / TRADING_DAYS
            cf = flow_today if day == first_day else 0.0
            if cf:
                cash += cf
            value = value_on(day)
            if prev_value > 0:
                daily_ret = (value - cf) / prev_value - 1.0
            else:
                daily_ret = 0.0
            nav *= 1.0 + daily_ret
            peak_nav = max(peak_nav, nav)
            dd_today = max(0.0, 1.0 - nav / peak_nav) if peak_nav > 0 else 0.0
            month_dd = dd_today
            eq_w = (equity_value_on(day) / value) if value > 0 else 0.0
            month_eq_weight = eq_w
            prev_value = value
            prev_day = day
            nav_rows.append(
                {
                    "date": str(day.date()),
                    "nav": nav,
                    "drawdown": dd_today,
                    "total_assets": value,
                    "cash": cash,
                    "equity_weight": eq_w,
                    "external_flow": cf,
                }
            )

        decision_date = days[-1]
        raw_signals = signal_bank.get(str(decision_date.date())) or {}
        weights = policy_obj.get("signal_weights") or {}
        signals = {
            key: {**raw_signals.get(key, {}), "key": key, "weight": float(weights.get(key, 0.0))}
            for key in SIGNAL_KEYS
        }
        combined = combine_risk_score(signals, policy_obj)
        risk_score = combined.get("score")
        risk_value = float(risk_score) if risk_score is not None else 0.0
        budget = evaluate_budget(risk_score if risk_score is not None else None, month_dd, policy_obj)
        controls = apply_position_controls(
            float(budget["target"]),
            month_eq_weight,
            portfolio_drawdown=month_dd,
            risk_score=risk_value if risk_score is not None else None,
            guardrail=budget["guardrail"],
            policy=policy_obj,
            initial_buildup=False,
        )
        target = float(controls["target"])
        execution_target = float(controls.get("execution_target", target))
        control = controls.get("guardrail_control") or {}
        reentry = controls.get("reentry") or {}
        if reentry.get("applied"):
            reentry_count += 1
        guard = budget.get("guardrail") or {}
        guard_level = int(guard.get("level") or 0)
        if guard_level > 0:
            guardrail_active_months += 1
        if str(guard.get("status") or "") == "triggered" and guard_level >= 3:
            breached_months += 1
        if guard_level != prev_guardrail_level or guard_level > 0:
            guardrail_events.append(
                {
                    "date": str(decision_date.date()),
                    "status": guard.get("status"),
                    "level": guard_level,
                    "action": control.get("action"),
                    "drawdown": round(month_dd, 6),
                    "target": round(target, 6),
                    "reason": control.get("reason") or guard.get("reason") or "",
                }
            )
        prev_guardrail_level = guard_level

        pol_date = _policy_for_date(policy_obj, decision_date, prices, registry)
        holdings_list = portfolio_holdings(decision_date)
        prices_at = {
            code: float(series.loc[decision_date])
            for code, series in prices.items()
            if series is not None and pd.notna(series.get(decision_date)) and float(series.loc[decision_date]) > 0
        }
        guardrail_triggered = bool(
            guard_level > 0
            or str(control.get("action") or "none") not in ("none", "restrict_new_buys", "initial_buildup")
        )
        # 当没有任何可交易核心 ETF（极端早期）时跳过订单
        has_etfs = any(
            (pol_date.get("core") or {}).get(bucket, {}).get("etfs")
            for bucket in ("a_share_broad", "overseas_broad", "gold_commodity")
        )
        if has_etfs:
            rebalance = build_core_rebalance(
                execution_target,
                pol_date,
                decision_date,
                holdings=holdings_list,
                cash=float(cash),
                prices=prices_at,
                exposure_map={},
                allow_buys=bool(control.get("new_buys_allowed", True)),
                trading_dates=calendar_all,
                guardrail_triggered=guardrail_triggered,
            )
            orders = list(rebalance.get("orders") or [])
        else:
            rebalance = {"orders": [], "core_allocations": {}, "rebalance": {}}
            orders = []
        pending_orders = orders
        decisions.append(
            {
                "date": str(decision_date.date()),
                "risk_score": round(risk_value, 6) if risk_score is not None else None,
                "signal_coverage": combined.get("coverage"),
                "signal_confidence": combined.get("confidence"),
                "drawdown": round(month_dd, 6),
                "guardrail_status": guard.get("status"),
                "guardrail_level": guard_level,
                "guardrail_action": control.get("action"),
                "budget_target": round(float(budget["target"]), 6),
                "target": round(target, 6),
                "execution_target": round(execution_target, 6),
                "current_equity": round(month_eq_weight, 6),
                "binding_constraints": budget.get("binding_constraints") or [],
                "orders_count": len(orders),
                "orders": orders,
                "reentry_status": reentry.get("status"),
                "equity_target_after": round(execution_target, 6),
            }
        )

    # 最后一个交易日的未执行订单记录为 pending（不进入成交/费用）
    pending_unexecuted = len(pending_orders)

    nav_series = pd.Series(
        {pd.Timestamp(row["date"]): float(row["nav"]) for row in nav_rows}, dtype=float
    ).sort_index()
    dd_series = pd.Series(
        {pd.Timestamp(row["date"]): float(row["drawdown"]) for row in nav_rows}, dtype=float
    ).sort_index()
    eq_series = pd.Series(
        {pd.Timestamp(row["date"]): float(row["equity_weight"]) for row in nav_rows}, dtype=float
    ).sort_index()
    cash_series = pd.Series(
        {pd.Timestamp(row["date"]): float(row["cash"]) for row in nav_rows}, dtype=float
    ).sort_index()

    # 约束与生门检查
    if float(cash_series.min()) < -1e-6:
        violations.append({"code": "negative_cash", "value": float(cash_series.min())})
    monthly_equity = eq_series.resample("ME").last().dropna()
    if len(monthly_equity) and float(monthly_equity.max()) > max_equity_cap + 1e-4:
        violations.append({"code": "equity_cap_breach", "value": float(monthly_equity.max())})
    if float(monthly_equity.min()) < -1e-9:
        violations.append({"code": "negative_equity", "value": float(monthly_equity.min())})
    # 回撤硬线：逐日检查
    max_dd_realized = float(dd_series.max()) if len(dd_series) else 0.0
    dd_line_breached = max_dd_realized > max_drawdown_limit + 1e-6
    if dd_line_breached:
        violations.append(
            {"code": "max_drawdown_breach", "value": round(max_dd_realized, 6), "limit": max_drawdown_limit}
        )

    # 基准：沪深300全收益（价格指数 + 固定股息）、中债-新综合财富指数、静态股债与 60/40
    csi_close = _index_close(store, "cs_index", "000300", calendar_all).reindex(calendar)
    csi_price_ret = csi_close.pct_change().fillna(0.0)
    csi_total_ret = (csi_price_ret + dividend_yield / TRADING_DAYS).clip(lower=-0.99)
    cash_ret = (cash_yield / TRADING_DAYS).clip(lower=0.0)
    bond_close = _index_close(store, "bond_index", "", calendar_all).reindex(calendar)
    if bool(bond_close.notna().any()):
        bond_ret = bond_close.pct_change().fillna(0.0)
        bond_source = "中债-新综合财富指数（bond_index）"
    else:
        bond_ret = cash_ret.copy()
        bond_source = "bond_index 缺失，退化为 2 年期国债现金收益"
    benchmark_navs = {
        "csi300": _benchmark_nav(csi_total_ret, calendar),
        "bond": _benchmark_nav(bond_ret, calendar),
        "static_30_70": _benchmark_nav(
            csi_total_ret, calendar, weights=(0.30, 0.70), defensive_returns=bond_ret
        ),
        "static_50_50": _benchmark_nav(
            csi_total_ret, calendar, weights=(0.50, 0.50), defensive_returns=bond_ret
        ),
        "sixty_forty": _benchmark_nav(
            csi_total_ret, calendar, weights=(0.60, 0.40), defensive_returns=cash_ret
        ),
    }
    benchmark_names = {
        "csi300": "沪深300全收益",
        "bond": "中债新综合",
        "static_30_70": "静态30/70",
        "static_50_50": "静态50/50",
        "sixty_forty": "60/40（股/现金）",
    }

    # 回撤硬线：逐段（全样本/设计期/验证期）统计
    design_end_ts = pd.Timestamp(design_end or research_bt.get("design_end") or "2018-12-31").normalize()
    valid_start_ts = pd.Timestamp(valid_start or research_bt.get("valid_start") or "2019-01-01").normalize()
    segments = {
        "full": (calendar[0], calendar[-1]),
        "design": (calendar[0], min(design_end_ts, calendar[-1])),
        "validation": (max(valid_start_ts, calendar[0]), calendar[-1]),
    }
    strategy_metrics: dict[str, Any] = {}
    benchmark_full_metrics: dict[str, Any] = {}
    for name, (seg_start, seg_end) in segments.items():
        seg_nav = _slice_nav(nav_series, pd.Timestamp(seg_start), pd.Timestamp(seg_end))
        seg_dd = 1.0 - seg_nav / seg_nav.cummax() if len(seg_nav) else seg_nav
        seg_ew = eq_series.reindex(seg_nav.index)
        strategy_metrics[name] = _metrics_from_series(seg_nav, seg_dd, seg_ew)
        for bench_name, bench_nav in benchmark_navs.items():
            b_nav = _slice_nav(bench_nav, pd.Timestamp(seg_start), pd.Timestamp(seg_end))
            b_dd = 1.0 - b_nav / b_nav.cummax() if len(b_nav) else b_nav
            benchmark_full_metrics.setdefault(bench_name, {})[name] = _metrics_from_series(b_nav, b_dd)

    years = max((calendar[-1] - calendar[0]).days / 365.25, 1e-9)
    total_assets_series = pd.Series(
        {pd.Timestamp(row["date"]): float(row["total_assets"]) for row in nav_rows}, dtype=float
    )
    avg_assets = float(total_assets_series.mean()) if len(total_assets_series) else initial_capital
    all_trades_count = len(trades)
    gate_failures = []
    full_mdd = float(strategy_metrics.get("full", {}).get("max_drawdown") or 0.0)
    valid_mdd = float(strategy_metrics.get("validation", {}).get("max_drawdown") or 0.0)
    if full_mdd > max_drawdown_limit + 1e-6:
        gate_failures.append(f"全样本最大回撤 {full_mdd:.2%} 超过硬线 {max_drawdown_limit:.1%}")
    if valid_mdd > max_drawdown_limit + 1e-6:
        gate_failures.append(f"验证期最大回撤 {valid_mdd:.2%} 超过硬线 {max_drawdown_limit:.1%}")
    structural = [v for v in violations if v["code"] in ("negative_cash", "equity_cap_breach", "negative_equity")]
    if structural:
        gate_failures.append(f"约束违规：{structural}")
    payload = {
        "schema": "decision_backtest.v1",
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "as_of": str(calendar[-1].date()),
        "start": str(calendar[0].date()),
        "end": str(calendar[-1].date()),
        "policy_fingerprint": decision_policy_fingerprint(policy_obj),
        "config_fingerprint": getattr(config, "policy_hash", "") or "",
        "initial_capital": round(float(initial_capital), 2),
        "monthly_contribution": round(float(monthly_contribution), 2),
        "assumptions": {
            "instrument_scope": "仅核心层场内 ETF + 现金；不含行业/主题/红利价值建议层",
            "price_proxy": "核心 ETF 以对应中证价格指数 + 固定年化股息率代理全收益，按 registry.fee_rate + proxy_fee_annual 扣年化费率拖动；当前核心仅沪深300（cs:000300）；其他宽基/海外/黄金不进入核心回测",
            "proxy_fee_annual": proxy_fee,
            "dividend_yield_annual": dividend_yield,
            "dividend_yield_basis": f"A 股中证价格指数按固定年化股息率 {dividend_yield:.2%} 逐交易日计入再投资；实际股息率逐年波动，此处为固定近似",
            "listing_rule": "上市日之前不可交易；A股宽基等权只在已上市标的间分配",
            "cash_yield": round(float(cash_yield.mean()), 6) if len(cash_yield) else 0.0,
            "cash_yield_basis": "按 2 年期国债收益率（treasury cn2y）逐交易日计息，作为货币/短债现金收益近似",
            "execution": "月末收盘计算信号与订单，下一交易日收盘执行（T+1）；先卖后买；100 份取整；费用与最小交易额按决策策略",
            "fee_rate": fee_rate,
            "min_fee": min_fee,
            "cost_multiplier": cost_multiplier,
            "drawdown_limit": max_drawdown_limit,
            "equity_cap": max_equity_cap,
            "drawdown_source": "portfolio_nav_twr（资金流调整后的组合净值）",
            "signals": "赔率 6 项 / ERP / 趋势 / 风险状态与实盘共用同一领域函数，按 available_date PIT 截断",
            "benchmarks": f"沪深300全收益（价格 + 固定股息 {dividend_yield:.2%}，不扣费用）100%；{bond_source} 100%；静态 30/70、静态 50/50 为沪深300全收益/中债新综合按月初再平衡、不扣费用；60/40 为 60% 沪深300全收益 + 40% 现金（2Y 国债收益），按月再平衡、不扣费用",
        },
        "policy": {
            "version": policy_obj.get("version"),
            "core_equity": policy_obj.get("core_equity"),
            "signal_weights": policy_obj.get("signal_weights"),
            "guardrails": (policy_obj.get("budget") or {}).get("guardrails"),
            "reentry": policy_obj.get("reentry"),
            "rebalance": policy_obj.get("rebalance"),
        },
        "metrics": strategy_metrics,
        "benchmarks": {
            key: {"name": benchmark_names[key], "metrics": benchmark_full_metrics.get(key, {})}
            for key in benchmark_names
        },
        "stats": {
            "trades": all_trades_count,
            "total_fees": round(total_fees, 2),
            "fee_drag_ratio": round(total_fees / initial_capital, 6) if initial_capital > 0 else 0.0,
            "annual_turnover": round(turnover_notional / avg_assets / years, 4) if avg_assets > 0 else 0.0,
            "guardrail_active_months": guardrail_active_months,
            "breached_months": breached_months,
            "reentry_count": reentry_count,
            "pending_unexecuted_orders": pending_unexecuted,
            "skipped_orders": len(skipped_orders),
        },
        "constraints": {
            "equity_range": [0.0, max_equity_cap],
            "max_drawdown_limit": max_drawdown_limit,
            "max_drawdown_realized": round(max_dd_realized, 6),
            "drawdown_breached": dd_line_breached,
            "violations": violations,
            "gate_passed": not gate_failures,
            "gate_failures": gate_failures,
        },
        "series": {
            "dates": [str(d.date()) for d in nav_series.index],
            "nav": [round(float(v), 6) for v in nav_series.to_numpy()],
            "drawdown": [round(float(v), 6) for v in dd_series.to_numpy()],
            "equity_weight": [round(float(v), 6) for v in eq_series.to_numpy()],
            "benchmarks": {
                key: {
                    "dates": [str(d.date()) for d in nav.index],
                    "nav": [round(float(v), 6) for v in nav.to_numpy()],
                }
                for key, nav in benchmark_navs.items()
            },
        },
        "decisions": decisions,
        "trades": trades,
        "guardrail_events": guardrail_events,
        "skipped_orders": skipped_orders[:200],
        "data_notes": [
            f"沪深300以价格指数 + 固定年化股息率 {dividend_yield:.2%}（计入再投资）代理全收益，再按 registry.fee_rate + proxy_fee_annual 扣年化费率；固定股息率为近似假设",
            "核心权益仅使用沪深300（510300 及同指数替代）；其他宽基、海外、黄金仅保留在研究/资金面展示，不进入核心配置与回测",
            "现金收益按 2 年期国债收益率逐交易日计息（货币/短债近似），不再按 0 收益",
            f"对照基准：{bond_source}；静态 30/70、静态 50/50 与 60/40 均按月初再平衡、不扣费用",
            "前视控制：信号只用 available_date <= 决策日的数据；上市日前不可交易；决策与执行间隔 T+1",
        ],
    }
    return payload
