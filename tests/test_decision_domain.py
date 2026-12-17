from __future__ import annotations

import copy

import pandas as pd
import pytest

from compass.domain.decision import (
    allocate_core_weights,
    apply_position_controls,
    build_core_rebalance,
    build_trend_score,
    combine_risk_score,
    evaluate_budget,
    evaluate_guardrail,
    flow_adjusted_drawdown,
)


@pytest.fixture()
def policy(cfg):
    return copy.deepcopy(cfg.decision_policy)


def test_guardrail_25pct_hard_line_and_budget_caps(policy):
    # dd < 15%：无护栏，风险预算 = 0.8 × risk_score，压力容量 = 0.25/0.25 封顶 0.8
    full = evaluate_budget(1.0, 0.0, policy)
    assert full["target"] == pytest.approx(0.8)
    assert full["guardrail"]["status"] == "ok" and full["guardrail"]["level"] == 0
    # 22% ≤ dd < 25%：二级护栏（cap 5%），剩余回撤预算 3% / 25% = 12%
    mid = evaluate_budget(1.0, 0.22, policy)
    assert mid["guardrail"]["level"] == 2
    assert mid["remaining_drawdown_capacity"] == pytest.approx(0.12)
    assert mid["target"] <= 0.12 + 1e-9
    # 24%：剩余预算 1% / 25% = 4%，低于二级 cap 5%
    near = evaluate_budget(1.0, 0.24, policy)
    assert near["target"] == pytest.approx(0.04, abs=1e-6)
    # 25%：硬边界，目标封顶 0，禁止新增买入
    breach = evaluate_budget(1.0, 0.25, policy)
    assert breach["guardrail"]["level"] == 3
    assert breach["guardrail"]["hard_constraint"] is True
    assert breach["target"] == 0.0
    # 组合净值/持仓历史缺失：unavailable，不应用剩余回撤预算压缩，也不用指数替代
    unavailable = evaluate_guardrail(None, policy)
    assert unavailable["status"] == "unavailable"
    assert unavailable["level"] == 0
    assert unavailable["hard_constraint"] is False
    budget_missing = evaluate_budget(0.6, None, policy)
    assert budget_missing["drawdown"] is None
    assert budget_missing["target"] == pytest.approx(0.48)


def test_reentry_hysteresis_and_step_limit(policy):
    guard = evaluate_guardrail(0.05, policy)
    up = apply_position_controls(
        0.60, 0.20, portfolio_drawdown=0.05, risk_score=0.70, guardrail=guard, policy=policy
    )
    assert up["reentry"]["applied"] is True
    assert up["target"] == pytest.approx(0.45)  # 当前策略每月最多 +25pp
    # 显式验证通用步长约束：改回每月 +10pp 时只加 10pp
    ten_pp = copy.deepcopy(policy)
    ten_pp["reentry"]["max_increase_per_month"] = 0.10
    up_ten = apply_position_controls(
        0.60, 0.20, portfolio_drawdown=0.05, risk_score=0.70,
        guardrail=evaluate_guardrail(0.05, ten_pp), policy=ten_pp,
    )
    assert up_ten["target"] == pytest.approx(0.30)
    low_risk = apply_position_controls(
        0.60, 0.20, portfolio_drawdown=0.05, risk_score=0.40, guardrail=guard, policy=policy
    )
    assert low_risk["reentry"]["applied"] is False
    assert low_risk["target"] == pytest.approx(0.20)  # 滞回维持
    decrease = apply_position_controls(
        0.10, 0.50, portfolio_drawdown=0.18, risk_score=0.30,
        guardrail=evaluate_guardrail(0.18, policy), policy=policy,
    )
    assert decrease["target"] <= 0.10 + 1e-9
    # 护栏 unavailable：仅限制新增买入，不推进目标
    unavailable = apply_position_controls(
        0.60, 0.20, portfolio_drawdown=None, risk_score=0.70,
        guardrail=evaluate_guardrail(None, policy), policy=policy,
    )
    assert unavailable["target"] <= 0.20 + 1e-9
    assert unavailable["guardrail_control"]["new_buys_allowed"] is False


def test_allocate_core_weights_bounds_and_residual(policy):
    alloc = allocate_core_weights(0.55, policy)
    weights = {k: v["target_weight"] for k, v in alloc["buckets"].items()}
    assert weights["a_share_broad"] + weights["overseas_broad"] + weights["gold_commodity"] + weights["defensive"] == pytest.approx(1.0)
    assert weights["overseas_broad"] == pytest.approx(0.10)  # 当前正式配置目标 10%
    assert weights["gold_commodity"] == pytest.approx(0.05)  # 当前正式配置目标 5%
    assert weights["a_share_broad"] == pytest.approx(0.45)
    assert weights["defensive"] == pytest.approx(0.40)
    etf_total = sum(e["target_weight"] for e in alloc["etfs"])
    assert etf_total == pytest.approx(0.60)  # 权益 55% + 黄金 5%
    assert all(e["target_weight"] > 0 for e in alloc["etfs"] if e["bucket"] == "a_share_broad")
    # 关闭可选子仓时退化为原来的 0–80% 权益 + 防御剩余
    closed = copy.deepcopy(policy)
    closed["core"]["overseas_broad"]["target_weight"] = 0.0
    closed["core"]["gold_commodity"]["target_weight"] = 0.0
    alloc_closed = allocate_core_weights(0.55, closed)
    assert alloc_closed["buckets"]["defensive"]["target_weight"] == pytest.approx(0.45)
    zero = allocate_core_weights(0.0, policy)
    assert zero["buckets"]["a_share_broad"]["target_weight"] == 0.0
    assert zero["buckets"]["overseas_broad"]["target_weight"] == 0.0
    assert zero["buckets"]["gold_commodity"]["target_weight"] == pytest.approx(0.05)
    assert zero["buckets"]["defensive"]["target_weight"] == pytest.approx(0.95)
    cap = allocate_core_weights(1.2, policy)
    assert cap["equity_target"] == pytest.approx(0.8)


def test_build_core_rebalance_lots_cash_and_t_plus_one(policy):
    dates = pd.bdate_range("2026-07-01", "2026-12-31")
    prices = {"510300": 4.0, "563360": 1.0, "510500": 6.0, "512100": 2.5}
    result = build_core_rebalance(
        0.5, policy, "2026-09-30", holdings=[], cash=100000.0, prices=prices,
        exposure_map={}, allow_buys=True, trading_dates=dates,
    )
    orders = result["orders"]
    assert len(orders) == 4
    assert all(o["side"] == "buy" for o in orders)
    assert all(int(o["shares"]) % 100 == 0 for o in orders)
    assert all(o["trade_date"] == "2026-10-01" for o in orders)
    assert result["rebalance"]["cash_after"] >= 0
    assert sum(o["notional"] + o["fee"] for o in orders) <= 100000.0 + 1e-6


def test_build_core_rebalance_outside_window_and_non_core_untouched(policy):
    dates = pd.bdate_range("2026-07-01", "2026-12-31")
    prices = {"510300": 4.0, "563360": 1.0, "510500": 6.0, "512100": 2.5, "512890": 1.0, "510310": 4.0}
    # 非窗口月：不允许为买而卖；但目标下降可风险递减卖出
    holdings = [
        {"code": "510300", "market": "sh", "name": "沪深300ETF", "shares": 10000, "price": 4.0, "value": 40000.0},
        {"code": "512890", "market": "sh", "name": "红利低波ETF", "shares": 1000, "price": 1.0, "value": 1000.0},
    ]
    result = build_core_rebalance(
        0.2, policy, "2026-08-31", holdings=holdings, cash=59000.0, prices=prices,
        exposure_map={}, allow_buys=True, trading_dates=dates,
    )
    orders = result["orders"]
    assert not any(o["side"] == "buy" for o in orders)
    assert any(o["side"] == "sell" and o["code"] == "510300" for o in orders)
    assert not any(o["code"] == "512890" for o in orders)  # 非核心不自动清仓
    assert any(item["code"] == "512890" for item in result["core_allocations"]["non_core_holdings"])


def test_build_core_rebalance_substitute_kept_when_within_target(policy):
    dates = pd.bdate_range("2026-07-01", "2026-12-31")
    prices = {"510300": 4.0, "563360": 1.0, "510500": 6.0, "512100": 2.5, "510310": 4.0}
    # 510310 是 510300 的同指数替代；总资产 10 万、执行目标 50%，海外 10% 后 A 股宽基 40%，
    # 000300 暴露目标 = 10% × 10 万 = 10,000，替代持仓恰好 10,000 不强制换仓
    holdings = [{"code": "510310", "market": "sh", "name": "沪深300ETF易方达", "shares": 2500, "price": 4.0, "value": 10000.0}]
    result = build_core_rebalance(
        0.5, policy, "2026-09-30", holdings=holdings, cash=90000.0, prices=prices,
        exposure_map={}, allow_buys=True, trading_dates=dates,
    )
    orders = result["orders"]
    assert not any(o["code"] == "510310" for o in orders)
    assert not any(o["code"] == "510300" for o in orders)
    assert any(s["code"] == "510310" for s in result["core_allocations"]["substitutes"])


def test_build_core_rebalance_hard_guardrail_liquidates_core_only(policy):
    dates = pd.bdate_range("2026-07-01", "2026-12-31")
    prices = {"510300": 4.0, "563360": 1.0, "510500": 6.0, "512100": 2.5, "512890": 1.0}
    holdings = [
        {"code": "510300", "market": "sh", "name": "沪深300ETF", "shares": 5000, "price": 4.0, "value": 20000.0},
        {"code": "512890", "market": "sh", "name": "红利低波ETF", "shares": 1000, "price": 1.0, "value": 1000.0},
    ]
    result = build_core_rebalance(
        0.0, policy, "2026-09-30", holdings=holdings, cash=79000.0, prices=prices,
        exposure_map={}, allow_buys=False, trading_dates=dates, guardrail_triggered=True,
    )
    sells = [o for o in result["orders"] if o["side"] == "sell"]
    assert [(o["code"], o["shares"]) for o in sells] == [("510300", 5000)]
    assert result["rebalance"]["cash_after"] == pytest.approx(99000.0 - sells[0]["fee"], abs=1e-2)


def test_trend_signal_pit_truncation_and_future_tamper(policy):
    dates = pd.bdate_range("2020-01-01", periods=320)
    values = 3000.0 + pd.Series(range(len(dates))).rolling(20).mean().fillna(3000.0).to_numpy()
    frame = pd.DataFrame(
        {"date": dates, "value": values, "available_date": dates}
    )
    cutoff = dates[280]
    base = build_trend_score(frame, cutoff, policy)
    truncated = build_trend_score(frame[frame["date"] <= cutoff].copy(), cutoff, policy)
    tampered = frame.copy()
    tampered.loc[tampered["date"] > cutoff, "value"] = 1.0
    tampered_score = build_trend_score(tampered, cutoff, policy)
    assert base["status"] == "ok"
    assert base["score"] == truncated["score"] == tampered_score["score"]
    assert base.get("data_date") == truncated.get("data_date")


def test_combine_risk_score_with_zero_weight_and_missing_signal(policy):
    signals = {
        "odds": {"score": 0.8, "coverage": 1.0, "freshness": 1.0},
        "erp": {"score": 0.6, "coverage": 1.0, "freshness": 1.0},
        "trend": {"score": 0.4, "coverage": 1.0, "freshness": 1.0},
        "risk_state": {"score": 0.2, "coverage": 1.0, "freshness": 1.0},
    }
    policy = copy.deepcopy(policy)
    policy["signal_weights"] = {"odds": 0.0, "erp": 0.5, "trend": 0.5, "risk_state": 0.0}
    combined = combine_risk_score(signals, policy)
    assert combined["score"] == pytest.approx(0.5)
    signals["trend"] = {"score": None, "coverage": 0.0, "freshness": 0.0}
    missing = combine_risk_score(signals, policy)
    assert missing["score"] == pytest.approx(0.3)  # 缺失项按 0 计入，不按可得权重重算
    assert "trend" in missing["missing"]


def test_flow_adjusted_drawdown_ignores_external_flow():
    # 净值序列 1.0 -> 1.1 -> 入金后总资产翻倍但净值不变 -> 1.045
    frame = pd.DataFrame(
        {
            "date": pd.to_datetime(["2026-01-31", "2026-02-28", "2026-03-31"]),
            "nav": [1.0, 1.1, 1.1],
            "value": [100.0, 110.0, 220.0],
        }
    )
    result = flow_adjusted_drawdown(frame, pd.Timestamp("2026-03-31"), min_points=2)
    assert result["status"] == "ok"
    assert result["drawdown"] == pytest.approx(0.0)
