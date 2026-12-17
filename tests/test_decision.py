from __future__ import annotations

import copy
import json

import numpy as np
import pandas as pd
import pytest

from compass.domain.decision import (
    allocate_core_weights,
    apply_guardrail_control,
    apply_position_controls,
    apply_reentry,
    build_core_rebalance,
    build_erp_score,
    build_odds_score,
    build_risk_state_score,
    build_trend_score,
    combine_risk_score,
    evaluate_budget,
    evaluate_guardrail,
    flow_adjusted_drawdown,
    load_decision_policy,
    rebalance_window,
)
from compass.domain.decision.policy import PolicyError


def _policy() -> dict:
    return copy.deepcopy(load_decision_policy())


def _monthly_frame(
    months: int = 60,
    start: str = "2020-01-31",
    *,
    slope: float = 1.0,
    values: np.ndarray | None = None,
    available_offset_days: int = -1,
) -> pd.DataFrame:
    dates = pd.date_range(start, periods=months, freq="ME")
    if values is None:
        base = np.arange(months, dtype=float) * slope
        values = 100.0 + base + 2.0 * np.sin(np.arange(months) / 4.0)
    available = dates + pd.Timedelta(days=available_offset_days)
    return pd.DataFrame({"date": dates, "value": values, "available_date": available})


def _odds_raw(months: int = 60) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(11)
    return {
        "pb_median": _monthly_frame(months, values=2.5 + np.linspace(0, 1.0, months) + rng.normal(0, 0.02, months)),
        "broken_net": _monthly_frame(months, values=5 + 3 * np.sin(np.arange(months) / 5.0)),
        "turnover": _monthly_frame(months, values=1.0 + 0.3 * np.cos(np.arange(months) / 4.0)),
        "fund_issuance": _monthly_frame(months, values=200 + 50 * np.sin(np.arange(months) / 6.0)),
        "margin_yoy": _monthly_frame(months, values=10 + 5 * np.sin(np.arange(months) / 5.0)),
        "guarantee_ratio": _monthly_frame(months, values=240 + 20 * np.sin(np.arange(months) / 7.0)),
    }


def _daily_frame(
    days: int = 420,
    start: str = "2024-01-02",
    *,
    trend: float = 0.001,
    seed: int = 21,
) -> pd.DataFrame:
    dates = pd.bdate_range(start, periods=days)
    rng = np.random.default_rng(seed)
    returns = trend + rng.normal(0, 0.005, days)
    values = 1000.0 * np.cumprod(1.0 + returns)
    return pd.DataFrame({"date": dates, "value": values, "available_date": dates})


# ---------------------------------------------------------------------------
# PIT 无前视
# ---------------------------------------------------------------------------


def test_odds_score_is_point_in_time_with_respect_to_future_observations() -> None:
    policy = _policy()
    raw = _odds_raw()
    as_of = pd.Timestamp("2024-06-30")
    first = build_odds_score(raw, as_of, policy)

    # 追加 as_of 之后的极端未来值，以及一条观测日<=as_of 但 available_date>as_of 的记录
    future = {}
    for key, frame in raw.items():
        extra = _monthly_frame(
            18,
            start="2024-07-31",
            values=np.full(18, 9999.0),
            available_offset_days=0,
        )
        late_release = pd.DataFrame(
            {
                "date": [pd.Timestamp("2024-06-30")],
                "value": [1e6],
                "available_date": [pd.Timestamp("2024-07-05")],
            }
        )
        future[key] = pd.concat([frame, late_release, extra], ignore_index=True)
    second = build_odds_score(future, as_of, policy)

    assert second["score"] == pytest.approx(first["score"])
    assert second["coverage"] == first["coverage"]
    for row_a, row_b in zip(first["indicators"], second["indicators"], strict=True):
        assert row_b["score"] == pytest.approx(row_a["score"]) if row_a["score"] is not None else row_b["score"] is None
        assert row_b["value"] == pytest.approx(row_a["value"])
        assert row_b["data_date"] == row_a["data_date"]


def test_expanding_percentile_does_not_use_future_values() -> None:
    policy = _policy()
    raw = _odds_raw()
    as_of = pd.Timestamp("2024-03-31")
    base = build_odds_score(raw, as_of, policy)
    mutated = {key: frame.copy() for key, frame in raw.items()}
    # 只修改 as_of 之后的观测（保持历史长度），当前读数与分数不得变化
    for frame in mutated.values():
        frame.loc[frame["date"] > as_of, "value"] = -9999.0
    after = build_odds_score(mutated, as_of, policy)
    assert after["score"] == pytest.approx(base["score"])
    assert [r["score"] for r in after["indicators"]] == pytest.approx([r["score"] for r in base["indicators"]])


def test_erp_score_is_point_in_time() -> None:
    policy = _policy()
    pe = _monthly_frame(60, values=12 + 3 * np.sin(np.arange(60) / 6.0))
    y10 = _monthly_frame(60, values=3 + 0.2 * np.cos(np.arange(60) / 5.0))
    as_of = pd.Timestamp("2024-06-30")
    base = build_erp_score(pe, y10, as_of, policy)
    pe_future = pd.concat(
        [pe, _monthly_frame(12, start="2024-07-31", values=np.full(12, 1.0))], ignore_index=True
    )
    y10_future = pd.concat(
        [y10, _monthly_frame(12, start="2024-07-31", values=np.full(12, 99.0))], ignore_index=True
    )
    after = build_erp_score(pe_future, y10_future, as_of, policy)
    assert after["score"] == pytest.approx(base["score"])
    assert after["value"] == pytest.approx(base["value"])


# ---------------------------------------------------------------------------
# 缺数据不插补、不归一化；覆盖率与置信度
# ---------------------------------------------------------------------------


def test_missing_indicator_is_not_imputed_or_renormalized() -> None:
    policy = _policy()
    raw = _odds_raw()
    raw.pop("pb_median")
    out = build_odds_score(raw, "2024-12-31", policy)

    rows = {row["key"]: row for row in out["indicators"]}
    assert rows["pb_median"]["status"] == "missing"
    assert rows["pb_median"]["value"] is None
    assert rows["pb_median"]["score"] is None
    assert rows["pb_median"]["reason"]

    assert out["available_count"] == 5
    assert out["total_count"] == 6
    assert out["coverage"] == pytest.approx(5 / 6, abs=1e-4)
    # 不归一化：分母仍是全部 6 项权重，而不是 5 项
    ok_scores = [row["score"] for row in out["indicators"] if row["score"] is not None]
    assert len(ok_scores) == 5
    expected = sum(ok_scores) / 6.0
    assert out["score"] == pytest.approx(expected, abs=1e-9)
    assert out["score"] != pytest.approx(sum(ok_scores) / 5.0, abs=1e-6)
    assert "未插补" in " ".join(out["reasons"])


def test_sparse_history_is_not_carried_across_long_gaps() -> None:
    policy = _policy()
    policy["odds"]["min_months"] = 2
    raw = _odds_raw()
    raw["turnover"] = pd.DataFrame(
        {
            "date": [pd.Timestamp("2020-01-31"), pd.Timestamp("2023-01-31")],
            "value": [1.2, 2.0],
            "available_date": [pd.Timestamp("2020-01-31"), pd.Timestamp("2023-01-31")],
        }
    )
    during_gap = build_odds_score(raw, "2020-06-30", policy)
    row = {r["key"]: r for r in during_gap["indicators"]}["turnover"]
    assert row["status"] == "missing"
    assert row["value"] is None
    assert "超龄" in row["reason"]

    at_new_obs = build_odds_score(raw, "2023-02-28", policy)
    row2 = {r["key"]: r for r in at_new_obs["indicators"]}["turnover"]
    assert row2["value"] == pytest.approx(2.0)


def test_coverage_and_confidence_degrade_with_missing_indicators() -> None:
    policy = _policy()
    full = build_odds_score(_odds_raw(), "2024-12-31", policy)
    assert full["coverage"] == pytest.approx(1.0)
    assert full["confidence"]["tier"] == "高"

    raw = _odds_raw()
    for key in ("pb_median", "turnover", "fund_issuance"):
        raw.pop(key)
    half = build_odds_score(raw, "2024-12-31", policy)
    assert half["coverage"] == pytest.approx(0.5, abs=1e-4)
    assert half["confidence"]["tier"] == "中"

    empty = build_odds_score({}, "2024-12-31", policy)
    assert empty["score"] is None
    assert empty["coverage"] == 0.0
    assert empty["confidence"]["tier"] == "低"


def test_data_age_is_reported_for_each_odds_indicator() -> None:
    policy = _policy()
    raw = _odds_raw()
    as_of = pd.Timestamp("2024-12-31")
    raw["broken_net"] = _monthly_frame(60, values=np.linspace(1, 9, 60), available_offset_days=0)
    raw["broken_net"].loc[raw["broken_net"].index[-1], "available_date"] = as_of - pd.Timedelta(days=5)
    out = build_odds_score(raw, as_of, policy)
    row = {r["key"]: r for r in out["indicators"]}["broken_net"]
    # broken_net 策略滞后 1 天：可用日 = 2024-12-27，距 as_of 4 天
    assert row["age_days"] == 4
    assert row["data_date"] == "2024-12-31"
    assert row["available_date"] == "2024-12-27"


# ---------------------------------------------------------------------------
# 0/80 边界与三级回撤护栏
# ---------------------------------------------------------------------------


def test_budget_boundaries_zero_and_eighty_percent() -> None:
    policy = _policy()
    zero = evaluate_budget(0.0, 0.0, policy)
    assert zero["target"] == 0.0
    assert zero["guardrail"]["level"] == 0

    top = evaluate_budget(1.0, 0.0, policy)
    assert top["target"] == pytest.approx(0.8)
    assert top["guardrail"]["level"] == 0

    clamped = evaluate_budget(1.5, 0.0, policy)
    assert clamped["target"] == pytest.approx(0.8)

    missing_dd = evaluate_budget(1.0, None, policy)
    # 没有组合回撤不能替代为 0 清仓：护栏 unavailable，只限制新增买入
    assert missing_dd["target"] == pytest.approx(0.8)
    assert missing_dd["guardrail"]["status"] == "unavailable"
    assert missing_dd["remaining_drawdown_budget"] is None


def test_three_level_drawdown_guardrails() -> None:
    policy = _policy()
    assert evaluate_guardrail(0.119, policy)["level"] == 0
    assert evaluate_guardrail(0.12, policy)["level"] == 1
    assert evaluate_guardrail(0.12, policy)["cap"] == pytest.approx(0.30)
    assert evaluate_guardrail(0.179, policy)["level"] == 1
    assert evaluate_guardrail(0.18, policy)["level"] == 2
    assert evaluate_guardrail(0.18, policy)["cap"] == pytest.approx(0.05)
    assert evaluate_guardrail(0.199, policy)["level"] == 2
    assert evaluate_guardrail(0.20, policy)["level"] == 3
    assert evaluate_guardrail(0.20, policy)["cap"] == 0.0

    # 满风险分数下，三级阈值分别把目标压到对应上限，20% 硬约束归零
    assert evaluate_budget(1.0, 0.119, policy)["target"] > 0.30
    assert evaluate_budget(1.0, 0.12, policy)["target"] == pytest.approx(0.30)
    assert evaluate_budget(1.0, 0.18, policy)["target"] == pytest.approx(0.05)
    hard = evaluate_budget(1.0, 0.20, policy)
    assert hard["target"] == 0.0
    assert "guardrail" in hard["binding_constraints"]


# ---------------------------------------------------------------------------
# 滞回/再入场
# ---------------------------------------------------------------------------


def test_reentry_caps_monthly_increase_when_all_conditions_met() -> None:
    policy = _policy()
    res = apply_reentry(0.60, 0.30, drawdown=0.05, risk_score=0.70, policy=policy)
    assert res["applicable"] is True
    assert res["applied"] is True
    assert res["status"] == "reentry"
    assert res["target"] == pytest.approx(0.40)  # 每月最多 +10pp
    assert all(item["passed"] for item in res["conditions"].values())


def test_reentry_hysteresis_holds_when_conditions_fail_or_gap_too_small() -> None:
    policy = _policy()
    # 回撤达到 10%：不满足“低于 10%”
    dd_block = apply_reentry(0.60, 0.30, drawdown=0.10, risk_score=0.70, policy=policy)
    assert dd_block["status"] == "hysteresis_hold"
    assert dd_block["target"] == pytest.approx(0.30)

    # 风险分数等于 0.5：不满足“高于 0.5”
    risk_block = apply_reentry(0.60, 0.30, drawdown=0.05, risk_score=0.50, policy=policy)
    assert risk_block["status"] == "hysteresis_hold"
    assert risk_block["target"] == pytest.approx(0.30)

    # 目标高出当前不足 5pp：不追小差
    gap_block = apply_reentry(0.54, 0.50, drawdown=0.05, risk_score=0.70, policy=policy)
    assert gap_block["status"] == "hysteresis_hold"
    assert gap_block["target"] == pytest.approx(0.50)
    assert gap_block["conditions"]["gap_at_least_min"]["passed"] is False


def test_decrease_is_immediate_and_missing_current_is_not_applicable() -> None:
    policy = _policy()
    dec = apply_reentry(0.20, 0.40, drawdown=0.05, risk_score=0.70, policy=policy)
    assert dec["status"] == "decrease"
    assert dec["target"] == pytest.approx(0.20)
    assert dec["applied"] is False

    na = apply_reentry(0.45, None, drawdown=0.05, risk_score=0.70, policy=policy)
    assert na["applicable"] is False
    assert na["target"] == pytest.approx(0.45)


# ---------------------------------------------------------------------------
# 组合权重与服务/CLI 集成
# ---------------------------------------------------------------------------


def test_signal_weights_are_thirty_twenty_twentyfive_twentyfive() -> None:
    policy = _policy()
    weights = policy["signal_weights"]
    assert weights == {"odds": 0.3, "erp": 0.2, "trend": 0.25, "risk_state": 0.25}
    signals = {
        "odds": {"score": 1.0, "coverage": 1.0, "freshness": 1.0},
        "erp": {"score": 0.0, "coverage": 1.0, "freshness": 1.0},
        "trend": {"score": 0.0, "coverage": 1.0, "freshness": 1.0},
        "risk_state": {"score": 0.0, "coverage": 1.0, "freshness": 1.0},
    }
    combined = combine_risk_score(signals, policy)
    assert combined["score"] == pytest.approx(0.30)
    assert combined["coverage"] == pytest.approx(1.0)


def _seed_decision_store(tmp_path, *, index_crash: bool = False):
    from compass.storage.repositories import Store

    store = Store(tmp_path / "decision.db")
    store.init()
    rng = np.random.default_rng(7)
    months = pd.date_range("2021-01-31", periods=60, freq="ME")
    daily = pd.bdate_range("2021-01-04", "2025-12-31")
    values = {
        "turnover": 1.0 + 0.3 * np.cos(np.arange(60) / 4.0),
        "fund_issuance": 200 + 50 * np.sin(np.arange(60) / 6.0),
    }
    for field, seq in values.items():
        dataset = {"turnover": "market_monthly", "fund_issuance": "fund_issuance"}[field]
        col = {"turnover": "turnover_mcap", "fund_issuance": "shares_equity"}[field]
        release = months + pd.Timedelta(days=35 if field == "turnover" else 1)
        frame = pd.DataFrame({"date": months, col: seq, "release_date": release})
        store.market.upsert_series(dataset, "", frame, [col], name=field)

    store.market.upsert_series(
        "lg_valuation",
        "all_a",
        pd.DataFrame(
            {
                "date": daily,
                "broken_net_ratio": (5 + 3 * np.sin(np.arange(len(daily)) / 100.0)) / 100.0,
            }
        ),
        ["broken_net_ratio"],
        name="破净率",
    )
    store.market.upsert_series(
        "margin",
        "",
        pd.DataFrame(
            {"date": daily, "avg_guarantee_ratio": 240 + 20 * np.sin(np.arange(len(daily)) / 130.0)}
        ),
        ["avg_guarantee_ratio"],
        name="维持担保比例",
    )
    close = 1000.0 * np.cumprod(1.0 + 0.0004 + rng.normal(0, 0.004, len(daily)))
    if index_crash:
        # 制造 >=25% 的市场指数回撤，用于验证不直接触发组合回撤硬清仓
        close[-1] = close[-2] * 0.72
    store.market.upsert_series(
        "cs_index_long", "000985", pd.DataFrame({"date": daily, "close": close}), ["close"], name="中证全指"
    )
    store.market.upsert_series(
        "cs_index_long", "000300", pd.DataFrame({"date": daily, "close": close, "pe": 12.0 + 2 * np.sin(np.arange(len(daily)) / 90.0)}), ["close", "pe"], name="沪深300"
    )
    store.market.upsert_series(
        "treasury_long", "", pd.DataFrame({"date": daily, "cn10y": 2.5 + 0.3 * np.cos(np.arange(len(daily)) / 70.0)}), ["cn10y"], name="10Y"
    )
    margin_daily = pd.bdate_range("2021-01-04", "2025-12-31")
    store.market.upsert_series(
        "margin",
        "",
        pd.DataFrame({"date": margin_daily, "margin_balance": 15000 * np.cumprod(1 + rng.normal(0.0002, 0.002, len(daily)))}),
        ["margin_balance"],
        name="两融余额",
    )
    return store


def test_service_snapshot_and_cli_json(tmp_path, capsys) -> None:
    from compass.cli import main
    from compass.services.decision import build_decision_snapshot

    store = _seed_decision_store(tmp_path)
    snapshot = build_decision_snapshot(store, as_of="2025-12-31")
    assert snapshot["schema"] == "decision_snapshot.v1"
    assert snapshot["as_of"] == "2025-12-31"
    assert 0.0 <= snapshot["equity_target"] <= 0.8
    assert set(snapshot["signals"]) == {"odds", "erp", "trend", "risk_state"}
    assert snapshot["signals"]["odds"]["coverage"] == pytest.approx(5 / 6, abs=1e-4)  # pb_median 缺失
    assert snapshot["signals"]["odds"]["available_count"] == 5
    assert snapshot["scope"]["layer"] == "core_equity"
    assert "红利" in snapshot["scope"]["excludes"]
    # 无组合净值/持仓历史：护栏 unavailable，不能用市场指数回撤清仓
    assert snapshot["drawdown"] is None
    assert snapshot["portfolio_drawdown"] is None
    assert snapshot["guardrail"]["status"] == "unavailable"
    assert snapshot["guardrail"]["name"] == "guardrail unavailable"
    assert "core_allocations" in snapshot and "orders" in snapshot
    assert snapshot["core_allocations"]["buckets"]["defensive"]["target_weight"] + sum(
        snapshot["core_allocations"]["buckets"][key]["target_weight"]
        for key in ("a_share_broad", "overseas_broad", "gold_commodity")
    ) == pytest.approx(1.0)
    assert snapshot["orders"] == []  # 无现金、无持仓、无价格时不生成订单
    assert snapshot["drawdown_source"] == "unavailable"
    assert snapshot["market_drawdown"] is not None
    assert snapshot["equity_target"] > 0.0
    assert "data_ages" in snapshot and "odds_indicators" in snapshot["data_ages"]
    assert isinstance(snapshot["reasons"], list) and snapshot["reasons"]
    # 必须是无 NaN 的严格 JSON
    json.dumps(snapshot, ensure_ascii=False, allow_nan=False)

    main(["--db", str(store.path), "decide", "--json", "--as-of", "2025-12-31"])
    payload = json.loads(capsys.readouterr().out)
    assert payload["equity_target"] == snapshot["equity_target"]
    assert payload["signals"]["odds"]["coverage"] == snapshot["signals"]["odds"]["coverage"]
    assert payload["as_of"] == "2025-12-31"


def test_decision_cli_does_not_create_missing_db(tmp_path, capsys) -> None:
    from compass.cli import main

    missing = tmp_path / "absent.db"
    with pytest.raises(SystemExit) as info:
        main(["--db", str(missing), "decide", "--json"])
    assert "不存在" in str(info.value)
    assert not missing.exists()


def test_trend_and_risk_state_directions() -> None:
    policy = _policy()
    policy["risk_state"]["drawdown_min_periods"] = 20
    policy["risk_state"]["vol_min_periods"] = 20
    up = _daily_frame(420, trend=0.002)
    down = _daily_frame(420, trend=-0.002)
    trend_up = build_trend_score(up, up["date"].iloc[-1], policy)
    trend_down = build_trend_score(down, down["date"].iloc[-1], policy)
    assert trend_up["score"] > trend_down["score"]
    risk_up = build_risk_state_score(up, up["date"].iloc[-1], policy)
    risk_down = build_risk_state_score(down, down["date"].iloc[-1], policy)
    assert risk_up["market_drawdown"] < risk_down["market_drawdown"]
    assert risk_up["market_drawdown_score"] > risk_down["market_drawdown_score"]


# ---------------------------------------------------------------------------
# 组合回撤护栏：不用指数回撤替代；unavailable 降级；逐步降与 20% 硬约束
# ---------------------------------------------------------------------------


def _nav_series(latest_nav: float) -> list[dict]:
    return [
        {"date": "2025-01-02", "nav": 1.0},
        {"date": "2025-09-30", "nav": 1.05},
        {"date": "2025-12-31", "nav": latest_nav},
    ]


def test_policy_guardrail_is_portfolio_drawdown_not_market_drawdown(tmp_path) -> None:
    from compass.services.decision import build_decision_snapshot

    store = _seed_decision_store(tmp_path, index_crash=True)
    snap = build_decision_snapshot(
        store,
        as_of="2025-12-31",
        portfolio_nav=_nav_series(0.95),  # 组合回撤约 9.5% < 12%，但市场指数回撤 >=25%
    )
    assert snap["market_drawdown"] >= 0.25
    assert snap["portfolio_drawdown"] == pytest.approx(1 - 0.95 / 1.05, abs=1e-3)
    assert snap["portfolio_drawdown"] < 0.12
    assert snap["guardrail"]["status"] == "ok"
    assert snap["guardrail"]["level"] == 0
    assert snap["guardrail"]["active"] is False
    assert snap["equity_target"] > 0.0
    assert "仅作为风险状态信号" in " ".join(snap["reasons"])


def test_portfolio_drawdown_twenty_percent_hard_constraint_default_zero(tmp_path) -> None:
    from compass.services.decision import build_decision_snapshot

    store = _seed_decision_store(tmp_path)
    snap = build_decision_snapshot(
        store,
        as_of="2025-12-31",
        current_equity=0.30,
        portfolio_nav=_nav_series(0.80),
    )
    assert snap["portfolio_drawdown"] == pytest.approx(1 - 0.80 / 1.05, abs=1e-3)
    assert snap["portfolio_drawdown"] >= 0.20
    assert snap["guardrail"]["status"] == "triggered"
    assert snap["guardrail"]["level"] == 3
    assert snap["guardrail"]["hard_constraint_triggered"] is True
    assert snap["guardrail"]["forced_zero"] is True
    assert snap["guardrail"]["executed_action"] == "hard_zero"
    assert snap["equity_target"] == 0.0
    assert snap["guardrail_control"]["new_buys_allowed"] is False


def test_portfolio_drawdown_twenty_percent_can_use_gradual_mode(tmp_path) -> None:
    from compass.services.decision import build_decision_snapshot

    policy = _policy()
    policy["budget"]["hard_constraint_mode"] = "gradual"
    store = _seed_decision_store(tmp_path)
    snap = build_decision_snapshot(
        store,
        as_of="2025-12-31",
        current_equity=0.30,
        policy=policy,
        portfolio_nav=_nav_series(0.80),
    )
    assert snap["guardrail"]["level"] == 3
    assert snap["guardrail"]["hard_constraint_triggered"] is True
    assert snap["guardrail"]["forced_zero"] is True
    assert snap["guardrail"]["executed_action"] == "stop_new_buys_and_gradual_reduce"
    assert snap["equity_target"] == 0.0  # 20% 硬约束：目标必须封顶 0
    assert snap["execution_target"] == pytest.approx(0.20)  # gradual 只影响执行步长
    assert snap["guardrail_control"]["new_buys_allowed"] is False
    assert "20% 硬约束" in snap["guardrail"]["control_reason"]


def test_no_portfolio_data_degrades_to_guardrail_unavailable_and_blocks_new_buys(tmp_path) -> None:
    from compass.services.decision import build_decision_snapshot

    store = _seed_decision_store(tmp_path, index_crash=True)
    # 市场暴跌且无组合数据：不能把市场回撤当作组合回撤清仓
    snap = build_decision_snapshot(store, as_of="2025-12-31", current_equity=0.10)
    assert snap["market_drawdown"] >= 0.25
    assert snap["portfolio_drawdown"] is None
    assert snap["drawdown"] is None
    assert snap["drawdown_source"] == "unavailable"
    assert snap["guardrail"]["status"] == "unavailable"
    assert snap["guardrail"]["name"] == "guardrail unavailable"
    assert snap["guardrail"]["executed_action"] == "restrict_new_buys"
    assert snap["guardrail"]["new_buys_allowed"] is False
    # 仅限制新增买入：目标不得高于当前仓位，但也不因市场回撤被清零
    assert snap["equity_target"] == pytest.approx(0.10)
    assert snap["equity_target"] > 0.0
    assert snap["reentry"]["status"] == "blocked_guardrail_unavailable"

    # 未提供当前仓位时输出 unavailable，不清零、也不加再入场约束
    snap_unknown = build_decision_snapshot(store, as_of="2025-12-31")
    assert snap_unknown["guardrail"]["status"] == "unavailable"
    assert snap_unknown["equity_target"] > 0.0


def test_guardrail_levels_stop_new_buys_and_reduce_gradually() -> None:
    policy = _policy()
    guard1 = evaluate_guardrail(0.13, policy)
    assert guard1["status"] == "triggered" and guard1["level"] == 1
    # 当前 50%，护栏上限 30%：目标封顶 30%，执行按每月最多降 10pp → 本月执行 40%，不清零
    reduce1 = apply_guardrail_control(0.30, 0.50, guard1, policy)
    assert reduce1["action"] == "stop_new_buys_and_gradual_reduce"
    assert reduce1["target"] == pytest.approx(0.30)
    assert reduce1["execution_target"] == pytest.approx(0.40)
    assert reduce1["new_buys_allowed"] is False
    assert reduce1["forced_zero"] is False
    # 当前 20% 低于上限 30%：目标 30%，执行维持当前 20%，不被迫加仓
    hold1 = apply_guardrail_control(0.30, 0.20, guard1, policy)
    assert hold1["action"] == "stop_new_buys"
    assert hold1["target"] == pytest.approx(0.30)
    assert hold1["execution_target"] == pytest.approx(0.20)

    guard2 = evaluate_guardrail(0.19, policy)
    assert guard2["status"] == "triggered" and guard2["level"] == 2
    reduce2 = apply_guardrail_control(0.05, 0.50, guard2, policy)
    assert reduce2["action"] == "stop_new_buys_and_gradual_reduce"
    assert reduce2["target"] == pytest.approx(0.05)
    assert reduce2["execution_target"] == pytest.approx(0.40)


def test_flow_adjusted_drawdown_ignores_external_cash_flows_when_nav_given() -> None:
    nav = pd.Series(
        [1.0, 1.1, 1.05],
        index=pd.to_datetime(["2025-01-02", "2025-02-03", "2025-03-03"]),
    )
    result = flow_adjusted_drawdown(nav, "2025-03-03", source="test")
    assert result["status"] == "ok"
    assert result["drawdown"] == pytest.approx(1 - 1.05 / 1.1, abs=1e-3)
    assert result["peak_date"] == "2025-02-03"
    too_short = flow_adjusted_drawdown(pd.Series([1.0], index=pd.to_datetime(["2025-01-02"])))
    assert too_short["status"] == "unavailable"


def test_guardrail_only_accepts_explicit_nav_and_no_ok_zero_without_nav(tmp_path) -> None:
    from compass.services.decision import build_decision_snapshot

    store = _seed_decision_store(tmp_path)
    _add_transaction(store, tx_id="t1", date="2025-01-02", side="buy", code="510300", shares=100, price=10.0)
    _add_transaction(store, tx_id="t2", date="2025-01-02", side="buy", code="518880", shares=100, price=5.0, bucket="gold")
    store.portfolio.set_cash(5000.0)
    price_history = {
        "510300": pd.DataFrame(
            {"date": pd.to_datetime(["2025-01-02", "2025-06-30", "2025-12-31"]), "close": [10.0, 10.5, 9.5]}
        ),
        "518880": pd.DataFrame(
            {"date": pd.to_datetime(["2025-01-02", "2025-06-30", "2025-12-31"]), "close": [5.0, 5.2, 4.8]}
        ),
    }
    snap = build_decision_snapshot(
        store,
        as_of="2025-12-31",
        price_history=price_history,
        opening_cash=7600.0,
    )
    # 无显式 portfolio_nav：即使账本+价格齐全，也不能推出 ok/0 回撤
    assert snap["portfolio"]["status"] == "unavailable"
    assert snap["portfolio_drawdown"] is None
    assert snap["drawdown"] is None
    assert snap["drawdown_source"] == "unavailable"
    assert snap["guardrail"]["status"] == "unavailable"
    assert "未提供显式 portfolio_nav" in snap["portfolio"]["reason"]


def test_service_does_not_use_ledger_reconstruction_as_guardrail(tmp_path) -> None:
    from compass.services.decision import build_decision_snapshot

    store = _seed_decision_store(tmp_path)
    _add_transaction(store, tx_id="tx1", date="2025-01-02", side="buy", code="510300", shares=100, price=10.0)
    store.portfolio.set_cash(1000.0)
    price_history = {
        "510300": pd.DataFrame(
            {
                "date": pd.to_datetime(["2025-01-02", "2025-06-30", "2025-12-31"]),
                "close": [10.0, 10.5, 9.5],
            }
        )
    }
    snap = build_decision_snapshot(
        store,
        as_of="2025-12-31",
        price_history=price_history,
        opening_cash=11000.0,
    )
    assert snap["portfolio_drawdown"] is None
    assert snap["drawdown_source"] == "unavailable"
    assert snap["guardrail"]["status"] == "unavailable"
    assert snap["guardrail"]["level"] == 0


# ---------------------------------------------------------------------------
# 核心配置与调仓单
# ---------------------------------------------------------------------------


def _core_holding(code: str, shares: float, price: float, bucket: str = "broad", name: str = "") -> dict:
    return {
        "code": code,
        "market": "sh",
        "name": name or code,
        "shares": shares,
        "price": price,
        "value": shares * price,
        "bucket": bucket,
        "ref": "",
    }


def test_zero_equity_produces_no_buys_and_defensive_takes_residual() -> None:
    policy = _policy()
    alloc = allocate_core_weights(0.0, policy)
    assert alloc["buckets"]["a_share_broad"]["target_weight"] == 0.0
    assert alloc["buckets"]["overseas_broad"]["target_weight"] == 0.0
    assert alloc["buckets"]["gold_commodity"]["target_weight"] == 0.0
    assert alloc["buckets"]["defensive"]["target_weight"] == pytest.approx(1.0)
    assert all(etf["target_weight"] == 0.0 for etf in alloc["etfs"])

    result = build_core_rebalance(
        0.0,
        policy,
        "2025-12-31",
        holdings=[],
        cash=100000.0,
        prices={"510300": 4.0, "563360": 1.2, "510500": 6.0, "512100": 2.5},
    )
    assert result["orders"] == []
    assert result["core_allocations"]["buckets"]["defensive"]["target_amount"] == pytest.approx(100000.0)

    # 有核心持仓时 0% 权益只允许卖出，不允许任何买入
    with_holdings = build_core_rebalance(
        0.0,
        policy,
        "2025-12-31",
        holdings=[_core_holding("510300", 1000, 4.0)],
        cash=0.0,
        prices={"510300": 4.0},
    )
    assert all(order["side"] == "sell" for order in with_holdings["orders"])
    assert not any(order["side"] == "buy" for order in with_holdings["orders"])


def test_non_core_holdings_never_receive_orders() -> None:
    policy = _policy()
    result = build_core_rebalance(
        0.4,
        policy,
        "2025-12-31",
        holdings=[
            _core_holding("512890", 1000, 1.0, bucket="dividend", name="红利低波ETF"),
            _core_holding("512690", 500, 2.0, bucket="value", name="酒ETF"),
        ],
        cash=50000.0,
        prices={"510300": 4.0, "563360": 1.2, "510500": 6.0, "512100": 2.5},
    )
    core_codes = {etf["code"] for etf in allocate_core_weights(0.4, policy)["etfs"]}
    assert all(order["code"] in core_codes for order in result["orders"])
    assert result["orders"]
    assert {item["code"] for item in result["core_allocations"]["non_core_holdings"]} == {"512890", "512690"}
    assert result["core_allocations"]["non_core_value"] == pytest.approx(2000.0)


def test_same_index_substitute_is_not_forced_to_switch() -> None:
    policy = _policy()
    # 目标权益 40%，总资产 100000；沪深300 目标 10% = 10000，由非清单 510310 等额满足
    result = build_core_rebalance(
        0.4,
        policy,
        "2025-12-31",
        holdings=[_core_holding("510310", 10000, 1.0, name="沪深300ETF易方达")],
        cash=90000.0,
        prices={
            "510300": 4.0,
            "563360": 1.2,
            "510500": 6.0,
            "512100": 2.5,
        },
    )
    codes = {order["code"] for order in result["orders"]}
    assert "510300" not in codes
    assert "510310" not in codes
    assert any(item["code"] == "510310" and item["matched_core_code"] == "510300" for item in result["core_allocations"]["substitutes"])
    assert result["core_allocations"]["etfs"][0]["substitute_value"] == pytest.approx(10000.0)
    assert result["core_allocations"]["etfs"][0]["exposure_delta_amount"] == pytest.approx(0.0)
    # 其他核心 ETF 仍按目标补齐
    assert any(order["code"] == "510500" and order["side"] == "buy" for order in result["orders"])


def test_orders_sell_first_then_buy_and_cash_never_negative() -> None:
    policy = _policy()
    result = build_core_rebalance(
        0.8,
        policy,
        "2025-12-31",
        holdings=[_core_holding("510300", 10000, 1.0)],
        cash=0.0,
        prices={"510300": 1.0, "563360": 1.2, "510500": 6.0, "512100": 2.5},
    )
    orders = result["orders"]
    sides = [order["side"] for order in orders]
    assert "sell" in sides and "buy" in sides
    first_buy = sides.index("buy")
    assert all(side == "sell" for side in sides[:first_buy])
    assert all(side == "buy" for side in sides[first_buy:])
    assert result["rebalance"]["cash_never_negative"] is True
    assert result["rebalance"]["cash_after"] >= 0
    assert result["rebalance"]["cash_before"] == 0.0
    # 买入总额（含费用）不超过卖出净回款
    sell_proceeds = sum(order["cash_flow"] for order in orders if order["side"] == "sell")
    buy_outflow = sum(-order["cash_flow"] for order in orders if order["side"] == "buy")
    assert buy_outflow <= sell_proceeds + 1e-6

    # 现金约束：可投资金有限时，买入确实成交但受现金（含费用）限制且现金不为负
    constrained_policy = _policy()
    constrained_policy["rebalance"]["min_trade_amount"] = 100.0
    constrained = build_core_rebalance(
        0.5,
        constrained_policy,
        "2025-12-31",
        holdings=[_core_holding("512890", 1000, 1.0, bucket="dividend")],
        cash=800.0,
        prices={"510300": 1.0, "563360": 1.0, "510500": 1.0, "512100": 1.0},
    )
    buys = [order for order in constrained["orders"] if order["side"] == "buy"]
    assert buys, "现金约束场景必须实际有成交，不能是 0 成交的空测试"
    assert constrained["rebalance"]["cash_never_negative"] is True
    assert constrained["rebalance"]["cash_after"] >= 0
    assert constrained["rebalance"]["cash_after"] < constrained["rebalance"]["cash_before"]
    used = sum(order["notional"] + order["fee"] for order in buys)
    assert used <= 800.0 + 1e-6
    assert constrained["rebalance"]["cash_after"] == pytest.approx(800.0 - used, abs=0.011)
    assert sum(order["cash_flow"] for order in constrained["orders"]) == pytest.approx(
        constrained["rebalance"]["cash_after"] - constrained["rebalance"]["cash_before"], abs=0.011
    )


def test_orders_round_to_100_shares_and_charge_fees_and_min_trade_amount() -> None:
    policy = _policy()
    policy["rebalance"]["min_fee"] = 1.0
    result = build_core_rebalance(
        0.4,
        policy,
        "2025-12-31",
        holdings=[],
        cash=50000.0,
        prices={"510300": 3.45, "563360": 1.23, "510500": 6.07, "512100": 2.21},
    )
    assert result["orders"]
    for order in result["orders"]:
        assert order["shares"] > 0
        assert order["shares"] % 100 == 0
        expected_fee = max(order["notional"] * policy["rebalance"]["fee_rate"], policy["rebalance"]["min_fee"])
        assert order["fee"] == pytest.approx(round(expected_fee, 2), abs=0.011)
        assert order["notional"] == pytest.approx(round(order["shares"] * order["price"], 2), abs=0.02)
        assert order["trade_date"] == result["rebalance"]["trade_date"]
        assert order["settlement"] == "T+1"
    assert result["rebalance"]["total_fees"] == pytest.approx(
        sum(order["fee"] for order in result["orders"]), abs=0.02
    )
    # 费用展示与现金扣减精度一致：逐笔 cash_flow 求和 = cash_after - cash_before
    assert sum(order["cash_flow"] for order in result["orders"]) == pytest.approx(
        result["rebalance"]["cash_after"] - result["rebalance"]["cash_before"], abs=0.011
    )

    # 目标金额低于最小交易额：不生成订单并记录原因
    small = build_core_rebalance(
        0.4,
        _policy(),
        "2025-12-31",
        holdings=[],
        cash=1000.0,
        prices={"510300": 1.0, "563360": 1.0, "510500": 1.0, "512100": 1.0},
    )
    assert small["orders"] == []
    assert any("最小交易额" in item["reason"] for item in small["rebalance"]["skipped"])


def test_overseas_and_gold_default_zero_with_caps_and_defensive_residual() -> None:
    policy = _policy()
    alloc = allocate_core_weights(0.5, policy)
    assert alloc["buckets"]["overseas_broad"]["target_weight"] == 0.0
    assert alloc["buckets"]["gold_commodity"]["target_weight"] == 0.0
    assert alloc["buckets"]["a_share_broad"]["target_weight"] == pytest.approx(0.5)
    assert alloc["buckets"]["defensive"]["target_weight"] == pytest.approx(0.5)
    weights = [alloc["buckets"][key]["target_weight"] for key in ("a_share_broad", "overseas_broad", "gold_commodity", "defensive")]
    assert sum(weights) == pytest.approx(1.0)

    result = build_core_rebalance(
        0.5,
        policy,
        "2025-12-31",
        holdings=[],
        cash=100000.0,
        prices={"510300": 4.0, "563360": 1.2, "510500": 6.0, "512100": 2.5, "513500": 5.0, "518880": 7.0},
    )
    assert all(order["code"] not in {"513500", "513100", "518880"} for order in result["orders"])

    # 显式开启海外 20%（上限 15%）与黄金 20%（上限 10%）
    tuned = _policy()
    tuned["core"]["overseas_broad"]["target_weight"] = 0.20
    tuned["core"]["gold_commodity"]["target_weight"] = 0.20
    alloc2 = allocate_core_weights(0.8, tuned)
    assert alloc2["buckets"]["overseas_broad"]["target_weight"] == pytest.approx(0.15)
    assert alloc2["buckets"]["overseas_broad"]["capped"] is True
    assert alloc2["buckets"]["gold_commodity"]["target_weight"] == pytest.approx(0.10)
    assert alloc2["buckets"]["a_share_broad"]["target_weight"] == pytest.approx(0.65)
    assert alloc2["buckets"]["defensive"]["target_weight"] == pytest.approx(0.10)
    assert sum(
        alloc2["buckets"][key]["target_weight"]
        for key in ("a_share_broad", "overseas_broad", "gold_commodity", "defensive")
    ) == pytest.approx(1.0)


def test_t_plus_one_and_quarterly_rebalance_window() -> None:
    policy = _policy()
    # 真实交易日历：元旦/国庆后首个交易日
    calendar = [
        "2025-09-30", "2025-10-09",
        "2025-12-31", "2026-01-05",
    ]
    inside = rebalance_window("2025-12-31", policy, trading_dates=calendar)
    assert inside["in_rebalance_window"] is True
    assert inside["nearest_anchor"] == "2025-12-31"
    assert inside["trade_date"] == "2026-01-05"
    assert inside["trade_date_source"] == "market_calendar"
    assert inside["settlement"] == "T+1"
    national_day = rebalance_window("2025-09-30", policy, trading_dates=calendar)
    assert national_day["trade_date"] == "2025-10-09"
    assert national_day["trade_date_source"] == "market_calendar"
    fallback = rebalance_window("2025-12-31", policy)
    assert fallback["trade_date"] == "2026-01-01"
    assert fallback["trade_date_source"] == "fallback_weekday"

    outside = rebalance_window("2025-11-15", policy, trading_dates=calendar)
    assert outside["in_rebalance_window"] is False
    # 窗口外只允许风险递减卖出：买入被跳过，卖出仍可执行
    result = build_core_rebalance(
        0.4,
        policy,
        "2025-11-15",
        holdings=[],
        cash=50000.0,
        prices={"510300": 4.0, "563360": 1.2, "510500": 6.0, "512100": 2.5},
        trading_dates=calendar,
    )
    assert result["orders"] == []
    assert any("不在再平衡窗口" in item["reason"] for item in result["rebalance"]["skipped"])
    sell_only = build_core_rebalance(
        0.0,
        policy,
        "2025-11-15",
        holdings=[_core_holding("510300", 1000, 4.0)],
        cash=0.0,
        prices={"510300": 4.0},
        trading_dates=calendar,
    )
    assert sell_only["orders"] and all(order["side"] == "sell" for order in sell_only["orders"])
    assert sell_only["rebalance"]["trade_date"] == "2025-12-31"
    assert sell_only["rebalance"]["trade_date_source"] == "market_calendar"


def test_service_and_cli_output_core_allocations_and_orders(tmp_path, capsys) -> None:
    from compass.cli import main
    from compass.domain.types import Quote
    from compass.services.decision import build_decision_snapshot

    store = _seed_decision_store(tmp_path)
    store.portfolio.set_cash(50000.0)
    # 提供 flow-adjusted 组合净值，使护栏可用（否则仅限制新增买入）
    store.market.upsert_series(
        "portfolio_nav",
        "",
        pd.DataFrame(
            {
                "date": pd.to_datetime(["2025-06-30", "2025-12-31"]),
                "nav": [1.0, 1.02],
            }
        ),
        ["nav"],
        name="组合净值",
    )
    store.portfolio.save_quotes(
        [
            Quote(key="sh510300", code="510300", market="sh", name="沪深300ETF华泰柏瑞", price=4.0, updated_at="2025-12-31 15:00:00"),
            Quote(key="sh563360", code="563360", market="sh", name="A500ETF华泰柏瑞", price=1.2, updated_at="2025-12-31 15:00:00"),
            Quote(key="sh510500", code="510500", market="sh", name="中证500ETF南方", price=6.0, updated_at="2025-12-31 15:00:00"),
            Quote(key="sh512100", code="512100", market="sh", name="中证1000ETF南方", price=2.5, updated_at="2025-12-31 15:00:00"),
        ]
    )
    snap = build_decision_snapshot(store, as_of="2025-12-31", opening_cash=50000.0)
    assert "core_allocations" in snap and "orders" in snap
    assert snap["core_allocations"]["buckets"]["overseas_broad"]["target_weight"] == 0.0
    assert snap["core_allocations"]["buckets"]["gold_commodity"]["target_weight"] == 0.0
    assert snap["drawdown_source"] == "observations:portfolio_nav"
    assert snap["guardrail"]["status"] == "ok"
    assert snap["cash_basis"]["source"] == "provided_opening_cash"
    assert snap["orders"]
    assert all(order["side"] == "buy" for order in snap["orders"])
    assert all(order["shares"] % 100 == 0 for order in snap["orders"])
    assert snap["rebalance"]["in_rebalance_window"] is True
    assert snap["rebalance"]["buys_allowed"] is True
    json.dumps(snap, ensure_ascii=False, allow_nan=False)

    main(["--db", str(store.path), "decide", "--json", "--as-of", "2025-12-31", "--opening-cash", "50000", "--allow-incomplete"])
    payload = json.loads(capsys.readouterr().out)
    assert payload["core_allocations"]["buckets"]["a_share_broad"]["target_weight"] == snap["core_allocations"]["buckets"]["a_share_broad"]["target_weight"]
    assert len(payload["orders"]) == len(snap["orders"])
    assert payload["orders"][0]["trade_date"] == snap["rebalance"]["trade_date"]
    assert payload["cash_basis"]["source"] == "provided_opening_cash"


# ---------------------------------------------------------------------------
# 架构审查 P0/P1/P2 回归
# ---------------------------------------------------------------------------


def _add_transaction(store, *, tx_id: str, date: str, side: str, code: str, shares: float, price: float, bucket: str = "broad") -> None:
    from compass.domain.types import Transaction

    store.portfolio.add(
        Transaction(
            id=tx_id,
            date=date,
            side=side,
            code=code,
            market="sh" if code.startswith("5") else "sz",
            name=code,
            bucket=bucket,
            shares=shares,
            price=price,
            fee=0.0,
            created_at=f"{date}T00:00:00",
        )
    )


def _add_quote(store, code: str, price: float, updated_at: str, name: str = "") -> None:
    from compass.domain.types import Quote

    market = "sh" if code.startswith("5") else "sz"
    store.portfolio.save_quotes(
        [Quote(key=f"{market}{code}", code=code, market=market, name=name or code, price=price, updated_at=updated_at)]
    )


def _add_portfolio_nav_dataset(store, values: list[tuple[str, float]]) -> None:
    store.market.upsert_series(
        "portfolio_nav",
        "",
        pd.DataFrame({"date": pd.to_datetime([d for d, _ in values]), "nav": [v for _, v in values]}),
        ["nav"],
        name="组合净值",
    )


def test_p0_1_historical_as_of_excludes_future_transactions_and_requires_opening_cash(tmp_path) -> None:
    from compass.services.decision import build_decision_snapshot

    store = _seed_decision_store(tmp_path)
    _add_portfolio_nav_dataset(store, [("2025-06-30", 1.0), ("2025-12-31", 1.0)])
    _add_transaction(store, tx_id="past", date="2025-12-01", side="buy", code="510300", shares=100, price=1.0)
    _add_transaction(store, tx_id="future", date="2026-01-15", side="buy", code="563360", shares=1000, price=1.2)
    store.portfolio.set_cash(5000.0)
    _add_quote(store, "510300", 1.0, "2025-12-31 15:00:00")
    _add_quote(store, "563360", 1.2, "2026-01-15 15:00:00")

    # 历史 as_of 无 --opening-cash：不得用当前余额反推；阻断买入并给出原因
    snap = build_decision_snapshot(store, as_of="2025-12-31")
    assert all(order["code"] != "563360" and order["side"] != "buy" for order in snap["orders"])
    assert all(item["code"] != "563360" for item in snap["core_allocations"]["non_core_holdings"])
    assert snap["rebalance"]["blocked_reason"]
    assert "opening-cash" in snap["rebalance"]["blocked_reason"]
    assert snap["cash_basis"]["source"] == "unavailable_historical_without_opening_cash"
    assert snap["cash_basis"]["reconstructable"] is False
    assert snap["current_equity"] is None

    # 显式期初现金（交易前 6300）：as_of 前买入 -100 → 现金 6200；未来买入不影响历史现金
    snap_open = build_decision_snapshot(store, as_of="2025-12-31", opening_cash=6300.0)
    assert snap_open["cash_basis"]["source"] == "provided_opening_cash"
    assert snap_open["cash_basis"]["cash"] == pytest.approx(6200.0)
    assert snap_open["current_equity_source"]["source"] == "derived_ledger"
    assert snap_open["current_equity"] == pytest.approx(100.0 / 6300.0, abs=1e-5)
    assert all(order["code"] != "563360" for order in snap_open["orders"])


def test_p0_1_unreconstructable_historical_cash_blocks_buys_but_allows_sells(tmp_path) -> None:
    from compass.services.decision import build_decision_snapshot

    store = _seed_decision_store(tmp_path)
    # 组合回撤 20% 触发硬约束目标 0：即使历史现金不可重建，风险递减卖出仍应生成
    store.market.upsert_series(
        "portfolio_nav",
        "",
        pd.DataFrame(
            {"date": pd.to_datetime(["2025-06-30", "2025-12-31"]), "nav": [1.0, 0.80]}
        ),
        ["nav"],
        name="组合净值",
    )
    _add_transaction(store, tx_id="b1", date="2025-06-02", side="buy", code="510300", shares=1000, price=10.0)
    store.portfolio.set_cash(0.0)
    _add_quote(store, "510300", 10.0, "2025-12-31 15:00:00")
    _add_quote(store, "563360", 1.2, "2025-12-31 15:00:00")

    # 未提供 opening_cash：历史现金不可重建，买入被阻断，但目标归零的卖出继续生成
    snap = build_decision_snapshot(store, as_of="2025-12-31")
    assert snap["cash_basis"]["reconstructable"] is False
    assert snap["rebalance"]["blocked_reason"]
    assert "opening-cash" in snap["rebalance"]["blocked_reason"]
    assert not any(order["side"] == "buy" for order in snap["orders"])
    assert any(order["code"] == "510300" and order["side"] == "sell" for order in snap["orders"])
    assert snap["equity_target"] == 0.0

    # 显式期初现金为 0 而首笔买入需 10000：期初+流水为负，仍阻断买入并保留卖出
    snap_bad_open = build_decision_snapshot(store, as_of="2025-12-31", opening_cash=0.0)
    assert snap_bad_open["cash_basis"]["reconstructable"] is False
    assert "负" in snap_bad_open["cash_basis"]["reason"]
    assert any(order["code"] == "510300" and order["side"] == "sell" for order in snap_bad_open["orders"])


def test_p0_2_substitute_sells_on_zero_target_and_overweight_including_outside_window() -> None:
    policy = _policy()
    # target=0，持有同指数替代 510310 一万份：必须生成卖出，不得为空
    zero = build_core_rebalance(
        0.0,
        policy,
        "2025-12-31",
        holdings=[_core_holding("510310", 10000, 1.0, name="沪深300ETF易方达")],
        cash=0.0,
        prices={"510310": 1.0},
    )
    assert [(o["code"], o["side"], o["shares"]) for o in zero["orders"]] == [("510310", "sell", 10000)]
    assert zero["orders"][0]["reason"]
    assert "非强制换仓" in zero["orders"][0]["reason"] or "风险递减" in zero["orders"][0]["reason"]

    # 窗口外风险递减：同样允许卖出替代持仓
    outside = build_core_rebalance(
        0.0,
        policy,
        "2025-11-15",
        holdings=[_core_holding("510310", 10000, 1.0)],
        cash=0.0,
        prices={"510310": 1.0},
    )
    assert [(o["code"], o["side"], o["shares"]) for o in outside["orders"]] == [("510310", "sell", 10000)]

    # 正目标但低于替代市值：卖出超出部分，不强制换成清单 ETF
    partial = build_core_rebalance(
        0.4,
        policy,
        "2025-12-31",
        holdings=[_core_holding("510310", 10000, 1.0)],
        cash=0.0,
        prices={"510310": 1.0, "510300": 1.0, "563360": 1.0, "510500": 1.0, "512100": 1.0},
    )
    sub_sells = [o for o in partial["orders"] if o["code"] == "510310" and o["side"] == "sell"]
    assert sub_sells and sub_sells[0]["shares"] == 9000  # 总资产1万，目标沪深300暴露1000，卖出9000
    assert not any(o["code"] == "510300" and o["side"] == "buy" for o in partial["orders"])


def test_p0_3_sleeve_only_is_not_used_as_portfolio_nav(tmp_path) -> None:
    from compass.services.decision import build_decision_snapshot

    store = _seed_decision_store(tmp_path)
    _add_transaction(store, tx_id="t1", date="2025-01-02", side="buy", code="510300", shares=100, price=10.0)
    _add_transaction(store, tx_id="t2", date="2025-01-02", side="buy", code="518880", shares=100, price=5.0, bucket="gold")
    store.portfolio.set_cash(5000.0)
    # 只给 broad sleeve 的价格历史，缺少黄金持仓 518880 的价格历史
    only_broad = {
        "510300": pd.DataFrame(
            {"date": pd.to_datetime(["2025-01-02", "2025-06-30", "2025-12-31"]), "close": [10.0, 10.5, 9.5]}
        )
    }
    snap = build_decision_snapshot(store, as_of="2025-12-31", price_history=only_broad)
    assert snap["portfolio"]["status"] == "unavailable"
    assert snap["portfolio_drawdown"] is None
    assert snap["drawdown"] is None
    assert snap["drawdown_source"] == "unavailable"
    assert snap["guardrail"]["status"] == "unavailable"
    assert "未提供显式 portfolio_nav" in snap["portfolio"]["reason"]


def test_p0_4_price_age_and_no_trade_price_or_avg_cost_fallback(tmp_path) -> None:
    from compass.services.decision import build_decision_snapshot

    store = _seed_decision_store(tmp_path)
    _add_transaction(store, tx_id="t1", date="2025-01-02", side="buy", code="510300", shares=100, price=10.0)
    store.portfolio.set_cash(1000.0)
    _add_quote(store, "510300", 12.0, "2025-12-20 15:00:00")  # 距 as_of 11 天 > max_age 5（自然日口径）
    _add_quote(store, "563360", 1.2, "2025-12-31 15:00:00")
    snap = build_decision_snapshot(store, as_of="2025-12-31", opening_cash=11000.0)
    assert snap["portfolio"]["status"] == "unavailable"
    assert snap["portfolio_drawdown"] is None
    assert snap["orders"] == []
    assert snap["rebalance"]["blocked_reason"]
    assert "有效价格" in snap["rebalance"]["blocked_reason"]
    assert snap["portfolio"]["price_policy"]["max_age_basis"] == "calendar_days"

    # 库内 etf_nav 历史价格优先于最新报价（同一日期 quote99 不覆盖历史 9.5）
    nav_frame = pd.DataFrame(
        {"date": pd.to_datetime(["2025-01-02", "2025-06-30", "2025-12-31"]), "nav": [10.0, 10.5, 9.5]}
    )
    store.market.upsert_series("etf_nav", "510300", nav_frame, ["nav"], name="沪深300ETF净值")
    _add_quote(store, "510300", 99.0, "2025-12-31 15:00:00")
    snap2 = build_decision_snapshot(store, as_of="2025-12-31", opening_cash=11000.0)
    # 无显式 NAV：护栏仍应为 unavailable（不得因有价格历史变成 ok/0）
    assert snap2["portfolio"]["status"] == "unavailable"
    assert snap2["portfolio_drawdown"] is None
    assert snap2["guardrail"]["status"] == "unavailable"
    assert snap2["core_allocations"]["etfs"][0]["price"] == pytest.approx(9.5)
    assert all(order["price"] != 99.0 for order in snap2["orders"])


def test_p0_4_no_price_history_never_reports_ok_zero_drawdown(tmp_path) -> None:
    from compass.services.decision import build_decision_snapshot

    store = _seed_decision_store(tmp_path)
    _add_transaction(store, tx_id="t1", date="2025-01-02", side="buy", code="510300", shares=100, price=10.0)
    store.portfolio.set_cash(1000.0)
    snap = build_decision_snapshot(store, as_of="2025-12-31", opening_cash=11000.0)
    assert snap["portfolio"]["status"] == "unavailable"
    assert snap["portfolio_drawdown"] is None
    assert snap["drawdown"] is None
    assert snap["guardrail"]["status"] == "unavailable"
    assert "未提供显式 portfolio_nav" in snap["portfolio"]["reason"]


def test_p0_5_unmapped_broad_bucket_is_non_core_and_caps_core_target() -> None:
    policy = _policy()
    result = build_core_rebalance(
        0.8,
        policy,
        "2025-12-31",
        holdings=[_core_holding("512890", 10000, 1.0, bucket="broad", name="红利低波ETF")],
        cash=10000.0,
        prices={"510300": 1.0, "563360": 1.0, "510500": 1.0, "512100": 1.0},
    )
    alloc = result["core_allocations"]
    assert alloc["non_core_value"] == pytest.approx(10000.0)
    assert {item["code"] for item in alloc["non_core_holdings"]} == {"512890"}
    assert {item["code"] for item in alloc["unrecognized_equity_holdings"]} == {"512890"}
    assert "硬约束下无法减仓" in alloc["unrecognized_equity_holdings"][0]["reason"]
    assert "excluded_sleeves" not in alloc
    assert alloc["buckets"]["a_share_broad"]["current_value"] == pytest.approx(0.0)
    assert alloc["investable_assets"] == pytest.approx(10000.0)
    assert alloc["target_capped_by_investable"] is True
    assert alloc["effective_equity_target"] == pytest.approx(0.5)
    core_target_amount = sum(item["target_amount"] for item in alloc["etfs"])
    assert core_target_amount <= alloc["investable_assets"] + 0.01
    assert all(order["code"] != "512890" for order in result["orders"])
    buys = [order for order in result["orders"] if order["side"] == "buy"]
    assert sum(order["notional"] + order["fee"] for order in buys) <= 10000.0 + 1e-6


def test_p1_1_current_equity_derived_and_unclamped_monthly_reduction(tmp_path) -> None:
    from compass.services.decision import build_decision_snapshot

    store = _seed_decision_store(tmp_path)
    _add_transaction(store, tx_id="t1", date="2025-01-02", side="buy", code="510300", shares=8500, price=1.0)
    store.portfolio.set_cash(1500.0)
    _add_quote(store, "510300", 1.0, "2025-12-31 15:00:00")
    snap = build_decision_snapshot(
        store,
        as_of="2025-12-31",
        portfolio_nav=[{"date": "2025-06-30", "nav": 1.0}, {"date": "2025-12-31", "nav": 0.87}],
        opening_cash=10000.0,
    )
    assert snap["cash_basis"]["source"] == "provided_opening_cash"
    assert snap["cash_basis"]["cash"] == pytest.approx(1500.0)
    assert snap["current_equity_source"]["source"] == "derived_ledger"
    assert snap["current_equity"] == pytest.approx(0.85)
    assert snap["guardrail"]["level"] == 1
    # 85% 不得被先夹到 80%：每月最多降 10pp → 85% - 10pp = 75%
    assert snap["guardrail_control"]["execution_target"] == pytest.approx(0.75)
    assert snap["execution_target"] == pytest.approx(0.75)
    assert snap["equity_target"] <= 0.30 + 1e-6

    policy = _policy()
    control = apply_guardrail_control(0.30, 0.85, evaluate_guardrail(0.13, policy), policy)
    assert control["target"] == pytest.approx(0.30)
    assert control["execution_target"] == pytest.approx(0.75)


def test_p1_2_service_t_plus_one_uses_library_trading_dates(tmp_path) -> None:
    from compass.services.decision import build_decision_snapshot

    store = _seed_decision_store(tmp_path)
    store.market.upsert_series(
        "cs_index_long",
        "000985",
        pd.DataFrame(
            {
                "date": pd.to_datetime(["2025-12-31", "2026-01-05"]),
                "close": [4900.0, 4950.0],
            }
        ),
        ["close"],
        name="中证全指",
    )
    snap = build_decision_snapshot(store, as_of="2025-12-31")
    assert snap["rebalance"]["trade_date"] == "2026-01-05"
    assert snap["rebalance"]["trade_date_source"] == "market_calendar"


def test_p1_3_erp_primary_stale_fallback_fresh_not_missing() -> None:
    policy = _policy()
    months = pd.date_range("2020-01-31", periods=60, freq="ME")
    pe_primary = pd.DataFrame(
        {
            "date": months[:-2],  # 最后一条 2024-10-31，距 2024-12-31 已 61 天 > 60 天
            "value": 12 + np.sin(np.arange(58) / 5.0),
            "available_date": months[:-2],
        }
    )
    pe_fallback = pd.DataFrame(
        {
            "date": months,
            "value": 13 + np.sin(np.arange(60) / 6.0),
            "available_date": months,
        }
    )
    y10 = pd.DataFrame(
        {
            "date": months,
            "value": 3 + 0.2 * np.cos(np.arange(60) / 5.0),
            "available_date": months,
        }
    )
    result = build_erp_score(pe_primary, y10, "2024-12-31", policy, pe_fallback_frame=pe_fallback)
    assert result["status"] == "ok"
    assert result["score"] is not None
    assert result["pe_source"] == "fallback"


def test_p1_5_scope_metadata_reflects_allocations_and_orders(tmp_path) -> None:
    from compass.services.decision import build_decision_snapshot

    store = _seed_decision_store(tmp_path)
    snap = build_decision_snapshot(store, as_of="2025-12-31")
    scope = snap["scope"]
    assert any("配置" in item for item in scope["includes"])
    assert any("调仓" in item for item in scope["includes"])
    assert "不选具体 ETF" not in scope["note"]
    assert "不生成调仓单" not in scope["note"]
    assert "不执行交易" in scope["note"] or "不执行" in scope["note"]


def test_p1_6_policy_validation_negative_cases() -> None:
    bad = _policy()
    bad["core_equity"]["max"] = 0.85
    with pytest.raises(PolicyError):
        load_decision_policy(bad)

    bad = _policy()
    bad["core"]["overseas_broad"]["max_weight"] = 0.20
    bad["core"]["overseas_broad"]["target_weight"] = 0.10
    with pytest.raises(PolicyError):
        load_decision_policy(bad)

    bad = _policy()
    bad["core"]["gold_commodity"]["target_weight"] = 0.20
    bad["core"]["gold_commodity"]["max_weight"] = 0.10
    with pytest.raises(PolicyError):
        load_decision_policy(bad)

    # 黄金 max_weight 硬性 <= 0.10（即使 target <= max 也要拒绝）
    bad = _policy()
    bad["core"]["gold_commodity"]["max_weight"] = 0.15
    bad["core"]["gold_commodity"]["target_weight"] = 0.10
    with pytest.raises(PolicyError):
        load_decision_policy(bad)

    bad = _policy()
    bad["core_equity"]["max_drawdown"] = 0.3
    with pytest.raises(PolicyError):
        load_decision_policy(bad)

    bad = _policy()
    bad["prices"]["history_datasets"] = []
    with pytest.raises(PolicyError):
        load_decision_policy(bad)

    bad = _policy()
    bad["signal_weights"]["odds"] = 0.40
    with pytest.raises(PolicyError):
        load_decision_policy(bad)

    bad = _policy()
    bad["budget"]["guardrails"][-1]["cap"] = 0.10
    with pytest.raises(PolicyError):
        load_decision_policy(bad)

    bad = _policy()
    bad["rebalance"]["outside_window_policy"] = "allow_all"
    with pytest.raises(PolicyError):
        load_decision_policy(bad)

    bad = _policy()
    bad["core"]["a_share_broad"]["etfs"][0]["substitutes"] = ["510310", "510310"]
    with pytest.raises(PolicyError):
        load_decision_policy(bad)

    bad = _policy()
    bad["core"]["a_share_broad"]["etfs"][0]["substitutes"] = ["563360"]
    with pytest.raises(PolicyError):
        load_decision_policy(bad)


def test_p2_odds_expanding_percentile_does_not_count_forward_filled_repeats() -> None:
    policy = _policy()
    policy["odds"]["min_months"] = 5
    policy["odds"]["indicators"] = [
        {
            "key": "turnover",
            "name": "换手率",
            "dataset": "market_monthly",
            "ref": "",
            "field": "turnover_mcap",
            "direction": -1,
            "lag_days": 0,
            "max_age_days": 60,
            "weight": 1.0,
            "unit": "倍",
        }
    ]
    dates = pd.to_datetime(
        [
            "2020-01-31", "2020-02-29", "2020-03-31",
            "2020-05-31", "2020-07-31", "2020-08-31",
            "2020-09-30", "2020-10-31", "2020-11-30",
            "2020-12-31", "2021-01-31",
        ]
    )
    raw = {
        "turnover": pd.DataFrame(
            {
                "date": dates,
                "value": np.linspace(1.0, 2.0, len(dates)) + 0.1 * np.sin(np.arange(len(dates))),
                "available_date": dates,
            }
        )
    }
    out = build_odds_score(raw, "2021-01-31", policy)
    row = out["indicators"][0]
    # 2020-04 与 2020-06 是前向填充（旧口径会被重复计入样本）。
    # 11 条真实观测经扩展 Z（首条 NaN）与 min_periods=5 后仅 6 个新鲜得分样本。
    assert row["usable_periods"] == 6
    assert row["status"] == "ok"
    assert row["score"] is not None


def test_p2_all_missing_risk_score_is_missing_and_confidence_capped_by_odds_coverage() -> None:
    policy = _policy()
    missing = combine_risk_score(
        {
            "odds": {"score": None, "coverage": 0.0, "freshness": 0.0},
            "erp": {"score": None, "coverage": 0.0, "freshness": 0.0},
            "trend": {"score": None, "coverage": 0.0, "freshness": 0.0},
            "risk_state": {"score": None, "coverage": 0.0, "freshness": 0.0},
        },
        policy,
    )
    assert missing["score"] is None
    assert missing["confidence"]["score"] == 0.0
    assert missing["confidence"]["tier"] == "低"

    partial = combine_risk_score(
        {
            "odds": {"score": 0.6, "coverage": 0.5, "freshness": 1.0},
            "erp": {"score": 0.6, "coverage": 1.0, "freshness": 1.0},
            "trend": {"score": 0.6, "coverage": 1.0, "freshness": 1.0},
            "risk_state": {"score": 0.6, "coverage": 1.0, "freshness": 1.0},
        },
        policy,
    )
    assert partial["score"] == pytest.approx(0.6)
    assert partial["confidence"]["tier"] != "高"
    assert partial["confidence"]["score"] <= 0.5 + 1e-9


def test_explicit_nav_drawdown_unchanged_by_external_cash_flows(tmp_path) -> None:
    from compass.services.decision import build_decision_snapshot

    store = _seed_decision_store(tmp_path)
    nav = [{"date": "2025-06-30", "nav": 1.0}, {"date": "2025-12-31", "nav": 0.95}]
    first = build_decision_snapshot(store, as_of="2025-12-31", portfolio_nav=nav)
    assert first["portfolio_drawdown"] == pytest.approx(0.05)
    assert first["guardrail"]["status"] == "ok"
    assert first["guardrail"]["level"] == 0

    # 外部存取款/交易改变现金与持仓，但显式 flow-adjusted NAV 不变 → 回撤不变
    _add_transaction(store, tx_id="dep", date="2025-03-03", side="buy", code="510300", shares=1000, price=1.0)
    store.portfolio.set_cash(999999.0)
    second = build_decision_snapshot(store, as_of="2025-12-31", portfolio_nav=nav)
    assert second["portfolio_drawdown"] == pytest.approx(0.05)
    assert second["guardrail"]["status"] == "ok"
    assert second["guardrail"]["level"] == 0
    assert second["portfolio_drawdown"] == first["portfolio_drawdown"]


def test_defensive_etf_511360_maps_to_defensive_not_non_core() -> None:
    policy = _policy()
    result = build_core_rebalance(
        0.4,
        policy,
        "2025-12-31",
        holdings=[_core_holding("511360", 1000, 100.0, bucket="defensive", name="短融ETF")],
        cash=0.0,
        prices={"511360": 100.0, "510300": 1.0, "563360": 1.0, "510500": 1.0, "512100": 1.0},
        exposure_map={"511360": "defensive"},
    )
    alloc = result["core_allocations"]
    assert alloc["non_core_value"] == pytest.approx(0.0)
    assert alloc["investable_assets"] == pytest.approx(alloc["total_assets"])
    assert alloc["non_core_holdings"] == []
    assert alloc["unrecognized_equity_holdings"] == []
    assert alloc["buckets"]["defensive"]["current_value"] == pytest.approx(100000.0)
    assert {item["code"] for item in alloc["defensive_holdings"]} == {"511360"}
    assert all(order["code"] != "511360" for order in result["orders"])


def test_config_ref_recognizes_unlisted_broad_etf_as_exposure_substitute(tmp_path) -> None:
    from compass.services.decision import build_decision_snapshot

    store = _seed_decision_store(tmp_path)
    _add_transaction(store, tx_id="t1", date="2025-01-02", side="buy", code="510340", shares=100, price=1.0, bucket="broad")
    store.portfolio.set_cash(1000.0)
    _add_quote(store, "510340", 1.0, "2025-12-31 15:00:00")
    config = {
        "instruments": [
            {"code": "510340", "market": "sh", "name": "沪深300ETF测试", "bucket": "broad", "ref": "cs:000300"}
        ]
    }
    snap = build_decision_snapshot(
        store,
        as_of="2025-12-31",
        opening_cash=1000.0,
        config=config,
    )
    alloc = snap["core_allocations"]
    assert {item["code"] for item in alloc["substitutes"]} == {"510340"}
    assert alloc["substitutes"][0]["matched_core_code"] == "510300"
    assert alloc["unrecognized_equity_holdings"] == []
    assert all(item["code"] != "510340" for item in alloc["non_core_holdings"])


def test_core_missing_price_full_sell_and_non_core_missing_allows_buys_only(tmp_path) -> None:
    from compass.services.decision import build_decision_snapshot

    # 1) 核心持仓缺价：已知价格持仓的风险递减卖出继续，买入被阻断
    store = _seed_decision_store(tmp_path)
    _add_transaction(store, tx_id="t1", date="2025-01-02", side="buy", code="510300", shares=1000, price=1.0)
    _add_transaction(store, tx_id="t2", date="2025-01-02", side="buy", code="518880", shares=100, price=5.0, bucket="gold")
    store.portfolio.set_cash(1000.0)
    _add_quote(store, "510300", 1.0, "2025-12-31 15:00:00")
    # 518880 无价格；portfolio_nav 20% 回撤 → 目标 0，卖出已知价格的 510300
    store.market.upsert_series(
        "portfolio_nav",
        "",
        pd.DataFrame({"date": pd.to_datetime(["2025-06-30", "2025-12-31"]), "nav": [1.0, 0.80]}),
        ["nav"],
        name="组合净值",
    )
    snap = build_decision_snapshot(store, as_of="2025-12-31", opening_cash=2500.0)
    assert any(order["code"] == "510300" and order["side"] == "sell" for order in snap["orders"])
    assert not any(order["side"] == "buy" for order in snap["orders"])
    assert snap["rebalance"]["blocked_reason"]
    assert "核心持仓缺少有效价格" in snap["rebalance"]["blocked_reason"]

    # 2) 非核心持仓缺价：仅告警；允许按已知资产目标差额买入，停用目标差额卖出
    store2 = _seed_decision_store(tmp_path / "noncore_missing")
    _add_transaction(store2, tx_id="t3", date="2025-01-02", side="buy", code="512890", shares=1000, price=1.0, bucket="dividend")
    _add_portfolio_nav_dataset(store2, [("2025-06-30", 1.0), ("2025-12-31", 1.0)])
    for code, price in (("510300", 4.0), ("563360", 1.2), ("510500", 6.0), ("512100", 2.5)):
        _add_quote(store2, code, price, "2025-12-31 15:00:00")
    # 512890 没有报价；现金 50000 由期初现金提供（无交易用于该现金部分）
    store2.portfolio.set_cash(50000.0)
    snap2 = build_decision_snapshot(
        store2,
        as_of="2025-12-31",
        opening_cash=51000.0,
    )
    assert snap2["valuation_incomplete"] == {
        "any": True,
        "core": False,
        "non_core": True,
        "core_missing_prices": [],
        "non_core_missing_prices": ["512890"],
    }
    assert snap2["core_allocations"]["core_valuation_incomplete"] is False
    assert snap2["core_allocations"]["non_core_valuation_incomplete"] is True
    assert snap2["core_allocations"]["non_core_missing_prices"] == ["512890"]
    assert snap2["orders"], "非核心缺价仅告警，目标差额买入应按已知（低估）资产继续"
    assert all(order["side"] == "buy" for order in snap2["orders"])
    assert any("非核心缺价仅告警" in reason for reason in snap2["reasons"])
    assert snap2["current_equity_valuation"] == "upper_bound"


def test_price_state_loads_only_codes_involved(tmp_path) -> None:
    from compass.services.decision import build_decision_snapshot

    store = _seed_decision_store(tmp_path)
    snap = build_decision_snapshot(store, as_of="2025-12-31")
    loaded = set(snap["portfolio"]["price_policy"]["loaded_codes"])
    assert loaded <= {"510300", "563360", "510500", "512100", "513500", "513100", "518880"}
    assert loaded == {"510300", "563360", "510500", "512100", "513500", "513100", "518880"}
    assert snap["portfolio"]["price_policy"]["max_age_basis"] == "calendar_days"


def test_same_exposure_multiple_listed_etfs_trade_each_own_holding() -> None:
    policy = _policy()
    policy["core"]["a_share_broad"]["etfs"].append(
        {"code": "159915", "market": "sz", "name": "创业板ETF测试", "ref": "cs:000300", "substitutes": []}
    )
    result = build_core_rebalance(
        0.8,
        policy,
        "2025-12-31",
        holdings=[_core_holding("510300", 10000, 1.0)],
        cash=0.0,
        prices={
            "510300": 1.0, "563360": 1.0, "510500": 1.0, "512100": 1.0, "159915": 1.0,
        },
    )
    by_code = {(o["code"], o["side"]): o for o in result["orders"]}
    # 同 exposure 下 510300 超配需卖，159915 低配需买；按各自持仓分别扣减
    assert ("510300", "sell") in by_code
    assert ("159915", "buy") in by_code
    assert by_code[("510300", "sell")]["shares"] > 0
    assert by_code[("159915", "buy")]["shares"] > 0


def test_p1_valuation_incomplete_blocks_target_diff_and_full_sells_when_zero() -> None:
    policy = _policy()
    holdings = [
        _core_holding("510300", 10000, 4.0),
        {**_core_holding("518880", 10000, 0.0, bucket="gold"), "price": None, "value": 0.0},
    ]
    # 已知资产 = 40000 + 7536 = 47536；518880 缺价不得按 47536 算目标差额去卖 510300
    partial = build_core_rebalance(
        0.4,
        policy,
        "2025-12-31",
        holdings=holdings,
        cash=7536.0,
        prices={"510300": 4.0},
    )
    assert partial["core_allocations"]["core_valuation_incomplete"] is True
    assert partial["core_allocations"]["non_core_valuation_incomplete"] is False
    assert partial["core_allocations"]["core_missing_prices"] == ["518880"]
    # execution_target=0.4>0：停用目标差额/买入，仅按执行目标比例减仓已定价核心持仓
    # 已知资产 47536 × 0.4 = 19014.4；超额 20985.6 / 4 = 5246.4 份 → 向下取整 5200 份（不清仓）
    partial_sells = [order for order in partial["orders"] if order["side"] == "sell"]
    assert [(order["code"], order["shares"]) for order in partial_sells] == [("510300", 5200)]
    assert not any(order["side"] == "buy" for order in partial["orders"])
    assert any(
        item["side"] == "buy" and "核心估值不完整" in item["reason"]
        for item in partial["rebalance"]["skipped"]
    )

    # execution_target == 0：已定价核心持仓全额卖出 10000 份，缺价持仓跳过并警告
    liquidation = build_core_rebalance(
        0.0,
        policy,
        "2025-12-31",
        holdings=holdings,
        cash=7536.0,
        prices={"510300": 4.0},
    )
    assert liquidation["core_allocations"]["core_valuation_incomplete"] is True
    sells = [order for order in liquidation["orders"] if order["side"] == "sell"]
    assert len(sells) == 1
    assert sells[0]["code"] == "510300"
    assert sells[0]["shares"] == 10000  # 全额卖出，不是按低估总资产算出的 8800
    assert not any(order["code"] == "518880" for order in liquidation["orders"])
    assert any("518880" in item["code"] and "缺有效价格" in item["reason"] for item in liquidation["rebalance"]["skipped"])
    assert liquidation["core_allocations"]["valuation_warnings"]


def test_p1_valuation_incomplete_service_scenario_full_liquidation_known_core(tmp_path) -> None:
    from compass.services.decision import build_decision_snapshot

    store = _seed_decision_store(tmp_path)
    _add_transaction(store, tx_id="t1", date="2025-01-02", side="buy", code="510300", shares=10000, price=4.0)
    _add_transaction(store, tx_id="t2", date="2025-01-02", side="buy", code="518880", shares=10000, price=1.0, bucket="gold")
    store.portfolio.set_cash(7536.0)
    _add_quote(store, "510300", 4.0, "2025-12-31 15:00:00")
    # 518880 无有效价格；20% 组合回撤 → 目标封顶 0
    store.market.upsert_series(
        "portfolio_nav",
        "",
        pd.DataFrame({"date": pd.to_datetime(["2025-06-30", "2025-12-31"]), "nav": [1.0, 0.80]}),
        ["nav"],
        name="组合净值",
    )
    snap = build_decision_snapshot(store, as_of="2025-12-31", opening_cash=48000.0)
    assert snap["core_allocations"]["core_valuation_incomplete"] is True
    assert snap["core_allocations"]["core_missing_prices"] == ["518880"]
    assert snap["valuation_incomplete"]["core"] is True
    assert snap["valuation_incomplete"]["non_core"] is False
    assert snap["equity_target"] == 0.0
    sells = [order for order in snap["orders"] if order["side"] == "sell"]
    assert any(order["code"] == "510300" and order["shares"] == 10000 for order in sells)
    assert all(order["code"] != "518880" for order in snap["orders"])
    assert not any(order["side"] == "buy" for order in snap["orders"])


def test_p1_non_core_missing_price_keeps_current_equity_and_guardrail_step(tmp_path) -> None:
    from compass.services.decision import build_decision_snapshot

    store = _seed_decision_store(tmp_path)
    _add_transaction(store, tx_id="t1", date="2025-01-02", side="buy", code="510300", shares=8500, price=1.0)
    _add_transaction(store, tx_id="t2", date="2025-01-02", side="buy", code="512890", shares=1000, price=1.0, bucket="dividend")
    store.portfolio.set_cash(1500.0)
    _add_quote(store, "510300", 1.0, "2025-12-31 15:00:00")
    # 512890 无报价；核心权益持仓 510300 有价，现金可由期初重建
    snap = build_decision_snapshot(
        store,
        as_of="2025-12-31",
        opening_cash=11000.0,
        portfolio_nav=[{"date": "2025-06-30", "nav": 1.0}, {"date": "2025-12-31", "nav": 0.87}],
    )
    assert snap["current_equity_source"]["source"] == "derived_ledger"
    # 非核心缺价按 0 计入总资产 → current_equity 偏高，标注 upper_bound
    assert snap["current_equity"] == pytest.approx(0.85)
    assert snap["current_equity_valuation"] == "upper_bound"
    assert snap["current_equity_source"]["valuation"] == "upper_bound"
    assert snap["current_equity_source"]["non_core_valuation_incomplete"] is True
    assert "upper_bound" in snap["current_equity_source"]["note"]
    assert snap["guardrail"]["level"] == 1
    # 85% 真实仓位 → 每月最多降 10pp = 75%
    assert snap["guardrail_control"]["execution_target"] == pytest.approx(0.75)
    assert snap["core_allocations"]["core_valuation_incomplete"] is False
    assert snap["core_allocations"]["non_core_valuation_incomplete"] is True
    assert snap["core_allocations"]["non_core_missing_prices"] == ["512890"]
    assert snap["valuation_incomplete"] == {
        "any": True,
        "core": False,
        "non_core": True,
        "core_missing_prices": [],
        "non_core_missing_prices": ["512890"],
    }


def test_p1_portfolio_unavailable_contract_fields_present() -> None:
    policy = _policy()
    result = __import__("compass.services.decision", fromlist=["_load_portfolio_drawdown"])
    from types import SimpleNamespace

    class DummyMarket:
        def load_series(self, *args, **kwargs):
            import pandas as pd

            return pd.DataFrame()

    store = SimpleNamespace(market=DummyMarket())
    out = result._load_portfolio_drawdown(store, policy, pd.Timestamp("2025-12-31"))
    assert out["status"] == "unavailable"
    for key in (
        "drawdown",
        "signed_drawdown",
        "max_drawdown",
        "latest_date",
        "latest_value",
        "peak_date",
        "peak_value",
    ):
        assert key in out and out[key] is None


def test_p2_single_point_explicit_nav_unavailable_contract_fields(tmp_path) -> None:
    from compass.services.decision import build_decision_snapshot

    store = _seed_decision_store(tmp_path)
    snap = build_decision_snapshot(
        store,
        as_of="2025-12-31",
        portfolio_nav=[{"date": "2025-12-31", "nav": 1.0}],
    )
    pf = snap["portfolio"]
    assert pf["status"] == "unavailable"
    assert pf["source"] == "explicit_portfolio_nav"
    for key in (
        "drawdown",
        "signed_drawdown",
        "max_drawdown",
        "latest_date",
        "latest_value",
        "peak_date",
        "peak_value",
    ):
        assert key in pf
    assert pf["drawdown"] is None
    assert pf["signed_drawdown"] is None
    assert pf["max_drawdown"] is None
    assert pf["peak_date"] is None
    assert pf["peak_value"] is None
    # 单点显式 NAV 仍可报告读数日期/值，但不构成有效回撤
    assert pf["latest_date"] == "2025-12-31"
    assert pf["latest_value"] == pytest.approx(1.0)
    assert snap["portfolio_drawdown"] is None
    assert snap["guardrail"]["status"] == "unavailable"


def test_p2_reconstruct_cash_rejects_intra_period_negative(tmp_path) -> None:
    from compass.services.decision import build_decision_snapshot

    store = _seed_decision_store(tmp_path)
    # 期初 500：6/2 买 -1000 → 现金 -500 穿负；7/2 卖 +3000 → 最终 2500 为正
    _add_transaction(store, tx_id="b1", date="2025-06-02", side="buy", code="510300", shares=100, price=10.0)
    _add_transaction(store, tx_id="s1", date="2025-07-02", side="sell", code="510300", shares=100, price=30.0)
    store.portfolio.set_cash(0.0)
    _add_quote(store, "510300", 30.0, "2025-12-31 15:00:00")
    snap = build_decision_snapshot(store, as_of="2025-12-31", opening_cash=500.0)
    assert snap["cash_basis"]["reconstructable"] is False
    assert "穿负" in snap["cash_basis"]["reason"]
    assert "2025-06-02" in snap["cash_basis"]["reason"]


def test_p2_defensive_mapping_derived_from_config_only(tmp_path) -> None:
    from compass.services.decision import build_decision_snapshot

    store = _seed_decision_store(tmp_path)
    _add_transaction(store, tx_id="t1", date="2025-01-02", side="buy", code="511360", shares=1000, price=100.0, bucket="defensive")
    store.portfolio.set_cash(0.0)
    _add_quote(store, "511360", 100.0, "2025-12-31 15:00:00")
    config = {
        "instruments": [
            {"code": "511360", "market": "sh", "name": "短融ETF", "bucket": "defensive", "ref": None}
        ]
    }
    snap = build_decision_snapshot(
        store,
        as_of="2025-12-31",
        opening_cash=101000.0,
        config=config,
        portfolio_nav=[{"date": "2025-06-30", "nav": 1.0}, {"date": "2025-12-31", "nav": 1.0}],
    )
    alloc = snap["core_allocations"]
    assert alloc["non_core_value"] == pytest.approx(0.0)
    assert alloc["investable_assets"] == pytest.approx(alloc["total_assets"])
    assert {item["code"] for item in alloc["defensive_holdings"]} == {"511360"}

    # 不写死 511360：显式传入空 config 时应归非核心
    empty_config = build_decision_snapshot(
        store,
        as_of="2025-12-31",
        opening_cash=101000.0,
        config={"instruments": []},
        portfolio_nav=[{"date": "2025-06-30", "nav": 1.0}, {"date": "2025-12-31", "nav": 1.0}],
    )
    assert {item["code"] for item in empty_config["core_allocations"]["non_core_holdings"]} == {"511360"}

    # 不传 config 时从正式 config.json 自动加载，511360 识别为防御工具
    default_config = build_decision_snapshot(
        store,
        as_of="2025-12-31",
        opening_cash=101000.0,
        portfolio_nav=[{"date": "2025-06-30", "nav": 1.0}, {"date": "2025-12-31", "nav": 1.0}],
    )
    assert default_config["config_loaded"] is True
    assert {item["code"] for item in default_config["core_allocations"]["defensive_holdings"]} == {"511360"}
    assert default_config["core_allocations"]["non_core_value"] == pytest.approx(0.0)


def test_p1_non_core_missing_disables_sells_but_allows_buys_with_core_holdings() -> None:
    policy = _policy()
    holdings = [
        _core_holding("510300", 10000, 1.0, name="沪深300ETF华泰柏瑞"),
        {**_core_holding("512890", 1000, 0.0, bucket="dividend"), "price": None, "value": 0.0},
    ]
    result = build_core_rebalance(
        0.4,
        policy,
        "2025-12-31",
        holdings=holdings,
        cash=40000.0,
        prices={"510300": 1.0, "563360": 1.0, "510500": 1.0, "512100": 1.0},
    )
    alloc = result["core_allocations"]
    assert alloc["core_valuation_incomplete"] is False
    assert alloc["non_core_valuation_incomplete"] is True
    assert alloc["non_core_missing_prices"] == ["512890"]
    orders = result["orders"]
    assert not any(order["side"] == "sell" for order in orders), "非核心缺价必须停用正常目标差额卖出，避免超卖"
    assert any(order["side"] == "buy" for order in orders), "非核心缺价允许按已知资产目标差额买入"
    assert any(
        "非核心" in item["reason"] and "停用正常目标差额卖出" in item["reason"]
        for item in result["rebalance"]["skipped"]
    )
    assert all(order["code"] != "512890" for order in orders)
    # 买入受剩余核心预算封顶：目标 40% × 已知总资产 50000 = 20000，当前核心已知 10000 → 最多再买 10000
    buy_notional = sum(order["notional"] for order in orders if order["side"] == "buy")
    assert buy_notional <= 10000.0 + 1e-6


def test_p1_gradual_twenty_percent_drawdown_with_core_missing_price_sells_only_to_target(tmp_path) -> None:
    from compass.services.decision import build_decision_snapshot

    policy = _policy()
    policy["budget"]["hard_constraint_mode"] = "gradual"
    store = _seed_decision_store(tmp_path)
    _add_transaction(store, tx_id="t1", date="2025-01-02", side="buy", code="510300", shares=10000, price=4.0)
    _add_transaction(store, tx_id="t2", date="2025-01-02", side="buy", code="518880", shares=10000, price=1.0, bucket="gold")
    store.portfolio.set_cash(7536.0)
    _add_quote(store, "510300", 4.0, "2025-12-31 15:00:00")
    store.market.upsert_series(
        "portfolio_nav",
        "",
        pd.DataFrame({"date": pd.to_datetime(["2025-06-30", "2025-12-31"]), "nav": [1.0, 0.80]}),
        ["nav"],
        name="组合净值",
    )
    # 20% 回撤 + gradual + 当前 85% → 执行目标 75%，缺失 518880 价格
    snap = build_decision_snapshot(
        store,
        as_of="2025-12-31",
        opening_cash=57536.0,
        current_equity=0.85,
        policy=policy,
    )
    assert snap["cash_basis"]["reconstructable"] is True
    assert snap["cash_basis"]["cash"] == pytest.approx(7536.0)
    assert snap["guardrail"]["level"] == 3
    assert snap["guardrail"]["forced_zero"] is True
    assert snap["equity_target"] == 0.0
    assert snap["execution_target"] == pytest.approx(0.75)
    assert snap["core_allocations"]["execution_target"] == pytest.approx(0.75)
    assert snap["core_allocations"]["core_valuation_incomplete"] is True
    sells = [order for order in snap["orders"] if order["side"] == "sell"]
    # 已知资产 = 40000 + 7536 = 47536；目标 75% ≈ 35652；超额 4348 → 4.0 元/份 = 1087 份 → 向下取整 1000 份
    assert [(order["code"], order["shares"]) for order in sells] == [("510300", 1000)]
    assert all(order["code"] != "518880" for order in snap["orders"])
    assert not any(order["side"] == "buy" for order in snap["orders"])
    assert any("核心" in w and "买入/目标差额单停用" in w for w in snap["core_allocations"]["valuation_warnings"])
    assert snap["core_allocations"]["buckets"]["a_share_broad"]["target_weight"] == pytest.approx(0.75)
    assert snap["core_allocations"]["buckets"]["defensive"]["target_weight"] == pytest.approx(0.25)


def test_p2_same_day_buy_then_sell_not_misjudged_as_intraday_negative(tmp_path) -> None:
    from compass.services.decision import build_decision_snapshot

    store = _seed_decision_store(tmp_path)
    # 期初 500；同日先买 100@10（-1000，逐笔会穿负），再卖 100@20（+2000），日终 1500 为正
    _add_transaction(store, tx_id="b1", date="2025-06-02", side="buy", code="510300", shares=100, price=10.0)
    _add_transaction(store, tx_id="s1", date="2025-06-02", side="sell", code="510300", shares=100, price=20.0)
    store.portfolio.set_cash(0.0)
    _add_quote(store, "510300", 20.0, "2025-12-31 15:00:00")
    snap = build_decision_snapshot(
        store,
        as_of="2025-12-31",
        opening_cash=500.0,
        portfolio_nav=[{"date": "2025-06-30", "nav": 1.0}, {"date": "2025-12-31", "nav": 1.0}],
    )
    assert snap["cash_basis"]["reconstructable"] is True
    assert snap["cash_basis"]["cash"] == pytest.approx(1500.0)
    assert "穿负" not in (snap["cash_basis"].get("reason") or "")


def test_p0_non_core_missing_does_not_block_hard_constraint_or_level1_sells(tmp_path) -> None:
    from compass.services.decision import build_decision_snapshot

    policy = _policy()
    # 直接核验：非核心缺价 + guardrail_triggered，execution_target=0 全额卖出已定价核心
    holdings = [
        _core_holding("510300", 10000, 4.0, name="沪深300ETF华泰柏瑞"),
        {**_core_holding("512890", 999999, 0.0, bucket="dividend"), "price": None, "value": 0.0},
    ]
    zero = build_core_rebalance(
        0.0,
        policy,
        "2025-12-31",
        holdings=holdings,
        cash=0.0,
        prices={"510300": 4.0},
        guardrail_triggered=True,
    )
    assert zero["core_allocations"]["non_core_valuation_incomplete"] is True
    assert [(o["code"], o["side"], o["shares"]) for o in zero["orders"]] == [("510300", "sell", 10000)]

    # 一级护栏（13% 回撤）+ 非核心缺价：按执行目标的风险递减卖出放行
    store = _seed_decision_store(tmp_path)
    _add_transaction(store, tx_id="t1", date="2025-01-02", side="buy", code="510300", shares=10000, price=4.0)
    _add_transaction(store, tx_id="t2", date="2025-01-02", side="buy", code="512890", shares=999999, price=1.0, bucket="dividend")
    store.portfolio.set_cash(5000.0)
    _add_quote(store, "510300", 4.0, "2025-12-31 15:00:00")
    store.market.upsert_series(
        "portfolio_nav",
        "",
        pd.DataFrame({"date": pd.to_datetime(["2025-06-30", "2025-12-31"]), "nav": [1.0, 0.87]}),
        ["nav"],
        name="组合净值",
    )
    snap = build_decision_snapshot(
        store,
        as_of="2025-12-31",
        current_equity=0.5,
        opening_cash=1000000.0,
    )
    assert snap["guardrail"]["status"] == "triggered"
    assert snap["guardrail"]["level"] == 1
    assert snap["execution_target"] > 0.0
    sells = [order for order in snap["orders"] if order["side"] == "sell"]
    assert any(order["code"] == "510300" and order["shares"] > 0 for order in sells), "一级护栏风险递减卖出不得被非核心缺价阻断"
    assert all(order["code"] != "512890" for order in snap["orders"])

    # 20% 硬约束 zero 模式 + 非核心缺价：全额清算已定价核心，不被阻断
    store2 = _seed_decision_store(tmp_path / "hard_zero")
    _add_transaction(store2, tx_id="t1", date="2025-01-02", side="buy", code="510300", shares=10000, price=4.0)
    _add_transaction(store2, tx_id="t2", date="2025-01-02", side="buy", code="512890", shares=999999, price=1.0, bucket="dividend")
    store2.portfolio.set_cash(5000.0)
    _add_quote(store2, "510300", 4.0, "2025-12-31 15:00:00")
    store2.market.upsert_series(
        "portfolio_nav",
        "",
        pd.DataFrame({"date": pd.to_datetime(["2025-06-30", "2025-12-31"]), "nav": [1.0, 0.80]}),
        ["nav"],
        name="组合净值",
    )
    hard = build_decision_snapshot(
        store2,
        as_of="2025-12-31",
        opening_cash=1000000.0,
    )
    assert hard["guardrail"]["level"] == 3
    assert hard["guardrail"]["executed_action"] == "hard_zero"
    assert hard["execution_target"] == 0.0
    assert [(o["code"], o["side"], o["shares"]) for o in hard["orders"]] == [("510300", "sell", 10000)]


def test_p1_non_core_missing_buy_budget_caps_core_equity_at_target() -> None:
    policy = _policy()
    # 场景 1：510300 10000@1 + 512890 缺价 + 现金 40000，目标 40%
    result = build_core_rebalance(
        0.4,
        policy,
        "2025-12-31",
        holdings=[
            _core_holding("510300", 10000, 1.0),
            {**_core_holding("512890", 1000, 0.0, bucket="dividend"), "price": None, "value": 0.0},
        ],
        cash=40000.0,
        prices={"510300": 1.0, "563360": 1.0, "510500": 1.0, "512100": 1.0},
    )
    buys = [order for order in result["orders"] if order["side"] == "buy"]
    assert buys
    buy_notional = sum(order["notional"] for order in buys)
    assert buy_notional <= 10000.0 + 1e-6, "剩余核心预算 = 0.4×50000 - 10000 = 10000"
    post_core = 10000.0 + buy_notional
    assert post_core / 50000.0 <= 0.4 + 1e-6

    # 场景 2：510300 40000@1 + 现金 10000，目标 40% → 剩余预算 0，不买（不得冲到 99.8%）
    result2 = build_core_rebalance(
        0.4,
        policy,
        "2025-12-31",
        holdings=[
            _core_holding("510300", 40000, 1.0),
            {**_core_holding("512890", 1000, 0.0, bucket="dividend"), "price": None, "value": 0.0},
        ],
        cash=10000.0,
        prices={"510300": 1.0, "563360": 1.0, "510500": 1.0, "512100": 1.0},
    )
    assert result2["orders"] == []
    assert any("剩余核心权益预算不足" in item["reason"] for item in result2["rebalance"]["skipped"])
    assert 40000.0 / 50000.0 <= 0.8 + 1e-6


def test_p1_gradual_core_missing_without_current_equity_blocks_orders(tmp_path) -> None:
    from compass.services.decision import build_decision_snapshot

    policy = _policy()
    policy["budget"]["hard_constraint_mode"] = "gradual"
    store = _seed_decision_store(tmp_path)
    _add_transaction(store, tx_id="t1", date="2025-01-02", side="buy", code="510300", shares=10000, price=4.0)
    _add_transaction(store, tx_id="t2", date="2025-01-02", side="buy", code="518880", shares=10000, price=1.0, bucket="gold")
    store.portfolio.set_cash(7536.0)
    _add_quote(store, "510300", 4.0, "2025-12-31 15:00:00")
    store.market.upsert_series(
        "portfolio_nav",
        "",
        pd.DataFrame({"date": pd.to_datetime(["2025-06-30", "2025-12-31"]), "nav": [1.0, 0.80]}),
        ["nav"],
        name="组合净值",
    )
    # 核心缺价（518880）导致 current_equity 不可推导；未显式传 current_equity
    snap = build_decision_snapshot(
        store,
        as_of="2025-12-31",
        opening_cash=57536.0,
        policy=policy,
    )
    assert snap["current_equity"] is None
    assert snap["guardrail"]["level"] == 3
    assert snap["guardrail"]["requires_current_equity"] is True
    assert snap["guardrail_control"]["requires_current_equity"] is True
    assert snap["guardrail"]["executed_action"] == "blocked_gradual_missing_current_equity"
    assert snap["orders"] == [], "gradual + 当前仓位不可推导不得静默全额清仓"
    assert snap["rebalance"]["orders_blocked_reason"]
    assert "--current-equity" in snap["rebalance"]["orders_blocked_reason"]
    assert any("--current-equity" in reason for reason in snap["reasons"])


def test_p2_defensive_missing_price_wording_and_upper_bound_note(tmp_path) -> None:
    from compass.services.decision import build_decision_snapshot

    store = _seed_decision_store(tmp_path)
    _add_transaction(store, tx_id="t1", date="2025-01-02", side="buy", code="510300", shares=8500, price=1.0)
    _add_transaction(store, tx_id="t2", date="2025-01-02", side="buy", code="511360", shares=1000, price=100.0, bucket="defensive")
    store.portfolio.set_cash(1500.0)
    _add_quote(store, "510300", 1.0, "2025-12-31 15:00:00")
    config = {"instruments": [{"code": "511360", "market": "sh", "name": "短融ETF", "bucket": "defensive", "ref": None}]}
    # 防御 ETF 511360 缺价 → core_valuation_incomplete 文案写“核心/防御”
    snap = build_decision_snapshot(
        store,
        as_of="2025-12-31",
        opening_cash=110000.0,
        config=config,
        portfolio_nav=[{"date": "2025-06-30", "nav": 1.0}, {"date": "2025-12-31", "nav": 1.0}],
    )
    assert snap["core_allocations"]["core_valuation_incomplete"] is True
    assert snap["core_allocations"]["core_valuation_label"] == "核心/防御"
    assert any("核心/防御" in w for w in snap["core_allocations"]["valuation_warnings"])
    assert any("核心/防御估值不完整" in reason for reason in snap["reasons"])
    assert snap["current_equity"] is None


def test_initial_buildup_new_account_allows_buys_capped_at_forty_percent(tmp_path, capsys) -> None:
    from compass.cli import main
    from compass.services.decision import build_decision_snapshot

    store = _seed_decision_store(tmp_path)
    for code, price in (("510300", 4.0), ("563360", 1.2), ("510500", 6.0), ("512100", 2.5)):
        _add_quote(store, code, price, "2025-12-31 15:00:00")
    # 全新账户：无交易、无持仓、无 portfolio_nav，有 50000 现金
    snap = build_decision_snapshot(store, as_of="2025-12-31", opening_cash=50000.0)
    assert snap["initial_buildup"] is True
    assert snap["initial_buildup_cap"] == pytest.approx(0.40)
    assert "首次建仓" in snap["initial_buildup_reason"]
    assert snap["drawdown"] is None
    assert snap["portfolio_drawdown"] is None
    assert snap["drawdown_source"] == "unavailable"
    assert snap["guardrail"]["status"] == "unavailable"
    assert snap["guardrail"]["level"] == 0
    assert snap["guardrail"]["new_buys_allowed"] is True
    assert snap["guardrail"]["executed_action"] == "initial_buildup"
    assert snap["equity_target"] == pytest.approx(min(snap["budget"]["target"], 0.40), abs=1e-6)
    assert snap["equity_target"] <= 0.40 + 1e-9
    buys = [order for order in snap["orders"] if order["side"] == "buy"]
    assert buys, "全新账户首次建仓应生成买单"
    assert snap["rebalance"]["buys_allowed"] is True
    assert any("首次建仓" in reason for reason in snap["reasons"])
    json.dumps(snap, ensure_ascii=False, allow_nan=False)

    # 策略 cap 可配置，且仍不超过 min(风险预算目标, cap)
    policy = _policy()
    policy["initial_buildup"]["cap"] = 0.30
    capped = build_decision_snapshot(store, as_of="2025-12-31", opening_cash=50000.0, policy=policy)
    assert capped["initial_buildup"] is True
    assert capped["initial_buildup_cap"] == pytest.approx(0.30)
    assert capped["equity_target"] <= 0.30 + 1e-9

    assert snap["initial_buildup_executed"] is True
    assert snap["orders_skipped_reason"] is None
    total_assets = snap["core_allocations"]["total_assets"]
    post_trade_equity = snap["rebalance"]["buy_notional"] / (total_assets - snap["rebalance"]["total_fees"])
    assert post_trade_equity <= snap["initial_buildup_cap"] + 1e-9
    assert snap["rebalance"]["buy_notional"] <= snap["initial_buildup_cap"] * total_assets + 1e-6

    main(
        [
            "--db",
            str(store.path),
            "decide",
            "--json",
            "--as-of",
            "2025-12-31",
            "--opening-cash",
            "50000",
            "--allow-incomplete",
        ]
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["initial_buildup"] is True
    assert payload["initial_buildup_cap"] == pytest.approx(0.40)
    assert payload["guardrail"]["status"] == "unavailable"
    assert payload["guardrail"]["new_buys_allowed"] is True
    assert payload["equity_target"] <= 0.40 + 1e-9
    assert any(order["side"] == "buy" for order in payload["orders"])

    main(["--db", str(store.path), "decide", "--as-of", "2025-12-31", "--opening-cash", "50000", "--allow-incomplete"])
    human = capsys.readouterr().out
    assert "首次建仓：是" in human
    assert "临时权益总仓位上限 40%" in human


def test_initial_buildup_not_applied_with_holdings_without_nav(tmp_path) -> None:
    from compass.services.decision import build_decision_snapshot

    store = _seed_decision_store(tmp_path)
    _add_transaction(store, tx_id="t1", date="2025-01-02", side="buy", code="510300", shares=100, price=10.0)
    store.portfolio.set_cash(50000.0)
    _add_quote(store, "510300", 10.0, "2025-12-31 15:00:00")
    for code, price in (("563360", 1.2), ("510500", 6.0), ("512100", 2.5)):
        _add_quote(store, code, price, "2025-12-31 15:00:00")
    snap = build_decision_snapshot(store, as_of="2025-12-31", opening_cash=51000.0)
    assert snap["initial_buildup"] is False
    assert snap["initial_buildup_cap"] is None
    assert snap["initial_buildup_reason"] is None
    assert snap["guardrail"]["status"] == "unavailable"
    assert snap["guardrail"]["new_buys_allowed"] is False
    assert snap["guardrail"]["executed_action"] == "restrict_new_buys"
    assert not any(order["side"] == "buy" for order in snap["orders"])

    # 有持仓但缺价格：仍不得放宽为首次建仓
    store2 = _seed_decision_store(tmp_path / "missing_price")
    _add_transaction(store2, tx_id="t2", date="2025-01-02", side="buy", code="510300", shares=100, price=10.0)
    store2.portfolio.set_cash(50000.0)
    snap2 = build_decision_snapshot(store2, as_of="2025-12-31", opening_cash=51000.0)
    assert snap2["initial_buildup"] is False
    assert snap2["guardrail"]["new_buys_allowed"] is False
    assert snap2["orders"] == []


def test_initial_buildup_not_applied_with_explicit_or_observed_nav(tmp_path) -> None:
    from compass.services.decision import build_decision_snapshot

    # 显式 portfolio_nav：按现有护栏逻辑，不受首次建仓临时上限约束
    store = _seed_decision_store(tmp_path / "explicit")
    for code, price in (("510300", 4.0), ("563360", 1.2), ("510500", 6.0), ("512100", 2.5)):
        _add_quote(store, code, price, "2025-12-31 15:00:00")
    snap = build_decision_snapshot(
        store,
        as_of="2025-12-31",
        opening_cash=50000.0,
        current_equity=0.50,
        portfolio_nav=[{"date": "2025-06-30", "nav": 1.0}, {"date": "2025-12-31", "nav": 1.0}],
    )
    assert snap["initial_buildup"] is False
    assert snap["initial_buildup_cap"] is None
    assert snap["guardrail"]["status"] == "ok"
    assert snap["guardrail"]["new_buys_allowed"] is True
    assert snap["portfolio_drawdown"] == pytest.approx(0.0)
    assert snap["equity_target"] > 0.40

    # observations:portfolio_nav 同样视为已有组合净值，不得判为全新账户
    store2 = _seed_decision_store(tmp_path / "observed")
    _add_portfolio_nav_dataset(store2, [("2025-06-30", 1.0), ("2025-12-31", 1.0)])
    snap2 = build_decision_snapshot(store2, as_of="2025-12-31", opening_cash=50000.0)
    assert snap2["initial_buildup"] is False
    assert snap2["guardrail"]["status"] == "ok"
    assert snap2["drawdown_source"] == "observations:portfolio_nav"


def test_initial_buildup_cap_policy_validation() -> None:
    bad = _policy()
    bad["initial_buildup"]["cap"] = 0.0
    with pytest.raises(PolicyError):
        load_decision_policy(bad)

    bad = _policy()
    bad["initial_buildup"]["cap"] = -0.1
    with pytest.raises(PolicyError):
        load_decision_policy(bad)

    bad = _policy()
    bad["initial_buildup"]["cap"] = 0.81
    with pytest.raises(PolicyError):
        load_decision_policy(bad)

    for value in ("abc", None, [], {}):
        bad = _policy()
        bad["initial_buildup"]["cap"] = value
        with pytest.raises(PolicyError):
            load_decision_policy(bad)

    bad = _policy()
    bad["initial_buildup"] = []
    with pytest.raises(PolicyError):
        load_decision_policy(bad)

    # 缺失 initial_buildup 或 cap 时按默认 0.40 校验通过
    missing_block = _policy()
    missing_block.pop("initial_buildup")
    assert load_decision_policy(missing_block)["core_equity"]["max"] == pytest.approx(0.8)
    missing_cap = _policy()
    missing_cap["initial_buildup"] = {}
    assert load_decision_policy(missing_cap)["initial_buildup"] == {}

    # 未配置 initial_buildup 时默认 cap=0.40，core_equity.min > 0.40 属预期冲突
    default_conflict = _policy()
    default_conflict.pop("initial_buildup")
    default_conflict["core_equity"]["min"] = 0.5
    with pytest.raises(PolicyError):
        load_decision_policy(default_conflict)
    default_conflict["initial_buildup"] = {"cap": 0.5}
    assert load_decision_policy(default_conflict)["initial_buildup"]["cap"] == pytest.approx(0.5)

    # cap 与 core_equity.min 冲突必须直接拒绝
    conflict = _policy()
    conflict["core_equity"]["min"] = 0.5
    conflict["initial_buildup"]["cap"] = 0.4
    with pytest.raises(PolicyError):
        load_decision_policy(conflict)

    equal_min = _policy()
    equal_min["core_equity"]["min"] = 0.4
    equal_min["initial_buildup"]["cap"] = 0.4
    assert load_decision_policy(equal_min)["initial_buildup"]["cap"] == pytest.approx(0.4)

    ok = _policy()
    ok["initial_buildup"]["cap"] = 0.8
    assert load_decision_policy(ok)["initial_buildup"]["cap"] == pytest.approx(0.8)


def test_initial_buildup_min_equity_cannot_raise_cap(tmp_path) -> None:
    from compass.services.decision import build_decision_snapshot

    policy = _policy()
    policy["core_equity"]["min"] = 0.5
    policy["core_equity"]["max"] = 0.8
    policy["initial_buildup"]["cap"] = 0.4
    # 策略层冲突直接 PolicyError
    with pytest.raises(PolicyError):
        load_decision_policy(policy)
    store = _seed_decision_store(tmp_path)
    for code, price in (("510300", 4.0), ("563360", 1.2), ("510500", 6.0), ("512100", 2.5)):
        _add_quote(store, code, price, "2025-12-31 15:00:00")
    with pytest.raises(PolicyError):
        build_decision_snapshot(store, as_of="2025-12-31", opening_cash=50000.0, policy=policy)

    # 即使绕过校验直接传给控制层，首次建仓 clamp 上界仍只能是 min(cap, max_equity)
    guard = evaluate_guardrail(None, policy)
    control = apply_guardrail_control(0.5, 0.0, guard, policy, initial_buildup=True)
    assert control["target"] == pytest.approx(0.4)
    assert control["execution_target"] == pytest.approx(0.4)
    assert control["new_buys_allowed"] is True
    position = apply_position_controls(
        0.5,
        0.0,
        portfolio_drawdown=None,
        risk_score=0.6,
        guardrail=guard,
        policy=policy,
        initial_buildup=True,
    )
    assert position["target"] == pytest.approx(0.4)
    assert position["execution_target"] == pytest.approx(0.4)
    assert position["reentry"]["status"] == "initial_buildup"
    assert position["reentry"]["target"] == pytest.approx(0.4)

    # 领域层直接调用也不能被 core_equity.min 抬到 0.5
    prices = {"510300": 1.0, "563360": 1.0, "510500": 1.0, "512100": 1.0}
    direct = build_core_rebalance(
        0.4,
        policy,
        "2025-12-31",
        cash=50000.0,
        prices=prices,
        reserve_buy_fee_buffer=True,
        initial_buildup_cap=0.4,
    )
    alloc = direct["core_allocations"]
    assert alloc["equity_target"] <= 0.4 + 1e-9
    assert alloc["execution_target"] <= 0.4 + 1e-9
    assert alloc["policy_equity_target"] <= 0.4 + 1e-9
    buys = [order for order in direct["orders"] if order["side"] == "buy"]
    assert buys
    buy_notional = sum(order["notional"] for order in buys)
    assert buy_notional <= 0.4 * 50000.0 + 1e-6
    post_equity = buy_notional / (50000.0 - direct["rebalance"]["total_fees"])
    assert post_equity <= 0.4 + 1e-9
    # 即使调用方未传 initial_buildup_cap，分配层也不会因 min_equity 抬高给定目标
    no_param = build_core_rebalance(
        0.4,
        policy,
        "2025-12-31",
        cash=50000.0,
        prices=prices,
        reserve_buy_fee_buffer=True,
    )
    assert no_param["core_allocations"]["equity_target"] <= 0.4 + 1e-9
    assert no_param["core_allocations"]["execution_target"] <= 0.4 + 1e-9
    no_param_buys = sum(o["notional"] for o in no_param["orders"] if o["side"] == "buy")
    assert no_param_buys <= 0.4 * 50000.0 + 1e-6


def test_initial_buildup_explicit_current_equity_blocks_rule(tmp_path) -> None:
    from compass.services.decision import build_decision_snapshot

    store = _seed_decision_store(tmp_path)
    for code, price in (("510300", 4.0), ("563360", 1.2), ("510500", 6.0), ("512100", 2.5)):
        _add_quote(store, code, price, "2025-12-31 15:00:00")
    snap = build_decision_snapshot(
        store, as_of="2025-12-31", opening_cash=50000.0, current_equity=0.9
    )
    assert snap["initial_buildup"] is False
    assert snap["initial_buildup_cap"] is None
    assert snap["guardrail"]["status"] == "unavailable"
    assert snap["guardrail"]["new_buys_allowed"] is False
    assert not any(order["side"] == "buy" for order in snap["orders"])
    assert snap["reentry"]["status"] != "initial_buildup"

    # 显式 current_equity=0 仍属于全新账户
    zero = build_decision_snapshot(
        store, as_of="2025-12-31", opening_cash=50000.0, current_equity=0.0
    )
    assert zero["initial_buildup"] is True
    assert zero["guardrail"]["new_buys_allowed"] is True

    # 控制层兜底：initial_buildup 标记 + current_equity > 0 不得放行买入
    policy = _policy()
    guard = evaluate_guardrail(None, policy)
    control = apply_guardrail_control(0.4, 0.9, guard, policy, initial_buildup=True)
    assert control["action"] == "restrict_new_buys"
    assert control["new_buys_allowed"] is False


def test_initial_buildup_stale_prices_explain_zero_orders(tmp_path, capsys) -> None:
    from compass.cli import main
    from compass.services.decision import build_decision_snapshot

    store = _seed_decision_store(tmp_path)
    for code, price in (("510300", 4.0), ("563360", 1.2), ("510500", 6.0), ("512100", 2.5)):
        _add_quote(store, code, price, "2025-12-20 15:00:00")  # 距 as_of 11 天 > 5
    snap = build_decision_snapshot(store, as_of="2025-12-31", opening_cash=50000.0)
    assert snap["initial_buildup"] is True
    assert snap["orders"] == []
    assert snap["initial_buildup_executed"] is False
    assert snap["orders_skipped_reason"]
    assert "缺少有效价格" in snap["orders_skipped_reason"]
    assert "超龄" in snap["orders_skipped_reason"]
    assert any("未生成订单" in reason and "缺少有效价格" in reason for reason in snap["reasons"])
    json.dumps(snap, ensure_ascii=False, allow_nan=False)

    main(
        [
            "--db",
            str(store.path),
            "decide",
            "--json",
            "--as-of",
            "2025-12-31",
            "--opening-cash",
            "50000",
            "--allow-incomplete",
        ]
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["initial_buildup"] is True
    assert payload["initial_buildup_executed"] is False
    assert payload["orders"] == []
    assert "缺少有效价格" in payload["orders_skipped_reason"]

    main(["--db", str(store.path), "decide", "--as-of", "2025-12-31", "--opening-cash", "50000", "--allow-incomplete"])
    human = capsys.readouterr().out
    assert "规则允许但未生成订单" in human
    assert "缺少有效价格" in human


def test_initial_buildup_partial_prices_reports_skipped_codes(tmp_path, capsys) -> None:
    from compass.cli import main
    from compass.services.decision import build_decision_snapshot

    store = _seed_decision_store(tmp_path)
    _add_quote(store, "510300", 4.0, "2025-12-31 15:00:00")
    for code, price in (("563360", 1.2), ("510500", 6.0), ("512100", 2.5)):
        _add_quote(store, code, price, "2025-12-20 15:00:00")  # 超龄
    snap = build_decision_snapshot(store, as_of="2025-12-31", opening_cash=50000.0)
    assert snap["initial_buildup"] is True
    buys = [order for order in snap["orders"] if order["side"] == "buy"]
    assert [order["code"] for order in buys] == ["510300"]
    assert snap["initial_buildup_executed"] is True
    skipped = snap["orders_skipped_reason"]
    assert skipped and all(code in skipped for code in ("563360", "510500", "512100"))
    assert any("部分买单跳过" in reason and "563360" in reason for reason in snap["reasons"])
    json.dumps(snap, ensure_ascii=False, allow_nan=False)

    main(
        [
            "--db",
            str(store.path),
            "decide",
            "--json",
            "--as-of",
            "2025-12-31",
            "--opening-cash",
            "50000",
            "--allow-incomplete",
        ]
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["initial_buildup_executed"] is True
    assert "563360" in payload["orders_skipped_reason"]

    main(["--db", str(store.path), "decide", "--as-of", "2025-12-31", "--opening-cash", "50000", "--allow-incomplete"])
    human = capsys.readouterr().out
    assert "部分买单跳过" in human
    assert "563360" in human


def test_initial_buildup_fee_buffer_exact_forty_percent_with_min_fee(tmp_path) -> None:
    from compass.services.decision import build_decision_snapshot

    policy = _policy()
    policy["rebalance"]["fee_rate"] = 0.0003
    policy["rebalance"]["min_fee"] = 10.0
    store = _seed_decision_store(tmp_path)
    for code in ("510300", "563360", "510500", "512100"):
        _add_quote(store, code, 1.0, "2025-12-31 15:00:00")
    snap = build_decision_snapshot(
        store, as_of="2025-12-31", opening_cash=50000.0, policy=policy
    )
    assert snap["initial_buildup"] is True
    assert snap["equity_target"] == pytest.approx(0.40)
    assert snap["execution_target"] == pytest.approx(0.40)
    assert snap["initial_buildup_executed"] is True
    buys = [order for order in snap["orders"] if order["side"] == "buy"]
    assert len(buys) == 4
    fee_sum = sum(order["fee"] for order in buys)
    assert fee_sum >= 40.0
    buy_notional = sum(order["notional"] for order in buys)
    assert buy_notional + fee_sum <= 0.40 * 50000.0 + 1e-6
    post_equity = buy_notional / (50000.0 - fee_sum)
    assert post_equity <= 0.40 + 1e-9


def test_initial_buildup_requires_positive_reconstructable_cash(tmp_path) -> None:
    from compass.services.decision import build_decision_snapshot

    store = _seed_decision_store(tmp_path)
    for code, price in (("510300", 4.0), ("563360", 1.2), ("510500", 6.0), ("512100", 2.5)):
        _add_quote(store, code, price, "2025-12-31 15:00:00")
    zero_cash = build_decision_snapshot(store, as_of="2025-12-31", opening_cash=0.0)
    assert zero_cash["initial_buildup"] is False
    assert zero_cash["guardrail"]["new_buys_allowed"] is False
    assert not any(order["side"] == "buy" for order in zero_cash["orders"])

    negative_cash = build_decision_snapshot(store, as_of="2025-12-31", opening_cash=-100.0)
    assert negative_cash["initial_buildup"] is False
    assert negative_cash["cash_basis"]["reconstructable"] is False

    # 历史 as_of 且无 opening_cash：现金不可重建，不得判为全新账户
    store2 = _seed_decision_store(tmp_path / "historical")
    store2.portfolio.set_cash(50000.0)
    for code, price in (("510300", 4.0), ("563360", 1.2), ("510500", 6.0), ("512100", 2.5)):
        _add_quote(store2, code, price, "2025-12-31 15:00:00")
    historical = build_decision_snapshot(store2, as_of="2025-12-31")
    assert historical["cash_basis"]["reconstructable"] is False
    assert historical["initial_buildup"] is False
    assert historical["guardrail"]["new_buys_allowed"] is False


def test_initial_buildup_single_point_and_future_nav_not_treated_as_new(tmp_path) -> None:
    from compass.services.decision import build_decision_snapshot

    store = _seed_decision_store(tmp_path)
    for code, price in (("510300", 4.0), ("563360", 1.2), ("510500", 6.0), ("512100", 2.5)):
        _add_quote(store, code, price, "2025-12-31 15:00:00")
    single = build_decision_snapshot(
        store,
        as_of="2025-12-31",
        opening_cash=50000.0,
        portfolio_nav=[{"date": "2025-12-31", "nav": 1.0}],
    )
    assert single["initial_buildup"] is False
    assert single["guardrail"]["status"] == "unavailable"

    store2 = _seed_decision_store(tmp_path / "future_nav")
    _add_portfolio_nav_dataset(store2, [("2026-01-15", 1.0), ("2026-02-15", 1.01)])
    future = build_decision_snapshot(store2, as_of="2025-12-31", opening_cash=50000.0)
    assert future["initial_buildup"] is False
    assert future["guardrail"]["status"] == "unavailable"
    assert future["drawdown"] is None

    store3 = _seed_decision_store(tmp_path / "single_obs")
    _add_portfolio_nav_dataset(store3, [("2025-12-31", 1.0)])
    single_obs = build_decision_snapshot(store3, as_of="2025-12-31", opening_cash=50000.0)
    assert single_obs["initial_buildup"] is False
    assert single_obs["guardrail"]["status"] == "unavailable"


def test_p2_config_load_failure_reported_in_reasons(tmp_path, monkeypatch) -> None:
    import compass.config as config_module
    from compass.services.decision import build_decision_snapshot

    store = _seed_decision_store(tmp_path)

    def boom(*args, **kwargs):
        raise FileNotFoundError("config.json missing")

    monkeypatch.setattr(config_module, "load_config", boom)
    snap = build_decision_snapshot(store, as_of="2025-12-31")
    assert snap["config_loaded"] is False
    assert "config.json missing" in (snap["config_load_error"] or "")
    assert any("[config]" in reason and "config.json missing" in reason for reason in snap["reasons"])
    # 无持仓、无订单的纯研究输出不受 fail-closed 影响
    assert snap["orders"] == []
    assert snap["orders_blocked_reason"] is None


def test_config_load_failure_fail_closed_with_holdings_and_cash(tmp_path, monkeypatch) -> None:
    import compass.config as config_module
    from compass.services.decision import build_decision_snapshot

    store = _seed_decision_store(tmp_path)
    _add_transaction(store, tx_id="t1", date="2025-01-02", side="buy", code="510300", shares=10000, price=4.0)
    store.portfolio.set_cash(50000.0)
    for code, price in (("510300", 4.0), ("563360", 1.2), ("510500", 6.0), ("512100", 2.5)):
        _add_quote(store, code, price, "2025-12-31 15:00:00")

    def boom(*args, **kwargs):
        raise FileNotFoundError("config.json missing")

    monkeypatch.setattr(config_module, "load_config", boom)
    snap = build_decision_snapshot(store, as_of="2025-12-31", opening_cash=50000.0)
    assert snap["config_loaded"] is False
    assert "config.json missing" in (snap["config_load_error"] or "")
    assert snap["orders"] == []
    assert snap["orders_blocked_reason"]
    assert "config.json 加载失败" in snap["orders_blocked_reason"]
    assert "fail-closed" in snap["orders_blocked_reason"]
    assert snap["rebalance"]["orders_blocked_reason"] == snap["orders_blocked_reason"]
    assert snap["rebalance"]["orders_count"] == 0
    assert snap["rebalance"]["buy_notional"] == 0.0
    assert snap["rebalance"]["sell_notional"] == 0.0
    assert any(
        "[orders] 订单阻断" in reason and "config.json 加载失败" in reason
        for reason in snap["reasons"]
    )

    # 仅有现金、无持仓且无报价（不会生成订单）：条件纳入 cash > EPS，仍应给出阻断原因
    cash_store = _seed_decision_store(tmp_path / "cash_only")
    cash_store.portfolio.set_cash(50000.0)
    cash_snap = build_decision_snapshot(cash_store, as_of="2025-12-31", opening_cash=50000.0)
    assert cash_snap["config_loaded"] is False
    assert cash_snap["orders"] == []
    assert cash_snap["orders_blocked_reason"]
    assert "config.json 加载失败" in cash_snap["orders_blocked_reason"]


def test_config_load_failure_cli_json_fail_closed_visible(tmp_path, capsys) -> None:
    from compass.cli import main

    store = _seed_decision_store(tmp_path)
    _add_transaction(store, tx_id="t1", date="2025-01-02", side="buy", code="510300", shares=10000, price=4.0)
    store.portfolio.set_cash(50000.0)
    for code, price in (("510300", 4.0), ("563360", 1.2), ("510500", 6.0), ("512100", 2.5)):
        _add_quote(store, code, price, "2025-12-31 15:00:00")
    missing = tmp_path / "missing-config.json"
    main(
        [
            "--db",
            str(store.path),
            "--config",
            str(missing),
            "decide",
            "--json",
            "--as-of",
            "2025-12-31",
            "--opening-cash",
            "50000",
            "--allow-incomplete",
        ]
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["config_loaded"] is False
    assert "missing-config.json" in (payload["config_load_error"] or "")
    assert payload["orders"] == []
    assert payload["orders_blocked_reason"]
    assert "config.json 加载失败" in payload["orders_blocked_reason"]

    main(
        [
            "--db",
            str(store.path),
            "--config",
            str(missing),
            "decide",
            "--as-of",
            "2025-12-31",
            "--opening-cash",
            "50000",
            "--allow-incomplete",
        ]
    )
    human = capsys.readouterr().out
    assert "配置加载失败" in human
    assert "订单阻断" in human


def test_decide_data_quality_blocks_orders_unless_allow_incomplete(tmp_path, capsys) -> None:
    from compass.cli import main

    store = _seed_decision_store(tmp_path)
    store.portfolio.set_cash(50000.0)
    for code, price in (("510300", 4.0), ("563360", 1.2), ("510500", 6.0), ("512100", 2.5)):
        _add_quote(store, code, price, "2025-12-31 15:00:00")

    main(
        [
            "--db",
            str(store.path),
            "decide",
            "--json",
            "--as-of",
            "2025-12-31",
            "--opening-cash",
            "50000",
        ]
    )
    blocked = json.loads(capsys.readouterr().out)
    assert blocked["data_quality"]["decision_ready"] is False
    assert blocked["data_quality"]["blocked"] is True
    assert blocked["data_quality_blocked"] is True
    assert blocked["allow_incomplete"] is False
    assert blocked["allow_incomplete_applied"] is False
    assert blocked["orders"] == []
    assert blocked["orders_blocked_reason"]
    assert "数据质量" in blocked["orders_blocked_reason"]
    assert "--allow-incomplete" in blocked["orders_blocked_reason"]
    assert blocked["rebalance"]["orders_blocked_reason"] == blocked["orders_blocked_reason"]
    # 研究字段仍可输出，只阻断订单
    assert blocked["equity_target"] >= 0.0
    assert "signals" in blocked

    main(
        [
            "--db",
            str(store.path),
            "decide",
            "--json",
            "--as-of",
            "2025-12-31",
            "--opening-cash",
            "50000",
            "--allow-incomplete",
        ]
    )
    allowed = json.loads(capsys.readouterr().out)
    assert allowed["data_quality"]["decision_ready"] is False
    assert allowed["data_quality"]["blocked"] is False
    assert allowed["data_quality_blocked"] is False
    assert allowed["allow_incomplete"] is True
    assert allowed["allow_incomplete_applied"] is True
    assert "已因 --allow-incomplete 放行" in (allowed["allow_incomplete_reason"] or "")
    assert allowed["orders"]

    main(
        [
            "--db",
            str(store.path),
            "decide",
            "--as-of",
            "2025-12-31",
            "--opening-cash",
            "50000",
            "--allow-incomplete",
        ]
    )
    human = capsys.readouterr().out
    assert "已因 allow-incomplete 放行" in human
    assert "blocker 0 项" not in human


def test_quality_check_failure_cannot_be_overridden_by_allow_incomplete(tmp_path) -> None:
    from compass.services.decision import build_decision_snapshot

    store = _seed_decision_store(tmp_path)
    store.portfolio.set_cash(50000.0)
    for code, price in (("510300", 4.0), ("563360", 1.2), ("510500", 6.0), ("512100", 2.5)):
        _add_quote(store, code, price, "2025-12-31 15:00:00")
    failed_quality = {
        "decision_ready": False,
        "status": "error",
        "issue_count": 1,
        "blocking_issue_count": 1,
        "issues": [
            {
                "code": "data_quality_check_failed",
                "severity": "error",
                "message": "质量检查异常",
            }
        ],
    }
    snap = build_decision_snapshot(
        store,
        as_of="2025-12-31",
        opening_cash=50000.0,
        data_quality=failed_quality,
        allow_incomplete=True,
    )
    assert snap["allow_incomplete"] is True
    assert snap["allow_incomplete_applied"] is False
    assert snap["data_quality"]["check_failed"] is True
    assert snap["data_quality"]["blocked"] is True
    assert snap["data_quality_blocked"] is True
    assert snap["orders"] == []
    assert "数据质量检查自身失败" in (snap["orders_blocked_reason"] or "")
    assert "不能覆盖检查失败" in (snap["orders_blocked_reason"] or "")


def test_cli_quality_check_exception_blocks_even_with_allow_incomplete(
    tmp_path, capsys, monkeypatch
) -> None:
    import compass.services.data_quality as dq_module
    from compass.cli import main

    store = _seed_decision_store(tmp_path)
    store.portfolio.set_cash(50000.0)
    for code, price in (("510300", 4.0), ("563360", 1.2), ("510500", 6.0), ("512100", 2.5)):
        _add_quote(store, code, price, "2025-12-31 15:00:00")

    def boom(*args, **kwargs):
        raise RuntimeError("quality check exploded")

    monkeypatch.setattr(dq_module, "assess_data_quality", boom)
    main(
        [
            "--db",
            str(store.path),
            "decide",
            "--json",
            "--as-of",
            "2025-12-31",
            "--opening-cash",
            "50000",
            "--allow-incomplete",
        ]
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["allow_incomplete"] is True
    assert payload["allow_incomplete_applied"] is False
    assert payload["data_quality"]["check_failed"] is True
    assert payload["data_quality"]["blocked"] is True
    assert payload["data_quality_blocked"] is True
    assert payload["orders"] == []
    assert "数据质量检查自身失败" in (payload["orders_blocked_reason"] or "")


def test_aggregate_daily_to_monthly_preserves_available_date_and_excludes_provisional() -> None:
    from compass.services.decision import _aggregate_daily_to_monthly

    frame = pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-01-10", "2024-01-31", "2024-02-05", "2024-02-15"]),
            "value": [1.0, 2.0, 3.0, 4.0],
            "release_date": pd.to_datetime(["2024-01-11", "2024-02-01", "2024-02-06", "2024-02-16"]),
        }
    )
    partial = _aggregate_daily_to_monthly(frame, as_of="2024-02-20")
    assert list(partial["date"]) == [pd.Timestamp("2024-01-31")]
    assert partial["value"].iloc[0] == pytest.approx(3.0)
    assert partial["available_date"].iloc[0] == pd.Timestamp("2024-02-01")
    assert bool(partial["provisional"].iloc[0]) is False

    with_provisional = _aggregate_daily_to_monthly(frame, as_of="2024-02-20", drop_provisional=False)
    feb = with_provisional[with_provisional["date"] == pd.Timestamp("2024-02-29")]
    assert len(feb) == 1
    assert bool(feb["provisional"].iloc[0]) is True
    assert feb["value"].iloc[0] == pytest.approx(7.0)
    assert feb["available_date"].iloc[0] == pd.Timestamp("2024-02-16")

    # 真正完整：2 月数据必须覆盖到月末最后交易日且可用
    complete_frame = pd.concat(
        [
            frame,
            pd.DataFrame(
                {
                    "date": pd.to_datetime(["2024-02-29"]),
                    "value": [5.0],
                    "release_date": pd.to_datetime(["2024-02-29"]),
                }
            ),
        ],
        ignore_index=True,
    )
    complete = _aggregate_daily_to_monthly(complete_frame, as_of="2024-02-29")
    assert list(complete["date"]) == [pd.Timestamp("2024-01-31"), pd.Timestamp("2024-02-29")]
    assert complete["value"].tolist() == [pytest.approx(3.0), pytest.approx(12.0)]
    assert complete["available_date"].iloc[1] == pd.Timestamp("2024-02-29")


def test_aggregate_uses_trading_calendar_for_spring_festival_and_month_end_weekend() -> None:
    from compass.services.decision import _aggregate_daily_to_monthly

    # 2025-01-27 是春节前最后交易日，下一交易日 2/5 已跨月；不能因 1/31 未到就删掉整月
    spring = pd.DataFrame(
        {
            "date": pd.to_datetime(["2025-01-02", "2025-01-27"]),
            "value": [1.0, 2.0],
            "available_date": pd.to_datetime(["2025-01-02", "2025-01-27"]),
        }
    )
    calendar = [pd.Timestamp("2025-01-02"), pd.Timestamp("2025-01-27"), pd.Timestamp("2025-02-05")]
    out = _aggregate_daily_to_monthly(spring, as_of="2025-01-27", trading_dates=calendar)
    assert list(out["date"]) == [pd.Timestamp("2025-01-31")]
    assert out["value"].iloc[0] == pytest.approx(3.0)
    assert bool(out["provisional"].iloc[0]) is False

    # 月末周末：as_of=2024-03-31 周日，最后交易日 3/29 周五
    weekend = pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-03-01", "2024-03-29"]),
            "value": [2.0, 3.0],
            "available_date": pd.to_datetime(["2024-03-01", "2024-03-29"]),
        }
    )
    calendar = [
        pd.Timestamp("2024-03-01"),
        pd.Timestamp("2024-03-29"),
        pd.Timestamp("2024-04-01"),
    ]
    out = _aggregate_daily_to_monthly(weekend, as_of="2024-03-31", trading_dates=calendar)
    assert list(out["date"]) == [pd.Timestamp("2024-03-31")]
    assert out["value"].iloc[0] == pytest.approx(5.0)
    assert bool(out["provisional"].iloc[0]) is False

    # 日历只到周五 3/29（as_of 也是 3/29）时，剩余周末非交易日，仍应视为完整月
    out = _aggregate_daily_to_monthly(
        weekend, as_of="2024-03-29", trading_dates=[pd.Timestamp("2024-03-01"), pd.Timestamp("2024-03-29")]
    )
    assert list(out["date"]) == [pd.Timestamp("2024-03-31")]
    assert bool(out["provisional"].iloc[0]) is False


def test_aggregate_sparse_event_months_are_complete_without_month_end_observation() -> None:
    from compass.services.decision import _aggregate_daily_to_monthly

    sparse = pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-01-10", "2024-01-20", "2024-02-10", "2024-02-20"]),
            "value": [1.0, 2.0, 3.0, 4.0],
            "available_date": pd.to_datetime(
                ["2024-01-10", "2024-01-20", "2024-02-10", "2024-02-20"]
            ),
        }
    )
    out = _aggregate_daily_to_monthly(sparse, as_of="2024-02-29")
    assert list(out["date"]) == [pd.Timestamp("2024-01-31"), pd.Timestamp("2024-02-29")]
    assert out["value"].tolist() == [pytest.approx(3.0), pytest.approx(7.0)]
    assert out["provisional"].tolist() == [False, False]


def test_aggregate_spring_festival_without_future_calendar_and_empty_calendar() -> None:
    from compass.services.decision import _aggregate_daily_to_monthly

    spring = pd.DataFrame(
        {
            "date": pd.to_datetime(["2025-01-10", "2025-01-27"]),
            "value": [1.0, 2.0],
            "available_date": pd.to_datetime(["2025-01-10", "2025-01-27"]),
        }
    )
    # 日历只到 1/27（无未来日期）：节假日表判定 1/27 为春节前最后交易日
    out = _aggregate_daily_to_monthly(
        spring,
        as_of="2025-01-27",
        trading_dates=[pd.Timestamp("2025-01-02"), pd.Timestamp("2025-01-27")],
    )
    assert list(out["date"]) == [pd.Timestamp("2025-01-31")]
    assert bool(out["provisional"].iloc[0]) is False
    # 空交易日历同样用节假日/工作日规则判定
    out_empty = _aggregate_daily_to_monthly(spring, as_of="2025-01-27", trading_dates=[])
    assert list(out_empty["date"]) == [pd.Timestamp("2025-01-31")]
    assert bool(out_empty["provisional"].iloc[0]) is False

    # 空交易日历下：月末 as_of 完整，月中 as_of 仍 provisional
    feb = pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-02-10", "2024-02-20"]),
            "value": [1.0, 2.0],
            "available_date": pd.to_datetime(["2024-02-10", "2024-02-20"]),
        }
    )
    complete = _aggregate_daily_to_monthly(feb, as_of="2024-02-29", trading_dates=[])
    assert list(complete["date"]) == [pd.Timestamp("2024-02-29")]
    current = _aggregate_daily_to_monthly(feb, as_of="2024-02-20", trading_dates=[], drop_provisional=False)
    assert current["provisional"].tolist() == [True]


def test_aggregate_provisional_current_month_and_future_truncation() -> None:
    from compass.services.decision import _aggregate_daily_to_monthly

    frame = pd.DataFrame(
        {
            "date": pd.to_datetime(
                ["2024-01-10", "2024-01-31", "2024-02-05", "2024-02-15", "2024-03-15"]
            ),
            "value": [1.0, 2.0, 3.0, 4.0, 99.0],
            "available_date": pd.to_datetime(
                ["2024-01-10", "2024-01-31", "2024-02-05", "2024-02-15", "2024-03-15"]
            ),
        }
    )
    # as_of=2024-02-20 仍在 2 月内：2 月为当前月，provisional 并默认排除
    current = _aggregate_daily_to_monthly(frame, as_of="2024-02-20", drop_provisional=False)
    assert list(current["date"]) == [pd.Timestamp("2024-01-31"), pd.Timestamp("2024-02-29")]
    assert current["provisional"].tolist() == [False, True]
    assert list(_aggregate_daily_to_monthly(frame, as_of="2024-02-20")["date"]) == [
        pd.Timestamp("2024-01-31")
    ]
    # 未来月（3 月）直接截断，不得出现
    assert pd.Timestamp("2024-03-31") not in set(current["date"])

    # as_of=2024-03-15：2 月已走完（事件稀疏不要求月末有观测），3 月当前月 provisional
    cross = _aggregate_daily_to_monthly(frame, as_of="2024-03-15", drop_provisional=False)
    assert list(cross["date"]) == [
        pd.Timestamp("2024-01-31"),
        pd.Timestamp("2024-02-29"),
        pd.Timestamp("2024-03-31"),
    ]
    assert cross["provisional"].tolist() == [False, False, True]


def test_daily_fallback_odds_inputs_point_in_time(tmp_path) -> None:
    from compass.services.decision import _load_odds_inputs
    from compass.storage.repositories import Store

    store = Store(tmp_path / "fallback.db")
    store.init()
    # 仅写入日频发行明细（主月度表为空），触发日频→月频 fallback
    dates = pd.bdate_range("2024-01-02", "2024-02-20")
    frame = pd.DataFrame(
        {
            "date": dates,
            "shares_equity": np.linspace(1.0, 2.0, len(dates)),
            "release_date": dates + pd.Timedelta(days=1),
        }
    )
    store.market.upsert_series("fund_issuance_daily", "", frame, ["shares_equity"], name="基金发行日频")
    policy = _policy()
    raw = _load_odds_inputs(store, policy, as_of="2024-02-20")
    fund = raw["fund_issuance"]
    assert list(fund["date"]) == [pd.Timestamp("2024-01-31")]
    assert fund["available_date"].iloc[0] == pd.Timestamp("2024-02-01")
    assert fund["value"].iloc[0] == pytest.approx(frame.loc[frame["date"].dt.month == 1, "shares_equity"].sum())
    # 未完成月（2024-02）不进入 PIT 输入
    assert not (fund["date"] > pd.Timestamp("2024-02-01")).any()


def test_daily_fallback_preferred_when_it_covers_more_months(tmp_path) -> None:
    from compass.services.decision import _load_odds_inputs
    from compass.storage.repositories import Store

    store = Store(tmp_path / "fallback_longer.db")
    store.init()
    # 月度主表只有 2 个月；逐只成立日明细覆盖 4 个完整月，应优先用更长的历史。
    primary = pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-01-31", "2024-02-29"]),
            "shares_equity": [100.0, 110.0],
            "release_date": pd.to_datetime(["2024-02-01", "2024-03-01"]),
        }
    )
    store.market.upsert_series("fund_issuance", "", primary, ["shares_equity"], name="基金发行月频")
    dates = pd.bdate_range("2024-01-02", "2024-04-20")
    daily = pd.DataFrame(
        {
            "date": dates,
            "shares_equity": np.linspace(1.0, 2.0, len(dates)),
            "release_date": dates + pd.Timedelta(days=1),
        }
    )
    store.market.upsert_series("fund_issuance_daily", "", daily, ["shares_equity"], name="基金发行日频")
    raw = _load_odds_inputs(store, _policy(), as_of="2024-04-20")
    fund = raw["fund_issuance"]
    assert list(fund["date"]) == [
        pd.Timestamp("2024-01-31"),
        pd.Timestamp("2024-02-29"),
        pd.Timestamp("2024-03-31"),
    ]
    # 未完成月（2024-04）不进入 PIT 输入
    assert not (fund["date"] > pd.Timestamp("2024-03-31")).any()
    assert fund["value"].iloc[0] == pytest.approx(
        daily.loc[daily["date"].dt.month == 1, "shares_equity"].sum()
    )


def test_clean_obs_dedupes_by_business_key_not_available_date_or_value() -> None:
    from compass.domain.decision.signals import _clean_obs

    frame = pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-01-31", "2024-02-29", "2024-01-31", "2024-01-31"]),
            "value": [1.0, 2.0, 10.0, 5.0],
            "available_date": pd.to_datetime(
                ["2024-02-05", "2024-02-05", "2024-02-01", "2024-02-10"]
            ),
        }
    )
    cleaned = _clean_obs(frame, as_of="2024-03-31")
    # 同日可用的不同报告期都保留；同一报告期保留可用日最新（value=5），不是 value 最大（10）
    assert len(cleaned) == 2
    by_date = {pd.Timestamp(row["date"]).date(): float(row["value"]) for _, row in cleaned.iterrows()}
    assert by_date[pd.Timestamp("2024-01-31").date()] == pytest.approx(5.0)
    assert by_date[pd.Timestamp("2024-02-29").date()] == pytest.approx(2.0)

    multi = pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-01-31", "2024-01-31"]),
            "value": [1.0, 2.0],
            "available_date": pd.to_datetime(["2024-02-05", "2024-02-05"]),
            "ref": ["all_a", "all_b"],
            "field": ["pb_median", "pb_median"],
        }
    )
    kept = _clean_obs(multi, as_of="2024-03-31")
    assert len(kept) == 2
    assert set(kept["ref"]) == {"all_a", "all_b"}


def test_clean_obs_available_date_nat_falls_back_to_release_date(caplog) -> None:
    import logging

    from compass.domain.decision.signals import _clean_obs

    caplog.set_level(logging.WARNING, logger="compass.domain.decision.signals")
    frame = pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-01-31", "2024-01-31", "2024-02-29"]),
            "value": [10.0, 5.0, 7.0],
            "available_date": pd.to_datetime([pd.NaT, pd.Timestamp("2024-02-05"), pd.NaT]),
            "release_date": pd.to_datetime(
                ["2024-02-02", "2024-02-01", "2024-03-02"]
            ),
        }
    )
    out = _clean_obs(frame, as_of="2024-03-31")
    # 2024-01-31 两行同业务键同可用日（NaT 回退 release_date=2/2；另一行 available=2/5 更新）
    # 应保留可用日最新的 2/5 行 value=5；NaT 行不能用 date 冒充可用日
    assert len(out) == 2
    jan = out[out["date"] == pd.Timestamp("2024-01-31")].iloc[0]
    assert jan["value"] == pytest.approx(5.0)
    assert jan["available_date"] == pd.Timestamp("2024-02-05")
    feb = out[out["date"] == pd.Timestamp("2024-02-29")].iloc[0]
    assert feb["available_date"] == pd.Timestamp("2024-03-02")

    # 同业务键同可用日冲突值：确定性保留输入最后一条并记录警告
    conflict = pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-01-31", "2024-01-31"]),
            "value": [10.0, 5.0],
            "available_date": pd.to_datetime(["2024-02-05", "2024-02-05"]),
        }
    )
    caplog.clear()
    resolved = _clean_obs(conflict, as_of="2024-03-31")
    assert len(resolved) == 1
    assert resolved["value"].iloc[0] == pytest.approx(5.0)
    assert any("冲突" in record.message for record in caplog.records)


def test_decision_policy_fingerprint_changes_with_policy_and_in_snapshot(tmp_path) -> None:
    from compass.domain.decision import decision_policy_fingerprint
    from compass.services.decision import build_decision_snapshot

    policy = _policy()
    base_fp = decision_policy_fingerprint(policy)
    assert base_fp == decision_policy_fingerprint(copy.deepcopy(policy))

    # 纯展示字段不参与指纹
    display_changed = copy.deepcopy(policy)
    display_changed["description"] = "只改说明文案"
    display_changed["core"]["a_share_broad"]["name"] = "改名后的A股宽基"
    display_changed["odds"]["indicators"][0]["name"] = "改名后的PB"
    assert decision_policy_fingerprint(display_changed) == base_fp

    changed = copy.deepcopy(policy)
    changed["rebalance"]["lot_size"] = 200
    changed_fp = decision_policy_fingerprint(changed)
    assert changed_fp != base_fp

    policy_path = tmp_path / "decision_policy.json"
    policy_path.write_text(json.dumps(policy, ensure_ascii=False), encoding="utf-8")
    assert decision_policy_fingerprint(policy_path) == base_fp

    store = _seed_decision_store(tmp_path / "store")
    snap = build_decision_snapshot(store, as_of="2025-12-31", policy=policy_path)
    assert snap["decision_policy_fingerprint"] == base_fp

    policy_path.write_text(json.dumps(changed, ensure_ascii=False), encoding="utf-8")
    changed_snap = build_decision_snapshot(store, as_of="2025-12-31", policy=policy_path)
    assert changed_snap["decision_policy_fingerprint"] == changed_fp
    assert changed_snap["decision_policy_fingerprint"] != snap["decision_policy_fingerprint"]


def test_config_conflicts_detection_and_grading() -> None:
    from compass.config import load_config
    from compass.domain.decision import detect_config_conflicts

    policy = _policy()
    clean_config = {"rules": {"max_equity": 0.8}, "instruments": []}
    assert detect_config_conflicts(clean_config, policy) == []

    # 1) max_equity 与 core_equity.max 不一致 → warning，不再阻断
    cap_cfg = {"rules": {"max_equity": 0.7}, "instruments": []}
    conflicts = detect_config_conflicts(cap_cfg, policy)
    assert [(c["code"], c["severity"]) for c in conflicts] == [
        ("equity_cap_mismatch", "warning")
    ]
    message = conflicts[0]["message"]
    assert "仅影响旧分析/回测" in message
    assert "如需统一请改 config" in message
    assert "blocker" not in message

    # policy 省略 max 时按默认 0.8 比较
    omitted_policy = copy.deepcopy(policy)
    omitted_policy["core_equity"].pop("max")
    omitted = detect_config_conflicts(cap_cfg, omitted_policy)
    assert [(c["code"], c["severity"]) for c in omitted] == [
        ("equity_cap_mismatch", "warning")
    ]
    assert omitted[0]["details"]["policy_max_omitted_default"] is True

    # policy max < config max 文案
    conservative_policy = copy.deepcopy(policy)
    conservative_policy["core_equity"]["max"] = 0.7
    conservative = detect_config_conflicts(
        {"rules": {"max_equity": 0.8}, "instruments": []}, conservative_policy
    )
    assert [(c["code"], c["severity"]) for c in conservative] == [
        ("equity_cap_mismatch", "warning")
    ]
    assert "更保守" in conservative[0]["message"]

    # 2) 重复 ETF 代码：不同 bucket 为 blocker，同 bucket 为 warning
    mismatch_cfg = {
        "rules": {"max_equity": 0.8},
        "instruments": [{"code": "510300", "bucket": "dividend"}],
    }
    conflicts = detect_config_conflicts(mismatch_cfg, policy)
    assert [(c["code"], c["severity"]) for c in conflicts] == [
        ("etf_bucket_mismatch", "blocker")
    ]
    duplicate_cfg = {
        "rules": {"max_equity": 0.8},
        "instruments": [{"code": "510300", "bucket": "broad"}],
    }
    conflicts = detect_config_conflicts(duplicate_cfg, policy)
    assert [(c["code"], c["severity"]) for c in conflicts] == [
        ("etf_duplicate_same_bucket", "warning")
    ]

    # 3) 防御工具映射冲突：config 标 defensive，但 policy 将其映射到核心 exposure
    defensive_policy = copy.deepcopy(policy)
    defensive_policy["core"]["a_share_broad"]["etfs"][0]["substitutes"].append("511360")
    defensive_cfg = {
        "rules": {"max_equity": 0.8},
        "instruments": [{"code": "511360", "bucket": "defensive"}],
    }
    conflicts = detect_config_conflicts(defensive_cfg, defensive_policy)
    assert [(c["code"], c["severity"]) for c in conflicts] == [
        ("defensive_mapping_conflict", "blocker")
    ]

    # enabled=false 的 policy 桶不参与冲突
    disabled_policy = copy.deepcopy(policy)
    disabled_policy["core"]["a_share_broad"]["enabled"] = False
    disabled = detect_config_conflicts(mismatch_cfg, disabled_policy)
    assert disabled == []

    # config 同代码重复出现在不同桶 → blocker
    dup_config = {
        "rules": {"max_equity": 0.8},
        "instruments": [
            {"code": "512890", "bucket": "dividend"},
            {"code": "512890", "bucket": "value"},
        ],
    }
    conflicts = detect_config_conflicts(dup_config, policy)
    assert [(c["code"], c["severity"]) for c in conflicts] == [
        ("config_duplicate_code", "blocker")
    ]

    # 当前正式配置只有 warning、没有 blocker
    real = detect_config_conflicts(load_config().raw, policy)
    assert real
    assert all(c["severity"] == "warning" for c in real)
    assert not any(c["severity"] == "blocker" for c in real)
    assert any(c["code"] == "equity_cap_mismatch" for c in real)
    assert any(c["code"] == "etf_duplicate_same_bucket" for c in real)


def test_default_formal_config_warnings_do_not_block_orders(tmp_path) -> None:
    from compass.services.decision import build_decision_snapshot

    store = _seed_decision_store(tmp_path)
    store.portfolio.set_cash(50000.0)
    for code, price in (("510300", 4.0), ("563360", 1.2), ("510500", 6.0), ("512100", 2.5)):
        _add_quote(store, code, price, "2025-12-31 15:00:00")
    snap = build_decision_snapshot(store, as_of="2025-12-31", opening_cash=50000.0)
    assert snap["config_conflicts"]
    assert all(c["severity"] == "warning" for c in snap["config_conflicts"])
    assert snap["config_conflicts_blocking"] is False
    assert snap["orders"]
    assert snap["orders_blocked_reason"] is None


def test_config_conflict_blockers_clear_orders_but_not_pure_research(tmp_path) -> None:
    from compass.config import load_config
    from compass.services.decision import build_decision_snapshot

    config = copy.deepcopy(load_config().raw)
    for ins in config["instruments"]:
        if ins.get("code") == "510300":
            ins["bucket"] = "dividend"
            break
    store = _seed_decision_store(tmp_path)
    _add_transaction(store, tx_id="t1", date="2025-01-02", side="buy", code="510300", shares=10000, price=4.0)
    store.portfolio.set_cash(50000.0)
    for code, price in (("510300", 4.0), ("563360", 1.2), ("510500", 6.0), ("512100", 2.5)):
        _add_quote(store, code, price, "2025-12-31 15:00:00")
    snap = build_decision_snapshot(
        store, as_of="2025-12-31", opening_cash=50000.0, config=config
    )
    assert snap["config_conflicts_blocking"] is True
    assert any(
        c["code"] == "etf_bucket_mismatch" and c["severity"] == "blocker"
        for c in snap["config_conflicts"]
    )
    assert snap["orders"] == []
    assert snap["orders_blocked_reason"]
    assert "配置冲突阻断" in snap["orders_blocked_reason"]
    assert "blocker" in snap["orders_blocked_reason"]
    assert snap["rebalance"]["orders_blocked_reason"] == snap["orders_blocked_reason"]
    assert snap["rebalance"]["orders_count"] == 0

    # 防御映射冲突同样阻断
    defensive_policy = _policy()
    defensive_policy["core"]["a_share_broad"]["etfs"][0]["substitutes"].append("511360")
    defensive_snap = build_decision_snapshot(
        store, as_of="2025-12-31", opening_cash=50000.0, policy=defensive_policy
    )
    assert defensive_snap["config_conflicts_blocking"] is True
    assert any(
        c["code"] == "defensive_mapping_conflict" and c["severity"] == "blocker"
        for c in defensive_snap["config_conflicts"]
    )
    assert defensive_snap["orders"] == []
    assert "配置冲突阻断" in (defensive_snap["orders_blocked_reason"] or "")

    # 纯研究（无持仓、无现金、无订单）不受影响
    research_store = _seed_decision_store(tmp_path / "research")
    research = build_decision_snapshot(
        research_store, as_of="2025-12-31", config=config
    )
    assert research["config_conflicts_blocking"] is True
    assert research["orders"] == []
    assert research["orders_blocked_reason"] is None


def test_snapshot_exposes_policy_fingerprint_and_config_conflicts(tmp_path) -> None:
    from compass.config import load_config, policy_fingerprint
    from compass.domain.decision import detect_config_conflicts
    from compass.services.decision import build_decision_snapshot

    store = _seed_decision_store(tmp_path)
    config = load_config().raw
    snap = build_decision_snapshot(store, as_of="2025-12-31")
    policy = _policy()
    assert snap["config_conflicts"] == detect_config_conflicts(config, policy)
    assert snap["config_conflicts_blocking"] is False
    assert snap["policy_hash"] == policy_fingerprint(config)
    assert snap["decision_policy_error"] is None
    assert snap["allow_incomplete"] is False
    assert snap["allow_incomplete_applied"] is False
    assert any(
        reason.startswith("[config] 跨配置冲突")
        for reason in snap["reasons"]
    )
    clean = build_decision_snapshot(
        store,
        as_of="2025-12-31",
        config={"rules": {"max_equity": 0.8}, "instruments": []},
    )
    assert clean["config_conflicts"] == []
    assert clean["config_conflicts_blocking"] is False
    assert not any(reason.startswith("[config] 跨配置冲突") for reason in clean["reasons"])


def test_config_duplicate_code_blocks_orders_in_service_and_cli(tmp_path, capsys) -> None:
    from compass.cli import main
    from compass.config import load_config, save_config
    from compass.services.decision import build_decision_snapshot

    config = copy.deepcopy(load_config().raw)
    config["instruments"].append(
        {"bucket": "dividend", "name": "重复沪深300", "code": "510300", "market": "sh", "weight": 0.0, "ref": None, "active": False}
    )
    store = _seed_decision_store(tmp_path)
    store.portfolio.set_cash(50000.0)
    for code, price in (("510300", 4.0), ("563360", 1.2), ("510500", 6.0), ("512100", 2.5)):
        _add_quote(store, code, price, "2025-12-31 15:00:00")
    snap = build_decision_snapshot(
        store, as_of="2025-12-31", opening_cash=50000.0, config=config
    )
    assert snap["config_conflicts_blocking"] is True
    assert any(
        c["code"] == "config_duplicate_code" and c["severity"] == "blocker"
        for c in snap["config_conflicts"]
    )
    assert snap["orders"] == []
    assert "配置冲突阻断" in (snap["orders_blocked_reason"] or "")

    # CLI：validate_config 会先拦截重复代码；CLI 仍需映射到冲突阻断并 fail-closed
    config_path = tmp_path / "dup-config.json"
    save_config(config, config_path)
    main(
        [
            "--db",
            str(store.path),
            "--config",
            str(config_path),
            "decide",
            "--json",
            "--as-of",
            "2025-12-31",
            "--opening-cash",
            "50000",
            "--allow-incomplete",
        ]
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["config_loaded"] is False
    assert "标的代码重复" in (payload["config_load_error"] or "")
    assert payload["config_conflicts_blocking"] is True
    assert any(
        c["code"] == "config_duplicate_code" and c["severity"] == "blocker"
        for c in payload["config_conflicts"]
    )
    assert payload["orders"] == []
    assert "配置冲突阻断" in (payload["orders_blocked_reason"] or "")
    assert "config.json 加载失败" in (payload["orders_blocked_reason"] or "")


def test_decision_policy_load_failure_degrades_with_error(tmp_path) -> None:
    from compass.services.decision import build_decision_snapshot

    store = _seed_decision_store(tmp_path)
    store.portfolio.set_cash(50000.0)
    for code, price in (("510300", 4.0), ("563360", 1.2), ("510500", 6.0), ("512100", 2.5)):
        _add_quote(store, code, price, "2025-12-31 15:00:00")
    missing_policy = tmp_path / "missing-policy.json"
    snap = build_decision_snapshot(
        store,
        as_of="2025-12-31",
        opening_cash=50000.0,
        policy=missing_policy,
    )
    assert snap["decision_policy_error"]
    assert "不存在" in snap["decision_policy_error"]
    assert snap["decision_policy_fingerprint"]
    assert snap["orders"] == []
    assert "decision_policy 加载失败" in (snap["orders_blocked_reason"] or "")
    assert any(reason.startswith("[policy]") for reason in snap["reasons"])


def test_fingerprint_explicit_display_paths_not_semantic_fields() -> None:
    from compass.domain.decision import decision_policy_fingerprint

    policy = _policy()
    base = decision_policy_fingerprint(policy)
    display = copy.deepcopy(policy)
    display["description"] = "改说明"
    display["core"]["a_share_broad"]["name"] = "改桶名"
    display["core"]["a_share_broad"]["etfs"][0]["name"] = "改ETF名"
    display["odds"]["indicators"][0]["name"] = "改指标名"
    display["trend"]["components"][0]["name"] = "改组件名"
    assert decision_policy_fingerprint(display) == base

    semantic = copy.deepcopy(policy)
    semantic["rebalance"]["name"] = "未来新增语义字段"
    assert decision_policy_fingerprint(semantic) != base


def test_clean_obs_lag_and_pit_boundary_after_shared_pit_refactor() -> None:
    from compass.domain.decision.signals import _clean_obs

    frame = pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-01-31", "2024-02-29"]),
            "value": [1.0, 2.0],
            "available_date": pd.to_datetime([pd.NaT, pd.Timestamp("2024-03-05")]),
            "release_date": pd.to_datetime(["2024-02-05", "2024-03-01"]),
        }
    )
    # 1 月 available 回退 release_date=2/5，再叠加 lag 1 天 = 2/6；2 月可用日 3/5+1=3/6 > as_of
    out = _clean_obs(frame, as_of="2024-03-04", lag_days=1)
    assert list(out["date"]) == [pd.Timestamp("2024-01-31")]
    assert out["available_date"].iloc[0] == pd.Timestamp("2024-02-06")
