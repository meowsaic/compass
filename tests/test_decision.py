from __future__ import annotations

import copy
import json

import numpy as np
import pandas as pd
import pytest

from compass.domain.decision import (
    allocate_core_weights,
    apply_guardrail_control,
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
    sleeve_nav_from_transactions,
)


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
    assert snap["guardrail"]["forced_zero"] is False
    assert snap["guardrail"]["executed_action"] == "stop_new_buys_and_gradual_reduce"
    assert snap["equity_target"] == pytest.approx(0.20)  # 当前 30% 每月最多降 10pp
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
    # 当前 50%，护栏上限 30%：先停新增，并按每月最多降 10pp → 本月 40%，不清零
    reduce1 = apply_guardrail_control(0.30, 0.50, guard1, policy)
    assert reduce1["action"] == "stop_new_buys_and_gradual_reduce"
    assert reduce1["target"] == pytest.approx(0.40)
    assert reduce1["new_buys_allowed"] is False
    assert reduce1["forced_zero"] is False
    # 当前 20% 低于上限 30%：只停止新增买入，不被迫加仓
    hold1 = apply_guardrail_control(0.30, 0.20, guard1, policy)
    assert hold1["action"] == "stop_new_buys"
    assert hold1["target"] == pytest.approx(0.20)

    guard2 = evaluate_guardrail(0.19, policy)
    assert guard2["status"] == "triggered" and guard2["level"] == 2
    reduce2 = apply_guardrail_control(0.05, 0.50, guard2, policy)
    assert reduce2["action"] == "stop_new_buys_and_gradual_reduce"
    assert reduce2["target"] == pytest.approx(0.40)


def test_flow_adjusted_drawdown_and_sleeve_nav_remove_flow_jumps() -> None:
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

    transactions = [
        {"date": "2025-01-02", "side": "buy", "code": "510300", "shares": 100, "price": 10.0, "fee": 0.0, "bucket": "broad", "seq": 1},
        {"date": "2025-01-06", "side": "buy", "code": "510300", "shares": 100, "price": 12.0, "fee": 0.0, "bucket": "broad", "seq": 2},
    ]
    prices = {
        "510300": pd.DataFrame(
            {
                "date": pd.to_datetime(["2025-01-02", "2025-01-03", "2025-01-06", "2025-01-07"]),
                "close": [10.0, 12.0, 12.0, 11.0],
            }
        )
    }
    frame = sleeve_nav_from_transactions(
        transactions,
        as_of="2025-01-07",
        sleeve_buckets=["broad"],
        price_history=prices,
    )
    by_date = {row["date"].date().isoformat(): row for row in frame.to_dict("records")}
    # 01-06 加仓 100 股 @12 的 1200 元是资金流，不得被当成净值从 1.2 跳到 2.4
    assert by_date["2025-01-03"]["nav"] == pytest.approx(1.2)
    assert by_date["2025-01-06"]["nav"] == pytest.approx(1.2)
    assert by_date["2025-01-06"]["flow"] == pytest.approx(1200.0)
    assert by_date["2025-01-07"]["nav"] == pytest.approx(1.2 * (2200 / 2400), abs=1e-6)
    dd = flow_adjusted_drawdown(frame[["date", "nav"]], "2025-01-07")
    assert dd["status"] == "ok"
    assert dd["drawdown"] == pytest.approx(1.0 - 2200 / 2400, abs=1e-4)


def test_service_uses_ledger_core_sleeve_flow_adjusted_nav(tmp_path) -> None:
    from compass.domain.types import Transaction
    from compass.services.decision import build_decision_snapshot

    store = _seed_decision_store(tmp_path)
    store.portfolio.add(
        Transaction(
            id="tx1",
            date="2025-01-02",
            side="buy",
            code="510300",
            market="sh",
            name="沪深300ETF",
            bucket="broad",
            shares=100.0,
            price=10.0,
            fee=0.0,
            created_at="2025-01-02T00:00:00",
        )
    )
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
    )
    assert snap["portfolio_drawdown"] == pytest.approx(1 - 9.5 / 10.5, abs=1e-3)
    assert snap["drawdown_source"] == "ledger_core_equity_sleeve"
    assert snap["guardrail"]["level"] == 0
    assert snap["equity_target"] > 0.0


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

    # 现金约束：资金远小于目标时，买入受现金限制且现金不为负
    constrained = build_core_rebalance(
        0.5,
        policy,
        "2025-12-31",
        holdings=[_core_holding("512890", 100000, 1.0, bucket="dividend")],
        cash=500.0,
        prices={"510300": 1.0, "563360": 1.0, "510500": 1.0, "512100": 1.0},
    )
    buys = [order for order in constrained["orders"] if order["side"] == "buy"]
    assert constrained["rebalance"]["cash_never_negative"] is True
    assert constrained["rebalance"]["cash_after"] >= 0
    assert sum(order["notional"] + order["fee"] for order in buys) <= 500.0 + 1e-6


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
    inside = rebalance_window("2025-12-31", policy)
    assert inside["in_rebalance_window"] is True
    assert inside["nearest_anchor"] == "2025-12-31"
    assert inside["trade_date"] > "2025-12-31"
    assert inside["settlement"] == "T+1"
    outside = rebalance_window("2025-11-15", policy)
    assert outside["in_rebalance_window"] is False
    # 窗口外只允许风险递减卖出：买入被跳过
    result = build_core_rebalance(
        0.4,
        policy,
        "2025-11-15",
        holdings=[],
        cash=50000.0,
        prices={"510300": 4.0, "563360": 1.2, "510500": 6.0, "512100": 2.5},
    )
    assert result["orders"] == []
    assert any("不在再平衡窗口" in item["reason"] for item in result["rebalance"]["skipped"])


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
    snap = build_decision_snapshot(store, as_of="2025-12-31")
    assert "core_allocations" in snap and "orders" in snap
    assert snap["core_allocations"]["buckets"]["overseas_broad"]["target_weight"] == 0.0
    assert snap["core_allocations"]["buckets"]["gold_commodity"]["target_weight"] == 0.0
    assert snap["drawdown_source"] == "observations:portfolio_nav"
    assert snap["guardrail"]["status"] == "ok"
    assert snap["orders"]
    assert all(order["side"] == "buy" for order in snap["orders"])
    assert all(order["shares"] % 100 == 0 for order in snap["orders"])
    assert snap["rebalance"]["in_rebalance_window"] is True
    assert snap["rebalance"]["buys_allowed"] is True
    json.dumps(snap, ensure_ascii=False, allow_nan=False)

    main(["--db", str(store.path), "decide", "--json", "--as-of", "2025-12-31"])
    payload = json.loads(capsys.readouterr().out)
    assert payload["core_allocations"]["buckets"]["a_share_broad"]["target_weight"] == snap["core_allocations"]["buckets"]["a_share_broad"]["target_weight"]
    assert len(payload["orders"]) == len(snap["orders"])
    assert payload["orders"][0]["trade_date"] == snap["rebalance"]["trade_date"]
