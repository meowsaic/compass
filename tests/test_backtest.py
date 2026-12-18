from __future__ import annotations

from compass.engine.decision_backtest import run_core_backtest


def test_core_backtest_short_window_constraints(live_store, cfg):
    payload = run_core_backtest(live_store, cfg, start="2025-01-01", end="2025-06-30")
    assert payload["schema"] == "decision_backtest.v1"
    assert payload["start"] >= "2025-01-01" and payload["end"] <= "2025-06-30"
    assert set(payload["metrics"]) == {"full", "design", "validation"}
    assert set(payload["benchmarks"]) == {
        "csi300",
        "bond",
        "static_30_70",
        "static_50_50",
        "sixty_forty",
    }
    assert payload["assumptions"]["cash_yield_basis"].startswith("按 2 年期国债收益率")
    assert payload["assumptions"]["dividend_yield_basis"].startswith("A 股中证价格指数按固定年化股息率")
    series = payload["series"]
    assert len(series["dates"]) == len(series["nav"]) == len(series["drawdown"]) == len(series["equity_weight"])
    assert len(payload["decisions"]) == 6
    # 约束与生门
    constraints = payload["constraints"]
    assert constraints["equity_range"] == [0.0, 0.8]
    assert constraints["max_drawdown_limit"] == 0.25
    assert isinstance(constraints["gate_passed"], bool)
    assert not any(v["code"] in ("negative_cash", "equity_cap_breach", "negative_equity") for v in constraints["violations"])
    # 逐日权益仓位不越界
    assert max(series["equity_weight"]) <= 0.8 + 1e-4
    assert min(series["equity_weight"]) >= -1e-9
    # 仅核心登记 ETF，100 份整数倍，T+1 成交
    allowed = {"510300"}
    decision_dates = {d["date"] for d in payload["decisions"]}
    for trade in payload["trades"]:
        assert trade["code"] in allowed
        assert int(trade["shares"]) > 0
        assert int(trade["shares"]) % 100 == 0
        assert trade["date"] > min(decision_dates)
        assert trade["fee"] >= 0
    # 决策月末日期与执行 T+1 不同日
    assert payload["assumptions"]["drawdown_source"].startswith("portfolio_nav_twr")
    assert payload["stats"]["trades"] >= 1
    for seg in ("full", "design", "validation"):
        metrics = payload["metrics"][seg]
        assert metrics["max_drawdown"] >= 0
        assert metrics["cagr"] > -1
    assert "drawdown_breached" in constraints and "gate_failures" in constraints
