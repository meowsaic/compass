# -*- coding: utf-8 -*-
"""回归测试：锁住当前仓位结构、ERP 与主回测基线，防止重构悄悄改变结论。"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "invest_system" / "data"
CUTOFF = pd.Timestamp("2026-11-30")

# 主回测基线：2011-03 起、单边 0.1% + 年化持有费，净费后
BASE_CAGR = 0.0648259
BASE_MAXDD = -0.1348313
FROZEN_DAY = pd.Timestamp("2026-11-27")
FROZEN_ERP = 5.9386


def _analysis() -> dict:
    return json.loads((DATA / "analysis.json").read_text(encoding="utf-8"))


def test_instrument_weights_sum_to_one() -> None:
    a = _analysis()
    total = sum(float(i["target_weight"]) for i in a["instruments"])
    assert total == pytest.approx(1.0, abs=1e-4)
    assert float(a["equity_target"]) + float(a["defensive_target"]) == pytest.approx(1.0, abs=1e-6)
    for ins in a["instruments"]:
        assert 0.0 <= float(ins["target_weight"]) <= 1.0


def test_erp_matches_latest_inputs() -> None:
    a = _analysis()
    cs = pd.read_csv(DATA / "csindex" / "000300.csv", encoding="utf-8-sig").sort_values("date")
    pe = pd.to_numeric(cs.iloc[-1]["pe"], errors="coerce")
    tr = pd.read_csv(DATA / "treasury.csv", encoding="utf-8-sig").dropna(subset=["cn10y"])
    y10 = float(tr.iloc[-1]["cn10y"])
    assert pe is not None and float(pe) > 0
    assert float(a["erp"]) == pytest.approx(100.0 / float(pe) - y10, abs=0.05)

    bands = sorted(a["rules"]["erp_bands"], key=lambda x: float(x[0]), reverse=True)
    expected = next(float(w) for th, w in bands if float(a["erp"]) >= float(th))
    assert float(a["equity_target"]) == pytest.approx(expected, abs=1e-9)

    # 固定截止日基线：历史数据不随每日更新变化，可用于回归比较
    cl = pd.read_csv(DATA / "csindex_long" / "000300.csv", encoding="utf-8-sig")
    cl["date"] = pd.to_datetime(cl["date"])
    cl = cl[cl["date"] <= FROZEN_DAY].sort_values("date")
    tl = pd.read_csv(DATA / "treasury_long.csv", encoding="utf-8-sig")
    tl["date"] = pd.to_datetime(tl["date"])
    tl = tl[tl["date"] <= FROZEN_DAY].dropna(subset=["cn10y"]).sort_values("date")
    frozen_erp = 100.0 / float(cl.iloc[-1]["pe"]) - float(tl.iloc[-1]["cn10y"])
    assert frozen_erp == pytest.approx(FROZEN_ERP, abs=0.01)


@pytest.fixture(scope="module")
def panels() -> dict:
    import fetch
    import backtest

    sw_path = DATA / "sw_monthly.csv"
    if not sw_path.exists():
        pytest.skip("缺少 sw_monthly.csv")
    sw = pd.read_csv(sw_path, encoding="utf-8-sig")
    # 测试不联网：直接用缓存月度数据，避免 akshare 的日期查询
    fetch.fetch_sw_monthly = lambda **_: sw
    p = backtest.build_panels()
    p["ret"] = p["ret"].loc[:CUTOFF]
    p["all_dates"] = p["ret"].index
    return p


def test_backtest_matches_baseline(panels: dict) -> None:
    import backtest

    s, _, _ = backtest.run_weights(
        backtest.load_config(), panels, start="2011-03-31", cache={}, wcache={}, tag="regression"
    )
    m = backtest.metrics(s)
    assert m["cagr"] == pytest.approx(BASE_CAGR, abs=2e-4)
    assert m["max_drawdown"] == pytest.approx(BASE_MAXDD, abs=2e-4)
