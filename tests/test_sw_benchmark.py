from __future__ import annotations

import pandas as pd
import pytest

from compass.services.flows_fund import _benchmark_weights
from compass.sources import sw_benchmark


def _seed_map(store):
    store.market.upsert_stock_industry(
        [
            {"stock": "600000", "name": "浦发银行", "industry": "801780", "industry_name": "银行"},
            {"stock": "000001", "name": "平安银行", "industry": "801780", "industry_name": "银行"},
            {"stock": "300750", "name": "宁德时代", "industry": "801730", "industry_name": "非银金融"},
        ]
    )


def test_refresh_aggregates_component_weights_by_industry(store, monkeypatch):
    """中证全指成分权重按申万行业汇总，并归一到 100%。"""
    pytest.importorskip("akshare")
    _seed_map(store)
    fake = pd.DataFrame(
        {
            "日期": ["2026-11-30"] * 3,
            "成分券代码": ["600000", "000001", "300750"],
            "权重": [20.0, 30.0, 50.0],
        }
    )
    monkeypatch.setattr("akshare.index_stock_cons_weight_csindex", lambda symbol: fake)

    out = sw_benchmark.refresh(store, force=True)
    assert out["failed"] == {}
    assert out["counts"]["coverage_pct"] == pytest.approx(100.0)

    wide = store.market.load_wide("sw_benchmark", "weight_pct")
    last = wide.iloc[-1]
    assert last["801780"] == pytest.approx(50.0)
    assert last["801730"] == pytest.approx(50.0)


def test_refresh_skips_when_mapping_coverage_too_low(store, monkeypatch):
    """行业映射覆盖不足时不写入不可信基准。"""
    pytest.importorskip("akshare")
    store.market.upsert_stock_industry(
        [{"stock": "600000", "name": "浦发银行", "industry": "801780", "industry_name": "银行"}]
    )
    fake = pd.DataFrame(
        {"日期": ["2026-11-30"] * 2, "成分券代码": ["600000", "000002"], "权重": [10.0, 90.0]}
    )
    monkeypatch.setattr("akshare.index_stock_cons_weight_csindex", lambda symbol: fake)

    out = sw_benchmark.refresh(store, force=True)
    assert "coverage" in out["failed"]
    assert store.market.load_wide("sw_benchmark", "weight_pct").empty


def test_benchmark_weights_uses_latest_snapshot(store):
    """视图只取最新一期基准，且保留日期用于展示。"""
    store.market.upsert_series(
        "sw_benchmark",
        "801080",
        pd.DataFrame({"date": ["2026-10-31", "2026-11-30"], "weight_pct": [16.0, 17.0]}),
        ["weight_pct"],
        name="电子",
    )
    date, weights = _benchmark_weights(store)
    assert date == "2026-11-30"
    assert weights["801080"] == pytest.approx(17.0)
