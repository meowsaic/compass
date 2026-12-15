from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd

from compass.domain.types import Panels
from compass.research import odds, odds_proxy


def _calendar(months: int = 240, start: str = "2005-01-31") -> pd.DatetimeIndex:
    return pd.date_range(start, periods=months, freq="ME")


def _full_inputs(months: int = 240) -> odds.RawInputs:
    """合成输入：只为验证计算路径与覆盖度口径，不代表任何真实结论。"""
    cal = _calendar(months)
    rng = np.random.default_rng(3)
    n = len(cal)
    pe = 12 + 5 * np.sin(np.linspace(0, 8 * np.pi, n)) + rng.normal(0, 0.3, n)
    gdp = pd.Series(8 + 2 * np.sin(np.linspace(0, 6 * np.pi, n)), index=cal)
    inputs = odds.RawInputs(calendar=cal)
    inputs.series.update(
        {
            "pe_all_a": pd.Series(pe, index=cal),
            "gdp_yoy": gdp,
            "total_mcap": pd.Series(30 + np.linspace(0, 40, n), index=cal),
            "pb_median": pd.Series(2.5 + 1.2 * np.sin(np.linspace(0, 7 * np.pi, n)), index=cal),
            "broken_net": pd.Series(5 + 4 * np.cos(np.linspace(0, 7 * np.pi, n)), index=cal),
            "dy_all_a": pd.Series(2.2 + 0.6 * np.sin(np.linspace(0, 5 * np.pi, n)), index=cal),
            "cn10y": pd.Series(3.0 - np.linspace(0, 1.2, n), index=cal),
            "breadth_pct": pd.Series(np.clip(rng.normal(0.5, 0.2, n), 0, 1), index=cal),
            "index_drawdown": pd.Series(rng.uniform(-0.2, 0.02, n), index=cal),
            "concentration": pd.Series(0.3 + 0.1 * np.sin(np.linspace(0, 6 * np.pi, n)), index=cal),
            "turnover": pd.Series(1.5 + 0.8 * np.cos(np.linspace(0, 6 * np.pi, n)), index=cal),
            "fund_issuance": pd.Series(500 + 300 * np.sin(np.linspace(0, 8 * np.pi, n)), index=cal),
            "margin_balance": pd.Series(8000 * np.cumprod(1 + rng.normal(0.01, 0.05, n)), index=cal),
            "guarantee_ratio": pd.Series(250 + 25 * np.sin(np.linspace(0, 6 * np.pi, n)), index=cal),
            "equity_ret_all_a": pd.Series(rng.normal(0.006, 0.06, n), index=cal),
            "bond_ret": pd.Series(rng.normal(0.003, 0.006, n), index=cal),
        }
    )
    return inputs


def _repo_inputs(months: int = 240) -> odds.RawInputs:
    """模拟仓库真实可得性：只有 10Y、两融、沪深300。"""
    cal = _calendar(months)
    rng = np.random.default_rng(5)
    inputs = odds.RawInputs(calendar=cal)
    inputs.series.update(
        {
            "cn10y": pd.Series(3.0 - np.linspace(0, 1.2, len(cal)), index=cal),
            "margin_balance": pd.Series(8000 * np.cumprod(1 + rng.normal(0.01, 0.05, len(cal))), index=cal),
            "guarantee_ratio": pd.Series(250 + 25 * np.sin(np.linspace(0, 6 * np.pi, len(cal))), index=cal),
            "equity_ret_300": pd.Series(rng.normal(0.006, 0.06, len(cal)), index=cal),
        }
    )
    return inputs


def test_spec_covers_fourteen_indicators_with_page_and_formula() -> None:
    assert len(odds.SPEC) == 14
    counts = {dim: sum(1 for i in odds.SPEC if i.dim == dim) for dim in odds.DIM_ORDER}
    assert counts == {"valuation": 4, "equity_bond": 2, "sentiment": 4, "leverage": 2, "risk": 2}
    for item in odds.SPEC:
        assert item.page.startswith("p."), item.key
        assert item.formula, item.key
        assert item.direction in (1, -1), item.key
        assert item.caliber in ("exact", "missing"), item.key
    assert len({i.key for i in odds.SPEC}) == 14


def test_strict_path_returns_nan_when_data_missing() -> None:
    inputs = _repo_inputs()
    scores = odds.compute_indicators(inputs)
    # 只有杠杆两条腿可算，其余 12 项必须是整段 NaN
    for key in ("l1_margin_yoy", "l2_guarantee_ratio"):
        assert scores[key].notna().any(), key
    for key in (
        "v1_macro_pe_deviation",
        "v2_buffett",
        "v3_pb_median",
        "v4_broken_net",
        "b1_erp_spread",
        "b2_dy_spread",
        "s1_breadth",
        "s2_concentration",
        "s3_turnover",
        "s4_fund_issuance",
        "r1_vol_spread",
        "r2_equity_vol_3y",
    ):
        assert scores[key].isna().all(), f"{key} 不得在有缺口的严格路径上给出数值"


def test_no_proxy_substitution_even_when_rate_available() -> None:
    # 10Y 已入库、股票收益也有，但 ERP 利差的分母必须是万得全A PE：不得用沪深300 冒名
    inputs = _repo_inputs()
    scores = odds.compute_indicators(inputs)
    assert scores["b1_erp_spread"].isna().all()
    assert scores["r1_vol_spread"].isna().all()


def test_composite_requires_all_five_dimensions() -> None:
    cal = _calendar()
    scores = odds.compute_indicators(_repo_inputs())
    built = odds.build_composite(scores, cal)
    assert built["composite"].isna().all()
    # 只有杠杆维度完整：覆盖率 = 1/5（扩展窗口未满的前期覆盖率为 0），且绝不能归一化成 100%
    coverage = built["coverage"].dropna()
    assert coverage.iloc[-1] == 0.2
    assert set(coverage.unique().tolist()) <= {0.0, 0.2}

    full = odds.build_composite(odds.compute_indicators(_full_inputs()), cal)
    valid = full["composite"].dropna()
    assert len(valid) > 100
    assert valid.between(0, 1).all()
    assert full["coverage"].reindex(valid.index).unique().tolist() == [1.0]


def test_gdp_is_aligned_by_release_date_not_period_end() -> None:
    cal = pd.date_range("2019-12-31", "2020-06-30", freq="ME")
    values = pd.Series([6.0, -6.8], index=pd.to_datetime(["2019-12-31", "2020-03-31"]))
    release = pd.Series(pd.to_datetime(["2020-01-17", "2020-04-17"]), index=values.index)
    aligned = odds._pit_align(values, release, cal)
    assert pd.isna(aligned.loc[pd.Timestamp("2019-12-31")])
    assert aligned.loc[pd.Timestamp("2020-01-31")] == 6.0
    assert aligned.loc[pd.Timestamp("2020-03-31")] == 6.0  # 4/17 才发布，3 月不可见
    assert aligned.loc[pd.Timestamp("2020-04-30")] == -6.8


def test_coverage_table_reports_gap_intervals() -> None:
    inputs = _full_inputs()
    balance = inputs.series["margin_balance"].copy()
    hole = (balance.index >= pd.Timestamp("2018-01-31")) & (balance.index <= pd.Timestamp("2018-06-30"))
    balance[hole] = np.nan
    inputs.series["margin_balance"] = balance.dropna()

    scores = odds.compute_indicators(inputs)
    rows = {row["key"]: row for row in odds.coverage_table(scores, inputs.calendar)}
    row = rows["l1_margin_yoy"]
    assert row["gaps"], "缺 6 个月原始数据必须体现为缺失区间"
    assert max(gap["months"] for gap in row["gaps"]) >= 6
    # 缺一条腿 → 杠杆维度整段不可用 → 合成读数在该区间为 NaN（严格口径不做归一化）
    built = odds.build_composite(scores, inputs.calendar)
    assert pd.isna(built["composite"].loc[pd.Timestamp("2018-03-31")])
    assert built["dim_status"]["leverage"]["complete"] is False


def test_threshold_baselines_expose_two_calibers_and_no_lookahead() -> None:
    cal = _calendar(200)
    rng = np.random.default_rng(9)
    composite = pd.Series(np.clip(rng.normal(0.5, 0.15, len(cal)), 0.01, 0.99), index=cal)
    ret = pd.Series(rng.normal(0.005, 0.06, len(cal)), index=cal)

    result = odds.threshold_baselines(composite, ret)
    assert result["in_sample"]["p25"] < result["in_sample"]["p75"]
    assert set(result["zones"]["12m"]) == {"in_sample_thresholds", "walk_forward_rank"}

    # 未来值改动不影响历史走步分位
    changed = composite.copy()
    changed.iloc[150:] = 0.99
    assert odds._expanding_ecdf(composite).iloc[:150].equals(odds._expanding_ecdf(changed).iloc[:150])


def test_threshold_baselines_refuse_short_sample() -> None:
    cal = _calendar(20)
    composite = pd.Series(0.5, index=cal)
    result = odds.threshold_baselines(composite, pd.Series(0.01, index=cal))
    assert result["in_sample"]["p25"] is None
    assert "note" in result


def test_proxy_branch_is_separately_labelled(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(odds_proxy, "OUT_DIR", tmp_path)
    rng = np.random.default_rng(13)
    cal = _calendar(160)
    cs300 = pd.DataFrame(
        {
            "date": cal,
            "close": np.cumprod(1 + rng.normal(0.004, 0.06, len(cal))) * 3000,
            "pe": 12 + 3 * np.sin(np.linspace(0, 6 * np.pi, len(cal))),
        }
    )
    panels = Panels(
        sw=pd.DataFrame(),
        sw_first=pd.Series(dtype="datetime64[ns]"),
        cs={"000300": cs300},
        cs_ret={},
        cs_first={},
        treasury=pd.DataFrame({"date": cal, "cn2y": 3.0, "cn10y": 3.0}),
        ret=pd.DataFrame({"cs:000300": rng.normal(0.005, 0.06, len(cal))}, index=cal),
        all_dates=cal,
    )
    margin = pd.DataFrame(
        {
            "date": cal,
            "margin_balance": 8000 * np.cumprod(1 + rng.normal(0.01, 0.05, len(cal))),
            "avg_guarantee_ratio": 250 + 20 * np.sin(np.linspace(0, 5 * np.pi, len(cal))),
        }
    ).set_index("date")
    store = SimpleNamespace(market=SimpleNamespace(load_frame=lambda dataset, ref="": margin))

    payload = odds_proxy.run_odds_proxy_research({"meta": {"version": "test"}}, panels, store)
    assert payload["caliber"] == "proxy-experiment"
    assert (tmp_path / "odds_proxy_research.md").exists()
    assert not (tmp_path / "odds_research.md").exists()
    # 代理分支必须显式声明「已归一化」，且不与严格口径产物混用文件名
    assert payload["coverage_latest"] <= 1.0
