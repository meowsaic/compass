from __future__ import annotations

import sqlite3
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from compass.domain.types import Panels
from compass.research import odds, odds_data, odds_proxy


def _calendar(months: int = 240, start: str = "2005-01-31") -> pd.DatetimeIndex:
    return pd.date_range(start, periods=months, freq="ME")


def _full_inputs(months: int = 240) -> odds.RawInputs:
    """合成输入：只为验证计算路径与时点口径，不代表任何真实结论。"""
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
            "gdp_ttm": pd.Series(100000 + 800 * np.arange(n), index=cal),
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


def _panels(cal: pd.DatetimeIndex, margin: pd.DataFrame | None = None) -> tuple[object, Panels]:
    rng = np.random.default_rng(17)
    ret = pd.Series(rng.normal(0.005, 0.06, len(cal)), index=cal)
    cs300 = pd.DataFrame(
        {
            "date": cal,
            "close": np.cumprod(1 + ret.to_numpy()) * 3000,
            "pe": 12 + 3 * np.sin(np.linspace(0, 6 * np.pi, len(cal))),
        }
    )
    panels = Panels(
        sw=pd.DataFrame(),
        sw_first=pd.Series(dtype="datetime64[ns]"),
        cs={"000300": cs300},
        cs_ret={},
        cs_first={},
        treasury=pd.DataFrame({"date": cal, "cn2y": 2.5, "cn10y": 3.0}),
        ret=pd.DataFrame({"cs:000300": ret}),
        all_dates=cal,
    )
    store = SimpleNamespace(
        market=SimpleNamespace(
            load_frame=lambda dataset, ref="": margin if (dataset == "margin" and margin is not None) else pd.DataFrame(),
            load_series=lambda dataset, ref=None, with_release=False, **kwargs: pd.DataFrame(
                columns=["dataset", "ref", "date", "field", "value", "available_date"]
            ),
        )
    )
    return store, panels


def _margin_frame(cal: pd.DatetimeIndex) -> pd.DataFrame:
    rng = np.random.default_rng(19)
    md = pd.date_range("2012-09-30", cal.max(), freq="ME")
    return pd.DataFrame(
        {
            "date": md,
            "margin_balance": 8000 * np.cumprod(1 + rng.normal(0.01, 0.05, len(md))),
            "avg_guarantee_ratio": 250 + 20 * np.sin(np.linspace(0, 5 * np.pi, len(md))),
        }
    ).set_index("date")


# ---------------------------------------------------------------------------
# 规格与审计
# ---------------------------------------------------------------------------


def test_spec_covers_fourteen_indicators_with_page_and_formula() -> None:
    assert len(odds.SPEC) == 14
    counts = {dim: sum(1 for i in odds.SPEC if i.dim == dim) for dim in odds.DIM_ORDER}
    assert counts == {"valuation": 4, "equity_bond": 2, "sentiment": 4, "leverage": 2, "risk": 2}
    for item in odds.SPEC:
        assert item.page.startswith("p."), item.key
        assert item.formula and item.source and item.release_lag, item.key
        assert item.direction in (1, -1), item.key
        assert item.caliber in ("exact", "proxy", "missing"), item.key
        if item.caliber == "missing":
            assert item.reason, f"{item.key} 缺数据必须给出原因"
    assert len({i.key for i in odds.SPEC}) == 14


def test_audit_covers_every_indicator_and_every_risk_has_mitigation() -> None:
    scopes = {item.scope for item in odds.AUDIT}
    assert "*" in scopes
    assert {item.key for item in odds.SPEC} <= scopes
    for item in odds.AUDIT:
        assert item.risk and item.mitigation and item.residual, item.scope
        # 残留状态必须是三态之一，括号里可以写补充说明
        assert item.residual.split("（")[0] in ("已消除", "依赖保守滞后", "仍不可用"), item.residual


# ---------------------------------------------------------------------------
# 严格口径：缺数据必须 NaN，不得用代理顶替
# ---------------------------------------------------------------------------


def test_strict_path_returns_nan_when_data_missing() -> None:
    scores = odds.compute_indicators(_repo_inputs())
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


def test_no_proxy_substitution_even_when_rate_and_equity_available() -> None:
    scores = odds.compute_indicators(_repo_inputs())
    # 10Y 已入库、沪深300 收益也有，但 ERP 分母必须是万得全A PE，波动率必须是全A 指数
    assert scores["b1_erp_spread"].isna().all()
    assert scores["r1_vol_spread"].isna().all()
    assert scores["r2_equity_vol_3y"].isna().all()


def test_composite_requires_all_five_dimensions() -> None:
    cal = _calendar()
    built = odds.build_composite(odds.compute_indicators(_repo_inputs()), cal)
    assert built["composite"].isna().all()
    coverage = built["coverage"].dropna()
    assert coverage.iloc[-1] == 0.2
    assert set(coverage.unique().tolist()) <= {0.0, 0.2}

    full = odds.build_composite(odds.compute_indicators(_full_inputs()), cal)
    valid = full["composite"].dropna()
    assert len(valid) > 100
    assert valid.between(0, 1).all()
    assert full["coverage"].reindex(valid.index).unique().tolist() == [1.0]


# ---------------------------------------------------------------------------
# 时点可得性
# ---------------------------------------------------------------------------


def test_gdp_is_aligned_by_release_date_not_period_end() -> None:
    cal = pd.date_range("2019-12-31", "2020-06-30", freq="ME")
    values = pd.Series([6.0, -6.8], index=pd.to_datetime(["2019-12-31", "2020-03-31"]))
    release = pd.Series(pd.to_datetime(["2020-01-17", "2020-04-17"]), index=values.index)
    aligned = odds._pit_align(values, release, cal)
    assert pd.isna(aligned.loc[pd.Timestamp("2019-12-31")])
    assert aligned.loc[pd.Timestamp("2020-01-31")] == 6.0
    assert aligned.loc[pd.Timestamp("2020-03-31")] == 6.0  # 4/17 才发布，3 月不可见
    assert aligned.loc[pd.Timestamp("2020-04-30")] == -6.8


def test_conservative_lag_pushes_availability_forward(monkeypatch) -> None:
    cal = pd.date_range("2020-01-31", "2020-05-31", freq="ME")
    s = pd.Series(1.0, index=pd.to_datetime(["2020-01-31", "2020-02-29", "2020-03-31"]))
    # T+1：1 月末的值到 2 月才可用
    aligned = odds._pit_series(s, cal, "margin_balance")
    assert pd.isna(aligned.loc[pd.Timestamp("2020-01-31")])
    assert aligned.loc[pd.Timestamp("2020-02-29")] == 1.0
    # 月度统计类（35 天保守滞后）：1 月末的值要到 3 月末才可用。
    # 现行数据源已带 release_date，这里用临时滞后项验证机制本身仍然生效。
    monkeypatch.setattr(odds, "LAG_DAYS", {**odds.LAG_DAYS, "slow_key": 35})
    slow = odds._pit_series(s, cal, "slow_key")
    assert pd.isna(slow.loc[pd.Timestamp("2020-02-29")])
    assert slow.loc[pd.Timestamp("2020-03-31")] == 1.0


def test_tampering_future_data_does_not_change_history() -> None:
    """篡改未来：把 t 之后的输入全部改掉，t 及以前的得分必须逐月相同。"""
    inputs = _full_inputs()
    cut = inputs.calendar[150]
    tampered = _full_inputs()
    for key, s in tampered.series.items():
        changed = s.copy()
        changed.loc[changed.index > cut] = changed.loc[changed.index > cut] * 3 + 100
        tampered.series[key] = changed

    base = odds.compute_indicators(inputs)
    after = odds.compute_indicators(tampered)
    for key in base:
        pd.testing.assert_series_equal(
            base[key].loc[:cut], after[key].loc[:cut], check_names=False, obj=f"{key} 历史被未来数据污染"
        )


def test_truncating_future_data_does_not_change_history() -> None:
    """截断未来：只用 ≤t 的输入重算，t 及以前的得分必须完全相同。"""
    inputs = _full_inputs()
    cut = inputs.calendar[150]
    truncated = odds.RawInputs(calendar=inputs.calendar.copy())
    truncated.series = {k: s.loc[:cut] for k, s in inputs.series.items()}

    base = odds.compute_indicators(inputs)
    short = odds.compute_indicators(truncated)
    for key in base:
        pd.testing.assert_series_equal(
            base[key].loc[:cut], short[key].loc[:cut], check_names=False, obj=f"{key} 截断后历史不一致"
        )


def test_pit_thresholds_use_only_past_and_change_with_new_data() -> None:
    cal = _calendar(180)
    rng = np.random.default_rng(7)
    composite = pd.Series(np.clip(rng.normal(0.5, 0.12, len(cal)), 0.05, 0.95), index=cal)
    composite.iloc[-1] = 0.15
    ret = pd.Series(rng.normal(0.005, 0.06, len(cal)), index=cal)

    base = odds.pit_thresholds(composite, ret)
    assert base["caliber"] == odds.MODE_PIT

    # 篡改未来：末尾 40 个月改高，历史扩展阈值必须逐月相同
    changed = composite.copy()
    changed.iloc[-40:] = 0.95
    after = odds.pit_thresholds(changed, ret)
    q25_base = composite.expanding(min_periods=36).quantile(0.25)
    q25_changed = changed.expanding(min_periods=36).quantile(0.25)
    pd.testing.assert_series_equal(q25_base.iloc[:140], q25_changed.iloc[:140])
    assert base["latest_rank"] < 0.2 < after["latest_rank"]


def test_default_entry_does_not_call_article_replication(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(odds, "OUT_DIR", tmp_path)  # 测试不得写入仓库的 文档/研究
    cal = _calendar(160)
    store, panels = _panels(cal, _margin_frame(cal))

    def boom(*args, **kwargs):  # pragma: no cover - 只要被调用就失败
        raise AssertionError("默认入口不得调用 article_replication 口径")

    monkeypatch.setattr(odds, "article_replication_baseline", boom)
    payload = odds.run_odds_research({"meta": {"version": "test"}}, panels, store)
    assert payload["caliber_mode"] == odds.MODE_PIT
    assert payload["evaluable"] is True
    assert "article_replication" not in payload["thresholds"]
    assert payload["thresholds"]["point_in_time"]["caliber"] == odds.MODE_PIT


def test_article_replication_is_explicit_and_warned(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(odds, "OUT_DIR", tmp_path)
    cal = _calendar(160)
    store, panels = _panels(cal, _margin_frame(cal))
    payload = odds.run_odds_research({"meta": {"version": "test"}}, panels, store, mode=odds.MODE_ARTICLE)
    assert payload["caliber_mode"] == odds.MODE_ARTICLE
    assert payload["evaluable"] is False
    assert "lookahead_warning" in payload["thresholds"]["article_replication"]
    with pytest.raises(ValueError):
        odds.run_odds_research({"meta": {}}, panels, store, mode="whatever")


def test_weights_are_fixed_by_article() -> None:
    assert odds.DIM_WEIGHT == 0.20
    assert len(odds.DIM_ORDER) == 5
    assert abs(odds.DIM_WEIGHT * len(odds.DIM_ORDER) - 1.0) < 1e-12
    # 可调参数只有窗口类，不允许出现权重项
    assert set(odds.PARAMS) == {"min_months", "detrend_window", "vol_window"}


def test_sensitivity_only_variates_implementation_params() -> None:
    rows = odds.sensitivity_table(_full_inputs())
    assert len(rows) == len(odds.PARAM_GRID["min_months"]) * len(odds.PARAM_GRID["detrend_window"])
    for row in rows:
        assert set(row) == {"min_months", "detrend_window", "composite_periods", "latest_score", "coverage_latest"}
        assert "weight" not in row


# ---------------------------------------------------------------------------
# 覆盖率与缺口
# ---------------------------------------------------------------------------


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
    assert max(gap["periods"] for gap in row["gaps"]) >= 6
    built = odds.build_composite(scores, inputs.calendar)
    assert pd.isna(built["composite"].loc[pd.Timestamp("2018-03-31")])
    assert built["dim_status"]["leverage"]["complete"] is False


def test_short_sample_refuses_zone_stats() -> None:
    cal = _calendar(20)
    composite = pd.Series(0.5, index=cal)
    result = odds.pit_thresholds(composite, pd.Series(0.01, index=cal))
    assert "note" in result and not result["zones"]


# ---------------------------------------------------------------------------
# 代理分支隔离
# ---------------------------------------------------------------------------


def test_proxy_branch_is_separately_labelled(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(odds_proxy, "OUT_DIR", tmp_path)
    cal = _calendar(160)
    store, panels = _panels(cal, _margin_frame(cal))
    payload = odds_proxy.run_odds_proxy_research({"meta": {"version": "test"}}, panels, store)
    assert payload["caliber"] == "proxy-experiment"
    assert (tmp_path / "odds_proxy_research.md").exists()
    assert not (tmp_path / "odds_research.md").exists()
    assert payload["baselines"]["caliber"] == odds.MODE_PIT  # 代理分支也用扩展分位


# ---------------------------------------------------------------------------
# 本地运行包：模板 / CSV 导入 / DB 覆盖率
# ---------------------------------------------------------------------------


def _write_csv(path, rows, header="date,value"):
    text = "# 测试夹具（非真实数据）\n" + header + "\n" + "\n".join(rows) + "\n"
    path.write_text(text, encoding="utf-8")


def _fill_full_dir(target, months: int = 240, start: str = "2005-01-31") -> None:
    """写一整套满足 14 项指标的 CSV，用于验证 data_dir 合并路径（合成数据）。"""
    target.mkdir(parents=True, exist_ok=True)
    cal = _calendar(months, start=start)
    rng = np.random.default_rng(23)
    n = len(cal)
    easy = {
        "pe_all_a": 12 + 4 * np.sin(np.linspace(0, 8 * np.pi, n)),
        "total_mcap": 30 + np.linspace(0, 40, n),
        "pb_median": 2.5 + 1.0 * np.sin(np.linspace(0, 7 * np.pi, n)),
        "broken_net": 5 + 3 * np.cos(np.linspace(0, 7 * np.pi, n)),
        "dy_all_a": 2.2 + 0.5 * np.sin(np.linspace(0, 5 * np.pi, n)),
        "breadth_pct": np.clip(rng.normal(0.5, 0.2, n), 0, 1),
        "index_drawdown": rng.uniform(-0.2, 0.02, n),
        "concentration": 0.3 + 0.1 * np.sin(np.linspace(0, 6 * np.pi, n)),
        "turnover": 1.5 + 0.6 * np.cos(np.linspace(0, 6 * np.pi, n)),
        "fund_issuance": 500 + 200 * np.sin(np.linspace(0, 8 * np.pi, n)),
        "equity_ret_all_a": rng.normal(0.006, 0.06, n),
        "bond_ret": rng.normal(0.003, 0.005, n),
    }
    for key, values in easy.items():
        rows = [f"{d.date()},{float(v):.6f}" for d, v in zip(cal, values, strict=False)]
        _write_csv(target / f"{key}.csv", rows)
    gdp_rows = [
        f"{d.date()},{float(8 + 2 * np.sin(i / 12)):.4f},{(d + pd.Timedelta(days=20)).date()}"
        for i, d in enumerate(cal)
    ]
    _write_csv(target / "gdp_yoy.csv", gdp_rows, header="date,value,release_date")
    ttm_rows = [f"{d.date()},{100000 + 500 * i:.4f}" for i, d in enumerate(cal)]
    _write_csv(target / "gdp_ttm.csv", ttm_rows)


def test_templates_are_empty_and_documented(tmp_path) -> None:
    paths = odds_data.write_templates(tmp_path)
    names = {p.name for p in paths}
    for key in odds_data.template_keys():
        assert f"{key}.csv" in names
    assert "_序列规格.csv" in names
    for key in odds_data.template_keys():
        text = (tmp_path / f"{key}.csv").read_text(encoding="utf-8")
        body = [line for line in text.splitlines() if line and not line.startswith("#")]
        assert body[0].startswith("date,value"), key
        assert len(body) == 1, f"{key} 模板不得包含数据行"
        assert "单位" in text, key
        assert "禁止填 0" in text, key


def test_import_keeps_nan_and_parses_dates(tmp_path) -> None:
    _write_csv(
        tmp_path / "pe_all_a.csv",
        ["2020-01-31,12.5", "2020-02-29,", "2020-03-31,13.1"],
    )
    result = odds_data.import_dir(tmp_path)
    series = result.series["pe_all_a"]
    assert len(series) == 3
    assert pd.isna(series.loc[pd.Timestamp("2020-02-29")])  # 空值仍是 NaN，没有被填 0
    assert series.loc[pd.Timestamp("2020-01-31")] == 12.5
    assert int(series.notna().sum()) == 2


def test_import_missing_column_raises(tmp_path) -> None:
    _write_csv(tmp_path / "pe_all_a.csv", ["2020-01-31"], header="value")
    with pytest.raises(odds_data.OddsDataError, match="缺少必需列"):
        odds_data.import_dir(tmp_path)


def test_import_missing_date_raises(tmp_path) -> None:
    (tmp_path / "pe_all_a.csv").write_text("date,value\nnot-a-date,12.0\n", encoding="utf-8")
    with pytest.raises(odds_data.OddsDataError, match="日期无法解析"):
        odds_data.import_dir(tmp_path)


def test_gdp_without_release_column_raises(tmp_path) -> None:
    cal = _calendar(60)
    rows = [f"{d.date()},{7.0 + i * 0.01:.4f}" for i, d in enumerate(cal)]
    _write_csv(tmp_path / "gdp_yoy.csv", rows, header="date,value")
    with pytest.raises(odds_data.OddsDataError, match="release_date"):
        odds_data.import_dir(tmp_path)


def test_gdp_with_empty_release_dates_is_unusable(tmp_path) -> None:
    cal = _calendar(60)
    rows = [f"{d.date()},{7.0 + i * 0.01:.4f}," for i, d in enumerate(cal)]
    _write_csv(tmp_path / "gdp_yoy.csv", rows, header="date,value,release_date")
    base = odds.RawInputs(calendar=cal)
    merged = odds_data.merge_inputs(base, odds_data.import_dir(tmp_path))
    assert merged.get("gdp_yoy") is None
    assert "release_date" in merged.reasons["gdp_yoy"]


def test_gdp_with_release_date_uses_pit_alignment(tmp_path) -> None:
    cal = _calendar(6, start="2020-01-31")
    rows = [
        "2020-01-31,6.0,2020-02-20",
        "2020-02-29,5.5,2020-03-20",
    ]
    _write_csv(tmp_path / "gdp_yoy.csv", rows, header="date,value,release_date")
    base = odds.RawInputs(calendar=cal)
    merged = odds_data.merge_inputs(base, odds_data.import_dir(tmp_path))
    aligned = merged.get("gdp_yoy")
    assert aligned is not None
    assert pd.isna(aligned.loc[pd.Timestamp("2020-01-31")])  # 2/20 才发布
    assert aligned.loc[pd.Timestamp("2020-02-29")] == 6.0
    assert aligned.loc[pd.Timestamp("2020-03-31")] == 5.5


def test_check_db_coverage_reads_observations(tmp_path) -> None:
    db = tmp_path / "compass.db"
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE observations (dataset TEXT, ref TEXT, date TEXT, field TEXT, value REAL)")
    rows = [
        ("margin", "", "2012-09-28", "margin_balance", 7000.0),
        ("margin", "", "2013-01-31", "margin_balance", 7200.0),
        ("margin", "", "2013-01-31", "avg_guarantee_ratio", 250.0),
        ("treasury_long", "", "2013-01-31", "cn10y", 3.5),
    ]
    conn.executemany("INSERT INTO observations VALUES (?,?,?,?,?)", rows)
    conn.commit()
    conn.close()

    coverage = odds_data.check_db_coverage(db)
    assert coverage["exists"] is True
    by_key = {row["key"]: row for row in coverage["rows"]}
    assert by_key["margin_balance"]["rows"] == 2
    assert by_key["margin_balance"]["first"] == "2012-09-28"
    assert by_key["margin_balance"]["last"] == "2013-01-31"
    assert by_key["guarantee_ratio"]["rows"] == 1
    assert by_key["cn10y"]["months"] == 1

    missing = odds_data.check_db_coverage(tmp_path / "nope.db")
    assert missing["exists"] is False and "不存在" in missing["error"]


def test_indicator_availability_tracks_missing_inputs() -> None:
    rows = {row["key"]: row for row in odds_data.indicator_availability({"cn10y"})}
    assert rows["b1_erp_spread"]["missing"] == ["pe_all_a"]
    assert rows["b1_erp_spread"]["computable"] is False
    assert rows["l1_margin_yoy"]["computable"] is False
    assert rows["b2_dy_spread"]["missing"] == ["dy_all_a"]

    full = {"cn10y", "pe_all_a", "gdp_yoy", "gdp_ttm", "total_mcap", "pb_median", "broken_net",
            "dy_all_a", "breadth_pct", "index_drawdown", "concentration", "turnover",
            "fund_issuance", "margin_balance", "guarantee_ratio",
            "equity_ret_all_a", "bond_ret"}
    assert all(row["computable"] for row in odds_data.indicator_availability(full))


def test_data_dir_merges_csv_and_keeps_point_in_time(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(odds, "OUT_DIR", tmp_path / "out")
    cal = _calendar(240)
    store, panels = _panels(cal, _margin_frame(cal))
    data_dir = tmp_path / "data"
    _fill_full_dir(data_dir, months=240)

    payload = odds.run_odds_research(
        {"meta": {"version": "test"}}, panels, store, data_dir=str(data_dir)
    )
    assert payload["caliber_mode"] == odds.MODE_PIT
    assert payload["evaluable"] is True
    assert payload["data_dir"] == str(data_dir)
    assert payload["coverage"]["usable"] == 14
    assert payload["coverage"]["composite_latest"] == 1.0
    assert payload["data_dir"] is not None
    assert "gdp_yoy" not in payload["input_reasons"]


def test_data_dir_does_not_fill_missing_series(tmp_path, monkeypatch) -> None:
    """只给一个 CSV，其余仍必须是 NaN（不得因为「有数据目录」就放宽）。"""
    monkeypatch.setattr(odds, "OUT_DIR", tmp_path / "out")
    cal = _calendar(160)
    store, panels = _panels(cal, _margin_frame(cal))
    data_dir = tmp_path / "partial"
    data_dir.mkdir()
    rows = [f"{d.date()},{12.0 + i * 0.01:.4f}" for i, d in enumerate(_calendar(120, start="2012-01-31"))]
    _write_csv(data_dir / "pe_all_a.csv", rows)

    payload = odds.run_odds_research(
        {"meta": {"version": "test"}}, panels, store, data_dir=str(data_dir)
    )
    # 只补 pe 仍不够：ERP 要 84 个月剔趋势，而面板到 2018-04 只覆盖 76 个月，
    # 因此可算项仍只有 l1、l2，其余必须缺失（不得因为「有数据目录」就放宽）。
    assert payload["coverage"]["usable"] == 2
    assert payload["coverage"]["composite_latest"] == 0.2
    assert "b1_erp_spread" in payload["coverage"]["missing_keys"]
    assert "v1_macro_pe_deviation" in payload["coverage"]["missing_keys"]
