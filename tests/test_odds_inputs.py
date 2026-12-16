"""综合赔率新增输入源与 release_date / partial 合成的离线测试（不联网）。"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from compass.research import odds
from compass.sources import fund_issuance, macro_cn, market_monthly, market_snapshot
from compass.storage.repositories import Store


def _store(tmp_path) -> Store:
    store = Store(tmp_path / "test.db")
    store.init()
    return store


# ---------------------------------------------------------------------------
# 数据结构：observations.release_date
# ---------------------------------------------------------------------------


def test_release_date_roundtrip(tmp_path) -> None:
    store = _store(tmp_path)
    frame = pd.DataFrame(
        {
            "date": ["2020-03-31", "2020-06-30"],
            "value": [1.0, 2.0],
            "release_date": ["2020-04-20", "2020-07-20"],
        }
    )
    store.market.upsert_series("macro_cn", "", frame, ["value"], name="测试")
    long = store.market.load_series("macro_cn", with_release=True)
    assert list(long["available_date"].dt.strftime("%Y-%m-%d")) == ["2020-04-20", "2020-07-20"]
    plain = store.market.load_series("macro_cn")
    assert "available_date" not in plain.columns


def test_release_date_defaults_to_observation_date(tmp_path) -> None:
    store = _store(tmp_path)
    frame = pd.DataFrame({"date": ["2020-03-31"], "value": [1.0]})
    store.market.upsert_series("macro_cn", "", frame, ["value"], name="测试")
    long = store.market.load_series("macro_cn", with_release=True)
    assert long["available_date"].iloc[0] == long["date"].iloc[0]


# ---------------------------------------------------------------------------
# GDP：单季差分、名义同比、TTM、发布日
# ---------------------------------------------------------------------------


def test_gdp_parse_nominal_yoy_and_ttm() -> None:
    raw = pd.DataFrame(
        {
            "季度": [
                "2020年第1季度",
                "2020年第1-2季度",
                "2020年第1-3季度",
                "2020年第1-4季度",
                "2021年第1季度",
            ],
            "国内生产总值-绝对值": [200000, 400000, 600000, 1000000, 220000],
            "国内生产总值-同比增长": [6.0, 5.5, 5.0, 4.5, 7.0],
        }
    )
    out = macro_cn.parse_gdp(raw)
    assert len(out) == 5
    q2 = out[out["date"] == pd.Timestamp("2020-06-30")].iloc[0]
    assert q2["gdp_level"] == 200000  # 累计差分
    q4 = out[out["date"] == pd.Timestamp("2020-12-31")].iloc[0]
    assert q4["gdp_level"] == 400000
    assert q4["gdp_ttm"] == 1000000  # 四个单季之和
    assert q4["release_date"] == pd.Timestamp("2021-01-20")  # 季度末+20天
    latest = out.iloc[-1]
    assert abs(latest["gdp_yoy_nominal"] - 10.0) < 1e-9  # 220000/200000-1


def test_gdp_parse_rejects_empty() -> None:
    with pytest.raises(RuntimeError):
        macro_cn.parse_gdp(pd.DataFrame())


# ---------------------------------------------------------------------------
# 股市月报：两市合计、换手率、发布日
# ---------------------------------------------------------------------------


def test_market_monthly_parse_and_release_lag() -> None:
    raw = pd.DataFrame(
        {
            "数据日期": ["2026年10月份", "2026年11月份", "2026年12月份"],
            "市价总值-上海": [100.0, 110.0, np.nan],
            "市价总值-深圳": [50.0, 55.0, np.nan],
            "成交金额-上海": [10.0, 11.0, np.nan],
            "成交金额-深圳": [5.0, 6.0, np.nan],
            "发行总股本-上海": [1.0, 1.0, np.nan],
            "发行总股本-深圳": [1.0, 1.0, np.nan],
        }
    )
    out = market_monthly.parse_market_monthly(raw)
    assert len(out) == 2  # 未结束月份（市值为空）被剔除
    first = out.iloc[0]
    assert first["date"] == pd.Timestamp("2026-10-31")
    assert first["total_mcap"] == 150.0
    assert abs(first["turnover_mcap"] - 15.0 / 150.0) < 1e-12
    assert first["release_date"] == pd.Timestamp("2026-12-05")


# ---------------------------------------------------------------------------
# 基金发行：按成立日期归月、权益类子口径
# ---------------------------------------------------------------------------


def test_fund_issuance_aggregates_by_found_date() -> None:
    raw = pd.DataFrame(
        {
            "成立日期": ["2026-01-05", "2026-01-20", "2026-02-03"],
            "募集份额": [10.0, 20.0, 5.0],
            "基金类型": ["股票型", "债券型", "混合型"],
        }
    )
    out = fund_issuance.parse_fund_issuance(raw, today="2026-12-17")
    jan = out[out["date"] == pd.Timestamp("2026-01-31")].iloc[0]
    assert jan["shares_all"] == 30.0
    assert jan["shares_equity"] == 10.0
    assert jan["count_equity"] == 1
    assert jan["release_date"] == pd.Timestamp("2026-02-01")
    assert jan["release_date"] > jan["date"]  # 成立次日可用
    assert not bool(jan["is_partial"])


def test_fund_issuance_incomplete_month_is_partial_and_not_monthend() -> None:
    raw = pd.DataFrame(
        {
            "成立日期": ["2026-11-05", "2026-12-05", "2026-12-10", "2026-12-17"],
            "募集份额": [10.0, 20.0, 30.0, 40.0],
            "基金类型": ["股票型", "股票型", "混合型", "股票型"],
        }
    )
    today = "2026-12-17"
    out = fund_issuance.parse_fund_issuance(raw, today=today)
    nov = out[out["date"] == pd.Timestamp("2026-11-30")].iloc[0]
    assert not bool(nov["is_partial"])
    assert nov["release_date"] == pd.Timestamp("2026-12-01")
    assert nov["release_date"] == nov["date"] + pd.Timedelta(days=1)

    partial = out[out["is_partial"]].iloc[0]
    # 未完成月不打月末标签，且 release_date 不得晚于今天、并严格晚于 date。
    assert partial["date"] == pd.Timestamp("2026-12-10")  # 当天成立记录被忽略
    assert partial["date"] != pd.Timestamp("2026-12-31")
    assert partial["release_date"] == pd.Timestamp(today)
    assert partial["release_date"] <= pd.Timestamp(today)
    assert partial["release_date"] > partial["date"]


def test_fund_issuance_release_date_never_after_today() -> None:
    raw = pd.DataFrame(
        {
            "成立日期": ["2026-12-16", "2026-12-17", "2026-12-18"],
            "募集份额": [5.0, 7.0, 9.0],
            "基金类型": ["股票型", "股票型", "股票型"],
        }
    )
    today = "2026-12-17"
    out = fund_issuance.parse_fund_issuance(raw, today=today)
    assert len(out) == 1
    row = out.iloc[0]
    assert bool(row["is_partial"])
    assert row["shares_all"] == 5.0  # 今天与未来成立记录均未到可用日
    assert row["date"] == pd.Timestamp("2026-12-16")
    assert row["release_date"] == pd.Timestamp(today)
    assert row["release_date"] > row["date"]
    assert row["release_date"] <= pd.Timestamp(today)


def test_fund_issuance_daily_excludes_today_and_release_after_date() -> None:
    raw = pd.DataFrame(
        {
            "成立日期": ["2026-12-16", "2026-12-17"],
            "募集份额": [5.0, 7.0],
            "基金简称": ["基金A", "基金B"],
            "基金类型": ["股票型", "股票型"],
        }
    )
    daily = fund_issuance.parse_fund_issuance_daily(raw, today="2026-12-17")
    assert len(daily) == 1
    row = daily.iloc[0]
    assert row["date"] == pd.Timestamp("2026-12-16")
    assert row["release_date"] == pd.Timestamp("2026-12-17")
    assert row["release_date"] > row["date"]


def test_fund_issuance_refresh_excludes_partial_month_and_future_rows(tmp_path, monkeypatch) -> None:
    import sys
    import types

    store = _store(tmp_path)
    today = pd.Timestamp.now().normalize()
    prev_month_end = (today.replace(day=1) - pd.Timedelta(days=1)).normalize()
    raw = pd.DataFrame(
        {
            "成立日期": [
                (prev_month_end - pd.Timedelta(days=10)).strftime("%Y-%m-%d"),
                prev_month_end.strftime("%Y-%m-%d"),
                today.strftime("%Y-%m-%d"),
            ],
            "募集份额": [10.0, 20.0, 5.0],
            "基金类型": ["股票型", "股票型", "混合型"],
        }
    )
    # 模拟旧版本已写入的未来月末标签，刷新后应被清理。
    future_label = (today.replace(day=1) + pd.offsets.MonthEnd(0)).normalize()
    store.market.upsert_series(
        "fund_issuance", "",
        pd.DataFrame({"date": [future_label], "shares_equity": [999.0]}),
        ["shares_equity"],
    )
    monkeypatch.setitem(
        sys.modules, "akshare",
        types.SimpleNamespace(fund_new_found_em=lambda: raw),
    )
    count = fund_issuance.refresh(store)
    assert count == 3  # 仅完整月写入，3 个字段 × 1 个完整月
    frame = store.market.load_frame("fund_issuance", "")
    assert frame.index.max() == prev_month_end
    long = store.market.load_series("fund_issuance", "", with_release=True)
    assert (long["date"] <= today).all()
    assert (long["available_date"] <= today).all()
    assert not (long["date"] > today).any()
    assert (long["available_date"] > long["date"]).all()


def test_fund_issuance_refresh_cleans_current_month_on_month_end(tmp_path, monkeypatch) -> None:
    import sys
    import types

    store = _store(tmp_path)
    current = pd.Timestamp("2026-12-31")
    monkeypatch.setattr(fund_issuance, "_resolve_today", lambda today=None: current)
    # 旧版本留下的当月月末标签即使等于今天也必须清理（当前月未完成）。
    store.market.upsert_series(
        "fund_issuance", "",
        pd.DataFrame({"date": ["2026-11-30", "2026-12-31"], "shares_equity": [100.0, 999.0]}),
        ["shares_equity"],
    )
    store.market.upsert_series(
        "fund_issuance_daily", "",
        pd.DataFrame({"date": ["2026-12-30", "2026-12-31", "2027-01-05"], "shares_equity": [1.0, 2.0, 3.0]}),
        ["shares_equity"],
    )
    raw = pd.DataFrame(
        {
            "成立日期": ["2026-11-05", "2026-11-20", "2026-12-10"],
            "募集份额": [10.0, 20.0, 5.0],
            "基金类型": ["股票型", "股票型", "混合型"],
        }
    )
    monkeypatch.setitem(
        sys.modules, "akshare",
        types.SimpleNamespace(fund_new_found_em=lambda: raw),
    )
    fund_issuance.refresh(store)
    frame = store.market.load_frame("fund_issuance", "")
    assert frame.index.max() == pd.Timestamp("2026-11-30")
    daily = store.market.load_frame("fund_issuance_daily", "")
    assert list(pd.to_datetime(daily.index).strftime("%Y-%m-%d")) == ["2026-12-30"]


def test_fund_issuance_cleanup_exception_is_wrapped(tmp_path, monkeypatch) -> None:
    store = _store(tmp_path)

    def cleanup_boom(*args, **kwargs):
        raise RuntimeError("db locked")

    monkeypatch.setattr(fund_issuance, "_cleanup_local_stale", cleanup_boom)
    with pytest.raises(RuntimeError, match="基金发行"):
        fund_issuance.refresh(store)


def test_fund_issuance_cleans_before_akshare_import_unavailable(tmp_path, monkeypatch) -> None:
    import sys

    store = _store(tmp_path)
    current = pd.Timestamp("2026-12-17")
    monkeypatch.setattr(fund_issuance, "_resolve_today", lambda today=None: current)
    store.market.upsert_series(
        "fund_issuance", "",
        pd.DataFrame({"date": ["2026-11-30", "2026-12-31"], "shares_equity": [100.0, 999.0]}),
        ["shares_equity"],
    )
    store.market.upsert_series(
        "fund_issuance_daily", "",
        pd.DataFrame({"date": ["2026-12-16", "2026-12-17"], "shares_equity": [1.0, 2.0]}),
        ["shares_equity"],
    )
    monkeypatch.setitem(sys.modules, "akshare", None)
    with pytest.raises(RuntimeError, match="基金发行"):
        fund_issuance.refresh(store)
    frame = store.market.load_frame("fund_issuance", "")
    assert frame.index.max() == pd.Timestamp("2026-11-30")
    daily = store.market.load_frame("fund_issuance_daily", "")
    assert list(pd.to_datetime(daily.index).strftime("%Y-%m-%d")) == ["2026-12-16"]


def test_fund_issuance_backfill_cleans_daily_future_before_scrape(tmp_path, monkeypatch) -> None:
    store = _store(tmp_path)
    current = pd.Timestamp("2026-12-17")
    monkeypatch.setattr(fund_issuance, "_resolve_today", lambda today=None: current)
    store.market.upsert_series(
        "fund_issuance_daily", "",
        pd.DataFrame({
            "date": ["2026-12-16", "2026-12-17", "2026-12-18"],
            "shares_equity": [1.0, 2.0, 3.0],
        }),
        ["shares_equity"],
    )

    def boom(**kwargs):
        raise RuntimeError("network down")

    monkeypatch.setattr(fund_issuance, "scrape_f10_equity", boom)
    with pytest.raises(RuntimeError, match="network down"):
        fund_issuance.backfill_daily_history(store)
    daily = store.market.load_frame("fund_issuance_daily", "")
    assert list(pd.to_datetime(daily.index).strftime("%Y-%m-%d")) == ["2026-12-16"]


def test_fund_issuance_refresh_cleans_local_labels_even_when_fetch_fails(tmp_path, monkeypatch) -> None:
    import sys
    import types

    store = _store(tmp_path)
    current = pd.Timestamp("2026-12-17")
    monkeypatch.setattr(fund_issuance, "_resolve_today", lambda today=None: current)
    store.market.upsert_series(
        "fund_issuance", "",
        pd.DataFrame({"date": ["2026-11-30", "2026-12-31", "2027-01-31"], "shares_equity": [100.0, 999.0, 999.0]}),
        ["shares_equity"],
    )
    store.market.upsert_series(
        "fund_issuance_daily", "",
        pd.DataFrame({"date": ["2026-12-16", "2026-12-17", "2026-12-18"], "shares_equity": [1.0, 2.0, 3.0]}),
        ["shares_equity"],
    )

    def boom():
        raise RuntimeError("network down")

    monkeypatch.setitem(sys.modules, "akshare", types.SimpleNamespace(fund_new_found_em=boom))
    with pytest.raises(RuntimeError, match="基金发行"):
        fund_issuance.refresh(store)
    # 抓取失败仍清掉未完成月/未来月，但保留历史完整月。
    frame = store.market.load_frame("fund_issuance", "")
    assert frame.index.max() == pd.Timestamp("2026-11-30")
    daily = store.market.load_frame("fund_issuance_daily", "")
    assert list(pd.to_datetime(daily.index).strftime("%Y-%m-%d")) == ["2026-12-16"]


# ---------------------------------------------------------------------------
# 全市场快照聚合
# ---------------------------------------------------------------------------


def test_market_snapshot_aggregate() -> None:
    raw = pd.DataFrame(
        {
            "涨跌幅": [1.0, -1.0, 0.0, 2.0, -2.0, 5.0],
            "成交额": [100.0, 200.0, 300.0, 400.0, 500.0, 600.0],
            "市净率": [0.8, 1.2, 0.5, -1.0, 2.0, 1.5],
            "换手率": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        }
    )
    metrics = market_snapshot.aggregate_snapshot(raw)
    assert metrics["up_count"] == 3
    assert metrics["down_count"] == 2
    assert metrics["flat_count"] == 1
    assert metrics["breadth_pct"] == 3 / 5
    assert metrics["pb_median"] == 1.2  # 负 PB 不参与
    assert metrics["broken_net_ratio"] == 2 / 5
    # 前 5% 取 max(1, int(6*0.05)) = 1 只，即 600/2100
    assert abs(metrics["concentration"] - 600.0 / 2100.0) < 1e-12
    assert metrics["turnover_median"] == 3.5


def test_market_snapshot_rejects_empty() -> None:
    with pytest.raises(RuntimeError):
        market_snapshot.aggregate_snapshot(pd.DataFrame())


def test_aggregate_universe_uses_tencent_columns() -> None:
    universe = pd.DataFrame(
        {
            "code": ["sz000001", "sz000002", "sh600000", "sh600519"],
            "change_pct": [1.0, -0.5, 2.0, -1.0],
            "amount": [10.0, 20.0, 30.0, 40.0],
            "turnover": [1.0, 2.0, 3.0, 4.0],
            "pe_ttm": [5.0, 8.0, 12.0, 30.0],
            "pb": [0.7, 1.2, 2.5, 8.0],
            "total_mv": [1000.0, 2000.0, 3000.0, 4000.0],
            "float_mv": [800.0, 1500.0, 2500.0, 3500.0],
        }
    )
    metrics = market_snapshot.aggregate_universe(universe)
    assert metrics["up_count"] == 2 and metrics["down_count"] == 2
    assert metrics["breadth_pct"] == 0.5
    assert metrics["pb_median"] == 1.85  # (1.2+2.5)/2
    assert metrics["pe_ttm_median"] == 10.0  # (8+12)/2
    assert metrics["broken_net_ratio"] == 0.25  # 1/4
    assert metrics["total_mcap"] == 10000.0
    assert metrics["float_mcap"] == 8300.0
    assert metrics["amount_total"] == 100.0


# ---------------------------------------------------------------------------
# 日频：ECDF 语义、窗口换算与入口
# ---------------------------------------------------------------------------


def test_expanding_ecdf_matches_bruteforce() -> None:
    values = pd.Series([0.5, np.nan, 0.2, 0.9, 0.4, 0.4, 0.7])
    got = odds._expanding_ecdf(values, min_periods=2)
    expected = []
    seen: list[float] = []
    for value in values:
        if np.isnan(value):
            expected.append(np.nan)
            continue
        seen.append(float(value))
        expected.append(float(np.mean(np.array(seen) <= value)) if len(seen) >= 2 else np.nan)
    for actual, want in zip(got, expected, strict=True):
        if np.isnan(want):
            assert np.isnan(actual)
        else:
            assert actual == want


def test_daily_window_scaling_and_annualization() -> None:
    # 3 年窗口：月频 36 期，日频 36×21=756 期；年化因子 12 vs 252
    assert odds.FREQ_SCALE["daily"] == 21
    assert odds.FREQ_ANNUALIZE["daily"] == 252
    daily_ret = pd.Series(0.01, index=pd.date_range("2020-01-01", periods=300, freq="B"))
    vol = odds._annualized_vol(daily_ret, window=252, annualize=252)
    assert vol.notna().sum() == 300 - 252 + 1
    assert vol.dropna().iloc[0] == 0.0  # 常数收益 → 波动 0


def _daily_store(days: int = 2600) -> object:
    """构造日频输入：000985/两融/国债/中债日频，乐咕与 GDP 低频。

    2600 个交易日 ≈ 10.3 年，足够覆盖「滚动 7 年剔趋势 + 3 年扩展分位」的 ERP 腿。
    """
    from types import SimpleNamespace

    idx = pd.date_range("2019-01-02", periods=days, freq="B").rename("date")
    rng = np.random.default_rng(29)
    close = pd.DataFrame(
        {"close": 3000 * np.cumprod(1 + rng.normal(0.0003, 0.01, days)), "pe": 15.0, "amount": 5000.0},
        index=idx,
    )
    margin = pd.DataFrame(
        {"margin_balance": 8000 * np.cumprod(1 + rng.normal(0.0005, 0.002, days)),
         "avg_guarantee_ratio": 250 + rng.normal(0, 2, days)},
        index=idx,
    )
    bond = pd.DataFrame({"close": 100 * np.cumprod(1 + rng.normal(0.0001, 0.0005, days))}, index=idx)
    months = pd.date_range(idx[0], idx[-1], freq="ME").rename("date")
    lg = pd.DataFrame(
        {"pb_median": 2.5 + 0.5 * np.sin(np.linspace(0, 6, len(months))),
         "pe_ttm_median": 15 + 3 * np.sin(np.linspace(0, 6, len(months))),
         "broken_net_ratio": 0.05 + 0.02 * np.sin(np.linspace(0, 8, len(months))),
         "dy": 2.0 + 0.3 * np.sin(np.linspace(0, 5, len(months)))},
        index=months,
    )
    snap = pd.DataFrame(
        {"breadth_pct": 0.55, "concentration": 0.3, "pb_median": 2.4, "pe_ttm_median": 16.0,
         "amount_total": 4000.0, "float_mcap": 500000.0},
        index=idx[-60:],
    )
    frames = {
        ("cs_index_long", "000985"): close,
        ("margin", ""): margin,
        ("bond_index", ""): bond,
        ("lg_valuation", "all_a"): lg,
        ("market_snapshot", ""): snap,
    }
    quarters = pd.date_range("2018-03-31", idx[-1], freq="QE")
    gdp = pd.DataFrame(
        {
            "field": ["gdp_yoy_nominal"] * len(quarters) + ["gdp_ttm"] * len(quarters),
            "date": list(quarters) * 2,
            "value": [6.0] * len(quarters) + [1_000_000.0] * len(quarters),
            "available_date": list(quarters + pd.Timedelta(days=20)) * 2,
        }
    )
    market = SimpleNamespace(
        load_frame=lambda dataset, ref="": frames.get((dataset, ref), pd.DataFrame()),
        load_series=lambda dataset, ref=None, with_release=False, **kwargs: (
            gdp if dataset == "macro_cn" else pd.DataFrame(columns=["field", "date", "value", "available_date"])
        ),
    )
    return SimpleNamespace(market=market)


def _daily_panels() -> odds.Panels:
    from compass.domain.types import Panels

    cal = pd.date_range("2019-01-31", "2022-06-30", freq="ME")
    treasury = pd.DataFrame({"date": pd.date_range("2019-01-02", "2022-06-30", freq="B"), "cn2y": 2.5, "cn10y": 3.0})
    return Panels(
        sw=pd.DataFrame(),
        sw_first=pd.Series(dtype="datetime64[ns]"),
        cs={},
        cs_ret={},
        cs_first={},
        treasury=treasury,
        ret=pd.DataFrame({"cs:000300": pd.Series(0.005, index=cal)}),
        all_dates=cal,
    )


def test_load_inputs_daily_uses_trading_calendar() -> None:
    inputs = odds.load_inputs(_daily_store(), _daily_panels(), freq="daily")
    assert len(inputs.calendar) == 2600  # 交易日历来自 000985，而不是月历
    ret = inputs.get("equity_ret_all_a")
    assert ret is not None and ret.notna().sum() > 2500  # 日收益，不再按月复利
    pb = inputs.get("pb_median")
    assert pb is not None and pb.notna().sum() > 2500  # 月频 PB 中位数 asof 到每个交易日


def test_run_odds_daily_full_evaluation(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(odds, "OUT_DIR", tmp_path)
    payload = odds.run_odds_research(
        {"meta": {"version": "test"}}, _daily_panels(), _daily_store(), freq="daily"
    )
    assert payload["frequency"] == "daily"
    assert payload["min_periods"] == 36 * 21
    assert payload["thresholds"]["point_in_time"]["kind"] == "full_evaluation"
    assert "zones" in payload["thresholds"]["point_in_time"]
    # 日频下 PB/PE 中位数、破净率、两融、波动等长历史腿应可算（宽度/集中度仅近 60 天）
    assert payload["coverage"]["usable"] >= 9
    assert (tmp_path / "odds_research_daily.md").exists()  # 日频产物与月频分开，避免互相覆盖


def test_run_odds_weekly_smoke(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(odds, "OUT_DIR", tmp_path)
    store, panels = _daily_store(), _daily_panels()
    inputs = odds.load_inputs(store, panels, freq="weekly")
    assert len(inputs.calendar) > 400
    assert inputs.calendar.to_series().dt.dayofweek.max() <= 4  # 周频日历落在交易日
    payload = odds.run_odds_research({"meta": {"version": "test"}}, panels, store, freq="weekly")
    assert payload["frequency"] == "weekly"
    assert payload["min_periods"] == 156  # 36 月 × 52/12 = 156 周


def test_f10_basic_parse_and_daily_aggregate() -> None:
    html = (
        "<p>基金全称 华夏成长证券投资基金 基金简称 华夏成长混合 基金类型 混合型</p>"
        "<p>成立日期/规模 2001年12月18日 / 32.368亿份 净资产规模 29.19亿元</p>"
    )
    parsed = fund_issuance.parse_f10_basic(html)
    assert parsed is not None
    assert parsed["full_name"] == "华夏成长证券投资基金"
    assert parsed["date"] == pd.Timestamp("2001-12-18")
    assert parsed["shares"] == 32.368
    frame = pd.DataFrame(
        {
            "date": ["2020-01-05", "2020-01-05", "2020-02-03"],
            "shares": [10.0, 5.0, 2.0],
            "full_name": ["A", "B", "C"],
        }
    )
    daily = fund_issuance.aggregate_daily_issuance(frame)
    first = daily[daily["date"] == pd.Timestamp("2020-01-05")].iloc[0]
    assert first["shares_equity"] == 15.0 and first["count_equity"] == 2
    assert first["release_date"] == pd.Timestamp("2020-01-06")


def test_run_odds_daily_rejects_article_mode() -> None:
    with pytest.raises(ValueError, match="日频"):
        odds.run_odds_research(
            {"meta": {}}, _daily_panels(), _daily_store(), freq="daily", mode=odds.MODE_ARTICLE
        )


# ---------------------------------------------------------------------------
# 历史回补：逐股日K → 按日聚合
# ---------------------------------------------------------------------------


def test_snapshot_history_fills_gaps_without_overwriting_live() -> None:
    """回补数据只补实时快照的空白，绝不覆盖实时值。"""
    store = _daily_store()
    live = store.market.load_frame("market_snapshot", "")
    hist = pd.DataFrame(
        {"breadth_pct": 0.9, "concentration": 0.5},
        index=pd.date_range("2019-01-02", periods=300, freq="B").rename("date"),
    )
    original = store.market.load_frame
    store.market.load_frame = lambda dataset, ref="": (
        hist if dataset == "market_snapshot_history" else original(dataset, ref)
    )
    inputs = odds.load_inputs(store, _daily_panels(), freq="daily")
    breadth = inputs.get("breadth_pct")
    assert breadth is not None
    assert breadth.notna().sum() >= 300  # 回补段进入序列
    live_day = live.index[-1]
    assert breadth.loc[live_day] == 0.55  # 实时值未被回补覆盖
    assert "回补" in inputs.pit["breadth_pct"]


def test_market_history_aggregate_days() -> None:
    from array import array

    from compass.sources import market_history as mh

    acc = {
        "2024-01-02": {
            "up": 2,
            "down": 1,
            "flat": 0,
            "amounts": array("f", [10.0, 20.0, 30.0]),
            "changes": array("f", [1.0, 2.0, -1.0]),
        },
        "2024-01-03": {
            "up": 0,
            "down": 2,
            "flat": 0,
            "amounts": array("f", [5.0, 15.0]),
            "changes": array("f", [-2.0, -3.0]),
        },
    }
    frame = mh.aggregate_days(acc)
    assert len(frame) == 2
    first = frame.iloc[0]
    assert first["breadth_pct"] == 2 / 3
    assert first["amount_total"] == 60.0
    assert abs(first["concentration"] - 0.5) < 1e-6  # 前 5% 取 1 只：30/60
    assert first["change_median"] == 1.0


def test_market_history_accumulate_skips_exrights() -> None:
    from compass.sources import market_history as mh

    # 8 列：[date, prevclose, open, close, high, low, volume(手), amount(元)]
    rows = [
        ["2024-01-02", "", "10", "10", "11", "9", "100", ""],
        ["2024-01-03", "", "20", "20", "21", "19", "100", ""],  # 前值 10 → +100%，按异常剔除
        ["2024-01-04", "", "20.5", "20.5", "21", "20", "100", ""],  # +2.5%，计入
    ]
    acc: dict = {}
    used = mh._accumulate(acc, "000001", rows, pd.Timestamp("2024-01-01"))
    assert used == 1
    assert acc["2024-01-04"]["up"] == 1
    assert "2024-01-03" not in acc


def test_market_history_prefers_exact_amount_and_prevclose() -> None:
    from compass.sources import market_history as mh

    rows = [
        # 交易所前收 10、收盘 11：+10%，成交额 2 亿元（精确值优先于量×价）
        ["2024-01-02", "10", "10.5", "11", "11.2", "10.3", "5000", "200000000"],
    ]
    acc: dict = {}
    used = mh._accumulate(acc, "000001", rows, pd.Timestamp("2024-01-01"))
    assert used == 1
    bucket = acc["2024-01-02"]
    assert bucket["up"] == 1
    assert abs(bucket["amounts"][0] - 2.0) < 1e-6  # 2 亿元


def test_fetch_any_rotates_to_next_source(monkeypatch) -> None:
    from compass.sources import market_history as mh

    monkeypatch.setitem(mh.FETCHERS, "sina_jsonp", lambda code, start, years: (_ for _ in ()).throw(RuntimeError("limited")))
    monkeypatch.setitem(
        mh.FETCHERS, "sina_full", lambda code, start, years: [["2024-01-02", "10", "10", "11", "11", "10", "100", ""]]
    )
    monkeypatch.setattr(mh, "_SOURCE_FAILS", {})
    monkeypatch.setattr(mh, "_SOURCE_COOLDOWN", {})
    counter: dict[str, int] = {}
    name, rows = mh.fetch_any("000001", pd.Timestamp("2024-01-01"), 4, counter)
    assert name == "sina_full"
    assert rows and counter == {"sina_full": 1}


def test_backfill_checkpoint_roundtrip(tmp_path, monkeypatch) -> None:
    from array import array

    from compass.sources import market_history as mh

    monkeypatch.setattr(mh, "CHECKPOINT_DIR", tmp_path)
    acc = {"2024-01-02": {"up": 1, "down": 0, "flat": 0, "amounts": array("f", [1.0]), "changes": array("f", [1.0])}}
    mh._save_checkpoint(4, {"000001"}, acc)
    loaded = mh._load_checkpoint(4)
    assert loaded["done"] == {"000001"}
    assert "2024-01-02" in loaded["acc"]
    mh._clear_checkpoint(4)
    assert mh._load_checkpoint(4)["done"] == set()


def test_backfill_resumes_and_skips_done_codes(tmp_path, monkeypatch) -> None:
    """中断后重跑：已完成代码不再抓取，完成后清理断点。"""
    from array import array

    from compass.sources import market_history as mh

    monkeypatch.setattr(mh, "CHECKPOINT_DIR", tmp_path)
    store = _store(tmp_path)
    store.market.upsert_stock_industry(
        [
            {"stock": "000001", "name": "a", "industry": "801010", "industry_name": "x"},
            {"stock": "000002", "name": "b", "industry": "801010", "industry_name": "x"},
            {"stock": "000006", "name": "c", "industry": "801010", "industry_name": "x"},
        ]
    )
    mh._save_checkpoint(
        1,
        {"000001"},
        {"2024-01-02": {"up": 1, "down": 0, "flat": 0, "amounts": array("f", [1.0]), "changes": array("f", [1.0])}},
    )
    calls: list[str] = []

    def fake_fetch_any(code, start, years, counter=None):
        calls.append(code)
        return "sina_full", [
            ["2024-01-02", "", "10", "10", "11", "9", "100", ""],
            ["2024-01-03", "", "10", "11", "11", "10", "100", ""],
        ]

    monkeypatch.setattr(mh, "fetch_any", fake_fetch_any)
    result = mh.backfill(store, years=1, workers=2, rate=100)

    assert "000001" not in calls  # 已完成的不再重抓
    assert set(calls) == {"000002", "000006"}
    assert result["resumed_skipped"] == 1
    assert not mh._checkpoint_path(1).exists()  # 成功后清理断点


def test_recent_missing_days_detects_gaps(tmp_path) -> None:
    """日常更新只在「最近交易日期既无实时快照也无回补」时才重跑回补。"""
    from compass.sources import market_history as mh

    store = _store(tmp_path)
    idx = pd.date_range("2024-01-01", periods=10, freq="B").rename("date")
    equity = pd.DataFrame({"close": 1.0}, index=idx)
    store.market.upsert_series("cs_index_long", "000985", equity.reset_index(), ["close"], name="t")
    live = pd.DataFrame({"breadth_pct": 0.5}, index=idx[-2:])
    store.market.upsert_series("market_snapshot", "", live.reset_index(), ["breadth_pct"], name="t")

    missing = mh.recent_missing_days(store, lookback=10)
    assert len(missing) == 8  # 前 8 天既无实时也无回补
    assert mh.needs_backfill(store, lookback=10) is True

    history = pd.DataFrame({"breadth_pct": 0.5}, index=idx[:-2])
    store.market.upsert_series(
        "market_snapshot_history", "", history.reset_index(), ["breadth_pct"], name="t"
    )
    assert mh.needs_backfill(store, lookback=10) is False


# ---------------------------------------------------------------------------
# partial 合成：非原文口径，但必须标明用了哪些腿
# ---------------------------------------------------------------------------


def _partial_inputs(months: int = 240) -> odds.RawInputs:
    cal = pd.date_range("2005-01-31", periods=months, freq="ME")
    rng = np.random.default_rng(11)
    n = len(cal)
    inputs = odds.RawInputs(calendar=cal)
    inputs.series.update(
        {
            "pe_all_a": pd.Series(15 + 4 * np.sin(np.linspace(0, 8 * np.pi, n)), index=cal),
            "gdp_yoy": pd.Series(8 + 2 * np.sin(np.linspace(0, 6 * np.pi, n)), index=cal),
            "gdp_ttm": pd.Series(100000 + 900 * np.arange(n), index=cal),
            "total_mcap": pd.Series(30 + np.linspace(0, 40, n), index=cal),
            "pb_median": pd.Series(2.5 + 1.2 * np.sin(np.linspace(0, 7 * np.pi, n)), index=cal),
            "broken_net": pd.Series(5 + 4 * np.cos(np.linspace(0, 7 * np.pi, n)), index=cal),
            "dy_all_a": pd.Series(2.2 + 0.6 * np.sin(np.linspace(0, 5 * np.pi, n)), index=cal),
            "cn10y": pd.Series(3.0 - np.linspace(0, 1.2, n), index=cal),
            "turnover": pd.Series(0.6 + 0.2 * np.cos(np.linspace(0, 6 * np.pi, n)), index=cal),
            "fund_issuance": pd.Series(500 + 300 * np.sin(np.linspace(0, 8 * np.pi, n)), index=cal),
            "margin_balance": pd.Series(8000 * np.cumprod(1 + rng.normal(0.01, 0.05, n)), index=cal),
            "guarantee_ratio": pd.Series(250 + 25 * np.sin(np.linspace(0, 6 * np.pi, n)), index=cal),
            "equity_ret_all_a": pd.Series(rng.normal(0.006, 0.06, n), index=cal),
            "bond_ret": pd.Series(rng.normal(0.003, 0.006, n), index=cal),
        }
    )
    return inputs


def test_partial_composite_is_separate_from_strict() -> None:
    inputs = _partial_inputs()
    scores = odds.compute_indicators(inputs)
    strict = odds.build_composite(scores, inputs.calendar)
    partial = odds.build_composite(scores, inputs.calendar, allow_partial=True)

    # sentiment 缺宽度/集中度两条腿 → strict 必须整段缺失，partial 允许 2 腿参与
    assert strict["composite"].isna().all()
    block = partial["partial"]
    assert block["composite"].notna().any()
    assert block["legs_used"]["sentiment"] == ["s3_turnover", "s4_fund_issuance"]
    assert set(block["legs_used"]["valuation"]) == {
        "v1_macro_pe_deviation",
        "v2_buffett",
        "v3_pb_median",
        "v4_broken_net",
    }
    assert block["note"].startswith("非原文口径")
    assert block["caliber"] == "partial_reference"
