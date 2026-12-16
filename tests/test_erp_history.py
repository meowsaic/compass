from __future__ import annotations

import pandas as pd
import pytest

from compass.engine.panels import blend_pe_erp
from compass.services.update import erp_history


def _cs_and_lg(store):
    days = pd.bdate_range("2011-01-03", "2011-08-31")
    cs = pd.DataFrame({"date": days, "close": 3000.0, "pe": None})
    cs.loc[cs["date"] >= "2011-07-01", "pe"] = 15.0
    store.market.upsert_series("cs_index_long", "000300", cs, ["close", "pe"], name="沪深300")

    lg_dates = pd.to_datetime(
        ["2011-01-31", "2011-02-28", "2011-03-31", "2011-04-29", "2011-05-31", "2011-06-30", "2011-07-29", "2011-08-31"]
    )
    store.market.upsert_series(
        "legulegu_pe", "000300", pd.DataFrame({"date": lg_dates, "static_pe": 12.0}), ["static_pe"], name="乐咕"
    )
    store.market.upsert_series(
        "treasury_long", "", pd.DataFrame({"date": days, "cn10y": 3.5}), ["cn10y"], name="10Y"
    )


def test_blend_pe_erp_prefers_csindex_without_mixing():
    """中证覆盖期内直接用滚动 PE，不能与乐咕各半混合。"""
    days = pd.bdate_range("2011-05-02", "2011-08-31")
    cs = pd.DataFrame({"date": days, "close": 3000.0, "pe": None})
    cs.loc[cs["date"] >= "2011-07-01", "pe"] = 15.0
    lg = pd.DataFrame(
        {
            "date": pd.to_datetime(["2011-05-31", "2011-06-30", "2011-07-29", "2011-08-31"]),
            "static_pe": 12.0,
        }
    )
    out = blend_pe_erp(cs, lg).set_index("date")
    assert out.loc["2011-07-01", "pe_erp"] == pytest.approx(15.0)
    assert out.loc["2011-07-29", "pe_erp"] == pytest.approx(15.0)
    # 中证缺失时退回乐咕静态 PE
    assert out.loc["2011-06-30", "pe_erp"] == pytest.approx(12.0)


def test_blend_pe_erp_does_not_backfill_gaps_after_cs_start_with_legulegu():
    """2011-06 之后中证 PE 缺失必须留空，否则时效检查看不到缺口。"""
    days = pd.bdate_range("2011-06-01", "2011-09-30")
    cs = pd.DataFrame({"date": days, "close": 3000.0, "pe": None})
    cs.loc[(cs["date"] >= "2011-07-01") & (cs["date"] <= "2011-08-31"), "pe"] = 15.0
    lg = pd.DataFrame(
        {
            "date": pd.to_datetime(["2011-06-30", "2011-07-29", "2011-08-31", "2011-09-30"]),
            "static_pe": 12.0,
        }
    )
    out = blend_pe_erp(cs, lg).set_index("date")
    assert out.loc["2011-06-30", "pe_erp"] == pytest.approx(12.0)
    assert out.loc["2011-07-01", "pe_erp"] == pytest.approx(15.0)
    # 中证断档期：乐咕再“新鲜”也不能补成 ERP 输入。
    assert pd.isna(out.loc["2011-09-30", "pe_erp"])


def test_blend_pe_erp_keeps_csindex_values_when_no_gap():
    days = pd.bdate_range("2011-05-02", "2011-08-31")
    cs = pd.DataFrame({"date": days, "close": 3000.0, "pe": None})
    cs.loc[cs["date"] >= "2011-07-01", "pe"] = 15.0
    lg = pd.DataFrame(
        {
            "date": pd.to_datetime(["2011-05-31", "2011-06-30", "2011-07-29", "2011-08-31"]),
            "static_pe": 12.0,
        }
    )
    out = blend_pe_erp(cs, lg).set_index("date")
    after = out.loc["2011-07-01":, "pe_erp"]
    assert after.notna().all()
    assert after.nunique() == 1
    assert after.iloc[0] == pytest.approx(15.0)
    # 中证开始前的历史仍由乐咕月末值前填
    assert out.loc["2011-06-30", "pe_erp"] == pytest.approx(12.0)
    assert pd.isna(out.loc["2011-05-02", "pe_erp"])


def test_erp_inputs_at_sees_cs_pe_gap_and_rejects_stale_input():
    from compass.domain.types import Panels
    from compass.engine.panels import (
        MAX_PE_INPUT_STALE_DAYS,
        assert_input_fresh,
        erp_inputs_at,
    )

    days = pd.bdate_range("2011-06-01", "2011-09-30")
    cs = pd.DataFrame({"date": days, "close": 3000.0, "pe": None})
    cs.loc[(cs["date"] >= "2011-07-01") & (cs["date"] <= "2011-08-05"), "pe"] = 15.0
    lg = pd.DataFrame(
        {
            "date": pd.to_datetime(["2011-06-30", "2011-07-29", "2011-08-31", "2011-09-30"]),
            "static_pe": 12.0,
        }
    )
    panels = Panels(
        sw=pd.DataFrame(),
        sw_first=pd.Series(dtype="datetime64[ns]"),
        cs={"000300": blend_pe_erp(cs, lg)},
        cs_ret={},
        cs_first={},
        treasury=pd.DataFrame({"date": days, "cn10y": 3.5}),
        ret=pd.DataFrame(),
        all_dates=days,
    )
    t = pd.Timestamp("2011-09-30")
    pe, _, _, pe_date = erp_inputs_at(panels, t)
    # 断档期不能取到乐咕 2011-09-30 的 12.0，只能看到中证最后有效日
    assert pe == pytest.approx(15.0)
    assert pe_date == "2011-08-05"
    with pytest.raises(ValueError, match="沪深300 PE"):
        assert_input_fresh("沪深300 PE", pe_date, t, MAX_PE_INPUT_STALE_DAYS)


def test_blend_pe_erp_handles_empty_legulegu_without_columns():
    days = pd.bdate_range("2011-06-01", "2011-08-31")
    cs = pd.DataFrame({"date": days, "close": 3000.0, "pe": None})
    cs.loc[cs["date"] >= "2011-07-01", "pe"] = 15.0
    out = blend_pe_erp(cs, pd.DataFrame()).set_index("date")
    assert pd.isna(out.loc["2011-06-30", "pe_erp"])
    after = out.loc["2011-07-01":, "pe_erp"]
    assert after.notna().all() and (after == 15.0).all()


def test_build_panels_blends_pe_erp_before_pe_patch_and_keeps_column(store):
    from compass.engine.panels import build_panels

    cs_days = pd.bdate_range("2011-01-03", "2011-09-30")
    cs = pd.DataFrame({"date": cs_days, "close": 3000.0, "pe": None})
    cs.loc[(cs["date"] >= "2011-07-01") & (cs["date"] <= "2011-08-05"), "pe"] = 15.0
    store.market.upsert_series("cs_index_long", "000300", cs, ["close", "pe"], name="沪深300")

    lg_dates = pd.date_range("2011-01-31", "2011-06-30", freq="ME")
    store.market.upsert_series(
        "legulegu_pe", "000300",
        pd.DataFrame({"date": lg_dates, "static_pe": 12.0}), ["static_pe"], name="乐咕",
    )
    months = pd.date_range("2011-01-31", "2011-09-30", freq="ME")
    store.market.upsert_series(
        "sw_monthly", "801050",
        pd.DataFrame({
            "date": months, "code": "801050", "close": 100.0,
            "pe": 10.0, "pb": 1.0, "dy": 2.0,
        }),
        ["close", "pe", "pb", "dy"],
    )
    tr_days = pd.date_range("2008-01-01", "2011-09-30", freq="D")
    store.market.upsert_series(
        "treasury_long", "",
        pd.DataFrame({"date": tr_days, "cn10y": 3.5, "cn2y": 2.0}), ["cn10y", "cn2y"],
    )
    store.market.upsert_series(
        "spx", "", pd.DataFrame({"date": months, "close": 1500.0}), ["close"],
    )
    cfg = {
        "buckets": [{"id": "gold", "base": 0.0, "min": 0.0, "max": 0.0, "members": []}],
        "instruments": [],
    }
    panels = build_panels(store, cfg)
    cs300 = panels.cs["000300"].set_index("date")
    assert "pe_erp" in panels.cs["000300"].columns
    # 先 blend 再 patch：pe_erp 列保留，开始前乐咕补历史，开始后断档留 NaN
    assert cs300.loc["2011-06-30", "pe_erp"] == pytest.approx(12.0)
    assert cs300.loc["2011-08-05", "pe_erp"] == pytest.approx(15.0)
    assert pd.isna(cs300.loc["2011-09-30", "pe_erp"])
    # pe 列仍按原口径由乐咕补中证开始前历史（估值分位用）
    assert cs300.loc["2011-06-30", "pe"] == pytest.approx(12.0)
    assert cs300.loc["2011-08-05", "pe"] == pytest.approx(15.0)
    assert pd.isna(cs300.loc["2011-09-30", "pe"])


def test_blend_pe_erp_without_any_cs_pe_does_not_fake_daily_pe():
    cs = pd.DataFrame({"date": pd.to_datetime(["2011-06-30", "2011-07-01"]), "close": 3000.0, "pe": None})
    lg = pd.DataFrame({"date": pd.to_datetime(["2011-06-30"]), "static_pe": 12.0})
    out = blend_pe_erp(cs, lg)
    assert out["pe_erp"].isna().all()


def test_erp_history_uses_legulegu_monthly_before_cs_pe_and_csindex_daily_after(store):
    _cs_and_lg(store)

    out = erp_history(store)
    assert not out.empty
    out = out.set_index(pd.to_datetime(out["date"])).sort_index()

    # 2011-06 之前只有乐咕的月末观测，保留月频而不是前填成日频
    early = out.loc[:"2011-06-30"]
    assert len(early) == 6
    assert early["erp"].iloc[0] == pytest.approx(100 / 12 - 3.5)

    # 2011-07 之后用中证滚动 PE 的当日值，逐交易日；不再与乐咕混合
    late = out.loc["2011-07-01":]
    assert len(late) > 20
    assert late["erp"].iloc[-1] == pytest.approx(100 / 15 - 3.5)
    assert late["erp"].nunique() == 1
