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
