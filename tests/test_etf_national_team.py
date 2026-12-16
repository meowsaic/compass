from __future__ import annotations

import http.server
import sqlite3
import sys
import threading
import types

import numpy as np
import pandas as pd
import pytest

from compass.config import load_config
from compass.services import frame_cache
from compass.services.flows import national_team_view
from compass.sources import etf_universe as eu
from compass.sources import national_team as nt

PROFILE_HTML = """
<table>
<tr><th>基金简称</th><td>沪深300ETF华泰柏瑞</td><th>基金代码</th><td>510300</td></tr>
<tr><th>成立日期/规模</th><td>2012年05月04日 / 329.686亿份</td></tr>
<tr><th>净资产规模</th><td>1,068.79亿元（截止至：2026年09月30日）</td></tr>
<tr><th>份额规模</th><td>241.1959亿份（截止至：2026年09月30日）</td></tr>
<tr><th>管理费率</th><td>0.15%（每年）</td></tr>
<tr><th>托管费率</th><td>0.05%（每年）</td></tr>
<tr><th>跟踪标的</th><td style="width:300px">沪深300指数</td></tr>
</table>
"""


def _broad_config(code: str = "510300", market: str = "sh"):
    config = load_config()
    config.flows["national_team"]["etfs"] = [
        {"code": code, "market": market, "name": "测试宽基ETF", "group": "沪深300", "kind": "broad"}
    ]
    return config


def test_recent_standard_periods_follow_disclosure_deadline() -> None:
    assert nt._recent_standard_periods("2026-12-17", count=2) == ["2026-06-30", "2025-12-31"]
    # 2026-06-30 半年报截止日 8/31 未到，不能提前当作已披露期。
    assert nt._recent_standard_periods("2026-08-30", count=2) == ["2025-12-31", "2025-06-30"]
    assert nt._recent_standard_periods("2025-09-01", count=1) == ["2025-06-30"]


def test_holder_periods_merges_recent_standard_period(monkeypatch) -> None:
    class FakeResponse:
        text = '<select><option value="2025-12-31">2025-12-31</option></select>'
        apparent_encoding = "utf-8"
        encoding = "utf-8"

    monkeypatch.setattr(nt, "http_get", lambda *args, **kwargs: FakeResponse())
    monkeypatch.setattr(
        nt, "_recent_standard_periods", lambda today=None, count=2: ["2026-06-30", "2025-12-31"]
    )
    assert nt._holder_periods("510300") == ["2026-06-30", "2025-12-31"]


def _holder(code: str, period: str, holder: str, shares: float = 1e8, pct: float = 10.0):
    return {
        "code": code,
        "period": period,
        "holder": holder,
        "shares": shares,
        "pct": pct,
        "group": nt.classify_holder(holder),
    }


def _seed_holders(store, code: str = "510300", period: str = "2025-12-31") -> None:
    store.market.upsert_nt_holders(
        pd.DataFrame(
            [
                _holder(code, period, "中央汇金投资有限责任公司", 1e8, 10.0),
                _holder(code, period, "普通持有人", 2e8, 20.0),
            ]
        )
    )


def test_report_title_parser_supports_chinese_years_and_semiannual() -> None:
    assert nt.parse_report_period("某基金2025年年度报告") == "2025-12-31"
    assert nt.parse_report_period("某基金2025年度报告") == "2025-12-31"
    assert nt.parse_report_period("某基金2025年中期报告") == "2025-06-30"
    assert nt.parse_report_period("某基金2025年半年度报告") == "2025-06-30"
    assert nt.parse_report_period("富国中证1000交易型开放式指数证券投资基金二0二五年年度报告") == "2025-12-31"
    assert nt.parse_report_period("富国中证1000交易型开放式指数证券投资基金二0二六年中期报告") == "2026-06-30"
    assert nt.parse_report_period("某基金二〇二五年半年度报告") == "2025-06-30"
    # 同一报告期末的季报不含前十大持有人，不能作为持有人可用日。
    assert nt.parse_report_period("某基金2025年第4季度报告") is None
    payload = {
        "Data": [
            {"TITLE": "某基金2025年第4季度报告", "PUBLISHDATE": "2026-01-22T00:00:00"},
            {"TITLE": "某基金二0二五年年度报告", "PUBLISHDATE": "2026-03-31T00:00:00"},
            {"TITLE": "某基金二〇二五年半年度报告", "PUBLISHDATE": "2025-08-30T00:00:00"},
        ]
    }
    assert nt.parse_report_publish_dates(payload, ["2025-12-31", "2025-06-30"]) == {
        "2025-12-31": "2026-03-31",
        "2025-06-30": "2025-08-30",
    }


def test_holder_publish_dates_paginates_until_target_period_found(monkeypatch) -> None:
    monkeypatch.setattr(nt, "throttle", lambda rate: None)
    pages: dict[int, dict] = {
        1: {
            "ErrCode": 0,
            "TotalCount": 150,
            "Data": [
                {"TITLE": f"某基金2025年第{(i % 4) + 1}季度报告", "PUBLISHDATE": "2026-01-22T00:00:00"}
                for i in range(100)
            ],
        },
        2: {
            "ErrCode": 0,
            "TotalCount": 150,
            "Data": [
                {"TITLE": "某基金二0二五年年度报告", "PUBLISHDATE": "2026-03-31T00:00:00"},
                {"TITLE": "某基金2025年半年度报告", "PUBLISHDATE": "2025-08-30T00:00:00"},
            ],
        },
    }
    seen_pages: list[int] = []

    class Response:
        def __init__(self, payload):
            self._payload = payload

        def json(self):
            return self._payload

    def fake_get(url, **kwargs):
        page = kwargs["params"]["pageIndex"]
        seen_pages.append(page)
        return Response(pages.get(page, {"ErrCode": 0, "Data": [], "TotalCount": 150}))

    monkeypatch.setattr(nt, "http_get", fake_get)
    out = nt._holder_publish_dates("159629", ["2025-12-31", "2025-06-30"])
    assert seen_pages == [1, 2]
    assert out == {"2025-12-31": "2026-03-31", "2025-06-30": "2025-08-30"}


def test_missing_announcement_date_for_standard_period_is_reported(store, monkeypatch) -> None:
    config = _broad_config()
    config.flows["national_team"]["holder_periods"] = 1
    monkeypatch.setattr(nt, "_holder_periods", lambda code: ["2025-12-31"])
    monkeypatch.setattr(nt, "_holder_publish_dates", lambda code, periods: {})
    monkeypatch.setattr(
        nt, "_holder_rows", lambda code, period: [_holder(code, period, "中央汇金投资有限责任公司")]
    )
    _, failed = nt.fetch_holders(store, config, force=True)
    assert any("510300@2025-12-31(公告日缺失)" in item for item in failed)


def test_parse_profile_extracts_catalog_fields() -> None:
    parsed = eu.parse_profile(PROFILE_HTML)
    assert parsed["tracking"] == "沪深300指数"
    assert parsed["inception_date"] == 20120504
    assert parsed["inception_scale_yi"] == pytest.approx(329.686)
    assert parsed["aum_yi"] == pytest.approx(1068.79)
    assert parsed["fund_shares_yi"] == pytest.approx(241.1959)
    assert parsed["mgmt_fee_pct"] == pytest.approx(0.15)
    assert parsed["custody_fee_pct"] == pytest.approx(0.05)
    assert parsed["fee_total_pct"] == pytest.approx(0.20)


def test_sync_catalog_stores_profile_snapshot_point_in_time(store, monkeypatch) -> None:
    config = load_config()
    names = pd.DataFrame(
        [
            {"code": "510300", "name": "沪深300ETF华泰柏瑞", "market": "sh"},
            {"code": "159919", "name": "沪深300ETF嘉实", "market": "sz"},
        ]
    )
    monkeypatch.setattr(eu, "_exchange_catalog", lambda: names)
    monkeypatch.setattr(
        eu,
        "_profile_batch",
        lambda codes, workers=8, rate=8.0: {
            code: {**eu.parse_profile(PROFILE_HTML), "code": code} for code in codes
        },
    )
    before = pd.Timestamp.today().normalize()
    out = eu.sync_catalog(store, config, limit=10)
    after = pd.Timestamp.today().normalize()
    assert out["tracking_filled"] == 2
    catalog = store.market.load_etf_catalog()
    assert set(catalog["tracking"]) == {"沪深300指数"}
    profiles = store.market.load_series(eu.PROFILE_DATASET, with_release=True)
    assert not profiles.empty
    assert set(profiles["ref"]) == {"510300", "159919"}
    # 概况是抓取日快照：date 与 available_date 同源一致，且落在调用前后当日内。
    assert (profiles["date"] == profiles["available_date"]).all()
    allowed = {str(before.date()), str(after.date())}
    assert set(profiles["date"].dt.strftime("%Y-%m-%d")) <= allowed
    inception = profiles[(profiles["ref"] == "510300") & (profiles["field"] == "inception_date")]
    assert float(inception["value"].iloc[0]) == pytest.approx(20120504.0)


def test_sync_catalog_refreshes_stale_mapped_profile_and_force_profile(store, monkeypatch) -> None:
    config = load_config()
    names = pd.DataFrame(
        [{"code": "510300", "name": "沪深300ETF华泰柏瑞", "market": "sh"}]
    )
    monkeypatch.setattr(eu, "_exchange_catalog", lambda: names)
    requested: list[list[str]] = []

    def fake_batch(codes, workers=8, rate=8.0):
        requested.append(list(codes))
        return {code: {**eu.parse_profile(PROFILE_HTML), "code": code} for code in codes}

    monkeypatch.setattr(eu, "_profile_batch", fake_batch)
    store.market.upsert_etf_catalog(
        [{"code": "510300", "name": "沪深300ETF华泰柏瑞", "market": "sh", "tracking": "沪深300指数"}]
    )
    stale = (pd.Timestamp.today().normalize() - pd.Timedelta(days=5)).strftime("%Y-%m-%d")
    store.market.upsert_series(
        eu.PROFILE_DATASET,
        "510300",
        pd.DataFrame([{"date": stale, "release_date": stale, "aum_yi": 100.0}]),
        ["aum_yi"],
    )
    eu.sync_catalog(store, config, limit=10)
    assert requested[-1] == ["510300"]
    # 刚刷新为当天快照后不再自动重抓。
    eu.sync_catalog(store, config, limit=10)
    assert requested[-1] == []
    # 显式 force_profile 即使已是最新也重抓。
    eu.sync_catalog(store, config, limit=10, force_profile=True)
    assert requested[-1] == ["510300"]


def test_holder_metadata_uses_publish_date_and_reports_unresolved(store, monkeypatch) -> None:
    config = _broad_config()
    config.flows["national_team"]["holder_periods"] = 2
    monkeypatch.setattr(nt, "_holder_periods", lambda code: ["2025-12-31", "2025-06-30"])
    monkeypatch.setattr(
        nt, "_holder_publish_dates", lambda code, periods: {"2025-12-31": "2026-03-31"}
    )

    def fake_rows(code: str, period: str):
        return [
            _holder(code, period, "中央汇金投资有限责任公司", 1e8, 10.0),
            _holder(code, period, "普通持有人", 2e8, 20.0),
        ]

    monkeypatch.setattr(nt, "_holder_rows", fake_rows)
    total, failed = nt.fetch_holders(store, config, force=True)
    assert total == 4
    # 标准报告期缺公告日必须显式记失败，不能静默退法定截止日。
    assert any("510300@2025-06-30(公告日缺失)" in item for item in failed)
    reports = store.market.load_series(
        nt.HOLDER_REPORTS_DATASET, ref="510300", with_release=True, include_release_raw=True
    )
    annual = reports[reports["date"] == pd.Timestamp("2025-12-31")]
    assert set(annual["available_date"].dt.strftime("%Y-%m-%d")) == {"2026-03-31"}
    publish = annual[annual["field"] == "publish_date"]
    assert int(publish["value"].iloc[0]) == 20260331
    assert set(pd.to_datetime(annual["release_date"]).dt.strftime("%Y-%m-%d")) == {"2026-03-31"}
    assert float(annual.loc[annual["field"] == "nt_shares", "value"].iloc[0]) == pytest.approx(1e8)
    interim = reports[reports["date"] == pd.Timestamp("2025-06-30")]
    # 没有实际公告日时退化为法定披露截止日上界，并明确不写 publish_date。
    assert set(interim["available_date"].dt.strftime("%Y-%m-%d")) == {"2025-08-31"}
    assert interim[interim["field"] == "publish_date"].empty

    # 同一报告期完整修订（行数不少于旧行）：整期替换，旧持有人不能残留。
    monkeypatch.setattr(
        nt,
        "_holder_rows",
        lambda code, period: [
            _holder(code, period, "中央汇金资产管理有限责任公司", 5e7, 5.0),
            _holder(code, period, "新普通持有人", 1.5e8, 15.0),
        ]
        if period == "2025-12-31"
        else fake_rows(code, period),
    )
    total, _ = nt.fetch_holders(store, config, force=True)
    assert total == 4
    holders = store.market.load_nt_holders()
    annual_holders = holders[holders["period"] == "2025-12-31"]
    assert set(annual_holders["holder"]) == {
        "中央汇金资产管理有限责任公司",
        "新普通持有人",
    }


def test_announcement_failure_preserves_existing_publish_date(store, monkeypatch) -> None:
    config = _broad_config()
    config.flows["national_team"]["holder_periods"] = 1
    monkeypatch.setattr(nt, "_holder_periods", lambda code: ["2025-06-30"])
    monkeypatch.setattr(nt, "_holder_rows", lambda code, period: [_holder(code, period, "中央汇金投资有限责任公司")])
    monkeypatch.setattr(
        nt, "_holder_publish_dates", lambda code, periods: {"2025-06-30": "2025-08-30"}
    )
    nt.fetch_holders(store, config, force=True)

    def broken(code, periods):
        raise RuntimeError("HTTP 403")

    monkeypatch.setattr(nt, "_holder_publish_dates", broken)
    _, failed = nt.fetch_holders(store, config, force=True)
    assert any("510300@announcement(RuntimeError)" in item for item in failed)
    reports = store.market.load_series(
        nt.HOLDER_REPORTS_DATASET, ref="510300", with_release=True, include_release_raw=True
    )
    interim = reports[reports["date"] == pd.Timestamp("2025-06-30")]
    # 公告接口失败不得把已有实际公告日降级成法定截止日 2025-08-31。
    assert set(pd.to_datetime(interim["release_date"]).dt.strftime("%Y-%m-%d")) == {"2025-08-30"}
    assert set(interim["available_date"].dt.strftime("%Y-%m-%d")) == {"2025-08-30"}
    publish = interim[interim["field"] == "publish_date"]
    assert int(publish["value"].iloc[0]) == 20250830

    store.market.upsert_series(
        "nt_shares", "510300", pd.DataFrame({"date": ["2025-09-10"], "shares": [1e8]}), ["shares"]
    )
    store.market.upsert_series(
        "nt_prices", "510300", pd.DataFrame({"date": ["2025-09-10"], "close": [4.0]}), ["close"]
    )
    view = national_team_view(store, config, as_of="2025-09-10")
    row = next(r for r in view["holders"] if r["period"] == "2025-06-30")
    assert row["publish_date"] == "2025-08-30"
    assert row["available_date"] == "2025-08-30"
    assert row["availability_basis"] == "actual_publish_date"
    assert row["metadata_consistent"] is True


def test_partial_holder_response_does_not_delete_existing_rows(store, monkeypatch) -> None:
    config = _broad_config()
    config.flows["national_team"]["holder_periods"] = 1
    _seed_holders(store)
    monkeypatch.setattr(nt, "_holder_periods", lambda code: ["2025-12-31"])
    monkeypatch.setattr(nt, "_holder_publish_dates", lambda code, periods: {"2025-12-31": "2026-03-31"})
    monkeypatch.setattr(
        nt,
        "_holder_rows",
        lambda code, period: [_holder(code, period, "新持有人", 5e7, 5.0)],
    )
    _, failed = nt.fetch_holders(store, config, force=True)
    assert any("疑似部分响应 1<2" in item for item in failed)
    stored = store.market.load_nt_holders()
    holders = set(stored[stored["period"] == "2025-12-31"]["holder"])
    # 旧的两行不能被 1 行的截断响应删掉；新行按 holder 主键并入。
    assert "中央汇金投资有限责任公司" in holders
    assert "普通持有人" in holders
    assert "新持有人" in holders
    reports = store.market.load_series(nt.HOLDER_REPORTS_DATASET, ref="510300")
    count = reports[(reports["date"] == pd.Timestamp("2025-12-31")) & (reports["field"] == "top10_count")]
    assert float(count["value"].iloc[0]) == pytest.approx(3.0)


def test_holder_replace_rolls_back_on_db_failure(store) -> None:
    code = "510300"
    period = "2025-12-31"
    _seed_holders(store, code, period)
    conn = sqlite3.connect(str(store.path))
    try:
        conn.execute(
            """
            CREATE TRIGGER fail_bad_holder BEFORE INSERT ON nt_holders
            WHEN NEW.holder = 'boom' BEGIN SELECT RAISE(ABORT, 'boom'); END
            """
        )
        conn.commit()
    finally:
        conn.close()
    bad = pd.DataFrame(
        [
            _holder(code, period, "中央汇金资产管理有限责任公司", 1e8, 10.0),
            _holder(code, period, "boom", 1e8, 10.0),
        ]
    )
    with pytest.raises(sqlite3.IntegrityError):
        store.market.upsert_nt_holders(bad, replace_keys={(code, period)})
    holders = store.market.load_nt_holders()
    rows = holders[(holders["code"] == code) & (holders["period"] == period)]
    # 删除与写入同事务：插入失败后旧两行必须完整保留。
    assert set(rows["holder"]) == {"中央汇金投资有限责任公司", "普通持有人"}


def test_holder_empty_periods_is_reported_as_failure(store, monkeypatch) -> None:
    config = _broad_config()
    monkeypatch.setattr(nt, "_holder_periods", lambda code: [])
    total, failed = nt.fetch_holders(store, config)
    assert total == 0
    assert any("无报告期" in item for item in failed)


def test_national_team_view_separates_confirmed_holding_from_share_proxy(store) -> None:
    config = _broad_config("510300")
    code = "510300"
    store.market.upsert_series(
        "nt_shares",
        code,
        pd.DataFrame({"date": ["2026-01-15", "2026-01-16"], "shares": [1e8, 1.1e8]}),
        ["shares"],
    )
    store.market.upsert_series(
        "nt_prices",
        code,
        pd.DataFrame({"date": ["2026-01-15", "2026-01-16"], "close": [4.0, 4.0]}),
        ["close"],
    )
    store.market.upsert_nt_holders(
        pd.DataFrame(
            [_holder(code, "2025-12-31", "中央汇金投资有限责任公司", 1e8, 10.0)]
        )
    )
    store.market.upsert_series(
        nt.HOLDER_REPORTS_DATASET,
        code,
        pd.DataFrame(
            [
                {
                    "date": "2025-12-31", "release_date": "2026-03-31",
                    "top10_count": 10, "nt_holder_count": 1, "nt_shares": 1e8,
                    "nt_pct": 10.0, "publish_date": 20260331,
                }
            ]
        ),
        ["top10_count", "nt_holder_count", "nt_shares", "nt_pct", "publish_date"],
    )

    # 报告期已入库但公告日未到：PIT 视图不得提前展示确认持仓。
    early = national_team_view(store, config, as_of="2026-02-01")
    assert early["holders"] == []
    assert early["confirmed_holdings"]["is_confirmed_holding"] is True
    assert early["share_flow_proxy"]["is_confirmed_holding"] is False
    assert "不能直接据此推算国家队持仓" in early["share_flow_proxy"]["note"]
    assert early["total"]["basis"] == "daily_share_flow_proxy"
    assert early["total"]["is_confirmed_holding"] is False
    assert early["total"]["proxy_value_yi"] == pytest.approx(early["total"]["value_yi"])
    # 日频份额数据同样按判断时点截断。
    assert early["as_of"]["shares"] == "2026-01-16"

    point = national_team_view(store, config, as_of="2026-01-15")
    assert point["as_of"]["shares"] == "2026-01-15"
    assert point["total"]["shares_yi"] == pytest.approx(1.0)

    late = national_team_view(store, config, as_of="2026-04-01")
    assert len(late["holders"]) == 1
    row = late["holders"][0]
    assert row["basis"] == "confirmed_holding"
    assert row["is_confirmed_holding"] is True
    assert row["report_date"] == "2025-12-31"
    assert row["publish_date"] == "2026-03-31"
    assert row["available_date"] == "2026-03-31"
    assert row["availability_basis"] == "actual_publish_date"
    assert row["holding_value_yi"] == pytest.approx(row["value_yi"])
    assert row["latest_etf_shares_yi"] == pytest.approx(row["etf_shares_yi"])
    assert row["latest_etf_shares_as_of"] == "2026-01-16"
    assert row["etf_shares_basis"] == "latest_daily_etf_shares_not_report_period"
    assert late["holders_total"]["is_confirmed_holding"] is True
    assert late["holders_total"]["report_period_as_of"] == "2025-12-31"
    assert late["holders_total"]["available_as_of"] == "2026-03-31"
    assert late["confirmed_holdings"]["publish_date_known_count"] == 1


def test_holder_view_falls_back_to_statutory_deadline_without_metadata(store) -> None:
    config = _broad_config("510300")
    code = "510300"
    store.market.upsert_series(
        "nt_shares", code, pd.DataFrame({"date": ["2026-01-10"], "shares": [1e8]}), ["shares"]
    )
    store.market.upsert_series(
        "nt_prices", code, pd.DataFrame({"date": ["2026-01-10"], "close": [4.0]}), ["close"]
    )
    store.market.upsert_nt_holders(
        pd.DataFrame([_holder(code, "2025-12-31", "中央汇金投资有限责任公司")])
    )
    early = national_team_view(store, config, as_of="2026-01-15")
    assert early["holders"] == []
    late = national_team_view(store, config, as_of="2026-04-01")
    row = late["holders"][0]
    assert row["availability_basis"] == "statutory_deadline"
    assert row["publish_date"] is None
    assert row["available_date"] == "2026-03-31"


def test_holder_view_release_date_null_falls_back_to_statutory_deadline(store) -> None:
    """release_date IS NULL 时不能用 COALESCE(date) 把报告期当可用日。"""
    config = _broad_config("510300")
    code = "510300"
    store.market.upsert_series(
        "nt_shares", code, pd.DataFrame({"date": ["2026-01-10"], "shares": [1e8]}), ["shares"]
    )
    store.market.upsert_series(
        "nt_prices", code, pd.DataFrame({"date": ["2026-01-10"], "close": [4.0]}), ["close"]
    )
    store.market.upsert_nt_holders(
        pd.DataFrame([_holder(code, "2025-12-31", "中央汇金投资有限责任公司")])
    )
    store.market.upsert_series(
        nt.HOLDER_REPORTS_DATASET,
        code,
        pd.DataFrame(
            [{"date": "2025-12-31", "top10_count": 10, "nt_holder_count": 1, "nt_shares": 1e8, "nt_pct": 10.0}]
        ),
        ["top10_count", "nt_holder_count", "nt_shares", "nt_pct"],
    )
    # 报告期 2025-12-31 之后、法定截止日 2026-03-31 之前不可见。
    assert national_team_view(store, config, as_of="2026-01-15")["holders"] == []
    late = national_team_view(store, config, as_of="2026-04-01")
    row = late["holders"][0]
    assert row["availability_basis"] == "statutory_deadline"
    assert row["available_date"] == "2026-03-31"


def test_day_trend_does_not_forward_fill_missing_price(store) -> None:
    config = _broad_config("510300")
    code = "510300"
    dates = ["2026-12-03", "2026-12-04", "2026-12-07"]
    store.market.upsert_series(
        "nt_shares",
        code,
        pd.DataFrame({"date": dates, "shares": [1e8, 1.1e8, 1.2e8]}),
        ["shares"],
    )
    store.market.upsert_series(
        "nt_prices",
        code,
        pd.DataFrame({"date": [dates[0], dates[2]], "close": [4.0, 4.0]}),
        ["close"],
    )
    view = national_team_view(
        store, config, trend_range="all", granularity="day", as_of="2026-12-10"
    )
    by_date = {row["date"]: row for row in view["trend"]}
    assert by_date["2026-12-04"]["value_yi"] is None
    assert by_date["2026-12-04"]["net_yi"] is None
    split = view["broad_index_trend"]
    paired = dict(zip(split["dates"], split["value"]["沪深300"], strict=True))
    assert paired["2026-12-04"] is None


def test_national_team_view_consecutive_as_of_uses_isolated_cache(store, monkeypatch) -> None:
    """同一进程连续多个 as_of 必须各自截断，不能复用第一次的 flow_frame 缓存。"""
    config = _broad_config("510300")
    config.flows["national_team"]["windows"] = [5, 20]
    code = "510300"
    dates = pd.bdate_range("2024-10-01", "2026-12-15")
    rng = np.random.default_rng(7)
    shares = 1e8 + np.cumsum(rng.integers(-5_000_000, 8_000_000, size=len(dates)))
    close = 4.0 + np.sin(np.arange(len(dates)) / 15.0) * 0.3
    frame = pd.DataFrame({"date": dates, "shares": shares, "close": close})
    store.market.upsert_series("nt_shares", code, frame[["date", "shares"]], ["shares"])
    store.market.upsert_series("nt_prices", code, frame[["date", "close"]], ["close"])

    as_of_dates = ["2024-12-31", "2025-06-30", "2026-01-15", "2026-04-01", "2026-12-16"]
    expected: dict[str, tuple[float, str]] = {}
    for as_of in as_of_dates:
        sub = frame[frame["date"] <= pd.Timestamp(as_of)].sort_values("date")
        d_shares = sub["shares"].diff()
        net_20 = float((d_shares * sub["close"]).iloc[-20:].sum() / 1e8)
        expected[as_of] = (net_20, str(sub["date"].iloc[-1].date()))

    def run_sequence(order: list[str]) -> dict[str, tuple[float, str]]:
        out: dict[str, tuple[float, str]] = {}
        for as_of in order:
            view = national_team_view(
                store, config, trend_range="all", granularity="week", as_of=as_of
            )
            out[as_of] = (
                float(view["total"]["net_20d_yi"]),
                str(view["trend"][-1]["date"]),
            )
            assert view["total"]["net_5d_yi"] is not None
            assert view["trend"][-1]["date"] == expected[as_of][1]
            assert view["total"]["net_20d_yi"] == pytest.approx(expected[as_of][0])
        return out

    # 不清缓存：连续 as_of 必须各不相同。
    first = run_sequence(as_of_dates)
    assert len({value[0] for value in first.values()}) == len(as_of_dates)

    # 只清内存缓存（模拟重启）：磁盘缓存按 as_of 隔离，逆序读取仍然正确。
    frame_cache._FRAME_CACHE.clear()
    second = run_sequence(list(reversed(as_of_dates)))
    assert second == first

    # 清掉磁盘缓存后重算，结果仍一致。
    import shutil

    cache_dir = store.path.parent / "cache"
    if cache_dir.exists():
        shutil.rmtree(cache_dir)
    frame_cache._FRAME_CACHE.clear()
    third = run_sequence(as_of_dates)
    assert third == first


def test_queries_national_team_frame_key_includes_today(store, monkeypatch) -> None:
    import compass.services.queries as queries_mod
    from compass.services.queries import Queries

    config = _broad_config("510300")
    store.market.upsert_series(
        "nt_shares", "510300", pd.DataFrame({"date": ["2026-12-01"], "shares": [1e8]}), ["shares"]
    )
    store.market.upsert_series(
        "nt_prices", "510300", pd.DataFrame({"date": ["2026-12-01"], "close": [4.0]}), ["close"]
    )

    class FakeDate:
        current = "2026-12-16"

        @classmethod
        def today(cls):
            return pd.Timestamp(cls.current).date()

    monkeypatch.setattr(queries_mod, "date", FakeDate)
    frame_cache._FRAME_CACHE.clear()
    Queries(store, config).flows()
    keys_day1 = {key for key in frame_cache._FRAME_CACHE if key and key[0] == "national_team"}
    FakeDate.current = "2026-12-17"
    Queries(store, config).flows()
    keys_day2 = {key for key in frame_cache._FRAME_CACHE if key and key[0] == "national_team"}
    assert len(keys_day1) == 1
    assert len(keys_day2 - keys_day1) == 1
    key_day1 = next(iter(keys_day1))
    key_day2 = next(iter(keys_day2 - keys_day1))
    assert key_day1[1] == "v2"
    assert key_day2[1] == "v2"
    assert key_day1[5] == "2026-12-16"
    assert key_day2[5] == "2026-12-17"


def test_queries_national_team_ignores_old_cache_key(store, monkeypatch) -> None:
    import hashlib
    import json

    import compass.services.queries as queries_mod
    from compass.services.queries import Queries

    config = _broad_config("510300")
    store.market.upsert_series(
        "nt_shares", "510300", pd.DataFrame({"date": ["2026-12-01"], "shares": [1e8]}), ["shares"]
    )
    store.market.upsert_series(
        "nt_prices", "510300", pd.DataFrame({"date": ["2026-12-01"], "close": [4.0]}), ["close"]
    )

    class FakeDate:
        @classmethod
        def today(cls):
            return pd.Timestamp("2026-12-16").date()

    monkeypatch.setattr(queries_mod, "date", FakeDate)
    flows_config = json.dumps(config.raw.get("flows") or {}, ensure_ascii=False, sort_keys=True)
    flows_tag = hashlib.sha256(flows_config.encode()).hexdigest()
    old_key = ("national_team", "3y", "week", flows_tag[:12], "2026-12-16")
    stale_payload = {"share_flow_proxy": {"scope": None, "scope_count": None}}
    frame_cache._FRAME_CACHE.clear()
    frame_cache.cached_frame(old_key, store, lambda: stale_payload)
    # 仅清内存，保留磁盘上的旧结构缓存，模拟升级前旧服务遗留。
    frame_cache._FRAME_CACHE.clear()

    view = Queries(store, config).flows()["national_team"]
    proxy = view["share_flow_proxy"]
    assert proxy["scope"] == "broad"
    assert proxy["scope_count"] == 1
    assert proxy["etf_count"] == 1
    keys = {key for key in frame_cache._FRAME_CACHE if key and key[0] == "national_team"}
    assert old_key not in keys
    assert keys and all(key[1] == "v2" for key in keys)


def test_fetch_navs_uses_real_dates_only_and_skips_when_current(store, monkeypatch) -> None:
    config = _broad_config("510300")
    config.flows["national_team"]["start"] = "2026-12-01"
    store.market.upsert_series(
        "nt_prices", "510300", pd.DataFrame({"date": ["2026-12-10"], "close": [4.0]}), ["close"]
    )
    payload = {
        "TotalCount": 3,
        "Datas": [
            {"FSRQ": "2026-12-10", "DWJZ": "4.0000", "LJJZ": "1.8000"},
            {"FSRQ": "2026-12-09", "DWJZ": "3.9900", "LJJZ": "1.7950"},
            {"FSRQ": "2026-12-07", "DWJZ": "3.9800", "LJJZ": "1.7900"},
        ],
    }
    parsed = eu.parse_nav_payload(payload)
    assert list(parsed["date"].dt.strftime("%Y-%m-%d")) == [
        "2026-12-07", "2026-12-09", "2026-12-10",
    ]
    monkeypatch.setattr(eu, "_fetch_nav_one", lambda code, rate=5.0: parsed)
    out = eu.fetch_navs(store, config, force=False)
    assert out["rows"] == 6 and out["failed"] == []
    series = store.market.load_series(eu.NAV_DATASET, ref="510300")
    dates_stored = sorted(series["date"].dt.strftime("%Y-%m-%d").unique())
    assert dates_stored == ["2026-12-07", "2026-12-09", "2026-12-10"]
    assert "2026-12-08" not in dates_stored
    assert set(series["field"]) == {"nav", "acc_nav"}
    # 已覆盖最新交易日（nt_prices 2026-12-10）后不再重复抓取。
    out2 = eu.fetch_navs(store, config, force=False)
    assert out2["rows"] == 0 and out2["failed"] == []


def test_fetch_navs_backfills_code_with_only_latest_row(store, monkeypatch) -> None:
    config = _broad_config("510300")
    config.flows["national_team"]["start"] = "2026-12-01"
    store.market.upsert_series(
        "nt_prices", "510300", pd.DataFrame({"date": ["2026-12-10"], "close": [4.0]}), ["close"]
    )
    # 只有最新一天的数据：last_date 已追平 target，但历史明显缺失。
    store.market.upsert_series(
        eu.NAV_DATASET,
        "510300",
        pd.DataFrame([{"date": "2026-12-10", "nav": 4.0, "acc_nav": 1.8}]),
        eu.NAV_FIELDS,
    )
    full = pd.DataFrame(
        [
            {"date": pd.Timestamp("2026-12-07"), "nav": 3.98, "acc_nav": 1.79},
            {"date": pd.Timestamp("2026-12-09"), "nav": 3.99, "acc_nav": 1.795},
            {"date": pd.Timestamp("2026-12-10"), "nav": 4.0, "acc_nav": 1.8},
        ]
    )
    monkeypatch.setattr(eu, "_fetch_nav_one", lambda code, rate=5.0: full)
    out = eu.fetch_navs(store, config, force=False)
    assert out["codes"] == 1 and out["rows"] > 0
    stored = sorted(
        store.market.load_series(eu.NAV_DATASET, ref="510300")["date"].dt.strftime("%Y-%m-%d").unique()
    )
    assert stored == ["2026-12-07", "2026-12-09", "2026-12-10"]


def test_fetch_nav_one_raises_when_pagination_truncated(monkeypatch) -> None:
    monkeypatch.setattr(eu, "throttle", lambda rate: None)
    monkeypatch.setattr(eu, "NAV_PAGE_SIZE", 2)
    calls: list[int] = []

    class Response:
        def __init__(self, payload):
            self._payload = payload

        def json(self):
            return self._payload

    def fake_get(url, **kwargs):
        page = kwargs["params"]["pageIndex"]
        calls.append(page)
        if page == 1:
            data = [
                {"FSRQ": "2026-12-10", "DWJZ": "4.00", "LJJZ": "1.80"},
                {"FSRQ": "2026-12-09", "DWJZ": "3.99", "LJJZ": "1.79"},
            ]
        elif page == 2:
            data = [
                {"FSRQ": "2026-12-08", "DWJZ": "3.98", "LJJZ": "1.78"},
                {"FSRQ": "2026-12-07", "DWJZ": "3.97", "LJJZ": "1.77"},
            ]
        else:
            data = []
        return Response({"ErrCode": 0, "Success": True, "TotalCount": 5, "Datas": data})

    monkeypatch.setattr(eu, "http_get", fake_get)
    with pytest.raises(RuntimeError, match="分页未取完"):
        eu._fetch_nav_one("510300")
    assert calls == [1, 2, 3]


def test_sz_share_gap_refetch_includes_first_missing_day(store, monkeypatch) -> None:
    # national_team：深市某只 ETF 缺 12-09，回补起点必须是 12-09 而不是 12-10。
    config = _broad_config("159919", "sz")
    config.flows["national_team"]["start"] = "2026-12-01"
    dates = ["2026-12-08", "2026-12-09", "2026-12-10"]
    store.market.upsert_series(
        "nt_prices", "159919", pd.DataFrame({"date": dates, "close": [2.0] * 3}), ["close"]
    )
    store.market.upsert_series(
        "nt_shares",
        "159919",
        pd.DataFrame({"date": [dates[0], dates[2]], "shares": [1e8, 1e8]}),
        ["shares"],
    )
    seen: list[tuple[pd.Timestamp, pd.Timestamp]] = []

    def fake_sz(start: pd.Timestamp, end: pd.Timestamp, codes: set[str]):
        seen.append((pd.Timestamp(start), pd.Timestamp(end)))
        return pd.DataFrame(columns=nt.SHARE_COLUMNS)

    monkeypatch.setattr(nt, "_szse_shares", fake_sz)
    nt.fetch_shares(store, config)
    assert seen and seen[0][0] == pd.Timestamp("2026-12-09")

    # etf_universe：同样修复深市缺口首日被 +1 天跳过的问题。
    store.market.upsert_etf_catalog(
        [{"code": "159919", "name": "300ETF", "market": "sz", "tracking": "沪深300指数"}]
    )
    store.market.upsert_series(
        "nt_prices", "510300", pd.DataFrame({"date": dates, "close": [4.0] * 3}), ["close"]
    )
    store.market.upsert_series(
        "etf_universe_shares",
        "159919",
        pd.DataFrame({"date": [dates[0], dates[2]], "shares": [1e8, 1e8]}),
        ["shares"],
    )
    store.market.upsert_series(
        eu.CHECKPOINT, "sz", pd.DataFrame({"date": [dates[2]], "done": [1.0]}), ["done"]
    )
    eu_seen: list[pd.Timestamp] = []

    def fake_range(start: pd.Timestamp, end: pd.Timestamp):
        eu_seen.append(pd.Timestamp(start))
        return pd.DataFrame(columns=eu.SHARE_COLUMNS)

    monkeypatch.setattr(eu, "_szse_range", fake_range)
    eu.fetch_shares(store, config)
    assert eu_seen and eu_seen[0] == pd.Timestamp("2026-12-09")


def test_unpublished_sse_day_is_empty_not_failure(monkeypatch) -> None:
    class FakeAk:
        @staticmethod
        def fund_etf_scale_sse(date: str):
            raise KeyError(
                "None of [Index(['序号', '基金代码', '基金简称'], dtype='object')] "
                "are in the [columns]"
            )

    monkeypatch.setitem(sys.modules, "akshare", types.SimpleNamespace(**{
        "fund_etf_scale_sse": FakeAk.fund_etf_scale_sse,
    }))
    assert eu._sse_day(pd.Timestamp("2026-12-16")).empty
    assert nt._sse_shares(pd.Timestamp("2026-12-16"), {"510300"}).empty


@pytest.mark.parametrize("error", [ValueError("bad date"), KeyError("unexpected")])
def test_sse_structure_and_value_errors_raise(monkeypatch, error) -> None:
    def broken(date: str):
        raise error

    monkeypatch.setitem(sys.modules, "akshare", types.SimpleNamespace(fund_etf_scale_sse=broken))
    with pytest.raises(type(error)):
        eu._sse_day(pd.Timestamp("2026-12-16"))
    with pytest.raises(type(error)):
        nt._sse_shares(pd.Timestamp("2026-12-16"), {"510300"})


def test_sse_missing_columns_raise_instead_of_silent_empty(monkeypatch) -> None:
    raw = pd.DataFrame([{"代码": "510300", "简称": "300ETF", "规模": 1.0}])

    def fake(date: str):
        return raw

    monkeypatch.setitem(sys.modules, "akshare", types.SimpleNamespace(fund_etf_scale_sse=fake))
    with pytest.raises(RuntimeError, match="字段缺失"):
        eu._sse_day(pd.Timestamp("2026-12-16"))
    with pytest.raises(RuntimeError, match="字段缺失"):
        nt._sse_shares(pd.Timestamp("2026-12-16"), {"510300"})


def test_known_empty_sse_day_is_retried_on_next_run(store, monkeypatch) -> None:
    config = _broad_config("510300")
    config.flows["national_team"]["start"] = "2026-12-08"
    dates = ["2026-12-08", "2026-12-09"]
    store.market.upsert_series(
        "nt_prices", "510300", pd.DataFrame({"date": dates, "close": [4.0] * 2}), ["close"]
    )
    calls: list[str] = []

    def fake_sse(day: pd.Timestamp, codes: set[str]):
        calls.append(str(day.date()))
        if len(calls) <= 2:
            # 第一轮两日都返回“未披露/空结果”，不应推进任何水位。
            return pd.DataFrame(columns=nt.SHARE_COLUMNS)
        return pd.DataFrame(
            [{"date": day, "code": "510300", "market": "sh", "name": "x", "shares": 1e8}]
        )

    monkeypatch.setattr(nt, "_sse_shares", fake_sse)
    monkeypatch.setattr(nt, "_szse_shares", lambda *a, **k: pd.DataFrame(columns=nt.SHARE_COLUMNS))
    total, failed = nt.fetch_shares(store, config)
    assert total == 0 and not failed
    assert calls == ["2026-12-08", "2026-12-09"]
    # 第二轮仍会重试同一批日期并成功落库。
    total2, failed2 = nt.fetch_shares(store, config)
    assert total2 > 0 and not failed2
    assert calls[:2] == ["2026-12-08", "2026-12-09"]


def test_http_proxy_no_proxy_and_direct_behavior(monkeypatch) -> None:
    from compass.sources import http as http_mod

    proxy_hits: list[str] = []
    direct_hits: list[str] = []

    class ProxyHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            proxy_hits.append(self.path)
            body = b"via-proxy"
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            return None

    class DirectHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            direct_hits.append(self.path)
            body = b"direct"
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            return None

    proxy = http.server.ThreadingHTTPServer(("127.0.0.1", 0), ProxyHandler)
    direct = http.server.ThreadingHTTPServer(("127.0.0.1", 0), DirectHandler)
    threads = [
        threading.Thread(target=proxy.serve_forever, daemon=True),
        threading.Thread(target=direct.serve_forever, daemon=True),
    ]
    for thread in threads:
        thread.start()
    try:
        monkeypatch.setattr(http_mod._local, "session", None, raising=False)
        proxy_url = f"http://127.0.0.1:{proxy.server_address[1]}"
        direct_url = f"http://127.0.0.1:{direct.server_address[1]}/ping"
        # 1) 真实代理：HTTP_PROXY 指向本地代理，请求外网域名必须经过代理。
        monkeypatch.setenv("HTTP_PROXY", proxy_url)
        monkeypatch.setenv("http_proxy", proxy_url)
        monkeypatch.delenv("NO_PROXY", raising=False)
        monkeypatch.delenv("no_proxy", raising=False)
        monkeypatch.delenv("ALL_PROXY", raising=False)
        monkeypatch.delenv("all_proxy", raising=False)
        response = http_mod.http_get("http://compass-proxy-test.invalid/ping", retries=1, timeout=5)
        assert response.status_code == 200 and response.text == "via-proxy"
        assert proxy_hits == ["http://compass-proxy-test.invalid/ping"]
        # 2) NO_PROXY：同一代理环境下本地地址绕过代理直连。
        monkeypatch.setenv("NO_PROXY", "127.0.0.1")
        monkeypatch.setenv("no_proxy", "127.0.0.1")
        response = http_mod.http_get(direct_url, retries=1, timeout=5)
        assert response.text == "direct"
        assert direct_hits == ["/ping"]
        assert len(proxy_hits) == 1
        # 3) 无代理环境：直连行为不变。
        monkeypatch.delenv("HTTP_PROXY", raising=False)
        monkeypatch.delenv("http_proxy", raising=False)
        monkeypatch.delenv("HTTPS_PROXY", raising=False)
        monkeypatch.delenv("https_proxy", raising=False)
        response = http_mod.http_get(direct_url, retries=1, timeout=5)
        assert response.text == "direct"
        assert direct_hits == ["/ping", "/ping"]
    finally:
        proxy.shutdown()
        direct.shutdown()
        proxy.server_close()
        direct.server_close()


def test_fetch_nav_one_uses_mobile_ua_and_surfaces_api_error(monkeypatch) -> None:
    seen: list[dict] = []

    class Response:
        def __init__(self, payload):
            self._payload = payload

        def json(self):
            return self._payload

    def fake_get(url, **kwargs):
        seen.append(kwargs)
        if len(seen) == 1:
            return Response(
                {"Datas": None, "ErrCode": 61136403, "ErrMsg": "网络繁忙", "Success": False}
            )
        return Response({"Datas": [], "ErrCode": 0, "Success": True, "TotalCount": 0})

    monkeypatch.setattr(eu, "throttle", lambda rate: None)
    monkeypatch.setattr(eu, "http_get", fake_get)
    with pytest.raises(RuntimeError, match="61136403"):
        eu._fetch_nav_one("510300")
    assert seen[0]["headers"]["User-Agent"] == eu.NAV_UA
    assert eu._fetch_nav_one("510300").empty


def test_data_quality_etf_nav_requires_acc_nav() -> None:
    from compass.services.data_quality import dataset_definition

    assert dataset_definition("etf_nav")["fields"] == ["nav", "acc_nav"]


def test_refresh_aliases_cover_new_datasets() -> None:
    from compass.services.refresh import DATASET_STEP_ALIASES

    assert DATASET_STEP_ALIASES["etf_nav"] == "etf_universe"
    assert DATASET_STEP_ALIASES["etf_profile"] == "etf_universe"
    assert DATASET_STEP_ALIASES["nt_holder_reports"] == "national_team"
