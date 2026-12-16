from __future__ import annotations

import sys
import types

import pandas as pd
import pytest

from compass.config import load_config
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


def test_report_title_parser_ignores_quarterly_reports() -> None:
    assert nt.parse_report_period("某基金2025年年度报告") == "2025-12-31"
    assert nt.parse_report_period("某基金2025年中期报告") == "2025-06-30"
    # 同一报告期末的季报不含前十大持有人，不能作为持有人可用日。
    assert nt.parse_report_period("某基金2025年第4季度报告") is None
    payload = {
        "Data": [
            {"TITLE": "某基金2025年第4季度报告", "PUBLISHDATE": "2026-01-22T00:00:00"},
            {"TITLE": "某基金2025年年度报告", "PUBLISHDATE": "2026-03-31T00:00:00"},
        ]
    }
    assert nt.parse_report_publish_dates(payload, ["2025-12-31"]) == {"2025-12-31": "2026-03-31"}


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
    out = eu.sync_catalog(store, config, limit=10)
    assert out["tracking_filled"] == 2
    catalog = store.market.load_etf_catalog()
    assert set(catalog["tracking"]) == {"沪深300指数"}
    profiles = store.market.load_series(eu.PROFILE_DATASET, with_release=True)
    assert not profiles.empty
    assert set(profiles["ref"]) == {"510300", "159919"}
    # 概况是抓取日快照：date/release_date 都是当天，不向历史回填。
    assert set(profiles["date"].dt.strftime("%Y-%m-%d")) == {pd.Timestamp.today().strftime("%Y-%m-%d")}
    assert set(profiles["available_date"].dt.strftime("%Y-%m-%d")) == {
        pd.Timestamp.today().strftime("%Y-%m-%d")
    }
    inception = profiles[(profiles["ref"] == "510300") & (profiles["field"] == "inception_date")]
    assert float(inception["value"].iloc[0]) == pytest.approx(20120504.0)


def test_holder_metadata_uses_publish_date_and_replaces_period(store, monkeypatch) -> None:
    config = _broad_config()
    config.flows["national_team"]["holder_periods"] = 2
    monkeypatch.setattr(nt, "_holder_periods", lambda code: ["2025-12-31", "2025-06-30"])
    monkeypatch.setattr(
        nt, "_holder_publish_dates", lambda code, periods: {"2025-12-31": "2026-03-31"}
    )

    def fake_rows(code: str, period: str):
        return [
            {
                "code": code, "period": period, "holder": "中央汇金投资有限责任公司",
                "shares": 1e8, "pct": 10.0, "group": nt.classify_holder("中央汇金投资有限责任公司"),
            },
            {
                "code": code, "period": period, "holder": "普通持有人",
                "shares": 2e8, "pct": 20.0, "group": "",
            },
        ]

    monkeypatch.setattr(nt, "_holder_rows", fake_rows)
    total, failed = nt.fetch_holders(store, config, force=True)
    assert total == 4 and not failed
    reports = store.market.load_series(nt.HOLDER_REPORTS_DATASET, ref="510300", with_release=True)
    annual = reports[reports["date"] == pd.Timestamp("2025-12-31")]
    assert set(annual["available_date"].dt.strftime("%Y-%m-%d")) == {"2026-03-31"}
    publish = annual[annual["field"] == "publish_date"]
    assert int(publish["value"].iloc[0]) == 20260331
    assert float(annual.loc[annual["field"] == "nt_shares", "value"].iloc[0]) == pytest.approx(1e8)
    interim = reports[reports["date"] == pd.Timestamp("2025-06-30")]
    # 没有实际公告日时退化为法定披露截止日上界，并明确不写 publish_date。
    assert set(interim["available_date"].dt.strftime("%Y-%m-%d")) == {"2025-08-31"}
    assert interim[interim["field"] == "publish_date"].empty

    # 同一报告期修订：整期替换，旧持有人不能残留。
    monkeypatch.setattr(
        nt,
        "_holder_rows",
        lambda code, period: [
            {
                "code": code, "period": period, "holder": "中央汇金资产管理有限责任公司",
                "shares": 5e7, "pct": 5.0, "group": "汇金资管",
            }
        ] if period == "2025-12-31" else fake_rows(code, period),
    )
    total, _ = nt.fetch_holders(store, config, force=True)
    assert total == 3
    holders = store.market.load_nt_holders()
    annual_holders = holders[holders["period"] == "2025-12-31"]
    assert list(annual_holders["holder"]) == ["中央汇金资产管理有限责任公司"]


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
            [
                {
                    "code": code, "period": "2025-12-31", "holder": "中央汇金投资有限责任公司",
                    "shares": 1e8, "pct": 10.0, "group": "汇金投资",
                }
            ]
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
    assert late["holders_total"]["is_confirmed_holding"] is True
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
        pd.DataFrame(
            [
                {
                    "code": code, "period": "2025-12-31", "holder": "中央汇金投资有限责任公司",
                    "shares": 1e8, "pct": 10.0, "group": "汇金投资",
                }
            ]
        )
    )
    early = national_team_view(store, config, as_of="2026-01-15")
    assert early["holders"] == []
    late = national_team_view(store, config, as_of="2026-04-01")
    row = late["holders"][0]
    assert row["availability_basis"] == "statutory_deadline"
    assert row["publish_date"] is None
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
            raise KeyError("None of columns are in the [columns]")

    monkeypatch.setitem(sys.modules, "akshare", types.SimpleNamespace(**{
        "fund_etf_scale_sse": FakeAk.fund_etf_scale_sse,
    }))
    assert eu._sse_day(pd.Timestamp("2026-12-16")).empty
    assert nt._sse_shares(pd.Timestamp("2026-12-16"), {"510300"}).empty


def test_http_session_honors_proxy_environment() -> None:
    from compass.sources import http as http_mod

    assert http_mod.session().trust_env is True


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

    monkeypatch.setattr(eu, "http_get", fake_get)
    with pytest.raises(RuntimeError, match="61136403"):
        eu._fetch_nav_one("510300")
    assert seen[0]["headers"]["User-Agent"] == eu.NAV_UA
    assert eu._fetch_nav_one("510300").empty
