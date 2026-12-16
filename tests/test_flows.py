from __future__ import annotations

import pandas as pd
import pytest

from compass.config import load_config
from compass.services.flows import margin_view, national_team_view
from compass.sources.etf_universe import match_indexes


@pytest.mark.integration
def test_margin_view(seeded_store) -> None:
    view = margin_view(seeded_store)
    assert view["as_of"]
    assert view["latest"]["margin_balance"] is not None
    assert view["series"]
    for metric in ("margin_balance", "balance_ratio", "trade_amt_ratio", "avg_guarantee_ratio", "investor_num"):
        assert metric in view["series"][-1]


@pytest.mark.integration
def test_national_team_view(seeded_store) -> None:
    view = national_team_view(seeded_store, load_config())
    assert view["as_of"]["shares"]
    assert view["broad"]["shares_yi"] > 0
    assert view["etfs"]
    assert view["groups"]
    assert view["total"]["value_yi"] > 0
    assert view["total"]["etf_count"] == len(view["etfs"])
    assert sum(row["value_yi"] or 0 for row in view["etfs"]) == pytest.approx(view["total"]["value_yi"])
    # 宽基拆分必须与合计同时可用，且每个宽基都给出份额与市值两条序列。
    split = view["broad_index_trend"]
    assert len(split["indexes"]) >= 5
    assert len(split["dates"]) == len(next(iter(split["shares"].values())))
    assert all(row["shares_yi"] and row["value_yi"] for row in split["indexes"])


def test_national_team_totals_exclude_unrecognized_holders(store) -> None:
    config = load_config()
    code = config.flows["national_team"]["etfs"][0]["code"]
    shares = pd.DataFrame({"date": ["2026-12-01"], "shares": [2e8]})
    prices = pd.DataFrame({"date": ["2026-12-01"], "close": [4.0]})
    store.market.upsert_series("nt_shares", code, shares, ["shares"])
    store.market.upsert_series("nt_prices", code, prices, ["close"])
    holders = pd.DataFrame(
        [
            {
                "code": code,
                "period": "2025-12-31",
                "holder": "中央汇金投资有限责任公司",
                "shares": 1e8,
                "pct": 50.0,
                "group": "错误的旧分组",
            },
            {
                "code": code,
                "period": "2025-12-31",
                "holder": "某普通资产管理计划",
                "shares": 9e8,
                "pct": 450.0,
                "group": "汇金投资",
            },
        ]
    )
    store.market.upsert_nt_holders(holders)

    view = national_team_view(store, config)
    assert len(view["holders"]) == 1
    assert view["holders"][0]["nt_shares_yi"] == pytest.approx(1.0)
    assert view["holders_total"]["shares_yi"] == pytest.approx(1.0)
    assert view["holders_total"]["value_yi"] == pytest.approx(4.0)
    assert view["total"]["shares_yi"] == pytest.approx(2.0)
    assert view["total"]["value_yi"] == pytest.approx(8.0)
    assert view["total"]["priced_count"] == 1
    assert view["total"]["missing_price_count"] == 0


def test_margin_trend_resamples_stock_not_flow(store) -> None:
    dates = pd.date_range("2026-01-05", periods=10, freq="D")
    frame = pd.DataFrame({
        "date": dates,
        "margin_balance": [100.0 + i for i in range(10)],
        "balance_ratio": [2.0] * 10,
        "trade_amt_ratio": [8.0] * 10,
    })
    store.market.upsert_series("margin", "", frame, ["margin_balance", "balance_ratio", "trade_amt_ratio"])
    view = margin_view(store, trend_range="all", granularity="week")
    assert len(view["trend"]) == 2
    assert view["trend"][-1]["margin_balance"] == pytest.approx(109.0)
    assert view["range_change"]["margin_balance"] == pytest.approx(5.0)
    assert view["trend"][0]["date"] <= view["trend"][-1]["date"]


def test_broad_etf_trend_distinguishes_stock_and_flow(store) -> None:
    config = load_config()
    code = config.flows["national_team"]["etfs"][0]["code"]
    dates = ["2026-01-30", "2026-02-27"]
    shares = pd.DataFrame({"date": dates, "shares": [1e8, 1.2e8]})
    prices = pd.DataFrame({"date": dates, "close": [4.0, 4.0]})
    store.market.upsert_series("nt_shares", code, shares, ["shares"])
    store.market.upsert_series("nt_prices", code, prices, ["close"])
    view = national_team_view(store, config, trend_range="all", granularity="month")
    assert len(view["trend"]) == 2
    last = view["trend"][-1]
    assert last["shares_yi"] == pytest.approx(1.2)
    assert last["net_yi"] == pytest.approx(0.8)
    assert last["cumulative_net_yi"] == pytest.approx(0.8)
    assert view["trend_etf_count"] >= 1
    assert "固定可比样本" in view["trend_basis"]
    # 周期期末标签不得晚于最后一个真实观测日。
    assert view["trend"][-1]["date"] <= view["as_of"]["shares"]
    # 份额流代理显式汇总近 20 日/月度净流入、覆盖数与截止日，避免前端再去拼口径。
    proxy = view["share_flow_proxy"]
    assert proxy["is_confirmed_holding"] is False
    assert proxy["basis"] == "daily_share_flow_proxy"
    assert proxy["as_of"] == "2026-02-27"
    assert proxy["etf_count"] == 1
    assert proxy["net_20d_yi"] == pytest.approx(0.8)
    assert proxy["net_20d_coverage"] == "1/1"
    assert proxy["monthly_flow"][-1]["month"] == "2026-02"
    assert proxy["monthly_flow"][-1]["net_yi"] == pytest.approx(0.8)
    assert view["confirmed_holdings"]["is_confirmed_holding"] is True
    assert "value_yi" in view["confirmed_holdings"]


def test_margin_view_exposes_yoy_and_honest_empty_guarantee(store, tmp_path) -> None:
    frame = pd.DataFrame({
        "date": ["2025-01-02", "2025-06-02", "2026-01-02"],
        "margin_balance": [100.0, 105.0, 110.0],
        "balance_ratio": [2.0, 2.5, 2.4],
        "trade_amt_ratio": [8.0, 8.5, 9.0],
        "avg_guarantee_ratio": [240.0, 250.0, 260.0],
    })
    store.market.upsert_series(
        "margin",
        "",
        frame,
        ["margin_balance", "balance_ratio", "trade_amt_ratio", "avg_guarantee_ratio"],
    )
    view = margin_view(store, trend_range="all", granularity="week")
    assert view["yoy"]["margin_balance"]["delta"] == pytest.approx(10.0)
    assert view["yoy"]["margin_balance"]["pct"] == pytest.approx(10.0)
    assert view["yoy"]["margin_balance"]["base_date"] == "2025-01-02"
    assert view["yoy"]["avg_guarantee_ratio"]["delta"] == pytest.approx(20.0)
    # 缺少维持担保比例/一年历史时不伪造：明确返回空值，由前端展示空态。
    from compass.storage.repositories import Store

    partial_store = Store(tmp_path / "margin-partial.db")
    partial_store.init()
    partial_store.market.upsert_series(
        "margin",
        "",
        pd.DataFrame({"date": ["2026-01-02"], "margin_balance": [100.0]}),
        ["margin_balance"],
    )
    partial = margin_view(partial_store, trend_range="all", granularity="week")
    assert partial["latest"]["avg_guarantee_ratio"] is None
    assert partial["yoy"]["avg_guarantee_ratio"]["delta"] is None
    assert partial["yoy"]["margin_balance"]["delta"] is None


def test_share_flow_proxy_scope_is_broad_with_44_of_58_denominator(store) -> None:
    config = load_config()
    items = config.flows["national_team"]["etfs"]
    broad_codes = [item["code"] for item in items if item.get("kind") == "broad"]
    all_codes = [item["code"] for item in items]
    assert len(broad_codes) == 44
    assert len(all_codes) == 58
    code = broad_codes[0]
    dates = ["2026-02-26", "2026-02-27"]
    store.market.upsert_series(
        "nt_shares", code, pd.DataFrame({"date": dates, "shares": [1e8, 1.1e8]}), ["shares"]
    )
    store.market.upsert_series(
        "nt_prices", code, pd.DataFrame({"date": dates, "close": [4.0, 4.0]}), ["close"]
    )
    view = national_team_view(store, config, as_of="2026-03-01")
    proxy = view["share_flow_proxy"]
    assert proxy["scope"] == "broad"
    assert proxy["scope_count"] == 44
    assert proxy["configured_count"] == 58
    assert proxy["etf_count"] == 1
    assert proxy["as_of"] == "2026-02-27"
    assert proxy["net_20d_coverage"] == "1/1"
    assert proxy["monthly_flow"][-1]["month"] == "2026-02"


def test_share_flow_proxy_does_not_fall_back_to_total_when_broad_empty(store) -> None:
    config = load_config()
    items = config.flows["national_team"]["etfs"]
    non_broad = next(item for item in items if item.get("kind") != "broad")
    dates = ["2026-02-26", "2026-02-27"]
    store.market.upsert_series(
        "nt_shares", non_broad["code"], pd.DataFrame({"date": dates, "shares": [1e8, 1.1e8]}), ["shares"]
    )
    store.market.upsert_series(
        "nt_prices", non_broad["code"], pd.DataFrame({"date": dates, "close": [1.0, 1.0]}), ["close"]
    )
    view = national_team_view(store, config, as_of="2026-03-01")
    proxy = view["share_flow_proxy"]
    assert view["total"]["etf_count"] == 1
    # 代理作用域固定 broad：非宽基数据不得静默回退成代理总量。
    assert proxy["etf_count"] == 0
    assert proxy["shares_yi"] is None
    assert proxy["as_of"] is None
    assert proxy["monthly_flow"] == []
    assert proxy["net_20d_yi"] is None
    assert view["empty_reason"] == "no_broad_share_data"


def test_confirmed_holdings_visible_without_any_nt_shares(store) -> None:
    config = load_config()
    code = config.flows["national_team"]["etfs"][0]["code"]
    store.market.upsert_nt_holders(
        pd.DataFrame([{
            "code": code, "period": "2025-06-30", "holder": "中央汇金投资有限责任公司",
            "shares": 1e8, "pct": 50.0, "group": "汇金投资",
        }])
    )
    view = national_team_view(store, config, as_of="2026-01-01")
    assert len(view["holders"]) == 1
    confirmed = view["confirmed_holdings"]
    assert confirmed["is_confirmed_holding"] is True
    assert confirmed["etf_count"] == 1
    assert confirmed["shares_yi"] == pytest.approx(1.0)
    # 无价格时保留份额并明确缺价数量，不清空整块确认持仓。
    assert confirmed["value_yi"] is None
    assert confirmed["priced_count"] == 0
    assert confirmed["missing_price_count"] == 1
    proxy = view["share_flow_proxy"]
    assert proxy["etf_count"] == 0
    assert proxy["as_of"] is None
    assert view["as_of"]["shares"] is None
    assert view["empty_reason"] == "no_share_data"


def test_confirmed_holdings_reports_mixed_periods(store) -> None:
    config = load_config()
    codes = [item["code"] for item in config.flows["national_team"]["etfs"][:2]]
    store.market.upsert_nt_holders(
        pd.DataFrame([
            {
                "code": codes[0], "period": "2025-12-31", "holder": "中央汇金投资有限责任公司",
                "shares": 1e8, "pct": 40.0, "group": "汇金投资",
            },
            {
                "code": codes[1], "period": "2025-06-30", "holder": "中央汇金资产管理有限责任公司",
                "shares": 2e8, "pct": 30.0, "group": "汇金资管",
            },
        ])
    )
    view = national_team_view(store, config, as_of="2026-04-01")
    confirmed = view["confirmed_holdings"]
    assert confirmed["etf_count"] == 2
    assert confirmed["mixed_periods"] is True
    assert confirmed["oldest_period"] == "2025-06-30"
    assert confirmed["periods"] == {"2025-12-31": 1, "2025-06-30": 1}


def test_share_flow_proxy_as_of_matches_broad_summary(store) -> None:
    config = load_config()
    broad_codes = [
        item["code"] for item in config.flows["national_team"]["etfs"] if item.get("kind") == "broad"
    ][:2]
    store.market.upsert_series(
        "nt_shares", broad_codes[0],
        pd.DataFrame({"date": ["2026-02-19", "2026-02-27"], "shares": [1e8, 1.1e8]}), ["shares"],
    )
    store.market.upsert_series(
        "nt_shares", broad_codes[1],
        pd.DataFrame({"date": ["2026-02-19"], "shares": [2e8]}), ["shares"],
    )
    view = national_team_view(store, config, as_of="2026-03-01")
    broad = view["broad"]
    proxy = view["share_flow_proxy"]
    # 代理截止日与顶部宽基汇总一致（成员最后观测日的最小值），不是全库最大观测日。
    assert broad["as_of"] == "2026-02-19"
    assert proxy["as_of"] == broad["as_of"]
    assert view["as_of"]["shares"] == "2026-02-27"


def test_window_net_flow_is_unknown_if_any_component_price_missing(store) -> None:
    config = load_config()
    codes = [item["code"] for item in config.flows["national_team"]["etfs"][:2]]
    rows = []
    prices = []
    for j, code in enumerate(codes):
        rows.append({"date": "2026-12-01", "code": code, "shares": 1e8})
        rows.append({"date": "2026-12-02", "code": code, "shares": 1.1e8})
        rows.append({"date": "2026-12-03", "code": code, "shares": 1.2e8})
        prices.append({"date": "2026-12-01", "code": code, "close": 4.0})
        if j == 0:
            prices.append({"date": "2026-12-03", "code": code, "close": 4.0})
        else:
            prices.extend([
                {"date": "2026-12-02", "code": code, "close": 4.0},
                {"date": "2026-12-03", "code": code, "close": 4.0},
            ])
    shares = pd.DataFrame(rows)
    price_frame = pd.DataFrame(prices)
    for code, group in shares.groupby("code"):
        store.market.upsert_series("nt_shares", code, group, ["shares"])
    for code, group in price_frame.groupby("code"):
        store.market.upsert_series("nt_prices", code, group, ["close"])
    view = national_team_view(store, config)
    assert view["total"]["net_5d_yi"] is None
    assert view["total"]["net_5d_coverage"] != "2/2"


def _broad_codes(config, count: int) -> list[str]:
    return [i["code"] for i in config.flows["national_team"]["etfs"] if i.get("kind") == "broad"][:count]


def test_broad_index_trend_splits_shares_and_market_value(store) -> None:
    config = load_config()
    config.flows["national_team"]["etfs"] = [
        {"code": "A1", "market": "sh", "name": "300ETF-A", "group": "沪深300", "kind": "broad"},
        {"code": "A2", "market": "sh", "name": "300ETF-B", "group": "沪深300", "kind": "broad"},
        {"code": "B1", "market": "sh", "name": "500ETF-A", "group": "中证500", "kind": "broad"},
    ]
    dates = ["2026-01-30", "2026-02-27"]
    for code, shares, close in (
        ("A1", [1e8, 1.2e8], 4.0),
        ("A2", [2e8, 2.0e8], 2.0),
        ("B1", [3e8, 3.3e8], 1.0),
    ):
        store.market.upsert_series(
            "nt_shares", code, pd.DataFrame({"date": dates, "shares": shares}), ["shares"]
        )
        store.market.upsert_series(
            "nt_prices", code, pd.DataFrame({"date": dates, "close": [close, close]}), ["close"]
        )

    view = national_team_view(store, config, trend_range="all", granularity="month")
    split = view["broad_index_trend"]
    # 月末标签不得晚于最后一个真实观测日。
    assert split["dates"] == ["2026-01-31", "2026-02-27"]
    assert split["shares"]["沪深300"] == pytest.approx([3.0, 3.2])
    assert split["shares"]["中证500"] == pytest.approx([3.0, 3.3])
    # 市值 = 份额 × 收盘价，按同一宽基内全部成员求和。
    assert split["value"]["沪深300"] == pytest.approx([8.0, 8.8])
    assert split["value"]["中证500"] == pytest.approx([3.0, 3.3])
    top = split["indexes"][0]
    assert top["index"] in {"沪深300", "中证500"}
    assert top["shares_yi"] == pytest.approx(3.3 if top["index"] == "中证500" else 3.2)
    assert top["value_yi"] == pytest.approx(3.3 if top["index"] == "中证500" else 8.8)


def test_broad_index_trend_adds_members_at_listing_and_keeps_unknown_periods(store) -> None:
    config = load_config()
    config.flows["national_team"]["etfs"] = [
        {"code": "A1", "market": "sh", "name": "300ETF-A", "group": "沪深300", "kind": "broad"},
        {"code": "A2", "market": "sh", "name": "300ETF-B", "group": "沪深300", "kind": "broad"},
    ]
    # A2 自 2 月才有份额：1 月不能把它算成“缺失”，2 月之后才纳入。
    store.market.upsert_series(
        "nt_shares", "A1",
        pd.DataFrame({"date": ["2026-01-30", "2026-02-27", "2026-03-31"], "shares": [1e8, 1.1e8, 1.2e8]}),
        ["shares"],
    )
    store.market.upsert_series(
        "nt_shares", "A2",
        pd.DataFrame({"date": ["2026-02-27"], "shares": [2e8]}),
        ["shares"],
    )
    for code, close in (("A1", 4.0), ("A2", 2.0)):
        store.market.upsert_series(
            "nt_prices", code,
            pd.DataFrame({"date": ["2026-01-30", "2026-02-27", "2026-03-31"], "close": [close] * 3}),
            ["close"],
        )

    view = national_team_view(store, config, trend_range="all", granularity="month")
    split = view["broad_index_trend"]
    # 1 月只有 A1；2 月 A2 上市后纳入；3 月 A2 整月无观测，该期未知，
    # 不能只用 A1 的部分合计冒充完整。
    assert split["shares"]["沪深300"][:2] == pytest.approx([1.0, 3.1])
    assert split["shares"]["沪深300"][2] is None
    assert split["value"]["沪深300"][:2] == pytest.approx([4.0, 8.4])


def test_missing_whole_month_makes_pool_flow_unknown(store) -> None:
    config = load_config()
    codes = _broad_codes(config, 2)
    months = ["2026-01-30", "2026-02-27", "2026-03-31"]
    series = {codes[0]: [1.0e8, 1.2e8, 1.3e8], codes[1]: [1.0e8, None, 1.2e8]}
    for code, values in series.items():
        rows = [{"date": d, "shares": v} for d, v in zip(months, values, strict=True) if v is not None]
        store.market.upsert_series("nt_shares", code, pd.DataFrame(rows), ["shares"])
        prices = pd.DataFrame({"date": [r["date"] for r in rows], "close": [4.0] * len(rows)})
        store.market.upsert_series("nt_prices", code, prices, ["close"])

    view = national_team_view(store, config, trend_range="all", granularity="month")
    by_month = {row["date"][:7]: row for row in view["trend"]}
    feb = by_month["2026-02"]
    # 已纳入样本的 ETF 整月无观测：全池净申购与完整累计都必须是未知，而不是部分合计。
    assert feb["net_yi"] is None
    assert feb["cumulative_net_yi"] is None
    assert feb["coverage"] == 1
    assert feb["etf_count"] == 2
    mar = by_month["2026-03"]
    assert mar["net_yi"] == pytest.approx(1.2)
    assert mar["cumulative_net_yi"] is None
    assert mar["known_cumulative_net_yi"] == pytest.approx(1.2)
    feb_month = next(row for row in view["monthly_flow"] if row["month"] == "2026-02")
    assert feb_month["net_yi"] is None


def test_flow_period_with_split_is_unknown() -> None:
    from compass.services.flows import _aggregate_flow_periods

    frame = pd.DataFrame({
        "date": pd.to_datetime(["2026-01-30", "2026-02-27", "2026-03-31"]),
        "code": ["A"] * 3,
        "d_shares": [float("nan"), float("nan"), 0.1],
        "net_amount": [float("nan"), float("nan"), 0.4],
        "split": [False, True, False],
    })
    out = _aggregate_flow_periods(frame, "ME", codes=["A"])
    assert pd.isna(out.loc[pd.Timestamp("2026-02-28")])
    assert out.loc[pd.Timestamp("2026-03-31")] == pytest.approx(0.4)


def test_stale_etf_is_excluded_from_window_net_flow(store) -> None:
    config = load_config()
    fresh_code, stale_code = _broad_codes(config, 2)
    fresh_dates = ["2026-11-25", "2026-11-26", "2026-11-27"]
    stale_dates = ["2026-01-05", "2026-01-06", "2026-01-07"]
    for code, dates in ((fresh_code, fresh_dates), (stale_code, stale_dates)):
        shares = pd.DataFrame({"date": dates, "shares": [1.0e8, 1.1e8, 1.2e8]})
        prices = pd.DataFrame({"date": dates, "close": [4.0, 4.0, 4.0]})
        store.market.upsert_series("nt_shares", code, shares, ["shares"])
        store.market.upsert_series("nt_prices", code, prices, ["close"])

    view = national_team_view(store, config)
    total = view["total"]
    assert total["net_5d_yi"] is None
    assert total["net_5d_coverage"] == "1/2"
    assert stale_code in total["stale_codes"]
    # 聚合混入陈旧成员时，总量与市值都不能冒充完整；单只 ETF 保留最后已知值。
    assert total["shares_yi"] is None
    assert total["value_yi"] is None
    assert total["stale_count"] == 1
    stale_row = next(row for row in view["etfs"] if row["code"] == stale_code)
    assert stale_row["shares_yi"] == pytest.approx(1.2)
    assert stale_row["as_of"] == "2026-01-07"
    assert stale_row["stale_count"] == 1


def test_missing_prices_do_not_become_zero_cumulative_flows(store) -> None:
    config = load_config()
    code = config.flows["national_team"]["etfs"][0]["code"]
    dates = ["2026-01-30", "2026-02-27", "2026-03-31"]
    shares = pd.DataFrame({"date": dates, "shares": [1e8, 1.2e8, 1.3e8]})
    prices = pd.DataFrame({"date": [dates[0], dates[2]], "close": [4.0, 4.0]})
    store.market.upsert_series("nt_shares", code, shares, ["shares"])
    store.market.upsert_series("nt_prices", code, prices, ["close"])
    view = national_team_view(store, config, trend_range="all", granularity="month")
    by_date = {row["date"]: row for row in view["trend"]}
    middle = next(row for date, row in by_date.items() if date.startswith("2026-02"))
    assert middle["net_yi"] is None
    assert middle["cumulative_net_yi"] is None
    assert middle["known_cumulative_net_yi"] == pytest.approx(0.0)
    march = next(row for date, row in by_date.items() if date.startswith("2026-03"))
    assert march["known_cumulative_net_yi"] == pytest.approx(0.4)
    assert march["cumulative_net_yi"] is None
    assert middle["missing_price_count"] == 1
    assert any(row["missing_price_count"] for row in view["trend"])
    assert view["price_coverage"]["etf_count"] >= 1
    assert view["range_change"]["shares_yi"] == pytest.approx(0.3)
    # 周/月频整期无价：市值是未知，不能拿上期收盘价回填。
    feb_pos = view["broad_index_trend"]["dates"].index("2026-02-28")
    assert view["broad_index_trend"]["value"]["沪深300"][feb_pos] is None


def test_national_team_total_marks_missing_prices(store) -> None:
    config = load_config()
    code = config.flows["national_team"]["etfs"][0]["code"]
    shares = pd.DataFrame({"date": ["2026-12-01"], "shares": [1e8]})
    store.market.upsert_series("nt_shares", code, shares, ["shares"])

    view = national_team_view(store, config)
    assert view["total"]["value_yi"] is None
    assert view["total"]["priced_count"] == 0
    assert view["total"]["missing_price_count"] == 1


def test_view_without_share_data_reports_configuration(store) -> None:
    config = load_config()
    view = national_team_view(store, config)
    # 没有份额数据不等于没有配置：必须暴露配置池与缺失代码，供首次抓取失败时定位。
    assert view["configured_count"] == len(config.flows["national_team"]["etfs"])
    assert len(view["missing_codes"]) == view["configured_count"]
    assert view["trend"] == []
    assert view["trend_note"]
    assert view["broad"] == {} and view["total"] == {}


def test_configured_etf_without_data_is_not_silently_dropped(store) -> None:
    config = load_config()
    code = _broad_codes(config, 1)[0]
    store.market.upsert_series(
        "nt_shares", code, pd.DataFrame({"date": ["2026-12-01"], "shares": [1e8]}), ["shares"]
    )
    store.market.upsert_series(
        "nt_prices", code, pd.DataFrame({"date": ["2026-12-01"], "close": [4.0]}), ["close"]
    )
    config.raw["flows"]["national_team"]["etfs"].append(
        {"code": "999999", "market": "sh", "name": "无数据ETF", "group": "测试", "kind": "broad"}
    )
    view = national_team_view(store, config)
    assert "999999" in view["missing_codes"]
    assert code not in view["missing_codes"]
    assert view["configured_count"] == len(config.flows["national_team"]["etfs"])
    assert all(row["code"] != "999999" for row in view["etfs"])


def test_long_trend_clips_to_available_history(store) -> None:
    config = load_config()
    code = _broad_codes(config, 1)[0]
    dates = ["2026-11-02", "2026-11-09", "2026-11-16", "2026-11-23", "2026-12-01"]
    shares = pd.DataFrame({"date": dates, "shares": [1.0e8 + i * 1e7 for i in range(len(dates))]})
    prices = pd.DataFrame({"date": dates, "close": [4.0] * len(dates)})
    store.market.upsert_series("nt_shares", code, shares, ["shares"])
    store.market.upsert_series("nt_prices", code, prices, ["close"])

    view = national_team_view(store, config, trend_range="5y", granularity="week")
    # 数据只有数周时，“5 年”不能返回空图：窗口裁剪到数据首日并说明实际起点。
    assert view["trend"]
    assert view["trend_start"] == "2026-11-02"
    assert "裁剪" in view["trend_note"]
    assert view["trend_etf_count"] == 1

    view_all = national_team_view(store, config, trend_range="all", granularity="week")
    assert view_all["trend_start"] == "2026-11-02"
    assert "固定可比样本自数据首日" in view_all["trend_note"]


def test_stale_price_blocks_single_etf_value(store) -> None:
    config = load_config()
    code = _broad_codes(config, 1)[0]
    store.market.upsert_series(
        "nt_shares", code, pd.DataFrame({"date": ["2026-12-08"], "shares": [1e8]}), ["shares"]
    )
    store.market.upsert_series(
        "nt_prices", code, pd.DataFrame({"date": ["2026-10-01"], "close": [4.0]}), ["close"]
    )
    view = national_team_view(store, config)
    row = next(r for r in view["etfs"] if r["code"] == code)
    # 价格停留在两个月前时，不能把它乘上最新份额冒充当前市值。
    assert row["value_yi"] is None
    assert row["stale_price_codes"] == [code]
    assert row["stale_price_count"] == 1
    assert row["priced_count"] == 0


def test_flows_cache_invalidates_on_revision_and_holders(store) -> None:
    from compass.services.queries import Queries

    config = load_config()
    code = _broad_codes(config, 1)[0]
    store.market.upsert_series(
        "nt_shares", code, pd.DataFrame({"date": ["2026-12-01"], "shares": [1e8]}), ["shares"]
    )
    store.market.upsert_series(
        "nt_prices", code, pd.DataFrame({"date": ["2026-12-01"], "close": [4.0]}), ["close"]
    )
    store.market.upsert_nt_holders(pd.DataFrame([{
        "code": code, "period": "2025-12-31", "holder": "中央汇金投资有限责任公司",
        "shares": 1e8, "pct": 50.0, "group": "汇金投资",
    }]))
    queries = Queries(store, config)
    assert queries.flows()["national_team"]["holders_total"]["shares_yi"] == pytest.approx(1.0)

    # 同日数值修订：日期与行数不变，缓存必须失效。
    store.market.upsert_series(
        "nt_shares", code, pd.DataFrame({"date": ["2026-12-01"], "shares": [2e8]}), ["shares"]
    )
    assert queries.flows()["national_team"]["total"]["shares_yi"] == pytest.approx(2.0)

    # 定期报告持仓更新：nt_holders 不参与 observations 版本，必须单独纳入缓存键。
    store.market.upsert_nt_holders(pd.DataFrame([{
        "code": code, "period": "2025-12-31", "holder": "中央汇金投资有限责任公司",
        "shares": 1.5e8, "pct": 60.0, "group": "汇金投资",
    }]))
    assert queries.flows()["national_team"]["holders_total"]["shares_yi"] == pytest.approx(1.5)


def test_match_indexes_uses_tracking_and_excludes_enhanced() -> None:
    config = load_config()
    catalog = pd.DataFrame(
        [
            {"code": "510300", "name": "300ETF", "market": "sh", "tracking": "沪深300指数"},
            {"code": "510310", "name": "HS300ETF", "market": "sh", "tracking": "沪深300指数"},
            {"code": "562070", "name": "300ETF增", "market": "sh", "tracking": "沪深300指数"},
            {"code": "159628", "name": "国证2000ETF万家", "market": "sz", "tracking": "国证2000指数"},
            {"code": "563360", "name": "A500基金", "market": "sh", "tracking": "中证A500指数"},
            {"code": "159915", "name": "创业板ETF易方达", "market": "sz", "tracking": "创业板指数"},
            {"code": "159949", "name": "创业板50ETF华安", "market": "sz", "tracking": "创业板50指数"},
        ]
    )
    mapped = match_indexes(catalog, config)
    by_code = dict(zip(mapped["code"], mapped["index"], strict=True))
    assert by_code["510300"] == "沪深300"
    assert by_code["510310"] == "沪深300"
    # 名称含“增/增强”的策略产品不计入纯被动口径。
    assert by_code["562070"] == ""
    # 国证2000 与中证2000 是两个指数，不能被关键词误并。
    assert by_code["159628"] == ""
    assert by_code["563360"] == "中证A500"
    assert by_code["159915"] == "创业板"
    assert by_code["159949"] == "创业板"


def test_universe_aggregates_report_market_total_and_pool_coverage(store) -> None:
    config = load_config()
    store.market.upsert_etf_catalog(
        [
            {"code": "510300", "name": "300ETF", "market": "sh", "tracking": "沪深300指数"},
            {"code": "510310", "name": "HS300ETF", "market": "sh", "tracking": "沪深300指数"},
            {"code": "159628", "name": "国证2000ETF万家", "market": "sz", "tracking": "国证2000指数"},
        ]
    )
    shares = {
        "510300": [100e8, 110e8],
        "510310": [50e8, 55e8],
    }
    for code, values in shares.items():
        store.market.upsert_series(
            "etf_universe_shares",
            code,
            pd.DataFrame({"date": ["2026-12-10", "2026-12-11"], "shares": values}),
            ["shares"],
        )
    store.market.upsert_series(
        "etf_universe_prices", "510300", pd.DataFrame({"date": ["2026-12-11"], "close": [4.0]}), ["close"]
    )
    store.market.upsert_series(
        "etf_universe_prices", "510310", pd.DataFrame({"date": ["2026-12-11"], "close": [2.0]}), ["close"]
    )
    config.flows["national_team"]["etfs"] = [
        {"code": "510300", "market": "sh", "name": "300ETF", "group": "沪深300", "kind": "broad"}
    ]

    view = national_team_view(store, config)
    assert view["universe"]["mapped_count"] == 2
    assert view["universe"]["tracking_missing"] == 0
    row = view["index_aggregates"][0]
    assert row["index"] == "沪深300"
    assert row["etf_count"] == 2
    assert row["shares_yi"] == pytest.approx(165.0)
    assert row["d_shares_5_yi"] == pytest.approx(15.0)
    assert row["net_today_yi"] == pytest.approx(50.0)
    assert row["pool_count"] == 1
    assert row["coverage_pct"] == pytest.approx(110 / 165 * 100)
    assert row["stale_count"] == 0
    # 全市场市值 = 各成员份额 × 当期收盘价之和。
    assert row["value_yi"] == pytest.approx(110 * 4.0 + 55 * 2.0)
    assert row["value_priced_count"] == 2


def test_universe_value_is_unknown_when_any_price_is_stale(store) -> None:
    config = load_config()
    store.market.upsert_etf_catalog(
        [
            {"code": "510300", "name": "300ETF", "market": "sh", "tracking": "沪深300指数"},
            {"code": "510310", "name": "HS300ETF", "market": "sh", "tracking": "沪深300指数"},
        ]
    )
    for code, values in (("510300", [100e8, 110e8]), ("510310", [50e8, 55e8])):
        store.market.upsert_series(
            "etf_universe_shares", code,
            pd.DataFrame({"date": ["2026-12-10", "2026-12-11"], "shares": values}),
            ["shares"],
        )
    store.market.upsert_series(
        "etf_universe_prices", "510300", pd.DataFrame({"date": ["2026-12-11"], "close": [4.0]}), ["close"]
    )
    # 停在 40 天前的价格不能乘最新份额冒充当前市值。
    store.market.upsert_series(
        "etf_universe_prices", "510310", pd.DataFrame({"date": ["2026-11-01"], "close": [2.0]}), ["close"]
    )
    config.flows["national_team"]["etfs"] = [
        {"code": "510300", "market": "sh", "name": "300ETF", "group": "沪深300", "kind": "broad"}
    ]

    view = national_team_view(store, config)
    row = view["index_aggregates"][0]
    assert row["value_yi"] is None
    assert row["value_priced_count"] == 1


def test_universe_aggregate_keeps_stale_out_of_today_amount(store) -> None:
    config = load_config()
    store.market.upsert_etf_catalog(
        [
            {"code": "510300", "name": "300ETF", "market": "sh", "tracking": "沪深300指数"},
            {"code": "510310", "name": "HS300ETF", "market": "sh", "tracking": "沪深300指数"},
        ]
    )
    store.market.upsert_series(
        "etf_universe_shares",
        "510300",
        pd.DataFrame({"date": ["2026-12-10", "2026-12-11"], "shares": [100e8, 110e8]}),
        ["shares"],
    )
    store.market.upsert_series(
        "etf_universe_shares",
        "510310",
        pd.DataFrame({"date": ["2026-12-08", "2026-12-09"], "shares": [50e8, 55e8]}),
        ["shares"],
    )
    for code, price in (("510300", 4.0), ("510310", 2.0)):
        store.market.upsert_series(
            "etf_universe_prices", code, pd.DataFrame({"date": ["2026-12-11"], "close": [price]}), ["close"]
        )
    config.flows["national_team"]["etfs"] = [
        {"code": "999999", "market": "sh", "name": "无数据ETF", "group": "沪深300", "kind": "broad"}
    ]

    view = national_team_view(store, config)
    row = view["index_aggregates"][0]
    assert row["stale_count"] == 1
    # 份额停留在旧日期的成员不能把旧变化当成当日净申购。
    assert row["net_today_yi"] == pytest.approx(40.0)
    assert row["priced_count"] == 1


def test_universe_today_amount_ignores_stale_prices(store) -> None:
    """当日净申购与市值用同一新鲜度窗口：几十天前的价格不能给当日份额变化计价。"""
    config = load_config()
    store.market.upsert_etf_catalog(
        [
            {"code": "510300", "name": "300ETF", "market": "sh", "tracking": "沪深300指数"},
            {"code": "510310", "name": "HS300ETF", "market": "sh", "tracking": "沪深300指数"},
        ]
    )
    for code, values in (("510300", [100e8, 110e8]), ("510310", [50e8, 55e8])):
        store.market.upsert_series(
            "etf_universe_shares",
            code,
            pd.DataFrame({"date": ["2026-12-10", "2026-12-11"], "shares": values}),
            ["shares"],
        )
    # 510300 的价格停在 40 天前，510310 的价格仍在 7 天窗口内。
    store.market.upsert_series(
        "etf_universe_prices", "510300", pd.DataFrame({"date": ["2026-11-01"], "close": [4.0]}), ["close"]
    )
    store.market.upsert_series(
        "etf_universe_prices", "510310", pd.DataFrame({"date": ["2026-12-05"], "close": [2.0]}), ["close"]
    )
    config.flows["national_team"]["etfs"] = [
        {"code": "510300", "market": "sh", "name": "300ETF", "group": "沪深300", "kind": "broad"}
    ]

    row = national_team_view(store, config)["index_aggregates"][0]

    # 只有窗口内的 510310 参与当日净申购：5 亿份 × 2.0 元 = 10 亿元。
    assert row["priced_count"] == 1
    assert row["net_today_yi"] == pytest.approx(10.0)
    # 市值口径同样因为 510300 价格陈旧而整体置空。
    assert row["value_yi"] is None


def test_national_team_day_granularity_keeps_only_trading_days(store) -> None:
    config = load_config()
    code = str(config.flows["national_team"]["etfs"][0]["code"])
    dates = ["2026-12-03", "2026-12-04", "2026-12-07", "2026-12-08"]  # 含跨周末
    store.market.upsert_series(
        "nt_shares",
        code,
        pd.DataFrame({"date": dates, "shares": [100e8, 110e8, 120e8, 130e8]}),
        ["shares"],
    )
    store.market.upsert_series(
        "nt_prices", code, pd.DataFrame({"date": dates, "close": [4.0] * len(dates)}), ["close"]
    )

    view = national_team_view(store, config, trend_range="1y", granularity="day")
    trend_dates = [row["date"] for row in view["trend"]]
    assert trend_dates == dates
    assert "2026-12-05" not in trend_dates
    assert view["trend"][-1]["net_yi"] == pytest.approx(40.0)

