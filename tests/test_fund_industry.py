from __future__ import annotations

import pandas as pd
import pytest

from compass.config import load_config
from compass.domain.fund_reports import disclosure_deadline
from compass.services.flows import fund_industry_view
from compass.sources import fund_industry as fi
from compass.sources import fund_nav

MAPPING = {"600519": "801120", "000858": "801120", "600276": "801150"}


def _section(period: str, rows: list[tuple[str, str, float]]) -> str:
    body = "".join(
        f"<tr><td>{i + 1}</td><td>{code}</td><td>{name}</td><td>-</td>"
        f"<td>{pct}%</td><td>10.0</td><td>{pct * 100:.2f}</td></tr>"
        for i, (code, name, pct) in enumerate(rows)
    )
    return f"<h4>某基金 {period}股票投资明细 截止至：{period}</h4><table>{body}</table>"


def test_parse_holdings_splits_scopes_and_drops_noise() -> None:
    top = [(f"60000{i}", f"股{i}", 1.5) for i in range(10)]
    top.append(("600999", "打新获配", 0.0))
    full = [(f"60000{i}", f"股{i}", 1.2) for i in range(25)]
    html = _section("2026-09-30", top) + _section("2026-06-30", full)
    sections = fi.parse_holdings(html)
    assert [s["period"] for s in sections] == ["2026-09-30", "2026-06-30"]
    assert [s["scope"] for s in sections] == ["top10", "full"]
    # 占净值 0.00% 的打新获配属于噪声，不能进入行业求和。
    assert len(sections[0]["holdings"]) == 10
    assert len(sections[1]["holdings"]) == 25


def test_industry_of_handles_hk_and_unmapped() -> None:
    assert fi._industry_of("600519", MAPPING) == "801120"
    assert fi._industry_of("00700", MAPPING) == "HK"
    assert fi._industry_of("688999", MAPPING) == "UNMAPPED"


def test_series_sums_stocks_into_industries() -> None:
    sections = [
        {"period": "2026-06-30", "scope": "full",
         "holdings": [{"code": "600519", "name": "茅台", "pct": 5.0},
                      {"code": "000858", "name": "五粮液", "pct": 3.0}]},
        {"period": "2026-09-30", "scope": "top10",
         "holdings": [{"code": "600519", "name": "茅台", "pct": 6.0},
                      {"code": "00700", "name": "腾讯", "pct": 2.0}]},
    ]
    frames = fi._series(sections, MAPPING, top_periods=2)
    full = frames[fi.FULL_DATASET].iloc[0]
    assert full["801120"] == pytest.approx(8.0)
    assert pd.isna(full["801150"])
    top = frames[fi.TOP_DATASET].iloc[0]
    assert top["801120"] == pytest.approx(6.0)
    assert top["HK"] == pytest.approx(2.0)


def _seed(store) -> None:
    store.market.upsert_fund_catalog(
        [
            {"code": "000001", "name": "甲基金A", "type": "混合型-偏股", "base": "甲基金"},
            {"code": "000002", "name": "乙基金A", "type": "股票型", "base": "乙基金"},
        ]
    )
    for code, nav in (("000001", 100.0), ("000002", 300.0)):
        for date in ("2025-12-31", "2026-06-30", "2026-09-30"):
            store.market.upsert_series(
                "fund_positions", code,
                pd.DataFrame([{"date": date, "stock_pct": 88.0, "nav_yi": nav}]),
                ["stock_pct", "nav_yi"],
            )
    # 全量口径：上期与本期
    store.market.upsert_series(
        "fund_holdings_full", "000001",
        pd.DataFrame([
            {"date": "2025-12-31", "801120": 7.0, "801150": 2.0},
            {"date": "2026-06-30", "801120": 8.0, "801150": 2.0},
        ]),
        ["801120", "801150"],
    )
    store.market.upsert_series(
        "fund_holdings_full", "000002",
        pd.DataFrame([
            {"date": "2025-12-31", "801120": 8.0},
            {"date": "2026-06-30", "801120": 10.0},
        ]),
        ["801120"],
    )
    store.market.upsert_series(
        "fund_holdings_top10", "000001",
        pd.DataFrame([{"date": "2026-09-30", "801120": 6.0}]),
        ["801120"],
    )


def test_fund_industry_view_weights_by_net_asset(store) -> None:
    _seed(store)
    view = fund_industry_view(store, load_config())
    assert view["as_of"] == "2026-06-30"
    rows = {r["name"]: r for r in view["latest"]["rows"]}
    # (8%×100 + 10%×300) / 400 = 9.5%
    assert rows["食品饮料"]["weight_pct"] == pytest.approx(9.5)
    assert rows["食品饮料"]["value_yi"] == pytest.approx(38.0)
    assert rows["食品饮料"]["fund_count"] == 2
    # 样本只有 2 只，达不到可比阈值：必须不显示环比，而不是给出误导值。
    assert view["pair_ready"] is False
    assert view["pair_note"]
    assert rows["食品饮料"]["delta_pp"] is None
    # (2%×100) / 400 = 0.5%
    assert rows["医药生物"]["weight_pct"] == pytest.approx(0.5)
    assert rows["医药生物"]["fund_count"] == 1
    assert view["latest"]["nav_yi"] == pytest.approx(400.0)
    assert view["latest"]["fund_count"] == 2
    assert [t["period"] for t in view["trend"]] == ["2025-12-31", "2026-06-30"]

    # 季报前十大口径单独成表，不能和全量口径混算
    assert view["top10"]["period"] == "2026-09-30"
    top_rows = {r["name"]: r for r in view["top10"]["rows"]}
    assert top_rows["食品饮料"]["weight_pct"] == pytest.approx(6.0)
    assert top_rows["食品饮料"]["fund_count"] == 1
    assert "covered_pct" not in view["top10"]


def test_industry_rows_drops_misaligned_samples(store) -> None:
    _seed(store)
    # 行业占比之和 120% 说明持仓行重复或错位，按异常剔除而非放大。
    store.market.upsert_series(
        "fund_holdings_full", "000002",
        pd.DataFrame([{"date": "2026-06-30", "801120": 120.0}]),
        ["801120"],
    )
    view = fund_industry_view(store, load_config())
    assert view["latest"]["anomaly_count"] == 1
    rows = {r["name"]: r for r in view["latest"]["rows"]}
    # 剔除 000002 后只剩 000001：8% × 100 / 100 = 8%
    assert rows["食品饮料"]["weight_pct"] == pytest.approx(8.0)
    assert rows["食品饮料"]["fund_count"] == 1


def test_paired_delta_uses_common_sample(store) -> None:
    codes = [f"{i:06d}" for i in range(1, 121)]
    store.market.upsert_fund_catalog(
        [{"code": c, "name": f"基金{c}", "type": "股票型", "base": f"基金{c}"} for c in codes]
    )
    for code in codes:
        for date in ("2025-12-31", "2026-06-30"):
            store.market.upsert_series(
                "fund_positions", code,
                pd.DataFrame([{"date": date, "stock_pct": 88.0, "nav_yi": 10.0}]),
                ["stock_pct", "nav_yi"],
            )
        for date, weight in (("2025-12-31", 8.0), ("2026-06-30", 10.0)):
            store.market.upsert_series(
                "fund_holdings_full", code,
                pd.DataFrame([{"date": date, "801120": weight}]), ["801120"],
            )
    view = fund_industry_view(store, load_config())
    assert view["pair_ready"] is True
    assert view["pair_count"] == 120
    row = {r["name"]: r for r in view["latest"]["rows"]}["食品饮料"]
    assert row["weight_pct"] == pytest.approx(10.0)
    assert row["delta_pp"] == pytest.approx(2.0)
    # 各期金额与占比都要逐期给出，供跨期明细表使用
    assert view["trend"][-1]["values"]["801120"] == pytest.approx(120.0)


def test_write_aggregates_weights_by_nav(store) -> None:
    _seed(store)
    written = fi._write_aggregates(store, load_config())
    assert written > 0
    long = store.market.load_series("fund_industry_agg")
    row = long[
        (long["ref"] == "801120|full")
        & (long["date"] == pd.Timestamp("2026-06-30"))
        & (long["field"] == "weight_pct")
    ]
    # (8%×100 + 10%×300) / 400 = 9.5%
    assert float(row["value"].iloc[0]) == pytest.approx(9.5)


def test_industry_view_reports_pct_rank_from_aggregate(store) -> None:
    _seed(store)
    fi._write_aggregates(store, load_config())
    view = fund_industry_view(store, load_config())
    # 只有两期时不足以判断分位，必须留空而不是给出伪精确值。
    assert view["history_periods"] == 2
    assert all(r.get("pct_rank") is None for r in view["latest"]["rows"])

    for date, weight in (("2024-06-30", 5.0), ("2024-12-31", 6.0), ("2025-06-30", 7.0)):
        store.market.upsert_series(
            "fund_industry_agg", "801120|full",
            pd.DataFrame([{"date": date, "weight_pct": weight, "value_yi": 1.0,
                           "fund_count": 1, "nav_yi": 1.0}]),
            ["weight_pct", "value_yi", "fund_count", "nav_yi"],
        )
    view = fund_industry_view(store, load_config())
    assert view["history_periods"] == 5
    row = {r["name"]: r for r in view["latest"]["rows"]}["食品饮料"]
    assert row["pct_rank"] == pytest.approx(100.0)


def test_disclosure_deadline_follows_fund_reporting_rules() -> None:
    # 年报：次年 3 月底；半年报：8 月底；季报：季度结束后 15 个工作日（次月下旬）。
    assert str(disclosure_deadline(pd.Timestamp("2025-12-31").date())) == "2026-03-31"
    assert str(disclosure_deadline(pd.Timestamp("2026-06-30").date())) == "2026-08-31"
    assert str(disclosure_deadline(pd.Timestamp("2026-03-31").date())) == "2026-04-25"
    assert str(disclosure_deadline(pd.Timestamp("2026-09-30").date())) == "2026-10-28"
    # 非常规报告期（转型/合并的一次性披露）按最长的年报时限兜底，宁可晚判可用。
    assert str(disclosure_deadline(pd.Timestamp("2026-11-05").date())) == "2027-03-05"


def test_fund_industry_view_hides_undisclosed_period(store) -> None:
    _seed(store)
    # 2026-07-15 时 2026-06-30 尚未到法定披露截止日（8/31）：只有部分基金上报，
    # 它的样本并不代表全行业，不能当“最新一期”。
    view = fund_industry_view(store, load_config(), as_of="2026-07-15")
    assert view["as_of"] == "2025-12-31"
    assert view["latest"]["available_date"] == "2026-03-31"
    assert view["latest"]["age_days"] == int((pd.Timestamp("2026-07-15") - pd.Timestamp("2025-12-31")).days)
    assert [row["period"] for row in view["pending_periods"]] == ["2026-06-30", "2026-09-30"]
    assert view["pending_periods"][0]["fund_count"] == 2
    assert view["pending_periods"][0]["available_date"] == "2026-08-31"
    assert [t["period"] for t in view["trend"]] == ["2025-12-31"]
    # 季报前十大同样按可用日裁剪：2026-09-30 的季报要到 10 月下旬才披露完整。
    assert view["top10"] == {}

    # 截止日一到，同一批数据立刻进入结论，不需要重新抓取。
    later = fund_industry_view(store, load_config(), as_of="2026-08-31")
    assert later["as_of"] == "2026-06-30"
    assert {row["period"] for row in later["pending_periods"]} == {"2026-09-30"}


def test_pct_rank_excludes_future_disclosure(store) -> None:
    _seed(store)
    fi._write_aggregates(store, load_config())
    for date, weight in (("2024-06-30", 5.0), ("2024-12-31", 6.0), ("2025-06-30", 7.0)):
        store.market.upsert_series(
            "fund_industry_agg", "801120|full",
            pd.DataFrame([{"date": date, "weight_pct": weight, "value_yi": 1.0,
                           "fund_count": 1, "nav_yi": 1.0}]),
            ["weight_pct", "value_yi", "fund_count", "nav_yi"],
        )
    # 站在 2026-07-15：2026-06-30 的聚合值（9.5%）尚未披露，不能进入分位序列，
    # 否则历史分位用到的是当时还不存在的信息。
    view = fund_industry_view(store, load_config(), as_of="2026-07-15")
    assert view["history_periods"] == 4
    row = {r["name"]: r for r in view["latest"]["rows"]}["食品饮料"]
    assert row["pct_rank"] == pytest.approx(100.0)


def test_industry_view_all_pending_reports_reason(store) -> None:
    store.market.upsert_fund_catalog(
        [{"code": "000001", "name": "甲基金A", "type": "股票型", "base": "甲基金"}]
    )
    store.market.upsert_series(
        "fund_holdings_full", "000001",
        pd.DataFrame([{"date": "2026-12-31", "801120": 8.0}]), ["801120"],
    )
    view = fund_industry_view(store, load_config(), as_of="2027-01-10")
    # 有新披露但一期都不可用：必须说明原因，而不是伪装成“没有数据”。
    assert view["empty_reason"] == "pending_disclosure"
    assert view["latest"] == {}
    assert view["pending_periods"][0]["available_date"] == "2027-03-31"


def test_industry_rows_normalizes_within_covered_holdings(store) -> None:
    _seed(store)
    view = fund_industry_view(store, load_config())
    rows = {r["name"]: r for r in view["latest"]["rows"]}
    # 已覆盖持仓 = 9.5% + 0.5% = 10%，归一后食品饮料 95%、医药生物 5%。
    assert rows["食品饮料"]["normalized_pct"] == pytest.approx(95.0)
    assert rows["医药生物"]["normalized_pct"] == pytest.approx(5.0)
    top = {r["name"]: r for r in view["top10"]["rows"]}
    # 前十大单行业：归一后就是 100%，与占净值比（6%）区分开。
    assert top["食品饮料"]["normalized_pct"] == pytest.approx(100.0)
    assert top["食品饮料"]["weight_pct"] == pytest.approx(6.0)


def test_top10_is_marked_superseded_when_full_report_is_newer(store) -> None:
    store.market.upsert_fund_catalog(
        [{"code": "000001", "name": "甲基金A", "type": "股票型", "base": "甲基金"}]
    )
    for date in ("2026-06-30", "2026-09-30", "2026-12-31"):
        store.market.upsert_series(
            "fund_positions", "000001",
            pd.DataFrame([{"date": date, "stock_pct": 88.0, "nav_yi": 100.0}]),
            ["stock_pct", "nav_yi"],
        )
    store.market.upsert_series(
        "fund_holdings_full", "000001",
        pd.DataFrame([{"date": "2026-06-30", "801120": 8.0}, {"date": "2026-09-30", "801120": 9.0}]),
        ["801120"],
    )
    store.market.upsert_series(
        "fund_holdings_top10", "000001",
        pd.DataFrame([{"date": "2026-06-30", "801120": 6.0}]), ["801120"],
    )
    view = fund_industry_view(store, load_config())
    # 季报停在 06-30、全量已到 09-30：季报只是旧快照，必须标为已被取代。
    assert view["top10"]["period"] == "2026-06-30"
    assert view["top10"]["superseded"] is True
    assert view["top10"]["superseded_by"] == "2026-09-30"

    store.market.upsert_series(
        "fund_holdings_top10", "000001",
        pd.DataFrame([{"date": "2026-12-31", "801120": 6.0}]), ["801120"],
    )
    # 季报晚于全量：它是最新信息，不算被取代（2026-12-31 的季报要到 2027-03-31 才披露完）。
    view = fund_industry_view(store, load_config(), as_of="2027-04-01")
    assert view["top10"]["period"] == "2026-12-31"
    assert view["top10"]["superseded"] is False
    assert view["top10"]["superseded_by"] is None


def test_backfill_marks_top_only_as_skipped_and_does_not_retry(store, monkeypatch) -> None:
    config = load_config()
    store.market.upsert_fund_catalog(
        [{"code": "000001", "name": "甲基金A", "type": "股票型", "base": "甲基金"}]
    )
    store.market.upsert_stock_industry(
        [{"stock": "600519", "name": "茅台", "industry": "801120", "industry_name": "食品饮料"}]
    )
    calls: list[str] = []

    def fake_fetch(code, year, month, rate):
        calls.append(code)
        period = f"{year}-06-30" if month == 6 else f"{year}-12-31"
        return [{"period": period, "scope": "top10",
                 "holdings": [{"code": "600519", "name": "茅台", "pct": 5.0}]}]

    monkeypatch.setattr(fi, "_fetch_sections", fake_fetch)
    monkeypatch.setattr(fi, "_probe_param", lambda codes, rate: ((2026, 6), "2026-06-30"))

    out = fi.backfill(store, config, periods=1, max_fetch=10)
    assert out["counts"]["2025-12-31"]["skipped"] == 1
    # 前十大口径仍要落库，供季频历史使用
    assert not store.market.load_series("fund_holdings_top10").empty

    calls.clear()
    again = fi.backfill(store, config, periods=1, max_fetch=10)
    # 第一次空页只记 skipped，下一轮仍重试一次。
    assert again["counts"]["2025-12-31"]["target"] == 1
    assert calls == ["000001"]
    calls.clear()
    third = fi.backfill(store, config, periods=1, max_fetch=10)
    # 连续两次确认“该期只有前十大”后才永久跳过。
    assert third["counts"]["2025-12-31"]["target"] == 0
    assert calls == []


def test_fund_industry_view_empty_without_holdings(store) -> None:
    store.market.upsert_fund_catalog([{"code": "000001", "name": "甲", "type": "股票型", "base": "甲"}])
    view = fund_industry_view(store, load_config())
    assert view["latest"] == {}
    assert view["trend"] == []
    assert view["empty_reason"] == "no_data"
    assert view["note"]


def test_backfill_fills_only_target_periods(store, monkeypatch) -> None:
    config = load_config()
    store.market.upsert_fund_catalog(
        [{"code": "000001", "name": "甲基金A", "type": "股票型", "base": "甲基金"}]
    )
    store.market.upsert_stock_industry(
        [{"stock": "600519", "name": "茅台", "industry": "801120", "industry_name": "食品饮料"}]
    )

    def fake_fetch(code, year, month, rate):
        period = f"{year}-06-30" if month == 6 else f"{year}-12-31"
        return [{"period": period, "scope": "full",
                 "holdings": [{"code": "600519", "name": "茅台", "pct": 5.0}]}]

    monkeypatch.setattr(fi, "_fetch_sections", fake_fetch)
    monkeypatch.setattr(fi, "_probe_param", lambda codes, rate: ((2026, 6), "2026-06-30"))

    out = fi.backfill(store, config, periods=2, max_fetch=10)
    assert out["counts"]["2025-12-31"]["fetched"] == 1
    assert out["counts"]["2025-06-30"]["fetched"] == 1
    stored = store.market.load_series("fund_holdings_full")
    assert set(stored["date"].dt.strftime("%Y-%m-%d")) == {"2025-12-31", "2025-06-30"}

    again = fi.backfill(store, config, periods=2, max_fetch=10)
    # 已有该期记录就不再重复抓取，回溯进度是幂等的。
    assert again["counts"]["2025-12-31"]["target"] == 0


def test_refresh_uses_catalog_and_skips_existing(store, monkeypatch) -> None:
    config = load_config()
    store.market.upsert_fund_catalog(
        [
            {"code": "000001", "name": "甲基金A", "type": "股票型", "base": "甲基金"},
            {"code": "000002", "name": "乙基金A", "type": "股票型", "base": "乙基金"},
        ]
    )
    store.market.upsert_stock_industry(
        [{"stock": "600519", "name": "茅台", "industry": "801120", "industry_name": "食品饮料"}]
    )
    calls: list[str] = []

    def fake_fetch(code, year, month, rate):
        calls.append(code)
        return [{"period": "2026-06-30", "scope": "full",
                 "holdings": [{"code": "600519", "name": "茅台", "pct": 5.0}]}]

    monkeypatch.setattr(fi, "_fetch_sections", fake_fetch)
    monkeypatch.setattr(fi, "_probe_param", lambda codes, rate: ((2026, 6), "2026-06-30"))
    assert not store.market.load_stock_industry().empty

    out = fi.refresh(store, config)
    assert out["counts"]["target"] == 2
    assert sorted(calls) == ["000001", "000002"]
    assert not store.market.load_series("fund_holdings_full").empty

    calls.clear()
    out = fi.refresh(store, config)
    # 库内已有最新全量期，只补新基金，不重复抓取。
    assert out["counts"]["target"] == 0
    assert calls == []


def test_refresh_skips_empty_archive_and_stops_retrying(store, monkeypatch) -> None:
    """接口明确 content:"" 属于无持仓档案，不能当失败无限重抓。"""
    config = load_config()
    _catalog(store, ["000001", "000002"])
    monkeypatch.setattr(fi, "_probe_param", lambda codes, rate: ((2026, 6), "2026-06-30"))
    calls: list[str] = []

    def fake_fetch(code, year, month, rate):
        calls.append(code)
        if code == "000001":
            return None
        return _full_section()

    monkeypatch.setattr(fi, "_fetch_sections", fake_fetch)
    out = fi.refresh(store, config)
    assert out["counts"]["skipped_count"] == 1
    assert out["counts"]["failed_count"] == 0
    assert "fetch" not in out["failed"]
    assert store.market.latest_fetch_status()["fund_holdings_full"]["status"] == "skipped"
    # 明确无档案/无全量后不再进入待抓清单。
    assert fi.refresh(store, config)["counts"]["target"] == 0
    assert calls.count("000001") == 1
    assert calls.count("000002") == 1


def test_refresh_all_empty_pages_is_failure(store, monkeypatch) -> None:
    """整批空页必须置失败，且下一轮仍可重试，不能永久 no-data。"""
    config = load_config()
    store.market.upsert_fund_catalog(
        [{"code": "000001", "name": "甲基金A", "type": "股票型", "base": "甲基金"}]
    )
    store.market.upsert_stock_industry(
        [{"stock": "600519", "name": "茅台", "industry": "801120", "industry_name": "食品饮料"}]
    )
    monkeypatch.setattr(fi, "_fetch_sections", lambda code, year, month, rate: [])
    monkeypatch.setattr(fi, "_probe_param", lambda codes, rate: ((2026, 6), "2026-06-30"))

    out = fi.refresh(store, config)
    assert out["counts"]["failed_count"] == 1
    assert "fetch" in out["failed"]
    assert store.market.latest_fetch_status()["fund_holdings_full"]["status"] == "failed"
    # 空页不会被永久移出待抓，下一轮仍会重新尝试。
    assert fi.refresh(store, config)["counts"]["target"] == 1


def _catalog(store, codes: list[str]) -> None:
    store.market.upsert_fund_catalog(
        [{"code": code, "name": f"基金{code}", "type": "股票型", "base": f"基金{code}"} for code in codes]
    )
    store.market.upsert_stock_industry(
        [{"stock": "600519", "name": "茅台", "industry": "801120", "industry_name": "食品饮料"}]
    )


def _full_section(period: str = "2026-06-30", pct: float = 5.0) -> list[dict]:
    return [{"period": period, "scope": "full", "holdings": [{"code": "600519", "name": "茅台", "pct": pct}]}]


def test_refresh_refills_latest_period_when_no_new_disclosure(store, monkeypatch) -> None:
    """没有新报告期时，缺最新一期的基金仍要重试，而不是只补“完全没记录”的基金。"""
    config = load_config()
    _catalog(store, ["000001", "000002"])
    store.market.upsert_series(
        "fund_holdings_full", "000001",
        pd.DataFrame([
            {"date": "2025-12-31", "801120": 4.0},
            {"date": "2026-06-30", "801120": 5.0},
        ]),
        ["801120"],
    )
    store.market.upsert_series(
        "fund_holdings_full", "000002",
        pd.DataFrame([{"date": "2025-12-31", "801120": 4.0}]),
        ["801120"],
    )
    calls: list[str] = []

    def fake_fetch(code, year, month, rate):
        calls.append(code)
        return _full_section()

    monkeypatch.setattr(fi, "_fetch_sections", fake_fetch)
    # 探测到的最新报告期与库内一致：没有新期，但仍应以该期为缺口基准。
    monkeypatch.setattr(fi, "_probe_param", lambda codes, rate: ((2026, 6), "2026-06-30"))

    out = fi.refresh(store, config)
    assert calls == ["000002"]
    assert out["counts"]["pending"] == 1
    assert out["counts"]["refill_target"] == "2026-06-30"
    assert store.market.latest_dates("fund_holdings_full")["000002"] == "2026-06-30"


def test_refresh_does_not_aggregate_when_any_fetch_failed(store, monkeypatch) -> None:
    """明细有缺口时不得重算永久聚合层，否则历史分位被永久污染。"""
    config = load_config()
    _catalog(store, ["000001", "000002"])
    store.market.upsert_series(
        "fund_positions", "000001",
        pd.DataFrame([{"date": "2026-06-30", "stock_pct": 88.0, "nav_yi": 100.0}]),
        ["stock_pct", "nav_yi"],
    )
    tried: list[str] = []

    def partly_failing(code, year, month, rate):
        tried.append(code)
        if code == "000002":
            raise RuntimeError("HTTP 514")
        return _full_section()

    monkeypatch.setattr(fi, "_fetch_sections", partly_failing)
    monkeypatch.setattr(fi, "_probe_param", lambda codes, rate: ((2026, 6), "2026-06-30"))

    out = fi.refresh(store, config)
    assert out["counts"]["failed_count"] == 1
    assert out["counts"]["aggregate_skipped"] == 1
    assert store.market.load_series(fi.AGG_DATASET).empty

    # 补齐失败基金后再跑：无失败才写聚合层。
    monkeypatch.setattr(fi, "_fetch_sections", lambda code, year, month, rate: _full_section())
    fi.refresh(store, config)
    assert not store.market.load_series(fi.AGG_DATASET).empty


def test_refresh_aggregates_when_failed_fund_already_has_target_period(store, monkeypatch) -> None:
    """失败基金在目标期已有记录时不算缺口，不能因此饿死聚合层。"""
    config = load_config()
    _catalog(store, ["000001", "000002"])
    for code, nav in (("000001", 100.0), ("000002", 300.0)):
        store.market.upsert_series(
            "fund_positions", code,
            pd.DataFrame([{"date": "2026-06-30", "stock_pct": 88.0, "nav_yi": nav}]),
            ["stock_pct", "nav_yi"],
        )
        store.market.upsert_series(
            "fund_holdings_full", code,
            pd.DataFrame([{"date": "2026-06-30", "801120": 8.0}]), ["801120"],
        )

    def partly_failing(code, year, month, rate):
        if code == "000002":
            raise RuntimeError("HTTP 514")
        return _full_section(pct=8.0)

    monkeypatch.setattr(fi, "_fetch_sections", partly_failing)
    monkeypatch.setattr(fi, "_probe_param", lambda codes, rate: ((2026, 6), "2026-06-30"))
    # force 会顺带刷新行业映射；映射已由 _catalog 落库，这里不依赖 akshare。
    monkeypatch.setattr(fi, "sync_industry_map", lambda _store: {"counts": {}, "failed": {}})

    # force：两只都重抓；000002 失败但目标期已有记录，不构成聚合缺口。
    out = fi.refresh(store, config, force=True)
    assert out["counts"]["failed_count"] == 1
    assert "aggregate_skipped" not in out["counts"]
    assert out["counts"]["aggregate_refilled"] == 1
    agg = store.market.load_series(fi.AGG_DATASET)
    assert not agg.empty
    weight = agg[
        (agg["ref"] == "801120|full")
        & (agg["date"] == pd.Timestamp("2026-06-30"))
        & (agg["field"] == "weight_pct")
    ]
    # (8%×100 + 8%×300) / 400 = 8%
    assert float(weight["value"].iloc[0]) == pytest.approx(8.0)



def test_rebuild_aggregates_removes_rows_that_no_longer_exist(store) -> None:
    """重算必须整期替换：消失的行业/跌破阈值的旧行不能靠 upsert 留下来。"""
    _seed(store)
    # 一个在明细里不存在的行业，以及一个已被裁剪掉、无法再重算的老报告期。
    store.market.upsert_series(
        fi.AGG_DATASET, "801160|full",
        pd.DataFrame([{"date": "2026-06-30", "weight_pct": 3.0, "value_yi": 9.0,
                       "fund_count": 1, "nav_yi": 400.0}]),
        fi.AGG_FIELDS,
    )
    store.market.upsert_series(
        fi.AGG_DATASET, "801160|full",
        pd.DataFrame([{"date": "2014-06-30", "weight_pct": 2.0, "value_yi": 1.0,
                       "fund_count": 1, "nav_yi": 50.0}]),
        fi.AGG_FIELDS,
    )
    result = fi.rebuild_aggregates(store, load_config())
    assert result["removed"] >= 1
    long = store.market.load_series(fi.AGG_DATASET)
    stale = long[(long["ref"] == "801160|full") & (long["date"] == pd.Timestamp("2026-06-30"))]
    assert stale.empty
    # 明细已裁剪、无法重算的老期数保留原值，长历史不会因重建丢失。
    old = long[(long["ref"] == "801160|full") & (long["date"] == pd.Timestamp("2014-06-30"))]
    assert not old.empty


def test_rebuild_aggregates_recomputes_polluted_history(store) -> None:
    """聚合层可重算：历史污染值能被当前明细覆盖回来。"""
    _seed(store)
    store.market.upsert_series(
        fi.AGG_DATASET, "801120|full",
        pd.DataFrame([{"date": "2026-06-30", "weight_pct": 99.0, "value_yi": 999.0, "fund_count": 1, "nav_yi": 400.0}]),
        fi.AGG_FIELDS,
    )
    result = fi.rebuild_aggregates(store, load_config())
    assert result["rows"] > 0
    long = store.market.load_series(fi.AGG_DATASET)
    row = long[
        (long["ref"] == "801120|full")
        & (long["date"] == pd.Timestamp("2026-06-30"))
        & (long["field"] == "weight_pct")
    ]
    assert float(row["value"].iloc[0]) == pytest.approx(9.5)


def test_parse_scale_keeps_quarter_ends_only() -> None:
    # 规模变动页第一行可能是成立日（如 2001-12-18），不是报告期，必须剔除。
    html = (
        "<table><tr><td>2026-09-30</td><td>1.51</td><td>1.68</td><td>23.89</td><td>29.19</td><td>-25.89%</td></tr>"
        "<tr><td>2026-06-30</td><td>1.49</td><td>3.36</td><td>24.06</td><td>39.38</td><td>48.93%</td></tr>"
        "<tr><td>2001-12-18</td><td>---</td><td>---</td><td>32.37</td><td>32.37</td><td>---</td></tr>"
        "<tr><td>2014-12-31</td><td>---</td><td>---</td><td>31.82</td><td>---</td><td>---</td></tr></table>"
    )
    frame = fund_nav.parse_scale(html)
    assert [str(d.date()) for d in frame["date"]] == ["2026-06-30", "2026-09-30"]
    assert frame["nav_yi"].tolist() == [39.38, 29.19]


def test_period_sample_uses_that_period_ranking() -> None:
    # 同一只基金在两期的规模排名可以完全不同：按当期排名选样才能代表“当年的头部”，
    # 而不是“后来长大的基金”。
    panel = pd.DataFrame(
        {"000001": [10.0, 5.0], "000002": [1.0, 400.0], "000003": [100.0, 90.0]},
        index=[pd.Timestamp("2014-06-30"), pd.Timestamp("2024-06-30")],
    )
    assert fi.period_sample(panel, pd.Timestamp("2014-06-30"), 2) == ["000003", "000001"]
    assert fi.period_sample(panel, pd.Timestamp("2024-06-30"), 2) == ["000002", "000003"]
    assert fi.period_sample(panel, pd.Timestamp("2019-06-30"), 2) == []


def test_backfill_history_keeps_only_half_year_full_and_is_idempotent(store, monkeypatch) -> None:
    config = load_config()
    store.market.upsert_fund_catalog(
        [{"code": "000001", "name": "甲基金A", "type": "股票型", "base": "甲基金"}]
    )
    store.market.upsert_stock_industry(
        [{"stock": "600519", "name": "茅台", "industry": "801120", "industry_name": "食品饮料"}]
    )
    store.market.upsert_series(
        "fund_positions", "000001",
        pd.DataFrame([{"date": "2026-06-30", "stock_pct": 88.0, "nav_yi": 100.0}]),
        ["stock_pct", "nav_yi"],
    )
    # 历史期的净资产只能来自规模变动页：没有它既排不出当期头部，也无法资产加权。
    store.market.upsert_series(
        "fund_nav", "000001",
        pd.DataFrame([
            {"date": "2014-06-30", "nav_yi": 80.0}, {"date": "2014-12-31", "nav_yi": 85.0},
            {"date": "2015-06-30", "nav_yi": 90.0}, {"date": "2015-12-31", "nav_yi": 95.0},
        ]),
        ["nav_yi"],
    )
    calls: list[tuple[int, int]] = []

    def fake_fetch(code, year, month, rate):
        # 接口只对锚点报告期返回全量，另一期会被截断成前十大。
        anchor = f"{year}-06-30" if month == 6 else f"{year}-12-31"
        other = f"{year}-12-31" if month == 6 else f"{year}-06-30"
        calls.append((year, month))
        return [
            {"period": anchor, "scope": "full",
             "holdings": [{"code": "600519", "name": "茅台", "pct": 6.0}]},
            {"period": other, "scope": "top10",
             "holdings": [{"code": "600519", "name": "茅台", "pct": 5.0}]},
        ]

    monkeypatch.setattr(fi, "_fetch_sections", fake_fetch)
    monkeypatch.setattr(fi.fund_nav, "ensure", lambda *a, **k: {"counts": {}, "failed": {}})

    out = fi.backfill_history(store, config, size=5, start_year=2014, end_year=2015)
    assert out["counts"]["2014-06-30"]["fetched"] == 1
    stored = store.market.load_series(fi.SAMPLE_DATASET)
    # 只留半年报全量节：季报前十大不是同一口径，写进来会污染长历史。
    assert set(stored["date"].dt.strftime("%Y-%m-%d")) == {
        "2014-06-30", "2014-12-31", "2015-06-30", "2015-12-31",
    }
    assert calls == [(2014, 6), (2014, 12), (2015, 6), (2015, 12)]

    agg = store.market.load_series(fi.AGG_DATASET)
    sample_weight = agg[(agg["ref"] == "801120|sample") & (agg["field"] == "weight_pct")]
    assert not sample_weight.empty
    # 单只基金、单行业：行业占净值比就是该行业权重，净资产只影响金额。
    assert float(sample_weight[sample_weight["date"] == pd.Timestamp("2014-06-30")]["value"].iloc[0]) == pytest.approx(6.0)

    calls.clear()
    fi.backfill_history(store, config, size=5, start_year=2014, end_year=2015)
    # 已有记录的报告期不再重复抓取，长历史可以分多次续跑。
    assert calls == []


def test_long_history_periods_are_marked_sample_in_trend(store) -> None:
    _seed(store)
    store.market.upsert_series(
        fi.SAMPLE_DATASET, "000001",
        pd.DataFrame([{"date": "2014-06-30", "801120": 5.0}]), ["801120"],
    )
    store.market.upsert_series(
        "fund_nav", "000001",
        pd.DataFrame([{"date": "2014-06-30", "nav_yi": 50.0}]), ["nav_yi"],
    )
    view = fund_industry_view(store, load_config())
    # 最新一期仍取全量口径：样本只有 500 只，不能取代全市场快照。
    assert view["as_of"] == "2026-06-30"
    assert [t["period"] for t in view["trend"]] == ["2014-06-30", "2025-12-31", "2026-06-30"]
    assert [t["scope"] for t in view["trend"]] == ["sample", "full", "full"]
    assert view["trend"][0]["series"]["801120"] == pytest.approx(5.0)
    assert view["history_scope"]["periods"] == 1
    assert view["history_scope"]["start"] == "2014-06-30"
    rows = {r["name"]: r for r in view["latest"]["rows"]}
    # 全量口径的加权结果不受样本期影响
    assert rows["食品饮料"]["weight_pct"] == pytest.approx(9.5)

