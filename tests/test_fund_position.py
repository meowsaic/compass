from __future__ import annotations

import pandas as pd
import pytest

from compass.config import load_config
from compass.services.flows import fund_position_view
from compass.sources import fund_position as fp

HTML = """
<table class="w782 comm tzxq"><thead><tr><th>报告期</th><th>股票占净比</th><th>债券占净比</th><th>现金占净比</th><th>净资产（亿元）</th></tr></thead>
<tbody>
<tr><td>2026-09-30</td><td class="tor">87.05%</td><td class="tor">---</td><td class="tor">12.68%</td><td class="tor">189.33</td></tr>
<tr><td>2026-06-30</td><td class="tor">76.43%</td><td class="tor">3.20%</td><td class="tor">25.17%</td><td class="tor">1,204.16</td></tr>
<tr><td>2026-03-31</td><td class="tor">--</td><td class="tor">--</td><td class="tor">--</td><td class="tor">--</td></tr>
</tbody></table>
"""


def test_parse_position_table_handles_percent_dash_and_commas() -> None:
    frame = fp.parse_position_table(HTML)
    assert len(frame) == 3
    first = frame.iloc[0]
    assert first["date"] == pd.Timestamp("2026-09-30")
    assert first["stock_pct"] == pytest.approx(87.05)
    assert pd.isna(first["bond_pct"])
    assert first["nav_yi"] == pytest.approx(189.33)
    assert frame.iloc[1]["nav_yi"] == pytest.approx(1204.16)
    assert frame.iloc[2][["stock_pct", "nav_yi"]].isna().all()


def test_share_base_merges_share_classes() -> None:
    assert fp.share_base("平安鑫享混合A") == "平安鑫享混合"
    assert fp.share_base("平安鑫享混合T") == "平安鑫享混合"
    assert fp.share_base("富国城镇发展股票(后端)") == "富国城镇发展股票"
    assert fp.share_base("南方天元新产业股票(LOF)C") == "南方天元新产业股票(LOF)"
    assert fp.share_base("易方达蓝筹精选混合") == "易方达蓝筹精选混合"
    # 产品名里的三字母以上缩写不能被当成份额后缀剥掉
    assert fp.share_base("华夏中证A500ETF") == "华夏中证A500ETF"


def _write(store, code: str, rows: list[tuple[str, float, float]]) -> None:
    frame = pd.DataFrame(
        [{"date": d, "stock_pct": s, "bond_pct": 0.0, "cash_pct": 100 - s, "nav_yi": n} for d, s, n in rows]
    )
    store.market.upsert_series("fund_positions", code, frame, fp.FIELDS)


def _catalog(store) -> None:
    store.market.upsert_fund_catalog(
        [
            {"code": "000001", "name": "甲基金A", "type": "混合型-偏股", "base": "甲基金"},
            {"code": "000002", "name": "乙基金A", "type": "混合型-偏股", "base": "乙基金"},
            {"code": "000003", "name": "丙基金A", "type": "股票型", "base": "丙基金"},
            {"code": "000004", "name": "丁基金A", "type": "股票型", "base": "丁基金"},
            {"code": "000005", "name": "戊基金A", "type": "股票型", "base": "戊基金"},
        ]
    )


def test_fund_position_view_weights_by_net_asset(store) -> None:
    _catalog(store)
    _write(store, "000001", [("2026-06-30", 88.0, 100.0), ("2026-09-30", 90.0, 100.0)])
    _write(store, "000002", [("2026-06-30", 68.0, 300.0), ("2026-09-30", 70.0, 300.0)])
    _write(store, "000003", [("2026-06-30", 83.0, 200.0), ("2026-09-30", 85.0, 200.0)])
    _write(store, "000004", [("2026-06-30", 93.0, 200.0), ("2026-09-30", 95.0, 200.0)])
    # 净资产缺失的基金不能进入加权分母，只能进入等权均值与样本数。
    _write(store, "000005", [("2026-09-30", 60.0, float("nan"))])

    view = fund_position_view(store, load_config(), trend_range="3y")
    assert view["as_of"] == "2026-09-30"
    latest = view["latest"]
    assert latest["stock_pct"] == pytest.approx(82.5)
    assert latest["simple_pct"] == pytest.approx(80.0)
    assert latest["nav_yi"] == pytest.approx(800.0)
    assert latest["fund_count"] == 5
    assert latest["weighted_count"] == 4
    assert latest["delta_pp"] == pytest.approx(2.0)
    assert latest["prev_period"] == "2026-06-30"
    assert latest["pct_rank"] == pytest.approx(100.0)
    assert latest["coverage_pct"] == pytest.approx(100.0)

    by_type = {row["label"]: row for row in latest["by_type"]}
    assert by_type["偏股混合"]["stock_pct"] == pytest.approx(75.0)
    assert by_type["偏股混合"]["nav_yi"] == pytest.approx(400.0)
    assert by_type["偏股混合"]["delta_pp"] == pytest.approx(2.0)
    assert by_type["普通股票"]["stock_pct"] == pytest.approx(90.0)
    assert by_type["普通股票"]["fund_count"] == 3
    assert by_type["普通股票"]["weighted_count"] == 2
    # 灵活配置没有样本时不得返回 0，必须是未知。
    assert by_type["灵活配置"]["stock_pct"] is None
    assert by_type["灵活配置"]["fund_count"] == 0

    assert [row["period"] for row in view["trend"]] == ["2026-06-30", "2026-09-30"]
    assert view["trend"][-1]["series"]["偏股混合"] == pytest.approx(75.0)


def test_fund_position_view_ignores_types_outside_config(store) -> None:
    _catalog(store)
    store.market.upsert_fund_catalog(
        [{"code": "110001", "name": "债券基金A", "type": "债券型-长债", "base": "债券基金"}]
    )
    _write(store, "000001", [("2026-09-30", 90.0, 100.0)])
    _write(store, "110001", [("2026-09-30", 5.0, 900.0)])

    view = fund_position_view(store, load_config())
    # 债券基金的“股票占净比”不是权益仓位，混入会把整体仓位拉低到无意义。
    assert view["latest"]["stock_pct"] == pytest.approx(90.0)
    assert view["latest"]["fund_count"] == 1


def test_non_quarter_end_periods_are_excluded(store) -> None:
    _catalog(store)
    _write(store, "000001", [("2026-09-30", 90.0, 100.0)])
    # 转型/合并后的临时披露日只有个别基金，不能把它画成“行业仓位”。
    _write(store, "000002", [("2026-09-15", 95.0, 100.0)])
    view = fund_position_view(store, load_config())
    assert [row["period"] for row in view["trend"]] == ["2026-09-30"]
    assert view["latest"]["fund_count"] == 1


def test_fund_position_view_hides_undisclosed_quarter(store) -> None:
    _catalog(store)
    _write(store, "000001", [("2026-06-30", 88.0, 100.0), ("2026-09-30", 90.0, 100.0)])
    # 2026-10-10：三季报尚未到法定披露截止日（10/28），只有早披露的基金入库，
    # 拿它和完整季度比环比等于把“谁先披露”读成“机构加仓”。
    view = fund_position_view(store, load_config(), as_of="2026-10-10")
    assert view["as_of"] == "2026-06-30"
    assert view["latest"]["available_date"] == "2026-08-31"
    assert view["latest"]["delta_pp"] is None
    assert view["pending_periods"] == [
        {"period": "2026-09-30", "available_date": "2026-10-28", "fund_count": 1}
    ]
    assert [row["period"] for row in view["trend"]] == ["2026-06-30"]

    # 截止日一到即纳入，不需要重新抓取数据。
    later = fund_position_view(store, load_config(), as_of="2026-10-28")
    assert later["as_of"] == "2026-09-30"
    assert later["pending_periods"] == []


def test_fund_position_view_all_pending_reports_reason(store) -> None:
    _catalog(store)
    _write(store, "000001", [("2026-12-31", 90.0, 100.0)])
    view = fund_position_view(store, load_config(), as_of="2027-01-05")
    # 有数据但一期都未到披露截止日：必须说明是“待披露”，不能伪装成“无数据”。
    assert view["empty_reason"] == "pending_disclosure"
    assert view["latest"] == {}
    assert view["pending_periods"][0]["available_date"] == "2027-03-31"


def test_fund_position_view_drops_out_of_range_positions(store) -> None:
    _catalog(store)
    _write(store, "000001", [("2026-09-30", 90.0, 100.0)])
    # 股票占净比 320% 不可能来自正常季报，必须剔除而不是放大成“行业仓位”。
    _write(store, "000002", [("2026-09-30", 320.0, 100.0)])
    view = fund_position_view(store, load_config())
    assert view["latest"]["fund_count"] == 1
    assert view["latest"]["stock_pct"] == pytest.approx(90.0)
    assert view["latest"]["anomaly_count"] == 1


def test_fund_position_falls_back_to_holdings_when_page_missing(store) -> None:
    _catalog(store)
    # 仓位页被限流时只有净资产，没有股票占净比；同期半年报持仓可以反推。
    store.market.upsert_series(
        "fund_positions", "000001",
        pd.DataFrame([{"date": "2026-06-30", "nav_yi": 100.0}]), ["nav_yi"],
    )
    store.market.upsert_series(
        "fund_holdings_full", "000001",
        pd.DataFrame([{"date": "2026-06-30", "801080": 60.0, "801120": 20.0}]),
        ["801080", "801120"],
    )
    view = fund_position_view(store, load_config())
    assert view["latest"]["stock_pct"] == pytest.approx(80.0)
    assert view["latest"]["proxy_count"] == 1


def test_fund_position_view_empty_without_data(store) -> None:
    view = fund_position_view(store, load_config())
    assert view["latest"] == {}
    assert view["trend"] == []
    assert view["empty_reason"] == "no_data"
    assert view["note"]


def test_pending_codes_prioritizes_latest_failure(store) -> None:
    """最近失败的标的必须排在待抓队首，否则每轮被 max_fetch 截断永远补不齐。"""
    _catalog(store)
    store.market.log_fetch("fund_positions", "000003", "failed", "empty-page")
    todo = store.market.pending_codes("fund_positions", None)
    assert todo[0] == "000003"
    # 后来成功恢复的标的不再占用优先位。
    store.market.log_fetch("fund_positions", "000003", "ok", "recovered")
    todo = store.market.pending_codes("fund_positions", None)
    assert todo[0] != "000003"


def test_refresh_fetches_only_new_funds_until_new_period(store, monkeypatch) -> None:
    config = load_config()
    pool = pd.DataFrame(
        [
            {"code": "000001", "name": "甲基金A", "type": "股票型", "base": "甲基金"},
            {"code": "000002", "name": "乙基金A", "type": "混合型-偏股", "base": "乙基金"},
        ]
    )
    monkeypatch.setattr(fp, "fund_pool", lambda cfg: pool)
    store.market.upsert_fund_catalog(pool.to_dict("records"))
    old = pd.DataFrame(
        {"date": ["2026-09-30"], "stock_pct": [80.0], "bond_pct": [0.0], "cash_pct": [20.0], "nav_yi": [10.0]}
    )
    store.market.upsert_series("fund_positions", "000001", old, fp.FIELDS, name="甲基金A")

    calls: list[str] = []

    def fake_fetch(code: str, history, **kwargs):
        calls.append(code)
        return old

    monkeypatch.setattr(fp, "_fetch_one", fake_fetch)
    monkeypatch.setattr(fp, "_probe_latest", lambda codes, **kw: "2026-09-30")
    out = fp.refresh(store, config)
    assert out["counts"]["mode"] == "new"
    assert calls == ["000002"]
    assert out["counts"]["failed_count"] == 0

    calls.clear()
    fresh = pd.DataFrame(
        {"date": ["2026-12-31"], "stock_pct": [85.0], "bond_pct": [0.0], "cash_pct": [15.0], "nav_yi": [10.0]}
    )
    monkeypatch.setattr(fp, "_fetch_one", lambda code, history, **kw: calls.append(code) or fresh)
    monkeypatch.setattr(fp, "_probe_latest", lambda codes, **kw: "2026-12-31")
    out = fp.refresh(store, config)
    # 探测到大基金已披露新报告期：必须全量重抓，否则已披露的老基金永远停在旧期。
    assert out["counts"]["mode"] == "full"
    assert sorted(calls) == ["000001", "000002"]
    assert fp.refresh(store, config)["counts"]["mode"] == "new"


def test_refresh_keeps_empty_pages_recoverable(store, monkeypatch) -> None:
    """空页是可恢复的失败记录，不再连续两次后永久移出待抓。"""
    config = load_config()
    pool = pd.DataFrame([{"code": "000001", "name": "甲基金A", "type": "股票型", "base": "甲基金"}])
    monkeypatch.setattr(fp, "fund_pool", lambda cfg: pool)
    monkeypatch.setattr(fp, "_probe_latest", lambda codes, **kw: None)
    monkeypatch.setattr(fp, "_fetch_one", lambda code, history, **kw: pd.DataFrame(columns=["date", *fp.FIELDS]))
    out = fp.refresh(store, config)
    assert out["counts"]["fetched"] == 0
    assert out["counts"]["failed_count"] == 1
    assert out["counts"]["failed_sample"] == ["000001"]
    # 空页计入失败：整批都是空页时必须让上层看到“聚合不完整”。
    assert "fetch" in out["failed"]
    assert store.market.latest_fetch_status()["fund_positions"]["status"] == "failed"
    # 不会永久跳过：连续多轮都仍在待抓清单里，数据恢复后能写回。
    assert fp.refresh(store, config)["counts"]["pending"] == 1
    assert fp.refresh(store, config)["counts"]["pending"] == 1

    fresh = pd.DataFrame(
        {"date": ["2026-09-30"], "stock_pct": [85.0], "bond_pct": [0.0], "cash_pct": [15.0], "nav_yi": [10.0]}
    )
    monkeypatch.setattr(fp, "_fetch_one", lambda code, history, **kw: fresh)
    out = fp.refresh(store, config)
    assert out["counts"]["fetched"] == 1
    # 恢复成功后必须清除历史失败，健康度不能永久停在 failed。
    assert store.market.latest_fetch_status()["fund_positions"]["status"] == "ok"

    calls: list[str] = []
    monkeypatch.setattr(fp, "fund_pool", lambda cfg: pool)
    monkeypatch.setattr(fp, "_fetch_one", lambda code, history, **kw: calls.append(code) or fresh)
    out = fp.refresh(store, config)
    # 库内最新期已经追平，成功抓取的基金不再重复入队。
    assert out["counts"]["pending"] == 0
    assert calls == []


def test_refresh_marks_explicit_no_data_as_skipped(store, monkeypatch) -> None:
    """页面明确“暂无数据”不能当限流失败无限重试；连续两次确认后停止入队。"""
    config = load_config()
    pool = pd.DataFrame(
        [
            {"code": "000001", "name": "甲基金A", "type": "股票型", "base": "甲基金"},
            {"code": "000002", "name": "乙基金A", "type": "股票型", "base": "乙基金"},
        ]
    )
    monkeypatch.setattr(fp, "fund_pool", lambda cfg: pool)
    store.market.upsert_fund_catalog(pool.to_dict("records"))
    monkeypatch.setattr(fp, "_probe_latest", lambda codes, **kw: "2026-09-30")
    _write(store, "000002", [("2026-09-30", 80.0, 10.0)])
    empty = pd.DataFrame(columns=["date", *fp.FIELDS])
    empty.attrs["no_data"] = True
    calls: list[str] = []

    def fake(code: str, history, **kw):
        calls.append(code)
        return empty

    monkeypatch.setattr(fp, "_fetch_one", fake)
    out = fp.refresh(store, config)
    assert out["counts"]["skipped_count"] == 1
    assert out["counts"]["failed_count"] == 0
    assert "fetch" not in out["failed"]
    assert store.market.latest_fetch_status()["fund_positions"]["status"] == "skipped"
    # 明确“暂无数据”已确认该期无披露，下一次不再进入待抓清单。
    out2 = fp.refresh(store, config)
    assert out2["counts"]["target"] == 0
    assert calls == ["000001"]


def test_refresh_backfills_missing_report_period(store, monkeypatch) -> None:
    """单只基金的中期报告期缺失，不能被它自己的“最新日期”掩盖。"""
    config = load_config()
    pool = pd.DataFrame(
        [
            {"code": "000001", "name": "甲基金A", "type": "股票型", "base": "甲基金"},
            {"code": "000002", "name": "乙基金A", "type": "股票型", "base": "乙基金"},
        ]
    )
    monkeypatch.setattr(fp, "fund_pool", lambda cfg: pool)
    monkeypatch.setattr(fp, "_probe_latest", lambda codes, **kw: "2026-12-31")
    # 000001 缺 2026-09-30；000002 三期齐全，因此该报告期在库内是存在的。
    _write(store, "000001", [("2026-06-30", 80.0, 10.0), ("2026-12-31", 85.0, 10.0)])
    _write(store, "000002", [("2026-06-30", 70.0, 20.0), ("2026-09-30", 72.0, 20.0), ("2026-12-31", 75.0, 20.0)])

    calls: list[str] = []
    full = pd.DataFrame(
        [
            {"date": "2026-06-30", "stock_pct": 80.0, "bond_pct": 0.0, "cash_pct": 20.0, "nav_yi": 10.0},
            {"date": "2026-09-30", "stock_pct": 82.0, "bond_pct": 0.0, "cash_pct": 18.0, "nav_yi": 10.0},
            {"date": "2026-12-31", "stock_pct": 85.0, "bond_pct": 0.0, "cash_pct": 15.0, "nav_yi": 10.0},
        ]
    )
    monkeypatch.setattr(fp, "_fetch_one", lambda code, history, **kw: calls.append(code) or full)
    out = fp.refresh(store, config)
    assert out["counts"]["gap_codes"] == 1
    assert calls == ["000001"]
    stored = store.market.load_series("fund_positions")
    assert "2026-09-30" in set(stored["date"].dt.strftime("%Y-%m-%d"))


def test_refresh_reports_network_failures(store, monkeypatch) -> None:
    config = load_config()
    pool = pd.DataFrame([{"code": "000001", "name": "甲基金A", "type": "股票型", "base": "甲基金"}])
    monkeypatch.setattr(fp, "fund_pool", lambda cfg: pool)
    monkeypatch.setattr(fp, "_probe_latest", lambda codes, **kw: None)

    def boom(code, history, **kw):
        raise RuntimeError("HTTP 514")

    monkeypatch.setattr(fp, "_fetch_one", boom)
    out = fp.refresh(store, config)
    assert out["counts"]["failed_sample"] == ["000001"]
    # 真正的抓取失败仍要让上层看到，否则聚合不完整会被悄悄放过。
    assert "fetch" in out["failed"]


def test_flows_cache_sees_new_fund_positions(store) -> None:
    from compass.services.queries import Queries

    config = load_config()
    _catalog(store)
    _write(store, "000001", [("2026-09-30", 90.0, 100.0)])
    queries = Queries(store, config)
    assert queries.flows()["fund_position"]["latest"]["stock_pct"] == pytest.approx(90.0)
    _write(store, "000002", [("2026-09-30", 70.0, 300.0)])
    # 新增基金会改变加权结果，缓存必须按库内容失效。
    assert queries.flows()["fund_position"]["latest"]["stock_pct"] == pytest.approx(75.0)
