"""数据链路 P0：失败状态、长历史编排、按标的缺口与实时新鲜度门禁。"""
from __future__ import annotations

import sys
import types

import pandas as pd
import pytest

from compass.config import load_config

# ---------------------------------------------------------------------------
# P0-1 抓取失败/空结果必须可识别


def test_treasury_refresh_raises_on_failure(store, monkeypatch) -> None:
    from compass.sources import treasury

    def boom(**kwargs):
        raise RuntimeError("network down")

    monkeypatch.setitem(sys.modules, "akshare", types.SimpleNamespace(bond_zh_us_yield_em=boom))
    with pytest.raises(RuntimeError, match="国债"):
        treasury.refresh(store)


def test_legulegu_failure_is_reported_even_with_cache(store, monkeypatch) -> None:
    from compass.sources import legulegu

    store.market.upsert_series(
        "legulegu_pe", "000300",
        pd.DataFrame({"date": ["2026-06-30"], "static_pe": [12.0], "rolling_pe": [13.0]}),
        ["static_pe", "rolling_pe"],
    )

    def boom(**kwargs):
        raise RuntimeError("blocked")

    monkeypatch.setitem(sys.modules, "akshare", types.SimpleNamespace(stock_index_pe_lg=boom))
    # 编排层调用要求“用了缓存也算失败”，否则质量清单要等 max_age 才知道数据没更新。
    with pytest.raises(RuntimeError, match="乐咕"):
        legulegu.load_lg_pe(refresh=True, store=store, raise_on_failure=True)
    cached = legulegu.load_lg_pe(refresh=True, store=store)
    assert not cached.empty


def test_quote_refresh_failure_is_not_swallowed(store, monkeypatch) -> None:
    from compass.sources import quotes

    def boom(*args, **kwargs):
        raise RuntimeError("quote timeout")

    monkeypatch.setattr(quotes, "http_get", boom)
    with pytest.raises(RuntimeError, match="行情刷新失败"):
        quotes.refresh_etf_quotes(store, load_config())


def test_sw_weekly_parse_regression_raises(store, monkeypatch) -> None:
    from compass.sources import sw

    fake = types.SimpleNamespace(
        index_analysis_week_month_sw=lambda symbol: pd.DataFrame({"date": ["2026-12-11"]}),
        index_analysis_weekly_sw=lambda symbol, date: pd.DataFrame({"奇怪字段": [1.0]}),
    )
    monkeypatch.setitem(sys.modules, "akshare", fake)
    with pytest.raises(RuntimeError, match="解析异常"):
        sw.refresh_weekly(store)


def test_sw_weekly_empty_result_raises(store, monkeypatch) -> None:
    from compass.sources import sw

    fake = types.SimpleNamespace(
        index_analysis_week_month_sw=lambda symbol: pd.DataFrame({"date": ["2026-12-11"]}),
        index_analysis_weekly_sw=lambda symbol, date: pd.DataFrame(),
    )
    monkeypatch.setitem(sys.modules, "akshare", fake)
    with pytest.raises(RuntimeError, match="均未返回可用数据"):
        sw.refresh_weekly(store)


def _sw_monthly_frame(count: int) -> pd.DataFrame:
    codes = [f"8010{i:02d}" for i in range(count)]
    return pd.DataFrame(
        {
            "指数代码": codes,
            "指数名称": [f"行业{c}" for c in codes],
            "市盈率": [10.0] * count,
            "市净率": [1.0] * count,
            "股息率": [2.0] * count,
            "收盘指数": [100.0] * count,
        }
    )


def test_sw_monthly_failed_months_are_reported(store, monkeypatch) -> None:
    """逐月 continue 不能让整个数据源记为成功。"""
    from compass.sources import sw

    def boom(*args, **kwargs):
        raise RuntimeError("blocked")

    fake = types.SimpleNamespace(
        index_analysis_week_month_sw=lambda symbol: pd.DataFrame({"date": ["2026-10-31", "2026-11-30"]}),
        index_analysis_monthly_sw=boom,
        index_analysis_daily_sw=boom,
    )
    monkeypatch.setitem(sys.modules, "akshare", fake)
    with pytest.raises(RuntimeError, match="2/2 个月"):
        sw.refresh_monthly(store, force=True)


def test_sw_monthly_partial_industry_payload_is_failure(store, monkeypatch) -> None:
    """月报只返回 3 个行业：既不能写入，也不能算成功。"""
    from compass.sources import sw

    fake = types.SimpleNamespace(
        index_analysis_week_month_sw=lambda symbol: pd.DataFrame({"date": ["2026-11-30"]}),
        index_analysis_monthly_sw=lambda symbol, date: _sw_monthly_frame(3),
        index_analysis_daily_sw=lambda symbol, start_date, end_date: pd.DataFrame(),
    )
    monkeypatch.setitem(sys.modules, "akshare", fake)
    with pytest.raises(RuntimeError, match="1/1 个月"):
        sw.refresh_monthly(store, force=True)
    assert store.market.load_series("sw_monthly").empty


def test_sw_monthly_truncated_payload_is_failure_even_above_ten(store, monkeypatch) -> None:
    """20 个行业仍属截断响应：不能因为超过旧阈值 10 就被当成完整月份。"""
    from compass.sources import sw

    assert sw.MIN_INDUSTRIES >= 29
    fake = types.SimpleNamespace(
        index_analysis_week_month_sw=lambda symbol: pd.DataFrame({"date": ["2026-11-30"]}),
        index_analysis_monthly_sw=lambda symbol, date: _sw_monthly_frame(20),
        index_analysis_daily_sw=lambda symbol, start_date, end_date: pd.DataFrame(),
    )
    monkeypatch.setitem(sys.modules, "akshare", fake)
    with pytest.raises(RuntimeError, match="1/1 个月"):
        sw.refresh_monthly(store, force=True)
    assert store.market.load_series("sw_monthly").empty


def _sw_daily_frame(count: int, date: str = "2026-11-30") -> pd.DataFrame:
    frame = _sw_monthly_frame(count)
    frame["发布日期"] = date
    return frame


def test_sw_monthly_truncated_response_falls_back_to_daily(store, monkeypatch) -> None:
    """月报被截断时，日度月末值足够完整仍可补出该月。"""
    from compass.sources import sw

    fake = types.SimpleNamespace(
        index_analysis_week_month_sw=lambda symbol: pd.DataFrame({"date": ["2026-11-30"]}),
        index_analysis_monthly_sw=lambda symbol, date: _sw_monthly_frame(20),
        index_analysis_daily_sw=lambda symbol, start_date, end_date: _sw_daily_frame(31),
    )
    monkeypatch.setitem(sys.modules, "akshare", fake)
    written = sw.refresh_monthly(store, force=True)
    assert written == 31 * 4
    assert store.market.latest_date("sw_monthly") == "2026-11-30"


def test_sw_monthly_full_payload_is_written(store, monkeypatch) -> None:
    from compass.sources import sw

    fake = types.SimpleNamespace(
        index_analysis_week_month_sw=lambda symbol: pd.DataFrame({"date": ["2026-11-30"]}),
        index_analysis_monthly_sw=lambda symbol, date: _sw_monthly_frame(31),
        index_analysis_daily_sw=lambda symbol, start_date, end_date: pd.DataFrame(),
    )
    monkeypatch.setitem(sys.modules, "akshare", fake)
    written = sw.refresh_monthly(store, force=True)
    assert written == 31 * 4  # 31 个行业 × close/pe/pb/dy
    assert store.market.latest_date("sw_monthly") == "2026-11-30"


def test_sw_monthly_missing_dy_is_filled_from_daily(store, monkeypatch) -> None:
    """上游月报整列 dy 为空（如 2013-06）时用官方日度月内最后有效值补齐。"""
    from compass.sources import sw

    monthly = _sw_monthly_frame(31)
    monthly["股息率"] = float("nan")

    def daily(symbol, start_date, end_date):
        frame = _sw_daily_frame(31)
        for code_idx, _ in enumerate(frame["指数代码"]):
            frame.loc[code_idx, "股息率"] = 1.5 + code_idx * 0.1
        return frame

    fake = types.SimpleNamespace(
        index_analysis_week_month_sw=lambda symbol: pd.DataFrame({"date": ["2026-11-30"]}),
        index_analysis_monthly_sw=lambda symbol, date: monthly,
        index_analysis_daily_sw=daily,
    )
    monkeypatch.setitem(sys.modules, "akshare", fake)
    written = sw.refresh_monthly(store, force=True)
    assert written == 31 * 4
    frame = store.market.load_wide("sw_monthly", "dy")
    assert len(frame) == 1
    assert frame.iloc[0].notna().all()


def test_repair_sw_uses_existing_month_date(store, monkeypatch) -> None:
    """repair-sw 必须沿用当月已有日期（如 2013-06-28），不能另造月末 06-30 行。"""
    from compass.services.data_repair import repair_sw_from_daily, sw_missing_months
    from compass.sources import sw

    store.market.upsert_series(
        "sw_monthly", "801050",
        pd.DataFrame({"date": ["2013-06-28"], "close": [2391.96], "pe": [2.31], "pb": [32.65]}),
        ["close", "pe", "pb"],
    )
    issues = sw_missing_months(store, ["801050"])
    assert issues and issues[0]["date"] == "2013-06-28"

    daily = pd.DataFrame({
        "date": pd.to_datetime(["2013-06-27", "2013-06-28"]),
        "code": ["801050", "801050"],
        "name": ["有色金属", "有色金属"],
        "close": [2400.0, 2391.96],
        "pe": [2.30, 2.31],
        "pb": [32.0, 32.65],
        "dy": [1.10, 1.25],
    })
    monkeypatch.setattr(sw, "fetch_daily", lambda start, end: daily)
    written = repair_sw_from_daily(store, issues, log=lambda *a, **k: None)
    assert written == 1
    assert sw_missing_months(store, ["801050"]) == []
    dates = store.market.available_dates("sw_monthly")
    assert dates == ["2013-06-28"]


class _FakeResponse:
    def __init__(self, payload: dict) -> None:
        self._payload = payload
        self.encoding = None
        self.apparent_encoding = "utf-8"

    def json(self) -> dict:
        return self._payload


def test_csindex_missing_pe_column_raises(store, monkeypatch) -> None:
    """中证接口缺 peg 列时不能静默写入 0 行 PE。"""
    from compass.sources import csindex

    payload = {"data": [{"tradeDate": "20260105", "close": 4000.0}]}
    monkeypatch.setattr(csindex, "http_get", lambda *args, **kwargs: _FakeResponse(payload))
    with pytest.raises(RuntimeError, match="peg"):
        csindex.refresh_history(store, "000300")
    assert store.market.load_series("cs_index").empty


def test_csindex_long_missing_pe_column_raises(store, monkeypatch) -> None:
    from compass.sources import long_history

    payload = {"data": [{"tradeDate": "20260105", "close": 4000.0}]}
    monkeypatch.setattr(long_history, "http_get", lambda *args, **kwargs: _FakeResponse(payload))
    with pytest.raises(RuntimeError, match="peg"):
        long_history.refresh_cs_long(store, "000300")
    assert store.market.load_series("cs_index_long").empty


def test_csindex_with_pe_column_is_written(store, monkeypatch) -> None:
    from compass.sources import csindex

    payload = {"data": [{"tradeDate": "20260105", "close": 4000.0, "peg": 12.0}]}
    monkeypatch.setattr(csindex, "http_get", lambda *args, **kwargs: _FakeResponse(payload))
    assert csindex.refresh_history(store, "000300") == 2
    frame = store.market.load_frame("cs_index", ref="000300")
    assert float(frame["pe"].iloc[-1]) == pytest.approx(12.0)


def test_csindex_reuse_long_history_keeps_pe_and_amount(store, monkeypatch) -> None:
    """复用 cs_index_long 时 pe/amount 必须随新索引正确对齐，不能整列变 NaN。"""
    from compass.sources import csindex

    day = pd.Timestamp.now().normalize().strftime("%Y-%m-%d")
    store.market.upsert_series(
        "cs_index_long", "000300",
        pd.DataFrame({"date": [day], "close": [4001.0], "pe": [11.5], "amount": [23.4]}),
        ["close", "pe", "amount"],
    )

    def no_network(*args, **kwargs):
        raise AssertionError("已复用 cs_index_long，不应再请求官网")

    monkeypatch.setattr(csindex, "http_get", no_network)
    csindex.refresh_history(store, "000300")
    frame = store.market.load_frame("cs_index", ref="000300")
    assert float(frame["close"].iloc[-1]) == pytest.approx(4001.0)
    assert float(frame["pe"].iloc[-1]) == pytest.approx(11.5)
    assert float(frame["amount"].iloc[-1]) == pytest.approx(23.4)


def test_csindex_reuse_matches_direct_path(store, tmp_path, monkeypatch) -> None:
    """复用分支与官网直取路径写入的 close/pe/amount 必须一致。"""
    from compass.sources import csindex
    from compass.storage.repositories import Store

    days = [
        (pd.Timestamp.now().normalize() - pd.Timedelta(days=offset)).strftime("%Y%m%d")
        for offset in (2, 1, 0)
    ]
    payload = {
        "data": [
            {"tradeDate": d, "close": 4000.0 + i, "peg": 12.0 + i, "tradingValue": 20.0 + i}
            for i, d in enumerate(days)
        ]
    }
    monkeypatch.setattr(csindex, "http_get", lambda *a, **k: _FakeResponse(payload))
    csindex.refresh_history(store, "000300")
    direct = store.market.load_frame("cs_index", ref="000300").sort_index()

    reuse_store = Store(tmp_path / "reuse.db")
    reuse_store.init()
    long_df = pd.DataFrame(
        {
            "date": pd.to_datetime(days),
            "close": [4000.0 + i for i in range(3)],
            "pe": [12.0 + i for i in range(3)],
            "amount": [20.0 + i for i in range(3)],
        }
    )
    reuse_store.market.upsert_series(
        "cs_index_long", "000300", long_df, ["close", "pe", "amount"]
    )
    monkeypatch.setattr(
        csindex, "http_get", lambda *a, **k: (_ for _ in ()).throw(AssertionError("不应直取"))
    )
    csindex.refresh_history(reuse_store, "000300")
    reused = reuse_store.market.load_frame("cs_index", ref="000300").sort_index()

    assert set(reused.columns) == set(direct.columns)
    pd.testing.assert_frame_equal(
        reused[["close", "pe", "amount"]], direct[["close", "pe", "amount"]]
    )


def test_csindex_reuse_tolerates_missing_pe(store, monkeypatch) -> None:
    """cs_index_long 没有可用 pe 时复用仍应写入 close/amount，不报错。"""
    from compass.sources import csindex
    from compass.storage import db

    day = pd.Timestamp.now().normalize().strftime("%Y-%m-%d")
    store.market.upsert_series(
        "cs_index_long", "930955",
        pd.DataFrame({"date": [day], "close": [1200.0], "amount": [5.0]}),
        ["close", "amount"],
    )
    monkeypatch.setattr(
        csindex, "http_get", lambda *a, **k: (_ for _ in ()).throw(AssertionError("不应直取"))
    )
    csindex.refresh_history(store, "930955")
    frame = store.market.load_frame("cs_index", ref="930955")
    assert float(frame["close"].iloc[-1]) == pytest.approx(1200.0)
    assert float(frame["amount"].iloc[-1]) == pytest.approx(5.0)
    assert "pe" not in frame.columns or frame["pe"].isna().all()
    assert db.verify_database(store.path)["ok"] is True


def test_csindex_reuse_long_history_coerces_blank_pe() -> None:
    """pe 列存在但全为空值时，复用分支按 NaN 处理而不抛错。"""
    from compass.sources import csindex

    day = pd.Timestamp.now().normalize()

    class FakeMarket:
        def load_frame(self, dataset, ref="", start=None, **kwargs):
            return pd.DataFrame(
                {"close": [4000.0], "pe": [None], "amount": [""]},
                index=pd.DatetimeIndex([day], name="date"),
            )

    class FakeStore:
        market = FakeMarket()

    out = csindex._reuse_long_history(FakeStore(), "000300", "20140101")
    assert out is not None
    assert out["close"].tolist() == [4000.0]
    assert out["pe"].isna().all()
    assert out["amount"].isna().all()


def test_csindex_missing_pe_is_allowed_for_non_erp_code(store, monkeypatch) -> None:
    """非 ERP 指数不返回 peg：只写收盘价并记录 PE 不可用，不能永久 failed。"""
    from compass.sources import csindex
    from compass.storage import db

    payload = {"data": [{"tradeDate": "20260105", "close": 1200.0}]}
    monkeypatch.setattr(csindex, "http_get", lambda *args, **kwargs: _FakeResponse(payload))
    assert csindex.refresh_history(store, "930955") == 1
    frame = store.market.load_frame("cs_index", ref="930955")
    assert float(frame["close"].iloc[-1]) == pytest.approx(1200.0)
    assert "pe" not in frame.columns or frame["pe"].isna().all()
    assert "930955" in set(store.market.load_series("cs_index")["ref"].astype(str))
    # close-only 不能留下 row_count=0 的 series_meta，否则 data verify 会假失败。
    assert db.verify_database(store.path)["ok"] is True


def test_csindex_long_missing_pe_is_allowed_for_non_erp_code(store, monkeypatch) -> None:
    from compass.sources import long_history
    from compass.storage import db

    payload = {"data": [{"tradeDate": "20260105", "close": 1200.0}]}
    monkeypatch.setattr(long_history, "http_get", lambda *args, **kwargs: _FakeResponse(payload))
    assert long_history.refresh_cs_long(store, "930955") == 1
    frame = store.market.load_frame("cs_index_long", ref="930955")
    assert float(frame["close"].iloc[-1]) == pytest.approx(1200.0)
    assert "pe" not in frame.columns or frame["pe"].isna().all()
    assert db.verify_database(store.path)["ok"] is True



def _stub_core_sources(monkeypatch, refresh_mod) -> None:
    for name in ("refresh_monthly", "refresh_weekly", "refresh_daily"):
        monkeypatch.setattr(refresh_mod.sw, name, lambda *a, **k: 0)
    for name in ("refresh_history", "refresh_dividend"):
        monkeypatch.setattr(refresh_mod.csindex, name, lambda *a, **k: 0)
    monkeypatch.setattr(refresh_mod, "load_lg_pe", lambda *a, **k: pd.DataFrame())
    monkeypatch.setattr(refresh_mod.long_history, "refresh_cs_long", lambda *a, **k: 0)
    monkeypatch.setattr(refresh_mod.long_history, "refresh_asset", lambda *a, **k: 0)
    monkeypatch.setattr(
        refresh_mod.long_history, "refresh_etf_real",
        lambda *a, **k: {"counts": {"rows": 0}, "failed": {}},
    )
    monkeypatch.setattr(refresh_mod, "refresh_etf_quotes", lambda *a, **k: 0)
    monkeypatch.setattr(refresh_mod, "refresh_portfolio_quotes", lambda *a, **k: 0)
    monkeypatch.setattr(refresh_mod.margin, "fetch_margin", lambda *a, **k: 0)
    monkeypatch.setattr(refresh_mod.treasury, "refresh", lambda *a, **k: 0)
    # 综合赔率输入源：测试不得真实联网。
    monkeypatch.setattr(refresh_mod, "refresh_all_a_valuation", lambda *a, **k: {"counts": {}, "failed": {}})
    for module_name in ("macro_cn", "market_monthly", "bond_index", "fund_issuance", "market_snapshot"):
        monkeypatch.setattr(getattr(refresh_mod, module_name), "refresh", lambda *a, **k: 0)
    monkeypatch.setattr(refresh_mod.market_history, "is_backfilled", lambda *a, **k: True)
    monkeypatch.setattr(refresh_mod.market_history, "recent_missing_days", lambda *a, **k: [])
    for module_name in ("national_team", "etf_universe", "fund_position", "fund_industry"):
        monkeypatch.setattr(
            getattr(refresh_mod, module_name), "refresh",
            lambda *a, **k: {"counts": {}, "failed": {}},
        )


def test_refresh_all_marks_failed_source_and_quality_alerts(store, monkeypatch) -> None:
    from compass.services import refresh as refresh_mod
    from compass.services.data_quality import assess_data_quality

    config = load_config()
    _stub_core_sources(monkeypatch, refresh_mod)

    def treasury_fails(*args, **kwargs):
        raise RuntimeError("国债接口失败")

    monkeypatch.setattr(refresh_mod.treasury, "refresh", treasury_fails)
    report = refresh_mod.refresh_all(store, config)
    assert report.steps["treasury"].startswith("failed")
    assert report.steps["sw_monthly"] == "ok"
    assert store.market.latest_fetch_status()["treasury"]["status"] == "failed"
    # 不必等到 max_age 过期，同一轮质量检查就能看到抓取失败。
    quality = assess_data_quality(store, config)
    assert any(
        issue["dataset"] == "treasury" and issue["code"] == "latest_fetch_failed"
        for issue in quality["issues"]
    )


def test_refresh_all_marks_sw_monthly_failed_when_months_missing(store, monkeypatch) -> None:
    """申万月度部分月份失败必须让整源记为 failed，不能因为写入了其他月份就算 ok。"""
    from compass.services import refresh as refresh_mod

    config = load_config()
    _stub_core_sources(monkeypatch, refresh_mod)

    def sw_fails(*args, **kwargs):
        raise RuntimeError("[申万月度] 2/6 个月无可用数据")

    monkeypatch.setattr(refresh_mod.sw, "refresh_monthly", sw_fails)
    report = refresh_mod.refresh_all(store, config)
    assert report.steps["sw_monthly"].startswith("failed")
    assert store.market.latest_fetch_status()["sw_monthly"]["status"] == "failed"


# ---------------------------------------------------------------------------
# P0-3 长历史纳入日常刷新，代码从配置派生


def test_refresh_long_uses_all_configured_cs_codes(store, monkeypatch) -> None:
    from compass.sources import long_history as lh

    config = load_config()
    seen: list[str] = []
    frame = pd.DataFrame({"date": ["2026-12-10"], "close": [1.0], "pe": [10.0]})
    monkeypatch.setattr(lh, "_cs_long", lambda code: seen.append(code) or frame)
    asset_frame = pd.DataFrame({"date": ["2026-12-10"], "close": [1.0], "cn2y": [1.0], "cn10y": [2.0]})
    for spec in lh.LONG_ASSETS.values():
        monkeypatch.setitem(spec, "fn", lambda: asset_frame)
    monkeypatch.setattr(lh, "load_lg_pe", lambda **kwargs: pd.DataFrame())

    out = lh.refresh_long(store, config)
    expected = lh.configured_cs_codes(config)
    assert seen == expected
    # 配置里有 8 个中证代码，硬编码 5 个会静默漏抓新增标的。
    assert {"000510", "000688", "H30184"} <= set(expected)
    assert out["gold"] > 0


def test_configured_cs_codes_none_returns_defaults() -> None:
    from compass.domain.universes import CS_CODES
    from compass.sources import long_history as lh

    expected = sorted(CS_CODES)
    assert lh.configured_cs_codes(None) == expected
    assert lh.configured_cs_codes() == expected
    assert lh.configured_cs_codes({}) == expected
    assert lh.configured_cs_codes({"buckets": []}) == expected


def test_refresh_long_default_argument_uses_builtin_codes(store, monkeypatch) -> None:
    from compass.sources import long_history as lh

    seen: list[str] = []
    frame = pd.DataFrame({"date": ["2026-12-10"], "close": [1.0], "pe": [10.0]})
    monkeypatch.setattr(lh, "_cs_long", lambda code: seen.append(code) or frame)
    asset_frame = pd.DataFrame({"date": ["2026-12-10"], "close": [1.0], "cn2y": [1.0], "cn10y": [2.0]})
    for spec in lh.LONG_ASSETS.values():
        monkeypatch.setitem(spec, "fn", lambda: asset_frame)
    monkeypatch.setattr(lh, "load_lg_pe", lambda **kwargs: pd.DataFrame())
    monkeypatch.setattr(lh, "refresh_etf_real", lambda store: {"counts": {"rows": 0}, "failed": {}})

    out = lh.refresh_long(store)
    assert seen == lh.configured_cs_codes(None)
    assert out["gold"] > 0


def test_refresh_all_includes_long_history(store, monkeypatch) -> None:
    from compass.services import refresh as refresh_mod
    from compass.sources import long_history as lh

    config = load_config()
    _stub_core_sources(monkeypatch, refresh_mod)
    cs_seen: list[str] = []
    asset_seen: list[str] = []
    monkeypatch.setattr(refresh_mod.long_history, "refresh_cs_long", lambda s, c: cs_seen.append(c) or 0)
    monkeypatch.setattr(refresh_mod.long_history, "refresh_asset", lambda s, d: asset_seen.append(d) or 0)

    report = refresh_mod.refresh_all(store, config)
    # 长历史包含配置内标的 + 综合赔率专用的中证全指（000985），后者不进面板。
    assert cs_seen == list(lh.configured_cs_codes(config)) + list(lh.ODDS_INDEXES)
    assert asset_seen == ["gold", "spx", "ndx", "soybean"]
    assert report.steps["gold"] == "ok"


# ---------------------------------------------------------------------------
# P0-4 按标的/报告期检查缺口


def test_national_team_prices_backfills_stale_code(store, monkeypatch) -> None:
    from compass.sources import national_team as nt

    config = load_config()
    config.flows["national_team"]["etfs"] = [
        {"code": "510300", "market": "sh", "name": "a", "group": "g", "kind": "broad"},
        {"code": "510050", "market": "sh", "name": "b", "group": "g", "kind": "broad"},
    ]
    today = pd.Timestamp.today().normalize()
    recent = (today - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    older = (today - pd.Timedelta(days=6)).strftime("%Y-%m-%d")
    store.market.upsert_series("nt_prices", "510300", pd.DataFrame({"date": [recent], "close": [4.0]}), ["close"])
    store.market.upsert_series("nt_prices", "510050", pd.DataFrame({"date": [older], "close": [2.0]}), ["close"])

    calls: list[str] = []

    def fake_hist(symbol: str) -> pd.DataFrame:
        calls.append(symbol)
        return pd.DataFrame({"date": [recent], "close": [2.1]})

    monkeypatch.setitem(sys.modules, "akshare", types.SimpleNamespace(fund_etf_hist_sina=fake_hist))
    total, failed = nt.fetch_prices(store, config)
    # 数据集最新日期已更新到昨天，但 510050 仍落后，必须单独回补。
    assert calls == ["sh510050"]
    assert not failed
    assert total == 1


def test_national_team_shares_backfills_single_code_gap(store, monkeypatch) -> None:
    from compass.sources import national_team as nt

    config = load_config()
    config.flows["national_team"]["etfs"] = [
        {"code": "510300", "market": "sh", "name": "a", "group": "g", "kind": "broad"},
        {"code": "510050", "market": "sh", "name": "b", "group": "g", "kind": "broad"},
    ]
    days = ["2026-12-08", "2026-12-09", "2026-12-10"]
    store.market.upsert_series("nt_prices", "510300", pd.DataFrame({"date": days, "close": [4.0] * 3}), ["close"])
    store.market.upsert_series("nt_shares", "510300", pd.DataFrame({"date": days, "shares": [1e8] * 3}), ["shares"])
    store.market.upsert_series(
        "nt_shares", "510050", pd.DataFrame({"date": days[:2], "shares": [2e8, 2e8]}), ["shares"]
    )

    seen: list[str] = []

    def fake_sse(day: pd.Timestamp, codes: set[str]) -> pd.DataFrame:
        seen.append(str(day.date()))
        if pd.Timestamp(day) == pd.Timestamp(days[-1]):
            return pd.DataFrame([{
                "date": pd.Timestamp(day), "code": "510050", "market": "sh",
                "name": "b", "shares": 2.1e8,
            }])
        return pd.DataFrame(columns=nt.SHARE_COLUMNS)

    monkeypatch.setattr(nt, "_sse_shares", fake_sse)
    monkeypatch.setattr(nt, "_szse_shares", lambda *a, **k: pd.DataFrame(columns=nt.SHARE_COLUMNS))
    total, failed = nt.fetch_shares(store, config)
    # 全市场水位已到 12-10，510050 缺 12-10，必须只补这一天。
    assert seen == ["2026-12-10"]
    assert not failed
    assert total == 1


def test_etf_universe_prices_backfills_stale_code(store, monkeypatch) -> None:
    from compass.sources import etf_universe as eu

    config = load_config()
    store.market.upsert_etf_catalog(
        [
            {"code": "510300", "name": "300ETF", "market": "sh", "tracking": "沪深300指数"},
            {"code": "510310", "name": "HS300ETF", "market": "sh", "tracking": "沪深300指数"},
        ]
    )
    for code in ("510300", "510310"):
        store.market.upsert_series(
            "etf_universe_shares", code, pd.DataFrame({"date": ["2026-12-10"], "shares": [1e8]}), ["shares"]
        )
    store.market.upsert_series(
        "etf_universe_prices", "510300", pd.DataFrame({"date": ["2026-12-10"], "close": [4.0]}), ["close"]
    )
    store.market.upsert_series(
        "etf_universe_prices", "510310", pd.DataFrame({"date": ["2026-12-09"], "close": [2.0]}), ["close"]
    )
    calls: list[str] = []

    def fake_hist(symbol: str) -> pd.DataFrame:
        calls.append(symbol)
        return pd.DataFrame({"date": ["2026-12-10"], "close": [2.2]})

    monkeypatch.setitem(sys.modules, "akshare", types.SimpleNamespace(fund_etf_hist_sina=fake_hist))
    out = eu.fetch_latest_prices(store, config)
    # 510300 价格已覆盖份额日；510310 落后一天，不能因为数据集最新价够了就跳过。
    assert calls == ["sh510310"]
    assert out["rows"] == 1
    prices = store.market.latest_dates("etf_universe_prices")
    assert prices["510310"] == "2026-12-10"


def test_etf_universe_shares_backfills_single_code_gap(store, monkeypatch) -> None:
    from compass.sources import etf_universe as eu

    config = load_config()
    store.market.upsert_etf_catalog(
        [{"code": "510300", "name": "300ETF", "market": "sh", "tracking": "沪深300指数"}]
    )
    days = ["2026-12-08", "2026-12-09", "2026-12-10"]
    store.market.upsert_series("nt_prices", "510300", pd.DataFrame({"date": days, "close": [4.0] * 3}), ["close"])
    store.market.upsert_series(
        "etf_universe_shares", "510300", pd.DataFrame({"date": [days[0], days[2]], "shares": [1e8, 1.1e8]}), ["shares"]
    )
    store.market.upsert_series(
        eu.CHECKPOINT, "sh", pd.DataFrame({"date": [days[-1]], "done": [1.0]}), ["done"]
    )

    seen: list[str] = []

    def fake_sse(day: pd.Timestamp) -> pd.DataFrame:
        seen.append(str(day.date()))
        return pd.DataFrame([{
            "date": pd.Timestamp(day), "code": "510300", "name": "300ETF",
            "market": "sh", "shares": 1.05e8,
        }])

    monkeypatch.setattr(eu, "_sse_day", fake_sse)
    monkeypatch.setattr(eu, "_szse_range", lambda *a, **k: pd.DataFrame(columns=eu.SHARE_COLUMNS))
    out = eu.fetch_shares(store, config)
    # checkpoint 已到 12-10，但该标的缺 12-09，必须单独回补。
    assert seen == ["2026-12-09"]
    assert out["rows"] == 1


# ---------------------------------------------------------------------------
# P0-5 实时分析使用与回测一致的新鲜度门禁


def _seed_analysis_inputs(store, *, treasury_date: str, pe_date: str) -> None:
    store.market.upsert_series(
        "sw_monthly", "801050",
        pd.DataFrame({"date": [pe_date], "close": [100.0], "pe": [20.0], "pb": [2.0], "dy": [1.0]}),
        ["close", "pe", "pb", "dy"],
    )
    store.market.upsert_series(
        "treasury", "", pd.DataFrame({"date": [treasury_date], "cn10y": [2.0]}), ["cn10y"]
    )
    store.market.upsert_series(
        "cs_index", "000300", pd.DataFrame({"date": [pe_date], "close": [4000.0], "pe": [12.0]}),
        ["close", "pe"],
    )


def test_build_raw_blocks_stale_treasury(store) -> None:
    from compass.services.update import build_raw

    today = pd.Timestamp.now().normalize()
    stale = (today - pd.Timedelta(days=60)).strftime("%Y-%m-%d")
    _seed_analysis_inputs(store, treasury_date=stale, pe_date=today.strftime("%Y-%m-%d"))
    with pytest.raises(ValueError, match="10Y 国债收益率"):
        build_raw(store, load_config())


def test_build_raw_accepts_fresh_inputs(store) -> None:
    from compass.services.update import build_raw

    today = pd.Timestamp.now().normalize()
    recent = (today - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    _seed_analysis_inputs(store, treasury_date=recent, pe_date=recent)
    raw = build_raw(store, load_config())
    assert raw["treasury"]["date"] == recent
    assert "000300" in raw["cs_hist"]


def test_build_raw_blocks_when_cs_pe_missing(store) -> None:
    """中证 PE 全缺时不能用乐咕静态 PE 顶替出结论。"""
    from compass.services.update import build_raw

    today = pd.Timestamp.now().normalize()
    recent = (today - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    store.market.upsert_series(
        "sw_monthly", "801050",
        pd.DataFrame({"date": [recent], "close": [100.0], "pe": [20.0], "pb": [2.0], "dy": [1.0]}),
        ["close", "pe", "pb", "dy"],
    )
    store.market.upsert_series("treasury", "", pd.DataFrame({"date": [recent], "cn10y": [2.0]}), ["cn10y"])
    store.market.upsert_series(
        "legulegu_pe", "000300", pd.DataFrame({"date": [recent], "static_pe": [12.0]}), ["static_pe"]
    )
    store.market.upsert_series(
        "cs_index", "000300", pd.DataFrame({"date": [recent], "close": [4000.0]}), ["close"]
    )
    with pytest.raises(ValueError, match="PE 全部缺失"):
        build_raw(store, load_config())


def test_build_raw_sees_stale_cs_pe_instead_of_fresh_legulegu_fallback(store) -> None:
    """2011-06 之后中证 PE 缺失就是缺失：乐咕的新日期不能掩盖时效缺口。"""
    from compass.services.update import build_raw

    today = pd.Timestamp.now().normalize()
    recent = (today - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    stale = (today - pd.Timedelta(days=120)).strftime("%Y-%m-%d")
    store.market.upsert_series(
        "sw_monthly", "801050",
        pd.DataFrame({"date": [recent], "close": [100.0], "pe": [20.0], "pb": [2.0], "dy": [1.0]}),
        ["close", "pe", "pb", "dy"],
    )
    store.market.upsert_series("treasury", "", pd.DataFrame({"date": [recent], "cn10y": [2.0]}), ["cn10y"])
    # 乐咕每天都有“新鲜”的静态 PE。
    store.market.upsert_series(
        "legulegu_pe", "000300", pd.DataFrame({"date": [recent], "static_pe": [12.0]}), ["static_pe"]
    )
    # 中证只在很久以前有过 PE，尾部只剩价格。
    store.market.upsert_series(
        "cs_index", "000300",
        pd.DataFrame({"date": ["2012-01-04", stale], "close": [2500.0, 4000.0], "pe": [14.0, None]}),
        ["close", "pe"],
    )
    with pytest.raises(ValueError, match="沪深300 PE"):
        build_raw(store, load_config())


def _quality_payload(*, blocked: bool, decision_ready: bool | None = None) -> dict:
    issues = []
    if blocked:
        issues.append({
            "dataset": "treasury", "ref": "", "code": "stale", "field": None,
            "severity": "error", "last_date": "2026-01-01", "message": "10Y 国债已 300 天未更新",
        })
    decision = (not blocked) if decision_ready is None else decision_ready
    blockers = [] if decision else [{
        "input": "erp.y10", "dataset": "treasury_long", "ref": "", "field": "cn10y",
        "code": "erp_y10_stale", "severity": "error", "message": "10Y 国债已超龄",
    }]
    warnings = [{
        "input": "gold", "dataset": "gold", "ref": "", "field": "close",
        "code": "gold_missing_weight_zero", "severity": "warning", "message": "gold 缺失但权重为 0",
    }]
    return {
        "checked_at": "2026-12-14T12:00:00",
        "analysis_ready": not blocked,
        "decision_ready": decision,
        "blockers": blockers,
        "warnings": warnings,
        "status": "error" if blocked else "ok",
        "decision_status": "error" if blockers else "warning",
        "issue_count": len(issues),
        "blocking_issue_count": len(issues),
        "decision_blocker_count": len(blockers),
        "decision_warning_count": len(warnings),
        "issues": issues,
        "datasets": [],
        "definitions": {},
    }


def test_run_update_does_not_write_analysis_when_blocked(store, monkeypatch) -> None:
    from compass.services import update as upd

    config = load_config()
    monkeypatch.setattr(upd, "build_raw", lambda s, c: {"as_of": {"sw": "2026-12-11"}})
    monkeypatch.setattr(upd, "build_analysis", lambda raw, cfg: {"erp": 1.0})
    monkeypatch.setattr(upd, "assess_data_quality", lambda s, c: _quality_payload(blocked=True))
    with pytest.raises(RuntimeError, match="数据质量阻断"):
        upd.run_update(store, config, fetch=False, log=lambda message: None)
    assert store.artifacts.get("analysis") is None


def test_run_update_writes_analysis_when_ready(store, monkeypatch) -> None:
    from compass.services import update as upd

    config = load_config()
    monkeypatch.setattr(upd, "build_raw", lambda s, c: {"as_of": {"sw": "2026-12-11"}})
    monkeypatch.setattr(
        upd, "build_analysis",
        lambda raw, cfg: {"erp": 1.0, "equity_target": 0.5, "as_of": {"sw": "2026-12-11"}},
    )
    monkeypatch.setattr(upd, "assess_data_quality", lambda s, c: _quality_payload(blocked=False))
    monkeypatch.setattr(upd, "data_snapshot", lambda s: {})
    monkeypatch.setattr(upd, "erp_diagnostics", lambda s: {})
    analysis = upd.run_update(store, config, fetch=False, log=lambda message: None)
    assert analysis["erp"] == 1.0
    assert store.artifacts.get("analysis") is not None


def test_run_update_uses_analysis_ready_not_decision_ready(store, monkeypatch) -> None:
    """决策门禁失败（如 pb_median 缺失）不能误阻断 analysis 重算。"""
    from compass.services import update as upd

    config = load_config()
    monkeypatch.setattr(upd, "build_raw", lambda s, c: {"as_of": {"sw": "2026-12-11"}})
    monkeypatch.setattr(
        upd, "build_analysis",
        lambda raw, cfg: {"erp": 1.0, "equity_target": 0.5, "as_of": {"sw": "2026-12-11"}},
    )
    monkeypatch.setattr(
        upd, "assess_data_quality",
        lambda s, c: _quality_payload(blocked=False, decision_ready=False),
    )
    monkeypatch.setattr(upd, "data_snapshot", lambda s: {})
    monkeypatch.setattr(upd, "erp_diagnostics", lambda s: {})
    analysis = upd.run_update(store, config, fetch=False, log=lambda message: None)
    assert analysis["erp"] == 1.0
    saved = store.artifacts.get("analysis")
    assert saved is not None
    assert saved["data_quality"]["analysis_ready"] is True
    assert saved["data_quality"]["decision_ready"] is False
    assert saved["data_quality"]["blockers"]
