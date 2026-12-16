from __future__ import annotations

import pandas as pd
import pytest

from compass.services.flows import _split_mask
from compass.sources.margin import _normalize as normalize_margin
from compass.sources.national_team import _clean_code, _normalize_shares, classify_holder


def test_margin_normalize() -> None:
    raw = pd.DataFrame(
        {
            "STATISTICS_DATE": ["2024-01-02", "2024-01-03"],
            "MARGIN_BALANCE": [100.0, 101.0],
            "BALANCE_RATIO": [2.0, 2.1],
            "TRADE_AMT_RATIO": [9.0, 9.1],
        }
    )
    out = normalize_margin(raw)
    assert list(out["date"].dt.strftime("%Y-%m-%d")) == ["2024-01-02", "2024-01-03"]
    assert out["margin_balance"].tolist() == [100.0, 101.0]


def test_national_team_refresh_logs_success_and_failure(store, monkeypatch) -> None:
    from compass.config import load_config
    from compass.sources import national_team

    monkeypatch.setattr(national_team, "fetch_prices", lambda *a, **k: (3, []))
    monkeypatch.setattr(national_team, "fetch_shares", lambda *a, **k: (5, []))

    def broken(*a, **k):
        raise RuntimeError("boom")

    monkeypatch.setattr(national_team, "fetch_holders", broken)
    out = national_team.refresh(store, load_config())
    assert set(out["failed"]) == {"holders"}
    logs = {}
    for row in store.market.fetch_log():
        logs.setdefault(row["dataset"], row)
    assert logs["nt_prices"]["status"] == "ok"
    assert logs["nt_holders"]["status"] == "failed"
    assert store.market.latest_fetch_status()["nt_holders"]["status"] == "failed"

    # 下一次成功后必须覆盖历史失败，否则质量清单会永久报警。
    monkeypatch.setattr(national_team, "fetch_holders", lambda *a, **k: (7, []))
    out = national_team.refresh(store, load_config())
    assert not out["failed"]
    assert store.market.latest_fetch_status()["nt_holders"]["status"] == "ok"


def test_national_team_local_failure_is_logged(store, monkeypatch) -> None:
    from compass.config import load_config
    from compass.sources import national_team

    monkeypatch.setattr(national_team, "fetch_prices", lambda *a, **k: (3, ["510300"]))
    monkeypatch.setattr(national_team, "fetch_shares", lambda *a, **k: (5, []))
    monkeypatch.setattr(national_team, "fetch_holders", lambda *a, **k: (0, []))
    out = national_team.refresh(store, load_config())
    assert "prices" in out["failed"]
    assert store.market.latest_fetch_status()["nt_prices"]["status"] == "failed"


def test_national_team_helpers() -> None:
    assert classify_holder("中央汇金投资有限责任公司") == "汇金投资"
    assert classify_holder("中央汇金资产管理有限责任公司") == "汇金资管"
    assert classify_holder("华泰柏瑞沪深300ETF联接基金") == ""
    df = pd.DataFrame(
        {
            "date": ["2024-01-02"],
            "code": ["SH510300"],
            "market": ["sh"],
            "name": ["沪深300ETF"],
            "shares": [1.0e8],
        }
    )
    out = _normalize_shares(df)
    assert out["code"].tolist() == ["510300"]
    assert _clean_code(pd.Series(["510300.SH"])).tolist() == ["510300"]


def test_share_history_backfill_requires_explicit_force(store, monkeypatch) -> None:
    """新增配置代码：日常增量不自动重放历史，显式 force 才从配置起点回补。"""
    from compass.config import load_config
    from compass.sources import national_team

    config = load_config()
    config.flows["national_team"]["etfs"] = [
        {"code": "510300", "market": "sh", "name": "老代码", "group": "沪深300", "kind": "broad"},
        {"code": "999999", "market": "sh", "name": "新增代码", "group": "沪深300", "kind": "broad"},
    ]
    dates = ["2026-12-08", "2026-12-09", "2026-12-10"]
    store.market.upsert_series(
        "nt_prices", "510300", pd.DataFrame({"date": dates, "close": [4.0] * 3}), ["close"]
    )
    # 老代码自身无缺口：日常增量不重放历史；单只标的缺口由独立用例覆盖。
    store.market.upsert_series(
        "nt_shares", "510300", pd.DataFrame({"date": dates, "shares": [1e8] * 3}), ["shares"]
    )
    seen: list[pd.Timestamp] = []

    def fake_sse(day: pd.Timestamp, codes: set[str]) -> pd.DataFrame:
        seen.append(pd.Timestamp(day))
        if pd.Timestamp(day) == pd.Timestamp(dates[0]):
            return pd.DataFrame([{
                "date": pd.Timestamp(day), "code": "999999", "market": "sh",
                "name": "新增代码", "shares": 2e8,
            }])
        return pd.DataFrame(columns=national_team.SHARE_COLUMNS)

    monkeypatch.setattr(national_team, "_sse_shares", fake_sse)
    monkeypatch.setattr(
        national_team, "_szse_shares",
        lambda *a, **k: pd.DataFrame(columns=national_team.SHARE_COLUMNS),
    )
    # 日常增量：库内已有成员已到最新，不因“新代码缺数据”自动重放数百个交易日。
    total, failed = national_team.fetch_shares(store, config)
    assert not failed
    assert total == 0 and seen == []
    # 显式回补：从配置起点重放，新增代码拿到完整历史。
    total, failed = national_team.fetch_shares(store, config, force=True)
    assert not failed
    assert pd.Timestamp(dates[0]) in seen
    assert total > 0
    cached = store.market.load_series("nt_shares")
    assert "999999" in set(cached["ref"].astype(str))


def test_split_mask() -> None:
    shares = [100.0, 100.5, 50.2, 50.4]
    close = [1.6, 1.6, 1.6, 3.2]
    mask = _split_mask(pd.Series(shares).to_numpy(), pd.Series(close).to_numpy())
    assert mask.tolist() == [False, False, True, True]


def test_split_mask_ignores_real_subscription() -> None:
    mask = _split_mask(
        pd.Series([100.0, 145.0, 146.0]).to_numpy(),
        pd.Series([2.9, 2.9, 2.88]).to_numpy(),
    )
    assert not mask.any()


def test_legulegu_all_a_pb_retries_transient_csrf_failure(monkeypatch) -> None:
    """乐咕页面偶发缺 _csrf：短退避重试后应恢复，而不是直接丢弃 pb_median。"""
    import sys
    import types

    from compass.sources import legulegu

    calls = {"n": 0}

    def fake_pb():
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("DataParsingError: legulegu 页面中未找到 _csrf 令牌")
        return pd.DataFrame({
            "date": ["2026-11-30", "2026-12-16"],
            "middlePB": [2.32, 2.30],
            "equalWeightAveragePB": [3.44, 3.37],
        })

    monkeypatch.setitem(sys.modules, "akshare", types.SimpleNamespace(stock_a_all_pb=fake_pb))
    monkeypatch.setattr(legulegu, "LG_PB_PAUSE", 0.0)
    out = legulegu._all_a_pb()
    assert calls["n"] == 2
    assert out["pb_median"].tolist() == [2.32, 2.30]
    assert out["pb_ew"].tolist() == [3.44, 3.37]


def test_gold_falls_back_to_sina_au0_when_sge_tls_fails(monkeypatch) -> None:
    """上金所 TLS 不可用时降级新浪沪金主力连续 AU0，仍返回 close 序列。"""
    import sys
    import types

    from compass.sources import long_history

    def sge_boom():
        raise RuntimeError("SSLError: UNEXPECTED_EOF_WHILE_READING")

    def au0(symbol="AU0"):
        assert symbol == "AU0"
        return pd.DataFrame({
            "日期": ["2026-12-15", "2026-12-16"],
            "收盘价": [798.66, 796.96],
        })

    monkeypatch.setitem(
        sys.modules, "akshare", types.SimpleNamespace(spot_hist_sge=sge_boom, futures_main_sina=au0)
    )
    out = long_history._gold()
    assert out["date"].dt.strftime("%Y-%m-%d").tolist() == ["2026-12-15", "2026-12-16"]
    assert out["close"].tolist() == [798.66, 796.96]


def test_gold_raises_when_all_sources_fail(monkeypatch) -> None:
    import sys
    import types

    from compass.sources import long_history

    def boom(*args, **kwargs):
        raise RuntimeError("network down")

    monkeypatch.setitem(
        sys.modules, "akshare", types.SimpleNamespace(spot_hist_sge=boom, futures_main_sina=boom)
    )
    with pytest.raises(RuntimeError, match="可用来源均失败"):
        long_history._gold()


def test_erp_invalid_inputs() -> None:
    from compass.domain.allocation import erp_value

    with pytest.raises(ValueError):
        erp_value(None, 2.0)


def test_tls_certificate_verification_is_on_by_default() -> None:
    from compass.sources import http as http_mod

    http_mod.configure_tls_policy({})
    assert http_mod.tls_verify("https://fundf10.eastmoney.com/zcpz_000001.html") is True


def test_tls_insecure_hosts_requires_explicit_config_and_warns(tmp_path, caplog) -> None:
    """例外必须来自配置，并且每次关闭校验都要留下警告，不能静默降级。"""
    import json
    import logging

    from compass.config import load_config, save_config
    from compass.paths import CONFIG
    from compass.sources import http as http_mod

    raw = json.loads(CONFIG.read_text(encoding="utf-8"))
    raw["sources"] = {"tls": {"insecure_hosts": ["fundf10.eastmoney.com"]}}
    path = tmp_path / "config.json"
    save_config(raw, path)
    try:
        load_config(path)
        with caplog.at_level(logging.WARNING, logger="compass.sources.http"):
            assert http_mod.tls_verify("https://fundf10.eastmoney.com/zcpz_000001.html") is False
        assert "fundf10.eastmoney.com" in caplog.text
        # 未列入豁免的主机仍然校验证书。
        assert http_mod.tls_verify("https://www.csindex.com.cn/") is True
    finally:
        http_mod.configure_tls_policy({})


def _fake_session(seen: list, text: str):
    """记录 verify 参数的假 Session；响应带可解析的最小 HTML。"""

    class Response:
        status_code = 200
        apparent_encoding = "utf-8"
        encoding = "utf-8"

    Response.text = text

    class Session:
        def get(self, url, **kwargs):
            seen.append(kwargs.get("verify"))
            return Response()

    return Session()


def test_http_get_always_uses_tls_verify(monkeypatch) -> None:
    from compass.sources import http as http_mod

    http_mod.configure_tls_policy({})
    seen: list = []

    class Response:
        status_code = 200

    def fake_get(self, url, **kwargs):
        seen.append(kwargs.get("verify"))
        return Response()

    monkeypatch.setattr(http_mod.requests.Session, "get", fake_get)
    response = http_mod.http_get("https://fundf10.eastmoney.com/zcpz_000001.html", retries=1)
    assert response.status_code == 200
    assert seen == [True]


def test_http_get_ssl_error_warns_and_fails_without_insecure_retry(monkeypatch, caplog) -> None:
    """证书失败只能告警并最终失败，绝不能自动改用 verify=False 重试。"""
    import logging

    from compass.sources import http as http_mod

    http_mod.configure_tls_policy({})
    seen: list = []

    def ssl_error(*args, **kwargs):
        seen.append(kwargs.get("verify"))
        raise http_mod.requests.exceptions.SSLError("certificate verify failed")

    monkeypatch.setattr(http_mod.requests.Session, "get", ssl_error)
    monkeypatch.setattr(http_mod.requests, "get", ssl_error)
    with caplog.at_level(logging.WARNING, logger="compass.sources.http"):
        with pytest.raises(RuntimeError):
            http_mod.http_get("https://fundf10.eastmoney.com/zcpz_000001.html", retries=1)
    assert seen == [True, True]
    assert "TLS 证书校验失败" in caplog.text


def test_fund_position_direct_request_verifies_certificate(monkeypatch) -> None:
    from compass.sources import fund_position

    seen: list = []
    html = (
        "<table><tr><th>报告期</th></tr>"
        "<tr><td>2026-09-30</td><td>80</td><td>10</td><td>9</td><td>30.5</td></tr></table>"
    )
    monkeypatch.setattr(fund_position, "_session", lambda: _fake_session(seen, html))
    monkeypatch.setattr(fund_position, "_throttle", lambda rate: None)
    frame = fund_position._fetch_one("000001", 1, rate=5)
    assert seen == [True]
    assert frame["stock_pct"].iloc[-1] == pytest.approx(80.0)


def test_fund_nav_direct_request_verifies_certificate(monkeypatch) -> None:
    from compass.sources import fund_nav

    seen: list = []
    html = "<table><tr><td>2026-09-30</td><td>a</td><td>b</td><td>c</td><td>39.38</td></tr></table>"
    monkeypatch.setattr(fund_nav, "_session", lambda: _fake_session(seen, html))
    monkeypatch.setattr(fund_nav, "_throttle", lambda rate: None)
    frame = fund_nav.fetch_scale("000001", rate=2.5)
    assert seen == [True]
    assert frame["nav_yi"].iloc[-1] == pytest.approx(39.38)


def test_fund_industry_direct_request_verifies_certificate(monkeypatch) -> None:
    from compass.sources import fund_industry

    seen: list = []
    rows = "".join(
        f"<tr><td>{i}</td><td>60000{i}</td><td>股票{i}</td><td>1.5%</td><td>1</td><td>1</td><td>1</td></tr>"
        for i in range(11)
    )
    html = f"<h4>2026-06-30</h4><table>{rows}</table>"
    monkeypatch.setattr(fund_industry, "_session", lambda: _fake_session(seen, html))
    monkeypatch.setattr(fund_industry, "_throttle", lambda rate: None)
    sections = fund_industry._fetch_sections("000001", 2026, 6, 2.5)
    assert seen == [True]
    assert sections and sections[0]["scope"] == "full"


def test_http_get_retries_after_403_and_recovers(monkeypatch) -> None:
    """中证短时 403（限流）必须退避重试后恢复，而不是直接让整批失败。"""
    from compass.sources import http as http_mod

    http_mod.configure_tls_policy({})
    statuses = [403, 200]
    calls: list[int] = []

    class Response:
        def __init__(self, status_code: int) -> None:
            self.status_code = status_code

    def fake_get(self, url, **kwargs):
        calls.append(1)
        return Response(statuses.pop(0))

    monkeypatch.setattr(http_mod.requests.Session, "get", fake_get)
    monkeypatch.setattr(http_mod.time, "sleep", lambda _seconds: None)
    response = http_mod.http_get("https://www.csindex.com.cn/csindex-home/perf/index-perf", retries=3)
    assert response.status_code == 200
    assert len(calls) == 2


def test_kline_normalize_and_parse_sources() -> None:
    from compass.sources import kline

    assert kline.normalize_symbol("513500") == "sh513500"
    assert kline.normalize_symbol("159985") == "sz159985"
    assert kline.normalize_symbol("430047") == "bj430047"
    payload = {
        "data": {
            "sh513500": {
                "day": [["2026-12-14", "2.50", "2.54", "2.55", "2.49", "1000", "253"]]
            }
        }
    }
    frame = kline.parse_tencent(payload, "sh513500")
    assert len(frame) == 1
    assert float(frame["close"].iloc[0]) == pytest.approx(2.54)
    text = (
        'var x=([{"day":"2026-12-14","open":"2.5","high":"2.55","low":"2.49",'
        '"close":"2.54","volume":"1000"}]);'
    )
    sina = kline.parse_sina(text)
    assert len(sina) == 1
    assert float(sina["close"].iloc[0]) == pytest.approx(2.54)


def test_refresh_etf_real_only_extends_sina_price_refs(store, monkeypatch) -> None:
    from compass.sources import long_history as lh

    store.market.upsert_series(
        "etf_real", "513500_标普500ETF博时_sina",
        pd.DataFrame({"date": ["2026-12-03"], "close": [2.589]}), ["close"],
    )
    store.market.upsert_series(
        "etf_real", "513500_标普500ETF博时_nav",
        pd.DataFrame({"date": ["2026-12-03"], "close": [2.600]}), ["close"],
    )
    calls: list[tuple[str, str]] = []

    def fake_fetch(code, start=None, **kwargs):
        calls.append((code, str(start)))
        return pd.DataFrame(
            {
                "date": pd.to_datetime(["2026-12-03", "2026-12-04"]),
                "open": [2.58, 2.59],
                "close": [2.589, 2.60],
                "high": [2.6, 2.61],
                "low": [2.57, 2.58],
                "volume": [1.0, 2.0],
                "amount": [1.0, 2.0],
            }
        )

    monkeypatch.setattr(lh, "fetch_kline_daily", fake_fetch)
    out = lh.refresh_etf_real(store)
    assert out["counts"]["refs"] == 1
    assert out["counts"]["updated"] == 1
    assert calls == [("513500", "2026-12-04")]
    price = store.market.load_frame("etf_real", ref="513500_标普500ETF博时_sina")
    assert pd.Timestamp("2026-12-04") in price.index
    nav = store.market.load_frame("etf_real", ref="513500_标普500ETF博时_nav")
    assert pd.Timestamp("2026-12-04") not in nav.index
