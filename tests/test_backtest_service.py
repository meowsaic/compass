from __future__ import annotations

import pandas as pd
import pytest

from compass.config import load_config
from compass.domain.types import Panels


def _fake_payload_inputs():
    """构造足量月度数据，用于验证 payload 组装与报告渲染，不触碰真实数据库。"""
    dates = pd.date_range("2011-03-31", "2012-12-31", freq="ME")
    n = len(dates)
    columns = ["简版-季度", "简版-年度", "60/40", "60/35/5(黄金可得后)", "沪深300"]
    returns = pd.DataFrame(
        {c: [0.004 + 0.0001 * (i % 5) for i in range(n)] for c in columns}, index=dates
    )
    sw = pd.DataFrame(
        {"date": list(dates) * 2, "code": ["801050"] * n + ["801120"] * n, "pe": [20.0] * (2 * n)}
    )
    cs = {
        "000300": pd.DataFrame({"date": dates, "close": [3000.0 + i for i in range(n)]}),
        "930955": pd.DataFrame({"date": dates, "close": [4000.0 + i for i in range(n)]}),
    }
    panels = Panels(
        sw=sw,
        sw_first={"801050": dates[0], "801120": dates[0]},
        cs=cs,
        cs_ret={},
        cs_first={"000300": dates[0], "930955": dates[0]},
        treasury=pd.DataFrame({"date": dates, "value": [0.03] * n}),
        ret=returns,
        all_dates=pd.DatetimeIndex(dates),
        pe_source="csindex",
    )
    weight_log = [
        {"date": dates[i].strftime("%Y-%m-%d"), "weights": {"cs:000300": 0.5, "sw:801050": 0.3, "defensive": 0.2}}
        for i in (0, 3, 6, 9)
    ]
    turnover = [(dates[i], 0.25) for i in (0, 3, 6, 9)]
    result = {
        "returns": returns,
        "weights": {"static_weights": weight_log},
        "turnover": {"static_weights": turnover},
        "signal_lag": {"1m": returns["简版-季度"] * 0.9},
        "proxy_adjusted": returns["简版-季度"] * 1.01,
        "contribution": {"cs:000300": 0.15, "cs:930955": 0.05, "_fee": -0.01, "_cost": -0.002},
        "freq": {
            label: {"returns": returns["简版-季度"], "turnover": turnover, "weights": weight_log}
            for label in ("季度", "半年度", "年度")
        },
        "input_freshness": {"pe_max_stale_days": 31, "rate_max_stale_days": 62, "rebalances": []},
        "simple_ops": {"简版-季度": (4.0, 4.0), "简版-年度": (1.0, 1.0)},
        "years": 1.75,
    }
    weekly = {"points": [{"date": "2011-04-01", "nav": 1.0}], "metrics": {"cagr": 0.05}}
    return panels, result, weekly


@pytest.fixture()
def fake_backtest(monkeypatch):
    panels, result, weekly = _fake_payload_inputs()
    from compass.engine import backtest
    from compass.engine import weekly as weekly_module

    monkeypatch.setattr(backtest, "build_panels", lambda store, config: panels)
    monkeypatch.setattr(backtest, "run_backtest", lambda config, panels: result)
    monkeypatch.setattr(weekly_module, "build_weekly_curve", lambda *args, **kwargs: weekly)
    return result


def test_build_backtest_payload_computes_without_persisting(store, fake_backtest) -> None:
    from compass.engine.backtest import BacktestRun, build_backtest_payload

    run = build_backtest_payload(store, load_config())

    assert isinstance(run, BacktestRun)
    assert run.payload["weekly"]["points"]
    assert run.payload["returns"]
    assert run.result is fake_backtest
    assert run.stats["choice"] == "static_weights"
    assert store.artifacts.get("backtest") is None


def test_build_backtest_payload_none_loads_default_config(store, fake_backtest, monkeypatch) -> None:
    import compass.config as config_module
    from compass.config import load_config, policy_fingerprint
    from compass.engine.backtest import BacktestRun, build_backtest_payload

    calls: list[bool] = []
    real_load = config_module.load_config

    def counting_load(*args, **kwargs):
        calls.append(True)
        return real_load(*args, **kwargs)

    monkeypatch.setattr(config_module, "load_config", counting_load)
    run = build_backtest_payload(store, None)

    assert isinstance(run, BacktestRun)
    assert calls == [True]
    assert run.payload["config_hash"] == policy_fingerprint(load_config().raw)
    assert store.artifacts.get("backtest") is None


def test_publish_backtest_persists_artifact_and_writes_html(store, fake_backtest, tmp_path, monkeypatch) -> None:
    from compass.render import backtest_report
    from compass.services.backtest import publish_backtest

    target = tmp_path / "回测报告.html"
    monkeypatch.setattr(backtest_report, "OUTPUT_HTML", target)

    payload = publish_backtest(store, load_config())

    stored = store.artifacts.get("backtest")
    assert stored is not None
    assert target.exists() and target.stat().st_size > 0
    assert payload["end"] == stored["end"]
    assert payload["data_as_of"] == stored["data_as_of"]
    assert payload["weekly"] == stored["weekly"]
    assert len(payload["returns"]) == len(stored["returns"])
