from __future__ import annotations

import pandas as pd
import pytest

from compass.domain.metrics import metrics
from compass.engine.weekly import execution_schedule, run_weekly_weights


def _dates(*items: str) -> pd.DatetimeIndex:
    return pd.DatetimeIndex([pd.Timestamp(x) for x in items])


def test_execution_schedule_maps_signal_to_next_weekly_close():
    dates = _dates("2011-04-01", "2011-04-08", "2011-06-24", "2011-07-01")
    log = [
        {"date": "2011-03-31", "weights": {"cs:000300": 1.0}},
        {"date": "2011-06-30", "weights": {"defensive": 1.0}},
    ]
    schedule = execution_schedule(log, dates, "2011-03-31")
    assert [x["date"].strftime("%Y-%m-%d") for x in schedule] == ["2011-04-01", "2011-07-01"]
    assert schedule[0]["signal"] == pd.Timestamp("2011-03-31")


def test_weekly_weights_start_after_execution_and_charge_turnover_once():
    dates = _dates("2011-04-01", "2011-04-08", "2011-04-15")
    ret = pd.DataFrame({"cs:000300": [0.0, 0.01, 0.02]}, index=dates)
    schedule = [{"date": pd.Timestamp("2011-04-01"), "weights": {"cs:000300": 1.0}}]
    out, turnover = run_weekly_weights(schedule, ret, dates, fee=False, cost_rate=0.001)
    assert list(out.index) == [pd.Timestamp("2011-04-08"), pd.Timestamp("2011-04-15")]
    assert out.iloc[0] == pytest.approx(0.01 - 0.002)
    assert out.iloc[1] == pytest.approx(0.02)
    assert turnover[0][1] == pytest.approx(2.0)


def test_weekly_weights_refuse_missing_holding_return():
    dates = _dates("2011-04-01", "2011-04-08")
    ret = pd.DataFrame({"cs:000300": [0.0, 0.01]}, index=dates)
    schedule = [{"date": pd.Timestamp("2011-04-01"), "weights": {"sw:801050": 1.0}}]
    with pytest.raises(ValueError, match="缺少实际持仓资产"):
        run_weekly_weights(schedule, ret, dates, fee=False)


def test_weekly_weights_are_compounded_weekly_returns():
    ret = pd.Series([0.01] * 52)
    m = metrics(ret, periods_per_year=52)
    assert m["cagr"] == pytest.approx(1.01 ** 52 - 1)
    assert m["vol"] == 0
    assert m["months"] == 52
