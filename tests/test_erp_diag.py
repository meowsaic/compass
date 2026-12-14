from __future__ import annotations

import pandas as pd

from compass.services.erp_diag import monthly_erp_frame, recent_diagnostics


def _frames(*, price: list[float], earnings: list[float], rate: float = 2.0) -> tuple[pd.DataFrame, pd.DataFrame]:
    dates = pd.date_range("2020-01-31", periods=len(price), freq="ME")
    price_s = pd.Series(price, index=dates)
    earnings_s = pd.Series(earnings, index=dates)
    cs = pd.DataFrame(
        {"date": dates, "close": price_s.to_numpy(), "pe": (price_s / earnings_s).to_numpy()}
    )
    treasury = pd.DataFrame({"date": dates, "cn10y": rate})
    return cs, treasury


def test_price_driven_rise_is_not_confirmed() -> None:
    """价格下跌、盈利不变：ERP 上升来自价格，盈利端未确认。"""
    price = [100.0] * 37 + [95.0, 90.0, 85.0]
    earnings = [10.0] * 40
    cs, treasury = _frames(price=price, earnings=earnings)
    frame = monthly_erp_frame(cs, treasury)
    diag = recent_diagnostics(frame)
    assert diag["price_driven"] is True
    assert diag["earnings_support"] is False
    assert diag["confirmed"] is False
    assert diag["price_contrib"] > 1
    assert abs(diag["earnings_contrib"]) < 1e-6
    assert "盈利端尚未确认" in diag["note"]


def test_earnings_driven_rise_is_confirmed() -> None:
    """价格不变、盈利上升：ERP 上升有盈利支撑，不触发盲区提示。"""
    price = [100.0] * 40
    earnings = [10.0] * 37 + [10.5, 11.0, 11.5]
    cs, treasury = _frames(price=price, earnings=earnings)
    frame = monthly_erp_frame(cs, treasury)
    diag = recent_diagnostics(frame)
    assert diag["price_driven"] is False
    assert diag["earnings_support"] is True
    assert diag["confirmed"] is True


def test_rate_move_is_separated_from_price_and_earnings() -> None:
    """利率下行同样推高 ERP，不能被误判为价格驱动。"""
    price = [100.0] * 40
    earnings = [10.0] * 40
    cs, treasury = _frames(price=price, earnings=earnings, rate=2.0)
    treasury.loc[treasury.index[-3:], "cn10y"] = 1.5
    frame = monthly_erp_frame(cs, treasury)
    diag = recent_diagnostics(frame)
    assert abs(diag["price_contrib"]) < 1e-6
    assert abs(diag["earnings_contrib"]) < 1e-6
    assert diag["rate_contrib"] > 0.4
    assert diag["price_driven"] is False
    assert diag["confirmed"] is True


def test_insufficient_history_returns_empty() -> None:
    cs, treasury = _frames(price=[100.0] * 5, earnings=[10.0] * 5)
    frame = monthly_erp_frame(cs, treasury)
    assert recent_diagnostics(frame) == {}
