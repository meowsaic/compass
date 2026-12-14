from __future__ import annotations

import pytest

from compass.domain import ledger


def test_normalize_code() -> None:
    assert ledger.normalize_code("510300") == ("sh", "510300")
    assert ledger.normalize_code("sz159919") == ("sz", "159919")
    with pytest.raises(ledger.PortfolioError):
        ledger.normalize_code("abc")


def test_buy_sell_and_position() -> None:
    pf = ledger.empty_portfolio()
    ledger.add_transaction(pf, {"instruments": []}, side="buy", code="510300", shares=1000, price=4.0, fee=5)
    ledger.add_transaction(pf, {"instruments": []}, side="sell", code="510300", shares=400, price=4.5, fee=2)
    pos = ledger.position_map(pf)["sh510300"]
    assert pos["shares"] == pytest.approx(600)
    assert pos["cost"] == pytest.approx(1000 * 4 + 5 - 400 * ((1000 * 4 + 5) / 1000))
    assert pos["realized"] > 0


def test_sell_more_than_held_rejected() -> None:
    pf = ledger.empty_portfolio()
    ledger.add_transaction(pf, {"instruments": []}, side="buy", code="510300", shares=100, price=4.0)
    with pytest.raises(ledger.PortfolioError):
        ledger.add_transaction(pf, {"instruments": []}, side="sell", code="510300", shares=200, price=4.1)


def test_cash() -> None:
    pf = ledger.empty_portfolio()
    assert ledger.set_cash(pf, 1000) == 1000
    with pytest.raises(ledger.PortfolioError):
        ledger.set_cash(pf, -1)
