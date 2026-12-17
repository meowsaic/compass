from __future__ import annotations

import sqlite3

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


def _service(store):
    from compass.config import load_config
    from compass.services.portfolio import PortfolioService

    return PortfolioService(store, load_config())


def _trigger(store, sql: str) -> None:
    from compass.storage import db

    conn = db.connect(store.path)
    try:
        conn.execute(sql)
        conn.commit()
    finally:
        conn.close()


def test_portfolio_add_validation_failure_leaves_no_row(store) -> None:
    svc = _service(store)
    with pytest.raises(ledger.PortfolioError):
        svc.add(side="sell", code="510300", shares=100, price=4.0)
    assert store.portfolio.transactions() == []


def test_portfolio_add_rolls_back_when_insert_fails(store) -> None:
    svc = _service(store)
    _trigger(
        store,
        "CREATE TRIGGER fail_tx_insert BEFORE INSERT ON transactions "
        "BEGIN SELECT RAISE(ABORT, 'boom'); END",
    )
    with pytest.raises(sqlite3.IntegrityError):
        svc.add(side="buy", code="510300", shares=100, price=4.0)
    assert store.portfolio.transactions() == []


def test_portfolio_remove_rolls_back_when_delete_fails(store) -> None:
    svc = _service(store)
    tx = svc.add(side="buy", code="510300", shares=100, price=4.0)
    _trigger(
        store,
        "CREATE TRIGGER fail_tx_delete BEFORE DELETE ON transactions "
        "BEGIN SELECT RAISE(ABORT, 'boom'); END",
    )
    with pytest.raises(sqlite3.IntegrityError):
        svc.remove(tx["id"])
    assert [row.id for row in store.portfolio.transactions()] == [tx["id"]]


def test_portfolio_remove_reports_concurrent_delete_and_keeps_row(store) -> None:
    svc = _service(store)
    tx = svc.add(side="buy", code="510300", shares=100, price=4.0)
    _trigger(
        store,
        "CREATE TRIGGER ignore_tx_delete BEFORE DELETE ON transactions "
        "BEGIN SELECT RAISE(IGNORE); END",
    )
    with pytest.raises(ledger.PortfolioError, match="已被其他操作修改"):
        svc.remove(tx["id"])
    assert [row.id for row in store.portfolio.transactions()] == [tx["id"]]


def test_portfolio_set_cash_rolls_back_when_write_fails(store) -> None:
    svc = _service(store)
    assert svc.set_cash(500.0) == 500.0
    _trigger(
        store,
        "CREATE TRIGGER fail_cash_update BEFORE UPDATE ON account "
        "BEGIN SELECT RAISE(ABORT, 'boom'); END",
    )
    with pytest.raises(sqlite3.IntegrityError):
        svc.set_cash(1000.0)
    assert store.portfolio.cash() == pytest.approx(500.0)
