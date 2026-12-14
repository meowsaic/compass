from __future__ import annotations


def test_confirmed_skipped_refs_requires_two_strikes(store) -> None:
    store.market.log_fetch("fund_positions", "000001", "skipped", "no-data")
    assert "000001" not in store.market.confirmed_skipped_refs("fund_positions", "no-data", 2)
    store.market.log_fetch("fund_positions", "000001", "skipped", "no-data")
    assert "000001" in store.market.confirmed_skipped_refs("fund_positions", "no-data", 2)
