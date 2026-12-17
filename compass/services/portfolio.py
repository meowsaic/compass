"""持仓用例：数据库账本 + 交易校验 + 外部资金流记录。"""
from __future__ import annotations

from typing import Any

from compass.config import Config
from compass.domain import ledger
from compass.domain.types import Transaction
from compass.storage.repositories import Store


class PortfolioService:
    def __init__(self, store: Store, config: Config) -> None:
        self.store = store
        self.config = config

    def load(self) -> dict[str, Any]:
        rows = [tx.to_dict() for tx in self.store.portfolio.transactions()]
        return ledger.portfolio_from_rows(rows, self.store.portfolio.cash())

    def quotes(self) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for key, q in self.store.portfolio.quotes().items():
            d = q.to_dict()
            d["time"] = d.pop("updated_at", "")
            d["change"] = (q.price - q.pre_close) if q.price is not None and q.pre_close is not None else None
            out[key] = d
        return out

    def transactions(self) -> list[Transaction]:
        return self.store.portfolio.transactions()

    def has_account(self) -> bool:
        return self.store.portfolio.has_account()

    def add(
        self,
        *,
        side: str,
        code: Any,
        shares: float,
        price: float,
        fee: float = 0.0,
        date: str | None = None,
        name: str = "",
        market: Any = None,
        bucket: str = "",
        note: str = "",
    ) -> dict[str, Any]:
        return self.store.portfolio.add_transaction(
            self.config.raw,
            side=side, code=code, shares=shares, price=price, fee=fee,
            date=date, name=name, market=market, bucket=bucket, note=note,
        )

    def remove(self, ref: str) -> dict[str, Any]:
        return self.store.portfolio.remove_transaction(ref, self.config.raw)

    def set_cash(self, amount: float) -> float:
        return self.store.portfolio.set_cash(amount)

    def flows(self) -> list[dict[str, Any]]:
        return self.store.portfolio.flows()

    def add_flow(self, date: str, amount: float, note: str = "") -> dict[str, Any]:
        return self.store.portfolio.add_flow(date, amount, note)

    def delete_flow(self, flow_id: int) -> bool:
        return self.store.portfolio.delete_flow(flow_id)

    def refresh_quotes(self) -> int:
        from compass.sources.quotes import refresh_portfolio_quotes

        return refresh_portfolio_quotes(self.store)
