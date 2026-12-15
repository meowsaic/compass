"""持仓用例：数据库账本 + 交易校验 + 视图。"""
from __future__ import annotations

from typing import Any

from compass.config import Config
from compass.domain import ledger
from compass.domain.serialization import now_str
from compass.domain.types import Transaction
from compass.storage import db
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

    def view(self, analysis: dict | None) -> dict[str, Any]:
        return ledger.build_view(analysis, self.config.raw, self.load(), self.quotes())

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
        with db.transaction(self.store.path) as conn:
            pf = ledger.portfolio_from_rows(
                [tx.to_dict() for tx in self.store.portfolio.transactions(conn=conn)],
                self.store.portfolio.cash(conn=conn),
            )
            tx = ledger.add_transaction(
                pf, self.config.raw, side=side, code=code, shares=shares, price=price,
                fee=fee, date=date, name=name, market=market, bucket=bucket, note=note,
            )
            self.store.portfolio.add(Transaction(**tx, created_at=now_str()), conn=conn)
        return tx

    def remove(self, ref: str) -> dict[str, Any]:
        with db.transaction(self.store.path) as conn:
            pf = ledger.portfolio_from_rows(
                [tx.to_dict() for tx in self.store.portfolio.transactions(conn=conn)],
                self.store.portfolio.cash(conn=conn),
            )
            removed = ledger.remove_transaction(pf, ref, self.config.raw)
            if self.store.portfolio.delete_by_id(conn, removed["id"]) != 1:
                raise ledger.PortfolioError(f"交易记录已被其他操作修改：{ref}")
        return removed

    def set_cash(self, amount: float) -> float:
        with db.transaction(self.store.path) as conn:
            value = ledger.set_cash(
                {"cash": self.store.portfolio.cash(conn=conn)}, amount
            )
            self.store.portfolio.set_cash(value, conn=conn)
        return value

    def refresh_quotes(self) -> int:
        from compass.sources.quotes import refresh_portfolio_quotes

        return refresh_portfolio_quotes(self.store, self.config)
