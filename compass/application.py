"""应用组合根：CLI、Web 与后台任务共享同一组服务。"""
from __future__ import annotations

from functools import cached_property
from pathlib import Path

from compass.config import Config, load_config
from compass.paths import DB
from compass.storage.repositories import Store


class AppContext:
    """本地单用户应用的共享上下文；不包含任何 Web 框架依赖。"""

    def __init__(self, store: Store, config: Config) -> None:
        self.store = store
        self.config = config

    @classmethod
    def open(
        cls,
        db_path: Path | str | None = None,
        config_path: Path | str | None = None,
        *,
        initialize: bool = True,
    ) -> AppContext:
        store = Store(db_path or DB)
        if initialize:
            store.init()
        return cls(store, load_config(Path(config_path) if config_path else None))

    @cached_property
    def queries(self):
        from compass.services.queries import Queries

        return Queries(self.store, self.config)

    @property
    def portfolio(self):
        return self.queries.portfolio

    def close(self) -> None:
        self.store.close()
