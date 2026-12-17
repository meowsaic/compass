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
        """打开共享上下文；读路径只读，写路径仍由 db.transaction 打开短生命周期写连接。"""
        config = load_config(Path(config_path) if config_path else None)
        store = Store(
            db_path or DB,
            readonly=True,
            concurrent_reads=True,
            keep_runs=config.artifact_runs_keep,
        )
        if initialize:
            store.init()
        return cls(store, config)

    @cached_property
    def queries(self):
        from compass.services.queries import Queries

        return Queries(self.store, self.config)

    @cached_property
    def data(self):
        from compass.services.data_service import DataService

        return DataService(self.store)

    @property
    def db_path(self) -> Path:
        return self.store.path

    @property
    def portfolio(self):
        return self.queries.portfolio

    def close(self) -> None:
        self.store.close()
