"""数据维护与决策/回测日志读取服务：Web/CLI 通过这里访问存储层公共能力。"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from compass.storage import repositories as repository
from compass.storage.repositories import Store


def data_stamp(path: Path | str | None = None) -> tuple[int, int, int, int]:
    return repository.data_stamp(path)


def database_version(path: Path | str | None = None) -> int:
    return repository.database_version(path)


def init_database(path: Path | str | None = None, *, repair: bool = False) -> Path | None:
    return repository.init_db(path, repair=repair)


def vacuum_database(path: Path | str | None = None) -> dict[str, int]:
    return repository.vacuum(path)


def verify_database(
    path: Path | str | None = None,
    *,
    quick: bool = False,
    immutable: bool = True,
) -> dict:
    return repository.verify_database(path, quick=quick, immutable=immutable)


def rebuild_series_meta(path: Path | str | None = None) -> dict:
    return repository.rebuild_series_meta(path)


def open_store(
    path: Path | str | None = None,
    *,
    initialize: bool = False,
    keep_runs: int | None = None,
    readonly: bool = False,
    concurrent_reads: bool = False,
) -> Store:
    """按 CLI/Web 约定打开 Store：写命令可初始化，只读命令绝不建库或写库头。"""
    if initialize:
        store = Store(path)
        store.init()
        return store
    return Store(path, readonly=readonly, concurrent_reads=concurrent_reads)


class DataService:
    """抓取日志、维护动作与决策/回测日志的统一入口。"""

    def __init__(self, store: Store) -> None:
        self.store = store

    # 决策日志
    def decision_latest(self) -> dict[str, Any] | None:
        return self.store.decisions.latest()

    def decision_run(self, run_id: int) -> dict[str, Any] | None:
        return self.store.decisions.get_run(run_id)

    def decision_history(self, limit: int = 12) -> list[dict[str, Any]]:
        return self.store.decisions.history(limit)

    # 回测日志
    def backtest_latest(self) -> dict[str, Any] | None:
        return self.store.backtests.latest()

    def backtest_history(self, limit: int = 10) -> list[dict[str, Any]]:
        return self.store.backtests.history(limit)

    # 抓取日志与数据集
    def fetch_log(self, limit: int = 200) -> list[dict[str, Any]]:
        return self.store.market.fetch_log(limit)

    def prune_fetch_log(
        self,
        keep: int,
        *,
        dataset: str | None = None,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        return self.store.market.prune_fetch_log(keep, dataset=dataset, dry_run=dry_run)

    def list_datasets(self):
        return self.store.market.list_datasets()

    def latest_dates(self, dataset: str) -> dict[str, str]:
        return self.store.market.latest_dates(dataset)

    # 维护动作
    def verify(self, *, quick: bool = False, immutable: bool = True) -> dict:
        return self.store.verify_database(quick=quick, immutable=immutable)

    def vacuum(self) -> dict[str, int]:
        return self.store.vacuum()

    def rebuild_series_meta(self) -> dict:
        return self.store.rebuild_series_meta()

    def backup(self, dest: Path | None = None) -> Path:
        return self.store.backup_to(dest)

    def export_csv(self, out_dir: Path | None = None, dataset: str | None = None) -> list[Path]:
        return self.store.export_csv(out_dir, dataset)
