"""数据维护与产物读取服务：Web/CLI 通过这里访问存储层公共能力。"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from compass.storage import repositories as repository
from compass.storage.repositories import Store


def data_stamp(path: Path | str | None = None) -> tuple[int, int, int, int]:
    return repository.data_stamp(path)


def database_version(path: Path | str) -> int:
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
        store = Store(path, keep_runs=keep_runs) if keep_runs is not None else Store(path)
        store.init()
        return store
    return Store(path, readonly=readonly, concurrent_reads=concurrent_reads)


class DataService:
    """产物、抓取日志与维护动作的统一入口，避免适配层直接碰存储细节。"""

    def __init__(self, store: Store) -> None:
        self.store = store

    # 产物
    def artifact_info(self, name: str):
        return self.store.artifacts.info(name)

    def artifact_payload(self, name: str) -> dict[str, Any] | None:
        return self.store.artifacts.get(name)

    def artifact_history(self, name: str, limit: int = 20) -> list[dict[str, Any]]:
        return self.store.artifacts.history(name, limit)

    def artifact_list(self):
        return self.store.artifacts.list()

    def artifact_put(
        self,
        name: str,
        payload: dict[str, Any],
        *,
        config_version: str,
        data_as_of: str | None,
        config_hash: str = "",
        engine_version: str = "",
    ) -> None:
        self.store.artifacts.put(
            name,
            payload,
            config_version=config_version,
            data_as_of=data_as_of,
            config_hash=config_hash,
            engine_version=engine_version,
        )

    def prune_runs(self, keep: int | None = None, *, dry_run: bool = False) -> dict[str, Any]:
        return self.store.artifacts.prune_runs(keep, dry_run=dry_run)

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

    def export_json(self, out_dir: Path | None = None, name: str | None = None) -> list[Path]:
        return self.store.export_json(out_dir, name)
