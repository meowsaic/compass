"""CSV/JSON 导出与数据库备份。"""
from __future__ import annotations

import json
from pathlib import Path

from compass.domain.serialization import now_str
from compass.paths import EXPORTS, SNAPSHOTS
from compass.storage.repositories import Store


def export_csv(store: Store, out_dir: Path | None = None, dataset: str | None = None) -> list[Path]:
    target = Path(out_dir or EXPORTS)
    target.mkdir(parents=True, exist_ok=True)
    names = [dataset] if dataset else [d.key for d in store.market.list_datasets()]
    written: list[Path] = []
    for name in names:
        df = store.market.load_series(name)
        if df.empty:
            continue
        path = target / f"{name.replace('/', '_')}.csv"
        df.to_csv(path, index=False, encoding="utf-8-sig")
        written.append(path)
    return written


def export_json(store: Store, out_dir: Path | None = None, name: str | None = None) -> list[Path]:
    target = Path(out_dir or EXPORTS)
    target.mkdir(parents=True, exist_ok=True)
    names = [name] if name else [a.name for a in store.artifacts.list()]
    written: list[Path] = []
    for key in names:
        payload = store.artifacts.get(key)
        if payload is None:
            continue
        path = target / f"{key}.json"
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        written.append(path)
    return written


def backup(store: Store, dest: Path | None = None) -> Path:
    target = Path(dest) if dest else SNAPSHOTS / f"compass-{now_str().replace(':', '').replace(' ', '-')}.db"
    return store.market.backup(target)
