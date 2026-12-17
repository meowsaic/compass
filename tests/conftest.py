from __future__ import annotations

import hashlib
import shutil
import sqlite3
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DB_PATH = ROOT / "data" / "compass.db"
CONFIG_DIR = ROOT / "configs"


def _db_digest() -> str:
    if not DB_PATH.exists():
        return ""
    conn = sqlite3.connect(str(DB_PATH))
    try:
        parts = []
        for table in ("observations", "series_meta", "decision_runs", "backtest_runs", "transactions", "fetch_log"):
            try:
                count = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
                parts.append(f"{table}={count}")
            except sqlite3.OperationalError:
                continue
        total = conn.execute("SELECT COUNT(*), ROUND(COALESCE(SUM(value),0),2) FROM observations").fetchone()
        parts.append(f"obs={total[0]}/{total[1]}")
        return "|".join(parts)
    finally:
        conn.close()


def _configs_digest() -> str:
    if not CONFIG_DIR.exists():
        return ""
    digest = hashlib.sha256()
    for path in sorted(CONFIG_DIR.glob("*.json")):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _formal_snapshot() -> dict[str, str]:
    return {"configs": _configs_digest(), "db": _db_digest()}


def pytest_sessionstart(session):
    session._compass_formal_hash = _formal_snapshot()


def pytest_sessionfinish(session, exitstatus):
    expected = getattr(session, "_compass_formal_hash", {})
    actual = _formal_snapshot()
    changed = [key for key in set(expected) | set(actual) if expected.get(key) != actual.get(key)]
    assert not changed, f"测试修改了正式数据：{changed}；请改用临时配置/数据库"


@pytest.fixture()
def cfg():
    from compass.config import load_config

    return load_config()


@pytest.fixture()
def tmp_config_dir(tmp_path):
    target = tmp_path / "configs"
    shutil.copytree(CONFIG_DIR, target)
    return target


@pytest.fixture()
def store(tmp_path):
    from compass.storage.repositories import Store

    s = Store(tmp_path / "test.db")
    s.init()
    return s


@pytest.fixture()
def live_store():
    if not DB_PATH.exists():
        pytest.skip("缺少 data/compass.db")
    from compass.storage.repositories import Store

    return Store(DB_PATH, readonly=True, concurrent_reads=False)
