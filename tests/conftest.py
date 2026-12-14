from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DB = ROOT / "data" / "compass.db"
CONFIG = ROOT / "config.json"


def _db_digest() -> str:
    """正式库的逻辑摘要：用行数与数值合计判断是否被改写。

    不能比较文件字节：SQLite 的 WAL checkpoint 会更新主库头部与校验信息，
    即使没有任何数据变化，文件哈希也会变，导致误报。
    """
    if not DB.exists():
        return ""
    import sqlite3

    conn = sqlite3.connect(str(DB))
    try:
        parts: list[str] = []
        for table in ("observations", "series_meta", "artifacts", "artifact_runs", "fetch_log"):
            try:
                count = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            except sqlite3.OperationalError:
                continue
            parts.append(f"{table}={count}")
        total = conn.execute(
            "SELECT COUNT(*), ROUND(COALESCE(SUM(value), 0), 2) FROM observations"
        ).fetchone()
        parts.append(f"obs={total[0]}/{total[1]}")
        return "|".join(parts)
    finally:
        conn.close()


def _formal_snapshot() -> dict[str, str]:
    """正式配置哈希与数据库逻辑摘要；测试会话前后必须一致。"""
    import hashlib

    config_hash = hashlib.sha256(CONFIG.read_bytes()).hexdigest() if CONFIG.exists() else ""
    return {"config": config_hash, "db": _db_digest()}


def pytest_sessionstart(session):
    """任何测试都不得改写用户正式配置或正式数据库。"""
    session._compass_formal_hash = _formal_snapshot()


def pytest_sessionfinish(session, exitstatus):
    expected = getattr(session, "_compass_formal_hash", {})
    actual = _formal_snapshot()
    changed = [key for key in set(expected) | set(actual) if expected.get(key) != actual.get(key)]
    assert not changed, f"测试修改了正式数据：{changed}；请改用临时配置/数据库"


@pytest.fixture()
def store(tmp_path):
    from compass.storage.repositories import Store

    s = Store(tmp_path / "test.db")
    s.init()
    return s


@pytest.fixture()
def db_store(tmp_path):
    """真实库的一致性临时副本；集成测试永远不能写原始个人库。"""
    if not DB.exists():
        pytest.skip("缺少 data/compass.db，跳过集成测试")
    from compass.storage.db import backup
    from compass.storage.repositories import Store

    copy_path = tmp_path / "compass-integration.db"
    backup(DB, copy_path)
    store = Store(copy_path)
    store.init()
    return store
