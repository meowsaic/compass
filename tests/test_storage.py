from __future__ import annotations

import sqlite3

import pandas as pd
import pytest

from compass.domain.types import Quote, Transaction
from compass.storage import db
from compass.storage.repositories import Store


def test_series_roundtrip(store: Store) -> None:
    df = pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-01-31", "2024-02-29", "2024-03-31"]),
            "close": [1.0, 2.0, None],
            "pe": [10.0, 11.0, 12.0],
        }
    )
    n = store.market.upsert_series("demo", "X", df, ["close", "pe"], name="演示")
    assert n == 5
    frame = store.market.load_frame("demo", ref="X")
    assert list(frame.columns) == ["close", "pe"]
    assert frame.loc[pd.Timestamp("2024-02-29"), "close"] == pytest.approx(2.0)
    assert store.market.latest_date("demo", "X") == "2024-03-31"


def test_zero_row_field_does_not_create_series_meta(store: Store) -> None:
    """整列不可用的字段（如 PE）只写其他字段，不能留下 row_count=0 的幽灵元数据。"""
    df = pd.DataFrame({"date": ["2026-01-05"], "close": [4000.0], "pe": [None]})
    store.market.upsert_series("cs_index", "930955", df, ["close", "pe"], name="930955")
    conn = sqlite3.connect(str(store.path))
    try:
        rows = conn.execute(
            "SELECT field FROM series_meta WHERE dataset='cs_index' AND ref='930955' ORDER BY field"
        ).fetchall()
    finally:
        conn.close()
    assert [str(r[0]) for r in rows] == ["close"]
    assert db.verify_database(store.path)["ok"] is True


def test_replace_series_drops_old_rows_on_success(store: Store) -> None:
    store.market.upsert_series(
        "erp_history", "", pd.DataFrame({"date": ["2026-11-01", "2026-12-01"], "erp": [4.0, 5.0]}), ["erp"]
    )

    written = store.market.replace_series(
        "erp_history", "", pd.DataFrame({"date": ["2026-12-02"], "erp": [5.5]}), ["erp"], name="ERP"
    )

    assert written == 1
    frame = store.market.load_frame("erp_history")
    assert frame["erp"].tolist() == [5.5]
    assert store.market.latest_date("erp_history") == "2026-12-02"


def test_replace_series_keeps_old_data_when_write_fails(store: Store) -> None:
    """删除与写入必须原子：写入失败不能留下空表，旧口径要原样保留。"""
    old = pd.DataFrame({"date": ["2026-12-01", "2026-12-02"], "erp": [5.0, 5.2]})
    store.market.replace_series("erp_history", "", old, ["erp"], name="ERP")
    # 用触发器模拟写入阶段失败：此时 DELETE 已执行，但整个事务必须回滚。
    with db.connect(store.path) as conn:
        conn.execute(
            "CREATE TRIGGER fail_negative BEFORE INSERT ON observations "
            "WHEN NEW.value < 0 BEGIN SELECT RAISE(ABORT, 'negative'); END"
        )
        conn.commit()

    broken = pd.DataFrame({"date": ["2026-12-03"], "erp": [-1.0]})
    with pytest.raises(sqlite3.IntegrityError):
        store.market.replace_series("erp_history", "", broken, ["erp"], name="ERP")

    frame = store.market.load_frame("erp_history")
    assert frame["erp"].tolist() == [5.0, 5.2]
    assert store.market.latest_date("erp_history") == "2026-12-02"
    # 派生统计同样随事务回滚，不能留下指向空观测的元数据。
    coverage = store.market.coverage_map()["erp_history"][""]
    assert coverage["rows"] == 2
    assert coverage["last_date"] == "2026-12-02"


def test_readonly_store_never_modifies_database(tmp_path) -> None:
    import hashlib
    from pathlib import Path

    path = tmp_path / "readonly.db"
    Store(path).init()
    # 模拟旧式 DELETE 日志库：只读查询不得改库头、不得创建 -wal/-shm。
    with db.connect(path) as conn:
        conn.execute("PRAGMA journal_mode=DELETE")
    before = hashlib.sha256(path.read_bytes()).hexdigest()

    ro = Store(path, readonly=True)
    ro.market.list_datasets()
    ro.artifacts.get("missing")
    ro.portfolio.transactions()
    db.connect(path, readonly=True).close()

    assert hashlib.sha256(path.read_bytes()).hexdigest() == before
    assert not Path(f"{path}-wal").exists()
    assert not Path(f"{path}-shm").exists()


def test_artifact_roundtrip(store: Store) -> None:
    payload = {"a": 1.5, "b": [1, 2], "nan": float("nan")}
    store.artifacts.put("demo", payload, config_version="5.0.0", data_as_of="2024-01-31")
    got = store.artifacts.get("demo")
    assert got["a"] == 1.5
    assert got["nan"] is None


def test_portfolio_and_cash(store: Store) -> None:
    tx = Transaction(id="t1", date="2024-01-02", side="buy", code="510300", market="sh", shares=100, price=4.0, fee=1.0)
    store.portfolio.add(tx)
    rows = store.portfolio.transactions()
    assert len(rows) == 1 and rows[0].code == "510300"
    store.portfolio.set_cash(5000)
    assert store.portfolio.cash() == pytest.approx(5000)
    removed = store.portfolio.remove("t1")
    assert removed.id == "t1"
    assert store.portfolio.transactions() == []


def test_quotes(store: Store) -> None:
    store.portfolio.save_quotes([Quote(key="sh510300", code="510300", market="sh", price=4.1)])
    quotes = store.portfolio.quotes()
    assert quotes["sh510300"].price == pytest.approx(4.1)


def test_backup_and_integrity(store: Store, tmp_path) -> None:
    assert store.market.integrity_check() is True
    dest = tmp_path / "backup.db"
    store.market.backup(dest)
    assert dest.exists()
    # 备份必须可独立打开并通过完整性检查，而不只是存在。
    assert db.integrity_check(dest) is True
