from __future__ import annotations

import hashlib
import json
import sqlite3

import pytest

from compass import SCHEMA_VERSION
from compass.config import load_config
from compass.domain.ledger import PortfolioError
from compass.services.portfolio import PortfolioService
from compass.storage import db
from compass.storage.repositories import Store

TABLES = ("observations", "transactions", "account", "quotes", "nt_holders", "artifacts")


def table_columns(path, tables=TABLES) -> dict[str, list[str]]:
    conn = sqlite3.connect(path)
    result = {table: [r[1] for r in conn.execute(f"PRAGMA table_info({table})")] for table in tables}
    conn.close()
    return result


def content_checksum(path, tables=TABLES, columns=None) -> dict[str, str]:
    conn = sqlite3.connect(path)
    result = {}
    for table in tables:
        table_columns_ = (columns or {}).get(table) or [r[1] for r in conn.execute(f"PRAGMA table_info({table})")]
        selected = ",".join(f'"{c}"' for c in table_columns_)
        order = ",".join(f'"{c}"' for c in table_columns_)
        rows = conn.execute(f'SELECT {selected} FROM "{table}" ORDER BY {order}').fetchall()
        digest = hashlib.sha256(json.dumps(rows, ensure_ascii=False, default=str).encode()).hexdigest()
        result[table] = digest
    conn.close()
    return result


@pytest.mark.integration
@pytest.mark.full_db
def test_reconstructed_v3_schema_migrates_losslessly_and_idempotently(db_store: Store) -> None:
    """用真实数据重建 v3 结构后迁移，验证 v3→v5 无损且可重复打开。

    原始 v3 备份已随迁移清理，无法作为夹具保留；这里在真实数据副本上精确
    还原 v3 的表/列（去掉 v4/v5 新增结构），再执行完整迁移并逐表校验和。
    """
    path = db_store.path
    with db.transaction(path) as conn:
        conn.execute("DROP INDEX IF EXISTS ix_transactions_seq")
        conn.execute("ALTER TABLE transactions DROP COLUMN seq")
        conn.execute("ALTER TABLE fetch_log DROP COLUMN run_id")
        conn.execute("DROP TABLE IF EXISTS artifact_runs")
        conn.execute("DROP TABLE IF EXISTS schema_migrations")
        # SQLite 不能直接删列；重建一个只含 v3 字段的 artifacts。
        conn.execute("""
            CREATE TABLE artifacts_v3 (
              name TEXT PRIMARY KEY, schema_version INTEGER NOT NULL, config_version TEXT NOT NULL,
              data_as_of TEXT, generated_at TEXT NOT NULL, payload TEXT NOT NULL
            )
        """)
        conn.execute("INSERT INTO artifacts_v3 SELECT name,schema_version,config_version,data_as_of,generated_at,payload FROM artifacts")
        conn.execute("DROP TABLE artifacts")
        conn.execute("ALTER TABLE artifacts_v3 RENAME TO artifacts")
        conn.execute("PRAGMA user_version=3")
    before_columns = table_columns(path)
    before = content_checksum(path, columns=before_columns)
    backup_path = db.init_db(path)
    assert backup_path is not None and backup_path.exists()
    # 迁移前备份必须可独立打开，且内容等于迁移前快照。
    assert db.integrity_check(backup_path) is True
    assert content_checksum(backup_path, columns=before_columns) == before
    after = content_checksum(path, columns=before_columns)
    assert before == after
    assert db.verify_database(path)["ok"] is True
    version = sqlite3.connect(path).execute("PRAGMA user_version").fetchone()[0]
    assert version == SCHEMA_VERSION
    assert db.init_db(path) is None
    assert content_checksum(path, columns=before_columns) == after
    assert Store(path).market.integrity_check()


def test_unknown_newer_schema_is_rejected(store: Store) -> None:
    with db.connect(store.path) as conn:
        conn.execute(f"PRAGMA user_version={SCHEMA_VERSION + 1}")
        conn.commit()
    with pytest.raises(RuntimeError, match="高于"):
        db.init_db(store.path)


def _tables(path) -> set[str]:
    conn = sqlite3.connect(path)
    try:
        return {str(r[0]) for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    finally:
        conn.close()


def test_schema_drift_missing_table_fails_and_does_not_touch_database(tmp_path) -> None:
    """schema.sql 有表、库里没有：v8 戳记相同也必须在改动数据库前明确失败。"""
    path = tmp_path / "drift-table.db"
    Store(path).init()
    with db.transaction(path) as conn:
        conn.execute("DROP TABLE etf_catalog")
    with pytest.raises(RuntimeError, match="etf_catalog") as excinfo:
        db.init_db(path)
    assert "schema.sql" in str(excinfo.value)
    # 报错而不是静默补建：库内结构保持原样，由用户决定补迁移。
    assert "etf_catalog" not in _tables(path)


def test_schema_drift_missing_column_fails_and_does_not_touch_database(tmp_path) -> None:
    path = tmp_path / "drift-column.db"
    Store(path).init()
    with db.transaction(path) as conn:
        conn.execute("ALTER TABLE quotes DROP COLUMN pb")
    with pytest.raises(RuntimeError, match="quotes"):
        db.init_db(path)
    conn = sqlite3.connect(path)
    try:
        columns = {str(r[1]) for r in conn.execute("PRAGMA table_info(quotes)")}
    finally:
        conn.close()
    assert "pb" not in columns


def test_schema_drift_missing_table_can_be_repaired_explicitly(tmp_path) -> None:
    """显式 repair 才能在备份后补建缺失结构；默认仍阻断。"""
    import pandas as pd

    path = tmp_path / "drift-repair.db"
    store = Store(path)
    store.init()
    store.market.upsert_series(
        "demo", "x", pd.DataFrame({"date": ["2026-01-01"], "v": [1.0]}), ["v"]
    )
    with db.transaction(path) as conn:
        conn.execute("DROP TABLE etf_catalog")
    with pytest.raises(RuntimeError, match="etf_catalog"):
        db.init_db(path)
    assert "etf_catalog" not in _tables(path)

    backup_path = db.init_db(path, repair=True)
    assert backup_path is not None and backup_path.exists()
    assert "etf_catalog" in _tables(path)
    # 修复只补结构，不改动业务数据。
    assert float(store.market.load_series("demo")["value"].iloc[0]) == 1.0
    assert db.verify_database(path)["ok"] is True
    assert db.init_db(path) is None


def test_repair_schema_flag_does_not_mask_unfixable_drift(tmp_path) -> None:
    """repair 不是万能旁路：无法自动补的列缺失仍要回滚报错。"""
    path = tmp_path / "drift-repair-column.db"
    Store(path).init()
    with db.transaction(path) as conn:
        conn.execute("ALTER TABLE quotes DROP COLUMN pb")
    with pytest.raises(RuntimeError, match="quotes"):
        db.init_db(path, repair=True)
    conn = sqlite3.connect(path)
    try:
        columns = {str(r[1]) for r in conn.execute("PRAGMA table_info(quotes)")}
    finally:
        conn.close()
    assert "pb" not in columns


def test_schema_drift_new_schema_table_is_reported(tmp_path, monkeypatch) -> None:
    """schema.sql 新增表但没提升 SCHEMA_VERSION：旧库必须报错，而不是当作已是最新。"""
    path = tmp_path / "drift-new-schema.db"
    Store(path).init()
    schema = db.SCHEMA_FILE.read_text(encoding="utf-8")
    schema += "\nCREATE TABLE IF NOT EXISTS future_feature (\n  id INTEGER PRIMARY KEY,\n  note TEXT NOT NULL DEFAULT ''\n);\n"
    custom = tmp_path / "schema-future.sql"
    custom.write_text(schema, encoding="utf-8")
    monkeypatch.setattr(db, "SCHEMA_FILE", custom)
    with pytest.raises(RuntimeError, match="future_feature"):
        db.init_db(path)
    assert "future_feature" not in _tables(path)


def test_v5_stamp_without_new_tables_still_migrates_forward(tmp_path) -> None:
    """漂移阻断不能误伤正常前向迁移：低版本库照常备份并补齐 v6-v8 的表。"""
    path = tmp_path / "v5-forward.db"
    Store(path).init()
    with db.transaction(path) as conn:
        for table in ("etf_catalog", "fund_catalog", "stock_industry"):
            conn.execute(f"DROP TABLE {table}")
        conn.execute("PRAGMA user_version=5")
    backup_path = db.init_db(path)
    assert backup_path is not None and backup_path.exists()
    assert {"etf_catalog", "fund_catalog", "stock_industry"} <= _tables(path)


def test_failed_migration_rolls_back_and_preserves_data(tmp_path, monkeypatch) -> None:
    path = tmp_path / "v3-fail.db"
    store = Store(path)
    store.init()
    store.market.register_dataset("demo", "演示")
    with db.transaction(path) as conn:
        conn.execute("INSERT INTO observations(dataset,ref,date,field,value) VALUES('demo','','2026-01-01','x',1)")
        conn.execute("PRAGMA user_version=3")
        conn.execute("DROP TABLE artifact_runs")
        # SQLite 无法在有索引时直接删列；重建一个不含 v4 字段的 v3 artifacts。
        conn.execute("""
            CREATE TABLE artifacts_v3 (
              name TEXT PRIMARY KEY, schema_version INTEGER NOT NULL, config_version TEXT NOT NULL,
              data_as_of TEXT, generated_at TEXT NOT NULL, payload TEXT NOT NULL
            )
        """)
        conn.execute("INSERT INTO artifacts_v3 SELECT name,schema_version,config_version,data_as_of,generated_at,payload FROM artifacts")
        conn.execute("DROP TABLE artifacts")
        conn.execute("ALTER TABLE artifacts_v3 RENAME TO artifacts")
        conn.execute("ALTER TABLE fetch_log DROP COLUMN run_id")
    before = content_checksum(path, ("observations", "transactions", "account", "artifacts"))

    def boom(conn):
        raise sqlite3.OperationalError("injected migration failure")

    monkeypatch.setitem(db.MIGRATIONS, 4, ("inject_failure", boom))
    with pytest.raises(sqlite3.OperationalError, match="injected"):
        db.init_db(path)
    assert content_checksum(path, ("observations", "transactions", "account", "artifacts")) == before
    with db.connect(path) as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 3


def test_artifact_history_is_append_only(store: Store) -> None:
    store.artifacts.put("demo", {"value": 1}, config_version="1", data_as_of="2026-01-01", config_hash="a")
    store.artifacts.put("demo", {"value": 2}, config_version="1", data_as_of="2026-01-02", config_hash="b")
    assert store.artifacts.get("demo")["value"] == 2
    assert store.artifacts.info("demo").config_hash == "b"
    assert store.artifacts.info("demo").engine_version
    history = store.artifacts.history("demo")
    assert [row["config_hash"] for row in history] == ["b", "a"]
    assert store.artifacts.get_run(history[1]["id"])["value"] == 1


def test_same_day_transaction_order_survives_reload(store: Store) -> None:
    from compass.domain.types import Transaction

    # 审查复现：随机 ID 按字典序重载会把卖单排到买单之前。
    buy = Transaction(id="ffffffffff", date="2026-01-02", side="buy", code="510300", market="sh", shares=100, price=4.0, created_at="2026-01-02 10:00")
    sell = Transaction(id="0000000000", date="2026-01-02", side="sell", code="510300", market="sh", shares=100, price=4.1, created_at="2026-01-02 10:00")
    with db.transaction(store.path) as conn:
        store.portfolio.add(buy, conn=conn)
    with db.transaction(store.path) as conn:
        store.portfolio.add(sell, conn=conn)
    reloaded = Store(store.path)
    rows = reloaded.portfolio.transactions()
    assert [tx.id for tx in rows] == ["ffffffffff", "0000000000"]
    view = PortfolioService(reloaded, load_config()).view({})
    assert view["positions"] == []
    assert view["totals"]["realized_pnl"] == pytest.approx(10.0 - 2 * 0.0)


def test_v5_migration_uses_insertion_rowid_not_random_id(tmp_path) -> None:
    path = tmp_path / "v4-order.db"
    store = Store(path)
    store.init()
    with db.transaction(path) as conn:
        conn.execute("PRAGMA user_version=4")
        # 唯一索引依赖 seq，必须先删索引再删列（SQLite 不允许索引悬空）。
        conn.execute("DROP INDEX IF EXISTS ix_transactions_seq")
        conn.execute("ALTER TABLE transactions DROP COLUMN seq")
        conn.execute(
            "INSERT INTO transactions(id,date,side,code,market,shares,price,fee,note,created_at) "
            "VALUES('ffffffffff','2026-01-02','buy','510300','sh',100,4,0,'','2026-01-02 10:00')"
        )
        conn.execute(
            "INSERT INTO transactions(id,date,side,code,market,shares,price,fee,note,created_at) "
            "VALUES('0000000000','2026-01-02','sell','510300','sh',100,4.1,0,'','2026-01-02 10:00')"
        )
    db.init_db(path)
    rows = Store(path).portfolio.transactions()
    assert [tx.id for tx in rows] == ["ffffffffff", "0000000000"]
    view = PortfolioService(Store(path), load_config()).view({})
    assert view["positions"] == []


def _indexes(path) -> dict[str, int]:
    conn = sqlite3.connect(path)
    try:
        return {str(r[1]): int(r[2]) for r in conn.execute("PRAGMA index_list(transactions)")}
    finally:
        conn.close()


def _insert_two_transactions(conn) -> None:
    conn.execute(
        "INSERT INTO transactions(id,date,side,code,market,shares,price,fee,note,created_at) "
        "VALUES('ffffffffff','2026-01-02','buy','510300','sh',100,4,0,'','2026-01-02 10:00')"
    )
    conn.execute(
        "INSERT INTO transactions(id,date,side,code,market,shares,price,fee,note,created_at) "
        "VALUES('0000000000','2026-01-02','sell','510300','sh',100,4.1,0,'','2026-01-02 10:00')"
    )


def test_fresh_database_has_unique_seq_index(tmp_path) -> None:
    path = tmp_path / "fresh.db"
    Store(path).init()
    assert _indexes(path).get("ix_transactions_seq") == 1


def test_v5_stamp_with_missing_seq_is_repaired_with_backup(tmp_path) -> None:
    path = tmp_path / "v5-missing-seq.db"
    Store(path).init()
    with db.transaction(path) as conn:
        conn.execute("DROP INDEX IF EXISTS ix_transactions_seq")
        conn.execute("ALTER TABLE transactions DROP COLUMN seq")
        _insert_two_transactions(conn)
    # 版本戳记仍是 v5，init_db 必须靠结构校验发现缺列并修复。
    assert sqlite3.connect(path).execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION
    backup_path = db.init_db(path)
    assert backup_path is not None and backup_path.exists()
    rows = Store(path).portfolio.transactions()
    assert [tx.id for tx in rows] == ["ffffffffff", "0000000000"]
    assert [tx.seq for tx in rows] == [1, 2]
    assert _indexes(path).get("ix_transactions_seq") == 1
    assert db.verify_database(path)["ok"] is True


def test_v5_stamp_with_duplicate_seq_is_renumbered_by_rowid(tmp_path) -> None:
    path = tmp_path / "v5-dup-seq.db"
    Store(path).init()
    with db.transaction(path) as conn:
        conn.execute("DROP INDEX IF EXISTS ix_transactions_seq")
        _insert_two_transactions(conn)
        conn.execute("UPDATE transactions SET seq=1")
    backup_path = db.init_db(path)
    assert backup_path is not None and backup_path.exists()
    rows = Store(path).portfolio.transactions()
    assert [tx.seq for tx in rows] == [1, 2]
    assert _indexes(path).get("ix_transactions_seq") == 1


def test_v5_stamp_with_null_seq_is_renumbered_by_rowid(tmp_path) -> None:
    path = tmp_path / "v5-null-seq.db"
    Store(path).init()
    with db.transaction(path) as conn:
        _insert_two_transactions(conn)
        conn.execute("UPDATE transactions SET seq=NULL")
    db.init_db(path)
    rows = Store(path).portfolio.transactions()
    assert [tx.seq for tx in rows] == [1, 2]


def test_v5_stamp_with_missing_transactions_table_is_repaired(tmp_path) -> None:
    path = tmp_path / "v5-no-tx.db"
    Store(path).init()
    with db.transaction(path) as conn:
        conn.execute("DROP TABLE transactions")
    backup_path = db.init_db(path)
    assert backup_path is not None and backup_path.exists()
    assert Store(path).portfolio.transactions() == []
    assert _indexes(path).get("ix_transactions_seq") == 1
    assert db.verify_database(path)["ok"] is True


def test_v3_without_seq_column_can_migrate_to_v5(tmp_path) -> None:
    path = tmp_path / "v3-no-seq.db"
    Store(path).init()
    with db.transaction(path) as conn:
        conn.execute("DROP INDEX IF EXISTS ix_transactions_seq")
        conn.execute("ALTER TABLE transactions DROP COLUMN seq")
        conn.execute("PRAGMA user_version=3")
        _insert_two_transactions(conn)
    db.init_db(path)
    rows = Store(path).portfolio.transactions()
    assert [tx.id for tx in rows] == ["ffffffffff", "0000000000"]
    assert [tx.seq for tx in rows] == [1, 2]
    assert db.verify_database(path)["ok"] is True


def test_verify_detects_observations_without_series_meta(store: Store) -> None:
    store.market.register_dataset("demo", "演示")
    with db.transaction(store.path) as conn:
        conn.execute("INSERT INTO observations(dataset,ref,date,field,value) VALUES('demo','x','2026-01-01','v',1)")
    result = db.verify_database(store.path)
    assert result["ok"] is False
    assert result["missing_series_meta"] >= 1
    fixed = db.rebuild_series_meta(store.path)
    assert fixed["missing_after"] == 0
    assert fixed["stale_after"] == 0
    assert db.verify_database(store.path)["ok"] is True


def test_v2_without_seq_column_can_migrate_to_v5(tmp_path) -> None:
    path = tmp_path / "v2-no-seq.db"
    Store(path).init()
    with db.transaction(path) as conn:
        conn.execute("DROP INDEX IF EXISTS ix_transactions_seq")
        conn.execute("ALTER TABLE transactions DROP COLUMN seq")
        conn.execute("PRAGMA user_version=2")
        _insert_two_transactions(conn)
    db.init_db(path)
    rows = Store(path).portfolio.transactions()
    assert [tx.id for tx in rows] == ["ffffffffff", "0000000000"]
    assert [tx.seq for tx in rows] == [1, 2]
    assert db.verify_database(path)["ok"] is True


def test_verify_missing_or_empty_database_returns_structured_result(tmp_path) -> None:
    missing = db.verify_database(tmp_path / "missing.db")
    assert missing["ok"] is False
    assert missing["checks"]["database_exists"] is False
    assert "不存在" in missing["error"]

    empty = tmp_path / "empty.db"
    empty.touch()
    result = db.verify_database(empty)
    assert result["ok"] is False
    assert result["checks"]["schema_present"] is False


def test_verify_does_not_create_wal_sidecar_files(tmp_path) -> None:
    from pathlib import Path

    path = tmp_path / "wal-free.db"
    Store(path).init()
    for suffix in ("-wal", "-shm"):
        Path(f"{path}{suffix}").unlink(missing_ok=True)
    result = db.verify_database(path)
    # 校验是只读检查：不得在数据库目录留下 SQLite 缓存文件。
    assert result["ok"] is True
    assert result["read_mode"] == "immutable_no_wal"
    assert not Path(f"{path}-wal").exists()
    assert not Path(f"{path}-shm").exists()


def test_portfolio_service_rejects_invalid_writes_atomically(store: Store) -> None:
    svc = PortfolioService(store, load_config())
    tx = svc.add(side="buy", code="510300", shares=100, price=4.0, date="2026-01-02")
    with pytest.raises(PortfolioError, match="超过"):
        svc.add(side="sell", code="510300", shares=101, price=4.1, date="2026-01-03")
    assert len(store.portfolio.transactions()) == 1
    with pytest.raises(PortfolioError):
        svc.add(side="buy", code="510300", shares=10, price=4.0, fee=-1, date="2026-01-03")
    svc.remove(tx["id"])
    assert store.portfolio.transactions() == []
    assert svc.set_cash(0) == 0
    assert store.portfolio.has_account() is True
