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


def test_prune_fetch_log_keeps_latest_per_dataset_ref(store: Store) -> None:
    """按 dataset+ref 保留最新 N 条；只删 fetch_log，不动其他表。"""
    for i in range(5):
        store.market.log_fetch("fund_positions", "000001", "ok", f"row-{i}")
    for i in range(3):
        store.market.log_fetch("fund_positions", "000002", "ok", f"row-{i}")
    for i in range(2):
        store.market.log_fetch("cs_index", "", "ok", f"row-{i}")
    store.market.upsert_series(
        "demo", "X", pd.DataFrame({"date": ["2026-01-01"], "close": [1.0]}), ["close"]
    )
    store.artifacts.put("analysis", {"n": 1}, config_version="1", data_as_of=None)

    dry = store.market.prune_fetch_log(2, dry_run=True)
    assert dry["deleted"] == 4
    assert dry["datasets"]["fund_positions"] == {"before": 8, "after": 4, "deleted": 4}
    assert dry["datasets"]["cs_index"] == {"before": 2, "after": 2, "deleted": 0}
    assert len(store.market.fetch_log(100)) == 10

    result = store.market.prune_fetch_log(2)
    assert result["deleted"] == 4
    assert result["datasets"]["fund_positions"] == {"before": 8, "after": 4, "deleted": 4}
    remaining = store.market.fetch_log(100)
    assert len(remaining) == 6
    assert [
        row["message"]
        for row in remaining
        if row["dataset"] == "fund_positions" and row["ref"] == "000001"
    ] == ["row-4", "row-3"]
    # 其他表不受影响。
    assert store.market.latest_date("demo", "X") == "2026-01-01"
    assert store.artifacts.get("analysis") == {"n": 1}


def test_prune_fetch_log_dataset_filter_and_keep_validation(store: Store) -> None:
    for i in range(3):
        store.market.log_fetch("fund_positions", "000001", "ok", f"fp-{i}")
    for i in range(3):
        store.market.log_fetch("cs_index", "", "ok", f"cs-{i}")

    result = store.market.prune_fetch_log(1, dataset="cs_index")
    assert result["dataset"] == "cs_index"
    assert result["datasets"] == {"cs_index": {"before": 3, "after": 1, "deleted": 2}}
    assert len(store.market.fetch_log(100)) == 4

    with pytest.raises(ValueError, match="≥ 1"):
        store.market.prune_fetch_log(0)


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


def test_readonly_connections_are_read_only(tmp_path) -> None:
    """Web/CLI 读路径必须用只读连接：两种只读模式都不允许写。"""
    path = tmp_path / "readonly-conn.db"
    Store(path).init()
    for immutable in (True, False):
        with db.connect(path, readonly=True, immutable=immutable) as conn:
            assert conn.execute("PRAGMA query_only").fetchone()[0] == 1
            assert conn.execute("SELECT COUNT(*) FROM datasets").fetchone()[0] == 0
            with pytest.raises(sqlite3.OperationalError):
                conn.execute("INSERT INTO datasets(key,title,kind) VALUES('x','x','input')")
    ro = Store(path, readonly=True)
    assert ro.market.list_datasets() == []
    assert ro.artifacts.get("missing") is None


def test_artifact_payload_cache_invalidates_on_rewrite(store: Store, monkeypatch) -> None:
    """同一份 payload 只解析一次；产物重写后按文本自动失效。"""
    import compass.storage.repositories as repositories

    calls = {"n": 0}
    real = repositories._load_payload

    def counting(text: str) -> dict:
        calls["n"] += 1
        return real(text)

    monkeypatch.setattr(repositories, "_load_payload", counting)
    store.artifacts.put("demo", {"value": 1}, config_version="1", data_as_of=None)
    assert store.artifacts.get("demo")["value"] == 1
    assert store.artifacts.get("demo")["value"] == 1
    assert calls["n"] == 1
    store.artifacts.put("demo", {"value": 2}, config_version="1", data_as_of=None)
    assert store.artifacts.get("demo")["value"] == 2
    assert calls["n"] == 2

    run_id = store.artifacts.history("demo")[0]["id"]
    assert store.artifacts.get_run(run_id)["value"] == 2
    assert store.artifacts.get_run(run_id)["value"] == 2
    assert calls["n"] == 3


def test_artifact_runs_kept_in_full_by_default(tmp_path) -> None:
    """默认不自动裁剪：写入多少条历史就保留多少条。"""
    path = tmp_path / "keep-all.db"
    s = Store(path)
    s.init()
    for i in range(45):
        s.artifacts.put("analysis", {"n": i}, config_version="1", data_as_of=None)
    history = s.artifacts.history("analysis", 100)
    assert len(history) == 45
    assert s.artifacts.get("analysis")["n"] == 44


def test_artifact_runs_retention_applies_only_when_configured(tmp_path) -> None:
    """只有显式配置正整数才在写入后裁剪；latest 始终保留。"""
    path = tmp_path / "retention.db"
    s = Store(path, keep_runs=3)
    s.init()
    for i in range(6):
        s.artifacts.put("analysis", {"n": i}, config_version="1", data_as_of=None)
    history = s.artifacts.history("analysis", 10)
    assert [s.artifacts.get_run(row["id"])["n"] for row in history] == [5, 4, 3]
    # 当前 latest 产物与最新历史必须是同一次运行。
    assert s.artifacts.get("analysis")["n"] == 5
    assert s.artifacts.get_run(history[0]["id"])["n"] == 5


def test_prune_runs_is_per_name_and_dry_run_safe(store: Store) -> None:
    for i in range(5):
        store.artifacts.put("analysis", {"n": i}, config_version="1", data_as_of=None)
    for i in range(4):
        store.artifacts.put("backtest", {"n": i}, config_version="1", data_as_of=None)

    preview = store.artifacts.prune_runs(2, dry_run=True)
    assert preview["dry_run"] is True
    assert preview["names"] == {
        "analysis": {"before": 5, "after": 2, "deleted": 3},
        "backtest": {"before": 4, "after": 2, "deleted": 2},
    }
    assert len(store.artifacts.history("analysis", 10)) == 5

    result = store.artifacts.prune_runs(2)
    assert result["deleted"] == 5
    assert len(store.artifacts.history("analysis", 10)) == 2
    assert len(store.artifacts.history("backtest", 10)) == 2
    assert store.artifacts.get("analysis")["n"] == 4
    assert store.artifacts.get("backtest")["n"] == 3
    with pytest.raises(ValueError):
        store.artifacts.prune_runs(0)
    with pytest.raises(ValueError, match="--keep"):
        store.artifacts.prune_runs()


def test_concurrent_reads_do_not_block_writes(tmp_path) -> None:
    """只读快照读与写事务并发时互不阻塞；任何一侧都不应抛 database is locked。"""
    import threading
    import time

    path = tmp_path / "concurrent.db"
    Store(path).init()
    errors: list[BaseException] = []
    stop = threading.Event()

    def writer() -> None:
        try:
            s = Store(path)
            for i in range(30):
                frame = pd.DataFrame({"date": [f"2026-02-{i % 28 + 1:02d}"], "close": [float(i)]})
                s.market.upsert_series("demo", "X", frame, ["close"])
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)
        finally:
            stop.set()

    def reader() -> None:
        try:
            s = Store(path, readonly=True, concurrent_reads=True)
            while not stop.is_set():
                s.market.latest_date("demo", "X")
                time.sleep(0.001)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=writer), threading.Thread(target=reader), threading.Thread(target=reader)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)
        assert not thread.is_alive(), "读写线程互相阻塞"
    assert errors == []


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


def test_portfolio_store_accepts_shared_connection(store: Store) -> None:
    """同一事务内先用 conn 写入，读写方法必须立刻看到未提交数据。"""
    tx = Transaction(
        id="t2", date="2024-01-03", side="buy", code="510500", market="sh", shares=10, price=5.0, fee=0.0
    )
    with db.transaction(store.path) as conn:
        store.portfolio.add(tx, conn=conn)
        assert [row.id for row in store.portfolio.transactions(conn=conn)] == ["t2"]
        store.portfolio.set_cash(1234.5, conn=conn)
        assert store.portfolio.cash(conn=conn) == pytest.approx(1234.5)
        assert store.portfolio.delete_by_id(conn, "t2") == 1
        assert store.portfolio.delete_by_id(conn, "t2") == 0
        assert store.portfolio.transactions(conn=conn) == []
    # 提交后由新连接读取，结果与事务内写入一致。
    assert store.portfolio.cash() == pytest.approx(1234.5)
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
