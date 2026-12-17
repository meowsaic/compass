"""SQLite 连接、版本迁移、事务、备份与完整性验证。"""
from __future__ import annotations

import hashlib
import sqlite3
from collections.abc import Iterable
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from compass import SCHEMA_VERSION
from compass.paths import DB, SNAPSHOTS

SCHEMA_FILE = Path(__file__).with_name("schema.sql")


def connect(
    path: Path | str | None = None,
    *,
    readonly: bool = False,
    immutable: bool = True,
) -> sqlite3.Connection:
    """打开连接。

    readonly=True 供查看类命令与 Web 读接口使用：不建库、不设 WAL、不写库头。
    immutable=True（默认）假设没有并发写，连 -wal/-shm 旁文件都不触碰；Web 读接口
    必须传 immutable=False，按 WAL 快照读取后台任务已提交的数据，且不参与写锁。
    """
    p = Path(path or DB)
    if readonly:
        return _connect_ro(p)[0] if immutable else _connect_wal_ro(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(p), timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA foreign_keys=ON")
    conn.execute("PRAGMA busy_timeout=5000")
    return conn


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def data_stamp(path: Path | str | None = None) -> tuple[int, int, int, int]:
    """数据库内容版本指纹：主库与未 checkpoint WAL 的 (mtime_ns, size)。

    单用户本地应用的数据每天最多更新一次，读模型可安全缓存；任何写入都会
    改变主库或 WAL 的文件状态，因此这是 O(1) 且不会漏掉更新的失效依据。
    空 WAL 是连接建立时的副产物（不含任何写入），不能作为失效信号。
    """
    p = Path(path or DB)
    try:
        main = p.stat()
    except FileNotFoundError:
        return (0, 0, 0, 0)
    try:
        wal = Path(f"{p}-wal").stat()
    except FileNotFoundError:
        return (main.st_mtime_ns, main.st_size, 0, 0)
    if wal.st_size == 0:
        return (main.st_mtime_ns, main.st_size, 0, 0)
    return (main.st_mtime_ns, main.st_size, wal.st_mtime_ns, wal.st_size)


def _schema_statements() -> Iterable[str]:
    """按 SQLite 完整语句拆分 schema，以便在显式事务中执行 DDL。"""
    buffer = ""
    for line in SCHEMA_FILE.read_text(encoding="utf-8").splitlines(keepends=True):
        buffer += line
        if sqlite3.complete_statement(buffer):
            statement = buffer.strip()
            if statement and not statement.lstrip().upper().startswith("PRAGMA"):
                yield statement
            buffer = ""
    if buffer.strip():
        yield buffer.strip()


def _exec_schema(conn: sqlite3.Connection) -> None:
    for statement in _schema_statements():
        conn.execute(statement)


def _table_columns(conn: sqlite3.Connection, table: str) -> set[str]:
    return {str(row[1]) for row in conn.execute(f"PRAGMA table_info({table})")}


def _ensure_seq_column(conn: sqlite3.Connection) -> None:
    """schema.sql 的唯一索引依赖 seq；任何执行 schema 之前都要先补齐该列。"""
    tables = {str(r[0]) for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    if "transactions" in tables and "seq" not in _table_columns(conn, "transactions"):
        conn.execute("ALTER TABLE transactions ADD COLUMN seq INTEGER")


def _rebuild_series_meta(conn: sqlite3.Connection) -> None:
    """series_meta 是可重建的派生统计：清除幽灵字段、补齐缺失字段并校正全部计数。"""
    conn.execute(
        """
        DELETE FROM series_meta WHERE NOT EXISTS (
          SELECT 1 FROM observations o
          WHERE o.dataset=series_meta.dataset AND o.ref=series_meta.ref AND o.field=series_meta.field
        )
        """
    )
    conn.execute(
        """
        INSERT OR IGNORE INTO series_meta
          (dataset,ref,field,name,unit,attrs,first_date,last_date,row_count,updated_at)
        SELECT o.dataset,o.ref,o.field,'','','{}',MIN(o.date),MAX(o.date),COUNT(*),?
        FROM observations o JOIN datasets d ON d.key=o.dataset
        GROUP BY o.dataset,o.ref,o.field
        """,
        (_now(),),
    )
    conn.execute(
        """
        UPDATE series_meta SET
          row_count=(SELECT COUNT(*) FROM observations o WHERE o.dataset=series_meta.dataset
                     AND o.ref=series_meta.ref AND o.field=series_meta.field),
          first_date=(SELECT MIN(o.date) FROM observations o WHERE o.dataset=series_meta.dataset
                      AND o.ref=series_meta.ref AND o.field=series_meta.field),
          last_date=(SELECT MAX(o.date) FROM observations o WHERE o.dataset=series_meta.dataset
                     AND o.ref=series_meta.ref AND o.field=series_meta.field)
        """
    )


def _meta_counts(conn: sqlite3.Connection) -> tuple[int, int]:
    """返回 (observations 中缺少 series_meta 的系列数, series_meta 统计不一致/幽灵行数)。"""
    missing = conn.execute(
        """
        SELECT COUNT(*) FROM (
          SELECT o.dataset,o.ref,o.field FROM observations o
          LEFT JOIN series_meta s ON s.dataset=o.dataset AND s.ref=o.ref AND s.field=o.field
          WHERE s.dataset IS NULL
          GROUP BY o.dataset,o.ref,o.field
        )
        """
    ).fetchone()[0]
    # 逐 series_meta 走 (dataset,ref,date) 索引取 COUNT/MIN/MAX，避免把 63 万行
    # observations 全表分组物化后再 JOIN（实测快约 3 倍）。
    stale = conn.execute(
        """
        SELECT COUNT(*) FROM series_meta s
        WHERE s.row_count = 0
           OR s.row_count <> (
             SELECT COUNT(*) FROM observations o
             WHERE o.dataset=s.dataset AND o.ref=s.ref AND o.field=s.field
           )
           OR COALESCE(s.first_date,'') <> COALESCE((
             SELECT MIN(o.date) FROM observations o
             WHERE o.dataset=s.dataset AND o.ref=s.ref AND o.field=s.field
           ),'')
           OR COALESCE(s.last_date,'') <> COALESCE((
             SELECT MAX(o.date) FROM observations o
             WHERE o.dataset=s.dataset AND o.ref=s.ref AND o.field=s.field
           ),'')
        """
    ).fetchone()[0]
    return int(missing), int(stale)


def vacuum(path: Path | str | None = None) -> dict[str, int]:
    """合并 WAL 并回收碎片；返回回收前后的字节数。"""
    conn = connect(path)
    try:
        db_path = Path(conn.execute("PRAGMA database_list").fetchone()[2])
        before = db_path.stat().st_size if db_path.exists() else 0
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        conn.execute("VACUUM")
    finally:
        conn.close()
    after = db_path.stat().st_size if db_path.exists() else 0
    return {"before_bytes": before, "after_bytes": after}


def rebuild_series_meta(path: Path | str | None = None) -> dict:
    """修复派生统计并返回修复前后的缺失/不一致数量；不改动 observations 本身。"""
    conn = connect(path)
    try:
        before = _meta_counts(conn)
        conn.execute("BEGIN IMMEDIATE")
        _rebuild_series_meta(conn)
        conn.commit()
        after = _meta_counts(conn)
        return {
            "missing_before": before[0],
            "stale_before": before[1],
            "missing_after": after[0],
            "stale_after": after[1],
        }
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _migrate_to_4(conn: sqlite3.Connection) -> None:
    _ensure_seq_column(conn)
    _rebuild_series_meta(conn)
    if "run_id" not in _table_columns(conn, "fetch_log"):
        conn.execute("ALTER TABLE fetch_log ADD COLUMN run_id TEXT NOT NULL DEFAULT ''")
    tables = {str(r[0]) for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    if "artifacts" in tables:
        artifact_columns = _table_columns(conn, "artifacts")
        for name, ddl in (
            ("config_hash", "TEXT NOT NULL DEFAULT ''"),
            ("engine_version", "TEXT NOT NULL DEFAULT ''"),
        ):
            if name not in artifact_columns:
                conn.execute(f"ALTER TABLE artifacts ADD COLUMN {name} {ddl}")
    _exec_schema(conn)


def _migrate_to_5(conn: sqlite3.Connection) -> None:
    tables = {str(r[0]) for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    if "transactions" not in tables:
        _exec_schema(conn)
        return
    if "seq" not in _table_columns(conn, "transactions"):
        conn.execute("ALTER TABLE transactions ADD COLUMN seq INTEGER")
    # 重排前必须移除唯一索引：旧值可能与目标值瞬时冲突（例如重复/错位 seq）。
    conn.execute("DROP INDEX IF EXISTS ix_transactions_seq")
    # rowid 是 SQLite 的实际插入顺序；created_at 只到分钟、id 是随机串，
    # 用它们重排会把同日先买后卖颠倒。迁移不得按业务字段重新排序。
    rows = conn.execute("SELECT id FROM transactions ORDER BY rowid").fetchall()
    for seq, row in enumerate(rows, start=1):
        conn.execute("UPDATE transactions SET seq=? WHERE id=?", (seq, row["id"]))
    conn.execute("CREATE UNIQUE INDEX IF NOT EXISTS ix_transactions_seq ON transactions(seq)")


def _migrate_to_6(conn: sqlite3.Connection) -> None:
    """v6：ETF 目录表（代码/名称/市场/跟踪标的），用于全市场指数聚合。"""
    _exec_schema(conn)


def _migrate_to_7(conn: sqlite3.Connection) -> None:
    """v7：场外基金目录表（代码/名称/类型/份额归并键），用于主动权益仓位统计。"""
    _exec_schema(conn)


def _migrate_to_8(conn: sqlite3.Connection) -> None:
    """v8：股票到申万一级行业的映射表，用于把基金持仓归并成行业配置。"""
    _exec_schema(conn)


def _migrate_to_9(conn: sqlite3.Connection) -> None:
    """v9：观测增加 release_date（最早可用日），支持低频数据的时点对齐。

    NULL 语义为「date 当日可得」，因此存量数据无需回填；新增列对已有行
    只是元数据变更，不改变主键与查询路径。
    """
    if "release_date" not in _table_columns(conn, "observations"):
        conn.execute("ALTER TABLE observations ADD COLUMN release_date TEXT")
    _exec_schema(conn)


def _migrate_to_10(conn: sqlite3.Connection) -> None:
    """v10：以决策日志/核心回测/组合净值表替换旧 artifacts 产物表。"""
    _exec_schema(conn)
    conn.execute("DROP TABLE IF EXISTS artifact_runs")
    conn.execute("DROP TABLE IF EXISTS artifacts")


MIGRATIONS: dict[int, tuple[str, callable]] = {
    4: ("artifact_history_and_quality_indexes", _migrate_to_4),
    5: ("transaction_total_order", _migrate_to_5),
    6: ("etf_index_catalog", _migrate_to_6),
    7: ("fund_equity_catalog", _migrate_to_7),
    8: ("stock_industry_map", _migrate_to_8),
    9: ("observation_release_date", _migrate_to_9),
    10: ("decision_ledger_and_backtest", _migrate_to_10),
}


REQUIRED_COLUMNS = {
    "transactions": {"seq"},
    "fetch_log": {"run_id"},
    "observations": {"release_date"},
}


def _structure_problems(conn: sqlite3.Connection) -> list[str]:
    """检查 v5 结构是否完整；返回问题列表，空列表表示无需修复。"""
    problems = []
    tables = {str(r[0]) for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    for table, columns in REQUIRED_COLUMNS.items():
        if table not in tables:
            problems.append(f"缺少表 {table}")
            continue
        missing = columns - _table_columns(conn, table)
        if missing:
            problems.append(f"{table} 缺少列 {sorted(missing)}")
    if "transactions" not in tables:
        return problems
    indexes = {str(r[1]) for r in conn.execute("PRAGMA index_list(transactions)")}
    if "ix_transactions_seq" not in indexes:
        problems.append("缺少唯一索引 ix_transactions_seq")
    if "seq" in _table_columns(conn, "transactions"):
        nulls = conn.execute("SELECT COUNT(*) FROM transactions WHERE seq IS NULL").fetchone()[0]
        if nulls:
            problems.append(f"transactions.seq 存在 {nulls} 行空值")
    return problems


def _repair_current_structure(conn: sqlite3.Connection) -> None:
    """修复 user_version 已是 v5 但结构缺失的库（历史异常写入所致）。

    顺序很关键：先给已存在的表补列，再按 rowid 重建 seq 全序（先移除唯一索引
    避免瞬时冲突），最后执行幂等 schema 补齐缺失的表与其余索引。rowid 等于
    真实插入顺序，是唯一可信的全序来源；不能用 date/created_at/id 重新排序。
    """
    tables = {str(r[0]) for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    if "transactions" in tables and "seq" not in _table_columns(conn, "transactions"):
        conn.execute("ALTER TABLE transactions ADD COLUMN seq INTEGER")
    if "fetch_log" in tables and "run_id" not in _table_columns(conn, "fetch_log"):
        conn.execute("ALTER TABLE fetch_log ADD COLUMN run_id TEXT NOT NULL DEFAULT ''")
    if "observations" in tables and "release_date" not in _table_columns(conn, "observations"):
        conn.execute("ALTER TABLE observations ADD COLUMN release_date TEXT")
    if "artifacts" in tables:
        artifact_columns = _table_columns(conn, "artifacts")
        for name, ddl in (
            ("config_hash", "TEXT NOT NULL DEFAULT ''"),
            ("engine_version", "TEXT NOT NULL DEFAULT ''"),
        ):
            if name not in artifact_columns:
                conn.execute(f"ALTER TABLE artifacts ADD COLUMN {name} {ddl}")
    _migrate_to_5(conn)
    _exec_schema(conn)
    _migrate_to_4(conn)
    remaining = _structure_problems(conn)
    if remaining:
        raise RuntimeError(f"数据库结构修复未完成：{remaining}；请从迁移备份人工恢复")


def _expected_structure() -> dict[str, set[str]]:
    """schema.sql 声明的全部表与列。

    直接在内存库里执行 schema.sql 再读 PRAGMA，避免用正则解析 DDL（CHECK
    子句里的逗号、复合主键、WITHOUT ROWID 都会让字符串解析出错）。
    """
    conn = sqlite3.connect(":memory:")
    try:
        for statement in _schema_statements():
            conn.execute(statement)
        tables = {
            str(r[0]) for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
        return {table: _table_columns(conn, table) for table in tables if table != "sqlite_sequence"}
    finally:
        conn.close()


def schema_drift_problems(conn: sqlite3.Connection) -> list[str]:
    """实际库结构与 schema.sql 的差异（缺表/缺列）。

    schema.sql 全部是 IF NOT EXISTS：新增表或列对已有库不会生效，也不会报错。
    这里把差异显式暴露出来，由 init_db 阻断并要求补迁移，绝不静默改库。
    """
    expected = _expected_structure()
    actual_tables = {str(r[0]) for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    problems: list[str] = []
    for table, columns in expected.items():
        if table not in actual_tables:
            problems.append(f"缺少表 {table}")
            continue
        missing = columns - _table_columns(conn, table)
        if missing:
            problems.append(f"{table} 缺少列 {sorted(missing)}")
    return problems


def _schema_drift_error(problems: list[str]) -> RuntimeError:
    detail = "；".join(problems[:8])
    more = f"（另 {len(problems) - 8} 项）" if len(problems) > 8 else ""
    return RuntimeError(
        f"数据库结构与 schema.sql 不一致：{detail}{more}。"
        "这通常意味着 schema.sql 新增了表/列但没有对应迁移；"
        "请先备份数据库，再新增迁移并提升 SCHEMA_VERSION 后重新执行 data migrate。"
        "若确认只需补齐缺失的表/索引，可显式执行 data migrate --repair-schema（会自动备份）。"
        "本次未修改数据库。"
    )


def _database_version(conn: sqlite3.Connection) -> int:
    return int(conn.execute("PRAGMA user_version").fetchone()[0] or 0)


def database_version(path: Path | str) -> int:
    """只读获取库版本；不创建文件，用于只读命令在做任何查询前判断兼容性。"""
    p = Path(path)
    if not p.exists():
        return 0
    conn, _ = _connect_ro(p)
    try:
        return _database_version(conn)
    finally:
        conn.close()


def _has_core_tables(conn: sqlite3.Connection) -> bool:
    row = conn.execute(
        "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name IN ('observations','transactions','account','artifacts')"
    ).fetchone()
    return bool(row and row[0])


def migration_backup(source: Path, old_version: int) -> Path:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    if source.resolve() == DB.resolve():
        target = SNAPSHOTS / f"compass-pre-v{old_version}-{stamp}.db"
    else:
        target = source.with_name(f"{source.stem}.pre-v{old_version}-{stamp}.bak.db")
    return backup(source, target)


def init_db(path: Path | str | None = None, *, repair: bool = False) -> Path | None:
    """初始化或升级数据库；返回迁移前备份路径（如有）。

    全新空库直接建立最新 schema。已有数据的旧库先做一致性备份，再在一个
    写事务中逐版本迁移；任何失败都会回滚本次 DDL 并保留原库。

    repair=False（默认）时，v8 库与 schema.sql 的漂移仍然硬阻断；显式传入
    repair=True 才会在备份后复用 _repair_current_structure 补建缺失结构，
    修复后仍不一致则回滚并报错。
    """
    p = Path(path or DB)
    p.parent.mkdir(parents=True, exist_ok=True)
    conn = connect(p)
    backup_path: Path | None = None
    try:
        old_version = _database_version(conn)
        if old_version > SCHEMA_VERSION:
            raise RuntimeError(f"数据库版本 v{old_version} 高于程序支持的 v{SCHEMA_VERSION}，拒绝用旧程序写入")
        has_data = _has_core_tables(conn)
        structure_problems = _structure_problems(conn) if has_data else []
        # 版本号一致但不一致的结构：core 表缺失走既有同版本修复；core 完好但
        # schema.sql 有库内没有的表/列才是需要显式 repair 的漂移。
        drift = (
            schema_drift_problems(conn)
            if (old_version == SCHEMA_VERSION and has_data and not structure_problems)
            else []
        )
        if old_version == SCHEMA_VERSION and has_data and not structure_problems and not drift:
            return None
        if drift and not repair:
            # 版本号一致不代表结构一致：schema.sql 新增的表/列对旧库不会生效。
            # 默认直接失败并给出操作提示，不做“看起来成功”的静默补建。
            raise _schema_drift_error(drift)
        if old_version > 0 and old_version < SCHEMA_VERSION:
            backup_path = migration_backup(p, old_version)
        elif old_version == 0 and has_data:
            backup_path = migration_backup(p, 0)
        elif old_version == SCHEMA_VERSION and has_data and (structure_problems or drift):
            # 同版本结构修复（含显式 repair）会改写结构，先留一致性备份再动手。
            backup_path = migration_backup(p, old_version)

        conn.execute("BEGIN IMMEDIATE")
        current = _database_version(conn)
        if current > SCHEMA_VERSION:
            raise RuntimeError(f"数据库版本 v{current} 高于程序支持的 v{SCHEMA_VERSION}")
        if not _has_core_tables(conn):
            _exec_schema(conn)
            for version in range(1, SCHEMA_VERSION + 1):
                conn.execute(
                    "INSERT OR IGNORE INTO schema_migrations(version,name,applied_at) VALUES(?,?,?)",
                    (version, "initial_schema" if version < SCHEMA_VERSION else MIGRATIONS[version][0], _now()),
                )
        else:
            # v3 之前没有逐版本记录；现有基础表由 IF NOT EXISTS 保留。
            if current < 3:
                # schema 里的唯一索引依赖 seq；旧库必须先补列再执行建表语句。
                _ensure_seq_column(conn)
                _exec_schema(conn)
                for version in range(max(1, current), 4):
                    conn.execute(
                        "INSERT OR IGNORE INTO schema_migrations(version,name,applied_at) VALUES(?,?,?)",
                        (version, "legacy_baseline", _now()),
                    )
                current = 3
            if current == SCHEMA_VERSION and (structure_problems or drift):
                # 显式 repair 或同版本结构缺失：复用同一套修复逻辑（先补列、再按
                # rowid 重建 seq、最后幂等补齐 schema.sql 的表与索引）。
                _repair_current_structure(conn)
            for version in range(max(current + 1, 4), SCHEMA_VERSION + 1):
                name, fn = MIGRATIONS[version]
                fn(conn)
                conn.execute(
                    "INSERT OR IGNORE INTO schema_migrations(version,name,applied_at) VALUES(?,?,?)",
                    (version, name, _now()),
                )
        conn.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
        conn.execute(
            "INSERT OR REPLACE INTO meta(key,value) VALUES('schema_version', ?)",
            (str(SCHEMA_VERSION),),
        )
        # 迁移后自检：迁移写了自己以为的结构，也要与 schema.sql 对齐；否则回滚，
        # 留一个结构不完整的库比直接报错更危险。
        remaining_drift = schema_drift_problems(conn)
        if remaining_drift:
            raise _schema_drift_error(remaining_drift)
        conn.commit()
        return backup_path
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


@contextmanager
def transaction(path: Path | str | None = None):
    conn = connect(path)
    try:
        conn.execute("BEGIN IMMEDIATE")
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def backup(src: Path | str | None = None, dest: Path | str | None = None) -> Path:
    source = Path(src or DB)
    target = Path(dest or source.with_name(source.stem + "-backup.db"))
    if not source.exists():
        raise FileNotFoundError(f"备份源不存在：{source}")
    target.parent.mkdir(parents=True, exist_ok=True)
    # 只读打开源库：避免连接/关闭时 checkpoint WAL 改写个人正式库。
    # 无未 checkpoint WAL 时用 immutable，连 -wal/-shm 旁文件也不触碰。
    resolved = source.resolve()
    wal = Path(f"{resolved}-wal")
    has_wal = wal.exists() and wal.stat().st_size > 0
    mode = "mode=ro" if has_wal else "mode=ro&immutable=1"
    with sqlite3.connect(resolved.as_uri() + "?" + mode, uri=True) as s, sqlite3.connect(str(target)) as d:
        s.backup(d)
    # 备份必须能被独立打开且完整；不能只返回一个“看起来存在”的文件。
    with sqlite3.connect(str(target)) as check:
        row = check.execute("PRAGMA integrity_check").fetchone()
        if not row or row[0] != "ok":
            raise RuntimeError(f"备份完整性校验失败：{target}")
    return target


def integrity_check(path: Path | str | None = None) -> bool:
    conn = connect(path)
    try:
        row = conn.execute("PRAGMA integrity_check").fetchone()
        return bool(row and row[0] == "ok")
    finally:
        conn.close()


def data_fingerprint(path: Path | str | None = None, datasets: Iterable[str] = ()) -> str:
    """对指定输入数据集的观测值做稳定哈希，用于区分“数据变了”与“代码变了”。

    只覆盖需要溯源的输入数据集，按 dataset/ref/date/field 排序后哈希，避免
    依赖 SQLite 物理页顺序。空数据集不会报错；调用方应把返回的短指纹写入产物。
    """
    p = Path(path or DB)
    if not p.exists():
        return ""
    digest = hashlib.sha256()
    with _connect_ro(p)[0] as conn:
        for dataset in sorted({str(x) for x in datasets if str(x)}):
            cursor = conn.execute(
                "SELECT ref,date,field,value FROM observations WHERE dataset=? ORDER BY ref,date,field",
                (dataset,),
            )
            for ref, day, field, value in cursor:
                digest.update(f"{dataset}\x1f{ref}\x1f{day}\x1f{field}\x1f{value}\n".encode())
    return digest.hexdigest()


def _connect_ro(path: Path) -> tuple[sqlite3.Connection, str]:
    """只读连接：校验不得顺手在正式库目录创建 -wal/-shm。

    没有未 checkpoint 的 WAL 数据时使用 immutable=1，完全避免 SQLite 维护
    共享内存文件；存在非空 WAL 时必须按 WAL 读取，如实返回读取模式。
    """
    p = path.resolve()
    wal = Path(f"{p}-wal")
    has_wal = wal.exists() and wal.stat().st_size > 0
    mode = "mode=ro" if has_wal else "mode=ro&immutable=1"
    conn = sqlite3.connect(p.as_uri() + "?" + mode, uri=True, timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout=5000")
    conn.execute("PRAGMA query_only=ON")
    return conn, ("wal_readonly" if has_wal else "immutable_no_wal")


def _connect_wal_ro(path: Path) -> sqlite3.Connection:
    """WAL 快照只读连接：供 Web 读接口使用，与后台写入并发安全。

    不能用 immutable：后台任务随时可能提交新版本，immutable 假设文件永不变化，
    可能读到过期页。mode=ro 按 WAL 读取已提交快照，不获取写锁，也不改库头。
    """
    p = path.resolve()
    wal = Path(f"{p}-wal")
    has_wal = wal.exists() and wal.stat().st_size > 0
    conn = sqlite3.connect(p.as_uri() + "?mode=ro", uri=True, timeout=10)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA busy_timeout=5000")
        conn.execute("PRAGMA query_only=ON")
        # WAL 库首次读取需要建/映射 -shm；只读目录会在这里失败，必须在查询前探测。
        conn.execute("PRAGMA schema_version").fetchone()
    except sqlite3.OperationalError:
        conn.close()
        if has_wal:
            # 存在未合并 WAL 时必须按 WAL 读取，退回 immutable 会返回过期数据。
            raise
        # 无 WAL 且目录不可写（只读备份库）：immutable 与当前内容等价。
        conn = _connect_ro(p)[0]
        conn.execute("PRAGMA busy_timeout=5000")
        conn.execute("PRAGMA query_only=ON")
    return conn


def verify_database(path: Path | str | None = None, *, quick: bool = False, immutable: bool = True) -> dict:
    """返回可定位问题的结构化校验结果；quick=True 用 quick_check 供页面首屏使用。

    immutable=False 时使用 WAL 只读快照，供 Web 在后台任务可能写入时校验；
    CLI 与备份场景保持 immutable，确保连 -wal/-shm 旁文件也不触碰。
    """
    p = Path(path or DB)
    if not p.exists():
        return {
            "ok": False,
            "schema_version": 0,
            "checks": {"database_exists": False},
            "read_mode": "none",
            "error": f"数据库文件不存在：{p}",
        }
    if immutable:
        conn, read_mode = _connect_ro(p)
    else:
        conn, read_mode = _connect_wal_ro(p), "wal_readonly"
    try:
        tables = {str(r[0]) for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if "series_meta" not in tables or "observations" not in tables:
            return {
                "ok": False,
                "schema_version": _database_version(conn),
                "checks": {"schema_present": False},
                "read_mode": read_mode,
                "error": "数据库缺少核心表（observations/series_meta），请先执行迁移",
            }
        pragma = "quick_check" if quick else "integrity_check"
        integrity_rows = [str(r[0]) for r in conn.execute(f"PRAGMA {pragma}").fetchall()]
        foreign_keys = [dict(r) for r in conn.execute("PRAGMA foreign_key_check").fetchall()]
        orphan_series = conn.execute(
            "SELECT COUNT(*) FROM series_meta s LEFT JOIN datasets d ON d.key=s.dataset WHERE d.key IS NULL"
        ).fetchone()[0]
        orphan_datasets = conn.execute(
            "SELECT COUNT(*) FROM observations o LEFT JOIN datasets d ON d.key=o.dataset WHERE d.key IS NULL"
        ).fetchone()[0]
        missing_series_meta, stale_stats = _meta_counts(conn)
        primary_key = {
            str(row[1]) for row in conn.execute("PRAGMA table_info(observations)") if int(row[5])
        }
        if primary_key == {"dataset", "ref", "date", "field"}:
            # observations 的主键已覆盖四列，结构上不可能有重复观测；跳过全表分组。
            duplicate_series = 0
        else:
            duplicate_series = conn.execute(
                """
                SELECT COUNT(*) FROM (
                  SELECT dataset,ref,date,field FROM observations
                  GROUP BY dataset,ref,date,field HAVING COUNT(*)>1
                )
                """
            ).fetchone()[0]
        checks = {
            "integrity": integrity_rows == ["ok"],
            "foreign_keys": not foreign_keys,
            "series_metadata": orphan_series == 0 and missing_series_meta == 0 and stale_stats == 0,
            "dataset_registration": orphan_datasets == 0,
            "primary_key_duplicates": duplicate_series == 0,
        }
        return {
            "ok": all(checks.values()),
            "schema_version": _database_version(conn),
            "checks": checks,
            "read_mode": read_mode,
            "integrity_messages": integrity_rows,
            "foreign_key_violations": foreign_keys[:50],
            "orphan_series": int(orphan_series),
            "orphan_observations": int(orphan_datasets),
            "missing_series_meta": int(missing_series_meta),
            "stale_series_stats": int(stale_stats),
            "duplicate_observations": int(duplicate_series),
        }
    finally:
        conn.close()
