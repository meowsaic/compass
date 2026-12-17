"""SQLite 门面：时序、产物、持仓。"""
from __future__ import annotations

import json
import sqlite3
import threading
from collections import OrderedDict
from collections.abc import Iterable
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pandas as pd

from compass import SCHEMA_VERSION, __version__
from compass.domain import ledger
from compass.domain.serialization import clean_json, now_str
from compass.domain.types import ArtifactInfo, DatasetInfo, Quote, Transaction
from compass.paths import DB
from compass.storage import db


def data_stamp(path: Path | str | None = None) -> tuple[int, int, int, int]:
    return db.data_stamp(path)


def database_version(path: Path | str) -> int:
    return db.database_version(path)


def init_db(path: Path | str | None = None, *, repair: bool = False) -> Path | None:
    return db.init_db(path, repair=repair)


def vacuum(path: Path | str | None = None) -> dict[str, int]:
    return db.vacuum(path)


def verify_database(
    path: Path | str | None = None,
    *,
    quick: bool = False,
    immutable: bool = True,
) -> dict:
    return db.verify_database(path, quick=quick, immutable=immutable)


def rebuild_series_meta(path: Path | str | None = None) -> dict:
    return db.rebuild_series_meta(path)


@contextmanager
def read_scope(path: Path, readonly: bool, *, concurrent: bool = False):
    """读方法统一入口：只读库走只读连接，写库连接用后立即关闭。

    concurrent=True（Web 读接口）按 WAL 快照读取，与后台写入并发安全；
    False（CLI 只读命令）使用 immutable，连 -wal/-shm 旁文件都不触碰。
    ``with sqlite3.Connection`` 只提交/回滚、不关闭连接；读路径必须显式 close，
    否则高频 Web 读请求会把连接堆积到引用计数回收为止。
    """
    conn = db.connect(path, readonly=readonly, immutable=not concurrent)
    try:
        yield conn
    finally:
        conn.close()


class MarketStore:
    def __init__(
        self,
        path: Path | str | None = None,
        *,
        readonly: bool = False,
        concurrent_reads: bool = False,
    ) -> None:
        self.path = Path(path or DB)
        self.readonly = readonly
        self.concurrent_reads = concurrent_reads

    def init(self) -> None:
        db.init_db(self.path)

    def register_dataset(
        self,
        key: str,
        title: str,
        kind: str = "input",
        *,
        provider: str = "",
        source: str = "",
        endpoint: str = "",
        frequency: str = "",
        notes: str = "",
    ) -> None:
        with db.transaction(self.path) as conn:
            conn.execute(
                """
                INSERT INTO datasets(key,title,kind,provider,source,endpoint,frequency,notes,updated_at)
                VALUES(?,?,?,?,?,?,?,?,?)
                ON CONFLICT(key) DO UPDATE SET
                  title=excluded.title, kind=excluded.kind, provider=excluded.provider,
                  source=excluded.source, endpoint=excluded.endpoint,
                  frequency=excluded.frequency, notes=excluded.notes, updated_at=excluded.updated_at
                """,
                (key, title, kind, provider, source, endpoint, frequency, notes, now_str()),
            )

    def _series_rows(
        self,
        dataset: str,
        ref: str,
        df: pd.DataFrame,
        fields: list[str],
    ) -> list[tuple[str, str, str, str, float, str | None]]:
        """把 DataFrame 展开为观测行；无有效日期或数值时返回空列表。

        `release_date` 列（可选）写入「最早可用日」：低频数据必须按它做时点
        对齐，缺列时留空（NULL 语义为 date 当日可得）。
        """
        if df is None or df.empty:
            return []
        frame = df.copy()
        if "date" in frame.columns:
            dates = pd.to_datetime(frame["date"], errors="coerce")
        else:
            dates = pd.to_datetime(frame.index, errors="coerce")
            frame = frame.reset_index(drop=True)
        frame = frame.assign(_date=dates)
        frame = frame.dropna(subset=["_date"])
        if frame.empty:
            return []
        if "release_date" in frame.columns:
            releases = pd.to_datetime(frame["release_date"], errors="coerce")
        else:
            releases = pd.Series([pd.NaT] * len(frame), index=frame.index)

        rows: list[tuple[str, str, str, str, float, str | None]] = []
        for field in fields:
            if field not in frame.columns:
                continue
            values = pd.to_numeric(frame[field], errors="coerce")
            for date, value, release in zip(frame["_date"], values, releases, strict=False):
                if pd.isna(value):
                    continue
                rel = None if pd.isna(release) else release.strftime("%Y-%m-%d")
                rows.append((dataset, ref, date.strftime("%Y-%m-%d"), field, float(value), rel))
        return rows

    def _write_series(
        self,
        conn: sqlite3.Connection,
        dataset: str,
        ref: str,
        rows: list[tuple[str, str, str, str, float, str | None]],
        fields: list[str],
        *,
        name: str,
        unit: str,
        meta: dict[str, Any] | None,
    ) -> int:
        """在调用方开启的事务内写观测与派生统计；不自行提交。"""
        conn.execute(
            "INSERT OR IGNORE INTO datasets(key,title,kind,updated_at) VALUES(?,?,?,?)",
            (dataset, dataset, "input", now_str()),
        )
        conn.executemany(
            """
            INSERT INTO observations(dataset,ref,date,field,value,release_date)
            VALUES(?,?,?,?,?,?)
            ON CONFLICT(dataset,ref,date,field) DO UPDATE SET
              value=excluded.value, release_date=excluded.release_date
            """,
            rows,
        )
        attrs = json.dumps(clean_json(meta or {}), ensure_ascii=False)
        for field in fields:
            stat = conn.execute(
                """
                SELECT MIN(date), MAX(date), COUNT(*)
                FROM observations WHERE dataset=? AND ref=? AND field=?
                """,
                (dataset, ref, field),
            ).fetchone()
            count = int(stat[2] or 0)
            if count == 0:
                # 该字段没有任何观测（如中证 PE 不可用时只写 close）：不能留下
                # row_count=0 的 series_meta 幽灵行，否则 verify_database 会把
                # “字段不可用”误报为统计不一致。与 _rebuild_series_meta 的不变量一致。
                conn.execute(
                    "DELETE FROM series_meta WHERE dataset=? AND ref=? AND field=?",
                    (dataset, ref, field),
                )
                continue
            conn.execute(
                """
                INSERT INTO series_meta(dataset,ref,field,name,unit,attrs,first_date,last_date,row_count,updated_at)
                VALUES(?,?,?,?,?,?,?,?,?,?)
                ON CONFLICT(dataset,ref,field) DO UPDATE SET
                  name=excluded.name, unit=excluded.unit, attrs=excluded.attrs,
                  first_date=excluded.first_date, last_date=excluded.last_date,
                  row_count=excluded.row_count, updated_at=excluded.updated_at
                """,
                (dataset, ref, field, name, unit, attrs, stat[0], stat[1], count, now_str()),
            )
        conn.execute(
            "UPDATE datasets SET updated_at=? WHERE key=?",
            (now_str(), dataset),
        )
        return len(rows)

    def upsert_series(
        self,
        dataset: str,
        ref: str,
        df: pd.DataFrame,
        fields: list[str],
        *,
        name: str = "",
        unit: str = "",
        meta: dict[str, Any] | None = None,
    ) -> int:
        rows = self._series_rows(dataset, ref, df, fields)
        if not rows:
            return 0
        with db.transaction(self.path) as conn:
            return self._write_series(
                conn, dataset, ref, rows, fields, name=name, unit=unit, meta=meta
            )

    def replace_series(
        self,
        dataset: str,
        ref: str,
        df: pd.DataFrame,
        fields: list[str],
        *,
        name: str = "",
        unit: str = "",
        meta: dict[str, Any] | None = None,
    ) -> int:
        """重算派生序列：清空旧观测与写入新口径在同一事务内完成。

        仅用于可再生的派生数据（如 ERP 历史）。原始观测不得调用本方法。
        删除与写入必须原子：否则中途失败会留下空表，把旧口径也一起丢掉。
        """
        rows = self._series_rows(dataset, ref, df, fields)
        if not rows:
            return 0
        with db.transaction(self.path) as conn:
            conn.execute("DELETE FROM observations WHERE dataset=? AND ref=?", (dataset, ref))
            conn.execute("DELETE FROM series_meta WHERE dataset=? AND ref=?", (dataset, ref))
            return self._write_series(
                conn, dataset, ref, rows, fields, name=name, unit=unit, meta=meta
            )

    def load_series(
        self,
        dataset: str,
        ref: str | None = None,
        fields: list[str] | None = None,
        start: str | None = None,
        end: str | None = None,
        *,
        with_release: bool = False,
        include_release_raw: bool = False,
        refs: Iterable[str] | None = None,
    ) -> pd.DataFrame:
        columns = "dataset,ref,date,field,value"
        if with_release:
            # available_date 是研究层唯一该用的时点：低频数据取发布日，
            # 其余取观测日（NULL 兼容存量行）。
            if include_release_raw:
                # 原始 release_date 可为 NULL；PIT 视图据此区分“已标注实际可用日”
                # 与“未标注”，不能把 NULL 的 available_date 误当真实可用日。
                columns += ",release_date,COALESCE(release_date,date) AS available_date"
            else:
                columns += ",COALESCE(release_date,date) AS available_date"
        sql = f"SELECT {columns} FROM observations WHERE dataset=?"
        args: list[Any] = [dataset]
        ref_list: list[str] | None = None
        if refs is not None:
            ref_list = list(dict.fromkeys(str(item) for item in refs))
            if not ref_list:
                sql += " AND 1=0"
            else:
                sql += " AND ref IN ({})".format(",".join("?" for _ in ref_list))
                args.extend(ref_list)
        elif ref is not None:
            sql += " AND ref=?"
            args.append(ref)
        if ref_list is not None and ref is not None and ref not in ref_list:
            sql += " AND 1=0"
        if fields:
            sql += " AND field IN ({})".format(",".join("?" for _ in fields))
            args.extend(fields)
        if start:
            sql += " AND date>=?"
            args.append(str(start)[:10])
        if end:
            sql += " AND date<=?"
            args.append(str(end)[:10])
        sql += " ORDER BY date, ref, field"
        with read_scope(self.path, self.readonly, concurrent=self.concurrent_reads) as conn:
            out = pd.read_sql_query(sql, conn, params=args)
        if out.empty:
            empty = ["dataset", "ref", "date", "field", "value"]
            if with_release:
                if include_release_raw:
                    empty.append("release_date")
                empty.append("available_date")
            return pd.DataFrame(columns=empty)
        out["date"] = pd.to_datetime(out["date"])
        if with_release:
            if include_release_raw:
                out["release_date"] = pd.to_datetime(out["release_date"])
            out["available_date"] = pd.to_datetime(out["available_date"])
        return out

    def load_frame(
        self,
        dataset: str,
        ref: str = "",
        fields: list[str] | None = None,
        start: str | None = None,
        end: str | None = None,
    ) -> pd.DataFrame:
        long = self.load_series(dataset, ref=ref, fields=fields, start=start, end=end)
        if long.empty:
            return pd.DataFrame()
        out = long.pivot_table(index="date", columns="field", values="value", aggfunc="last").sort_index()
        return out

    def load_wide(
        self,
        dataset: str,
        field: str,
        start: str | None = None,
        end: str | None = None,
    ) -> pd.DataFrame:
        long = self.load_series(dataset, fields=[field], start=start, end=end)
        if long.empty:
            return pd.DataFrame()
        return long.pivot_table(index="date", columns="ref", values="value", aggfunc="last").sort_index()

    def series_names(self, dataset: str) -> dict[str, str]:
        with read_scope(self.path, self.readonly, concurrent=self.concurrent_reads) as conn:
            rows = conn.execute(
                "SELECT ref, MAX(name) AS name FROM series_meta WHERE dataset=? GROUP BY ref",
                (dataset,),
            ).fetchall()
        return {str(r["ref"]): str(r["name"] or "") for r in rows}

    def series_meta_map(self, dataset: str) -> dict[str, dict[str, dict[str, Any]]]:
        """按 ref/field 返回 series_meta 元数据（名称、覆盖区间与行数）。"""
        with read_scope(self.path, self.readonly, concurrent=self.concurrent_reads) as conn:
            rows = conn.execute(
                "SELECT ref,field,name,unit,first_date,last_date,row_count "
                "FROM series_meta WHERE dataset=? ORDER BY ref,field",
                (dataset,),
            ).fetchall()
        out: dict[str, dict[str, dict[str, Any]]] = {}
        for row in rows:
            out.setdefault(str(row["ref"]), {})[str(row["field"])] = {
                "name": str(row["name"] or ""),
                "unit": str(row["unit"] or ""),
                "first_date": row["first_date"],
                "last_date": row["last_date"],
                "row_count": int(row["row_count"] or 0),
            }
        return out

    def series_field_names(self, dataset: str) -> dict[str, dict[str, str]]:
        """按 ref/field 返回 series_meta 名称，便于识别任一字段的代理前缀。"""
        return {
            ref: {field: str(meta.get("name") or "") for field, meta in fields.items()}
            for ref, fields in self.series_meta_map(dataset).items()
        }

    def delete_observations_range(
        self,
        dataset: str,
        ref: str,
        start: str,
        end: str,
        *,
        rename: str | None = None,
    ) -> dict[str, Any]:
        """删除指定 dataset/ref/日期范围内的观测，并可选重命名该序列。

        返回删除行数、实际删除日期范围与剩余行数/日期范围；删除后重建
        series_meta 统计。重复执行同一范围时 deleted_rows=0。
        """
        start_text, end_text = str(start)[:10], str(end)[:10]
        with db.transaction(self.path) as conn:
            stat = conn.execute(
                "SELECT COUNT(*), MIN(date), MAX(date) FROM observations "
                "WHERE dataset=? AND ref=? AND date>=? AND date<=?",
                (dataset, ref, start_text, end_text),
            ).fetchone()
            deleted_rows = int(stat[0] or 0)
            deleted_first, deleted_last = stat[1], stat[2]
            if deleted_rows:
                conn.execute(
                    "DELETE FROM observations WHERE dataset=? AND ref=? AND date>=? AND date<=?",
                    (dataset, ref, start_text, end_text),
                )
            if rename is not None:
                conn.execute(
                    "UPDATE series_meta SET name=? WHERE dataset=? AND ref=?",
                    (rename, dataset, ref),
                )
        if deleted_rows:
            db.rebuild_series_meta(self.path)
        with read_scope(self.path, self.readonly, concurrent=self.concurrent_reads) as conn:
            remain = conn.execute(
                "SELECT COUNT(*), MIN(date), MAX(date) FROM observations WHERE dataset=? AND ref=?",
                (dataset, ref),
            ).fetchone()
        return {
            "dataset": dataset,
            "ref": ref,
            "start": start_text,
            "end": end_text,
            "deleted_rows": deleted_rows,
            "deleted_first": deleted_first,
            "deleted_last": deleted_last,
            "remaining_rows": int(remain[0] or 0),
            "remaining_first": remain[1],
            "remaining_last": remain[2],
        }

    def delete_observations_dates(
        self,
        dataset: str,
        selections: dict[str, list[str]],
    ) -> dict[str, Any]:
        """按 ref -> dates 批量删除观测（单事务），并重建 series_meta 统计。"""
        per_ref: dict[str, dict[str, Any]] = {}
        total = 0
        with db.transaction(self.path) as conn:
            for ref in sorted(selections):
                dates = sorted({str(d)[:10] for d in selections[ref] if d})
                if not dates:
                    continue
                placeholders = ",".join("?" for _ in dates)
                stat = conn.execute(
                    f"SELECT COUNT(*), MIN(date), MAX(date) FROM observations "
                    f"WHERE dataset=? AND ref=? AND date IN ({placeholders})",
                    (dataset, ref, *dates),
                ).fetchone()
                rows = int(stat[0] or 0)
                if not rows:
                    continue
                conn.execute(
                    f"DELETE FROM observations WHERE dataset=? AND ref=? AND date IN ({placeholders})",
                    (dataset, ref, *dates),
                )
                per_ref[ref] = {
                    "rows": rows,
                    "dates": dates,
                    "first_date": stat[1],
                    "last_date": stat[2],
                }
                total += rows
        if total:
            db.rebuild_series_meta(self.path)
        all_dates = [d for item in per_ref.values() for d in item["dates"]]
        return {
            "dataset": dataset,
            "deleted_rows": total,
            "refs": sorted(per_ref),
            "first_date": min(all_dates) if all_dates else None,
            "last_date": max(all_dates) if all_dates else None,
            "per_ref": per_ref,
        }

    def upsert_nt_holders(
        self,
        df: pd.DataFrame,
        *,
        replace: bool = False,
        replace_keys: set[tuple[str, str]] | None = None,
    ) -> int:
        """写入报告期十大持有人；整期替换必须显式指定 replace/replace_keys。

        replace=True 替换 df 中出现的全部 (code, period)；replace_keys 只替换调用方
        校验为完整响应的报告期。删除与写入在同一事务内完成，失败整体回滚。
        """
        if df is None or df.empty:
            return 0
        rows = [
            (
                str(r.get("code", "")), str(r.get("period", "")), str(r.get("holder", "")),
                float(r.get("shares", 0) or 0),
                None if pd.isna(r.get("pct")) else float(r.get("pct")),
                str(r.get("group", "")),
            )
            for _, r in df.iterrows()
        ]
        keys_to_replace: set[tuple[str, str]] = set()
        if replace:
            keys_to_replace.update((row[0], row[1]) for row in rows)
        if replace_keys:
            keys_to_replace.update((str(c), str(p)) for c, p in replace_keys)
        with db.transaction(self.path) as conn:
            if keys_to_replace:
                conn.executemany(
                    "DELETE FROM nt_holders WHERE code=? AND period=?",
                    sorted(keys_to_replace),
                )
            conn.executemany(
                "INSERT OR REPLACE INTO nt_holders(code,period,holder,shares,pct,grp) VALUES(?,?,?,?,?,?)",
                rows,
            )
        return len(rows)

    def load_nt_holders(self) -> pd.DataFrame:
        with read_scope(self.path, self.readonly, concurrent=self.concurrent_reads) as conn:
            rows = conn.execute(
                'SELECT code,period,holder,shares,pct,grp AS "group" FROM nt_holders ORDER BY period, code'
            ).fetchall()
        return pd.DataFrame([dict(r) for r in rows])

    def nt_holders_summary(self) -> dict[str, Any]:
        """定期报告持仓的轻量统计；nt_holders 不在 observations 目录中，质量检查需单独读取。"""
        with read_scope(self.path, self.readonly, concurrent=self.concurrent_reads) as conn:
            row = conn.execute(
                "SELECT COUNT(*), COUNT(DISTINCT code), MIN(period), MAX(period) FROM nt_holders"
            ).fetchone()
        return {
            "rows": int(row[0] or 0),
            "refs": int(row[1] or 0),
            "first_period": row[2],
            "last_period": row[3],
        }

    def upsert_etf_catalog(self, rows: list[dict[str, Any]]) -> int:
        """写入/更新 ETF 目录；tracking 为空时保留已有值，避免一次抓取失败抹掉映射。"""
        if not rows:
            return 0
        payload = [
            (
                str(r.get("code", "")),
                str(r.get("name", "")),
                str(r.get("market", "")),
                str(r.get("tracking", "")),
                now_str(),
            )
            for r in rows
            if r.get("code")
        ]
        with db.transaction(self.path) as conn:
            conn.executemany(
                """
                INSERT INTO etf_catalog(code,name,market,tracking,updated_at) VALUES(?,?,?,?,?)
                ON CONFLICT(code) DO UPDATE SET
                  name=CASE WHEN excluded.name<>'' THEN excluded.name ELSE etf_catalog.name END,
                  market=CASE WHEN excluded.market<>'' THEN excluded.market ELSE etf_catalog.market END,
                  tracking=CASE WHEN excluded.tracking<>'' THEN excluded.tracking ELSE etf_catalog.tracking END,
                  updated_at=excluded.updated_at
                """,
                payload,
            )
        return len(payload)

    def load_etf_catalog(self) -> pd.DataFrame:
        with read_scope(self.path, self.readonly, concurrent=self.concurrent_reads) as conn:
            rows = conn.execute(
                "SELECT code,name,market,tracking FROM etf_catalog ORDER BY code"
            ).fetchall()
        return pd.DataFrame([dict(r) for r in rows], columns=["code", "name", "market", "tracking"])

    def missing_tracking_codes(self, limit: int) -> list[str]:
        with read_scope(self.path, self.readonly, concurrent=self.concurrent_reads) as conn:
            rows = conn.execute(
                "SELECT code FROM etf_catalog WHERE tracking='' ORDER BY code LIMIT ?",
                (int(limit),),
            ).fetchall()
        return [str(r["code"]) for r in rows]

    def upsert_fund_catalog(self, rows: list[dict[str, Any]]) -> int:
        """写入场外基金目录（代码/名称/类型/份额归并键）；空名称不覆盖已有值。"""
        if not rows:
            return 0
        payload = [
            (
                str(r.get("code", "")),
                str(r.get("name", "")),
                str(r.get("type", "")),
                str(r.get("base", "")),
                now_str(),
            )
            for r in rows
            if r.get("code")
        ]
        with db.transaction(self.path) as conn:
            conn.executemany(
                """
                INSERT INTO fund_catalog(code,name,type,base,updated_at) VALUES(?,?,?,?,?)
                ON CONFLICT(code) DO UPDATE SET
                  name=CASE WHEN excluded.name<>'' THEN excluded.name ELSE fund_catalog.name END,
                  type=CASE WHEN excluded.type<>'' THEN excluded.type ELSE fund_catalog.type END,
                  base=CASE WHEN excluded.base<>'' THEN excluded.base ELSE fund_catalog.base END,
                  updated_at=excluded.updated_at
                """,
                payload,
            )
        return len(payload)

    def load_fund_catalog(self) -> pd.DataFrame:
        with read_scope(self.path, self.readonly, concurrent=self.concurrent_reads) as conn:
            rows = conn.execute(
                "SELECT code,name,type,base FROM fund_catalog ORDER BY code"
            ).fetchall()
        return pd.DataFrame([dict(r) for r in rows], columns=["code", "name", "type", "base"])

    def pending_codes(self, dataset: str, target_period: str | None) -> list[str]:
        """待抓清单：目录中无记录，或该数据集最新期早于目标期的代码。

        target_period 为 None 时只补完全没有记录的基金；给出目标期时，
        已披露新期但库内仍是旧期的基金会重新进入清单，形成可恢复的抓取进度。
        排序按“最近失败 -> 从未尝试 -> 最久未尝试”推进：失败/空页的基金必须
        优先重试，否则它们按 last_at 排到队尾，每轮都被 max_fetch 截断，
        形成永远补不齐的尾部缺口。
        """
        sql = """
        SELECT f.code FROM fund_catalog f
        LEFT JOIN (
          SELECT ref, MAX(date) AS last FROM observations WHERE dataset=? GROUP BY ref
        ) o ON o.ref=f.code
        LEFT JOIN (
          SELECT fl.ref, fl.status, fl.at AS last_at
          FROM fetch_log fl JOIN (
            SELECT ref, MAX(id) AS id FROM fetch_log WHERE dataset=? GROUP BY ref
          ) m ON m.id=fl.id
        ) l ON l.ref=f.code
        WHERE o.last IS NULL
        """
        args: list[Any] = [dataset, dataset]
        if target_period:
            sql += " OR o.last < ?"
            args.append(str(target_period)[:10])
        sql += (
            " ORDER BY CASE WHEN l.status='failed' THEN 0"
            " WHEN l.last_at IS NULL THEN 1 ELSE 2 END, l.last_at, f.code"
        )
        with read_scope(self.path, self.readonly, concurrent=self.concurrent_reads) as conn:
            rows = conn.execute(sql, args).fetchall()
        return [str(r["code"]) for r in rows]

    def latest_dates(self, dataset: str) -> dict[str, str]:
        """每个标的的最后观测日期；用于按标的检查缺口而不是只看数据集水位。"""
        with read_scope(self.path, self.readonly, concurrent=self.concurrent_reads) as conn:
            rows = conn.execute(
                "SELECT ref, MAX(date) AS last FROM observations WHERE dataset=? GROUP BY ref",
                (dataset,),
            ).fetchall()
        return {str(r["ref"]): str(r["last"]) for r in rows if r["last"]}

    def refs_missing_period(self, dataset: str, period: str) -> list[str]:
        """有前后期数据但缺指定报告期的标的，用于回补单个报告期缺口。

        只考虑在该期之前和之后都已有观测的标的：新成立/已清盘的基金本来
        就没有这一期，不属于可回补的缺口。
        """
        p = str(period)[:10]
        with read_scope(self.path, self.readonly, concurrent=self.concurrent_reads) as conn:
            rows = conn.execute(
                """
                SELECT DISTINCT a.ref FROM observations a
                WHERE a.dataset=? AND a.date < ?
                  AND EXISTS (
                    SELECT 1 FROM observations b
                    WHERE b.dataset=a.dataset AND b.ref=a.ref AND b.date > ?
                  )
                  AND NOT EXISTS (
                    SELECT 1 FROM observations c
                    WHERE c.dataset=a.dataset AND c.ref=a.ref AND c.date=?
                  )
                ORDER BY a.ref
                """,
                (dataset, p, p, p),
            ).fetchall()
        return [str(r["ref"]) for r in rows]

    def upsert_stock_industry(self, rows: list[dict[str, Any]]) -> int:
        """写入股票到申万一级行业的映射；名称随行业成分同步更新。"""
        if not rows:
            return 0
        payload = [
            (
                str(r.get("stock", "")),
                str(r.get("name", "")),
                str(r.get("industry", "")),
                str(r.get("industry_name", "")),
                now_str(),
            )
            for r in rows
            if r.get("stock")
        ]
        with db.transaction(self.path) as conn:
            conn.executemany(
                """
                INSERT INTO stock_industry(stock,name,industry,industry_name,updated_at)
                VALUES(?,?,?,?,?)
                ON CONFLICT(stock) DO UPDATE SET
                  name=excluded.name, industry=excluded.industry,
                  industry_name=excluded.industry_name, updated_at=excluded.updated_at
                """,
                payload,
            )
        return len(payload)

    def load_stock_industry(self) -> pd.DataFrame:
        with read_scope(self.path, self.readonly, concurrent=self.concurrent_reads) as conn:
            rows = conn.execute(
                "SELECT stock,name,industry,industry_name FROM stock_industry ORDER BY stock"
            ).fetchall()
        return pd.DataFrame(
            [dict(r) for r in rows], columns=["stock", "name", "industry", "industry_name"]
        )

    def fund_codes_missing_period(self, dataset: str, period: str) -> list[str]:
        """目录中在指定报告期没有记录的代码，用于历史回溯的幂等进度。"""
        with read_scope(self.path, self.readonly, concurrent=self.concurrent_reads) as conn:
            rows = conn.execute(
                """
                SELECT f.code FROM fund_catalog f
                WHERE NOT EXISTS (
                  SELECT 1 FROM observations o
                  WHERE o.dataset=? AND o.ref=f.code AND o.date=?
                )
                ORDER BY f.code
                """,
                (dataset, str(period)[:10]),
            ).fetchall()
        return [str(r["code"]) for r in rows]

    def refs_with_data(self, dataset: str, start: str, end: str) -> set[str]:
        """区间内已有观测的 ref 集合：长历史按年回溯的幂等进度依据。

        一次请求覆盖一整年的报告期，所以进度不能按报告期记，必须按年判断
        “这批代码在该年是否已经抓过”。
        """
        with read_scope(self.path, self.readonly, concurrent=self.concurrent_reads) as conn:
            rows = conn.execute(
                "SELECT DISTINCT ref FROM observations WHERE dataset=? AND date>=? AND date<=?",
                (dataset, str(start)[:10], str(end)[:10]),
            ).fetchall()
        return {str(r["ref"]) for r in rows}

    def available_dates(self, dataset: str) -> list[str]:
        with read_scope(self.path, self.readonly, concurrent=self.concurrent_reads) as conn:
            rows = conn.execute(
                "SELECT DISTINCT date FROM observations WHERE dataset=? ORDER BY date", (dataset,)
            ).fetchall()
        return [str(r[0]) for r in rows]

    def prune_series(self, dataset: str, keep: int) -> int:
        """只保留最近 keep 个报告期，返回删除的观测行数。

        只按标准季末（03-31/06-30/09-30/12-31）计数：转型基金会披露 2025-11-05
        这类临时报告期，若把它们算进期数，会把真正的季报挤掉。
        """
        if keep <= 0:
            return 0
        dates = [d for d in self.available_dates(dataset) if str(d)[5:] in ("03-31", "06-30", "09-30", "12-31")]
        if len(dates) <= keep:
            return 0
        with db.transaction(self.path) as conn:
            cursor = conn.execute(
                "DELETE FROM observations WHERE dataset=? AND date < ?", (dataset, dates[-keep])
            )
            removed = int(cursor.rowcount or 0)
        if removed:
            db.rebuild_series_meta(self.path)
        return removed

    def delete_periods(self, dataset: str, dates: list[str], *, ref_suffix: str = "") -> int:
        """删除指定报告期的观测（可按 ref 后缀限定口径），返回删除行数。

        用于可重算派生层的“整期替换”：否则只会 upsert，重算后消失或跌破
        阈值的旧行会一直留在库里。原始观测不得调用本方法。
        """
        clean = sorted({str(d)[:10] for d in dates if d})
        if not clean:
            return 0
        sql = "DELETE FROM observations WHERE dataset=? AND date IN ({})".format(
            ",".join("?" for _ in clean)
        )
        args: list[Any] = [dataset, *clean]
        if ref_suffix:
            sql += " AND ref LIKE ?"
            args.append(f"%{ref_suffix}")
        with db.transaction(self.path) as conn:
            cursor = conn.execute(sql, args)
            removed = int(cursor.rowcount or 0)
        if removed:
            db.rebuild_series_meta(self.path)
        return removed

    def confirmed_skipped_refs(self, dataset: str, period: str, min_count: int = 2) -> set[str]:
        """连续至少 min_count 次空页才永久跳过，避免把限流空页误判成“无数据”。

        第一次空页仍写入 skipped 日志，但下一轮会重新尝试；只有同一标的、同一
        报告期累计出现 min_count 次 skipped 后才不再抓取。
        """
        with read_scope(self.path, self.readonly, concurrent=self.concurrent_reads) as conn:
            rows = conn.execute(
                "SELECT ref FROM fetch_log WHERE dataset=? AND status='skipped' AND message=? "
                "GROUP BY ref HAVING COUNT(*) >= ?",
                (dataset, str(period)[:10], max(1, int(min_count))),
            ).fetchall()
        return {str(r["ref"]) for r in rows}

    def stock_industry_updated_at(self) -> str | None:
        with read_scope(self.path, self.readonly, concurrent=self.concurrent_reads) as conn:
            row = conn.execute("SELECT MAX(updated_at) FROM stock_industry").fetchone()
        return str(row[0]) if row and row[0] else None

    def latest_date(self, dataset: str, ref: str | None = None) -> str | None:
        sql = "SELECT MAX(date) FROM observations WHERE dataset=?"
        args: list[Any] = [dataset]
        if ref is not None:
            sql += " AND ref=?"
            args.append(ref)
        with read_scope(self.path, self.readonly, concurrent=self.concurrent_reads) as conn:
            row = conn.execute(sql, args).fetchone()
        return str(row[0]) if row and row[0] else None

    def list_datasets(self) -> list[DatasetInfo]:
        sql = """
        SELECT d.key,d.title,d.kind,d.provider,d.source,d.endpoint,d.frequency,d.notes,d.updated_at,
               COALESCE(SUM(s.row_count),0) AS rows,
               COUNT(DISTINCT NULLIF(s.ref,'')) AS refs,
               COUNT(s.field) AS fields,
               MIN(s.first_date) AS first_date,
               MAX(s.last_date) AS last_date
        FROM datasets d LEFT JOIN series_meta s ON s.dataset=d.key
        GROUP BY d.key ORDER BY d.key
        """
        with read_scope(self.path, self.readonly, concurrent=self.concurrent_reads) as conn:
            rows = conn.execute(sql).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["rows"] = int(d.get("rows") or 0)
            d["refs"] = int(d.get("refs") or 0)
            d["fields"] = int(d.get("fields") or 0)
            out.append(DatasetInfo(**d))
        return out

    def latest_field_map(self) -> dict[str, dict[str, dict[str, tuple[str, Any]]]]:
        """全库最新观测：{dataset: {ref: {field: (date, value)}}}。

        series_meta 维护每个系列的最后日期，按主键点查即可拿到最新值；
        一次查询覆盖全部数据集，避免逐标的 MAX(date) 子查询的 N+1 扫描。
        """
        with read_scope(self.path, self.readonly, concurrent=self.concurrent_reads) as conn:
            rows = conn.execute(
                """
                SELECT s.dataset,s.ref,s.field,s.last_date,o.value
                FROM series_meta s JOIN observations o
                  ON o.dataset=s.dataset AND o.ref=s.ref AND o.date=s.last_date AND o.field=s.field
                """
            ).fetchall()
        out: dict[str, dict[str, dict[str, tuple[str, Any]]]] = {}
        for row in rows:
            out.setdefault(str(row["dataset"]), {}).setdefault(str(row["ref"]), {})[
                str(row["field"])
            ] = (str(row["last_date"]), row["value"])
        return out

    def coverage_map(self) -> dict[str, dict[str, dict[str, Any]]]:
        """按 dataset/ref 汇总系列覆盖：{dataset: {ref: {rows,first_date,last_date,fields}}}。"""
        with read_scope(self.path, self.readonly, concurrent=self.concurrent_reads) as conn:
            rows = conn.execute(
                """
                SELECT dataset,ref,SUM(row_count) AS rows,MIN(first_date) AS first_date,
                       MAX(last_date) AS last_date,COUNT(*) AS fields
                FROM series_meta GROUP BY dataset,ref
                """
            ).fetchall()
        out: dict[str, dict[str, dict[str, Any]]] = {}
        for row in rows:
            out.setdefault(str(row["dataset"]), {})[str(row["ref"])] = {
                "rows": int(row["rows"] or 0),
                "first_date": row["first_date"],
                "last_date": row["last_date"],
                "fields": int(row["fields"] or 0),
            }
        return out

    def latest_failed_refs(self, dataset: str) -> set[str]:
        """最近一次抓取仍为失败的标的；用于成功抓取后清除历史失败状态。"""
        with read_scope(self.path, self.readonly, concurrent=self.concurrent_reads) as conn:
            rows = conn.execute(
                """
                SELECT f.ref FROM fetch_log f JOIN (
                  SELECT ref, MAX(id) AS id FROM fetch_log WHERE dataset=? GROUP BY ref
                ) latest ON latest.id=f.id
                WHERE f.status='failed' AND f.ref<>''
                """,
                (dataset,),
            ).fetchall()
        return {str(r["ref"]) for r in rows}

    def fetch_status_for(self, dataset: str, ref: str) -> dict[str, Any] | None:
        """指定 dataset+ref 的最新一条抓取状态；用于清理旧日志键残留。"""
        with read_scope(self.path, self.readonly, concurrent=self.concurrent_reads) as conn:
            row = conn.execute(
                "SELECT dataset,ref,status,message,at FROM fetch_log "
                "WHERE dataset=? AND ref=? ORDER BY id DESC LIMIT 1",
                (dataset, ref),
            ).fetchone()
        return dict(row) if row else None

    def latest_failed_entries(self) -> list[dict[str, Any]]:
        """每个 dataset+ref 最近一次状态为 failed 的记录，用于定向重试。"""
        with read_scope(self.path, self.readonly, concurrent=self.concurrent_reads) as conn:
            rows = conn.execute(
                """
                SELECT f.dataset, f.ref, f.message, f.at
                FROM fetch_log f JOIN (
                  SELECT dataset, ref, MAX(id) AS id FROM fetch_log GROUP BY dataset, ref
                ) latest ON latest.id=f.id
                WHERE f.status='failed'
                ORDER BY f.at DESC, f.dataset, f.ref
                """
            ).fetchall()
        return [dict(row) for row in rows]

    def latest_fetch_status(self) -> dict[str, dict[str, Any]]:
        with read_scope(self.path, self.readonly, concurrent=self.concurrent_reads) as conn:
            rows = conn.execute(
                """
                SELECT f.dataset,f.ref,f.status,f.message,f.at,f.run_id
                FROM fetch_log f JOIN (
                  SELECT dataset,ref,MAX(id) AS id FROM fetch_log GROUP BY dataset,ref
                ) latest ON latest.id=f.id
                ORDER BY f.id DESC
                """
            ).fetchall()
        result: dict[str, dict[str, Any]] = {}
        for row in rows:
            item = dict(row)
            dataset = str(item["dataset"])
            # 同一数据集任一标的最近失败，都不能被另一标的的成功掩盖。
            if dataset not in result or item["status"] == "failed":
                result[dataset] = item
        return result

    def log_fetch(self, dataset: str, ref: str, status: str, message: str = "", run_id: str = "") -> None:
        with db.transaction(self.path) as conn:
            conn.execute(
                "INSERT INTO fetch_log(dataset,ref,status,message,at,run_id) VALUES(?,?,?,?,?,?)",
                (dataset, ref, status, message[:500], now_str(), run_id),
            )

    def fetch_log(self, limit: int = 200) -> list[dict[str, Any]]:
        with read_scope(self.path, self.readonly, concurrent=self.concurrent_reads) as conn:
            rows = conn.execute(
                "SELECT dataset,ref,status,message,at,run_id FROM fetch_log ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    def prune_fetch_log(
        self,
        keep: int,
        *,
        dataset: str | None = None,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        """按 dataset+ref 保留最近 keep 条 fetch_log，只删历史行。

        不按数据集整体裁剪：同一数据集的多个标的各自维护最新状态，
        整体裁剪会让高频标的把其他标的的最新记录挤掉，source_health 失真。
        ref 为空的数据集级日志本身就是一个分组，等价于按数据集保留。
        """
        limit = int(keep)
        if limit < 1:
            raise ValueError("fetch_log 保留条数必须 ≥ 1，否则会删掉最新抓取状态")
        where = " WHERE dataset=?" if dataset else ""
        args: tuple[Any, ...] = (dataset,) if dataset else ()

        def groups(conn: sqlite3.Connection) -> list[tuple[str, str, int]]:
            rows = conn.execute(
                f"SELECT dataset,ref,COUNT(*) AS n FROM fetch_log{where} GROUP BY dataset,ref",
                args,
            ).fetchall()
            return [(str(r["dataset"]), str(r["ref"]), int(r["n"])) for r in rows]

        before: dict[str, int] = {}
        deleted_by_dataset: dict[str, int] = {}
        if dry_run:
            with read_scope(self.path, readonly=True) as conn:
                current = groups(conn)
            for name, _ref, count in current:
                before[name] = before.get(name, 0) + count
                removed = max(0, count - limit)
                if removed:
                    deleted_by_dataset[name] = deleted_by_dataset.get(name, 0) + removed
        else:
            with db.transaction(self.path) as conn:
                for name, ref, count in groups(conn):
                    before[name] = before.get(name, 0) + count
                    if count <= limit:
                        continue
                    cursor = conn.execute(
                        """
                        DELETE FROM fetch_log
                        WHERE dataset=? AND ref=? AND id NOT IN (
                          SELECT id FROM fetch_log
                          WHERE dataset=? AND ref=? ORDER BY id DESC LIMIT ?
                        )
                        """,
                        (name, ref, name, ref, limit),
                    )
                    removed = int(cursor.rowcount or 0)
                    if removed:
                        deleted_by_dataset[name] = deleted_by_dataset.get(name, 0) + removed
        detail = {
            name: {
                "before": total,
                "after": total - deleted_by_dataset.get(name, 0),
                "deleted": deleted_by_dataset.get(name, 0),
            }
            for name, total in before.items()
        }
        return {
            "keep": limit,
            "dataset": dataset,
            "dry_run": dry_run,
            "datasets": detail,
            "deleted": sum(item["deleted"] for item in detail.values()),
        }

    def backup(self, dest: Path | str) -> Path:
        return db.backup(self.path, dest)

    def integrity_check(self) -> bool:
        return db.integrity_check(self.path)


_PAYLOAD_CACHE: OrderedDict[tuple[str, str], tuple[str, dict[str, Any]]] = OrderedDict()
_PAYLOAD_CACHE_LOCK = threading.Lock()
_PAYLOAD_CACHE_LIMIT = 128


def _load_payload(text: str) -> dict[str, Any]:
    """JSON 解析入口；缓存命中时不会被调用（测试用它统计解析次数）。"""
    return json.loads(text)


def _cached_payload(path: Path, key: str, text: str) -> dict[str, Any]:
    """进程内缓存 artifact payload 的解析结果，按原始 JSON 文本失效。

    比 mtime 更可靠：同一秒内的同尺寸改写、WAL checkpoint 都不会造成陈旧命中；
    artifact 一旦重写，文本必然不同，下一次读取自动重新解析。
    """
    cache_key = (str(path.resolve()), key)
    with _PAYLOAD_CACHE_LOCK:
        hit = _PAYLOAD_CACHE.get(cache_key)
        if hit is not None and hit[0] == text:
            _PAYLOAD_CACHE.move_to_end(cache_key)
            return hit[1]
        _PAYLOAD_CACHE.pop(cache_key, None)
    value = _load_payload(text)
    with _PAYLOAD_CACHE_LOCK:
        _PAYLOAD_CACHE[cache_key] = (text, value)
        _PAYLOAD_CACHE.move_to_end(cache_key)
        while len(_PAYLOAD_CACHE) > _PAYLOAD_CACHE_LIMIT:
            _PAYLOAD_CACHE.popitem(last=False)
    return value


class ArtifactStore:
    def __init__(
        self,
        path: Path | str | None = None,
        *,
        readonly: bool = False,
        keep_runs: int | None = None,
        concurrent_reads: bool = False,
    ) -> None:
        if keep_runs is not None and keep_runs < 1:
            raise ValueError("artifact_runs 保留条数必须 ≥ 1，否则会删掉当前 latest 产物")
        self.path = Path(path or DB)
        self.readonly = readonly
        self.keep_runs = None if keep_runs is None else int(keep_runs)
        self.concurrent_reads = concurrent_reads

    def put(
        self,
        name: str,
        payload: dict[str, Any],
        *,
        config_version: str,
        data_as_of: str | None,
        config_hash: str = "",
        engine_version: str = "",
    ) -> None:
        text = json.dumps(clean_json(payload), ensure_ascii=False, allow_nan=False)
        generated_at = str(payload.get("generated_at") or now_str())
        config_hash = config_hash or str(payload.get("config_hash") or "")
        engine_version = engine_version or str(payload.get("engine_version") or __version__)
        with db.transaction(self.path) as conn:
            conn.execute(
                """
                INSERT INTO artifacts(name,schema_version,config_version,config_hash,engine_version,
                                      data_as_of,generated_at,payload)
                VALUES(?,?,?,?,?,?,?,?)
                ON CONFLICT(name) DO UPDATE SET
                  schema_version=excluded.schema_version, config_version=excluded.config_version,
                  config_hash=excluded.config_hash, engine_version=excluded.engine_version,
                  data_as_of=excluded.data_as_of, generated_at=excluded.generated_at,
                  payload=excluded.payload
                """,
                (name, SCHEMA_VERSION, config_version, config_hash, engine_version, data_as_of, generated_at, text),
            )
            conn.execute(
                """
                INSERT INTO artifact_runs(name,schema_version,config_version,config_hash,engine_version,
                                          data_as_of,generated_at,payload)
                VALUES(?,?,?,?,?,?,?,?)
                """,
                (name, SCHEMA_VERSION, config_version, config_hash, engine_version, data_as_of, generated_at, text),
            )
            # 默认不限量：只有显式配置 retention.artifact_runs_per_name 才自动裁剪。
            if self.keep_runs is not None:
                self._prune_locked(conn, name, self.keep_runs)

    @staticmethod
    def _prune_locked(conn: sqlite3.Connection, name: str, keep: int) -> int:
        """在写入事务内裁剪某产物名的历史；永远保留最近 keep 条（含 latest）。"""
        cursor = conn.execute(
            """
            DELETE FROM artifact_runs
            WHERE name=? AND id NOT IN (
              SELECT id FROM artifact_runs WHERE name=? ORDER BY id DESC LIMIT ?
            )
            """,
            (name, name, keep),
        )
        return int(cursor.rowcount or 0)

    def prune_runs(self, keep: int | None = None, *, dry_run: bool = False) -> dict[str, Any]:
        """按产物名保留最近 keep 条 artifact_runs；返回每个名字的处理结果。

        只删除历史行，不改 artifacts 表，因此任何情况下都不会删除当前 latest 产物。
        keep 与实例配置都缺省时拒绝执行，避免误把全部历史清空。
        """
        limit = self.keep_runs if keep is None else keep
        if limit is None:
            raise ValueError(
                "未指定 artifact_runs 保留条数：请传 --keep N，"
                "或在 config.json 配置 retention.artifact_runs_per_name"
            )
        limit = int(limit)
        if limit < 1:
            raise ValueError("artifact_runs 保留条数必须 ≥ 1，否则会删掉当前 latest 产物")
        if dry_run:
            with read_scope(self.path, readonly=True) as conn:
                names = [str(r[0]) for r in conn.execute("SELECT DISTINCT name FROM artifact_runs ORDER BY name")]
                detail = {}
                for name in names:
                    total = int(
                        conn.execute("SELECT COUNT(*) FROM artifact_runs WHERE name=?", (name,)).fetchone()[0]
                    )
                    detail[name] = {
                        "before": total,
                        "after": min(total, limit),
                        "deleted": max(0, total - limit),
                    }
        else:
            with db.transaction(self.path) as conn:
                names = [str(r[0]) for r in conn.execute("SELECT DISTINCT name FROM artifact_runs ORDER BY name")]
                detail = {}
                for name in names:
                    before = int(
                        conn.execute("SELECT COUNT(*) FROM artifact_runs WHERE name=?", (name,)).fetchone()[0]
                    )
                    removed = self._prune_locked(conn, name, limit)
                    detail[name] = {"before": before, "after": before - removed, "deleted": removed}
        return {
            "keep": limit,
            "dry_run": dry_run,
            "names": detail,
            "deleted": sum(item["deleted"] for item in detail.values()),
        }

    def history(self, name: str, limit: int = 20) -> list[dict[str, Any]]:
        with read_scope(self.path, self.readonly, concurrent=self.concurrent_reads) as conn:
            rows = conn.execute(
                """
                SELECT id,name,schema_version,config_version,config_hash,engine_version,data_as_of,generated_at
                FROM artifact_runs WHERE name=? ORDER BY id DESC LIMIT ?
                """,
                (name, limit),
            ).fetchall()
        return [dict(row) for row in rows]

    def recent_daily_runs(self, name: str, limit: int = 12) -> list[dict[str, Any]]:
        """每个自然日只取最新一条历史（带 payload），最多 limit 天。

        决策快照只需要“每天最后一份”，在 SQL 里先聚合可避免把 3 倍候选的
        全量 payload 全部解析一遍。
        """
        with read_scope(self.path, self.readonly, concurrent=self.concurrent_reads) as conn:
            rows = conn.execute(
                """
                SELECT r.id,r.config_version,r.data_as_of,r.generated_at,r.payload
                FROM artifact_runs r
                JOIN (
                  SELECT MAX(id) AS id FROM artifact_runs
                  WHERE name=? GROUP BY substr(generated_at,1,10)
                ) latest ON latest.id=r.id
                ORDER BY r.generated_at DESC, r.id DESC LIMIT ?
                """,
                (name, max(1, int(limit))),
            ).fetchall()
        out: list[dict[str, Any]] = []
        for row in rows:
            try:
                payload = _cached_payload(self.path, f"run:{row['id']}", row["payload"])
            except (TypeError, ValueError):
                payload = {}
            out.append(
                {
                    "id": row["id"],
                    "config_version": row["config_version"],
                    "data_as_of": row["data_as_of"],
                    "generated_at": row["generated_at"],
                    "payload": payload,
                }
            )
        return out

    def get_run(self, run_id: int) -> dict[str, Any] | None:
        with read_scope(self.path, self.readonly, concurrent=self.concurrent_reads) as conn:
            row = conn.execute("SELECT payload FROM artifact_runs WHERE id=?", (run_id,)).fetchone()
        return dict(_cached_payload(self.path, f"run:{run_id}", row["payload"])) if row else None

    def get(self, name: str) -> dict[str, Any] | None:
        """读取当前产物。返回的顶层键可改，嵌套结构视为只读共享（不要原地修改）。"""
        with read_scope(self.path, self.readonly, concurrent=self.concurrent_reads) as conn:
            row = conn.execute("SELECT payload FROM artifacts WHERE name=?", (name,)).fetchone()
        return dict(_cached_payload(self.path, f"artifact:{name}", row["payload"])) if row else None

    def info(self, name: str) -> ArtifactInfo | None:
        with read_scope(self.path, self.readonly, concurrent=self.concurrent_reads) as conn:
            row = conn.execute(
                "SELECT name,schema_version,config_version,data_as_of,generated_at,config_hash,engine_version FROM artifacts WHERE name=?",
                (name,),
            ).fetchone()
        return ArtifactInfo(**dict(row)) if row else None

    def list(self) -> list[ArtifactInfo]:
        with read_scope(self.path, self.readonly, concurrent=self.concurrent_reads) as conn:
            rows = conn.execute(
                "SELECT name,schema_version,config_version,data_as_of,generated_at,config_hash,engine_version FROM artifacts ORDER BY name"
            ).fetchall()
        return [ArtifactInfo(**dict(r)) for r in rows]


class PortfolioStore:
    def __init__(
        self,
        path: Path | str | None = None,
        *,
        readonly: bool = False,
        concurrent_reads: bool = False,
    ) -> None:
        self.path = Path(path or DB)
        self.readonly = readonly
        self.concurrent_reads = concurrent_reads

    def transactions(self, conn: sqlite3.Connection | None = None) -> list[Transaction]:
        """读取全部交易；传 conn 时复用调用方事务，能看到该事务内未提交的写入。"""
        if conn is None:
            with read_scope(self.path, self.readonly, concurrent=self.concurrent_reads) as own_conn:
                return self.transactions(conn=own_conn)
        rows = conn.execute(
            "SELECT * FROM transactions ORDER BY COALESCE(seq, 9223372036854775807), date, created_at, id"
        ).fetchall()
        return [Transaction(**dict(r)) for r in rows]

    def add(self, tx: Transaction, conn=None) -> None:
        sql = """
            INSERT INTO transactions(id,date,side,code,market,name,bucket,shares,price,fee,note,created_at,seq)
            VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)
            """
        if conn is None:
            with db.transaction(self.path) as own_conn:
                self.add(tx, conn=own_conn)
            return
        row = conn.execute("SELECT COALESCE(MAX(seq),0)+1 FROM transactions").fetchone()
        seq = int(row[0])
        args = (
            tx.id, tx.date, tx.side, tx.code, tx.market, tx.name, tx.bucket,
            tx.shares, tx.price, tx.fee, tx.note, tx.created_at or now_str(), seq,
        )
        conn.execute(sql, args)

    def add_transaction(
        self,
        config: dict[str, Any] | None,
        *,
        side: str,
        code: Any,
        shares: float,
        price: float,
        fee: float = 0.0,
        date: str | None = None,
        name: str = "",
        market: Any = None,
        bucket: str = "",
        note: str = "",
    ) -> dict[str, Any]:
        """在单个写事务内完成“读账本 → 校验 → 写入”，失败整体回滚。"""
        with db.transaction(self.path) as conn:
            pf = ledger.portfolio_from_rows(
                [tx.to_dict() for tx in self.transactions(conn=conn)],
                self.cash(conn=conn),
            )
            tx = ledger.add_transaction(
                pf, config, side=side, code=code, shares=shares, price=price,
                fee=fee, date=date, name=name, market=market, bucket=bucket, note=note,
            )
            self.add(Transaction(**tx, created_at=now_str()), conn=conn)
        return tx

    def remove_transaction(self, ref: str, config: dict[str, Any] | None = None) -> dict[str, Any]:
        """在单个写事务内完成“读账本 → 校验删除 → 删除”，失败整体回滚。"""
        with db.transaction(self.path) as conn:
            pf = ledger.portfolio_from_rows(
                [tx.to_dict() for tx in self.transactions(conn=conn)],
                self.cash(conn=conn),
            )
            removed = ledger.remove_transaction(pf, ref, config)
            if self.delete_by_id(conn, removed["id"]) != 1:
                raise ledger.PortfolioError(f"交易记录已被其他操作修改：{ref}")
        return removed

    def remove(self, ref: str) -> Transaction:
        rows = self.transactions()
        target: Transaction | None = None
        for tx in rows:
            if tx.id == ref:
                target = tx
                break
        if target is None and str(ref).isdigit():
            idx = int(ref) - 1
            if 0 <= idx < len(rows):
                target = rows[idx]
        if target is None:
            raise ValueError(f"找不到交易记录：{ref}")
        with db.transaction(self.path) as conn:
            conn.execute("DELETE FROM transactions WHERE id=?", (target.id,))
        return target

    def cash(self, conn: sqlite3.Connection | None = None) -> float:
        """读取现金余额；传 conn 时复用调用方事务。"""
        if conn is None:
            with read_scope(self.path, self.readonly, concurrent=self.concurrent_reads) as own_conn:
                return self.cash(conn=own_conn)
        row = conn.execute("SELECT cash FROM account WHERE id=1").fetchone()
        return float(row["cash"]) if row else 0.0

    def account_state(self) -> dict[str, Any]:
        """现金余额及其最后更新时间；用于判断历史 as_of 现金是否可直接采用。"""
        with read_scope(self.path, self.readonly, concurrent=self.concurrent_reads) as conn:
            row = conn.execute("SELECT cash,updated_at FROM account WHERE id=1").fetchone()
        return {
            "cash": float(row["cash"]) if row else 0.0,
            "updated_at": str(row["updated_at"]) if row and row["updated_at"] else None,
        }

    def has_account(self) -> bool:
        """是否存在有效建账痕迹。

        旧库迁移可能插入 ``cash=0, updated_at=NULL`` 的占位行，不能视为用户建账。
        显式保存现金（包括 0）会更新 updated_at；正数余额本身也视为有效账户。
        """
        with read_scope(self.path, self.readonly, concurrent=self.concurrent_reads) as conn:
            row = conn.execute(
                "SELECT 1 FROM account WHERE id=1 AND (cash > 0 OR updated_at IS NOT NULL)"
            ).fetchone()
        return row is not None

    def set_cash(self, amount: float, conn: sqlite3.Connection | None = None) -> float:
        value = ledger.set_cash({"cash": 0.0}, amount)
        if conn is None:
            with db.transaction(self.path) as own_conn:
                self._write_cash(own_conn, value)
            return value
        self._write_cash(conn, value)
        return value

    @staticmethod
    def _write_cash(conn: sqlite3.Connection, amount: float) -> None:
        conn.execute(
            "INSERT INTO account(id,cash,updated_at) VALUES(1,?,?) "
            "ON CONFLICT(id) DO UPDATE SET cash=excluded.cash, updated_at=excluded.updated_at",
            (float(amount), now_str()),
        )

    def delete_by_id(self, conn: sqlite3.Connection, tx_id: str) -> int:
        """按 id 删除单条交易，返回 rowcount；不自行开事务也不提交。"""
        cursor = conn.execute("DELETE FROM transactions WHERE id=?", (tx_id,))
        return int(cursor.rowcount or 0)

    def quotes(self) -> dict[str, Quote]:
        with read_scope(self.path, self.readonly, concurrent=self.concurrent_reads) as conn:
            rows = conn.execute("SELECT * FROM quotes").fetchall()
        return {r["key"]: Quote(**dict(r)) for r in rows}

    def save_quotes(self, quotes: Iterable[Quote]) -> None:
        rows = [
            (q.key, q.code, q.market, q.name, q.price, q.pre_close, q.change_pct, q.pe_ttm, q.pb, q.updated_at or now_str())
            for q in quotes
        ]
        if not rows:
            return
        with db.transaction(self.path) as conn:
            conn.executemany(
                """
                INSERT INTO quotes(key,code,market,name,price,pre_close,change_pct,pe_ttm,pb,updated_at)
                VALUES(?,?,?,?,?,?,?,?,?,?)
                ON CONFLICT(key) DO UPDATE SET
                  code=excluded.code, market=excluded.market, name=excluded.name,
                  price=excluded.price, pre_close=excluded.pre_close, change_pct=excluded.change_pct,
                  pe_ttm=excluded.pe_ttm, pb=excluded.pb, updated_at=excluded.updated_at
                """,
                rows,
            )


class Store:
    """同一 DB 的三个门面。"""

    def __init__(
        self,
        path: Path | str | None = None,
        *,
        readonly: bool = False,
        keep_runs: int | None = None,
        concurrent_reads: bool = False,
    ) -> None:
        self.path = Path(path or DB)
        self.readonly = readonly
        self.concurrent_reads = concurrent_reads
        self.market = MarketStore(self.path, readonly=readonly, concurrent_reads=concurrent_reads)
        self.artifacts = ArtifactStore(
            self.path, readonly=readonly, keep_runs=keep_runs, concurrent_reads=concurrent_reads
        )
        self.portfolio = PortfolioStore(self.path, readonly=readonly, concurrent_reads=concurrent_reads)

    def init(self) -> None:
        self.market.init()

    def data_stamp(self) -> tuple[int, int, int, int]:
        """数据库内容版本；用于进程内读模型缓存失效。"""
        return db.data_stamp(self.path)

    def data_fingerprint(self, datasets: Iterable[str]) -> str:
        """输入数据指纹；用于在产物中区分数据修订和代码变更。"""
        return db.data_fingerprint(self.path, datasets)

    def verify_database(self, *, quick: bool = False, immutable: bool = True) -> dict:
        return db.verify_database(self.path, quick=quick, immutable=immutable)

    def vacuum(self) -> dict[str, int]:
        return db.vacuum(self.path)

    def rebuild_series_meta(self) -> dict:
        return db.rebuild_series_meta(self.path)

    def backup_to(self, dest: Path | None = None) -> Path:
        from compass.storage.export import backup

        return backup(self, dest)

    def export_csv(self, out_dir: Path | None = None, dataset: str | None = None) -> list[Path]:
        from compass.storage.export import export_csv

        return export_csv(self, out_dir, dataset)

    def export_json(self, out_dir: Path | None = None, name: str | None = None) -> list[Path]:
        from compass.storage.export import export_json

        return export_json(self, out_dir, name)

    def close(self) -> None:
        return None
