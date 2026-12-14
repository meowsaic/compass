"""报告与文档编排。"""
from __future__ import annotations

from pathlib import Path

from compass.config import Config
from compass.paths import ROOT
from compass.render import markdown
from compass.storage.repositories import Store


def dataset_doc_text(store: Store) -> str:
    """由数据库元数据生成数据集说明正文；校验与写入共用同一事实来源。"""
    rows = store.market.list_datasets()
    lines = [
        "# 数据集说明",
        "",
        "本文件由 `compass` 从 SQLite 元数据自动生成。",
        "",
        "| 数据集 | 类型 | 行数 | 标的数 | 起始 | 截止 | 更新时间 | 来源 |",
        "|---|---|---:|---:|---|---|---|---|",
    ]
    for d in rows:
        lines.append(
            f"| {d.key} | {d.kind} | {d.rows} | {d.refs} | {d.first_date or '—'} | "
            f"{d.last_date or '—'} | {d.updated_at or '—'} | {d.source or d.provider or '—'} |"
        )
    # nt_holders 是独立表，不在 observations 目录中；文档必须单独列出，
    # 否则“文档与元数据一致”会在遗漏它的前提下自证通过。
    if not any(d.key == "nt_holders" for d in rows):
        hold = store.market.nt_holders_summary()
        lines.append(
            f"| nt_holders | input | {hold['rows']} | {hold['refs']} | {hold['first_period'] or '—'} | "
            f"{hold['last_period'] or '—'} | — | 基金定期报告 |"
        )
    lines += ["", "## 口径", "", "- 时序统一存于 `observations(dataset, ref, date, field, value)`。", "- 空值不入库；月度日期保留月末标签。", "- 个人交易与现金在 `transactions/account`，默认不随数据库入库。"]
    return "\n".join(lines)


def generate_dataset_doc(store: Store) -> Path:
    path = ROOT / "数据集说明.md"
    path.write_text(dataset_doc_text(store), encoding="utf-8")
    return path


def generate_docs(store: Store, config: Config) -> list[Path]:
    analysis = store.artifacts.get("analysis")
    if not analysis:
        raise RuntimeError("没有分析产物，请先运行 update")
    backtest = store.artifacts.get("backtest") or {}
    from compass.services.queries import Queries

    analysis = Queries(store, config).with_current_profile(analysis)
    md = markdown.generate_markdown(analysis, config.raw, backtest)
    doc = generate_dataset_doc(store)
    return [md, doc]
