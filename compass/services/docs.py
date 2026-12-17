"""文档生成：由数据集注册表 + 本地库元数据自动生成 `数据集说明.md`。"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

from compass.config import Config
from compass.registry import COLD_ARCHIVE_SPECS, DATASET_SPECS
from compass.storage.repositories import Store


def build_dataset_doc(store: Store, config: Config | None = None) -> str:
    infos = {item.key: item for item in store.market.list_datasets()}
    lines = [
        "# 数据集说明",
        "",
        f"> 自动生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}；生成命令：`python -m compass docs`。",
        "> 本文件由数据集注册表与本地数据库元数据自动生成，请勿手工维护本文件中的行数与日期。",
        "",
        "## 数据分层",
        "",
        "- **核心决策输入**：赔率 6 项（`lg_valuation` / `market_monthly` / `fund_issuance` / `margin`）、ERP（`cs_index` / `treasury` / `legulegu_pe`）、趋势与风险状态（`cs_index`）、核心 ETF 价格/净值（`etf_nav` / `nt_prices` / `quotes`）。",
        "- **建议层与资金面展示**：`sw_monthly`、`sw_daily`、`nt_shares`、`nt_prices`、`nt_holder_reports`、`etf_universe_*`、`etf_profile`、`fund_positions`、`fund_holdings_*`、`fund_industry_agg`、`fund_nav`、`sw_benchmark`。只做展示/研究，不进入核心权重与核心回测。",
        "- **离线赔率研究**：`macro_cn`、`bond_index`、`market_snapshot*` 等只服务 14 项赔率离线验证，不进入生产信号。",
        "",
        "## 主库数据集",
        "",
        "| 数据集 | 标题 | 分类 | 平台/频率 | 必填字段 | 当前行数 | 标的数 | 起始日 | 最新日 | 存储 |",
        "|---|---|---|---|---|---:|---:|---|---|---|",
    ]
    for key, spec in DATASET_SPECS.items():
        info = infos.get(key)
        rows = info.rows if info else 0
        refs = info.refs if info else 0
        first = info.first_date or "—" if info else "—"
        last = info.last_date or "—" if info else "—"
        required = ", ".join(spec.required_fields) or "—"
        lines.append(
            f"| `{key}` | {spec.title} | {spec.category} | {spec.provider} / {spec.frequency} | "
            f"{required} | {rows} | {refs} | {first} | {last} | {spec.storage_kind} |"
        )
    lines += [
        "",
        "## 冷归档数据集",
        "",
        "| 数据集 | 说明 | 文件 | 行数 |",
        "|---|---|---|---:|",
    ]
    for key, meta in COLD_ARCHIVE_SPECS.items():
        lines.append(f"| `{key}` | {meta['title']}：{meta['note']} | `{meta['path']}` | {meta['rows']} |")
    lines += [
        "",
        "## 规范与约定",
        "",
        "- `observations` 主键 `(dataset, ref, date, field)`；`release_date` 是最早可用日（NULL 表示当日可得），低频数据按它做 PIT 对齐。",
        "- 合并后的长历史：`cs_index`（2005 起，含行情与 PE）、`treasury`（2005 起，2Y/10Y）；不再保留 `cs_index_long` / `treasury_long` / `erp_history` / `sw_weekly` / `etf_real` / `cs_dividend` / `soybean`。",
        "- 主库不保存旧 `artifacts` / `artifact_runs` 产物表；决策快照存 `decision_runs` / `decision_feedback`，核心回测存 `backtest_runs`，外部资金流与组合净值表为 `portfolio_flows` / `portfolio_nav`。",
    ]
    if config is not None:
        lines += [
            "",
            "## 当前配置指纹",
            "",
            f"- 统一配置指纹：`{config.policy_hash}`",
            *(f"- `{key}`：`{value}`" for key, value in config.fingerprints.items()),
            f"- ETF 登记表：{len(config.registry)} 只（核心 {sum(1 for e in config.registry if e.get('layer') == 'core')} / 建议层 {sum(1 for e in config.registry if e.get('layer') == 'advisory')} / 观察 {sum(1 for e in config.registry if e.get('layer') == 'monitor')}）",
        ]
    return "\n".join(lines) + "\n"


def write_dataset_doc(store: Store, config: Config | None = None, out_path: Path | None = None) -> Path:
    from compass.paths import ROOT

    target = out_path or ROOT / "数据集说明.md"
    target.write_text(build_dataset_doc(store, config), encoding="utf-8")
    return target
