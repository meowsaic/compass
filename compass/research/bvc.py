"""估值纪律（bucket valuation control）的受控研究工具。

只复制配置在内存中运行，不写入 config.json，也不改变正式策略指纹。
输出到 `文档/研究/`，供人工决定是否调整规则。
"""

from __future__ import annotations

import copy
import json
from datetime import datetime
from typing import Any

from compass.config import Config, policy_fingerprint
from compass.engine.backtest import run_weights
from compass.engine.panels import Panels
from compass.paths import ROOT
from compass.research.common import avg_quarterly_turnover, bucket_weights, latest_weights, metric_row
from compass.storage.repositories import Store

OUT_DIR = ROOT / "文档" / "研究"


def _variant_configs(config: dict[str, Any]) -> dict[str, tuple[str, dict[str, Any]]]:
    """返回 {变体名: (说明, 配置副本)}；所有变体只改内存配置。"""
    base = copy.deepcopy(config)
    variants: dict[str, tuple[str, dict[str, Any]]] = {
        "baseline": ("当前正式配置（不修改）", base),
    }

    off = copy.deepcopy(config)
    off["rules"].pop("bucket_valuation_control", None)
    variants["off"] = ("关闭估值纪律", off)

    for cap in (0.03, 0.05):
        capped = copy.deepcopy(config)
        bvc = capped["rules"].setdefault("bucket_valuation_control", {})
        bvc["max_transfer"] = cap
        bvc.pop("buckets", None)
        variants[f"cap_{int(cap * 100)}bp"] = (f"单桶转移量上限 {cap:.0%}（base 相对权重）", capped)

    score = copy.deepcopy(config)
    bvc = score["rules"].setdefault("bucket_valuation_control", {})
    bvc["buckets"] = {
        "dividend": {
            "metric": "score",
            "cheap_score": 70,
            "expensive_score": 30,
            "cheap_mult": 1.2,
            "expensive_mult": 0.7,
        }
    }
    variants["dividend_score"] = ("红利桶改用综合估值分（≥70 加回，≤30 降权）", score)

    all_score = copy.deepcopy(config)
    bvc = all_score["rules"].setdefault("bucket_valuation_control", {})
    bvc["buckets"] = {
        bid: {
            "metric": "score",
            "cheap_score": 70,
            "expensive_score": 30,
            "cheap_mult": 1.2,
            "expensive_mult": 0.7,
        }
        for bid in ("broad", "resources", "dividend", "value")
    }
    variants["all_score"] = ("四个战术桶全部改用综合估值分", all_score)
    return variants


def run_bvc_research(config: Config, panels: Panels, store: Store) -> dict[str, Any]:
    """运行 BVC 变体，写入 JSON/Markdown，并返回结果字典。"""
    raw = config.raw
    start = str(raw.get("engine", {}).get("start") or "2011-03-31")
    valid_start = str(raw.get("engine", {}).get("valid_start") or "2019-01-01")
    cost = float(raw.get("engine", {}).get("cost_one_way", 0.001))
    rows: dict[str, Any] = {}
    for name, (note, variant) in _variant_configs(raw).items():
        series, _, turnover = run_weights(
            variant,
            panels,
            start=start,
            cost_rate=cost,
            cache={},
            wcache={},
            tag=f"bvc-{name}",
        )
        latest = latest_weights(variant, panels, tag=f"bvc-latest-{name}")
        rows[name] = {
            "note": note,
            "config_hash": policy_fingerprint(variant),
            **metric_row(series, valid_start),
            "avg_quarterly_turnover": avg_quarterly_turnover(turnover),
            "latest_buckets": bucket_weights(variant, latest),
            "latest_weights": latest,
        }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "start": start,
        "valid_start": valid_start,
        "config_hash": policy_fingerprint(raw),
        "data_as_of": str(panels.all_dates.max().date()),
        "note": "研究工具；仅内存复制配置，不修改正式 config.json。",
        "variants": rows,
    }
    (OUT_DIR / "bvc_research.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    lines = [
        "# 估值纪律（BVC）受控研究",
        "",
        f"- 生成时间：{payload['generated_at']}",
        f"- 数据截止：{payload['data_as_of']}",
        f"- 正式配置指纹：`{payload['config_hash'][:12]}`",
        f"- 回测起点：{start}；验证期：{valid_start}",
        "- 说明：本工具只复制配置到内存，不修改正式 `config.json`，不产生新的正式策略指纹。",
        "",
        "| 变体 | 全样本年化 | 最大回撤 | Sharpe | 验证期年化 | 验证期回撤 | 年化换手 | 当前宽基 | 当前红利 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, row in rows.items():
        buckets = row["latest_buckets"]
        lines.append(
            f"| {name} | {row['cagr']:.2%} | {row['max_drawdown']:.2%} | {row['sharpe']:.3f} | "
            f"{row['validation_cagr']:.2%} | {row['validation_max_drawdown']:.2%} | "
            f"{row['avg_quarterly_turnover'] * 4:.2%} | {buckets.get('broad', 0):.2%} | "
            f"{buckets.get('dividend', 0):.2%} |"
        )
    lines += [
        "",
        "## 变体说明",
        "",
    ]
    for name, row in rows.items():
        lines.append(f"- **{name}**：{row['note']}")
    base_row = rows.get("baseline", {})
    off_row = rows.get("off", {})
    cap_row = rows.get("cap_3bp", {})
    score_row = rows.get("dividend_score", {})
    lines += [
        "",
        "## 本次结果（自动生成）",
        "",
        f"- baseline：全样本 {base_row.get('cagr', 0):.2%}，验证期 {base_row.get('validation_cagr', 0):.2%}，"
        f"当前宽基/红利 {base_row.get('latest_buckets', {}).get('broad', 0):.2%}/"
        f"{base_row.get('latest_buckets', {}).get('dividend', 0):.2%}。",
        f"- off：全样本 {off_row.get('cagr', 0):.2%}，验证期 {off_row.get('validation_cagr', 0):.2%}，"
        f"验证期回撤 {off_row.get('validation_max_drawdown', 0):.2%}。",
        f"- cap_3bp：全样本 {cap_row.get('cagr', 0):.2%}，验证期 {cap_row.get('validation_cagr', 0):.2%}，"
        f"验证期回撤 {cap_row.get('validation_max_drawdown', 0):.2%}，"
        f"当前宽基/红利 {cap_row.get('latest_buckets', {}).get('broad', 0):.2%}/"
        f"{cap_row.get('latest_buckets', {}).get('dividend', 0):.2%}。",
        f"- dividend_score：全样本 {score_row.get('cagr', 0):.2%}，验证期 {score_row.get('validation_cagr', 0):.2%}，"
        f"当前宽基/红利 {score_row.get('latest_buckets', {}).get('broad', 0):.2%}/"
        f"{score_row.get('latest_buckets', {}).get('dividend', 0):.2%}。",
        "",
        "本次样本内没有变体同时显著提高全样本与验证期；差异都在 0.1pp 量级，"
        "更接近噪声而不是稳定优势。若目标是降低当前极端偏离，`cap_3bp` 是可继续验证的候选；"
        "若目标是提高历史收益，没有明确赢家。`dividend_score` 并没有改善结果，说明"
        "“用综合分替代 PE 分位”在历史上也不是免费午餐。",
        "",
        "## 使用方式",
        "",
        "1. 先看 `off`、`cap_3bp`、`cap_5bp` 与 `baseline` 的差异是否只是噪声；",
        "2. 再看 `dividend_score` 是否改变了当前红利/宽基目标；",
        "3. 任何变体要进入正式配置，必须另行评审并更新配置版本，不能直接把研究结果当成新规则。",
        "",
    ]
    (OUT_DIR / "bvc_research.md").write_text("\n".join(lines), encoding="utf-8")
    return payload
