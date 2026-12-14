"""桶 base 的受控检验：人为基准 vs 无观点基准、单桶扰动与贡献集中度。

只复制配置在内存中运行，不修改正式 `config.json`，不产生新的正式策略指纹。
输出到 `文档/研究/`，供人工判断“桶 base 的自由裁量是否有证据支撑”。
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
from compass.research.common import (
    avg_quarterly_turnover,
    bucket_map,
    bucket_weights,
    latest_weights,
    metric_row,
    yearly_bucket_contrib,
)

OUT_DIR = ROOT / "文档" / "研究"
TACTICAL = ("broad", "resources", "dividend", "value")
TACTICAL_TOTAL = 0.5


def _bases(config: dict) -> dict[str, float]:
    return {str(b["id"]): float(b.get("base") or 0.0) for b in config.get("buckets", [])}


def _set_bases(config: dict, bases: dict[str, float]) -> dict[str, Any]:
    out = copy.deepcopy(config)
    for bucket in out.get("buckets", []):
        if str(bucket["id"]) in bases:
            bucket["base"] = float(bases[bucket["id"]])
    return out


def _shift(bases: dict[str, float], bucket: str, delta: float) -> dict[str, float]:
    """单桶 ±delta，其余战术桶按原比例缩放，保持战术合计不变。"""
    new = {k: float(v) for k, v in bases.items()}
    new[bucket] += delta
    others = [k for k in TACTICAL if k != bucket]
    rest = sum(new[k] for k in others)
    target = TACTICAL_TOTAL - new[bucket]
    if rest > 0:
        for k in others:
            new[k] = new[k] * target / rest
    return new


def _variants(config: dict[str, Any]) -> dict[str, tuple[str, dict[str, Any]]]:
    base = copy.deepcopy(config)
    bases = _bases(config)
    variants: dict[str, tuple[str, dict[str, Any]]] = {
        "baseline": ("当前正式桶 base（不修改）", base),
    }

    equal = {k: TACTICAL_TOTAL / len(TACTICAL) for k in TACTICAL}
    variants["equal_tactical"] = ("四个战术桶等权（各 12.5%），无观点基准", _set_bases(config, equal))

    neutral = _shift(bases, "dividend", 0.11 - bases["dividend"])
    variants["dividend_neutral"] = ("红利 base 降到 11%（与宽基相同），其余按比例扩大", _set_bases(config, neutral))

    high = _shift(bases, "dividend", 0.15)
    variants["dividend_cap"] = ("红利 base 上调至 0.41（实际受桶上限约束）", _set_bases(config, high))

    for bucket in TACTICAL:
        for delta in (0.05, -0.05):
            name = f"{bucket}_{'+5' if delta > 0 else '-5'}"
            note = f"{bucket} base {'上调' if delta > 0 else '下调'} 5pp，其余按比例吸收"
            variants[name] = (note, _set_bases(config, _shift(bases, bucket, delta)))
    return variants


def _bucket_contrib(config: dict, contrib: dict[str, float]) -> dict[str, float]:
    key_bucket = bucket_map(config)
    out: dict[str, float] = {}
    for key, value in contrib.items():
        if key.startswith("_"):
            continue
        bucket = key_bucket.get(key, "other")
        out[bucket] = out.get(bucket, 0.0) + float(value)
    return out


def _dividend_concentration(yearly: dict[str, dict[str, float]]) -> float | None:
    values = {year: abs(float(rows.get("dividend", 0.0))) for year, rows in yearly.items()}
    total = sum(values.values())
    if total <= 0:
        return None
    return max(values.values()) / total


def run_bucket_research(config: Config, panels: Panels) -> dict[str, Any]:
    raw = config.raw
    start = str(raw.get("engine", {}).get("start") or "2011-03-31")
    valid_start = str(raw.get("engine", {}).get("valid_start") or "2019-01-01")
    cost = float(raw.get("engine", {}).get("cost_one_way", 0.001))
    rows: dict[str, Any] = {}

    for name, (note, variant) in _variants(raw).items():
        contrib: dict[str, float] = {}
        series, weight_log, turnover = run_weights(
            variant,
            panels,
            start=start,
            cost_rate=cost,
            cache={},
            wcache={},
            tag=f"bucket-{name}",
            contrib=contrib,
        )
        latest = latest_weights(variant, panels, tag=f"bucket-latest-{name}")
        by_bucket = _bucket_contrib(variant, contrib)
        bucket_total = sum(by_bucket.values())
        yearly = yearly_bucket_contrib(variant, weight_log, panels)
        rows[name] = {
            "note": note,
            "config_hash": policy_fingerprint(variant)[:12],
            "bases": {k: v for k, v in _bases(variant).items() if k in TACTICAL},
            **metric_row(series, valid_start),
            "avg_quarterly_turnover": avg_quarterly_turnover(turnover),
            "latest_buckets": bucket_weights(variant, latest),
            "by_bucket": by_bucket,
            "dividend_share": by_bucket.get("dividend", 0.0) / bucket_total if bucket_total else None,
            "dividend_concentration": _dividend_concentration(yearly),
            "yearly_by_bucket": yearly,
        }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "start": start,
        "valid_start": valid_start,
        "config_hash": policy_fingerprint(raw),
        "data_as_of": str(panels.all_dates.max().date()),
        "note": "研究工具；仅内存复制配置，不修改正式 config.json。贡献为算术近似，年度贡献未计权重漂移。",
        "variants": rows,
    }
    (OUT_DIR / "bucket_research.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    lines = [
        "# 桶 base 受控检验",
        "",
        f"- 生成时间：{payload['generated_at']}",
        f"- 数据截止：{payload['data_as_of']}",
        f"- 正式配置指纹：`{payload['config_hash'][:12]}`",
        f"- 回测起点：{start}；验证期：{valid_start}",
        "- 说明：本工具只复制配置到内存，不修改正式 `config.json`；贡献为算术近似，年度贡献未计权重漂移。",
        "",
        "| 变体 | 年化 | 最大回撤 | Sharpe | Calmar | 验证期年化 | 验证期回撤 | 年化换手 | 红利占权益 | 红利贡献占比 | 红利最集中年份 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, row in rows.items():
        concentration = row["dividend_concentration"]
        dividend_share = row["dividend_share"]
        share_text = f"{dividend_share:.1%}" if dividend_share is not None else "—"
        conc_text = f"{concentration:.1%}" if concentration is not None else "—"
        lines.append(
            f"| {name} | {row['cagr']:.2%} | {row['max_drawdown']:.2%} | {row['sharpe']:.3f} | "
            f"{row['calmar']:.3f} | {row['validation_cagr']:.2%} | {row['validation_max_drawdown']:.2%} | "
            f"{row['avg_quarterly_turnover'] * 4:.2%} | {row['latest_buckets'].get('dividend', 0):.2%} | "
            f"{share_text} | {conc_text} |"
        )

    lines += ["", "## 变体说明", ""]
    for name, row in rows.items():
        bases = "、".join(f"{k} {v:.2%}" for k, v in row["bases"].items())
        lines.append(f"- **{name}**：{row['note']}（战术 base：{bases}）")

    base_row = rows["baseline"]
    neutral_rows = {k: rows[k] for k in ("equal_tactical", "dividend_neutral") if k in rows}
    best_neutral = max(neutral_rows.items(), key=lambda kv: kv[1]["sharpe"]) if neutral_rows else None
    lines += ["", "## 本次结果（自动生成）", ""]
    lines.append(
        f"- baseline：全样本 {base_row['cagr']:.2%}，回撤 {base_row['max_drawdown']:.2%}，"
        f"Sharpe {base_row['sharpe']:.3f}，Calmar {base_row['calmar']:.3f}；"
        f"验证期 {base_row['validation_cagr']:.2%} / {base_row['validation_max_drawdown']:.2%}。"
    )
    for name, row in neutral_rows.items():
        lines.append(
            f"- {name}：全样本 {row['cagr']:.2%}，回撤 {row['max_drawdown']:.2%}，"
            f"Sharpe {row['sharpe']:.3f}，Calmar {row['calmar']:.3f}；"
            f"验证期 {row['validation_cagr']:.2%} / {row['validation_max_drawdown']:.2%}。"
        )
    if best_neutral is not None:
        name, row = best_neutral
        better = base_row["sharpe"] > row["sharpe"] and base_row["calmar"] > row["calmar"]
        lines.append(
            f"- 与最强的无观点基准（{name}）相比，baseline "
            f"{'在 Sharpe 与 Calmar 上同时更好' if better else '没有同时占优'}："
            f"Sharpe {base_row['sharpe']:.3f} vs {row['sharpe']:.3f}，"
            f"Calmar {base_row['calmar']:.3f} vs {row['calmar']:.3f}。"
        )
    concentration = base_row["dividend_concentration"]
    if concentration is not None and base_row["dividend_share"] is not None:
        lines.append(
            f"- 红利桶贡献占比 {base_row['dividend_share']:.1%}；最集中的一年占其累计贡献（绝对值）"
            f"{concentration:.1%}。"
        )
        if concentration > 0.5:
            lines.append("  红利贡献高度集中在少数年份，更像阶段性 beta，不能当作稳定的结构性优势。")
        elif base_row["dividend_share"] > 0.45:
            lines.append(
                "  红利贡献占比高，但年度分布相对分散：这是持续的倾斜，不是单年运气；"
                "代价是组合对红利资产的依赖度同步上升。"
            )
        else:
            lines.append("  红利贡献占比与年度分布都较温和，更接近结构性优势。")

    lines += ["", "### 单桶 ±5pp 的方向", ""]
    lines.append("| 桶 | -5pp 年化 | baseline 年化 | +5pp 年化 | 方向 |")
    lines.append("|---|---:|---:|---:|---|")
    for bucket in TACTICAL:
        down = rows.get(f"{bucket}_-5")
        up = rows.get(f"{bucket}_+5")
        if not down or not up:
            continue
        direction = "下调更好" if down["cagr"] > up["cagr"] else "上调更好"
        lines.append(
            f"| {bucket} | {down['cagr']:.2%} | {base_row['cagr']:.2%} | {up['cagr']:.2%} | {direction} |"
        )
    spread = max(row["cagr"] for row in rows.values()) - min(row["cagr"] for row in rows.values())
    perturb = [row["cagr"] for name, row in rows.items() if name.endswith(("_+5", "_-5"))]
    perturb_spread = max(perturb) - min(perturb) if perturb else 0.0
    lines.append(
        f"\n- 全部变体的年化极差 {spread:.2%}；仅看单桶 ±5pp，年化极差 {perturb_spread:.2%}。"
        "差异小于噪声或方向不一致时，不应据此调参，只能作为下一轮验证的候选。"
    )
    lines += [
        "",
        "## 使用方式",
        "",
        "1. 先看 `equal_tactical`、`dividend_neutral` 与 `baseline` 的差异：如果人为 base 跑不赢无观点基准，"
        "说明自由裁量没有证据支撑；",
        "2. 再看单桶 ±5pp 的扰动：如果结论随 5pp 变化翻转，说明当前精度低于噪声底，不应继续调参；",
        "3. 最后看红利贡献占比与集中年份：占比高但集中，意味着它更像阶段性 beta，而不是稳定优势；",
        "4. 任何 base 调整都要另行评审并更新配置版本，不能把研究结果直接当成新规则。",
        "",
    ]
    (OUT_DIR / "bucket_research.md").write_text("\n".join(lines), encoding="utf-8")
    return payload
