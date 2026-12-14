"""ERP 受控检验：ERP 择时 vs 固定仓位，以及“价格下跌 + 盈利恶化”盲区的事件统计。

只复制配置在内存中运行，不修改正式 `config.json`，不产生新的正式策略指纹。
"""

from __future__ import annotations

import copy
import json
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

from compass.config import Config, policy_fingerprint
from compass.engine.backtest import run_weights
from compass.engine.panels import Panels
from compass.paths import ROOT
from compass.research.common import avg_quarterly_turnover, metric_row
from compass.services.erp_diag import monthly_erp_frame, recent_diagnostics

OUT_DIR = ROOT / "文档" / "研究"

VARIANTS: dict[str, tuple[str, list]] = {
    "baseline": ("当前 ERP 五档（0 / 36 / 45 / 52.2 / 58.5 / 63）", []),
    "fixed_63": ("固定 63%，完全不做 ERP 择时", [[5.0, 0.63]]),
    "fixed_60": ("固定 60%", [[5.0, 0.60]]),
    "fixed_52": ("固定 52%（全历史权益目标均值）", [[5.0, 0.52]]),
    "fixed_45": ("固定 45%", [[5.0, 0.45]]),
    "tail_guard": (
        "只在极端降仓：ERP≥2 恒 63%，0~2 降 45%，<0 清零",
        [[5.0, 0.63], [2.0, 0.63], [0.0, 0.45], [-1.0, 0.0]],
    ),
    "cap_60": (
        "保留分档但权益上限 60%",
        [[5.0, 0.60], [4.0, 0.585], [3.0, 0.522], [2.0, 0.45], [0.0, 0.36], [-1.0, 0.0]],
    ),
}


def _variants(config: dict[str, Any]) -> dict[str, tuple[str, dict[str, Any]]]:
    out: dict[str, tuple[str, dict[str, Any]]] = {}
    for name, (note, bands) in VARIANTS.items():
        cfg = copy.deepcopy(config)
        if bands:
            cfg["rules"]["erp_bands"] = bands
        out[name] = (note, cfg)
    return out


def _forward_return(ret: pd.Series, horizon: int) -> pd.Series:
    idx = list(ret.index)
    values: dict[pd.Timestamp, float] = {}
    for i, date in enumerate(idx):
        if i + horizon < len(idx):
            window = ret.iloc[i + 1 : i + 1 + horizon]
            values[date] = float(np.prod(1.0 + window.to_numpy()) - 1.0)
    return pd.Series(values)


def _episodes(flags: pd.Series) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    start = None
    prev = None
    for date, flag in flags.items():
        if flag and start is None:
            start = date
        elif not flag and start is not None:
            out.append({"start": str(start.date()), "end": str(prev.date())})
            start = None
        prev = date
    if start is not None and prev is not None:
        out.append({"start": str(start.date()), "end": str(prev.date())})
    return out


def _diagnostics(panels: Panels) -> dict[str, Any]:
    cs = panels.cs.get("000300")
    if cs is None or cs.empty:
        return {}
    frame = monthly_erp_frame(
        cs[["date", "close", "pe_erp"]].rename(columns={"pe_erp": "pe"}), panels.treasury, pe_col="pe"
    )
    if frame.empty or len(frame) < 24:
        return {}
    frame = frame[frame.index >= pd.Timestamp("2011-06-30")].copy()
    frame["erp_change_3m"] = frame["erp"].diff(3)
    # 与 erp_diag 同口径：贡献必须乘基期 E/P，才是 ERP 的百分点贡献。
    y0 = frame["earnings"] / frame["close"]
    frame["price_contrib_3m"] = -100.0 * y0.shift(3) * np.log(frame["close"] / frame["close"].shift(3))
    frame["earnings_contrib_3m"] = (
        100.0 * y0.shift(3) * np.log(frame["earnings"] / frame["earnings"].shift(3))
    )
    frame["earnings_3m"] = frame["earnings"].pct_change(3)
    frame["earnings_yoy"] = frame["earnings"].pct_change(12)
    frame["price_driven"] = (frame["price_contrib_3m"] >= 0.5) & (
        frame["price_contrib_3m"] >= 0.5 * frame["erp_change_3m"].abs()
    )
    frame["blind_spot"] = frame["price_driven"] & (frame["earnings_contrib_3m"] <= 0)

    ret = panels.ret["cs:000300"].dropna() if "cs:000300" in panels.ret.columns else pd.Series(dtype=float)
    horizons: dict[str, Any] = {}
    for horizon in (3, 6, 12):
        fwd = _forward_return(ret, horizon)
        joined = frame.join(fwd.rename("fwd"), how="inner").dropna(subset=["fwd"])
        groups: dict[str, Any] = {}
        for name, mask in (
            ("all", pd.Series(True, index=joined.index)),
            ("price_driven", joined["price_driven"]),
            ("blind_spot", joined["blind_spot"]),
            ("price_driven_earnings_ok", joined["price_driven"] & (joined["earnings_contrib_3m"] > 0)),
        ):
            sample = joined.loc[mask, "fwd"]
            groups[name] = {
                "count": int(len(sample)),
                "median": float(sample.median()) if len(sample) else None,
                "positive_share": float((sample > 0).mean()) if len(sample) else None,
            }
        horizons[f"{horizon}m"] = groups

    latest = recent_diagnostics(frame)
    return {
        "start": str(frame.index.min().date()),
        "end": str(frame.index.max().date()),
        "months": int(len(frame)),
        "erp_lt_2": int((frame["erp"] < 2).sum()),
        "erp_lt_0": int((frame["erp"] < 0).sum()),
        "episodes": _episodes(frame["price_driven"]),
        "blind_spot_episodes": _episodes(frame["blind_spot"]),
        "horizons": horizons,
        "latest": latest,
    }


def run_erp_research(config: Config, panels: Panels) -> dict[str, Any]:
    raw = config.raw
    start = str(raw.get("engine", {}).get("start") or "2011-03-31")
    valid_start = str(raw.get("engine", {}).get("valid_start") or "2019-01-01")
    cost = float(raw.get("engine", {}).get("cost_one_way", 0.001))
    rows: dict[str, Any] = {}
    for name, (note, variant) in _variants(raw).items():
        series, _, turnover = run_weights(
            variant,
            panels,
            start=start,
            cost_rate=cost,
            cache={},
            wcache={},
            tag=f"erp-{name}",
        )
        rows[name] = {
            "note": note,
            "config_hash": policy_fingerprint(variant)[:12],
            **metric_row(series, valid_start),
            "avg_quarterly_turnover": avg_quarterly_turnover(turnover),
        }

    diagnostics = _diagnostics(panels)
    payload = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "start": start,
        "valid_start": valid_start,
        "config_hash": policy_fingerprint(raw),
        "data_as_of": str(panels.all_dates.max().date()),
        "note": "研究工具；仅内存复制配置，不修改正式 config.json。事件统计为描述性，重叠样本不做显著性检验。",
        "variants": rows,
        "diagnostics": diagnostics,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "erp_research.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    lines = [
        "# ERP 受控检验",
        "",
        f"- 生成时间：{payload['generated_at']}",
        f"- 数据截止：{payload['data_as_of']}",
        f"- 正式配置指纹：`{payload['config_hash'][:12]}`",
        f"- 回测起点：{start}；验证期：{valid_start}",
        "- 说明：本工具只复制配置到内存，不修改正式 `config.json`；事件统计为描述性，重叠样本不做显著性检验。",
        "",
        "## 1. ERP 择时 vs 固定仓位",
        "",
        "| 变体 | 全样本年化 | 最大回撤 | Sharpe | Calmar | 验证期年化 | 验证期回撤 | 年化换手 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, row in rows.items():
        lines.append(
            f"| {name} | {row['cagr']:.2%} | {row['max_drawdown']:.2%} | {row['sharpe']:.3f} | "
            f"{row['calmar']:.3f} | {row['validation_cagr']:.2%} | {row['validation_max_drawdown']:.2%} | "
            f"{row['avg_quarterly_turnover'] * 4:.2%} |"
        )
    lines += ["", "## 2. 盈利端盲区检验", ""]
    if diagnostics:
        lines += [
            f"- 样本：{diagnostics['start']} 至 {diagnostics['end']}，共 {diagnostics['months']} 个月；"
            f"ERP < 2% 的月份 {diagnostics['erp_lt_2']} 个，ERP < 0 的月份 {diagnostics['erp_lt_0']} 个。",
            f"- 价格驱动的 ERP 上升：{len(diagnostics['episodes'])} 段；"
            f"其中盈利不支撑（盈利贡献 ≤ 0）的“盲区”：{len(diagnostics['blind_spot_episodes'])} 段。",
            "",
            "| 样本 | 月数 | 3 个月中位 | 3 个月正收益占比 | 6 个月中位 | 6 个月正收益占比 | 12 个月中位 | 12 个月正收益占比 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for group, note in (
            ("all", "全部月份"),
            ("price_driven", "价格驱动的 ERP 上升"),
            ("price_driven_earnings_ok", "价格驱动且盈利未恶化"),
            ("blind_spot", "价格驱动且盈利不支撑"),
        ):
            cells = [note, str(diagnostics["horizons"]["3m"][group]["count"])]
            for horizon in ("3m", "6m", "12m"):
                item = diagnostics["horizons"][horizon][group]
                cells.append("—" if item["median"] is None else f"{item['median']:.2%}")
                cells.append("—" if item["positive_share"] is None else f"{item['positive_share']:.0%}")
            lines.append("| " + " | ".join(cells) + " |")
        if diagnostics["blind_spot_episodes"]:
            lines += [
                "",
                "盲区时段："
                + "；".join(f"{e['start']}~{e['end']}" for e in diagnostics["blind_spot_episodes"]),
            ]
        latest = diagnostics.get("latest") or {}
        if latest:
            lines += ["", f"- 当前诊断：{latest['note']}"]
    else:
        lines.append("- 数据不足，未能生成诊断。")

    lines += ["", "## 3. 自动结论", ""]
    base_row = rows["baseline"]
    fixed_row = rows["fixed_63"]
    lines.append(
        f"- baseline 相对固定 63%：年化 {base_row['cagr']:.2%} vs {fixed_row['cagr']:.2%}，"
        f"最大回撤 {base_row['max_drawdown']:.2%} vs {fixed_row['max_drawdown']:.2%}，"
        f"Calmar {base_row['calmar']:.3f} vs {fixed_row['calmar']:.3f}。"
        f"ERP 的主要贡献是{'回撤控制' if base_row['max_drawdown'] > fixed_row['max_drawdown'] else '收益增强'}，"
        f"不是两者兼得。"
    )
    if diagnostics:
        blind = diagnostics["horizons"]["6m"]["blind_spot"]
        all_sample = diagnostics["horizons"]["6m"]["all"]
        if blind["count"] < 10 or blind["median"] is None or all_sample["median"] is None:
            verdict = "盲区样本不足 10 个月，无法支持新增规则，只能作为展示提示。"
        elif blind["median"] < all_sample["median"] - 0.01:
            verdict = (
                f"盲区出现后 6 个月中位收益 {blind['median']:.2%}，低于全样本 {all_sample['median']:.2%}，"
                "“盈利端未确认”值得作为加仓前的风险提示，甚至风险闸门候选。"
            )
        elif blind["median"] > all_sample["median"] + 0.01:
            verdict = (
                f"盲区出现后 6 个月中位收益 {blind['median']:.2%}，反而高于全样本 {all_sample['median']:.2%}："
                "本样本内“价格下跌但盈利不支撑”更像逆向机会，而不是风险。"
                "历史数据不支持把它升级为硬规则，应保持提示定位。"
            )
        else:
            verdict = (
                f"盲区出现后 6 个月中位收益 {blind['median']:.2%}，与全样本 {all_sample['median']:.2%} 接近，"
                "历史数据不支持把“盈利端未确认”升级为硬规则，应保持提示定位。"
            )
        lines.append(f"- {verdict}")
        if diagnostics["erp_lt_2"] <= 3:
            lines.append(
                f"- ERP < 2% 的低档位在本样本内只出现 {diagnostics['erp_lt_2']} 个月，"
                "下限档位基本未被检验，不能把“极端降仓”当成已验证的保护。"
            )
    lines += [
        "",
        "## 使用方式",
        "",
        "1. 先用 `fixed_63` 判断 ERP 择时到底贡献了什么：是收益，还是回撤；",
        "2. 再看盲区样本：如果“价格驱动 + 盈利不支撑”的后续收益确实更差，才考虑把它做成风险提示或闸门；",
        "3. 任何规则要进入正式配置，必须另行评审并更新配置版本。",
        "",
    ]
    (OUT_DIR / "erp_research.md").write_text("\n".join(lines), encoding="utf-8")
    return payload
