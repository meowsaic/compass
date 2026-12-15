"""综合赔率指标的**代理实验分支**（不是复刻，不可与 strict 结果混算）。

用途：在原文 14 项里只有少数几项有数据时，用「口径明确标注的代理」拼一个 4 维版本，
用来观察体系形状、验证代码路径与数据管线，**不产出可引用的复刻结论**。

与 `odds.py` 的边界：
- 本模块每条腿都带 `kind`（proxy/assumption），读数一律标 `caliber="proxy-experiment"`；
- 缺维度时按可用维度归一化，并在产物里写明「已归一化，覆盖率 ≠ 100%」；
- 产物写 `odds_proxy_research.md/.json`，与 strict 的 `odds_research.*` 分开存放。
"""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

from compass.engine.panels import Panels
from compass.paths import ROOT
from compass.research.odds import (
    DIM_WEIGHT,
    HORIZONS,
    MIN_MONTHS,
    _annualized_vol,
    _expanding_ecdf,
    _monthly_last,
    _rolling_detrend,
    _score,
    _zone_stats,
)
from compass.storage.repositories import Store

OUT_DIR = ROOT / "文档" / "研究"

LEGS = {
    "valuation": [("pe_300_pct", "沪深300 PE-TTM 分位（代理：原文为万得全A）")],
    "equity_bond": [("erp_detrend", "ERP 股债利差（代理：沪深300 代替万得全A）")],
    "leverage": [
        ("margin_yoy", "两融余额同比（原文口径）"),
        ("guarantee", "两融维持担保比例（原文口径）"),
    ],
    "risk": [
        ("vol_3y", "股票 3Y 波动率（代理：沪深300）"),
        ("vol_spread", "股债波动差（代理：2Y 国债总收益代替债券指数）"),
    ],
}


def _bond_return_proxy(treasury: pd.DataFrame) -> pd.Series:
    """2Y 国债总收益代理：票息 − 久期×Δy（久期取 1，与 panels.def_ret 同口径）。"""
    y2 = pd.to_numeric(treasury["cn2y"], errors="coerce")
    y2.index = pd.to_datetime(treasury["date"])
    y2 = y2.dropna().sort_index()
    monthly = y2.resample("ME").last()
    monthly.index = monthly.index.to_period("M").to_timestamp("M")
    return monthly / 100.0 / 12.0 - 1.0 * (monthly.diff() / 100.0)


def build_proxy_scores(store: Store, panels: Panels) -> dict[str, Any]:
    cal = pd.DatetimeIndex(pd.to_datetime(list(panels.all_dates))).sort_values().unique()

    cs300 = panels.cs.get("000300")
    treasury = panels.treasury
    scores: dict[str, pd.Series] = {}
    if cs300 is not None and not cs300.empty:
        frame = cs300.copy()
        frame["date"] = pd.to_datetime(frame["date"])
        pe_col = "pe_erp" if "pe_erp" in frame.columns else "pe"
        pe = _monthly_last(frame, pe_col).reindex(cal)
        y10 = _monthly_last(treasury, "cn10y").reindex(cal)
        scores["valuation"] = _score(pe.where(pe > 0), -1).reindex(cal)
        erp = 100.0 / pe.where(pe > 0) - y10
        scores["equity_bond"] = _score(_rolling_detrend(erp), 1).reindex(cal)
        ret = panels.ret["cs:000300"].dropna() if "cs:000300" in panels.ret else pd.Series(dtype=float)
        equity_vol = _annualized_vol(ret).reindex(cal)
        bond_vol = _annualized_vol(_bond_return_proxy(treasury).dropna()).reindex(cal)
        scores["risk"] = pd.concat(
            [_score(equity_vol, -1), _score((equity_vol - bond_vol).dropna(), 1)], axis=1
        ).mean(axis=1, skipna=False)

    margin = store.market.load_frame("margin", "")
    if not margin.empty:
        margin = margin.reset_index()
        margin["date"] = pd.to_datetime(margin["date"])
        balance = _monthly_last(margin, "margin_balance").reindex(cal)
        guarantee = _monthly_last(margin, "avg_guarantee_ratio").reindex(cal)
        scores["leverage"] = pd.concat(
            [_score(balance.pct_change(12) * 100.0, -1), _score(guarantee, -1)], axis=1
        ).mean(axis=1, skipna=False)

    frame = pd.concat(scores, axis=1)
    available = frame.notna().mul(DIM_WEIGHT).sum(axis=1)
    # 代理分支允许按可用维度归一化，但覆盖率单独报告，产物里必须写明“已归一化”
    composite = frame.mean(axis=1, skipna=True)
    return {
        "calendar": cal,
        "dimensions": scores,
        "composite": composite,
        "coverage": available / (DIM_WEIGHT * 5),
        "legs": LEGS,
    }


def run_odds_proxy_research(config: dict[str, Any], panels: Panels, store: Store) -> dict[str, Any]:
    built = build_proxy_scores(store, panels)
    composite = built["composite"].dropna()
    ret = panels.ret["cs:000300"].dropna() if "cs:000300" in panels.ret else pd.Series(dtype=float)

    baselines: dict[str, Any] = {"months": int(len(composite)), "zones": {}}
    if len(composite) >= MIN_MONTHS:
        p25, p75 = float(composite.quantile(0.25)), float(composite.quantile(0.75))
        zone_is = pd.Series(np.nan, index=composite.index)
        zone_is[composite >= p75] = 0.75
        zone_is[composite <= p25] = 0.25
        rank = _expanding_ecdf(composite)
        baselines.update({"in_sample": {"p25": p25, "p75": p75}})
        for horizon in HORIZONS:
            baselines["zones"][f"{horizon}m"] = {
                "in_sample_thresholds": _zone_stats(zone_is, ret, horizon),
                "walk_forward_rank": _zone_stats(rank, ret, horizon),
            }

    payload = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "data_as_of": str(panels.all_dates.max().date()),
        "config_version": str(config.get("meta", {}).get("version", "")),
        "caliber": "proxy-experiment",
        "note": (
            "代理实验分支：估值、股债比价、风险比价三项为代理口径，杠杆两项为原文口径；"
            "缺维度按可用维度归一化。读数不可当复刻结论，不可与 strict 结果或原文 P25/P75 比较。"
        ),
        "coverage_latest": float(built["coverage"].dropna().iloc[-1]) if len(built["coverage"].dropna()) else 0.0,
        "legs": {dim: [name for _, name in legs] for dim, legs in LEGS.items()},
        "latest": {
            dim: (float(s.dropna().iloc[-1]) if len(s.dropna()) else None) for dim, s in built["dimensions"].items()
        },
        "baselines": baselines,
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "odds_proxy_research.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (OUT_DIR / "odds_proxy_research.md").write_text(_render(payload), encoding="utf-8")
    return payload


def _render(payload: dict[str, Any]) -> str:
    lines = [
        "# 综合赔率指标：代理实验分支（非复刻）",
        "",
        f"- 生成时间：{payload['generated_at']}；数据截止：{payload['data_as_of']}",
        f"- 维度覆盖率（最新）：{payload['coverage_latest']:.0%}；缺维度已按可用维度归一化",
        f"- 口径：{payload['caliber']}，不得当作原文复刻结论",
        "",
        "## 1. 分项口径",
        "",
        "| 维度 | 细分指标 |",
        "|---|---|",
    ]
    for dim, legs in payload["legs"].items():
        lines.append(f"| {dim} | {'；'.join(legs)} |")
    lines += ["", "## 2. 最新读数", ""]
    for dim, value in payload["latest"].items():
        lines.append(f"- {dim}：{'—' if value is None else f'{value:.3f}'}")
    b = payload["baselines"]
    lines += ["", "## 3. 阈值基线", ""]
    if not b.get("zones"):
        lines.append(f"- 有效月份 {b.get('months', 0)} < {MIN_MONTHS}，未计算。")
    else:
        lines.append(f"- 有效月份 {b['months']}；全样本 P25/P75 = {b['in_sample']['p25']:.4f} / {b['in_sample']['p75']:.4f}")
        lines += [
            "",
            "| 持有期 | 阈值口径 | 底部区样本 | 底部区均值 | 顶部区样本 | 顶部区均值 | 全样本均值 |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
        for horizon, block in b["zones"].items():
            for mode, title in (("in_sample_thresholds", "全样本 P25/P75"), ("walk_forward_rank", "走步分位")):
                stats = block[mode]
                lines.append(
                    f"| {horizon} | {title} | {stats.get('bottom_count', 0)} | "
                    f"{_fmt(stats.get('bottom_mean'))} | {stats.get('top_count', 0)} | "
                    f"{_fmt(stats.get('top_mean'))} | {_fmt(stats.get('all_mean'))} |"
                )
    lines += ["", "本分支仅用于验证管线与观察形状；任何结论都必须在严格口径补齐数据后重做。", ""]
    return "\n".join(lines)


def _fmt(x: Any) -> str:
    return "—" if x is None else f"{float(x) * 100:.2f}%"
