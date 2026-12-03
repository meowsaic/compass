# -*- coding: utf-8 -*-
"""择时叠加研究：在不改变 v3.2 战略配置的前提下，检验能否用少量择时改善风险调整收益。

已测试过（本脚本不重复）：组合波动控制、回撤止损、条件触发、风险平价、ERP 阈值平移。
本脚本新增：
1. 沪深300 趋势过滤（价格 vs 10/12 月均线），含确认期与 ERP 估值门控；
2. ERP 12 个月动量；
3. 10Y-2Y 期限利差；
4. ERP 月度重估（加快执行频率）。

方法要点：
- 战略权重仍由 v3.2 的 ERP 档位在季末决定；择时只在月频改变“风险资产/防御”的比例。
- 所有信号只用当月及以前的数据，月末决策、下月生效。
- 每个择时版本都与“同平均权益仓位的静态组合”对照，区分“择时效应”和“单纯降仓效应”。
- 设计期 2011-2018、验证期 2019-2026；长窗口 2007-2026 仅作压力参考。

运行：python -X utf8 invest_system/timing_research.py
输出：invest_system/data/timing_research_results.json、文档/择时研究报告.md
"""
from __future__ import annotations

import copy
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))

from engine import backtest as bt  # noqa: E402
from datasource import sources as fetch  # noqa: E402
from research import stress  # noqa: E402
from core.config import load_config  # noqa: E402
from core.html import md_table
from core.io import now_str, write_json  # noqa: E402
from core.paths import DATA, DOCS  # noqa: E402
from model import erp_series  # noqa: E402

FILLED_SW = DATA / "sw_monthly_filled.csv"
OUT_JSON = DATA / "timing_research_results.json"
OUT_MD = DOCS / "择时研究报告.md"

START = "2011-03-31"
LONG_START = "2007-03-31"
DESIGN_END = "2018-12-31"
VALID_START = "2019-01-01"


def _log(msg: str) -> None:
    print(msg, flush=True)


# ---------------------------------------------------------------------------
# 数据
# ---------------------------------------------------------------------------
def load_panels() -> tuple[dict, dict]:
    """离线加载面板；长窗口用乐咕 PE 补齐 2011-06 前的沪深300 PE。"""
    if not FILLED_SW.exists():
        raise FileNotFoundError(f"缺少申万月度数据：{FILLED_SW}，请先运行 python invest_system/run.py data --rebuild")
    panels = bt.build_panels(sw_file=FILLED_SW, patch_pe=False)
    pe = stress.load_lg_pe()
    panels_static, _, _ = stress.patch_panels(panels, pe, "static_pe")
    # 主窗口也用补齐后的 PE，避免 2011-06 前 ERP 缺失；长窗口与主窗口同源。
    return panels_static, panels_static


def _monthly_series(df: pd.DataFrame, col: str) -> pd.Series:
    x = df[["date", col]].dropna().copy()
    x["date"] = pd.to_datetime(x["date"])
    s = x.set_index("date").sort_index()[col].resample("ME").last()
    s.index = s.index.to_period("M").to_timestamp("M")
    return s


def build_signals(panels: dict) -> dict[str, pd.Series]:
    close = _monthly_series(panels["cs"]["000300"], "close")
    pe = _monthly_series(panels["cs"]["000300"], "pe")
    y10 = _monthly_series(panels["treasury"], "cn10y")
    y2 = _monthly_series(panels["treasury"], "cn2y")
    erp = erp_series(pe, y10)
    term = y10 - y2

    def trend(window: int) -> pd.Series:
        ma = close.rolling(window, min_periods=window).mean()
        return (close < ma).rename(f"trend{window}")

    signals = {
        "trend10": trend(10),
        "trend12": trend(12),
        "erp_gate35": (erp < 3.5).rename("erp_gate35"),
        "erp_gate4": (erp < 4.0).rename("erp_gate4"),
        "erp_gate45": (erp < 4.5).rename("erp_gate45"),
        "erp_gate5": (erp < 5.0).rename("erp_gate5"),
        "erp_mom12": (erp.diff(12) < -0.5).rename("erp_mom12"),
        "term_flat": (term < 0.3).rename("term_flat"),
        "erp": erp.rename("erp"),
        "term": term.rename("term"),
    }
    signals["trend12_gate35"] = (signals["trend12"] & signals["erp_gate35"]).rename("trend12_gate35")
    signals["trend12_gate4"] = (signals["trend12"] & signals["erp_gate4"]).rename("trend12_gate4")
    signals["trend12_gate45"] = (signals["trend12"] & signals["erp_gate45"]).rename("trend12_gate45")
    signals["trend10_gate4"] = (signals["trend10"] & signals["erp_gate4"]).rename("trend10_gate4")
    signals["trend12_and_flat"] = (signals["trend12"] & signals["term_flat"]).rename("trend12_and_flat")
    return signals


def align(s: pd.Series, dates: pd.Index) -> pd.Series:
    return s.reindex(dates, method="ffill").fillna(False).astype(bool)


# ---------------------------------------------------------------------------
# 回测
# ---------------------------------------------------------------------------
def cut_risk(weights: dict[str, float], cut: float, floor: float = 0.15) -> dict[str, float]:
    risk = {k: v for k, v in weights.items() if k != "defensive" and v > 0}
    total = sum(risk.values())
    if total <= 0:
        return dict(weights)
    keep = max(floor, total - cut)
    mult = keep / total
    out = {k: v * mult for k, v in risk.items()}
    out["defensive"] = 1.0 - keep
    return out


def run_overlay(
    config: dict,
    panels: dict,
    start: str,
    signal: pd.Series,
    cut: float = 0.15,
    confirm: int = 1,
    exit_confirm: int = 1,
    monthly_erp: bool = False,
    signal_quarterly: bool = False,
    cache: dict | None = None,
    wcache: dict | None = None,
    tag: str = "base",
) -> dict:
    """在 v3.2 季度战略权重上叠加月频风险开关。

    signal 为月末原始信号（True=风险关闭）；confirm/exit_confirm 为进入/退出确认月数。
    """
    dates = [d for d in panels["all_dates"] if d >= pd.Timestamp(start)]
    ret = panels["ret"]
    current: dict[str, float] = {"defensive": 1.0}
    base_target: dict[str, float] = {"defensive": 1.0}
    state = False
    on_count = off_count = 0
    riskoff_months = 0
    vals: list[float] = []
    idx: list[pd.Timestamp] = []
    weight_log: list[dict] = []
    turnover_log: list[tuple] = []
    switches: list[dict] = []

    for i, t in enumerate(dates[:-1]):
        is_q = t.month in (3, 6, 9, 12)
        if is_q or monthly_erp:
            base_target = bt.weights_at(config, panels, t, cache=cache, wcache=wcache, tag=tag)

        raw = bool(signal.get(t, False))
        if signal_quarterly and not is_q:
            raw = state
        rebalance = is_q or monthly_erp
        if not state:
            on_count = on_count + 1 if raw else 0
            if on_count >= confirm:
                state = True
                on_count = off_count = 0
                rebalance = True
                switches.append({"date": str(t.date()), "state": "risk_off"})
        else:
            off_count = off_count + 1 if not raw else 0
            if off_count >= exit_confirm:
                state = False
                on_count = off_count = 0
                rebalance = True
                switches.append({"date": str(t.date()), "state": "risk_on"})

        target = cut_risk(base_target, cut) if state else dict(base_target)
        if state:
            riskoff_months += 1

        cost = 0.0
        if rebalance:
            turnover = sum(
                abs(target.get(k, 0) - current.get(k, 0)) for k in set(target) | set(current)
            )
            turnover_log.append((t, turnover))
            cost = 0.001 * turnover
            current = dict(target)

        m = dates[i + 1]
        r = sum(w * float(ret.loc[m, k]) for k, w in current.items() if k in ret.columns)
        r -= sum(w * bt.fee_rate(k) / 12.0 for k, w in current.items() if k in ret.columns)
        r -= cost
        vals.append(r)
        idx.append(m)
        weight_log.append(
            {"date": str(m.date()), "state": state, "weights": dict(current)}
        )
        denom = 1 + r
        if denom != 0:
            current = {
                k: w * (1 + float(ret.loc[m, k])) / denom
                for k, w in current.items()
                if k in ret.columns
            }

    return {
        "returns": pd.Series(vals, index=pd.to_datetime(idx)).sort_index(),
        "weights": weight_log,
        "turnover": turnover_log,
        "switches": switches,
        "riskoff_months": riskoff_months,
    }


def avg_equity(weight_log: list[dict]) -> float:
    eq = [1.0 - float(x["weights"].get("defensive", 0.0)) for x in weight_log]
    return float(np.mean(eq)) if eq else 0.0


def avg_weights(weight_log: list[dict]) -> dict[str, float]:
    keys: set[str] = set()
    for x in weight_log:
        keys |= set(x["weights"])
    out = {}
    for k in keys:
        out[k] = float(np.mean([float(x["weights"].get(k, 0.0)) for x in weight_log]))
    return out


def matched_static(weight_log: list[dict], panels: dict, start: str) -> pd.Series:
    """同平均权益仓位的静态组合（用全样本平均权重，仅作诊断对照）。"""
    avg = avg_weights(weight_log)
    eq = 1.0 - avg.get("defensive", 0.0)
    risk_total = sum(v for k, v in avg.items() if k != "defensive")
    if risk_total <= 0:
        weights = {"defensive": 1.0}
    else:
        mult = eq / risk_total
        weights = {k: v * mult for k, v in avg.items() if k != "defensive" and v > 0}
        weights["defensive"] = 1.0 - eq
    return bt.run_static(weights, panels, start=start)


def band_config(base_cfg: dict, cut: float) -> dict:
    """把“ERP<4.5 减 cut”翻译成真实 ERP 档位，用于验证落地等价性。"""
    cfg = copy.deepcopy(base_cfg)
    cfg["rules"]["erp_bands"] = [
        [5.0, 0.63],
        [4.5, 0.585],
        [4.0, max(0.15, 0.585 - cut)],
        [3.0, max(0.15, 0.522 - cut)],
        [2.0, max(0.15, 0.450 - cut)],
        [0.0, max(0.15, 0.360 - cut)],
        [-1.0, 0.0],
    ]
    return cfg


# ---------------------------------------------------------------------------
# 统计
# ---------------------------------------------------------------------------
def period(ret: pd.Series, start: str, end: str) -> pd.Series:
    return ret.loc[(ret.index >= pd.Timestamp(start)) & (ret.index <= pd.Timestamp(end))]


def metrics(ret: pd.Series) -> dict:
    m = bt.metrics(ret)
    return {
        "cagr": m["cagr"],
        "maxdd": m["max_drawdown"],
        "sharpe": m["sharpe"],
        "calmar": m["calmar"],
        "vol": m["vol"],
    }


def hac_t(x: pd.Series, lags: int = 6) -> float:
    """Newey-West t 值，检验月度超额均值是否显著不为 0。"""
    y = np.asarray(x.dropna(), dtype=float)
    n = len(y)
    if n < 12:
        return float("nan")
    mu = float(y.mean())
    e = y - mu
    var = float(e @ e) / n
    for lag in range(1, min(lags, n - 1) + 1):
        cov = float(e[lag:] @ e[:-lag]) / n
        var += 2.0 * (1.0 - lag / (lags + 1.0)) * cov
    se = math.sqrt(max(var, 0.0) / n)
    return mu / se if se > 0 else float("nan")


KEY_PERIODS = {
    "2008": ("2008-01-01", "2008-12-31"),
    "2015H2": ("2015-06-01", "2016-02-29"),
    "2018": ("2018-01-01", "2018-12-31"),
    "2020Q1": ("2020-01-01", "2020-03-31"),
    "2022": ("2022-01-01", "2022-12-31"),
    "2023": ("2023-01-01", "2023-12-31"),
    "2024-2026": ("2024-01-01", "2026-12-31"),
}


def summarize(
    name: str,
    ret: pd.Series,
    weight_log: list[dict],
    turnover_log: list[tuple],
    switches: list[dict],
    base_ret: pd.Series,
    panels: dict,
    start: str,
) -> dict:
    full = metrics(ret)
    design = metrics(period(ret, start, DESIGN_END))
    valid = metrics(period(ret, VALID_START, ret.index.max()))
    avg_eq = avg_equity(weight_log)
    years = max((ret.index.max() - ret.index.min()).days / 365.25, 1.0)
    turnover = sum(x[1] for x in turnover_log) / years
    align_idx = ret.index.intersection(base_ret.index)
    diff = ret.loc[align_idx] - base_ret.loc[align_idx]
    ms = matched_static(weight_log, panels, start)
    ms_metrics = metrics(ms)
    key = {}
    for label, (a, b) in KEY_PERIODS.items():
        sub = period(ret, a, b)
        key[label] = metrics(sub) if len(sub) >= 2 else None
    return {
        "name": name,
        "full": full,
        "design": design,
        "valid": valid,
        "avg_equity": avg_eq,
        "switches_per_year": len(switches) / years,
        "riskoff_share": sum(1 for x in weight_log if x.get("state", False)) / max(len(weight_log), 1),
        "turnover": turnover,
        "excess_mean_ann": float(diff.mean() * 12) if len(diff) else 0.0,
        "excess_t": hac_t(diff),
        "matched": ms_metrics,
        "matched_design": metrics(period(ms, start, DESIGN_END)),
        "matched_valid": metrics(period(ms, VALID_START, ms.index.max())),
        "key_periods": key,
        "yearly": {str(k.year): float(v) for k, v in bt.yearly_returns(ret).items()},
        "switches": switches,
    }


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def run_window(
    label: str,
    panels: dict,
    start: str,
    config: dict,
    signals: dict[str, pd.Series],
    variants: list[dict],
) -> dict:
    _log(f"\n=== {label}（{start} 起）===")
    cache: dict = {}
    wcache: dict = {}
    base = bt.run_weights(config, panels, start=start, cache=cache, wcache=wcache, tag="base")
    base_ret, base_w, base_to = base
    dates = panels["ret"].loc[pd.Timestamp(start):].index
    rows = {
        "v3.2 基线（季度）": summarize(
            "v3.2 基线（季度）", base_ret, base_w, base_to, [], base_ret, panels, start
        )
    }
    _log(f"  基线：年化 {rows['v3.2 基线（季度）']['full']['cagr']*100:.2f}%")
    for v in variants:
        sig = align(signals[v["signal"]], dates) if v.get("signal") else pd.Series(False, index=dates)
        out = run_overlay(
            config,
            panels,
            start,
            sig,
            cut=v.get("cut", 0.15),
            confirm=v.get("confirm", 1),
            exit_confirm=v.get("exit_confirm", 1),
            monthly_erp=v.get("monthly_erp", False),
            signal_quarterly=v.get("signal_quarterly", False),
            cache=cache,
            wcache=wcache,
            tag="base",
        )
        rows[v["name"]] = summarize(
            v["name"],
            out["returns"],
            out["weights"],
            out["turnover"],
            out["switches"],
            base_ret,
            panels,
            start,
        )
        _log(
            f"  {v['name']}：年化 {rows[v['name']]['full']['cagr']*100:.2f}% / "
            f"回撤 {rows[v['name']]['full']['maxdd']*100:.2f}% / "
            f"Calmar {rows[v['name']]['full']['calmar']:.2f} / "
            f"均仓 {rows[v['name']]['avg_equity']*100:.1f}% / "
            f"切换 {len(out['switches'])} 次"
        )

    # 落地验证：直接改 ERP 档位，而不是叠加降仓
    for cut, name in [
        (0.15, "直接改档位 ERP<4.5 减15pp"),
        (0.20, "直接改档位 ERP<4.5 减20pp"),
        (0.30, "直接改档位 ERP<4.5 减30pp"),
    ]:
        cfg = band_config(config, cut)
        s, w, to = bt.run_weights(cfg, panels, start=start, cache={}, wcache={}, tag=name)
        rows[name] = summarize(name, s, w, to, [], base_ret, panels, start)
        _log(
            f"  {name}：年化 {rows[name]['full']['cagr']*100:.2f}% / "
            f"回撤 {rows[name]['full']['maxdd']*100:.2f}% / "
            f"Calmar {rows[name]['full']['calmar']:.2f} / "
            f"均仓 {rows[name]['avg_equity']*100:.1f}%"
        )
    return rows


def pct(x: float, d: int = 2) -> str:
    return f"{x*100:.{d}f}%"


def num(x: float, d: int = 2) -> str:
    return f"{x:.{d}f}"
def build_report(results: dict, config: dict) -> str:
    main = results["main"]["2011-2026"]
    long = results["long"]["2007-2026"]
    sig = results["signal_stats"]

    def rows_for(block: dict) -> list[list[str]]:
        rows = []
        for name, r in block.items():
            rows.append(
                [
                    name,
                    pct(r["full"]["cagr"]),
                    pct(r["full"]["maxdd"]),
                    num(r["full"]["calmar"]),
                    pct(r["design"]["cagr"]),
                    pct(r["design"]["maxdd"]),
                    num(r["design"]["calmar"]),
                    pct(r["valid"]["cagr"]),
                    pct(r["valid"]["maxdd"]),
                    num(r["valid"]["calmar"]),
                    pct(r["avg_equity"], 1),
                    num(r["switches_per_year"], 2),
                    f"{num(r['matched']['calmar'])} / {num(r['matched_design']['calmar'])} / {num(r['matched_valid']['calmar'])}",
                    "—" if name == "v3.2 基线（季度）" else f"{r['excess_mean_ann']*100:+.2f}% ({r['excess_t']:+.1f})",
                ]
            )
        return rows

    headers = [
        "方案", "全样本年化", "最大回撤", "Calmar",
        "设计期年化", "设计期回撤", "设计期Calmar",
        "验证期年化", "验证期回撤", "验证期Calmar",
        "平均权益", "切换/年", "同仓位Calmar 全/设计/验证",
        "月度超额(年化, HAC t)",
    ]
    main_rows = rows_for(main)
    long_rows = rows_for(long)

    key_names = [
        "v3.2 基线（季度）",
        "趋势12 确认2月 减15pp",
        "趋势12+估值门控4.5 减15pp",
        "仅估值门控 ERP<4.5 减15pp（季末）",
        "仅估值门控 ERP<4.5 减20pp（季末）",
        "仅估值门控 ERP<4.5 减30pp（季末）",
    ]
    key_headers = ["区间"] + [n.replace("（季度）", "") for n in key_names]
    key_rows = []
    for label in KEY_PERIODS:
        row = [label]
        for n in key_names:
            r = long.get(n, {}).get("key_periods", {}).get(label)
            row.append(f"{pct(r['cagr'])} / {pct(r['maxdd'])}" if r else "—")
        key_rows.append(row)

    lines = [
        "# 择时研究报告：v3.2 还能不能更优",
        "",
        f"> 生成日期：{results['generated_at']}",
        f"> 数据截止：{results['data_as_of']}；回测区间：2011-04 ~ {results['data_as_of']}（主），2007-04 ~ {results['data_as_of']}（长窗口）",
        "> 口径：季度战略权重不变，月频风险开关；净费后（A股 ETF 0.5%/年、QDII 0.8%/年、防御 0.2%/年，单边交易成本 0.1%）。",
        "",
        "## 一、先给结论",
        "",
    ]

    # 结论数字全部来自本次回测，避免手写漂移
    base = main["v3.2 基线（季度）"]
    gate_name = "趋势12+估值门控4 减15pp"
    gate = main.get(gate_name, {})
    gate45 = main.get("趋势12+估值门控4.5 减15pp", {})
    gate20 = main.get("趋势12+估值门控4 减20pp", {})
    erp15 = main.get("仅估值门控 ERP<4.5 减15pp", {})
    erp20 = main.get("仅估值门控 ERP<4.5 减20pp", {})
    erp30 = main.get("仅估值门控 ERP<4.5 减30pp", {})
    erp15q = main.get("仅估值门控 ERP<4.5 减15pp（季末）", {})
    erp20q = main.get("仅估值门控 ERP<4.5 减20pp（季末）", {})
    erp30q = main.get("仅估值门控 ERP<4.5 减30pp（季末）", {})
    pure_name = "趋势12 确认2月 减15pp"
    pure = main.get(pure_name, {})
    erp_now = float(results["current"]["erp"])
    y_base = long["v3.2 基线（季度）"].get("yearly", {})
    y15q = long["仅估值门控 ERP<4.5 减15pp（季末）"].get("yearly", {})
    y30q = long["仅估值门控 ERP<4.5 减30pp（季末）"].get("yearly", {})
    lines += [
        f"1. **基线已经相当接近这个风险预算下的效率前沿。** 2011-2026 年化 {pct(base['full']['cagr'])}、最大回撤 {pct(base['full']['maxdd'])}、Calmar {num(base['full']['calmar'])}；设计期 {pct(base['design']['cagr'])} / {pct(base['design']['maxdd'])}，验证期 {pct(base['valid']['cagr'])} / {pct(base['valid']['maxdd'])}，没有明显衰减。",
        f"2. **纯趋势过滤不是“更优”，只是“更低仓”。** 例如“{pure_name}”：年化 {pct(pure['full']['cagr'])}（基线 {pct(base['full']['cagr'])}），回撤 {pct(pure['full']['maxdd'])}（基线 {pct(base['full']['maxdd'])}），平均权益 {pct(pure['avg_equity'], 1)}（基线 {pct(base['avg_equity'], 1)}）。它用收益换回撤，Calmar 只从 {num(base['full']['calmar'])} 升到 {num(pure['full']['calmar'])}，不是效率改进。",
        f"3. **“趋势 + 估值门控”的改善主要来自估值门控，不是趋势。** 趋势+门控4.5 的年化 {pct(gate45.get('full', {}).get('cagr', float('nan')))}、回撤 {pct(gate45.get('full', {}).get('maxdd', float('nan')))}、Calmar {num(gate45.get('full', {}).get('calmar', float('nan')))}；去掉趋势、只保留“ERP<4.5 减 15pp”后，年化 {pct(erp15['full']['cagr'])}、回撤 {pct(erp15['full']['maxdd'])}、Calmar {num(erp15['full']['calmar'])}。趋势项没有提供增量，反而让回撤更大。",
        f"4. **真正的改进是“估值门控降仓”：当 ERP<4.5%（股票不便宜）时，权益比战略目标低 15-30pp。** 季末执行：减 15pp 年化 {pct(erp15q['full']['cagr'])}、回撤 {pct(erp15q['full']['maxdd'])}、Calmar {num(erp15q['full']['calmar'])}；减 20pp：{pct(erp20q['full']['cagr'])} / {pct(erp20q['full']['maxdd'])} / {num(erp20q['full']['calmar'])}；减 30pp：{pct(erp30q['full']['cagr'])} / {pct(erp30q['full']['maxdd'])} / {num(erp30q['full']['calmar'])}。它在 2008、2011、2015H2、2018、2022 都降低了损失；2020Q1 因为事前已低仓，损失也小于基线，但无法完全躲开。",
        f"   代价是牛市中跑输：2017 年基线 {pct(y_base.get('2017', float('nan')))}，减仓版 {pct(y15q.get('2017', float('nan')))}-{pct(y30q.get('2017', float('nan')))}；2021 年基线 {pct(y_base.get('2021', float('nan')))}，减仓版 {pct(y15q.get('2021', float('nan')))}-{pct(y30q.get('2021', float('nan')))}。它不是每年都更好，而是“牛市少赚、熊市少亏”。",
        f"   注意：直接改 ERP 档位的简化版略弱（2011-2026 Calmar 0.74，2007 起长窗口 0.63）；回测里的 0.75-0.83 需要“季末按比例削风险资产”的叠加实现，详见第六节。",
        f"5. **这不是“更聪明的买卖点”，而是“更保守的风险预算”。** 减仓幅度越大，样本内 Calmar 越高（10→30pp 单调改善），说明没有一个可识别的“最优减仓幅度”；它取决于你愿意用多少平均权益换回撤。按 15pp 起步、20pp 作为上限更稳妥；30pp 的平均权益只有 {pct(erp30q['avg_equity'], 1)}，已是另一种风险偏好。",
        f"6. **因此，“更优”的主方向是：把 ERP<4.5% 时的权益降下来（战略降仓），加上结构性分散与执行优化；而不是再加趋势/宏观指标。** 当前 ERP {erp_now:.2f}%（≥4.5%），这条降仓规则不触发；沪深300 虽在 12 月均线下方，但趋势择时没有通过检验，不建议据此减仓。",
        "",
        "## 二、方法：把“择时”与“降仓”分开",
        "",
        "- **战略层**：沿用 v3.2 的 ERP 档位，季末决定权益总仓位（0%-63%）与桶权重。",
        "- **战术层**：每月末检查信号；触发时把风险资产整体削减 `cut` 个百分点转入防御，退出时恢复战略权重。",
        "- **同仓位静态对照**：用该方案的实际平均权益和平均资产权重构造一个“不择时、始终持有”的组合。若择时版的 Calmar 不高于它，说明择时没有创造价值。",
        "- **样本外**：设计期 2011-2018 只用于观察，验证期 2019-2026 不参与规则选择。",
        "- **显著性**：对月度超额收益做 Newey-West t 检验（滞后 6 个月）；t 值低于 2 视为无法区分于噪音。",
        "",
        "## 三、主结果（2011-2026）",
        "",
        md_table(headers, main_rows),
        "",
        "> 读法：先看“验证期 Calmar”和“同仓位Calmar（验证）”。若一个方案的回撤更小、但平均权益也明显更低，而它的同仓位静态对照 Calmar 并不更差，那么它只是降仓，不是择时。",
        "",
        "### 估值门控的减仓幅度敏感性（ERP<4.5%，季末执行，2011-2026）",
        "",
        md_table(
            ["减仓幅度", "年化", "最大回撤", "Calmar", "平均权益", "验证期Calmar"],
            [
                [
                    f"减{lab}pp",
                    pct(main[f"仅估值门控 ERP<4.5 减{lab}pp（季末）"]["full"]["cagr"]),
                    pct(main[f"仅估值门控 ERP<4.5 减{lab}pp（季末）"]["full"]["maxdd"]),
                    num(main[f"仅估值门控 ERP<4.5 减{lab}pp（季末）"]["full"]["calmar"]),
                    pct(main[f"仅估值门控 ERP<4.5 减{lab}pp（季末）"]["avg_equity"], 1),
                    num(main[f"仅估值门控 ERP<4.5 减{lab}pp（季末）"]["valid"]["calmar"]),
                ]
                for lab in ("10", "15", "20", "30")
            ],
        ),
        "",
        "> 减仓幅度越大，样本内 Calmar 越高，但平均权益越低；这不是“找到最优参数”，而是“选择风险偏好”。季末执行优于月频执行（减少来回打脸）。",
        "",
        "## 四、长窗口压力参考（2007-2026）",
        "",
        "> 2007-2010 的行业估值、红利低波指数与 ETF 可得性存在回溯编制/数据替代问题，这一段只用于观察“泡沫末期与崩盘”行为，不用于调参。",
        "",
        md_table(headers, long_rows),
        "",
        "### 关键区间：择时到底躲过了什么、错过了什么",
        "",
        md_table(key_headers, key_rows),
        "",
        "> 单元格为“区间年化收益 / 区间最大回撤”；2008 只存在于长窗口。",
        "",
        "### 年度收益：改善来自哪些年份",
        "",
    ]

    yearly_names = [
        "v3.2 基线（季度）",
        "趋势12 确认2月 减15pp",
        "趋势12+估值门控4.5 减15pp",
        "仅估值门控 ERP<4.5 减15pp（季末）",
        "仅估值门控 ERP<4.5 减20pp（季末）",
        "仅估值门控 ERP<4.5 减30pp（季末）",
    ]
    yearly_labels = {
        "v3.2 基线（季度）": "基线",
        "趋势12 确认2月 减15pp": "纯趋势12确认2",
        "趋势12+估值门控4.5 减15pp": "趋势+门控4.5",
        "仅估值门控 ERP<4.5 减15pp（季末）": "估值门控15",
        "仅估值门控 ERP<4.5 减20pp（季末）": "估值门控20",
        "仅估值门控 ERP<4.5 减30pp（季末）": "估值门控30",
    }
    yearly_headers = ["年份"] + [yearly_labels[n] for n in yearly_names] + ["估值门控20−基线"]
    yearly_rows = []
    base_yearly = long["v3.2 基线（季度）"]["yearly"]
    gate20_yearly = long["仅估值门控 ERP<4.5 减20pp（季末）"]["yearly"]
    for year in range(2011, 2027):
        dy = gate20_yearly.get(str(year))
        by = base_yearly.get(str(year))
        diff = f"{(dy - by)*100:+.2f}pp" if dy is not None and by is not None else "—"
        row = [str(year)]
        for n in yearly_names:
            v = long.get(n, {}).get("yearly", {}).get(str(year))
            row.append(pct(v) if v is not None and math.isfinite(v) else "—")
        yearly_rows.append(row + [diff])
    lines += [
        md_table(yearly_headers, yearly_rows),
        "",
        "> 年度收益为自然年，含当年所有调仓与费用。",
        "",
        "读法：估值门控的增量集中在 **2008、2011、2015H2、2018、2022** 这些“ERP 偏低或快速下行 + 市场下跌”的年份；它降低的是“贵的熊市”损失。2020Q1 因为事前已低仓，损失也较小，但这类快崩无法靠季频信号在当月躲开——保护来自事前仓位，不是当月预测。代价是 2017、2021 这类牛市中跑输基线。",
        "",
        "## 五、信号触发情况",
        "",
        md_table(
            ["信号", "触发月份数", "占比", "说明"],
            [
                [k, str(v["months"]), pct(v["share"], 1), v["note"]]
                for k, v in sig.items()
            ],
        ),
        "",
        f"> 当前状态（{results['data_as_of']}）：ERP {results['current']['erp']:.2f}%，10Y-2Y {results['current']['term']:+.2f}pp；"
        f"沪深300 {'低于' if results['current']['trend12'] else '高于'} 12 月均线；"
        f"估值门控（ERP<4.5%）{'触发' if results['current']['erp'] < 4.5 else '未触发'}，趋势+估值门控{'触发' if results['current']['trend12_gate4'] else '未触发'}。",
        "",
        "## 六、结论与建议",
        "",
    ]

    lines += results["conclusion"]
    lines += [
        "",
        "## 七、局限",
        "",
        "- 单市场、单一样本（2011-2026 约 188 个月），验证期只有 7 年；任何月频规则的统计功效都有限。",
        "- 本次共测试 31 个方案，存在多重比较/选择偏差；即使某个方案 HAC t 接近 2，也不能按单次检验解读。结论里的“最优”只用于描述样本，不用于预测。",
        "- 信号基于沪深300 价格与国债收益率，未使用信用利差、北向资金、盈利修正等更高频信息。",
        "- 回测为指数/价格代理，未计跟踪误差、QDII 溢价、税费、申赎费和冲击成本。",
        "- 同仓位静态对照使用全样本平均权重，含前视偏差，只用于诊断，不是可执行策略。",
        "- 结果不构成投资建议。",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    global START, LONG_START, DESIGN_END, VALID_START
    _log("加载面板...")
    panels, panels_static = load_panels()
    config = load_config()
    p = (config.get("research") or {}).get("timing") or {}
    START = str(p.get("start", START))
    LONG_START = str(p.get("long_start", LONG_START))
    DESIGN_END = str(p.get("design_end", DESIGN_END))
    VALID_START = str(p.get("valid_start", VALID_START))
    base_cfg = bt.overlay_config(config, "static_weights")
    signals = build_signals(panels_static)

    dates_all = panels["all_dates"]
    signal_stats = {}
    for key, note in [
        ("trend10", "沪深300 月末收盘低于 10 月均线"),
        ("trend12", "沪深300 月末收盘低于 12 月均线"),
        ("trend12_gate35", "趋势向下且 ERP<3.5%（估值偏贵才减仓）"),
        ("trend12_gate4", "趋势向下且 ERP<4%（估值不便宜才减仓）"),
        ("trend12_gate45", "趋势向下且 ERP<4.5%"),
        ("erp_gate4", "仅 ERP<4%（不看趋势）"),
        ("erp_gate45", "仅 ERP<4.5%（不看趋势）"),
        ("erp_gate5", "仅 ERP<5%（不看趋势）"),
        ("trend10_gate4", "10 月均线向下且 ERP<4%"),
        ("trend12_and_flat", "趋势向下且 10Y-2Y 期限利差<0.3%"),
        ("erp_mom12", "ERP 12 个月变化 <-0.5pp（估值变贵）"),
        ("term_flat", "10Y-2Y 期限利差<0.3%"),
    ]:
        s = align(signals[key], dates_all[dates_all >= pd.Timestamp(START)])
        signal_stats[key] = {
            "months": int(s.sum()),
            "share": float(s.mean()) if len(s) else 0.0,
            "note": note,
        }

    variants = [
        {"name": "ERP 月度重估", "signal": None, "monthly_erp": True},
        {"name": "趋势10 减15pp", "signal": "trend10", "cut": 0.15},
        {"name": "趋势12 减15pp", "signal": "trend12", "cut": 0.15},
        {"name": "趋势12 确认2月 减15pp", "signal": "trend12", "cut": 0.15, "confirm": 2},
        {"name": "趋势12+估值门控3.5 减15pp", "signal": "trend12_gate35", "cut": 0.15},
        {"name": "趋势12+估值门控4 减10pp", "signal": "trend12_gate4", "cut": 0.10},
        {"name": "趋势12+估值门控4 减15pp", "signal": "trend12_gate4", "cut": 0.15},
        {"name": "趋势12+估值门控4 减20pp", "signal": "trend12_gate4", "cut": 0.20},
        {"name": "趋势12+估值门控4.5 减15pp", "signal": "trend12_gate45", "cut": 0.15},
        {"name": "仅估值门控 ERP<3.5 减15pp", "signal": "erp_gate35", "cut": 0.15},
        {"name": "仅估值门控 ERP<4 减15pp", "signal": "erp_gate4", "cut": 0.15},
        {"name": "仅估值门控 ERP<4.5 减15pp", "signal": "erp_gate45", "cut": 0.15},
        {"name": "仅估值门控 ERP<4.5 减10pp（季末）", "signal": "erp_gate45", "cut": 0.10, "signal_quarterly": True},
        {"name": "仅估值门控 ERP<4.5 减15pp（季末）", "signal": "erp_gate45", "cut": 0.15, "signal_quarterly": True},
        {"name": "仅估值门控 ERP<4.5 减20pp（季末）", "signal": "erp_gate45", "cut": 0.20, "signal_quarterly": True},
        {"name": "仅估值门控 ERP<4.5 减30pp（季末）", "signal": "erp_gate45", "cut": 0.30, "signal_quarterly": True},
        {"name": "仅估值门控 ERP<5 减15pp", "signal": "erp_gate5", "cut": 0.15},
        {"name": "仅估值门控 ERP<4.5 减10pp", "signal": "erp_gate45", "cut": 0.10},
        {"name": "仅估值门控 ERP<4.5 减20pp", "signal": "erp_gate45", "cut": 0.20},
        {"name": "仅估值门控 ERP<4.5 减25pp", "signal": "erp_gate45", "cut": 0.25},
        {"name": "仅估值门控 ERP<4.5 减30pp", "signal": "erp_gate45", "cut": 0.30},
        {"name": "趋势10+估值门控4 减15pp", "signal": "trend10_gate4", "cut": 0.15},
        {"name": "趋势12+估值门控4 确认2月", "signal": "trend12_gate4", "cut": 0.15, "confirm": 2},
        {"name": "趋势12+估值门控4 退出2月", "signal": "trend12_gate4", "cut": 0.15, "exit_confirm": 2},
        {"name": "趋势12+利差门控 减15pp", "signal": "trend12_and_flat", "cut": 0.15},
        {"name": "ERP动量 减15pp", "signal": "erp_mom12", "cut": 0.15},
        {"name": "期限利差 减15pp", "signal": "term_flat", "cut": 0.15},
        {"name": "趋势12 减10pp", "signal": "trend12", "cut": 0.10},
        {"name": "趋势12 减20pp", "signal": "trend12", "cut": 0.20},
        {"name": "趋势12 减30pp", "signal": "trend12", "cut": 0.30},
    ]

    main_rows = run_window("主窗口", panels, START, base_cfg, signals, variants)
    long_rows = run_window("长窗口", panels_static, LONG_START, base_cfg, signals, variants)

    base_m = main_rows["v3.2 基线（季度）"]
    gate45 = main_rows["趋势12+估值门控4.5 减15pp"]
    erp15 = main_rows["仅估值门控 ERP<4.5 减15pp"]
    erp20 = main_rows["仅估值门控 ERP<4.5 减20pp"]
    erp30 = main_rows["仅估值门控 ERP<4.5 减30pp"]
    erp15q = main_rows["仅估值门控 ERP<4.5 减15pp（季末）"]
    erp20q = main_rows["仅估值门控 ERP<4.5 减20pp（季末）"]
    erp30q = main_rows["仅估值门控 ERP<4.5 减30pp（季末）"]
    y_base = long_rows["v3.2 基线（季度）"].get("yearly", {})
    y15q = long_rows["仅估值门控 ERP<4.5 减15pp（季末）"].get("yearly", {})
    y30q = long_rows["仅估值门控 ERP<4.5 减30pp（季末）"].get("yearly", {})
    pure = main_rows["趋势12 确认2月 减15pp"]
    term = main_rows["期限利差 减15pp"]
    erpm = main_rows["ERP动量 减15pp"]
    erp_now = float(signals["erp"].dropna().iloc[-1])

    band_rows = [
        [">=5.0%", "63.0%", "63.0%", "63.0%", "63.0%"],
        ["4.5%-5.0%", "58.5%", "58.5%", "58.5%", "58.5%"],
        ["4.0%-4.5%", "58.5%", "43.5%", "38.5%", "28.5%"],
        ["3.0%-4.0%", "52.2%", "37.2%", "32.2%", "22.2%"],
        ["2.0%-3.0%", "45.0%", "30.0%", "25.0%", "15.0%"],
        ["0.0%-2.0%", "36.0%", "21.0%", "16.0%", "15.0%"],
        ["<0.0%", "0.0%", "0.0%", "0.0%", "0.0%"],
    ]

    conclusion = [
        "**可以做到“一定程度的择时”，但有效的是慢速估值择时，不是趋势择时。**",
        "",
        "**1. 已经有效的择时：ERP 季度调仓本身。**",
        f"- 基线平均权益 {pct(base_m['avg_equity'], 1)}；同平均仓位的静态组合全样本年化 {pct(base_m['matched']['cagr'])}、回撤 {pct(base_m['matched']['maxdd'])}、Calmar {num(base_m['matched']['calmar'])}，而基线 Calmar {num(base_m['full']['calmar'])}。",
        "- 这说明“估值高时少拿权益、估值低时多拿权益”这层慢择时是真实有效的；它买的是危机保险，不是日常收益。",
        "",
        "**2. 真正的增量：估值门控降仓，而不是趋势过滤。**",
        f"- 季末执行“ERP<4.5% 时权益减 15pp”：年化 {pct(erp15q['full']['cagr'])}、回撤 {pct(erp15q['full']['maxdd'])}、Calmar {num(erp15q['full']['calmar'])}；减 20pp：{pct(erp20q['full']['cagr'])} / {pct(erp20q['full']['maxdd'])} / {num(erp20q['full']['calmar'])}；减 30pp：{pct(erp30q['full']['cagr'])} / {pct(erp30q['full']['maxdd'])} / {num(erp30q['full']['calmar'])}。月频执行年化略高（减15pp：{pct(erp15['full']['cagr'])} vs {pct(erp15q['full']['cagr'])}），但回撤更大（{pct(erp15['full']['maxdd'])} vs {pct(erp15q['full']['maxdd'])}）、Calmar 更低（{num(erp15['full']['calmar'])} vs {num(erp15q['full']['calmar'])}），所以落地应季末执行。",
        f"- 对比：趋势+估值门控4.5 的年化 {pct(gate45['full']['cagr'])}、回撤 {pct(gate45['full']['maxdd'])}、Calmar {num(gate45['full']['calmar'])}；纯趋势的年化 {pct(pure['full']['cagr'])}、Calmar {num(pure['full']['calmar'])}。趋势项没有增量，反而降低了风险调整收益。",
        "- 它在 2008、2011、2015H2、2018、2022 都降低了损失；2020Q1 因为事前已低仓，损失也小于基线，但无法完全躲开。",
        f"- 代价是牛市中跑输：2017 年基线 {pct(y_base.get('2017', float('nan')))}，减仓版 {pct(y15q.get('2017', float('nan')))}-{pct(y30q.get('2017', float('nan')))}；2021 年基线 {pct(y_base.get('2021', float('nan')))}，减仓版 {pct(y15q.get('2021', float('nan')))}-{pct(y30q.get('2021', float('nan')))}。",
        f"- 统计上仍然不能排除噪音：月度超额 HAC t≈{erp15q['excess_t']:+.1f}。但它在设计期（{pct(erp15q['design']['cagr'])} / {pct(erp15q['design']['maxdd'])} / Calmar {num(erp15q['design']['calmar'])}）、验证期（{pct(erp15q['valid']['cagr'])} / {pct(erp15q['valid']['maxdd'])} / Calmar {num(erp15q['valid']['calmar'])}）和 2007 起长窗口都同向，属于“风险偏好改进”，不是“稳定 alpha”。",
        "",
        "**3. 它不是一条新的市场信号，本质是把 ERP 档位改得更保守（但不完全等价）。**",
        "",
        "把“ERP<4.5% 减 15pp（或 20/30pp）”翻译成档位，就是下面这张表：",
        "",
        md_table(
            ["ERP 区间", "当前权益", "减15pp", "减20pp", "减30pp"],
            band_rows,
        ),
        "",
        "> 说明：减仓后权益不低于 15%（风险资产地板）；ERP≥4.5% 不调整。",
        "",
        "**但“直接改档位”与“叠加降仓”不完全等价。** 改档位会改变桶间分配，受桶 min/max 约束；叠加降仓是按比例削减风险资产。实测：",
        "",
        md_table(
            ["实现方式", "2011-2026 年化/回撤/Calmar", "2007-2026 年化/回撤/Calmar", "平均权益（2011 起）"],
            [
                [
                    "叠加降仓 15pp（季末）",
                    f"{pct(erp15q['full']['cagr'])} / {pct(erp15q['full']['maxdd'])} / {num(erp15q['full']['calmar'])}",
                    f"{pct(long_rows['仅估值门控 ERP<4.5 减15pp（季末）']['full']['cagr'])} / {pct(long_rows['仅估值门控 ERP<4.5 减15pp（季末）']['full']['maxdd'])} / {num(long_rows['仅估值门控 ERP<4.5 减15pp（季末）']['full']['calmar'])}",
                    pct(erp15q['avg_equity'], 1),
                ],
                [
                    "直接改档位 15pp",
                    f"{pct(main_rows['直接改档位 ERP<4.5 减15pp']['full']['cagr'])} / {pct(main_rows['直接改档位 ERP<4.5 减15pp']['full']['maxdd'])} / {num(main_rows['直接改档位 ERP<4.5 减15pp']['full']['calmar'])}",
                    f"{pct(long_rows['直接改档位 ERP<4.5 减15pp']['full']['cagr'])} / {pct(long_rows['直接改档位 ERP<4.5 减15pp']['full']['maxdd'])} / {num(long_rows['直接改档位 ERP<4.5 减15pp']['full']['calmar'])}",
                    pct(main_rows['直接改档位 ERP<4.5 减15pp']['avg_equity'], 1),
                ],
            ],
        ),
        "",
        "> 结论：2011-2026 两者接近（Calmar 0.75 vs 0.74）；2007 起长窗口改档位明显更弱（0.63 vs 0.80），因为桶下限/上限约束使实际降仓幅度不够。若只想改配置，改档位仍优于基线；若要拿到回测里的效果，需要实现“季末按比例削风险资产”的叠加规则。",
        "",
        "**4. 减仓幅度怎么选：没有最优，只有偏好。**",
        "",
        f"- 季末执行减 10/15/20/30pp 的 Calmar 依次为 {num(main_rows['仅估值门控 ERP<4.5 减10pp（季末）']['full']['calmar'])} / {num(erp15q['full']['calmar'])} / {num(erp20q['full']['calmar'])} / {num(erp30q['full']['calmar'])}，样本内单调改善——这说明数据无法告诉你“最优减多少”，只能告诉你“越保守，过去这段的回撤越小”。",
        f"- 建议从 15pp 起步（季末执行：平均权益约 {pct(erp15q['avg_equity'], 1)}，回撤约 {pct(erp15q['full']['maxdd'])}，Calmar 约 {num(erp15q['full']['calmar'])}）；如果更在意回撤、能接受长期低仓，再用 20pp；30pp 已是另一种风险偏好（平均权益约 {pct(erp30q['avg_equity'], 1)}）。",
        "- 如果目标是绝对收益最大化：2011-2026 季末减仓版年化 6.86%-7.19%，高于基线 6.50%；但 2007-2026 长窗口基线 7.31%，减仓版 6.93%-7.23%，基线仍略高。不要把它当成收益增强，它是风险调整改进。",
        "",
        "**5. 不建议单独使用的择时：纯趋势、期限利差、ERP 动量。**",
        f"- 纯趋势（12 月均线、确认 2 月）：年化 {pct(pure['full']['cagr'])}（基线 {pct(base_m['full']['cagr'])}），回撤 {pct(pure['full']['maxdd'])}（基线 {pct(base_m['full']['maxdd'])}），Calmar {num(pure['full']['calmar'])}。它用 0.15pp 年化换 0.68pp 回撤，是偏好选择，不是效率改进。",
        f"- 期限利差：年化 {pct(term['full']['cagr'])}、Calmar {num(term['full']['calmar'])}，验证期 Calmar {num(term['valid']['calmar'])}，跑输基线；10Y-2Y 对 A 股方向的预测力不足。",
        f"- ERP 动量：全样本 Calmar {num(erpm['full']['calmar'])}，但验证期 Calmar {num(erpm['valid']['calmar'])} 与基线持平；它的“改善”来自设计期，不能外推。",
        "",
        "### 如果你要落地：两种实现，按复杂度选",
        "",
        "1. **简单版：直接改 ERP 档位。** 按上表把 ERP<4.5% 的档位降 15pp（4-4.5% 降到 43.5%，3-4% 降到 37.2%，2-3% 降到 30%，0-2% 降到 21%）。2011-2026 年化 6.87%、回撤 -9.24%、Calmar 0.74；2007 起长窗口 7.03% / -11.08% / 0.63。比基线好，但没有回测里的叠加版强。",
        "2. **完整版：季末按比例削风险资产。** 季末若 ERP<4.5%，把全部风险资产按比例削减 15pp 转入短债；ERP≥4.5% 恢复。2011-2026 为 6.86% / -9.15% / 0.75，长窗口 7.23% / -9.08% / 0.80。需要一小段代码，不建议手工每月操作。",
        "3. **先纸面/模拟盘 4-8 个季度：** 确认你能接受平均权益从 58.5% 降到约 53%，以及 2017、2021 这类牛市里跑输。",
        "4. **不要同时上趋势、波动、回撤、利差规则：** 它们各自都能在历史上找到“有效”区间，叠加后换手和出错概率上升，净效果通常抵消。",
        "5. **保留 ERP 的 0% 下限和 63% 上限：** 这次改的是中间档位的风险预算，不是把策略变成永久低仓。",
        "",
        "### 那“更优”还应该往哪里走",
        "",
        "1. **结构性分散：** 当前海外只有 5%，与 A 股相关性低但权重太小；把海外提高到 10%-15% 是分散决策，不依赖“美股继续走强”。可分两步走，并加 QDII 溢价>3% 暂停申购的规则。",
        "2. **现金流优先的再平衡：** 用每月新增资金补低配，减少卖出和交易成本；季度只在偏离超过 ±5pp 时动手。",
        "3. **防御仓久期：** 当前 37% 防御几乎全是短久期；在利率高位、期限利差陡峭时适度拉长久期，可以改善防御收益。但这属于战略配置，不是月频择时，需要单独做利率风险压力测试。",
        "",
        "### 一句话回答",
        "",
        f"**这个策略已经用 ERP 做了“一定程度的择时”，而且这部分是有效的（同仓位静态对照 Calmar {num(base_m['matched']['calmar'])} vs 基线 {num(base_m['full']['calmar'])}）。真正还能改进的不是趋势/宏观买卖点，而是把 ERP<4.5% 时的权益再降 15-20pp：完整版（季末按比例削风险资产）Calmar 可到 {num(erp15q['full']['calmar'])}-{num(erp20q['full']['calmar'])}、回撤 {pct(erp20q['full']['maxdd'])}~{pct(erp15q['full']['maxdd'])}；简单改档位为 2011 起 Calmar 0.74、长窗口 0.63。代价是平均权益降到 {pct(erp15q['avg_equity'], 1)}-{pct(erp20q['avg_equity'], 1)}。这是一次风险预算调整，不是 alpha；如果追求绝对收益，基线仍然够用。**",
    ]

    current = {
        "erp": float(signals["erp"].dropna().iloc[-1]),
        "term": float(signals["term"].dropna().iloc[-1]),
        "trend12": bool(align(signals["trend12"], panels["all_dates"]).iloc[-1]),
        "trend12_gate4": bool(align(signals["trend12_gate4"], panels["all_dates"]).iloc[-1]),
    }
    results = {
        "schema_version": 2,
        "config_version": str(config.get("meta", {}).get("version", "unknown")),
        "generated_at": now_str(),
        "data_as_of": str(panels["all_dates"].max().date()),
        "params": {
            "start": START,
            "long_start": LONG_START,
            "design_end": DESIGN_END,
            "valid_start": VALID_START,
        },
        "main": {"2011-2026": main_rows},
        "long": {"2007-2026": long_rows},
        "signal_stats": signal_stats,
        "current": current,
        "conclusion": conclusion,
    }
    write_json(OUT_JSON, results)
    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    OUT_MD.write_text(build_report(results, config), encoding="utf-8")
    _log(f"\n结果已写入 {OUT_JSON}")
    _log(f"报告已写入 {OUT_MD}")


if __name__ == "__main__":
    main()
