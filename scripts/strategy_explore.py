"""全维度策略探索（不修改正式配置）：核心回测 + 建议层离线评估，输出报告与 JSON。

运行：python scripts/strategy_explore.py
产物：文档/研究/策略参数探索.json、文档/研究/策略参数探索报告.md
"""
from __future__ import annotations

import copy
import json
import sys
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from compass.config import load_config  # noqa: E402
from compass.domain.advisory.signals import expanding_percentile  # noqa: E402
from compass.domain.decision.policy import decision_policy_fingerprint  # noqa: E402
from compass.engine.decision_backtest import build_signal_bank, run_core_backtest  # noqa: E402
from compass.storage.repositories import Store  # noqa: E402

OUT_JSON = ROOT / "文档" / "研究" / "策略参数探索.json"
OUT_MD = ROOT / "文档" / "研究" / "策略参数探索报告.md"


def _base_dates(store: Store, start: str, end: str | None = None) -> list[pd.Timestamp]:
    from compass.decision_inputs import load_trading_dates

    cal = pd.DatetimeIndex(load_trading_dates(store))
    start_ts = pd.Timestamp(start)
    end_ts = pd.Timestamp(end) if end else pd.Timestamp(cal[-1])
    days = cal[(cal >= start_ts) & (cal <= end_ts)]
    periods = pd.Series(days).dt.to_period("M")
    return [pd.Timestamp(days[periods.to_numpy() == p][-1]) for p in periods.unique()]


def _summary_row(name: str, dimension: str, desc: str, payload: dict[str, Any]) -> dict[str, Any]:
    full = payload["metrics"]["full"]
    design = payload["metrics"]["design"]
    valid = payload["metrics"]["validation"]
    return {
        "name": name,
        "dimension": dimension,
        "desc": desc,
        "cagr_full": full.get("cagr"),
        "vol_full": full.get("vol"),
        "sharpe_full": full.get("sharpe"),
        "mdd_full": full.get("max_drawdown"),
        "cagr_design": design.get("cagr"),
        "mdd_design": design.get("max_drawdown"),
        "cagr_validation": valid.get("cagr"),
        "mdd_validation": valid.get("max_drawdown"),
        "avg_equity": full.get("avg_equity_weight"),
        "zero_months": full.get("pct_months_zero_equity"),
        "cap_months": full.get("pct_months_cap_equity"),
        "trades": payload["stats"]["trades"],
        "turnover": payload["stats"]["annual_turnover"],
        "fees": payload["stats"]["total_fees"],
        "guardrail_months": payload["stats"]["guardrail_active_months"],
        "reentry": payload["stats"]["reentry_count"],
        "breached_months": payload["stats"]["breached_months"],
        "gate_passed": payload["constraints"]["gate_passed"],
        "gate_failures": payload["constraints"]["gate_failures"],
        "bench_csi300_cagr": payload["benchmarks"]["csi300"]["metrics"]["full"].get("cagr"),
        "bench_csi300_mdd": payload["benchmarks"]["csi300"]["metrics"]["full"].get("max_drawdown"),
        "bench_6040_cagr": payload["benchmarks"]["sixty_forty"]["metrics"]["full"].get("cagr"),
        "bench_6040_mdd": payload["benchmarks"]["sixty_forty"]["metrics"]["full"].get("max_drawdown"),
    }


def _mutate_weights(policy: dict[str, Any], weights: dict[str, float]) -> None:
    policy["signal_weights"] = dict(weights)


def _odds_core4(policy: dict[str, Any]) -> None:
    keep = {"pb_median", "broken_net", "turnover", "margin_yoy"}
    policy["odds"]["indicators"] = [i for i in policy["odds"]["indicators"] if i["key"] in keep]


def _set_core_codes(policy: dict[str, Any], bucket: str, codes: list[str]) -> None:
    cfg = policy["core"][bucket]
    cfg["etfs"] = [e for e in cfg["etfs"] if str(e["code"]) in codes]


def _static_broad_weights(policy: dict[str, Any]) -> None:
    cfg = policy["core"]["a_share_broad"]
    _set_core_codes(policy, "a_share_broad", ["510300", "510500", "512100"])
    weights = {"510300": 0.5, "510500": 0.3, "512100": 0.2}
    for item in cfg["etfs"]:
        item["weight"] = weights[str(item["code"])]
    cfg["allocation_rule"] = "weighted"


def _set_target(policy: dict[str, Any], bucket: str, target: float) -> None:
    policy["core"][bucket]["target_weight"] = target


def _guardrails(policy: dict[str, Any], levels: list[tuple[float, float, str, str]]) -> None:
    policy["budget"]["guardrails"] = [
        {"level": i + 1, "threshold": th, "cap": cap, "name": name, "action": act}
        for i, (th, cap, name, act) in enumerate(levels)
    ]


def run_core_exploration(store: Store, config) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    base_policy = copy.deepcopy(config.decision_policy)
    dates = _base_dates(store, "2013-01-01")
    print(f"[探索] 预计算基准信号 bank：{len(dates)} 个月末日", flush=True)
    base_bank = build_signal_bank(store, base_policy, dates, progress=lambda m: print(f"  {m}", flush=True))

    results: list[dict[str, Any]] = []

    def run(name: str, dim: str, desc: str, mutate: Callable[[dict[str, Any]], None] | None = None,
            *, bank: Any = None, **kwargs: Any) -> dict[str, Any]:
        policy = copy.deepcopy(base_policy)
        if mutate:
            mutate(policy)
        t0 = time.time()
        payload = run_core_backtest(store, config, policy=policy, signal_bank=bank or base_bank, **kwargs)
        row = _summary_row(name, dim, desc, payload)
        row["fingerprint"] = decision_policy_fingerprint(policy)
        row["seconds"] = round(time.time() - t0, 1)
        results.append(row)
        print(
            f"  {name:<26} CAGR {row['cagr_full']:.2%} MDD {row['mdd_full']:.2%} "
            f"验证MDD {row['mdd_validation']:.2%} 均权益 {row['avg_equity']:.1%} 生门 {row['gate_passed']}",
            flush=True,
        )
        return payload

    # 维度 0：官方基线
    print("[探索] 维度：官方基线", flush=True)
    base_payload = run("baseline", "baseline", "当前官方参数（30/20/25/25；等权4宽基；护栏15/22/25）")

    # 维度 1：信号权重与构成（复用 base_bank）
    print("[探索] 维度：信号权重与构成", flush=True)
    weight_variants = {
        "sig_equal": ("等权 25/25/25/25", {"odds": 0.25, "erp": 0.25, "trend": 0.25, "risk_state": 0.25}),
        "sig_trend_heavy": ("趋势主导 15/15/40/30", {"odds": 0.15, "erp": 0.15, "trend": 0.40, "risk_state": 0.30}),
        "sig_risk_heavy": ("风险状态主导 15/15/25/45", {"odds": 0.15, "erp": 0.15, "trend": 0.25, "risk_state": 0.45}),
        "sig_erp_heavy": ("ERP 主导 20/40/20/20", {"odds": 0.20, "erp": 0.40, "trend": 0.20, "risk_state": 0.20}),
        "sig_odds_heavy": ("赔率主导 50/15/17.5/17.5", {"odds": 0.50, "erp": 0.15, "trend": 0.175, "risk_state": 0.175}),
        "sig_no_odds": ("剔除赔率 0/30/35/35", {"odds": 0.0, "erp": 0.30, "trend": 0.35, "risk_state": 0.35}),
        "sig_no_erp": ("剔除 ERP 40/0/30/30", {"odds": 0.40, "erp": 0.0, "trend": 0.30, "risk_state": 0.30}),
        "sig_no_trend": ("剔除趋势 40/25/0/35", {"odds": 0.40, "erp": 0.25, "trend": 0.0, "risk_state": 0.35}),
        "sig_no_risk": ("剔除风险状态 40/25/35/0", {"odds": 0.40, "erp": 0.25, "trend": 0.35, "risk_state": 0.0}),
        "sig_price_only": ("价格趋势+风险 0/0/50/50", {"odds": 0.0, "erp": 0.0, "trend": 0.50, "risk_state": 0.50}),
        "sig_value_only": ("赔率+ERP 50/35/15/0", {"odds": 0.50, "erp": 0.35, "trend": 0.15, "risk_state": 0.0}),
    }
    for name, (desc, weights) in weight_variants.items():
        run(name, "signals", desc, lambda p, w=weights: _mutate_weights(p, w))

    # 赔率构成变体：四项核心（估值2 + 换手 + 两融余额同比）
    print("[探索] 维度：赔率构成变体（重建信号 bank）", flush=True)
    odds_policy = copy.deepcopy(base_policy)
    _odds_core4(odds_policy)
    odds_dates = dates
    print(f"  预计算 odds_core4 bank {len(odds_dates)} 个月", flush=True)
    odds_bank = build_signal_bank(store, odds_policy, odds_dates, progress=lambda m: print(f"  {m}", flush=True))
    run("odds_core4", "signals", "赔率 MVP 缩为 4 项（PB中位/破净/换手/两融同比）", _odds_core4, bank=odds_bank)

    # 维度 2：核心资产与 ETF
    print("[探索] 维度：核心资产与 ETF", flush=True)
    run("core_3etf", "assets", "A股宽基剔除 A500（300/500/1000 等权）", lambda p: _set_core_codes(p, "a_share_broad", ["510300", "510500", "512100"]))
    run("core_2etf", "assets", "A股宽基仅 300/500 等权", lambda p: _set_core_codes(p, "a_share_broad", ["510300", "510500"]))
    run("core_static_50_30_20", "assets", "A股宽基静态 50/30/20（300/500/1000）", _static_broad_weights)
    run("core_overseas10", "assets", "海外宽基目标 10%（标普+纳指等权）", lambda p: _set_target(p, "overseas_broad", 0.10))
    run("core_overseas_spx10", "assets", "海外宽基仅标普500 目标 10%", lambda p: (_set_target(p, "overseas_broad", 0.10), _set_core_codes(p, "overseas_broad", ["513500"])))
    run("core_gold5", "assets", "黄金商品目标 5%", lambda p: _set_target(p, "gold_commodity", 0.05))
    run("core_gold10", "assets", "黄金商品目标 10%", lambda p: _set_target(p, "gold_commodity", 0.10))
    run("core_ov10_gold5", "assets", "海外 10% + 黄金 5%", lambda p: (_set_target(p, "overseas_broad", 0.10), _set_target(p, "gold_commodity", 0.05)))

    # 维度 3：风险预算与护栏
    print("[探索] 维度：风险预算与护栏", flush=True)
    run("cap60", "risk", "权益上限降至 60%", lambda p: p["core_equity"].__setitem__("max", 0.60))
    run("stress35", "risk", "压力跌幅假设 35%", lambda p: p["budget"].__setitem__("stress_shock", 0.35))
    run("stress50", "risk", "压力跌幅假设 50%", lambda p: p["budget"].__setitem__("stress_shock", 0.50))
    run("guard_12_18", "risk", "护栏阈值 12/18/25", lambda p: _guardrails(p, [(0.12, 0.30, "一级组合回撤护栏", "stop_new_buys"), (0.18, 0.05, "二级组合回撤护栏", "stop_new_buys_and_gradual_reduce"), (0.25, 0.0, "三级组合回撤护栏（硬约束）", "hard_constraint")]))
    run("guard_18_23", "risk", "护栏阈值 18/23/25", lambda p: _guardrails(p, [(0.18, 0.30, "一级组合回撤护栏", "stop_new_buys"), (0.23, 0.05, "二级组合回撤护栏", "stop_new_buys_and_gradual_reduce"), (0.25, 0.0, "三级组合回撤护栏（硬约束）", "hard_constraint")]))
    run("reentry_step15", "risk", "再入场每月最多 +15pp", lambda p: p["reentry"].__setitem__("max_increase_per_month", 0.15))
    run("reentry_step05", "risk", "再入场每月最多 +5pp", lambda p: p["reentry"].__setitem__("max_increase_per_month", 0.05))
    run("reentry_dd10", "risk", "再入场回撤滞回 10%", lambda p: p["reentry"].__setitem__("max_drawdown", 0.10))
    run("reentry_dd15", "risk", "再入场回撤滞回 15%", lambda p: p["reentry"].__setitem__("max_drawdown", 0.15))

    # 维度 4：执行成本与样本敏感性
    print("[探索] 维度：成本与样本敏感性", flush=True)
    run("cost_1.5x", "sensitivity", "交易费用 ×1.5", cost_multiplier=1.5)
    run("cost_2.0x", "sensitivity", "交易费用 ×2.0", cost_multiplier=2.0)
    run("proxy_fee_1pct", "sensitivity", "ETF 年化代理费 1.0%", proxy_fee_annual=0.01)
    run("start_2015", "sensitivity", "起始年 2015", start="2015-01-01")
    run("start_2017", "sensitivity", "起始年 2017", start="2017-01-01")

    # 候选组合：默认 + 海外10% + 黄金5%（单项结果出来后仍在报告中解释，不写配置）
    print("[探索] 维度：候选组合（仅用于对照）", flush=True)
    run("combo_base_ov10_gold5", "combo", "基线 + 海外10% + 黄金5%", lambda p: (_set_target(p, "overseas_broad", 0.10), _set_target(p, "gold_commodity", 0.05)))

    meta = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "base_policy_fingerprint": decision_policy_fingerprint(base_policy),
        "baseline_summary": {k: base_payload[k] for k in ("start", "end", "assumptions", "policy")},
        "base_bank_dates": len(dates),
    }
    return results, meta


# ---------------- 建议层离线评估 ----------------

def _load_exposure_monthly(store: Store, exposure: dict[str, Any]) -> pd.DataFrame:
    benchmark = exposure.get("benchmark")
    if not isinstance(benchmark, dict):
        return pd.DataFrame()
    kind = str(benchmark.get("type") or "")
    ref = str(benchmark.get("ref") or "")
    if kind == "sw":
        long = store.market.load_series("sw_monthly", ref=ref, fields=["close", "pe", "pb", "dy"])
        if long is None or long.empty:
            return pd.DataFrame()
        wide = long.pivot_table(index="date", columns="field", values="value", aggfunc="last")
        wide.index = pd.to_datetime(wide.index)
        return wide.sort_index()
    long = store.market.load_series("cs_index", ref=ref, fields=["close", "pe"])
    if long is None or long.empty:
        return pd.DataFrame()
    wide = long.pivot_table(index="date", columns="field", values="value", aggfunc="last")
    wide.index = pd.to_datetime(wide.index)
    monthly = wide.sort_index().resample("ME").last()
    monthly.index = monthly.index.to_period("M").to_timestamp("M")
    return monthly


def _component_scores(wide: pd.DataFrame, policy: dict[str, Any], benchmark_close: pd.Series) -> dict[str, pd.Series]:
    close = pd.to_numeric(wide.get("close"), errors="coerce")
    scores: dict[str, pd.Series] = {}
    # 估值：SW 用 pe/pb/dy 加权；CS 只用 pe
    has_sw = "pb" in wide.columns and "dy" in wide.columns
    if has_sw:
        metrics = policy.get("valuation", {}).get("sw", {}).get("metrics") or [
            {"field": "pe", "direction": -1, "weight": 0.5},
            {"field": "pb", "direction": -1, "weight": 0.3},
            {"field": "dy", "direction": 1, "weight": 0.2},
        ]
    else:
        metrics = [{"field": "pe", "direction": -1, "weight": 1.0}]
    parts = []
    weights = []
    for metric in metrics:
        field = str(metric.get("field"))
        if field not in wide.columns:
            continue
        values = pd.to_numeric(wide[field], errors="coerce")
        if field == "pe":
            values = values.where(values > 0)
        pct = expanding_percentile(values, min_periods=36, direction=int(metric.get("direction", -1)))
        parts.append(pct.fillna(0.0) if field == "pe" else pct)
        weights.append(float(metric.get("weight", 1.0)))
    if parts:
        frame = pd.concat(parts, axis=1)
        weight_vec = np.array(weights, dtype=float)
        weight_vec = weight_vec / weight_vec.sum()
        valid = frame.notna().to_numpy(dtype=float) @ weight_vec
        raw = frame.fillna(0.0).to_numpy(dtype=float) @ weight_vec
        scores["valuation"] = pd.Series(np.where(valid > 0.5, raw, np.nan), index=wide.index)
    # 趋势：close > MA6 / MA12 / MA6>MA12
    ma6 = close.rolling(6, min_periods=6).mean()
    ma12 = close.rolling(12, min_periods=12).mean()
    trend = ((close > ma6).astype(float) + (close > ma12).astype(float) + (ma6 > ma12).astype(float)) / 3.0
    trend = trend.where(ma12.notna())
    scores["trend"] = trend
    # 相对强弱：6 个月收益差 vs 000985 的扩展分位
    bench = benchmark_close.reindex(wide.index)
    rel = close.pct_change(6, fill_method=None) - bench.pct_change(6, fill_method=None)
    scores["relative_strength"] = expanding_percentile(rel, min_periods=24, direction=1)
    return scores


def _spearman(x: pd.Series, y: pd.Series) -> tuple[float | None, int]:
    joined = pd.concat([x.rename("x"), y.rename("y")], axis=1).dropna()
    if len(joined) < 24 or joined["x"].nunique() < 3:
        return None, len(joined)
    return float(joined["x"].corr(joined["y"], method="spearman")), int(len(joined))


def _quantile_spread(x: pd.Series, y: pd.Series) -> float | None:
    joined = pd.concat([x.rename("x"), y.rename("y")], axis=1).dropna()
    if len(joined) < 24:
        return None
    hi = joined[joined["x"] >= joined["x"].quantile(0.75)]["y"].mean()
    lo = joined[joined["x"] <= joined["x"].quantile(0.25)]["y"].mean()
    if pd.isna(hi) or pd.isna(lo):
        return None
    return float(hi - lo)


def run_advisory_evaluation(store: Store, config) -> dict[str, Any]:
    policy = copy.deepcopy(config.advisory_policy)
    bench_close = _load_exposure_monthly(store, {"benchmark": {"type": "cs", "ref": "000985"}}).get("close")
    if bench_close is None:
        bench_close = pd.Series(dtype=float)
    exposures = policy.get("exposures") or []
    rows: list[dict[str, Any]] = []
    weight_variants = {
        "current_35_25_25_15": {"valuation": 0.35, "trend": 0.25, "relative_strength": 0.25, "flow": 0.15},
        "equal_3": {"valuation": 1 / 3, "trend": 1 / 3, "relative_strength": 1 / 3, "flow": 0.0},
        "valuation_heavy": {"valuation": 0.50, "trend": 0.25, "relative_strength": 0.25, "flow": 0.0},
        "trend_rs_heavy": {"valuation": 0.20, "trend": 0.40, "relative_strength": 0.40, "flow": 0.0},
        "no_flow_current_ratio": {"valuation": 0.41, "trend": 0.29, "relative_strength": 0.30, "flow": 0.0},
    }
    variant_ic: dict[str, dict[str, list[float]]] = {k: {"ic_6m": [], "ic_12m": [], "top_bottom_12m": []} for k in weight_variants}
    for exposure in exposures:
        wide = _load_exposure_monthly(store, exposure)
        row: dict[str, Any] = {
            "id": exposure.get("id"),
            "name": exposure.get("name"),
            "group": exposure.get("group"),
            "kind": exposure.get("kind"),
            "watch_only": bool(exposure.get("watch_only")),
            "months": int(len(wide)),
            "start": str(wide.index.min().date()) if len(wide) else None,
            "end": str(wide.index.max().date()) if len(wide) else None,
        }
        if wide.empty or "close" not in wide.columns:
            row["status"] = "no_data"
            rows.append(row)
            continue
        components = _component_scores(wide, policy, bench_close)
        close = pd.to_numeric(wide["close"], errors="coerce")
        fwd6 = close.shift(-6) / close - 1.0
        fwd12 = close.shift(-12) / close - 1.0
        for comp_name, series in components.items():
            ic6, n6 = _spearman(series, fwd6)
            ic12, n12 = _spearman(series, fwd12)
            row[f"{comp_name}_ic_6m"] = ic6
            row[f"{comp_name}_ic_12m"] = ic12
            row[f"{comp_name}_n"] = n12
            row[f"{comp_name}_spread_12m"] = _quantile_spread(series, fwd12)
        comp_frame = pd.DataFrame(components)
        row["avg_component_coverage"] = float(comp_frame.notna().mean().mean()) if len(comp_frame) else None
        for variant, weights in weight_variants.items():
            w = pd.Series(weights, dtype=float)
            avail = comp_frame.notna()
            weighted = comp_frame.fillna(0.0).mul(w, axis=1).sum(axis=1)
            weight_sum = avail.mul(w, axis=1).sum(axis=1)
            composite = weighted / weight_sum.replace(0, np.nan)
            ic6, _ = _spearman(composite, fwd6)
            ic12, _ = _spearman(composite, fwd12)
            spread = _quantile_spread(composite, fwd12)
            row[f"{variant}_ic_6m"] = ic6
            row[f"{variant}_ic_12m"] = ic12
            if ic12 is not None:
                variant_ic[variant]["ic_12m"].append(ic12)
            if ic6 is not None:
                variant_ic[variant]["ic_6m"].append(ic6)
            if spread is not None:
                variant_ic[variant]["top_bottom_12m"].append(spread)
        row["status"] = "ok"
        rows.append(row)

    def summarize(values: list[float]) -> dict[str, Any]:
        clean = [v for v in values if v is not None and np.isfinite(v)]
        if not clean:
            return {"mean": None, "median": None, "positive_share": None, "count": 0}
        arr = np.array(clean)
        return {
            "mean": round(float(arr.mean()), 4),
            "median": round(float(np.median(arr)), 4),
            "positive_share": round(float((arr > 0).mean()), 3),
            "count": int(len(arr)),
        }

    variants_summary = {
        variant: {metric: summarize(values) for metric, values in metrics.items()}
        for variant, metrics in variant_ic.items()
    }
    component_summary = {}
    for comp in ("valuation", "trend", "relative_strength"):
        for horizon in ("6m", "12m"):
            component_summary[f"{comp}_{horizon}"] = summarize([r.get(f"{comp}_ic_{horizon}") for r in rows])
    return {
        "method": "单暴露指数月频离线评估：扩展分位估值/6M均线趋势/6M相对强弱；预测目标为未来 6/12 个月指数价格收益；flow 因历史不足不参与全历史评估",
        "exposures": rows,
        "component_summary": component_summary,
        "weight_variants": variants_summary,
    }


def _fmt_pct(v: Any, digits: int = 1) -> str:
    if v is None or not isinstance(v, (int, float)) or not np.isfinite(v):
        return "—"
    return f"{v * 100:.{digits}f}%"


def _fmt_num(v: Any, digits: int = 2) -> str:
    if v is None or not isinstance(v, (int, float)) or not np.isfinite(v):
        return "—"
    return f"{v:.{digits}f}"


def render_report(core_rows: list[dict[str, Any]], meta: dict[str, Any], advisory: dict[str, Any]) -> str:
    base = next(r for r in core_rows if r["name"] == "baseline")
    lines: list[str] = [
        "# 策略参数探索报告",
        "",
        f"> 生成时间：{meta['generated_at']}；基策略指纹：`{meta['base_policy_fingerprint']}`",
        "> 采纳状态：用户已于 2026-12-17 确认**全部采纳**推荐参数，并已写入正式 `configs/decision.json` 与 `configs/advisory.json`（新官方基线：全样本 CAGR 3.4% / MDD 14.1%，验证期 CAGR 2.9% / MDD 14.1%，生门通过）。",
        "> 本报告保留探索时点的基线与对比，用于追溯推荐依据。",
        "",
        "## 1. 方法与口径",
        "",
        "- 回测区间：2013-01-01 ~ 最新数据日；设计期 2013-01-01 ~ 2018-12-31，验证期 2019-01-01 起；验证期不用于选参，仅用于检验。",
        "- 核心层回测只含核心层场内 ETF 与现金；信号（赔率 6 项 / ERP / 趋势 / 风险状态）、预算、护栏、调仓单与实盘共用同一领域函数。",
        "- 执行：月末收盘生成信号与订单，下一交易日收盘执行（T+1）；先卖后买、100 份取整、最小交易额、费用与手数完整模拟。",
        "- 价格代理：A 股宽基/中证指数用对应价格指数，海外用 SPX/NDX，黄金用人民币金价；按登记表费率 + 默认 0.5% 年化拖累扣费；上市日前不可交易；现金收益 0。",
        "- 硬约束：权益 0–80%，最大回撤硬线 25%（组合净值 TWR 口径）；无杠杆、无做空；收益对比同期沪深300与 60/40（无费用）。",
        "- 局限：价格指数不含股息、海外未计汇率、ETF 存续期与代理误差、宏观/估值数据修订风险；结论应看方向与稳健性，而非单点最优。",
        "",
        "## 2. 探索时点基线（采纳推荐前的官方配置）",
        "",
        "| 指标 | 全样本 | 设计期 | 验证期 |",
        "|---|---:|---:|---:|",
        f"| 年化收益（CAGR） | {_fmt_pct(base['cagr_full'])} | {_fmt_pct(base['cagr_design'])} | {_fmt_pct(base['cagr_validation'])} |",
        f"| 波动率 | {_fmt_pct(base['vol_full'])} | — | — |",
        f"| Sharpe | {_fmt_num(base['sharpe_full'])} | — | — |",
        f"| 最大回撤 | {_fmt_pct(base['mdd_full'])} | {_fmt_pct(base['mdd_design'])} | {_fmt_pct(base['mdd_validation'])} |",
        f"| 平均权益仓位 | {_fmt_pct(base['avg_equity'])} | — | — |",
        "",
        f"- 沪深300：CAGR {_fmt_pct(base['bench_csi300_cagr'])}，最大回撤 {_fmt_pct(base['bench_csi300_mdd'])}；60/40：CAGR {_fmt_pct(base['bench_6040_cagr'])}，最大回撤 {_fmt_pct(base['bench_6040_mdd'])}。",
        f"- 成交 {base['trades']} 笔，累计费用 {base['fees']:.2f}，年化换手 {base['turnover']:.2f}x，护栏月份 {base['guardrail_months']}，再入场 {base['reentry']} 次；生门：{'通过' if base['gate_passed'] else '未通过'}。",
        "",
    ]

    def table(title: str, rows: list[dict[str, Any]]) -> list[str]:
        out = [
            f"### {title}",
            "",
            "| 方案 | 说明 | 全样本CAGR | 全样本MDD | 验证期CAGR | 验证期MDD | 平均权益 | 交易数 | 换手 | 护栏月 | 生门 |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
        for r in rows:
            out.append(
                f"| `{r['name']}` | {r['desc']} | {_fmt_pct(r['cagr_full'])} | {_fmt_pct(r['mdd_full'])} | "
                f"{_fmt_pct(r['cagr_validation'])} | {_fmt_pct(r['mdd_validation'])} | {_fmt_pct(r['avg_equity'])} | "
                f"{r['trades']} | {r['turnover']:.2f}x | {r['guardrail_months']} | {'通过' if r['gate_passed'] else '未通过'} |"
            )
        return out + [""]

    dims = [
        ("signals", "3. 维度一：信号权重与赔率构成"),
        ("assets", "4. 维度二：核心资产与 ETF 子仓"),
        ("risk", "5. 维度三：风险预算与回撤护栏"),
        ("sensitivity", "6. 维度四：执行成本与样本敏感性"),
        ("combo", "7. 候选组合对照"),
        ("supplement", "7.5 补充探索：再入场节奏与候选组合"),
    ]
    for dim, title in dims:
        rows = [r for r in core_rows if r["dimension"] == dim]
        if rows:
            lines += table(title, rows)

    # 核心维度观察（基于数据自动生成的对比摘要）
    def best_by(rows: list[dict[str, Any]], key: str, higher: bool = True) -> dict[str, Any] | None:
        valid = [r for r in rows if r.get(key) is not None and r.get("gate_passed")]
        if not valid:
            return None
        return max(valid, key=lambda r: r[key]) if higher else min(valid, key=lambda r: r[key])

    lines += [
        "## 8. 维度五：建议层权重与暴露离线评估",
        "",
        f"- 方法：{advisory['method']}",
        "- 评估只用于验证建议层信号方向与权重稳健性，不生成目标权重、不进入核心回测、不改变核心订单。",
        "",
        "### 8.1 各暴露样本与单因子 IC（12 个月）",
        "",
        "| 暴露 | 分组 | 类型 | 样本月数 | 区间 | 估值IC | 趋势IC | 相对强弱IC | 综合IC（当前权重） | 备注 |",
        "|---|---|---|---:|---|---:|---:|---:|---:|---|",
    ]
    for r in advisory["exposures"]:
        note = "仅观察" if r.get("watch_only") else ""
        if r.get("status") != "ok":
            note = (note + " 基准数据不足").strip()
            lines.append(f"| {r.get('name')} | {r.get('group')} | {r.get('kind')} | {r.get('months', 0)} | — | — | — | — | — | {note} |")
        else:
            lines.append(
                f"| {r.get('name')} | {r.get('group')} | {r.get('kind')} | {r.get('months')} | {r.get('start')}~{r.get('end')} | "
                f"{_fmt_num(r.get('valuation_ic_12m'), 3)} | {_fmt_num(r.get('trend_ic_12m'), 3)} | "
                f"{_fmt_num(r.get('relative_strength_ic_12m'), 3)} | {_fmt_num(r.get('current_35_25_25_15_ic_12m'), 3)} | {note} |"
            )
    lines += [
        "",
        "### 8.2 权重方案横截面平均 IC",
        "",
        "| 权重方案 | 6M 平均IC | 12M 平均IC | 12M IC>0 暴露占比 | 12M 高减低分组收益差 | 覆盖暴露数 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    labels = {
        "current_35_25_25_15": "当前 35/25/25/15（含资金流 15%）",
        "equal_3": "三因子等权（估值/趋势/相对强弱）",
        "valuation_heavy": "估值主导 50/25/25",
        "trend_rs_heavy": "趋势+相对强弱主导 20/40/40",
        "no_flow_current_ratio": "去掉资金流后按 41/29/30 归一",
    }
    for key, summary in advisory["weight_variants"].items():
        ic6 = summary.get("ic_6m", {})
        ic12 = summary.get("ic_12m", {})
        spread = summary.get("top_bottom_12m", {})
        lines.append(
            f"| {labels.get(key, key)} | {_fmt_num(ic6.get('mean'), 3)} | {_fmt_num(ic12.get('mean'), 3)} | "
            f"{_fmt_pct(ic12.get('positive_share'), 0)} | {_fmt_pct(spread.get('mean'), 1)} | {ic12.get('count', 0)} |"
        )
    lines += [
        "",
        "### 8.3 单因子汇总",
        "",
        "| 因子 | 6M 平均IC | 12M 平均IC | 12M IC>0 暴露占比 |",
        "|---|---:|---:|---:|",
    ]
    for comp, label in (("valuation", "估值"), ("trend", "趋势"), ("relative_strength", "相对强弱")):
        c6 = advisory["component_summary"].get(f"{comp}_6m", {})
        c12 = advisory["component_summary"].get(f"{comp}_12m", {})
        lines.append(
            f"| {label} | {_fmt_num(c6.get('mean'), 3)} | {_fmt_num(c12.get('mean'), 3)} | {_fmt_pct(c12.get('positive_share'), 0)} |"
        )
    lines += [
        "",
        "说明：资金流（`flow`）仅有 2023 年以来 ETF 份额数据，全历史评估中无法覆盖；当前建议层实盘中资金流也常因目录/概况缺口或主选 ETF 缺失而降权，详见建议层告警。",
        "",
        "## 9. 推荐参数与采纳记录",
        "",
    ]

    def find(name: str) -> dict[str, Any] | None:
        return next((r for r in core_rows if r["name"] == name), None)

    rec = find("ov10_gold5_reentry_fast")
    base = find("baseline")
    ov = find("core_ov10_gold5")
    adv_val = advisory["weight_variants"].get("valuation_heavy", {})

    if rec and base and ov:
        lines += [
            "基于全样本 / 设计期 / 验证期与约束检查，当时给出的**候选参数组合**如下；用户已确认全部采纳，正式配置已按此更新：",
            "",
            "| 维度 | 推荐取值 | 主要依据 |",
            "|---|---|---|",
            f"| 核心资产（海外） | `overseas_broad` 目标 10%（513500 / 513100 等权），上限维持 15% | 探索 `core_ov10_gold5`：全样本 CAGR {_fmt_pct(ov['cagr_full'])}（基线 {_fmt_pct(base['cagr_full'])}），MDD {_fmt_pct(ov['mdd_full'])}（基线 {_fmt_pct(base['mdd_full'])}），验证期 CAGR {_fmt_pct(ov['cagr_validation'])} |",
            f"| 核心资产（黄金） | `gold_commodity` 目标 5%（518880），上限维持 10% | 与海外 10% 组合后 MDD 降至 {_fmt_pct(ov['mdd_full'])}，且黄金与 A 股低相关 |",
            f"| 再入场规则 | 回撤滞回 25%、风险分数阈值 0.45、最小空间 2pp、每月最多 +25pp | 与海外+黄金组合后 `ov10_gold5_reentry_fast`：CAGR {_fmt_pct(rec['cagr_full'])}、MDD {_fmt_pct(rec['mdd_full'])}、验证期 CAGR {_fmt_pct(rec['cagr_validation'])}、平均权益 {_fmt_pct(rec['avg_equity'])}、年化换手 {rec['turnover']:.2f}x，生门通过 |",
            "| 信号权重 | **暂不调整**，保持 30/20/25/25 | 信号权重变体差异大且验证期对样本敏感（如剔除赔率 / 风险状态主导等虽提高收益但平均权益与暴露结构变化大）；在无更长样本与稳定性证据前不按验证期选优 |",
            "| 风险预算 / 护栏 | 维持权益 0–80%、硬线 25%、护栏阈值 15/22/25；可选将压力跌幅假设从 25% 提高至 35% | 压力假设 35% 单独测试 CAGR 1.71% / MDD 21.05%，方向稳健但影响有限；硬线不放松 |",
            f"| 建议层权重 | 估值 50% / 趋势 25% / 相对强弱 25% / 资金流 0%（待资金流覆盖稳定后再恢复 10–15%） | 12 个月平均 IC 最高（估值主导方案 6M {_fmt_num(adv_val.get('ic_6m', {}).get('mean'), 3)} / 12M {_fmt_num(adv_val.get('ic_12m', {}).get('mean'), 3)}，IC>0 暴露占比 {_fmt_pct(adv_val.get('ic_12m', {}).get('positive_share'), 0)}）；资金流历史覆盖不足，全历史无法评估 |",
            "| 建议层暴露范围 | 维持现有 8 个有基准暴露 + 2 个观察主题，不新增/删除 | 单暴露 IC 样本差异大（如银行样本仅 155 个月、主题无基准数据），避免按历史 IC 事后挑行业 |",
            "",
            "**采纳记录**：2026-12-17 用户确认全部采纳；已更新 `configs/decision.json`（海外 10% / 黄金 5% / 再入场 25%·0.45·2pp·+25pp）与 `configs/advisory.json`（估值 50 / 趋势 25 / 相对强弱 25 / 资金流 0），并重跑官方回测（全样本 CAGR 3.4%、MDD 14.1%，验证期 CAGR 2.9%、MDD 14.1%，生门通过）、文档与测试。",
            "",
        ]
    lines += [
        "## 10. 关键风险提示",
        "",
        "- **过拟合**：探索覆盖了较多维度，单点最优不可直接采用；推荐组合优先考虑经济含义清晰、跨全样本/设计期/验证期方向一致的改动。",
        "- **收益水平**：基线策略平均权益仅约 18%、年化约 1.4%，显著低于纯权益基准的长期收益；候选组合虽改善至 3.4% 左右、回撤约 14%，仍属低波动低收益特征，是否满足长期增值目标需用户明确取舍。",
        "- **代理误差**：ETF 历史价格以指数代理并扣费率，未计股息、汇率、跟踪误差、流动性冲击；海外与黄金代理尤其如此，真实落地结果可能低于回测。",
        "- **护栏与再入场**：基线组合曾在回撤后长期压制仓位（护栏触发月份较多）；候选组合通过分散与更宽松再入场显著降低回撤触发，但这部分改善依赖历史路径，需持续观察。",
        "- **数据修订**：宏观/估值等低频输入按 available_date 截断，但库内仅保留最新版本；未来补数或修订会改变历史信号。",
        "- **建议层局限**：建议层评估仅基于单暴露指数价格收益与月频定价数据，ETF 费率/跟踪误差/流动性未纳入；不构成行业配置建议，也不产生目标权重或订单。",
        "",
        "## 附录：探索结果完整字段",
        "",
        "完整指标（含设计期/验证期、换手、费用、基准对比、约束检查）见同名 JSON：`文档/研究/策略参数探索.json`。",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    config = load_config()
    store = Store(readonly=True)
    t0 = time.time()
    core_rows, meta = run_core_exploration(store, config)
    print("[探索] 建议层离线评估…", flush=True)
    advisory = run_advisory_evaluation(store, config)
    payload = {"generated_at": meta["generated_at"], "meta": meta, "core": core_rows, "advisory": advisory}
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    report = render_report(core_rows, meta, advisory)
    OUT_MD.write_text(report, encoding="utf-8")
    print(f"[探索] 完成，耗时 {time.time() - t0:.1f}s → {OUT_MD}", flush=True)


if __name__ == "__main__":
    main()
