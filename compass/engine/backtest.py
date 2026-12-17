"""回测引擎：权重序列、调仓频率、费用与组合运行。"""
from __future__ import annotations

import ast
import re
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import pandas as pd

from compass import SCHEMA_VERSION, __version__
from compass.domain.allocation import erp_value
from compass.domain.analysis import build_analysis
from compass.domain.config_contract import policy_fingerprint
from compass.domain.metrics import alpha_beta, excess_stats, metrics, period_metrics, yearly_returns
from compass.domain.serialization import now_str
from compass.domain.types import Panels
from compass.engine.panels import (
    BUCKET_RET,
    DY_CONST,
    MAX_PE_INPUT_STALE_DAYS,
    MAX_RATE_INPUT_STALE_DAYS,
    assert_input_fresh,
    available_refs,
    build_panels,
    erp_inputs_at,
    filter_config,
    panels_fingerprint,
)
from compass.logging import log as _log

START = "2011-03-31"
DESIGN_END = pd.Timestamp("2018-12-31")
VALID_START = pd.Timestamp("2019-01-01")
FEE_RATES = {"overseas": 0.008, "spx": 0.008, "gold": 0.005, "defensive": 0.002}


@dataclass(frozen=True)
class BacktestRun:
    """一次回测的纯计算结果：payload 可直接落盘，result/stats 供渲染报告。"""

    payload: dict[str, Any]
    result: dict[str, Any]
    stats: dict[str, Any]


def drift_weights(current: dict[str, float], asset_returns: dict[str, float]) -> dict[str, float]:
    """毛收益决定相对权重；按比例扣除的费用不改变资产间相对权重。

    分母使用组合毛收益而非净收益，避免把费用误当成所有资产共同亏损后
    又用净收益归一，导致权重和大于 1、下一期费用基数被隐性放大。
    """
    gross_values = {k: w * (1.0 + float(asset_returns[k])) for k, w in current.items() if k in asset_returns}
    total = sum(gross_values.values())
    if total <= 0:
        raise ValueError("组合净值非正，无法继续计算权重漂移")
    return {k: value / total for k, value in gross_values.items()}


def fee_rate(key: str) -> float:
    if key.startswith(("sw:", "cs:")):
        return FEE_RATES.get("equity", 0.005)
    return FEE_RATES.get(key, 0.005)


def asset_fee_rate(key: str, overrides: dict[str, float] | None) -> float:
    rates = overrides or {}
    if key in rates:
        return float(rates[key])
    if key.startswith(("sw:", "cs:")) and "equity" in rates:
        return float(rates["equity"])
    return fee_rate(key)


# ---------------------------------------------------------------------------
# 数据

def weights_at(
    config: dict,
    panels: Panels,
    t: pd.Timestamp,
    cache: dict | None = None,
    wcache: dict | None = None,
    tag: str | None = None,
    inputs: dict | None = None,
) -> dict[str, float]:
    # 同一配置、同一调仓日的目标权重完全相同；毛收益/年度/涨跌带/频率对照直接复用
    if wcache is not None and tag is not None and (tag, t) in wcache:
        return dict(wcache[(tag, t)])
    as_of = t.strftime("%Y-%m-%d")
    # ERP 输入与研究脚本共用同一处取数口径（engine.panels.erp_inputs_at）
    pe300, y10, tr_date, pe_date = erp_inputs_at(panels, t)
    # 决策只能使用决策时点已存在且足够新的信息：PE/利率自身日期过旧即阻断。
    assert_input_fresh("沪深300 PE", pe_date, t, MAX_PE_INPUT_STALE_DAYS)
    assert_input_fresh("10Y 国债收益率", tr_date, t, MAX_RATE_INPUT_STALE_DAYS)
    erp_val = erp_value(pe300, y10)
    if inputs is not None:
        inputs[as_of] = {"pe": pe300, "pe_date": pe_date, "cn10y": y10, "rate_date": tr_date}

    # 先取截至 t 的实际切片：历史尚未覆盖的候选可以排除，但首次出现后
    # 又整体消失的 ref 必须报错，不能静默把其权重转入防御。
    sw_slice = panels.sw[panels.sw["date"] <= t]
    cs_slice = {code: df[df["date"] <= t] for code, df in panels.cs.items()}
    if sw_slice.empty:
        return {"defensive": 1.0}
    refs = available_refs(sw_slice, cs_slice)
    latest_history_day = panels.all_dates.max()
    missing_required: list[str] = []
    stale_active: list[str] = []
    for b in config["buckets"]:
        for m in b.get("members", []):
            ref = m.get("ref")
            if not ref:
                continue
            code = ref.split(":", 1)[1]
            is_active = bool(m.get("active", True))
            is_latest = t >= latest_history_day
            first = panels.sw_first.get(code) if ref.startswith("sw:") else panels.cs_first.get(code)
            known_before_t = first is not None and not pd.isna(first) and pd.Timestamp(first) <= t
            if ref not in refs:
                # 最新时点的启用标的无条件要求存在；历史时点只有曾经出现过
                # 的成员才视为异常，尚未上市/尚无估值的候选允许排除。
                if (is_active and is_latest) or known_before_t:
                    missing_required.append(ref)
                continue
            if is_active and is_latest:
                if ref.startswith("sw:"):
                    last = sw_slice.loc[sw_slice["code"].astype(str) == code, "date"].max()
                else:
                    last = cs_slice[code]["date"].max()
                if pd.isna(last) or pd.Timestamp(last).to_period("M") < t.to_period("M"):
                    stale_active.append(ref)
    if missing_required or stale_active:
        raise ValueError(
            f"标的数据在 {t.date()} 异常：已有历史但完全缺失 {sorted(missing_required)}；"
            f"最新启用数据停滞 {sorted(stale_active)}。拒绝静默转防御。"
        )

    # 指标已缓存时，不需要再重建原始指标；只解析当日可用标的
    if cache is not None and as_of in cache:
        raw = {
            "sw_monthly": None,
            "sw_daily": None,
            "cs_hist": {},
            "cs_dy": {},
            "treasury": {"value": y10, "date": tr_date},
            "erp": erp_val,
            "etf_quotes": {},
        }
    else:
        latest_sw_date = sw_slice["date"].max()
        raw = {
            "sw_monthly": sw_slice,
            "sw_daily": sw_slice[sw_slice["date"] == latest_sw_date],
            "cs_hist": cs_slice,
            "cs_dy": {
                code: pd.DataFrame({"date": [t], "dy1": [DY_CONST.get(code, 0.0)]})
                for code in cs_slice
            },
            "treasury": {"value": y10, "date": tr_date},
            "erp": erp_val,
            "etf_quotes": {},
        }
        refs = available_refs(sw_slice, cs_slice)

    cfg_key = ("cfg", id(config), tuple(sorted(refs))) if cache is not None else None
    cached = cache.get(cfg_key) if cfg_key is not None else None
    # 同时保存原对象引用，既防止 id 被回收复用，也用 is 校验身份
    if cached is not None and cached[0] is config:
        cfg = cached[1]
    else:
        cfg = filter_config(config, refs)
        if cfg_key is not None:
            cache[cfg_key] = (config, cfg)
    analysis = build_analysis(raw, cfg, write=False, cache=cache, as_of=as_of)

    # 汇总到可计算收益的键：sw:代码 / cs:代码 / overseas / gold / defensive
    weights: dict[str, float] = {}
    for ins in analysis["instruments"]:
        w = float(ins.get("target_weight", 0))
        if w <= 0:
            continue
        key = ins.get("ref") or ins.get("bucket")
        if key in BUCKET_RET:
            key = BUCKET_RET[key]
        weights[key] = weights.get(key, 0.0) + w
    missing_market_data = {
        k: round(v, 6) for k, v in weights.items()
        if v > 0 and k not in panels.ret.columns
    }
    if missing_market_data:
        raise ValueError(f"目标资产缺少收益序列，拒绝静默按防御或 0 收益处理：{missing_market_data}")
    weights = {k: v for k, v in weights.items() if k in panels.ret.columns}
    s = sum(weights.values())
    result = {"defensive": 1.0} if s <= 0 else {k: v / s for k, v in weights.items()}
    if wcache is not None and tag is not None:
        wcache[(tag, t)] = dict(result)
    return result


# ---------------------------------------------------------------------------
# 回测
# ---------------------------------------------------------------------------

def run_weights(
    config: dict,
    panels: Panels,
    start: str = START,
    fee: bool = True,
    rebalance_months: tuple[int, ...] = (3, 6, 9, 12),
    cache: dict | None = None,
    wcache: dict | None = None,
    tag: str | None = None,
    cost_rate: float = 0.001,
    fee_overrides: dict[str, float] | None = None,
    inputs: dict | None = None,
    signal_lag_months: int = 0,
    contrib: dict[str, float] | None = None,
):
    """按季度调仓运行一个权重序列，返回月度收益、目标权重记录和换手。"""
    dates = panels.all_dates
    q_dates = [
        d for d in dates
        if d >= pd.Timestamp(start) and d.month in rebalance_months
    ]
    ret = panels.ret
    strat_ret: list[float] = []
    strat_dates: list[pd.Timestamp] = []
    weight_log: list[dict] = []
    turnover_log: list[tuple] = []

    current_w: dict[str, float] = {"defensive": 1.0}
    for qi, t in enumerate(q_dates):
        signal_t = t - pd.offsets.MonthEnd(int(signal_lag_months)) if signal_lag_months else t
        target = weights_at(config, panels, signal_t, cache=cache, wcache=wcache, tag=tag, inputs=inputs)
        turnover = sum(abs(target.get(k, 0) - current_w.get(k, 0)) for k in set(target) | set(current_w))
        turnover_log.append((t, turnover))
        entry = {"date": t.strftime("%Y-%m-%d"), "weights": target.copy()}
        if inputs is not None and entry["date"] in inputs:
            entry["inputs"] = dict(inputs[entry["date"]])
        weight_log.append(entry)
        current_w = target
        next_q = q_dates[qi + 1] if qi + 1 < len(q_dates) else dates.max() + pd.offsets.MonthEnd(1)
        months = [d for d in dates if d > t and d <= next_q]
        for mi, m in enumerate(months):
            missing = [
                k for k, w in current_w.items()
                if w > 1e-12 and (k not in ret.columns or pd.isna(ret.loc[m, k]))
            ]
            if missing:
                raise ValueError(
                    f"回测在 {pd.Timestamp(m).date()} 缺少实际持仓资产的收益：{sorted(missing)}；"
                    "拒绝按 0 收益或现金替代。请补齐数据或显式剔除该有效样本区间。"
                )
            asset_returns = {k: float(ret.loc[m, k]) for k in current_w if k in ret.columns}
            gross_r = sum(w * asset_returns[k] for k, w in current_w.items() if k in asset_returns)
            fee_total = 0.0
            if fee:
                fee_total = sum(
                    w * asset_fee_rate(k, fee_overrides) / 12.0
                    for k, w in current_w.items() if k in ret.columns
                )
            extra_cost = cost_rate * turnover if mi == 0 else 0.0
            r = gross_r - fee_total - extra_cost
            if contrib is not None:
                for k, w in current_w.items():
                    if w > 0 and k in asset_returns:
                        contrib[k] = contrib.get(k, 0.0) + w * asset_returns[k]
                contrib["_fee"] = contrib.get("_fee", 0.0) - fee_total
                contrib["_cost"] = contrib.get("_cost", 0.0) - extra_cost
            strat_ret.append(r)
            strat_dates.append(m)
            current_w = drift_weights(current_w, asset_returns)

    s = pd.Series(strat_ret, index=pd.to_datetime(strat_dates)).sort_index()
    return s, weight_log, turnover_log


def run_static(
    weights: dict[str, float],
    panels: Panels,
    fee: bool = True,
    rebalance_months: tuple[int, ...] = (3, 6, 9, 12),
    start: str = START,
    cost_rate: float = 0.001,
    fee_overrides: dict[str, float] | None = None,
) -> pd.Series:
    """固定权重组合：只在指定月份调回目标，其余时间随行情漂移。"""
    dates = panels.all_dates
    q_dates = [d for d in dates if d >= pd.Timestamp(start) and d.month in rebalance_months]
    ret = panels.ret
    vals: list[float] = []
    idx: list[pd.Timestamp] = []
    w = weights.copy()
    for qi, t in enumerate(q_dates):
        next_q = q_dates[qi + 1] if qi + 1 < len(q_dates) else dates.max() + pd.offsets.MonthEnd(1)
        months = [d for d in dates if d > t and d <= next_q]
        new_w = weights.copy()
        turnover = sum(abs(new_w.get(k, 0) - w.get(k, 0)) for k in set(new_w) | set(w))
        w = new_w
        for mi, m in enumerate(months):
            missing = [k for k, wk in w.items() if wk > 1e-12 and (k not in ret.columns or pd.isna(ret.loc[m, k]))]
            if missing:
                raise ValueError(f"固定权重回测在 {pd.Timestamp(m).date()} 缺少收益：{sorted(missing)}；请使用完整样本区间或补齐数据")
            asset_returns = {k: float(ret.loc[m, k]) for k in w if k in ret.columns}
            gross_r = sum(wk * asset_returns[k] for k, wk in w.items() if k in asset_returns)
            r = gross_r
            if fee:
                r -= sum(
                    wk * asset_fee_rate(k, fee_overrides) / 12.0
                    for k, wk in w.items() if k in ret.columns
                )
            if mi == 0:
                r -= cost_rate * turnover
            vals.append(r)
            idx.append(m)
            w = drift_weights(w, asset_returns)
    return pd.Series(vals, index=pd.to_datetime(idx)).sort_index()




def run_backtest(config: dict, panels: Panels) -> dict[str, Any]:
    """主策略 + 必要基准/频率对照；不再跑历史红利结构与多基准变体。"""
    eng = config.get("engine") or {}
    start = str(eng.get("start", START))
    cost_rate = float(eng.get("cost_rate", 0.001))
    fees = dict(eng.get("fees") or FEE_RATES)
    cache: dict = {}
    wcache: dict = {}
    main_inputs: dict = {}
    contribution: dict[str, float] = {}

    main_ret, weights, turnover = run_weights(
        config, panels, start=start, fee=True, cache=cache, wcache=wcache,
        tag="main", cost_rate=cost_rate, fee_overrides=fees, inputs=main_inputs,
        contrib=contribution,
    )
    annual_ret, _, _ = run_weights(
        config, panels, start=start, fee=True, rebalance_months=(6,),
        cache=cache, wcache=wcache, tag="annual", cost_rate=cost_rate,
        fee_overrides=fees,
    )
    sensitivity_notes: list[str] = []
    excluded_sensitivities: list[dict[str, str]] = []
    lag_ret: pd.Series | None = None
    try:
        lag_ret, _, _ = run_weights(
            config, panels, start=start, fee=True, cache={}, wcache={}, tag="signal-lag-1m",
            cost_rate=cost_rate, fee_overrides=fees, signal_lag_months=1,
        )
    except ValueError as exc:
        # 只放过“信号滞后落入中证 PE 断档导致输入过期”这一种情况；
        # 收益缺失、利率过期等其他错误必须继续抛出。
        text = str(exc)
        if not ("沪深300 PE最新值为" in text and "拒绝用停滞输入" in text):
            raise
        lag_note = (
            "signal_lag_1m 信号滞后落入 PE 断档、输入过期，未回填"
            f"（{text[:160]}）"
        )
        sensitivity_notes.append(lag_note)
        excluded_sensitivities.append({"name": "signal_lag_1m", "reason": lag_note})
    adjusted_ret = panels.ret.copy()
    if "cs:000300" in adjusted_ret:
        adjusted_ret["cs:000300"] = adjusted_ret["cs:000300"] + 0.0052 / 12
    if "overseas" in adjusted_ret:
        adjusted_ret["overseas"] = adjusted_ret["overseas"] + 0.0100 / 12
    proxy_ret, _, _ = run_weights(
        config, replace(panels, ret=adjusted_ret), start=start, fee=True, cache={}, wcache={},
        tag="proxy-adjusted", cost_rate=cost_rate, fee_overrides=fees,
    )

    def _static(w: dict, benchmark_start: str | None = None):
        return run_static(w, panels, start=benchmark_start or start, cost_rate=cost_rate, fee_overrides=fees)

    gold_start = pd.Timestamp("2017-03-31")
    gold_note = ""
    gold_series = (
        pd.to_numeric(panels.ret["gold"], errors="coerce")
        if "gold" in panels.ret.columns
        else None
    )
    if gold_series is None or gold_series.dropna().empty:
        gold_note = "黄金基准因 gold 缺失未纳入"
    else:
        q_dates = [
            day for day in panels.all_dates
            if day >= gold_start and day.month in (3, 6, 9, 12)
        ]
        required_months = (
            panels.all_dates[panels.all_dates > q_dates[0]]
            if q_dates else panels.all_dates[:0]
        )
        if required_months.empty:
            gold_note = "黄金基准因 gold 覆盖不足未纳入（基准起始日后无可用月份）"
        else:
            missing_months = required_months[gold_series.reindex(required_months).isna()]
            if not missing_months.empty:
                gold_note = (
                    "黄金基准因 gold 覆盖不足未纳入"
                    f"（{missing_months.min().date()} 起存在缺失）"
                )
    benchmark_series: dict[str, pd.Series] = {
        "简版-季度": main_ret,
        "简版-年度": annual_ret,
        "60/40": _static({"cs:000300": 0.60, "defensive": 0.40}),
        "沪深300": _static({"cs:000300": 1.0}),
    }
    excluded_benchmarks: list[dict[str, str]] = []
    benchmark_notes: list[str] = []
    def _gold_only_missing_error(exc: ValueError) -> bool:
        text = str(exc)
        if "缺少收益" not in text:
            return False
        match = re.search(r"缺少收益[:：]\s*(\[[^\]]*\])", text)
        if not match:
            return False
        try:
            missing = ast.literal_eval(match.group(1))
        except (ValueError, SyntaxError):
            return False
        return isinstance(missing, (list, tuple, set)) and set(missing) == {"gold"}

    if not gold_note:
        try:
            # 黄金长历史自 2016-12 才可用；不得把此前缺失当成 0 收益。
            benchmark_series["60/35/5(黄金可得后)"] = _static(
                {"cs:000300": 0.60, "defensive": 0.35, "gold": 0.05}, "2017-03-31"
            )
        except ValueError as exc:
            # 只有缺失集合明确仅为 gold 时才归因为黄金基准覆盖不足；
            # cs:000300/defensive 等其他资产缺失必须继续抛出，不能吞掉或误归因。
            if not _gold_only_missing_error(exc):
                raise
            gold_note = f"黄金基准因 gold 覆盖不足未纳入：{str(exc)[:160]}"
    if gold_note:
        benchmark_notes.append(gold_note)
        excluded_benchmarks.append({"name": "60/35/5(黄金可得后)", "reason": gold_note})
    returns = pd.DataFrame(benchmark_series).sort_index()

    years = max((panels.all_dates.max() - pd.Timestamp(start)).days / 365.25, 1.0)
    freq = {}
    for label, months in (("季度", (3, 6, 9, 12)), ("半年度", (6, 12)), ("年度", (6,))):
        s, w, to = run_weights(
            config, panels, start="2011-06-30", fee=True, rebalance_months=months,
            cache=cache, wcache=wcache, tag=f"freq-{label}", cost_rate=cost_rate,
            fee_overrides=fees,
        )
        freq[label] = {"returns": s, "turnover": to, "weights": w}

    return {
        "returns": returns,
        "weights": {"static_weights": weights},
        "turnover": {"static_weights": turnover},
        "signal_lag": {"1m": lag_ret} if lag_ret is not None else {},
        "proxy_adjusted": proxy_ret,
        "contribution": contribution,
        "freq": freq,
        "input_freshness": {
            "pe_max_stale_days": MAX_PE_INPUT_STALE_DAYS,
            "rate_max_stale_days": MAX_RATE_INPUT_STALE_DAYS,
            "rebalances": [
                {"date": w["date"], **w.get("inputs", {})}
                for w in weights
            ],
        },
        "simple_ops": {
            "简版-季度": (4.0, 4.0),
            "简版-年度": (1.0, 1.0),
        },
        "years": years,
        "benchmark_notes": benchmark_notes,
        "excluded_benchmarks": excluded_benchmarks,
        "sensitivity_notes": sensitivity_notes,
        "excluded_sensitivities": excluded_sensitivities,
    }

def build_backtest_payload(store, config_obj, *, policy: dict | None = None) -> BacktestRun:
    """只计算回测 payload 与报告数据；落盘与 HTML 渲染由 services 负责。"""
    if config_obj is None:
        from compass.config import load_config

        cfg = load_config()
    else:
        cfg = config_obj
    config = cfg.raw
    eng = config.get("engine") or {}
    start = str(eng.get("start", START))
    cost_rate = float(eng.get("cost_rate", 0.001))
    design_end = pd.Timestamp(eng.get("design_end", DESIGN_END))
    valid_start = pd.Timestamp(eng.get("valid_start", VALID_START))

    _log("=" * 64)
    _log("准备长周期数据")
    panels = build_panels(store, config) if policy is None else build_panels(store, config, policy=policy)
    _log(f"数据区间：{panels.all_dates.min().date()} → {panels.all_dates.max().date()}")
    _log("开始回测（净费后 + 样本外验证）")
    result = run_backtest(config, panels)
    df = result["returns"]
    lag = (result.get("signal_lag") or {}).get("1m")
    sensitivity = {}
    if lag is not None and len(lag):
        sensitivity["signal_lag_1m"] = {
            "note": "全部信号（ERP、申万估值、国债）整体滞后一个月，用于衡量披露时点敏感性；不代表正式口径",
            "full": metrics(lag),
            "validation": metrics(lag.loc[valid_start:]),
        }
    proxy = result.get("proxy_adjusted")
    if proxy is not None and len(proxy):
        sensitivity["adjusted_proxies"] = {
            "note": "假设性口径：沪深300股息率按 3.02% 而非 2.50% 补足，海外按 +1.0%/年假设股息；"
                    "仅用于衡量代理偏差，不是正式收益",
            "full": metrics(proxy),
            "validation": metrics(proxy.loc[valid_start:]),
        }

    key_bucket: dict[str, str] = {}
    for instrument in config.get("instruments", []):
        if instrument.get("active"):
            key_bucket[str(instrument["ref"])] = str(instrument["bucket"])
    for fixed in ("overseas", "defensive", "gold", "commodity"):
        key_bucket[fixed] = fixed
    raw_contrib = result.get("contribution") or {}
    by_asset = {k: v for k, v in raw_contrib.items() if not k.startswith("_")}
    by_bucket: dict[str, float] = {}
    for key, value in by_asset.items():
        bucket = key_bucket.get(key, "other")
        by_bucket[bucket] = by_bucket.get(bucket, 0.0) + value
    years_span = max((panels.all_dates.max() - pd.Timestamp(start)).days / 365.25, 1.0)
    attribution = {
        "basis": "算术贡献：按每月初目标权重 × 当月收益累计，未复利；费用与交易成本单列",
        "years": round(years_span, 4),
        "by_bucket": {k: round(v, 6) for k, v in sorted(by_bucket.items())},
        "by_bucket_annualized": {k: round(v / years_span, 6) for k, v in sorted(by_bucket.items())},
        "by_asset": {k: round(v, 6) for k, v in sorted(by_asset.items())},
        "fee": round(float(raw_contrib.get("_fee", 0.0)), 6),
        "cost": round(float(raw_contrib.get("_cost", 0.0)), 6),
    }

    full = period_metrics(df, start, df.index.max())
    design = period_metrics(df, start, design_end)
    valid = period_metrics(df, valid_start, df.index.max())
    alpha = {c: alpha_beta(df[c], df["60/40"]) for c in df.columns}
    excess = {c: excess_stats(df[c], df["60/40"]) for c in df.columns}

    choice_key = "static_weights"
    choice = "简版-季度"

    freq_stats = {}
    for label, item in result.get("freq", {}).items():
        m = metrics(item["returns"])
        to = item.get("turnover") or []
        avg_to = float(np.mean([x[1] for x in to])) if to else 0.0
        freq_stats[label] = {
            **m,
            "start": str(item["returns"].index.min().date()),
            "end": str(item["returns"].index.max().date()),
            "avg_turnover": avg_to,
            "annual_turnover": avg_to * {"季度": 4, "半年度": 2, "年度": 1}.get(label, 4),
        }

    stats = {
        "full": full,
        "design": design,
        "valid": valid,
        "alpha": alpha,
        "excess": excess,
        "choice": choice_key,
        "config_buckets": config.get("buckets", []),
    }

    config_refs = {
        str(m.get("ref"))
        for b in config.get("buckets", [])
        for m in b.get("members", [])
        if m.get("ref")
    }
    available_refs_set = {f"sw:{c}" for c in panels.sw["code"].astype(str).unique()}
    available_refs_set |= {f"cs:{c}" for c, d in panels.cs.items() if d is not None and len(d)}
    missing_refs = sorted(config_refs - available_refs_set)

    payload = {
        "schema_version": SCHEMA_VERSION,
        "engine_version": __version__,
        "config_version": cfg.version,
        "config_hash": policy_fingerprint(config),
        "data_fingerprint": panels_fingerprint(panels),
        "generated_at": now_str(),
        "data_as_of": str(panels.all_dates.max().date()),
        "benchmark_notes": result.get("benchmark_notes", []),
        "excluded_benchmarks": result.get("excluded_benchmarks", []),
        "sensitivity_notes": result.get("sensitivity_notes", []),
        "excluded_sensitivities": result.get("excluded_sensitivities", []),
        "params": {
            "config_start": start,
            "effective_start": str(df.index.min().date()),
            "cost_rate": cost_rate,
            "benchmark": (
                "60/40（全期完整）；60/35/5 仅从 2017-03 黄金可得后另列"
                + (
                    "；" + "；".join(str(n) for n in (result.get("benchmark_notes") or []))
                    if result.get("benchmark_notes")
                    else ""
                )
            ),
            "missing_return_policy": "实际正权重持有月份缺少收益即报错；未使用资产缺失保留 NaN，不填 0",
            "input_freshness_policy": (
                f"沪深300 PE 距调仓日最多 {MAX_PE_INPUT_STALE_DAYS} 天、"
                f"10Y 国债最多 {MAX_RATE_INPUT_STALE_DAYS} 天；超限即报错，不静默降级"
            ),
            "fees": dict(eng.get("fees") or FEE_RATES),
            "cs_codes": sorted(panels.cs),
            "pe_source": panels.pe_source,
            "cs_dividend_yield": "DY_CONST 固定股息率近似（回测）",
            "sensitivity": "signal_lag_1m 为全部信号滞后一个月的对照，不进入正式指标",
        },
        "data_coverage": {
            "missing_refs": missing_refs,
            "sw_months": int(panels.sw["date"].nunique()),
            "sw_start": str(panels.sw["date"].min().date()),
            "sw_end": str(panels.sw["date"].max().date()),
        },
        "start": df.index.min().strftime("%Y-%m-%d"),
        "end": df.index.max().strftime("%Y-%m-%d"),
        "design_period": [str(pd.Timestamp(start).date()), str(design_end.date())],
        "validation_period": [str(valid_start.date()), df.index.max().strftime("%Y-%m-%d")],
        "full_metrics": full,
        "design_metrics": design,
        "validation_metrics": valid,
        "alpha_beta": alpha,
        "excess": excess,
        "choice": choice,
        "choice_key": choice_key,
        "sensitivity": sensitivity,
        "attribution": attribution,
        "frequency": freq_stats,
        "simple_ops": result.get("simple_ops", {}),
        "fees": dict(eng.get("fees") or FEE_RATES),
        "yearly": {str(k.year): float(v) for k, v in yearly_returns(df[choice]).items()},
        "latest_weights": result["weights"][choice_key][-1]["weights"] if result["weights"][choice_key] else {},
        "input_freshness": result.get("input_freshness", {}),
        "quarters": [x["date"] for x in result["weights"][choice_key]],
    }
    ret = df.reset_index().rename(columns={df.reset_index().columns[0]: "date"})
    payload["returns"] = [
        {
            "date": pd.Timestamp(row["date"]).strftime("%Y-%m-%d"),
            **{c: (None if pd.isna(row[c]) else float(row[c])) for c in df.columns},
        }
        for _, row in ret.iterrows()
    ]
    from compass.engine.weekly import build_weekly_curve

    weekly = build_weekly_curve(
        store,
        cs_codes=list(panels.cs.keys()),
        weight_log=result["weights"][choice_key],
        start=start,
        cost_rate=cost_rate,
        fee_overrides=dict(eng.get("fees") or FEE_RATES),
    )
    if weekly:
        payload["weekly"] = weekly
    return BacktestRun(payload=payload, result=result, stats=stats)


if __name__ == "__main__":
    raise SystemExit("请改用 python -m compass backtest")
