# -*- coding: utf-8 -*-
"""回测引擎：权重序列、调仓频率、费用与组合运行。"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from core.config import load_config
from core.io import now_str, write_json
from core.log import log as _log
from core.metrics import alpha_beta, excess_stats, metrics, period_metrics, slice_period, yearly_returns
from core.paths import ARCHIVE_REPORTS, DATA
from datasource.panels import (
    BUCKET_RET,
    CS_CODES,
    DY_CONST,
    available_refs,
    build_panels,
    erp_panel,
    filter_config,
)
from engine.variants import VARIANT_LABELS, overlay_config
import model

OUTPUT_HTML = ARCHIVE_REPORTS / "回测报告.html"
RESULT_JSON = DATA / "backtest_results.json"
START = "2011-03-31"
DESIGN_END = pd.Timestamp("2018-12-31")
VALID_START = pd.Timestamp("2019-01-01")
FINAL_VARIANT = "static_weights"
FEE_RATES = {"overseas": 0.008, "spx": 0.008, "gold": 0.005, "defensive": 0.002}


def fee_rate(key: str) -> float:
    if key.startswith("sw:") or key.startswith("cs:"):
        return 0.005
    return FEE_RATES.get(key, 0.005)


# ---------------------------------------------------------------------------
# 数据

def weights_at(
    config: dict,
    panels: dict,
    t: pd.Timestamp,
    cache: dict | None = None,
    wcache: dict | None = None,
    tag: str | None = None,
) -> dict[str, float]:
    # 同一配置、同一调仓日的目标权重完全相同；毛收益/年度/涨跌带/频率对照直接复用
    if wcache is not None and tag is not None and (tag, t) in wcache:
        return dict(wcache[(tag, t)])
    as_of = t.strftime("%Y-%m-%d")
    tr = panels["treasury"]
    tr_slice = tr[tr["date"] <= t].dropna(subset=["cn10y"])
    if tr_slice.empty:
        raise ValueError(f"{as_of} 缺少 10Y 国债收益率，无法计算 ERP")
    y10 = float(tr_slice.iloc[-1]["cn10y"])
    tr_date = str(pd.to_datetime(tr_slice.iloc[-1]["date"]).date())

    # ERP 缺数据时显式报错：不静默退化成默认值
    cs300 = panels["cs"].get("000300")
    if cs300 is None or not len(cs300):
        raise ValueError(f"{as_of} 缺少沪深300 PE 历史，无法计算 ERP")
    # 中证官网 PE 只在部分交易日有值；取 t 之前最后一个有效 PE，避免
    # 取到 NaN 后又静默退回默认值（这是旧实现的主要误导来源）。
    sub = cs300[cs300["date"] <= t].dropna(subset=["pe"])
    if sub.empty:
        raise ValueError(f"{as_of} 之前没有有效的沪深300 PE，无法计算 ERP")
    pe300 = pd.to_numeric(sub.iloc[-1]["pe"], errors="coerce")
    erp_val = model.erp_value(pe300, y10)

    # 滚动波动率（风险平价变体用）：只用 t 及之前的数据，无未来函数
    ret_hist = panels["ret"].loc[panels["ret"].index <= t]
    ret_vol: dict[str, float] = {}
    if len(ret_hist) >= 24:
        rv = ret_hist.tail(36).std(ddof=1) * math.sqrt(12)
        ret_vol = {str(k): float(v) for k, v in rv.items() if pd.notna(v) and float(v) > 0}

    # 指标已缓存时，不需要再切全量历史；只解析当日可用标的
    if cache is not None and as_of in cache:
        refs = {f"sw:{c}" for c, d in panels["sw_first"].items() if d <= t}
        refs |= {f"cs:{c}" for c, d in panels["cs_first"].items() if d <= t}
        raw = {
            "sw_monthly": None,
            "sw_daily": None,
            "cs_hist": {},
            "cs_dy": {},
            "treasury": {"value": y10, "date": tr_date},
            "erp": erp_val,
            "etf_quotes": {},
            "ret_vol": ret_vol,
        }
    else:
        sw = panels["sw"]
        sw_slice = sw[sw["date"] <= t]
        if sw_slice.empty:
            return {"defensive": 1.0}
        cs_slice = {code: df[df["date"] <= t] for code, df in panels["cs"].items()}
        latest_sw_date = sw_slice["date"].max()
        raw = {
            "sw_monthly": sw_slice,
            "sw_daily": sw_slice[sw_slice["date"] == latest_sw_date],
            "cs_hist": cs_slice,
            "cs_dy": {
                code: pd.DataFrame({"date": [t], "dy1": [DY_CONST[code]]})
                for code in cs_slice
            },
            "treasury": {"value": y10, "date": tr_date},
            "erp": erp_val,
            "etf_quotes": {},
            "ret_vol": ret_vol,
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
    analysis = model.build_analysis(raw, cfg, write=False, cache=cache, as_of=as_of)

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
    weights = {k: v for k, v in weights.items() if k in panels["ret"].columns}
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
    panels: dict,
    start: str = START,
    fee: bool = True,
    rebalance_months: tuple[int, ...] = (3, 6, 9, 12),
    cache: dict | None = None,
    wcache: dict | None = None,
    tag: str | None = None,
    vol_control: tuple[float, float] | None = None,
    vol_log: list | None = None,
):
    """按季度调仓运行一个权重序列，返回月度收益、目标权重记录和换手。

    vol_control=(阈值, 削减幅度)：组合过去 24 个月实现波动超过阈值时，
    按比例削减风险资产并转入防御，形成组合层面的目标波动控制。
    """
    dates = panels["all_dates"]
    q_dates = [
        d for d in dates
        if d >= pd.Timestamp(start) and d.month in rebalance_months
    ]
    ret = panels["ret"]
    strat_ret: list[float] = []
    strat_dates: list[pd.Timestamp] = []
    weight_log: list[dict] = []
    turnover_log: list[tuple] = []

    current_w: dict[str, float] = {"defensive": 1.0}
    for qi, t in enumerate(q_dates):
        target = weights_at(config, panels, t, cache=cache, wcache=wcache, tag=tag)
        # 目标波动控制：用此前已实现的组合波动判断，不含当期与未来数据
        if vol_control is not None and len(strat_ret) >= 24:
            window = int(vol_control[2]) if len(vol_control) > 2 else 24
            if len(strat_ret) >= window:
                vol_t = float(pd.Series(strat_ret[-window:]).std(ddof=1) * math.sqrt(12))
                if vol_t > vol_control[0]:
                    risk = {k: v for k, v in target.items() if k != "defensive"}
                    rs = sum(risk.values())
                    keep = max(0.20, rs - vol_control[1])
                    if rs > 0 and keep < rs:
                        mult = keep / rs
                        target = {k: v * mult for k, v in risk.items()}
                        target["defensive"] = 1.0 - keep
                        if vol_log is not None:
                            vol_log.append(
                                {"date": t.strftime("%Y-%m-%d"), "vol": vol_t, "risk_before": rs, "risk_after": keep}
                            )
        turnover = sum(abs(target.get(k, 0) - current_w.get(k, 0)) for k in set(target) | set(current_w))
        turnover_log.append((t, turnover))
        weight_log.append({"date": t.strftime("%Y-%m-%d"), "weights": target.copy()})
        current_w = target
        next_q = q_dates[qi + 1] if qi + 1 < len(q_dates) else dates.max() + pd.offsets.MonthEnd(1)
        months = [d for d in dates if d > t and d <= next_q]
        for mi, m in enumerate(months):
            r = 0.0
            for k, w in current_w.items():
                if k in ret.columns:
                    r += w * float(ret.loc[m, k])
            if fee:
                r -= sum(w * fee_rate(k) / 12.0 for k, w in current_w.items() if k in ret.columns)
            if mi == 0:
                r -= 0.001 * turnover
            strat_ret.append(r)
            strat_dates.append(m)
            denom = 1 + r
            if denom != 0:
                current_w = {
                    k: w * (1 + float(ret.loc[m, k])) / denom
                    for k, w in current_w.items() if k in ret.columns
                }

    s = pd.Series(strat_ret, index=pd.to_datetime(strat_dates)).sort_index()
    return s, weight_log, turnover_log


def run_vol_monthly(
    config: dict,
    panels: dict,
    start: str = START,
    vol_threshold: float = 0.15,
    cut: float = 0.10,
    window: int = 12,
    hysteresis: float = 0.02,
    dd_gate: float | None = None,
    cache: dict | None = None,
    wcache: dict | None = None,
    tag: str | None = None,
) -> tuple[pd.Series, list[dict], list[tuple]]:
    """月末监控版波动控制：每月末检查实现波动，超阈值立即在次月降仓。

    与季度版的区别：不必等季末，触发当月即调（回测为月频，等同“次日”）。
    滞回带 hysteresis 用于避免阈值附近反复进出。
    dd_gate 给定时，还要求组合回撤低于该阈值（如 -0.05）才降仓，
    用于排除牛市急涨引起的波动误报。
    """
    dates = panels["all_dates"]
    first_q = next(d for d in dates if d >= pd.Timestamp(start) and d.month in (3, 6, 9, 12))
    months = [d for d in dates if d >= first_q]
    ret = panels["ret"]
    strat_ret: list[float] = []
    strat_dates: list[pd.Timestamp] = []
    current_w: dict[str, float] = {"defensive": 1.0}
    base_target: dict[str, float] = {"defensive": 1.0}
    active = False
    nav = peak = 1.0
    events: list[dict] = []
    turnover_log: list[tuple] = []

    for i, t in enumerate(months):
        is_q = t.month in (3, 6, 9, 12)
        if is_q:
            base_target = weights_at(config, panels, t, cache=cache, wcache=wcache, tag=tag)
        rebalance = is_q
        dd = nav / peak - 1
        if len(strat_ret) >= max(window, 6):
            vol_t = float(pd.Series(strat_ret[-window:]).std(ddof=1) * math.sqrt(12))
            gate_ok = dd_gate is None or dd < dd_gate
            if not active and vol_t > vol_threshold and gate_ok:
                active = True
                rebalance = True
                events.append({"date": str(t.date()), "state": "降仓", "vol": vol_t, "dd": dd})
            elif active and vol_t < vol_threshold - hysteresis:
                if dd_gate is None or dd > dd_gate + 0.02:
                    active = False
                    rebalance = True
                    events.append({"date": str(t.date()), "state": "恢复", "vol": vol_t, "dd": dd})

        target = dict(base_target)
        if active:
            risk = {k: v for k, v in target.items() if k != "defensive"}
            rs = sum(risk.values())
            keep = max(0.20, rs - cut)
            if rs > 0 and keep < rs:
                mult = keep / rs
                target = {k: v * mult for k, v in risk.items()}
                target["defensive"] = 1.0 - keep

        cost = 0.0
        if rebalance:
            turnover = sum(
                abs(target.get(k, 0) - current_w.get(k, 0)) for k in set(target) | set(current_w)
            )
            turnover_log.append((t, turnover))
            cost = 0.001 * turnover
            current_w = target

        if i + 1 < len(months):
            m = months[i + 1]
            r = 0.0
            for k, w in current_w.items():
                if k in ret.columns:
                    r += w * float(ret.loc[m, k])
            r -= sum(w * fee_rate(k) / 12.0 for k, w in current_w.items() if k in ret.columns)
            r -= cost
            strat_ret.append(r)
            strat_dates.append(m)
            nav *= 1 + r
            peak = max(peak, nav)
            denom = 1 + r
            if denom != 0:
                current_w = {
                    k: w * (1 + float(ret.loc[m, k])) / denom
                    for k, w in current_w.items() if k in ret.columns
                }

    s = pd.Series(strat_ret, index=pd.to_datetime(strat_dates)).sort_index()
    return s, events, turnover_log


def run_static(
    weights: dict[str, float],
    panels: dict,
    fee: bool = True,
    rebalance_months: tuple[int, ...] = (3, 6, 9, 12),
    start: str = START,
) -> pd.Series:
    """固定权重组合：只在指定月份调回目标，其余时间随行情漂移。"""
    dates = panels["all_dates"]
    q_dates = [d for d in dates if d >= pd.Timestamp(start) and d.month in rebalance_months]
    ret = panels["ret"]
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
            r = sum(wk * float(ret.loc[m, k]) for k, wk in w.items() if k in ret.columns)
            if fee:
                r -= sum(wk * fee_rate(k) / 12.0 for k, wk in w.items() if k in ret.columns)
            if mi == 0:
                r -= 0.001 * turnover
            vals.append(r)
            idx.append(m)
            denom = 1 + r
            if denom != 0:
                w = {k: wk * (1 + float(ret.loc[m, k])) / denom for k, wk in w.items() if k in ret.columns}
    return pd.Series(vals, index=pd.to_datetime(idx)).sort_index()


def fixed_weights(config: dict) -> tuple[dict[str, float], dict[str, str]]:
    """把配置的桶基准权重 × 桶内权重摊成固定资产权重，附带资产→桶映射。"""
    bucket_base = {b["id"]: float(b["base"]) for b in config["buckets"]}
    weights: dict[str, float] = {}
    key_bucket: dict[str, str] = {}
    for ins in config["instruments"]:
        bid = ins["bucket"]
        base = bucket_base.get(bid, 0.0)
        if base <= 0:
            continue
        key = ins.get("ref") or bid
        if key in BUCKET_RET:
            key = BUCKET_RET[key]
        weights[key] = weights.get(key, 0.0) + base * float(ins["weight"])
        key_bucket[key] = bid
    s = sum(weights.values())
    if s <= 0:
        return {"defensive": 1.0}, {"defensive": "defensive"}
    return {k: v / s for k, v in weights.items()}, key_bucket


def _bucket_drift(
    current: dict[str, float],
    target: dict[str, float],
    key_bucket: dict[str, str],
) -> float:
    """按大类汇总当前权重与目标权重的最大偏离。"""
    agg: dict[str, float] = {}
    for k in set(current) | set(target):
        b = key_bucket.get(k, k)
        agg[b] = agg.get(b, 0.0) + current.get(k, 0.0) - target.get(k, 0.0)
    return max((abs(v) for v in agg.values()), default=0.0)


def run_band(
    weights: dict[str, float],
    key_bucket: dict[str, str],
    panels: dict,
    band: float = 0.05,
    fee: bool = True,
    start: str = START,
):
    """涨跌幅触发：每月末检查，任一大类偏离目标达到 band 才整体调回。"""
    dates = panels["all_dates"]
    ret = panels["ret"]
    months = [d for d in dates if d > pd.Timestamp(start)]
    w = dict(weights)
    vals: list[float] = []
    idx: list[pd.Timestamp] = []
    ops: list[tuple[pd.Timestamp, float]] = []
    for m in months:
        r = sum(wk * float(ret.loc[m, k]) for k, wk in w.items() if k in ret.columns)
        if fee:
            r -= sum(wk * fee_rate(k) / 12.0 for k, wk in w.items() if k in ret.columns)
        vals.append(r)
        idx.append(m)
        denom = 1 + r
        if denom != 0:
            w = {
                k: wk * (1 + float(ret.loc[m, k])) / denom
                for k, wk in w.items() if k in ret.columns
            }
        if _bucket_drift(w, weights, key_bucket) >= band:
            turnover = sum(abs(weights.get(k, 0) - w.get(k, 0)) for k in set(weights) | set(w))
            vals[-1] -= 0.001 * turnover
            ops.append((m, turnover))
            w = dict(weights)
    s = pd.Series(vals, index=pd.to_datetime(idx)).sort_index()
    return s, ops


def config_key_bucket(config: dict) -> dict[str, str]:
    kb: dict[str, str] = {}
    for b in config["buckets"]:
        kb[b["id"]] = b["id"]
        for m in b.get("members", []):
            kb[m["ref"]] = b["id"]
    return kb


def run_target_band(
    config: dict,
    panels: dict,
    band: float = 0.05,
    fee: bool = True,
    cache: dict | None = None,
    wcache: dict | None = None,
    tag: str | None = None,
    start: str = START,
):
    """季度更新目标、偏离达标才动手：把“估值决定仓位”和“涨跌带省操作”合在一起。"""
    dates = panels["all_dates"]
    ret = panels["ret"]
    months = [d for d in dates if d > pd.Timestamp(start)]
    target = weights_at(config, panels, pd.Timestamp(start), cache=cache, wcache=wcache, tag=tag)
    current = dict(target)
    kb = config_key_bucket(config)
    vals: list[float] = []
    idx: list[pd.Timestamp] = []
    ops: list[tuple[pd.Timestamp, float]] = []
    for m in months:
        r = sum(w * float(ret.loc[m, k]) for k, w in current.items() if k in ret.columns)
        if fee:
            r -= sum(w * fee_rate(k) / 12.0 for k, w in current.items() if k in ret.columns)
        vals.append(r)
        idx.append(m)
        denom = 1 + r
        if denom != 0:
            current = {
                k: w * (1 + float(ret.loc[m, k])) / denom
                for k, w in current.items() if k in ret.columns
            }
        if m.month in (3, 6, 9, 12):
            target = weights_at(config, panels, m, cache=cache, wcache=wcache, tag=tag)
        if _bucket_drift(current, target, kb) >= band:
            turnover = sum(abs(target.get(k, 0) - current.get(k, 0)) for k in set(target) | set(current))
            vals[-1] -= 0.001 * turnover
            ops.append((m, turnover))
            current = dict(target)
    s = pd.Series(vals, index=pd.to_datetime(idx)).sort_index()
    return s, ops


def run_trigger(
    config: dict,
    panels: dict,
    single_gain: float | None = None,
    portfolio_gain: float | None = None,
    fee: bool = True,
    cache: dict | None = None,
    wcache: dict | None = None,
    tag: str | None = None,
    start: str = START,
):
    """季度调仓 + 条件触发（低频）：
    - single_gain：单一持仓自上次调仓涨幅达到阈值，减回目标，差额转入防御；
    - portfolio_gain：组合自上次调仓涨幅达到阈值，整体调回目标。
    """
    dates = panels["all_dates"]
    ret = panels["ret"]
    months = [d for d in dates if d > pd.Timestamp(start)]
    target = weights_at(config, panels, pd.Timestamp(start), cache=cache, wcache=wcache, tag=tag)
    current = dict(target)
    nav = {k: 1.0 for k in current}
    port_nav = 1.0
    vals: list[float] = []
    idx: list[pd.Timestamp] = []
    ops: list[tuple[pd.Timestamp, float, str]] = []
    for m in months:
        r = sum(w * float(ret.loc[m, k]) for k, w in current.items() if k in ret.columns)
        if fee:
            r -= sum(w * fee_rate(k) / 12.0 for k, w in current.items() if k in ret.columns)
        vals.append(r)
        idx.append(m)
        denom = 1 + r
        if denom != 0:
            current = {
                k: w * (1 + float(ret.loc[m, k])) / denom
                for k, w in current.items() if k in ret.columns
            }
        for k in list(nav):
            if k in ret.columns:
                nav[k] *= 1 + float(ret.loc[m, k])
        port_nav *= 1 + r

        turnover = 0.0
        reason = ""
        if m.month in (3, 6, 9, 12):
            target = weights_at(config, panels, m, cache=cache, wcache=wcache, tag=tag)
            turnover = sum(abs(target.get(k, 0) - current.get(k, 0)) for k in set(target) | set(current))
            current = dict(target)
            nav = {k: 1.0 for k in current}
            port_nav = 1.0
            reason = "quarter"
        elif portfolio_gain is not None and port_nav - 1 >= portfolio_gain:
            turnover = sum(abs(target.get(k, 0) - current.get(k, 0)) for k in set(target) | set(current))
            current = dict(target)
            nav = {k: 1.0 for k in current}
            port_nav = 1.0
            reason = "portfolio"
        elif single_gain is not None:
            for k in list(current):
                if k == "defensive" or k not in target:
                    continue
                if nav.get(k, 1.0) - 1 >= single_gain and current[k] > target.get(k, 0):
                    excess = current[k] - target.get(k, 0)
                    current[k] = target.get(k, 0)
                    current["defensive"] = current.get("defensive", 0.0) + excess
                    nav[k] = 1.0
                    turnover += excess
                    reason = "single"
        if turnover > 0:
            if fee:
                vals[-1] -= 0.001 * turnover
            ops.append((m, turnover, reason))
    s = pd.Series(vals, index=pd.to_datetime(idx)).sort_index()
    return s, ops


def run_asset_rules(
    config: dict,
    panels: dict,
    asset_band: float | None = None,
    dd_add: float | None = None,
    gain_trim: float | None = None,
    dd_window: int = 12,
    fee: bool = True,
    cache: dict | None = None,
    wcache: dict | None = None,
    tag: str | None = None,
    start: str = START,
):
    """季度调仓 + 单资产条件：
    - asset_band：单资产权重偏离目标达到阈值，调回目标；
    - dd_add：单资产从 N 个月高点回撤达到阈值且低于目标，用防御仓补回目标；
    - gain_trim：单资产自上次调仓涨幅达到阈值且高于目标，减回目标。
    """
    dates = panels["all_dates"]
    ret = panels["ret"]
    months = [d for d in dates if d > pd.Timestamp(start)]
    target = weights_at(config, panels, pd.Timestamp(start), cache=cache, wcache=wcache, tag=tag)
    current = dict(target)
    nav = {k: 1.0 for k in current}
    armed = {k: True for k in current}
    keys = [k for k in current if k in ret.columns]
    px = (1 + ret[keys]).cumprod()
    roll = px.rolling(dd_window, min_periods=6).max()
    vals: list[float] = []
    idx: list[pd.Timestamp] = []
    ops: list[tuple[pd.Timestamp, float, str]] = []
    for m in months:
        r = sum(w * float(ret.loc[m, k]) for k, w in current.items() if k in ret.columns)
        if fee:
            r -= sum(w * fee_rate(k) / 12.0 for k, w in current.items() if k in ret.columns)
        vals.append(r)
        idx.append(m)
        denom = 1 + r
        if denom != 0:
            current = {
                k: w * (1 + float(ret.loc[m, k])) / denom
                for k, w in current.items() if k in ret.columns
            }
        for k in list(nav):
            if k in ret.columns:
                nav[k] *= 1 + float(ret.loc[m, k])

        turnover = 0.0
        reason = ""
        if m.month in (3, 6, 9, 12):
            target = weights_at(config, panels, m, cache=cache, wcache=wcache, tag=tag)
            turnover = sum(abs(target.get(k, 0) - current.get(k, 0)) for k in set(target) | set(current))
            current = dict(target)
            nav = {k: 1.0 for k in current}
            armed = {k: True for k in current}
            reason = "quarter"
        else:
            if asset_band is not None:
                for k in list(current):
                    if k == "defensive" or k not in target:
                        continue
                    diff = current[k] - target.get(k, 0)
                    if abs(diff) >= asset_band:
                        current[k] = target.get(k, 0)
                        current["defensive"] = current.get("defensive", 0.0) + diff
                        turnover += abs(diff)
                        reason = "band"
            if gain_trim is not None:
                for k in list(current):
                    if k == "defensive" or k not in target:
                        continue
                    if nav.get(k, 1.0) - 1 >= gain_trim and current[k] > target.get(k, 0):
                        excess = current[k] - target.get(k, 0)
                        current[k] = target.get(k, 0)
                        current["defensive"] = current.get("defensive", 0.0) + excess
                        nav[k] = 1.0
                        turnover += excess
                        reason = "trim"
            if dd_add is not None:
                for k in list(current):
                    if k == "defensive" or k not in px.columns:
                        continue
                    rm = roll.loc[m, k]
                    dd = (px.loc[m, k] / rm - 1) if pd.notna(rm) and rm > 0 else 0.0
                    if dd <= -dd_add and armed.get(k, True) and current[k] < target.get(k, 0) - 0.005:
                        room = max(0.0, current.get("defensive", 0.0) - 0.30)
                        add = min(target.get(k, 0) - current[k], room)
                        if add > 1e-6:
                            current[k] += add
                            current["defensive"] -= add
                            turnover += 2 * add
                            armed[k] = False
                            reason = "dd"
                    elif dd > -0.05:
                        armed[k] = True
        if turnover > 0:
            if fee:
                vals[-1] -= 0.001 * turnover
            ops.append((m, turnover, reason))
    s = pd.Series(vals, index=pd.to_datetime(idx)).sort_index()
    return s, ops


ERP_BANDS_60 = [(5.0, 0.60), (4.0, 0.55), (3.0, 0.50), (2.0, 0.45), (0.0, 0.35)]
ERP_BANDS_80 = [(5.0, 0.75), (4.0, 0.70), (3.0, 0.60), (2.0, 0.50), (0.0, 0.40)]



def erp_target(
    t: pd.Timestamp,
    erp: pd.Series,
    bands: list,
    ratios: dict[str, float],
    overseas: float = 0.05,
    gold: float = 0.05,
) -> dict[str, float]:
    hist = erp[erp.index <= t]
    if hist.empty:
        raise ValueError(f"{t.date()} 缺少 ERP 数据")
    e = float(hist.iloc[-1])
    eq = bands[-1][1]
    for th, w in bands:
        if e >= th:
            eq = w
            break
    tactical = max(0.0, eq - overseas)
    total = sum(ratios.values()) or 1.0
    w = {k: tactical * v / total for k, v in ratios.items() if v > 0}
    w["overseas"] = overseas
    w["gold"] = gold
    w["defensive"] = max(0.0, 1.0 - eq - gold)
    return w


def run_dynamic_target(
    target_func,
    panels: dict,
    rebalance_months: tuple[int, ...] = (3, 6, 9, 12),
    fee: bool = True,
    start: str = START,
) -> pd.Series:
    """按给定目标函数做季度调仓，用于 ERP 等外部信号。"""
    dates = panels["all_dates"]
    ret = panels["ret"]
    q_dates = [d for d in dates if d >= pd.Timestamp(start) and d.month in rebalance_months]
    current: dict[str, float] = {"defensive": 1.0}
    vals: list[float] = []
    idx: list[pd.Timestamp] = []
    for qi, t in enumerate(q_dates):
        target = target_func(t)
        turnover = sum(abs(target.get(k, 0) - current.get(k, 0)) for k in set(target) | set(current))
        current = dict(target)
        next_q = q_dates[qi + 1] if qi + 1 < len(q_dates) else dates.max() + pd.offsets.MonthEnd(1)
        months = [d for d in dates if d > t and d <= next_q]
        for mi, m in enumerate(months):
            r = sum(w * float(ret.loc[m, k]) for k, w in current.items() if k in ret.columns)
            if fee:
                r -= sum(w * fee_rate(k) / 12.0 for k, w in current.items() if k in ret.columns)
            if mi == 0:
                r -= 0.001 * turnover
            vals.append(r)
            idx.append(m)
            denom = 1 + r
            if denom != 0:
                current = {
                    k: w * (1 + float(ret.loc[m, k])) / denom
                    for k, w in current.items() if k in ret.columns
                }
    return pd.Series(vals, index=pd.to_datetime(idx)).sort_index()


def run_backtest(config: dict, panels: dict) -> dict[str, Any]:
    # 所有变体共享同一份“按日期缓存”的估值指标，避免每季度、每个变体重复重算
    metric_cache: dict = {}
    weight_cache: dict = {}
    # 只保留三档复杂度 + 红利桶构造对照，避免报告被大量变体淹没
    variants = [
        "static_weights", "full20", "simple_valuation", "quant_only",
        "div_mix3", "old_div", "div_100_h", "div_100_930", "div_930955",
    ]
    out = {}
    weight_log = {}
    turnover_log = {}
    for v in variants:
        cfg = overlay_config(config, v)
        s, w, to = run_weights(
            cfg, panels, fee=True, cache=metric_cache, wcache=weight_cache, tag=v
        )
        out[VARIANT_LABELS[v]] = s
        weight_log[v] = w
        turnover_log[v] = to
        _log(f"  {VARIANT_LABELS[v]}：年化 {metrics(s)['cagr']*100:.2f}%")

    # 简版的调仓方式对照：季度 / 年度 / 涨跌带
    simple_cfg = overlay_config(config, "static_weights")
    annual, annual_w, annual_to = run_weights(
        simple_cfg,
        panels,
        fee=True,
        rebalance_months=(6,),
        cache=metric_cache,
        wcache=weight_cache,
        tag="static_weights",
    )
    out["简版-年度"] = annual
    band_ops: dict[str, list[tuple[pd.Timestamp, float]]] = {}
    for label, band in [("简版-±5%带", 0.05), ("简版-±8%带", 0.08)]:
        s, ops = run_target_band(
            simple_cfg, panels, band, cache=metric_cache, wcache=weight_cache, tag="static_weights"
        )
        out[label] = s
        band_ops[label] = ops
        _log(f"  {label}：年化 {metrics(s)['cagr']*100:.2f}%")

    years = max((panels["all_dates"].max() - pd.Timestamp(START)).days / 365.25, 1.0)
    simple_ops = {
        "简版-季度": (4.0, 4.0),
        "简版-年度": (1.0, 1.0),
        "简版-±5%带": (len(band_ops.get("简版-±5%带", [])) / years, 4.0),
        "简版-±8%带": (len(band_ops.get("简版-±8%带", [])) / years, 4.0),
    }

    gross_choice, _, _ = run_weights(
        overlay_config(config, FINAL_VARIANT),
        panels,
        fee=False,
        cache=metric_cache,
        wcache=weight_cache,
        tag=FINAL_VARIANT,
    )

    benchmarks = {
        "60/35/5": run_static({"cs:000300": 0.60, "defensive": 0.35, "gold": 0.05}, panels),
        "沪深300": run_static({"cs:000300": 1.0}, panels),
        "全球60/40": run_static(
            {"cs:000300": 0.30, "overseas": 0.30, "defensive": 0.35, "gold": 0.05}, panels
        ),
        "低波50指数": run_static({"cs:H30269": 1.0}, panels),
        "低波100指数": run_static({"cs:930955": 1.0}, panels),
        "银行指数": run_static({"sw:801780": 1.0}, panels),
    }
    out.update(benchmarks)

    # 调仓频率对照：季度 / 半年度 / 年度（都从 2011-06 首次调仓，收益从 2011-07 起）
    freq = {}
    for label, months in [("季度", (3, 6, 9, 12)), ("半年度", (6, 12)), ("年度", (6,))]:
        s, w, to = run_weights(
            overlay_config(config, FINAL_VARIANT),
            panels,
            start="2011-06-30",
            fee=True,
            rebalance_months=months,
            cache=metric_cache,
            wcache=weight_cache,
            tag=FINAL_VARIANT,
        )
        freq[label] = {"returns": s, "turnover": to, "weights": w}

    # 条件触发对照：季度之外，单品种涨幅/偏离/回撤达到阈值才动手
    trigger_cfg = overlay_config(config, FINAL_VARIANT)
    triggers = {}
    for label, sg in [("单品涨20%止盈", 0.20), ("单品涨30%止盈", 0.30)]:
        s, ops = run_trigger(
            trigger_cfg,
            panels,
            single_gain=sg,
            cache=metric_cache,
            wcache=weight_cache,
            tag=FINAL_VARIANT,
        )
        triggers[label] = {"returns": s, "ops": ops}
        _log(f"  {label}：年化 {metrics(s)['cagr']*100:.2f}%")
    for label, kwargs in [
        ("单资产偏离2pp", {"asset_band": 0.02}),
        ("回撤20%加仓", {"dd_add": 0.20}),
        ("偏离5pp+回撤20%", {"asset_band": 0.05, "dd_add": 0.20}),
    ]:
        s, ops = run_asset_rules(
            trigger_cfg,
            panels,
            cache=metric_cache,
            wcache=weight_cache,
            tag=FINAL_VARIANT,
            **kwargs,
        )
        triggers[label] = {"returns": s, "ops": ops}
        _log(f"  {label}：年化 {metrics(s)['cagr']*100:.2f}%")

    df = pd.DataFrame(out).sort_index()
    return {
        "returns": df,
        "gross_choice": gross_choice,
        "weights": weight_log,
        "turnover": turnover_log,
        "variants": variants,
        "freq": freq,
        "simple_ops": simple_ops,
        "triggers": triggers,
    }



def main() -> None:
    config = load_config()
    _log("=" * 64)
    _log("准备长周期数据")
    panels = build_panels()
    _log(f"数据区间：{panels['all_dates'].min().date()} → {panels['all_dates'].max().date()}")
    _log("开始回测（净费后 + 样本外验证）")
    result = run_backtest(config, panels)
    df = result["returns"]

    full = period_metrics(df, START, df.index.max())
    design = period_metrics(df, START, DESIGN_END)
    valid = period_metrics(df, VALID_START, df.index.max())
    alpha = {c: alpha_beta(df[c], df["60/35/5"]) for c in df.columns}
    excess = {c: excess_stats(df[c], df["60/35/5"]) for c in df.columns}

    # 选择规则：设计期排序只作参考；最终版本由两期稳定性 + 操作成本预先确定。
    candidates = [
        "简版-季度", "简版-年度", "简版-±5%带", "简版-±8%带",
        "中档-纯估值", "复杂-估值×确定性",
        "银行50+低波100", "纯低波50", "纯低波100", "银行40+双低波",
        "旧红利(银行50+低波50)",
    ]
    ranked = sorted(
        candidates,
        key=lambda c: (design[c]["calmar"] * 0.5 + design[c]["sharpe"] * 0.5),
        reverse=True,
    )
    choice_key = FINAL_VARIANT
    choice = VARIANT_LABELS[choice_key]

    freq_stats = {}
    for label, item in result.get("freq", {}).items():
        m = metrics(item["returns"])
        to = item.get("turnover") or []
        avg_to = float(np.mean([x[1] for x in to])) if to else 0.0
        freq_stats[label] = {
            **m,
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
        "ranked": ranked,
    }

    trigger_stats = {}
    for label, item in result.get("triggers", {}).items():
        s = item["returns"]
        m = metrics(s)
        v = metrics(slice_period(s, VALID_START, s.index.max()))
        years = max((s.index.max() - s.index.min()).days / 365.25, 1.0)
        singles = [x for x in item["ops"] if len(x) > 2 and x[2] != "quarter"]
        trigger_stats[label] = {
            **m,
            "validation_calmar": v["calmar"],
            "count": len(singles),
            "per_year": len(singles) / years,
        }

    config_refs = {
        str(m.get("ref"))
        for b in config.get("buckets", [])
        for m in b.get("members", [])
        if m.get("ref")
    }
    available_refs_set = {f"sw:{c}" for c in panels["sw"]["code"].astype(str).unique()}
    available_refs_set |= {f"cs:{c}" for c, d in panels["cs"].items() if d is not None and len(d)}
    missing_refs = sorted(config_refs - available_refs_set)

    write_json(
        RESULT_JSON,
        {
            "schema_version": model.SCHEMA_VERSION,
            "config_version": str(config.get("meta", {}).get("version", "unknown")),
            "generated_at": now_str(),
            "data_as_of": str(panels["all_dates"].max().date()),
            "params": {
                "start": START,
                "final_variant": FINAL_VARIANT,
                "fees": FEE_RATES,
                "cs_codes": CS_CODES,
                "pe_source": panels.get("pe_source", "csindex"),
                "cs_dividend_yield": "DY_CONST 固定股息率近似（回测）；仪表盘用中证官网最新股息率分位",
            },
            "data_coverage": {
                "missing_refs": missing_refs,
                "sw_months": int(panels["sw"]["date"].nunique()),
                "sw_start": str(panels["sw"]["date"].min().date()),
                "sw_end": str(panels["sw"]["date"].max().date()),
            },
            "start": df.index.min().strftime("%Y-%m-%d"),
            "end": df.index.max().strftime("%Y-%m-%d"),
            "design_period": [str(pd.Timestamp(START).date()), str(DESIGN_END.date())],
            "validation_period": [str(VALID_START.date()), df.index.max().strftime("%Y-%m-%d")],
            "full_metrics": full,
            "design_metrics": design,
            "validation_metrics": valid,
            "alpha_beta": alpha,
            "excess": excess,
            "choice": choice,
            "choice_key": choice_key,
            "ranked": ranked,
            "frequency": freq_stats,
            "triggers": trigger_stats,
            "simple_ops": result.get("simple_ops", {}),
            "fees": {"equity": 0.005, "overseas": 0.008, "gold": 0.005, "defensive": 0.002},
            "yearly": {str(k.year): float(v) for k, v in yearly_returns(df[choice]).items()},
            "latest_weights": result["weights"][choice_key][-1]["weights"] if result["weights"][choice_key] else {},
            "quarters": [x["date"] for x in result["weights"][choice_key]],
        },
    )
    from render.backtest_report import generate_report

    path = generate_report(result, panels, config, stats)

    _log("\n全样本（净费后）：")
    for name in df.columns:
        m = full[name]
        _log(f"  {name}: 年化 {m['cagr']*100:.2f}% | 回撤 {m['max_drawdown']*100:.2f}% | Sharpe {m['sharpe']:.2f} | Calmar {m['calmar']:.2f}")
    _log("\n验证期 2019-2026（净费后）：")
    for name in candidates:
        m = valid[name]
        _log(f"  {name}: 年化 {m['cagr']*100:.2f}% | 回撤 {m['max_drawdown']*100:.2f}% | Sharpe {m['sharpe']:.2f} | Calmar {m['calmar']:.2f}")
    _log(f"\n设计期综合排序（仅参考）：{', '.join(ranked)}")
    _log(f"最终选择：{choice}（估值只调总仓位，桶权重和桶内权重固定）")
    _log("\n调仓频率（2011-07 起）：")
    for label, m in freq_stats.items():
        _log(f"  {label}: 年化 {m['cagr']*100:.2f}% | 回撤 {m['max_drawdown']*100:.2f}% | Sharpe {m['sharpe']:.2f} | 年化换手 {m['annual_turnover']*100:.1f}%")
    _log(f"\n回测报告：{path}")


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    main()
