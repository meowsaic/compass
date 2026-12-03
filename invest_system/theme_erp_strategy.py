# -*- coding: utf-8 -*-
"""独立策略：行业主题 ETF 联接基金 + ERP 0-100% 权益。

不改动现有基线代码与配置。规则：
1. 总权益由 ERP 线性映射：ERP<=1% → 0%，ERP>=7% → 100%，中间线性。
2. 权益内部 80% 配行业主题 ETF（申万一级行业指数做代理），20% 配红利低波。
3. 行业入选条件（全部满足）：
   - 估值分位 <=30%（非周期 PE、周期 PB，十年分位）；
   - 安全：3 年波动率分位与 3 年最大回撤分位的均值 <=50，且 ROE 代理 >=3%；
   - 排除：盈利持续下修/结构性衰退（只排除，不加分）。
4. 最多 8 个行业等权；单行业不超过总组合 10%；未用额度归红利低波。
5. 季度调仓；行业 ETF 联接费率 0.6%/年，红利 0.3%/年，防御 0.2%/年，单边交易成本 0.1%。

运行：python -X utf8 invest_system/theme_erp_strategy.py
输出：invest_system/data/theme_erp_results.json
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))

import backtest as bt  # noqa: E402
import model  # noqa: E402
from common import DATA, load_config  # noqa: E402

FILLED_SW = DATA / "sw_monthly_filled.csv"

# 默认参数；实际运行由 config.research.theme_erp 覆盖
START = "2011-03-31"
ERP_FLOOR = 1.0
ERP_CAP = 7.0
GATE = 30.0
SAFETY_PCT = 50.0
MIN_ROE = 0.03
MAX_NAMES = 8
INDUSTRY_SLEEVE = 0.80
SINGLE_CAP = 0.10

FEE = {"cs:930955": 0.003, "defensive": 0.002}
INDUSTRY_FEE = 0.006


def research_params(config: dict) -> dict:
    p = dict((config.get("research") or {}).get("theme_erp") or {})
    return {
        "start": str(p.get("start", START)),
        "erp_floor": float(p.get("erp_floor", ERP_FLOOR)),
        "erp_cap": float(p.get("erp_cap", ERP_CAP)),
        "gate": float(p.get("gate", GATE)),
        "safety_pct": float(p.get("safety_pct", SAFETY_PCT)),
        "min_roe": float(p.get("min_roe", MIN_ROE)),
        "max_names": int(p.get("max_names", MAX_NAMES)),
        "industry_sleeve": float(p.get("industry_sleeve", INDUSTRY_SLEEVE)),
        "single_cap": float(p.get("single_cap", SINGLE_CAP)),
    }


def _fee(key: str) -> float:
    if key.startswith("sw:"):
        return INDUSTRY_FEE
    return FEE.get(key, 0.005)


def _last_on_or_before(s: pd.Series, d: pd.Timestamp):
    s = s[s.index <= d]
    return float(s.iloc[-1]) if len(s) else None


def industry_state(g: pd.DataFrame, t: pd.Timestamp, ret: pd.DataFrame, config: dict) -> dict | None:
    g = g.sort_values("date")
    g = g[g["date"] <= t]
    if len(g) < 36:
        return None
    g = g.tail(120)
    last = g.iloc[-1]
    pe, pb, close = float(last["pe"]), float(last["pb"]), float(last["close"])
    if pe <= 0 or pb <= 0 or close <= 0:
        return None
    code = str(last["code"])
    cyclical = model.is_cyclical(code, config)

    pct_series = pd.to_numeric(g["pb" if cyclical else "pe"], errors="coerce").dropna()
    if len(pct_series) < 36:
        return None
    cur = pb if cyclical else pe
    val_pct = float((pct_series <= cur).mean() * 100)

    gg = g.copy()
    gg["E"] = pd.to_numeric(gg["close"], errors="coerce") / pd.to_numeric(gg["pe"], errors="coerce")
    gg["ROE"] = pd.to_numeric(gg["pb"], errors="coerce") / pd.to_numeric(gg["pe"], errors="coerce")
    E = gg.set_index("date")["E"].replace([np.inf, -np.inf], np.nan).dropna()
    if len(E) < 37 or E.iloc[-1] <= 0:
        return None
    et = float(E.iloc[-1])

    def growth(months: int):
        e0 = _last_on_or_before(E, t - pd.DateOffset(months=months))
        return (et / e0 - 1) if e0 and e0 > 0 else None

    roe_recent = (
        gg.set_index("date")["ROE"].replace([np.inf, -np.inf], np.nan).dropna().tail(36)
    )
    roe3 = float(roe_recent.mean()) if len(roe_recent) >= 24 else None

    r = ret[f"sw:{code}"].loc[:t].tail(36)
    vol3 = float(r.std() * np.sqrt(12)) if len(r) >= 24 else None
    cum = (1 + r).cumprod()
    dd = cum / cum.cummax() - 1
    mdd3 = float(-dd.min()) if len(dd) else None

    return {
        "code": code,
        "name": model.name_overrides(config).get(code, str(last["name"])),
        "ref": f"sw:{code}",
        "val_pct": val_pct,
        "cyclical": cyclical,
        "pe": pe,
        "pb": pb,
        "e12": growth(12),
        "e24": growth(24),
        "e36": growth(36),
        "roe3": roe3,
        "vol3": vol3,
        "mdd3": mdd3,
    }


def exclusion_reason(s: dict) -> str | None:
    reasons = []
    e12, e24, e36, roe3 = s["e12"], s["e24"], s["e36"], s["roe3"]
    if e12 is not None and e24 is not None and e12 < -0.10 and e24 < -0.05:
        reasons.append("盈利持续下修")
    if e36 is not None and e36 < -0.10:
        reasons.append("3年盈利萎缩")
    if roe3 is not None and roe3 < 0.04 and (e36 is None or e36 < 0):
        reasons.append("ROE代理偏低")
    return "；".join(reasons) if reasons else None


def states_at(panels: dict, t: pd.Timestamp, config: dict) -> list[dict]:
    out = []
    for _, g in panels["sw"].groupby("code"):
        s = industry_state(g, t, panels["ret"], config)
        if s is not None:
            out.append(s)
    vols = [s["vol3"] for s in out if s["vol3"] is not None]
    mdds = [s["mdd3"] for s in out if s["mdd3"] is not None]
    for s in out:
        sv = sum(v < s["vol3"] for v in vols) / len(vols) * 100 if s["vol3"] is not None and vols else None
        sm = sum(v < s["mdd3"] for v in mdds) / len(mdds) * 100 if s["mdd3"] is not None and mdds else None
        s["safety"] = (sv + sm) / 2 if sv is not None and sm is not None else None
        s["exclusion"] = exclusion_reason(s)
    return out


def erp_equity(panels: dict, t: pd.Timestamp, erp_floor: float = ERP_FLOOR, erp_cap: float = ERP_CAP):
    cs = panels["cs"]["000300"]
    sub = cs[cs["date"] <= t].dropna(subset=["pe"])
    if sub.empty:
        raise ValueError(f"{t.date()} 缺少沪深300 PE，无法计算 ERP")
    pe = float(pd.to_numeric(sub.iloc[-1]["pe"], errors="coerce"))
    tr = panels["treasury"]
    trs = tr[tr["date"] <= t].dropna(subset=["cn10y"])
    if trs.empty:
        raise ValueError(f"{t.date()} 缺少 10Y 国债收益率，无法计算 ERP")
    y10 = float(trs.iloc[-1]["cn10y"])
    erp = model.erp_value(pe, y10)
    equity = float(np.clip((erp - erp_floor) / (erp_cap - erp_floor), 0.0, 1.0))
    return erp, equity


def target_weights(
    panels: dict,
    t: pd.Timestamp,
    config: dict,
    gate=GATE,
    max_names=MAX_NAMES,
    single_cap=SINGLE_CAP,
    erp_floor=ERP_FLOOR,
    erp_cap=ERP_CAP,
    safety_pct=SAFETY_PCT,
    min_roe=MIN_ROE,
    industry_sleeve=INDUSTRY_SLEEVE,
    use_safety=True,
    use_exclusion=True,
):
    erp, equity = erp_equity(panels, t, erp_floor, erp_cap)

    states = states_at(panels, t, config)
    cand = []
    for s in states:
        if s["val_pct"] > gate:
            continue
        if use_safety:
            if s["safety"] is None or s["safety"] > safety_pct:
                continue
            if s["roe3"] is None or s["roe3"] < min_roe:
                continue
        if use_exclusion and s["exclusion"] is not None:
            continue
        cand.append(s)
    cand.sort(key=lambda s: (s["val_pct"], s["code"]))
    picks = cand[:max_names]

    industry_budget = industry_sleeve * equity
    w = {"defensive": 1.0 - equity, "cs:930955": (1.0 - industry_sleeve) * equity}
    if picks:
        each = min(industry_budget / len(picks), single_cap)
        for s in picks:
            w[s["ref"]] = each
        w["cs:930955"] += max(0.0, industry_budget - each * len(picks))
    else:
        w["cs:930955"] += industry_budget
    total = sum(w.values())
    w = {k: v / total for k, v in w.items() if v > 0}
    return w, {
        "erp": erp,
        "equity": equity,
        "picks": picks,
        "n": len(picks),
        "industry_weight": sum(v for k, v in w.items() if k.startswith("sw:")),
    }


def quarter_dates(panels: dict, start: str = START):
    return [d for d in panels["ret"].index if d >= pd.Timestamp(start) and d.month in (3, 6, 9, 12)]


def sleeve_contribution(logs: list[dict], panels: dict) -> dict:
    """按行业/红利/防御三块拆解算术收益贡献。"""
    ret = panels["ret"]
    qs = [pd.Timestamp(l["date"]) for l in logs]
    contrib = {"industry": 0.0, "dividend": 0.0, "defensive": 0.0}
    weights = {"industry": [], "dividend": [], "defensive": []}
    for i, log in enumerate(logs):
        t = qs[i]
        w = dict(log["weights"])
        nxt = qs[i + 1] if i + 1 < len(qs) else ret.index.max()
        for g, pred in (
            ("industry", lambda k: k.startswith("sw:")),
            ("dividend", lambda k: k == "cs:930955"),
            ("defensive", lambda k: k == "defensive"),
        ):
            weights[g].append(sum(v for k, v in w.items() if pred(k)))
        for m in [d for d in ret.index if d > t and d <= nxt]:
            for k, wk in w.items():
                g = "industry" if k.startswith("sw:") else ("dividend" if k == "cs:930955" else "defensive")
                contrib[g] += wk * float(ret.loc[m, k])
            r = sum(wk * float(ret.loc[m, k]) for k, wk in w.items() if k in ret.columns)
            den = 1 + r
            if den:
                w = {k: wk * (1 + float(ret.loc[m, k])) / den
                     for k, wk in w.items() if k in ret.columns}
    total = sum(contrib.values())
    return {
        "arithmetic_total": total,
        "items": [
            {"sleeve": g, "contribution": contrib[g],
             "share": contrib[g] / total if total else None,
             "avg_weight": float(np.mean(weights[g]))}
            for g in ("industry", "dividend", "defensive")
        ],
    }


def run_schedule(schedule: dict[pd.Timestamp, dict], panels: dict):
    ret = panels["ret"]
    qs = sorted(schedule)
    vals, idx, logs = [], [], []
    cur = {"defensive": 1.0}
    for qi, t in enumerate(qs):
        tgt = schedule[t]
        turnover = sum(abs(tgt.get(k, 0) - cur.get(k, 0)) for k in set(tgt) | set(cur))
        logs.append({"date": t, "weights": dict(tgt), "turnover": turnover})
        cur = dict(tgt)
        nxt = qs[qi + 1] if qi + 1 < len(qs) else ret.index.max()
        months = [d for d in ret.index if d > t and d <= nxt]
        for mi, m in enumerate(months):
            r = sum(w * float(ret.loc[m, k]) for k, w in cur.items() if k in ret.columns)
            r -= sum(w * _fee(k) / 12.0 for k, w in cur.items() if k in ret.columns)
            if mi == 0:
                r -= 0.001 * turnover
            vals.append(r)
            idx.append(m)
            den = 1 + r
            if den:
                cur = {
                    k: w * (1 + float(ret.loc[m, k])) / den
                    for k, w in cur.items() if k in ret.columns
                }
    return pd.Series(vals, index=pd.DatetimeIndex(idx)).sort_index(), logs


def _period_return(series: pd.Series, start, end):
    ms = [d for d in series.index if d > pd.Timestamp(start) and d <= pd.Timestamp(end)]
    return float(np.prod([1 + float(series.loc[d]) for d in ms]) - 1)


def qstats(series: pd.Series, bench: pd.Series, rows: list[dict], label: str) -> dict:
    qs = [_period_return(series, r["date"], r["end"]) for r in rows]
    qb = [_period_return(bench, r["date"], r["end"]) for r in rows]
    ex = np.array(qs) - np.array(qb)
    te = float(np.std(ex, ddof=1) * np.sqrt(4)) if len(ex) > 2 else None
    m = bt.metrics(series)
    total = float(np.prod(1 + series) - 1)
    btotal = float(np.prod(1 + bench) - 1)
    ys = (1 + series).groupby(series.index.year).prod() - 1
    yb = (1 + bench).groupby(bench.index.year).prod() - 1
    ywin = int(sum(1 for y in ys.index if y in yb.index and ys[y] > yb[y]))
    cum = 1.0
    qrows = []
    for r, a, b in zip(rows, qs, qb):
        cum *= (1 + a) / (1 + b)
        qrows.append({
            "date": r["date"], "end": r["end"],
            "strategy": float(a), "benchmark": float(b),
            "excess": float(a - b), "cum_excess": float(cum - 1),
        })
    return {
        "label": label,
        "total": total,
        "cagr": float(m["cagr"]),
        "vol": float(m["vol"]),
        "sharpe": float(m["sharpe"]),
        "mdd": float(m["max_drawdown"]),
        "calmar": float(m["calmar"]),
        "excess_total": float((1 + total) / (1 + btotal) - 1),
        "excess_cagr": float(m["cagr"] - bt.metrics(bench)["cagr"]),
        "win": int((ex > 0).sum()),
        "n": len(ex),
        "win_rate": float((ex > 0).mean()),
        "te": te,
        "ir": float(np.mean(ex) * 4 / te) if te and te > 0 else None,
        "year_win": ywin,
        "year_n": int(len(ys)),
        "yearly": {str(y): float(ys[y]) for y in ys.index},
        "quarters": qrows,
    }


def segment_stats(series: pd.Series, bench: pd.Series, a: str, b: str) -> dict:
    x = series[(series.index > pd.Timestamp(a)) & (series.index <= pd.Timestamp(b))]
    y = bench[(bench.index > pd.Timestamp(a)) & (bench.index <= pd.Timestamp(b))]
    mx, my = bt.metrics(x), bt.metrics(y)
    return {
        "start": a, "end": b, "months": int(len(x)),
        "total": float(mx["total_return"]), "cagr": float(mx["cagr"]),
        "vol": float(mx["vol"]), "sharpe": float(mx["sharpe"]),
        "mdd": float(mx["max_drawdown"]), "calmar": float(mx["calmar"]),
        "bench_cagr": float(my["cagr"]), "bench_mdd": float(my["max_drawdown"]),
        "excess_cagr": float(mx["cagr"] - my["cagr"]),
    }


def rolling_mdd(series: pd.Series, window: int):
    worst, when = 0.0, None
    for i in range(window, len(series) + 1):
        x = series.iloc[i - window:i]
        cum = (1 + x).cumprod()
        dd = cum / cum.cummax() - 1
        v = float(-dd.min())
        if v > worst:
            worst, when = v, (x.index[0], x.index[-1])
    return {"window": window, "worst": worst, "from": str(when[0].date()) if when else None,
            "to": str(when[1].date()) if when else None}


def drawdown_info(series: pd.Series):
    cum = (1 + series).cumprod()
    peak = cum.cummax()
    dd = cum / peak - 1
    trough = dd.idxmin()
    peak_date = cum.loc[:trough].idxmax()
    recovery = cum[(cum.index > trough) & (cum >= cum.loc[peak_date])]
    return {
        "peak": str(peak_date.date()),
        "trough": str(trough.date()),
        "mdd": float(dd.min()),
        "recovery": str(recovery.index[0].date()) if len(recovery) else None,
    }


def run_all(panels: dict, config: dict):
    p = research_params(config)
    ret = panels["ret"]
    qs = quarter_dates(panels, p["start"])
    base_kwargs = {
        "gate": p["gate"],
        "max_names": p["max_names"],
        "single_cap": p["single_cap"],
        "erp_floor": p["erp_floor"],
        "erp_cap": p["erp_cap"],
        "safety_pct": p["safety_pct"],
        "min_roe": p["min_roe"],
        "industry_sleeve": p["industry_sleeve"],
    }
    rows = []
    for i, t in enumerate(qs):
        nxt = qs[i + 1] if i + 1 < len(qs) else ret.index.max()
        rows.append({"date": t.strftime("%Y-%m-%d"), "end": nxt.strftime("%Y-%m-%d")})

    # 主策略
    schedule, meta = {}, {}
    for t in qs:
        w, info = target_weights(panels, t, config, **base_kwargs)
        schedule[t] = w
        meta[t] = info
    series, logs = run_schedule(schedule, panels)
    bench = bt.run_static({"cs:000300": 0.6, "defensive": 0.4}, panels, start=p["start"]).sort_index()
    main = qstats(series, bench, rows, "行业主题 ETF + ERP")
    main["avg_equity"] = float(np.mean([m["equity"] for m in meta.values()]))
    main["avg_industries"] = float(np.mean([m["n"] for m in meta.values()]))
    main["avg_industry_weight"] = float(np.mean([m["industry_weight"] for m in meta.values()]))
    main["turnover"] = float(np.mean([l["turnover"] for l in logs]))
    main["sleeves"] = sleeve_contribution(logs, panels)

    # 同平均仓位静态：全行业等权，行业数随数据可用性扩展
    e_avg = main["avg_equity"]
    static_sched = {}
    for t in qs:
        codes = [c for c in panels["sw_close"].columns
                 if panels["sw_close"][c].loc[:t].notna().sum() >= 36]
        w = {"defensive": 1 - e_avg, "cs:930955": 0.2 * e_avg}
        for c in codes:
            w[f"sw:{c}"] = 0.8 * e_avg / len(codes)
        static_sched[t] = w
    static_series, _ = run_schedule(static_sched, panels)
    static = qstats(static_series, bench, rows, "同平均仓位静态（全行业等权）")
    static["avg_equity"] = e_avg
    static["avg_industries"] = float(np.mean([len(static_sched[t]) - 2 for t in qs]))

    # 分段
    data_end = str(ret.index.max().date())
    segments = [
        segment_stats(series, bench, p["start"], "2018-12-31"),
        segment_stats(series, bench, "2018-12-31", data_end),
        segment_stats(series, bench, p["start"], "2015-12-31"),
        segment_stats(series, bench, "2015-12-31", "2020-12-31"),
        segment_stats(series, bench, "2020-12-31", data_end),
    ]
    for seg in segments:
        seg["static_cagr"] = segment_stats(static_series, bench, seg["start"], seg["end"])["cagr"]
        seg["static_mdd"] = segment_stats(static_series, bench, seg["start"], seg["end"])["mdd"]

    # 滚动回撤
    rolling = [rolling_mdd(series, w) for w in (12, 24, 36, 60)]

    # 敏感性（均为同一规则，仅改一个参数）
    sens = {}
    variants = {
        "gate25": dict(gate=25),
        "gate35": dict(gate=35),
        "names6": dict(max_names=6),
        "names10": dict(max_names=10),
        "erp0_6": dict(erp_floor=0.0, erp_cap=6.0),
        "erp2_8": dict(erp_floor=2.0, erp_cap=8.0),
        "no_safety": dict(use_safety=False),
        "no_exclusion": dict(use_exclusion=False),
    }
    for tag, kw in variants.items():
        sch = {}
        merged = {**base_kwargs, **kw}
        for t in qs:
            w, _ = target_weights(panels, t, config, **merged)
            sch[t] = w
        s, _ = run_schedule(sch, panels)
        m = bt.metrics(s)
        sens[tag] = {"cagr": float(m["cagr"]), "mdd": float(m["max_drawdown"]),
                     "sharpe": float(m["sharpe"]), "calmar": float(m["calmar"])}

    # 持仓统计
    freq = Counter()
    for t in qs:
        for s in meta[t]["picks"]:
            freq[s["name"]] += 1
    latest = meta[qs[-1]]
    dd = drawdown_info(series)
    # 回撤峰谷期间的持仓
    dd_start = pd.Timestamp(dd["peak"])
    dd_end = pd.Timestamp(dd["trough"])
    dd_holdings = [
        {"date": t.strftime("%Y-%m-%d"), "equity": round(meta[t]["equity"], 3),
         "picks": [p["name"] for p in meta[t]["picks"]]}
        for t in qs if dd_start <= t <= dd_end
    ]

    return {
        "schema_version": model.SCHEMA_VERSION,
        "config_version": str(config.get("meta", {}).get("version", "unknown")),
        "data_as_of": data_end,
        "meta": {
            "start": rows[0]["date"], "end": rows[-1]["end"],
            "months": int(len(series)), "quarters": len(rows),
            **p,
        },
        "main": main,
        "static": static,
        "benchmark": {
            **{k: float(v) for k, v in bt.metrics(bench).items()},
            "yearly": {str(y): float(v) for y, v in ((1 + bench).groupby(bench.index.year).prod() - 1).items()},
        },
        "segments": segments,
        "rolling_mdd": rolling,
        "drawdown": dd,
        "drawdown_holdings": dd_holdings,
        "sensitivity": sens,
        "holdings": [
            {"date": t.strftime("%Y-%m-%d"), "equity": round(meta[t]["equity"], 4),
             "n": meta[t]["n"],
             "industry_weight": round(meta[t]["industry_weight"], 4),
             "picks": [{"name": p["name"], "val_pct": round(p["val_pct"], 1),
                        "safety": round(p["safety"], 1) if p["safety"] is not None else None,
                        "weight": round(schedule[t].get(p["ref"], 0.0), 4)}
                       for p in meta[t]["picks"]]}
            for t in qs
        ],
        "freq": freq.most_common(15),
        "latest": {"date": qs[-1].strftime("%Y-%m-%d"), "erp": latest["erp"],
                   "equity": latest["equity"], "picks": [p["name"] for p in latest["picks"]]},
    }


def main():
    config = load_config()
    panels = bt.build_panels(sw_file=FILLED_SW)
    out = run_all(panels, config)
    path = DATA / "theme_erp_results.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    m = out["main"]
    print(f"written {path}")
    print(f"total={m['total']*100:.2f}% cagr={m['cagr']*100:.2f}% vol={m['vol']*100:.2f}% "
          f"sharpe={m['sharpe']:.2f} mdd={m['mdd']*100:.2f}% calmar={m['calmar']:.2f} "
          f"ex={m['excess_cagr']*100:.2f}pp win={m['win']}/{m['n']} "
          f"avgE={m['avg_equity']*100:.1f}% avgn={m['avg_industries']:.1f}")
    print("static", f"cagr={out['static']['cagr']*100:.2f}% mdd={out['static']['mdd']*100:.2f}%")
    print("bench", f"cagr={out['benchmark']['cagr']*100:.2f}% mdd={out['benchmark']['max_drawdown']*100:.2f}%")


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    main()
