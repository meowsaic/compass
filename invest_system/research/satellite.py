# -*- coding: utf-8 -*-
"""核心+卫星规则：可回测版本。

规则（第一性原理：核心只负责安全与成本，卫星只在便宜且不是结构性衰退时承担行业风险）：
1. 总权益仍由 ERP 决定，海外固定 5%，防御为剩余；核心内部宽基/红利比例固定，不做估值轮动。
2. 卫星行业合计不超过 10%，单只不超过 5%；最多持有 2 个行业，各 5%。
3. 卫星入选先用估值分位做门槛（PE 分位，周期行业用 PB 分位，≤35%）。
4. 盈利持续下修或结构性衰退只做“排除”，不做加分：
   - 持续下修：12 个月盈利代理降幅 >10% 且 24 个月降幅 >5%；
   - 结构性衰退：36 个月盈利代理降幅 >10%，或 ROE 代理 <4% 且 36 个月盈利为负。
5. 盈利代理 = 收盘指数 / PE；ROE 代理 = PB / PE。全部使用调仓日及之前的数据，无未来函数。

运行：python -X utf8 invest_system/satellite_rules.py
输出：invest_system/data/satellite_rules_results.json
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))

from engine import backtest as bt  # noqa: E402
import model  # noqa: E402
from research import common as rc  # noqa: E402
from core.config import load_config  # noqa: E402
from core.format import band_lookup  # noqa: E402
from core.paths import DATA  # noqa: E402
from core.io import now_str  # noqa: E402

# 使用已补齐的申万月度数据；原 sw_monthly.csv 保留不动
FILLED_SW = DATA / "sw_monthly_filled.csv"

SAT_TOTAL = 0.10
SAT_SINGLE = 0.05
GATE_PCT = 35.0
OVERSEAS = 0.05
BROAD_BASE = 11.0
DIVIDEND_BASE = 26.0
START = "2011-03-31"

NAME_BUCKET = {
    "cs:000300": "宽基核心",
    "cs:930955": "红利低波核心",
    "sw:801050": "资源卫星",
    "sw:801150": "价值卫星",
    "sw:801120": "价值卫星",
    "overseas": "海外",
    "defensive": "短债/货币",
}
def research_params(config: dict) -> dict:
    p = dict((config.get("research") or {}).get("satellite") or {})
    return {
        "start": str(p.get("start", START)),
        "sat_total": float(p.get("sat_total", SAT_TOTAL)),
        "sat_single": float(p.get("sat_single", SAT_SINGLE)),
        "gate_pct": float(p.get("gate_pct", GATE_PCT)),
        "overseas": float(p.get("overseas", OVERSEAS)),
        "broad_base": float(p.get("broad_base", BROAD_BASE)),
        "dividend_base": float(p.get("dividend_base", DIVIDEND_BASE)),
    }
def select(panels: dict, t: pd.Timestamp, config: dict, mode: str, gate_pct: float = GATE_PCT) -> tuple[list[dict], list[dict]]:
    states = rc.all_states(panels, t, config)
    if mode == "valuation":
        cand = list(states)
    elif mode == "gate":
        cand = [s for s in states if s["val_pct"] <= gate_pct]
    elif mode == "gate_ex":
        cand = [
            s for s in states
            if s["val_pct"] <= gate_pct and rc.exclusion_reason(s) is None
        ]
    else:
        raise ValueError(f"未知规则：{mode}")
    # 排序只用估值分位和代码，盈利信息不参与加分，只参与排除
    cand.sort(key=lambda s: (s["val_pct"], s["code"]))
    return cand[:2], states
def target_weights(
    panels: dict,
    config: dict,
    t: pd.Timestamp,
    mode: str,
    sat_total: float = SAT_TOTAL,
    sat_single: float = SAT_SINGLE,
    gate_pct: float = GATE_PCT,
    overseas: float = OVERSEAS,
    broad_base: float = BROAD_BASE,
    dividend_base: float = DIVIDEND_BASE,
):
    erp = rc.erp_at(panels, t)
    equity = float(band_lookup(erp, config["rules"]["erp_bands"])[1])
    equity = min(equity, float(config["rules"].get("max_equity", 0.70)))

    picks, states = select(panels, t, config, mode, gate_pct)
    if equity <= 0:
        return {"defensive": 1.0}, {
            "erp": erp,
            "equity": 0.0,
            "sat_budget": 0.0,
            "sat_used": 0.0,
            "unused": 0.0,
            "picks": [],
            "states": states,
        }
    sat_budget = min(sat_total, max(0.0, equity - overseas))
    used = len(picks) * sat_single
    core_budget = max(0.0, equity - overseas - sat_budget)
    max_div = float(config["rules"].get("max_dividend", 0.30))
    dividend = min(core_budget * dividend_base / (broad_base + dividend_base), max_div)
    broad = max(0.0, core_budget - dividend)

    w = {
        "cs:000300": broad,
        "cs:930955": dividend,
        "overseas": overseas,
        "defensive": 1.0 - equity + (sat_budget - used),
    }
    for s in picks:
        w[s["ref"]] = sat_single
    total = sum(w.values())
    w = {k: v / total for k, v in w.items() if v > 0}
    info = {
        "erp": erp,
        "equity": equity,
        "sat_budget": sat_budget,
        "sat_used": used,
        "unused": sat_budget - used,
        "picks": picks,
        "states": states,
    }
    return w, info
def run_rule_arm(panels: dict, config: dict, mode: str, label: str, bench, rows):
    p = research_params(config)
    qs = rc.quarter_dates(panels, p["start"])
    params = {k: p[k] for k in ("sat_total", "sat_single", "gate_pct", "overseas", "broad_base", "dividend_base")}
    schedule, meta = {}, {}
    for t in qs:
        w, info = target_weights(panels, config, t, mode, **params)
        schedule[t] = w
        meta[t] = info
    series, logs, turnover = rc.run_schedule(schedule, panels, bt.fee_rate)
    st = rc.qstats(series, bench, rows, label)
    st["avg_sat"] = float(
        np.mean([sum(v for k, v in w.items() if k.startswith("sw:")) for w in schedule.values()])
    )
    st["avg_equity"] = float(np.mean([m["equity"] for m in meta.values()]))
    st["turnover"] = float(np.mean([x[1] for x in turnover])) if turnover else 0.0
    st["holdings"] = [
        {
            "date": t.strftime("%Y-%m-%d"),
            "equity": meta[t]["equity"],
            "sat_used": meta[t]["sat_used"],
            "unused": meta[t]["unused"],
            "picks": [
                {
                    "name": p["name"],
                    "ref": p["ref"],
                    "val_pct": p["val_pct"],
                    "e12": p["e12"],
                    "e24": p["e24"],
                    "e36": p["e36"],
                }
                for p in meta[t]["picks"]
            ],
        }
        for t in qs
    ]
    return st, series, logs


def contribution_analysis(panels: dict, config: dict):
    """现有策略的卫星桶贡献拆解 + 反事实。"""
    cur_cfg = bt.overlay_config(config, "static_weights")
    series, logs, _ = bt.run_weights(
        cur_cfg, panels, start=research_params(config)["start"], fee=True, cache={}, wcache={}, tag="current"
    )
    series = series.sort_index()
    ret = panels["ret"]
    qs = [pd.Timestamp(l["date"]) for l in logs]
    contrib: dict[str, float] = {}
    by_year: dict[int, dict[str, float]] = {}
    for i, log in enumerate(logs):
        t = qs[i]
        w = dict(log["weights"])
        nxt = qs[i + 1] if i + 1 < len(qs) else ret.index.max() + pd.offsets.MonthEnd(1)
        for m in [d for d in ret.index if d > t and d <= nxt]:
            for k, wk in w.items():
                if k in ret.columns:
                    v = wk * float(ret.loc[m, k])
                    contrib[k] = contrib.get(k, 0.0) + v
                    by_year.setdefault(m.year, {}).setdefault(k, 0.0)
                    by_year[m.year][k] += v
            r = sum(wk * float(ret.loc[m, k]) for k, wk in w.items() if k in ret.columns)
            den = 1 + r
            if den:
                w = {
                    k: wk * (1 + float(ret.loc[m, k])) / den
                    for k, wk in w.items() if k in ret.columns
                }

    def _to_def(weights: dict) -> dict:
        sat = sum(v for k, v in weights.items() if k.startswith("sw:"))
        w = {k: v for k, v in weights.items() if not k.startswith("sw:")}
        w["defensive"] = w.get("defensive", 0.0) + sat
        return {k: v for k, v in w.items() if v > 0}

    def _to_core(weights: dict) -> dict:
        sat = sum(v for k, v in weights.items() if k.startswith("sw:"))
        w = {k: v for k, v in weights.items() if not k.startswith("sw:")}
        d0 = w.get("cs:930955", 0.0)
        add_div = min(sat, max(0.0, float(config["rules"].get("max_dividend", 0.30)) - d0))
        w["cs:930955"] = d0 + add_div
        w["cs:000300"] = w.get("cs:000300", 0.0) + sat - add_div
        return {k: v for k, v in w.items() if v > 0}

    base_schedule = {pd.Timestamp(l["date"]): l["weights"] for l in logs}
    counter = {}
    for tag, fn in (("to_defensive", _to_def), ("to_core", _to_core)):
        sched = {t: fn(dict(w)) for t, w in base_schedule.items()}
        s, _, _ = rc.run_schedule(sched, panels, bt.fee_rate)
        m = bt.metrics(s)
        counter[tag] = {k: float(v) for k, v in m.items()}

    items = [
        {
            "key": k,
            "bucket": NAME_BUCKET.get(k, k),
            "contribution": float(v),
            "share": float(v / sum(contrib.values())) if sum(contrib.values()) else None,
        }
        for k, v in sorted(contrib.items(), key=lambda x: -x[1])
    ]
    annual = [
        {"year": int(y), **{k: float(v) for k, v in by_year[y].items()}}
        for y in sorted(by_year)
    ]
    return {
        "total_arithmetic": float(sum(contrib.values())),
        "items": items,
        "annual": annual,
        "counterfactual": counter,
        "current_metrics": {k: float(v) for k, v in bt.metrics(series).items()},
    }


def main() -> None:
    config = load_config()
    p = research_params(config)
    panels = bt.build_panels(sw_file=FILLED_SW)
    ret = panels["ret"]
    qs = rc.quarter_dates(panels, p["start"])
    rows = []
    for i, t in enumerate(qs):
        nxt = qs[i + 1] if i + 1 < len(qs) else ret.index.max()
        rows.append({"date": t.strftime("%Y-%m-%d"), "end": nxt.strftime("%Y-%m-%d")})

    bench_series = bt.run_static({"cs:000300": 0.60, "defensive": 0.40}, panels, start=p["start"]).sort_index()
    bench = {k: float(v) for k, v in bt.metrics(bench_series).items()}

    arms = {}
    series_map = {}
    for mode, label in (
        ("valuation", "纯估值分位（现状做法）"),
        ("gate", "估值门槛（≤35%分位）"),
        ("gate_ex", "门槛+盈利排除（新规则）"),
    ):
        st, s, _ = run_rule_arm(panels, config, mode, label, bench_series, rows)
        arms[mode] = st
        series_map[mode] = s

    cur_cfg = bt.overlay_config(config, "static_weights")
    cur_s, cur_logs, _ = bt.run_weights(
        cur_cfg, panels, start=p["start"], fee=True, cache={}, wcache={}, tag="current"
    )
    cur_s = cur_s.sort_index()
    current = rc.qstats(cur_s, bench_series, rows, "现有 ERP 动态策略")
    current["avg_sat"] = float(
        np.mean([
            sum(v for k, v in log["weights"].items() if k.startswith("sw:"))
            for log in cur_logs
        ])
    )
    current["avg_equity"] = float(
        np.mean([
            sum(v for k, v in log["weights"].items() if not k.startswith("defensive"))
            for log in cur_logs
        ])
    )

    # 排除统计：哪些行业最常被排除
    excluded, reasons = Counter(), Counter()
    gate_counts, after_counts = [], []
    for t in qs:
        states = rc.all_states(panels, t, config)
        gate = [s for s in states if s["val_pct"] <= p["gate_pct"]]
        after = [s for s in gate if rc.exclusion_reason(s) is None]
        gate_counts.append(len(gate))
        after_counts.append(len(after))
        for s in gate:
            r = rc.exclusion_reason(s)
            if r:
                excluded[s["name"]] += 1
                for one in r.split("；"):
                    reasons[one] += 1
    exclusion = {
        "top_excluded": excluded.most_common(15),
        "reasons": [{"reason": k, "count": int(v)} for k, v in reasons.most_common()],
        "avg_industries": float(np.mean([len(rc.all_states(panels, t, config)) for t in qs])),
        "avg_gate": float(np.mean(gate_counts)),
        "avg_after_exclusion": float(np.mean(after_counts)),
    }

    contrib = contribution_analysis(panels, config)

    out = {
        "schema_version": model.SCHEMA_VERSION,
        "config_version": str(config.get("meta", {}).get("version", "unknown")),
        "generated_at": now_str(),
        "data_as_of": str(ret.index.max().date()),
        "meta": {
            "start": rows[0]["date"],
            "end": rows[-1]["end"],
            "months": int(len(cur_s)),
            "quarters": len(rows),
            "sat_total_cap": p["sat_total"],
            "sat_single_cap": p["sat_single"],
            "gate_pct": p["gate_pct"],
            "overseas": p["overseas"],
            "core_rule": "ERP 定总权益；宽基/红利固定比例（红利≤30%）；防御为剩余",
        },
        "arms": arms,
        "current": current,
        "benchmark": bench,
        "exclusion": exclusion,
        "contribution": contrib,
    }
    out_path = DATA / "satellite_rules_results.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"written {out_path}")

    for key in ("valuation", "gate", "gate_ex"):
        a = arms[key]
        print(
            f"{key:10s} total={a['total']*100:7.2f}% cagr={a['cagr']*100:5.2f}% "
            f"vol={a['vol']*100:5.2f}% sharpe={a['sharpe']:.2f} mdd={a['mdd']*100:6.2f}% "
            f"calmar={a['calmar']:.2f} ex={a['excess_total']*100:6.2f}/{a['excess_cagr']*100:4.2f} "
            f"win={a['win']}/{a['n']} ir={a['ir']:.2f} sat={a['avg_sat']*100:.2f}% "
            f"turn={a['turnover']*100:.1f}%"
        )
    print(
        f"{'current':10s} total={current['total']*100:7.2f}% cagr={current['cagr']*100:5.2f}% "
        f"vol={current['vol']*100:5.2f}% sharpe={current['sharpe']:.2f} mdd={current['mdd']*100:6.2f}% "
        f"calmar={current['calmar']:.2f} ex={current['excess_total']*100:6.2f}/{current['excess_cagr']*100:4.2f} "
        f"win={current['win']}/{current['n']} ir={current['ir']:.2f}"
    )
    print("contribution", [(i["bucket"], round(i["contribution"] * 100, 2)) for i in contrib["items"]])
    print("counterfactual", {k: round(v["cagr"] * 100, 2) for k, v in contrib["counterfactual"].items()})


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    main()
