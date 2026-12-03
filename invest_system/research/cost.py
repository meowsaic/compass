# -*- coding: utf-8 -*-
"""成本对照回测：静态 80/20、静态+ERP、行业轮动+ERP。

统一口径：
- 区间 2011-03-31 ~ 2026-11-30，季度调仓，同一 60/40 基准。
- 收益为指数总收益（含股息）， gross 不计任何费用；net 计年费率 + 单边交易成本。
- 成本假设见报告；交易成本按“单边成本 × 换手（买卖合计）”扣除。

运行：python -X utf8 invest_system/cost_comparison.py
输出：invest_system/data/cost_comparison_results.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))

from engine import backtest as bt  # noqa: E402
from research import common as rc  # noqa: E402
from research import theme_erp as ts  # noqa: E402
from core.paths import DATA  # noqa: E402

START = "2011-03-31"

# 现实假设（年费率 / 单边成本）
ANNUAL_FEE = {
    "cs:000300": 0.0020,   # 沪深300 ETF：管理+托管约 0.20%
    "cs:930955": 0.0050,   # 红利低波 ETF：约 0.50%
    "sw:": 0.0060,         # 行业 ETF/联接：约 0.60%
    "defensive": 0.0020,   # 债券/货币：约 0.20%
}
ONE_WAY = {
    "cs:000300": 0.0008,   # 佣金 0.03% + 冲击 0.05%
    "cs:930955": 0.0008,
    "sw:": 0.0018,         # 佣金 0.03% + 冲击 0.10% + 申赎/转换 0.05%
    "defensive": 0.0003,
}


def fee_of(key: str) -> float:
    if key.startswith("sw:"):
        return ANNUAL_FEE["sw:"]
    return ANNUAL_FEE.get(key, 0.005)


def one_way_of(key: str, industry_one_way: float = 0.0018) -> float:
    if key.startswith("sw:"):
        return industry_one_way
    return ONE_WAY.get(key, 0.001)


def run_net(schedule, panels, *, with_fee: bool, with_trade: bool,
            industry_one_way: float = 0.0018):
    """单边成本按资产类别分别乘该资产的换手；turnover 是买卖合计。"""
    ret = panels["ret"]
    qs = sorted(schedule)
    vals, idx, turnovers = [], [], []
    cur = {"defensive": 1.0}
    for qi, t in enumerate(qs):
        tgt = schedule[t]
        old = cur
        turnover = sum(abs(tgt.get(k, 0) - old.get(k, 0)) for k in set(tgt) | set(old))
        trade_cost = sum(
            one_way_of(k, industry_one_way) * abs(tgt.get(k, 0) - old.get(k, 0))
            for k in set(tgt) | set(old)
        )
        turnovers.append(turnover)
        cur = dict(tgt)
        nxt = qs[qi + 1] if qi + 1 < len(qs) else ret.index.max()
        for mi, m in enumerate([d for d in ret.index if d > t and d <= nxt]):
            r = sum(w * float(ret.loc[m, k]) for k, w in cur.items() if k in ret.columns)
            if with_fee:
                r -= sum(w * fee_of(k) / 12.0 for k, w in cur.items() if k in ret.columns)
            if with_trade and mi == 0:
                r -= trade_cost
            vals.append(r)
            idx.append(m)
            den = 1 + r
            if den:
                cur = {k: w * (1 + float(ret.loc[m, k])) / den
                       for k, w in cur.items() if k in ret.columns}
    return pd.Series(vals, index=pd.DatetimeIndex(idx)).sort_index(), float(np.mean(turnovers))


def metrics(series, bench, rows):
    m = bt.metrics(series)
    qs = []
    qb = []
    for r in rows:
        ms = [d for d in series.index if d > pd.Timestamp(r["date"]) and d <= pd.Timestamp(r["end"])]
        mb = [d for d in bench.index if d > pd.Timestamp(r["date"]) and d <= pd.Timestamp(r["end"])]
        qs.append(float(np.prod([1 + series.loc[d] for d in ms]) - 1))
        qb.append(float(np.prod([1 + bench.loc[d] for d in mb]) - 1))
    ex = np.array(qs) - np.array(qb)
    te = float(np.std(ex, ddof=1) * np.sqrt(4))
    ys = (1 + series).groupby(series.index.year).prod() - 1
    yb = (1 + bench).groupby(bench.index.year).prod() - 1
    return {
        "total": float(m["total_return"]), "cagr": float(m["cagr"]),
        "vol": float(m["vol"]), "sharpe": float(m["sharpe"]),
        "mdd": float(m["max_drawdown"]), "calmar": float(m["calmar"]),
        "excess_total": float((1 + m["total_return"]) / (1 + np.prod(1 + bench) - 1) - 1),
        "excess_cagr": float(m["cagr"] - bt.metrics(bench)["cagr"]),
        "win": int((ex > 0).sum()), "n": len(ex),
        "win_rate": float((ex > 0).mean()),
        "ir": float(np.mean(ex) * 4 / te) if te > 0 else None,
        "yearly": {str(y): float(ys[y]) for y in ys.index},
        "year_excess": {str(y): float(ys[y] - yb.get(y, 0.0)) for y in ys.index},
        "year_win": int(sum(1 for y in ys.index if y in yb.index and ys[y] > yb[y])),
        "year_n": int(len(ys)),
    }


def main():
    config = bt.load_config()
    p = ts.research_params(config)
    theme_params = {k: v for k, v in p.items() if k != "start"}
    panels = bt.build_panels()
    qs = rc.quarter_dates(panels, p["start"])
    ret = panels["ret"]
    rows = []
    for i, t in enumerate(qs):
        nxt = qs[i + 1] if i + 1 < len(qs) else ret.index.max()
        rows.append({"date": t.strftime("%Y-%m-%d"), "end": nxt.strftime("%Y-%m-%d")})

    # 三个组合的季度目标权重
    static_sched, erp_sched, ind_sched = {}, {}, {}
    for t in qs:
        static_sched[t] = {"cs:000300": 0.80, "cs:930955": 0.20}
        erp, equity = ts.erp_equity(panels, t, p["erp_floor"], p["erp_cap"])
        erp_sched[t] = {"cs:000300": 0.80 * equity, "cs:930955": 0.20 * equity,
                        "defensive": 1 - equity}
        w, _ = ts.target_weights(panels, t, config, **theme_params)
        ind_sched[t] = w

    # 基准：60/40，同成本口径
    bench_sched = {t: {"cs:000300": 0.60, "defensive": 0.40} for t in qs}

    def pair(sched):
        gross, _ = run_net(sched, panels, with_fee=False, with_trade=False)
        fees, _ = run_net(sched, panels, with_fee=True, with_trade=False)
        net, to = run_net(sched, panels, with_fee=True, with_trade=True)
        return gross, fees, net, to

    bg, bf, bn, bto = pair(bench_sched)
    bench_net = metrics(bn, bn, rows)
    bench_gross = metrics(bg, bg, rows)

    arms = {}
    for tag, sched in (("static", static_sched), ("erp", erp_sched), ("industry", ind_sched)):
        g, f, n, to = pair(sched)
        nm = metrics(n, bn, rows)
        gm = metrics(g, bg, rows)
        fm = metrics(f, bf, rows)
        nm["turnover_q"] = to
        nm["turnover_annual"] = to * 4
        nm["gross"] = {k: gm[k] for k in ("total", "cagr", "vol", "sharpe", "mdd", "calmar")}
        nm["fees_only_cagr"] = fm["cagr"]
        nm["fee_drag"] = gm["cagr"] - fm["cagr"]
        nm["trade_drag"] = fm["cagr"] - nm["cagr"]
        nm["total_drag"] = gm["cagr"] - nm["cagr"]
        nm["net"] = {k: nm[k] for k in ("total", "cagr", "vol", "sharpe", "mdd", "calmar")}
        arms[tag] = nm

    # 行业成本敏感性
    sens = {}
    for one in (0.0010, 0.0018, 0.0025, 0.0035):
        n, _ = run_net(ind_sched, panels, with_fee=True, with_trade=True,
                       industry_one_way=one)
        m = bt.metrics(n)
        sens[f"{one*100:.2f}%"] = {"cagr": float(m["cagr"]), "mdd": float(m["max_drawdown"]),
                                   "calmar": float(m["calmar"]), "sharpe": float(m["sharpe"])}

    # 行业 - ERP 的年度增量
    ind_vs_erp = {y: arms["industry"]["yearly"].get(y, 0) - arms["erp"]["yearly"].get(y, 0)
                  for y in arms["industry"]["yearly"]}
    out = {
        "schema_version": 2,
        "config_version": str(bt.load_config().get("meta", {}).get("version", "unknown")),
        "generated_at": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"),
        "data_as_of": str(bn.index.max().date()),
        "meta": {
            "start": rows[0]["date"], "end": rows[-1]["end"], "quarters": len(rows),
            "months": int(len(bn)),
            "annual_fee": {"cs:000300": 0.0020, "cs:930955": 0.0050, "sw": 0.0060, "defensive": 0.0020},
            "one_way": {"cs:000300": 0.0008, "cs:930955": 0.0008, "sw": 0.0018, "defensive": 0.0003},
            "tax": "ETF 免印花税；个人 ETF/基金资本利得免税；股息税与跟踪误差已含在指数总收益/费率中，不重复扣。",
        },
        "benchmark": {"net": bench_net, "gross": bench_gross},
        "arms": arms,
        "industry_vs_erp": ind_vs_erp,
        "sensitivity": sens,
    }
    path = DATA / "cost_comparison_results.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"written {path}")
    for tag in ("static", "erp", "industry"):
        a = arms[tag]
        print(f"{tag:9s} gross={a['gross']['cagr']*100:5.2f}% net={a['net']['cagr']*100:5.2f}% "
              f"mdd={a['net']['mdd']*100:6.2f}% calmar={a['net']['calmar']:.2f} "
              f"turn={a['turnover_q']*100:5.1f}%/q drag={a['total_drag']*100:4.2f}pp "
              f"(fee {a['fee_drag']*100:.2f} + trade {a['trade_drag']*100:.2f})")
    print("bench net", f"{bench_net['cagr']*100:.2f}%", f"{bench_net['mdd']*100:.2f}%")
    print("industry vs erp", {k: round(v * 100, 2) for k, v in ind_vs_erp.items()})


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    main()
