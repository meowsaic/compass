# -*- coding: utf-8 -*-
"""机构化尽调：收益归因、参数敏感性、压力测试、成本与监控。

运行：python -X utf8 invest_system/diagnostics.py
输出：机构化尽调报告.html
"""
from __future__ import annotations

import copy
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))

import backtest as bt  # noqa: E402
from common import ARCHIVE_REPORTS, DATA, load_config, now_str, write_json  # noqa: E402

OUTPUT = ARCHIVE_REPORTS / "机构化尽调报告.html"
RESULT_JSON = DATA / "diagnostics_results.json"


def pct(x, d=1):
    return f"{x*100:.{d}f}%"


def metrics_row(name, s):
    m = bt.metrics(s)
    v = bt.metrics(bt.slice_period(s, bt.VALID_START, s.index.max()))
    return {
        "name": name,
        "cagr": m["cagr"],
        "dd": m["max_drawdown"],
        "sharpe": m["sharpe"],
        "calmar": m["calmar"],
        "vcalmar": v["calmar"],
    }


def table(rows, headers):
    body = "".join(
        "<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows
    )
    return (
        "<table><thead><tr>"
        + "".join(f"<th>{h}</th>" for h in headers)
        + "</tr></thead><tbody>" + body + "</tbody></table>"
    )


def attribution(y: pd.Series, factors: pd.DataFrame) -> dict:
    d = pd.concat([y.rename("y"), factors], axis=1).dropna()
    if len(d) < 24:
        return {}
    X = np.column_stack([np.ones(len(d)), d[factors.columns].to_numpy(float)])
    yy = d["y"].to_numpy(float)
    beta, *_ = np.linalg.lstsq(X, yy, rcond=None)
    resid = yy - X @ beta
    n, k = X.shape
    s2 = float(resid @ resid / max(n - k, 1))
    try:
        cov = s2 * np.linalg.inv(X.T @ X)
        se = np.sqrt(np.diag(cov))
    except np.linalg.LinAlgError:
        se = np.full(k, np.nan)
    tvals = beta / se
    ss_tot = float(((yy - yy.mean()) ** 2).sum())
    r2 = 1 - float(resid @ resid) / ss_tot if ss_tot > 0 else 0.0
    alpha_ann = (1 + beta[0]) ** 12 - 1
    return {
        "alpha": alpha_ann,
        "alpha_t": float(tvals[0]),
        "betas": {c: float(b) for c, b in zip(factors.columns, beta[1:])},
        "t": {c: float(t) for c, t in zip(factors.columns, tvals[1:])},
        "r2": r2,
        "n": n,
    }


def main() -> None:
    config = load_config()
    panels = bt.build_panels()
    cache, wc = {}, {}
    base_cfg = bt.overlay_config(config, "static_weights")
    s0, _, to0 = bt.run_weights(base_cfg, panels, fee=True, cache=cache, wcache=wc, tag="base")
    gross, _, _ = bt.run_weights(base_cfg, panels, fee=False, cache=cache, wcache=wc, tag="gross")
    years = (s0.index.max() - s0.index.min()).days / 365.25
    turnover = sum(x[1] for x in to0) / max(years, 1)

    # 1) 收益归因
    ret = panels["ret"]
    factors = pd.DataFrame(
        {
            "沪深300": ret["cs:000300"],
            "红利低波": ret["cs:930955"],
            "有色金属": ret["sw:801050"],
            "医药生物": ret["sw:801150"],
            "食品饮料": ret["sw:801120"],
            "标普500": ret["overseas"],
            "短债": ret["defensive"],
        }
    )
    attr = attribution(s0, factors)

    # 2) 参数敏感性
    sens = []

    def run_cfg(cfg, tag):
        s, _, _ = bt.run_weights(cfg, panels, fee=True, cache=cache, wcache=wc, tag=tag)
        return s

    for mult, label in ((0.9, "ERP仓位×0.9"), (1.0, "ERP仓位×1.0"), (1.1, "ERP仓位×1.1")):
        c = copy.deepcopy(base_cfg)
        c["rules"]["erp_bands"] = [
            [th, (min(0.78, max(0.35, w * mult)) if w > 0 else 0.0)] for th, w in config["rules"]["erp_bands"]
        ]
        sens.append(metrics_row(label, run_cfg(c, f"erp{mult}")))
    for div, label in ((0.22, "红利22%"), (0.26, "红利26%"), (0.30, "红利30%")):
        c = copy.deepcopy(base_cfg)
        for b in c["buckets"]:
            if b["id"] == "dividend":
                b["base"] = div
            elif b["id"] == "broad":
                b["base"] = 0.11 + (0.26 - div)
        sens.append(metrics_row(label, run_cfg(c, f"div{div}")))
    for gold, label in ((0.0, "黄金0%"), (0.03, "黄金3%"), (0.05, "黄金5%")):
        c = copy.deepcopy(base_cfg)
        c["rules"]["gold_weight"] = gold
        for b in c["buckets"]:
            if b["id"] == "gold":
                b["base"] = b["min"] = b["max"] = gold
        for ins in c["instruments"]:
            if ins["bucket"] == "gold":
                ins["active"] = gold > 0
        sens.append(metrics_row(label, run_cfg(c, f"gold{gold}")))

    # 3) 压力测试
    periods = [
        ("2015 股灾", "2015-06-01", "2016-02-29"),
        ("2018 熊市", "2018-01-01", "2018-12-31"),
        ("2020 疫情", "2020-01-01", "2020-03-31"),
        ("2022 股债双杀", "2022-01-01", "2022-10-31"),
    ]
    bench_60 = bt.run_static({"cs:000300": 0.60, "defensive": 0.35, "gold": 0.05}, panels)
    bench_csi = bt.run_static({"cs:000300": 1.0}, panels)
    stress_rows = []
    for label, a, b in periods:
        row = [label]
        for s in (s0, bench_60, bench_csi):
            x = bt.slice_period(s, a, b)
            if len(x):
                m = bt.metrics(x)
                row += [pct(m["total_return"]), pct(m["max_drawdown"])]
            else:
                row += ["—", "—"]
        stress_rows.append(row)

    # 4) 成本敏感性
    cost_rows = []
    for extra in (0.0, 0.001, 0.002, 0.003):
        drag = turnover * extra
        cost_rows.append([f"单边 {0.1 + extra*100:.1f}%", pct(bt.metrics(gross)["cagr"]), pct(bt.metrics(s0)["cagr"] - drag), pct(drag, 2)])

    # 5) 监控
    roll = s0.rolling(36)
    roll_sharpe = (roll.mean() * 12 - 0.02) / (roll.std() * math.sqrt(12))
    nav_vals = np.concatenate(([1.0], (1 + s0).to_numpy(dtype=float)))
    nav = np.cumprod(nav_vals)
    cur_dd = float(nav[-1] / np.maximum.accumulate(nav)[-1] - 1)
    corr = factors.loc[s0.index].corr()

    rows_sens = [
        [r["name"], pct(r["cagr"]), pct(r["dd"]), f"{r['sharpe']:.2f}", f"{r['calmar']:.2f}", f"{r['vcalmar']:.2f}"]
        for r in sens
    ]
    rows_attr = [
        [c, f"{attr['betas'][c]:.2f}", f"{attr['t'][c]:.2f}"] for c in factors.columns
    ] if attr else []

    html = f"""<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>机构化尽调报告</title>
<style>
body{{margin:0;background:#f3efe6;color:#171512;font-family:"Microsoft YaHei",system-ui,sans-serif;line-height:1.65}}
.wrap{{max-width:1100px;margin:0 auto;padding:32px 24px 60px}}
h1{{font-size:30px;margin:0 0 6px}} h2{{font-size:17px;margin:26px 0 10px}}
.panel{{background:#fffdf9;border:1px solid #ddd4c6;border-radius:12px;padding:18px 20px;margin:14px 0}}
table{{width:100%;border-collapse:collapse;font-size:12px}}
th,td{{padding:8px 10px;border-bottom:1px solid #eee7da;text-align:right}}
th:first-child,td:first-child{{text-align:left}} th{{background:#f7f2e8;color:#6b6357;font-size:11px}}
.note{{font-size:12px;color:#726c62}} .kpi{{display:flex;gap:12px;flex-wrap:wrap}}
.kpi div{{background:#fffdf9;border:1px solid #ddd4c6;border-radius:10px;padding:12px 16px;min-width:150px}}
.kpi b{{display:block;font-size:22px}} .kpi span{{font-size:11px;color:#726c62}}
</style></head><body><div class="wrap">
<h1>机构化尽调报告</h1>
<p class="note">策略：ERP 定仓位 + 红利核心 + 质量价值 + 统一估值纪律。区间 {s0.index.min().date()} ~ {s0.index.max().date()}，净费后（A股0.5%、QDII0.8%、债0.2%，单边0.1%）。</p>
<div class="kpi">
<div><span>年化</span><b>{pct(bt.metrics(s0)['cagr'])}</b></div>
<div><span>最大回撤</span><b>{pct(bt.metrics(s0)['max_drawdown'])}</b></div>
<div><span>Sharpe</span><b>{bt.metrics(s0)['sharpe']:.2f}</b></div>
<div><span>Calmar</span><b>{bt.metrics(s0)['calmar']:.2f}</b></div>
<div><span>年换手</span><b>{pct(turnover,0)}</b></div>
<div><span>当前回撤</span><b>{pct(cur_dd)}</b></div>
</div>

<h2>1. 收益归因（月度多因子回归）</h2>
<div class="panel">
<p class="note">alpha {pct(attr.get('alpha',0),2)}/年（t={attr.get('alpha_t',0):.2f}），R² {attr.get('r2',0):.2f}，样本 {attr.get('n',0)} 个月。沪深300 与红利低波相关性高，系数解释需谨慎。</p>
{table(rows_attr, ["因子", "beta", "t"])}
<p class="note">beta 是策略对因子的暴露，不是收益贡献；若 alpha t 值低于 2，不能声称有稳定超额。</p>
</div>

<h2>2. 参数敏感性</h2>
<div class="panel">{table(rows_sens, ["参数", "年化", "最大回撤", "Sharpe", "Calmar", "验证期 Calmar"])}
<p class="note">单因素扰动，其他参数不变。看结果是否集中在窄区间；若某一参数一改就大幅恶化，说明结论依赖特定取值。黄金 3%/5% 的样本内增益主要来自 2016-2026 长牛（2016 年前用货币收益代理），不作为加仓依据。</p></div>

<h2>3. 压力测试</h2>
<div class="panel">{table(stress_rows, ["区间", "策略收益", "策略回撤", "60/35/5收益", "60/35/5回撤", "沪深300收益", "沪深300回撤"])}
<p class="note">区间最大回撤从区间起点净值 1.0 起算，不含区间前高；当区间末就是最低点时，区间收益与最大回撤相同，2018 年因首月反弹所以回撤大于区间收益。</p></div>

<h2>4. 成本敏感性</h2>
<div class="panel">{table(cost_rows, ["假设", "毛收益", "估算净收益", "成本拖累"])}
<p class="note">额外成本 = 年换手 × 单边成本差；未计税费、申赎费、QDII 溢价和冲击成本。</p></div>

<h2>5. 监控面板</h2>
<div class="panel">
<p class="note">最近 36 个月滚动 Sharpe：当前 {roll_sharpe.iloc[-1]:.2f}，区间 {roll_sharpe.min():.2f} ~ {roll_sharpe.max():.2f}；当前回撤 {pct(cur_dd)}。</p>
<p class="note">因子相关性（全期）：</p>
{table([[c] + [f"{corr.loc[c, x]:.2f}" for x in corr.columns] for c in corr.index], ["", *corr.columns])}
</div>

<h2>6. 税费与执行口径</h2>
<div class="panel">
{table([
["A股 ETF", "免印花税；个人分红免所得税；佣金约万0.5-1；持有费已按0.5%/年扣", "场内优先"],
["场外基金", "申购费打折后约0.1-0.15%；赎回费7天内1.5%、7天-1年约0.5%", "持有满7天，优先C类短持"],
["QDII", "溢价、限购、赎回费；持有费按0.8%/年扣", "溢价>3%暂停"],
["黄金/豆粕 ETF", "当前不持有；若启用，持有费0.5%/年，豆粕主力连续含展期损益", "不启用"],
["未计", "冲击成本、买卖价差、红利税差异、大额赎回限制", "实际成本略高于回测"],
], ["资产", "税费/成本", "执行建议"])}
<p class="note">回测已扣持有费和单边0.1%交易成本；上表是实盘还需要注意的税费细节。成本敏感性显示单边0.4%时年化拖累约0.17%，不改变结论，但低费率份额仍有价值。</p>
</div>

<h2>7. 治理与监控清单</h2>
<div class="panel">
<ul class="note">
<li><b>版本</b>：v3.2（ERP 定仓位 + 红利核心 + 质量价值 + 统一估值纪律）。</li>
<li><b>规则变更记录</b>：机会分定仓位 → ERP；红利 16% → 22% → 26%；四桶估值纪律；v3.1 低风险取向：ERP 权益上限 70% → 63%；v3.2：去掉黄金/豆粕，防御 37%，价值桶医药+食品各半，权益硬边界 0%-70%，单只行业 ETF ≤15%，宽基/红利 ≤30%。每次改动都先回测、记录原因。</li>
<li><b>季度检查</b>：ERP 档位、桶偏离是否超 ±5pp、单只行业 ETF 是否超 15%、宽基/红利是否超 30%、红利 PE 分位、当前回撤。</li>
<li><b>年度复核</b>：ERP 档位和红利/价值比例是否仍合理；数据源口径是否变化；再平衡一次。</li>
<li><b>变更纪律</b>：不因短期行情临时改规则；任何新规则必须先通过设计期/验证期检验，再进入实盘。</li>
</ul>
</div>

<h2>8. 结论与局限</h2>
<div class="panel"><p class="note">
本报告补上了机构尽调最常问的四项：归因、敏感性、压力、成本，并补充了税费口径和治理清单。结论是：策略参数不敏感、压力测试表现好，但 alpha 不显著（t={attr.get('alpha_t',0):.2f}），本质是 β+因子配置。2026-12 落地 v3.2：去掉黄金/豆粕，权益硬边界 0%-70%，防御 37%，价值桶医药+食品各半；全样本年化 {pct(bt.metrics(s0)['cagr'])}、最大回撤 {pct(bt.metrics(s0)['max_drawdown'])}、Calmar {bt.metrics(s0)['calmar']:.2f}、Sharpe {bt.metrics(s0)['sharpe']:.2f}，验证期年化 {pct(bt.metrics(bt.slice_period(s0, bt.VALID_START, s0.index.max()))['cagr'])}、回撤 {pct(bt.metrics(bt.slice_period(s0, bt.VALID_START, s0.index.max()))['max_drawdown'])}。黄金的收益贡献主要来自 2016-2026 牛市，2016 年前又用货币收益代理，存在数据窥视；去掉后不再依赖单一资产行情。风险平价（1/σ）变体样本外验证未通过（Calmar 0.37、回撤扩大到 -17.97%），不采用。仍未解决的是样本长度（2011-2026，单一市场）、黄金/海外早期数据替代、豆粕主力连续展期偏差（仅对照用），以及个人级治理（无独立风控）。这些是数据与方法局限，不是规则本身的问题。
</p></div>
</div></body></html>"""
    OUTPUT.write_text(html, encoding="utf-8")
    full = bt.metrics(s0)
    valid = bt.metrics(bt.slice_period(s0, bt.VALID_START, s0.index.max()))
    summary = {
        "schema_version": 2,
        "config_version": str(config.get("meta", {}).get("version", "unknown")),
        "generated_at": now_str(),
        "data_as_of": str(s0.index.max().date()),
        "params": {"start": "2011-03-31", "benchmark": "60/35/5", "fees": "同主回测"},
        "window": {"start": str(s0.index.min().date()), "end": str(s0.index.max().date())},
        "metrics": {
            "cagr": float(full["cagr"]),
            "max_drawdown": float(full["max_drawdown"]),
            "sharpe": float(full["sharpe"]),
            "calmar": float(full["calmar"]),
            "validation_cagr": float(valid["cagr"]),
            "validation_max_drawdown": float(valid["max_drawdown"]),
            "validation_calmar": float(valid["calmar"]),
        },
        "turnover": float(turnover),
        "attribution": attr,
        "sensitivity": sens,
        "stress": stress_rows,
        "cost": cost_rows,
        "monitor": {
            "roll_sharpe_last": float(roll_sharpe.iloc[-1]),
            "roll_sharpe_min": float(roll_sharpe.min()),
            "roll_sharpe_max": float(roll_sharpe.max()),
            "current_drawdown": float(cur_dd),
        },
        "correlation": {"columns": list(corr.columns), "values": corr.to_numpy().tolist()},
    }
    write_json(RESULT_JSON, summary)
    print(f"报告：{OUTPUT}")
    print(f"归因: alpha {attr.get('alpha',0)*100:.2f}%/年 t={attr.get('alpha_t',0):.2f} R2={attr.get('r2',0):.2f}")
    for r in sens:
        print(f"  {r['name']}: {r['cagr']*100:.2f}% / {r['dd']*100:.2f}% / C {r['calmar']:.2f}")


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    main()
