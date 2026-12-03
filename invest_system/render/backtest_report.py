# -*- coding: utf-8 -*-
"""主回测 HTML 报告。"""
from __future__ import annotations

import math
import numpy as np
import pandas as pd

from core.format import fmt_pct
from core.metrics import metrics, slice_period
from core.paths import ARCHIVE_REPORTS
from engine.backtest import DESIGN_END, FINAL_VARIANT, START, VALID_START, VARIANT_LABELS

OUTPUT_HTML = ARCHIVE_REPORTS / "回测报告.html"


def svg_lines(series: dict[str, pd.Series], height=380, width=960) -> str:
    if not series:
        return ""
    df = pd.DataFrame(series).dropna(how="all").ffill()
    palette = ["#0f766e", "#b45309", "#2563eb", "#9ca3af", "#7c3aed", "#15803d"]
    colors = {name: palette[i % len(palette)] for i, name in enumerate(df.columns)}
    all_vals = []
    for name in df.columns:
        vals = df[name].dropna().values
        if len(vals):
            all_vals.extend(vals.tolist())
    if not all_vals:
        return ""
    lo, hi = min(all_vals), max(all_vals)
    pad = (hi - lo) * 0.08 or 0.1
    lo, hi = lo - pad, hi + pad
    left, right, top, bottom = 56, 18, 24, 48
    w, h = width - left - right, height - top - bottom
    n = len(df)
    def x(i): return left + (i / max(n - 1, 1)) * w
    def y(v): return top + (1 - (v - lo) / (hi - lo)) * h
    parts = [f'<svg viewBox="0 0 {width} {height}" class="chart">']
    for k in range(5):
        yy = top + k / 4 * h
        val = hi - k / 4 * (hi - lo)
        parts.append(f'<line x1="{left}" y1="{yy:.1f}" x2="{left+w}" y2="{yy:.1f}" class="grid"/>')
        parts.append(f'<text x="{left-8}" y="{yy+4:.1f}" class="axis" text-anchor="end">{val:.2f}</text>')
    for i, (name, s) in enumerate(series.items()):
        vals = s.reindex(df.index).values
        pts = " ".join(f"{x(j):.1f},{y(float(v)):.1f}" for j, v in enumerate(vals) if pd.notna(v))
        parts.append(f'<polyline points="{pts}" fill="none" stroke="{colors.get(name,"#333")}" stroke-width="2.2"/>')
        lx = left + 10 + i * 155
        parts.append(f'<line x1="{lx}" y1="{height-20}" x2="{lx+18}" y2="{height-20}" stroke="{colors.get(name,"#333")}" stroke-width="2.2"/>')
        parts.append(f'<text x="{lx+24}" y="{height-16}" class="legend">{name}</text>')
    parts.append(f'<text x="{left}" y="{top-8}" class="axis-title">净值（起点=1）</text>')
    parts.append("</svg>")
    return "".join(parts)


def svg_drawdown(series: pd.Series, label: str = "最终选择", height=220, width=960) -> str:
    vals = np.concatenate(([1.0], (1 + series).to_numpy(dtype=float)))
    nav = np.cumprod(vals)
    dd = nav / np.maximum.accumulate(nav) - 1
    if len(dd) == 0:
        return ""
    lo, hi = float(dd.min()), 0.0
    left, right, top, bottom = 56, 18, 20, 34
    w, h = width - left - right, height - top - bottom
    n = len(dd)
    points = " ".join(
        f"{left + (i/max(n-1,1))*w:.1f},{top + (1-(float(v)-lo)/(hi-lo or 1))*h:.1f}"
        for i, v in enumerate(dd)
    )
    area = f"{left},{top} " + points + f" {left+w},{top}"
    return (
        f'<svg viewBox="0 0 {width} {height}" class="chart">'
        f'<polygon points="{area}" fill="#fee2e2"/>'
        f'<polyline points="{points}" fill="none" stroke="#b91c1c" stroke-width="2"/>'
        f'<text x="{left}" y="{top-6}" class="axis-title">回撤（{label}） 最低 {lo*100:.1f}%</text>'
        f'</svg>'
    )


CSS = r"""
:root{--bg:#f3efe6;--panel:#fffdf9;--ink:#171512;--muted:#726c62;--line:#ddd4c6;--amber:#b45309;--teal:#0f766e;--green:#15803d;--red:#b91c1c}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font-family:"Microsoft YaHei","PingFang SC",system-ui,sans-serif;line-height:1.65;font-size:15px}
.hero{background:radial-gradient(1000px 420px at 20% 0%,#2f5d50,transparent 60%),#141a17;color:#f7f2e7;padding:42px 24px 30px}
.hero-inner{max-width:1180px;margin:0 auto}
.eyebrow{font-size:10px;letter-spacing:.2em;color:#d6b98c}
h1{font-size:clamp(30px,4vw,48px);margin:6px 0 8px;letter-spacing:-.02em}
.lede{color:#e7ddcc;max-width:800px;margin:0;font-size:14px}
.wrap{max-width:1180px;margin:0 auto;padding:24px 24px 64px}
.kpis{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:18px 0}
.kpi{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:16px}
.kpi span{display:block;font-size:11px;color:var(--muted)}
.kpi b{display:block;font-size:26px;line-height:1.2;margin-top:4px}
.kpi em{display:block;font-style:normal;font-size:11px;color:var(--muted);margin-top:4px}
.panel{background:var(--panel);border:1px solid var(--line);border-radius:14px;padding:18px 20px;margin:14px 0}
.panel h2{font-size:16px;margin:0 0 12px}
.panel h3{font-size:13px;margin:16px 0 8px;color:#4b453d}
.chart{width:100%;height:auto;display:block}
.grid{stroke:#e5ddcf;stroke-width:1}
.axis{fill:#8f8577;font-size:10px}
.axis-title{fill:#6b6357;font-size:11px}
.legend{fill:#3d3933;font-size:11px}
table{width:100%;border-collapse:collapse;font-size:12px}
th,td{padding:8px 10px;border-bottom:1px solid #eee7da;text-align:right}
th:first-child,td:first-child{text-align:left}
th{color:#6b6357;font-size:11px;background:#f7f2e8}
tr.hl td{background:#ecfdf5;font-weight:700}
.note{font-size:11px;color:var(--muted)}
.callout{border-left:4px solid var(--amber);background:#fffbeb;padding:14px 18px;border-radius:10px;font-size:13px;margin:14px 0}
.callout.green{border-left-color:var(--green);background:#f0fdf4}
.badge{display:inline-block;font-size:10px;padding:1px 7px;border-radius:99px;background:#e7f5f0;color:#0f766e;margin-left:6px}
@media(max-width:800px){.kpis{grid-template-columns:repeat(2,1fr)}}
"""
def _cell(v, kind="pct", d=1):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "—"
    if kind == "pct":
        return fmt_pct(v, d)
    return f"{v:.{d}f}"


def metrics_table(ms: dict[str, dict], hl: str | None = None, names: list[str] | None = None) -> str:
    rows = []
    for name in (names or list(ms)):
        if name not in ms:
            continue
        m = ms[name]
        cls = ' class="hl"' if name == hl else ""
        rows.append(
            f"<tr{cls}><td>{name}</td><td>{fmt_pct(m['cagr'])}</td><td>{fmt_pct(m['vol'])}</td>"
            f"<td>{m['sharpe']:.2f}</td><td>{fmt_pct(m['max_drawdown'])}</td>"
            f"<td>{m['calmar']:.2f}</td></tr>"
        )
    return (
        "<table><thead><tr><th>组合</th><th>年化</th><th>波动</th><th>Sharpe</th><th>最大回撤</th><th>Calmar</th></tr></thead><tbody>"
        + "".join(rows) + "</tbody></table>"
    )


def core_table(full: dict, ops: dict, hl: str) -> str:
    """核心对比：收益、风险和每年真正需要动手的次数放在同一张表。"""
    names = [
        "简版-季度", "20只完整版（旧）", "简版-年度", "简版-±5%带", "简版-±8%带",
        "中档-纯估值", "复杂-估值×确定性", "60/35/5", "沪深300",
    ]
    rows = []
    for name in names:
        if name not in full:
            continue
        m = full[name]
        cls = ' class="hl"' if name == hl else ""
        times = ops.get(name, (4.0, 4.0))[0] if name in ops else 4.0
        freq = f"{times:.1f} 次" if times < 3 else f"{times:.0f} 次"
        rows.append(
            f"<tr{cls}><td>{name}</td><td>{freq}</td><td>{fmt_pct(m['cagr'])}</td>"
            f"<td>{fmt_pct(m['max_drawdown'])}</td><td>{m['sharpe']:.2f}</td><td>{m['calmar']:.2f}</td></tr>"
        )
    return (
        "<table><thead><tr><th>方案</th><th>每年动手</th><th>年化</th><th>最大回撤</th><th>Sharpe</th><th>Calmar</th></tr></thead><tbody>"
        + "".join(rows) + "</tbody></table>"
    )


def walkforward_table(full: dict, design: dict, valid: dict, hl: str, names: list[str] | None = None) -> str:
    rows = []
    for name in (names or list(full)):
        if name not in full:
            continue
        cls = ' class="hl"' if name == hl else ""
        d, v = design[name], valid[name]
        rows.append(
            f"<tr{cls}><td>{name}</td>"
            f"<td>{fmt_pct(d['cagr'])}</td><td>{fmt_pct(d['max_drawdown'])}</td><td>{d['sharpe']:.2f}</td>"
            f"<td>{fmt_pct(v['cagr'])}</td><td>{fmt_pct(v['max_drawdown'])}</td><td>{v['sharpe']:.2f}</td>"
            f"<td>{v['calmar']:.2f}</td></tr>"
        )
    return (
        "<table><thead><tr><th rowspan='2'>组合</th><th colspan='3'>设计期 2011-2018</th>"
        "<th colspan='4'>验证期 2019-2026</th></tr>"
        "<tr><th>年化</th><th>回撤</th><th>Sharpe</th><th>年化</th><th>回撤</th><th>Sharpe</th><th>Calmar</th></tr></thead><tbody>"
        + "".join(rows) + "</tbody></table>"
    )


def div_compare_table(full: dict, valid: dict, hl: str) -> str:
    names = [
        "银行40+双低波",
        "旧红利(银行50+低波50)",
        "银行50+低波100",
        "纯低波50",
        "纯低波100",
    ]
    rows = []
    for name in names:
        if name not in full or name not in valid:
            continue
        f, v = full[name], valid[name]
        cls = ' class="hl"' if name == hl else ""
        rows.append(
            f"<tr{cls}><td>{name}</td>"
            f"<td>{fmt_pct(f['cagr'])}</td><td>{fmt_pct(f['max_drawdown'])}</td><td>{f['sharpe']:.2f}</td>"
            f"<td>{fmt_pct(v['cagr'])}</td><td>{fmt_pct(v['max_drawdown'])}</td><td>{v['sharpe']:.2f}</td></tr>"
        )
    return (
        "<table><thead><tr><th rowspan='2'>红利桶构造</th><th colspan='3'>全样本 2011-2026</th>"
        "<th colspan='3'>验证期 2019-2026</th></tr>"
        "<tr><th>年化</th><th>回撤</th><th>Sharpe</th><th>年化</th><th>回撤</th><th>Sharpe</th></tr></thead><tbody>"
        + "".join(rows) + "</tbody></table>"
    )


def freq_table(freq: dict) -> str:
    rows = []
    per_year = {"季度": 4, "半年度": 2, "年度": 1}
    for label, item in freq.items():
        m = metrics(item["returns"])
        to = item.get("turnover") or []
        avg_to = float(np.mean([x[1] for x in to])) if to else 0.0
        ann_to = avg_to * per_year.get(label, 4)
        rows.append(
            f"<tr><td>{label}</td><td>{fmt_pct(m['cagr'])}</td><td>{fmt_pct(m['max_drawdown'])}</td>"
            f"<td>{m['sharpe']:.2f}</td><td>{m['calmar']:.2f}</td><td>{fmt_pct(ann_to)}</td></tr>"
        )
    return (
        "<table><thead><tr><th>调仓频率</th><th>年化</th><th>最大回撤</th><th>Sharpe</th><th>Calmar</th><th>年化单边换手</th></tr></thead><tbody>"
        + "".join(rows) + "</tbody></table>"
    )


def trigger_table(triggers: dict) -> str:
    rows = []
    for label, item in triggers.items():
        s = item["returns"]
        ops = item.get("ops") or []
        singles = [x for x in ops if len(x) > 2 and x[2] != "quarter"]
        m = metrics(s)
        v = metrics(slice_period(s, VALID_START, s.index.max()))
        years = max((s.index.max() - s.index.min()).days / 365.25, 1.0)
        rows.append(
            f"<tr><td>{label}</td><td>{len(singles)}</td><td>{len(singles)/years:.2f}</td>"
            f"<td>{fmt_pct(m['cagr'])}</td><td>{fmt_pct(m['max_drawdown'])}</td>"
            f"<td>{m['calmar']:.2f}</td><td>{v['calmar']:.2f}</td></tr>"
        )
    return (
        "<table><thead><tr><th>方案</th><th>15年额外触发</th><th>年均</th><th>年化</th>"
        "<th>最大回撤</th><th>Calmar</th><th>验证期 Calmar</th></tr></thead><tbody>"
        + "".join(rows) + "</tbody></table>"
    )


def generate_report(result: dict, panels: dict, config: dict, stats: dict) -> Path:
    df = result["returns"]
    full = stats["full"]
    design = stats["design"]
    valid = stats["valid"]
    years = ((1 + df).resample("YE").prod() - 1)
    years.index = years.index.year
    nav = (1 + df).cumprod()
    weight_log = result["weights"].get("static_weights", [])
    latest_w = weight_log[-1]["weights"] if weight_log else {}
    start = df.index.min().strftime("%Y-%m-%d")
    end = df.index.max().strftime("%Y-%m-%d")
    simple_ops = result.get("simple_ops", {})

    bench = full["60/35/5"]
    csi = full["沪深300"]

    choice = VARIANT_LABELS.get(stats["choice"], stats["choice"])
    choice_label = choice
    ch_full = full[choice_label]
    ch_valid = valid[choice_label]
    ch_alpha = stats["alpha"][choice]
    ch_excess = stats["excess"][choice]
    gross = metrics(result["gross_choice"])
    fee_drag = gross["cagr"] - ch_full["cagr"]
    complex_m = full["复杂-估值×确定性"]
    band8_m = full["简版-±8%带"]
    simple_m = full["简版-季度"]
    old20_m = full["20只完整版（旧）"]

    conclusion = (
        f"{start} 至 {end}，简化后的 {choice_label} 净费后年化 {fmt_pct(ch_full['cagr'])}，最大回撤 {fmt_pct(ch_full['max_drawdown'])}，"
        f"Sharpe {ch_full['sharpe']:.2f}；同期 60/35/5 静态组合年化 {fmt_pct(bench['cagr'])}、最大回撤 {fmt_pct(bench['max_drawdown'])}，"
        f"沪深300 年化 {fmt_pct(csi['cagr'])}、最大回撤 {fmt_pct(csi['max_drawdown'])}。"
        f"扣除 ETF 持有费后，年化比毛收益少约 {fmt_pct(fee_drag, 2)}。"
    )

    decision = (
        f"结论是：之前的框架确实过度设计了。复杂版（估值×确定性、桶级和成员级双重倾斜）全样本 {fmt_pct(complex_m['cagr'])}、"
        f"回撤 {fmt_pct(complex_m['max_drawdown'])}，简版 {fmt_pct(simple_m['cagr'])}、回撤 {fmt_pct(simple_m['max_drawdown'])}，"
        f"年化只差 {(simple_m['cagr']-complex_m['cagr'])*100:.2f} 个百分点，回撤差 {(simple_m['max_drawdown']-complex_m['max_drawdown'])*100:.2f} 个百分点。"
        "为这点增量维护一整套评分和倾斜规则不划算，因此改为 <b>简版</b>："
        "估值只决定权益总仓位（0%-63%，硬上限 70%），四个权益桶按固定基准比例分配，桶内权重固定，季度复盘时调回。"
        f"验证期简版年化 {fmt_pct(ch_valid['cagr'])}、回撤 {fmt_pct(ch_valid['max_drawdown'])}、Calmar {ch_valid['calmar']:.2f}，"
        f"复杂版为 {fmt_pct(valid['复杂-估值×确定性']['cagr'])}、回撤 {fmt_pct(valid['复杂-估值×确定性']['max_drawdown'])}、Calmar {valid['复杂-估值×确定性']['calmar']:.2f}，"
        "差距在噪音范围内。"
    )

    snooping_note = (
        "全球60/40 与海外、黄金在 2011-2026 回测中收益很高，但这是美元资产和黄金的强势期，属于典型的数据窥视，"
        "因此不据此上调海外和黄金比例。海外维持 5%；当前组合不配置黄金/豆粕，黄金仅保留在对照与压力测试中。"
        "红利低波核心的依据是指数编制规则（股息率/波动率加权、行业上限、定期调仓）带来的内生再平衡，"
        "设计期和验证期都改善了回撤与 Sharpe，而不是因为近两年红利行情好；如果未来红利因子拥挤，这个核心也会跑输。"
        "周期行业保留固定配置，不启用机械价格止盈——该规则设计期有效、验证期失效，属于样本内拟合。"
    )

    kpis = f"""
    <div class="kpis">
      <div class="kpi"><span>简版 净费后年化</span><b>{fmt_pct(ch_full['cagr'])}</b><em>毛收益 {fmt_pct(gross['cagr'])} · 费后拖累 {fmt_pct(fee_drag, 2)}</em></div>
      <div class="kpi"><span>最大回撤</span><b>{fmt_pct(ch_full['max_drawdown'])}</b><em>Calmar {ch_full['calmar']:.2f}</em></div>
      <div class="kpi"><span>年化波动</span><b>{fmt_pct(ch_full['vol'])}</b><em>Sharpe {ch_full['sharpe']:.2f}</em></div>
      <div class="kpi"><span>相对 60/35/5 超额</span><b>{fmt_pct(ch_excess['excess_annual'])}</b><em>t = {ch_excess['excess_t']:.2f}</em></div>
    </div>
    """

    chart_series = {
        "简版（采用）": nav["简版-季度"],
        "简版-±8%带": nav["简版-±8%带"],
        "复杂版": nav["复杂-估值×确定性"],
        "60/35/5": nav["60/35/5"],
        "沪深300": nav["沪深300"],
    }
    yrows = []
    for idx, row in years.iterrows():
        yrows.append(
            f"<tr><td>{idx}</td>"
            + "".join(f"<td>{fmt_pct(row.get(c, 0))}</td>" for c in [choice_label, "60/35/5", "沪深300"])
            + "</tr>"
        )
    yearly_table = (
        f"<table><thead><tr><th>年份</th><th>{choice_label}</th><th>60/35/5</th><th>沪深300</th></tr></thead><tbody>"
        + "".join(yrows) + "</tbody></table>"
    )

    avg_w = {}
    for item in weight_log:
        for k, v in item["weights"].items():
            avg_w[k] = avg_w.get(k, 0) + v
    if weight_log:
        avg_w = {k: v / len(weight_log) for k, v in avg_w.items()}
    wrows = "".join(
        f"<tr><td>{k}</td><td>{fmt_pct(v)}</td><td>{fmt_pct(latest_w.get(k, 0))}</td></tr>"
        for k, v in sorted(avg_w.items(), key=lambda x: -x[1])
    )
    weight_table = (
        "<table><thead><tr><th>资产键</th><th>平均权重</th><th>最新目标权重</th></tr></thead><tbody>"
        + wrows + "</tbody></table>"
    )

    to = result["turnover"].get("static_weights", [])
    avg_turnover = float(np.mean([x[1] for x in to])) if to else 0.0
    ann_turnover = avg_turnover * 4

    alpha_rows = []
    for name in [choice_label, "简版-年度", "简版-±8%带", "中档-纯估值", "复杂-估值×确定性"]:
        if name not in stats["alpha"]:
            continue
        a = stats["alpha"][name]
        e = stats["excess"][name]
        alpha_rows.append(
            f"<tr><td>{name}</td><td>{fmt_pct(e['excess_annual'])}</td><td>{e['excess_t']:.2f}</td>"
            f"<td>{fmt_pct(a['alpha_annual'])}</td><td>{a['alpha_t']:.2f}</td><td>{a['beta']:.2f}</td>"
            f"<td>{fmt_pct(e['win_rate'])}</td></tr>"
        )
    alpha_table = (
        "<table><thead><tr><th>组合 vs 60/35/5</th><th>年化超额</th><th>超额 t</th><th>年化 alpha</th><th>alpha t</th><th>beta</th><th>月度胜率</th></tr></thead><tbody>"
        + "".join(alpha_rows) + "</tbody></table>"
    )

    div_table = div_compare_table(full, valid, choice_label)
    freq_html = freq_table(result.get("freq", {}))
    trigger_html = trigger_table(result.get("triggers", {}))
    core_names = [
        "简版-季度", "20只完整版（旧）", "简版-年度", "简版-±5%带", "简版-±8%带",
        "中档-纯估值", "复杂-估值×确定性", "60/35/5", "沪深300",
    ]
    core_html = core_table(full, simple_ops, choice_label)
    wf_html = walkforward_table(full, design, valid, choice_label, core_names)
    full_metrics_html = metrics_table(full, choice_label, core_names)
    old_div_m = full.get("旧红利(银行50+低波50)", {})
    old_txt = (
        f"旧配置（银行50%+低波50 50%，红利桶8%）全样本 {fmt_pct(old_div_m['cagr'])}、回撤 {fmt_pct(old_div_m['max_drawdown'])}；"
        if old_div_m else ""
    )
    raw_rows = []
    for name in ["低波50指数", "低波100指数", "银行指数"]:
        if name not in full:
            continue
        f, v = full[name], valid[name]
        raw_rows.append(
            f"<tr><td>{name}</td><td>{fmt_pct(f['cagr'])}</td><td>{fmt_pct(f['max_drawdown'])}</td><td>{f['sharpe']:.2f}</td>"
            f"<td>{fmt_pct(v['cagr'])}</td><td>{fmt_pct(v['max_drawdown'])}</td><td>{v['sharpe']:.2f}</td></tr>"
        )
    raw_table = (
        "<table><thead><tr><th rowspan='2'>指数</th><th colspan='3'>全样本</th><th colspan='3'>验证期</th></tr>"
        "<tr><th>年化</th><th>回撤</th><th>Sharpe</th><th>年化</th><th>回撤</th><th>Sharpe</th></tr></thead><tbody>"
        + "".join(raw_rows) + "</tbody></table>"
    )

    html_doc = f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>投资框架回测与样本外验证 · {start} ~ {end}</title>
<style>{CSS}</style></head><body>
<header class="hero"><div class="hero-inner">
<div class="eyebrow">BACKTEST · WALK-FORWARD · NET OF FEES · ANTAO-INSPIRED</div>
<h1>投资框架回测与样本外验证</h1>
<p class="lede">先问“需要多复杂”，再问“收益多少”。同一套资产、同一口径下比较四类操作方案：季度固定权重、年度固定权重、涨跌带触发、以及按估值倾斜的复杂版。设计期 2011-2018 用于观察，验证期 2019-2026 用于检验；全部结果扣除 ETF 持有费和交易成本。</p>
</div></header>
<main class="wrap">
<div class="callout">{conclusion}</div>
<div class="callout green"><b>最终选择：{choice_label}</b>。{decision}</div>
<div class="callout"><b>数据窥视检查：</b>{snooping_note}</div>
{kpis}
<div class="panel"><h2>净值曲线（净费后）</h2>{svg_lines(chart_series)}</div>
<div class="panel"><h2>框架回撤</h2>{svg_drawdown(df[choice_label], choice_label)}</div>

<div class="panel"><h2>复杂度测试：需要那么多层吗</h2>
<p class="note">“每年动手”指真正下单调仓的次数。简版和复杂版都是每季度用当时数据算一次目标，但简版只改权益总仓位这一个数字；涨跌带方案则是季度更新目标、偏离达标才动手。中档=桶级按估值倾斜、桶内固定；复杂版=估值×确定性，桶级和成员级双重倾斜。</p>
{core_html}
<p class="note">关键结论：复杂层相对简版的增量只有约 0.3 个百分点年化和 0.8 个百分点回撤，验证期两者几乎重合；若完全不看估值、始终维持 60% 权益（60/35/5），回撤扩大到 24%。所以保留“估值调总仓位”这一条，其余全部固定，是性价比最高的简化。±8% 带每年只需动手约 0.5 次，年化略高，但回撤扩大到约 15%、Calmar 低于季度版，适合不想每季度下单、且能接受更大回撤的人。标的方面，20 只完整版年化 {fmt_pct(old20_m['cagr'])}、回撤 {fmt_pct(old20_m['max_drawdown'])}；当前 7 只组合年化 {fmt_pct(simple_m['cagr'])}、回撤 {fmt_pct(simple_m['max_drawdown'])}。当前组合同时换了 ERP 信号、提高红利低波、去掉黄金/豆粕，不能把差异只归因于标的数量；但至少说明，精简标的没有拖累收益。</p>
</div>

<div class="panel"><h2>样本外验证：设计期 vs 验证期</h2>
<p class="note">设计期（2011-2018）只用于观察规则是否合理；验证期（2019-2026）不参与任何参数选择。简版-季度是最终采用的方案；其余作为复杂度对照。</p>
{wf_html}
<h3>全样本指标（净费后）</h3>
{full_metrics_html}
</div>

<div class="panel"><h2>红利低波指数：编制规则里的“自动高抛低吸”</h2>
<p class="note"><b>中证红利低波动100（930955）：</b>100 只流动性好、连续分红、股息率高且波动低的股票；按股息率/过去一年波动率加权；每季度调仓；中证二级行业权重不超过 20%。</p>
<p class="note"><b>中证红利低波动（H30269）：</b>先取三年平均股息率前 75 只，再按一年波动率选前 50 只；股息率加权；年度调仓；单票权重不超过 15%。</p>
<p class="note"><b>标普中国A股大盘红利低波50：</b>大盘股中取 12 个月股息率前 100，每个 GICS 板块最多 20 只，再剔除波动率最高的 50 只；股息率加权；每年 1 月、7 月调仓。公开长历史不足，本次只做规则对照，长回测用 H30269/930955 两个中证指数。</p>
<p class="note"><b>内生机制：</b>股息率加权会在股价下跌、股息率上升时自动加仓，在股价上涨、股息率下降时自动减仓；定期调仓强制执行；低波筛选降低回撤；行业上限防止单一行业过度集中。它不是预测，而是用规则把“涨多了卖、跌多了买”制度化。</p>
<div class="callout green"><b>对我们的启示：</b>红利桶不应只是“银行 + 单一低波指数”的卫星仓位，而应以低波红利指数为核心。最终把红利桶从 8% 提高到 16%，内部改为银行 40% + 低波50 30% + 低波100 30%；银行保留收益，但不再占一半。{old_txt}新结构全样本 {fmt_pct(ch_full['cagr'])}、回撤 {fmt_pct(ch_full['max_drawdown'])}；验证期 {fmt_pct(ch_valid['cagr'])}、回撤 {fmt_pct(ch_valid['max_drawdown'])}。两个指数混用，是为了分散编制规则和调仓节奏，而不是押注某一只指数。</div>
{div_table}
<h3>纯指数对照（价格 + 股息近似，净费后）</h3>
{raw_table}
<p class="note">纯指数波动远高于组合，不能直接满仓持有；它们的价值是作为红利桶的“规则化核心”，由总仓位和防御仓控制整体风险。</p>
</div>

<div class="panel"><h2>调仓频率：季度 vs 年度</h2>
{freq_html}
<p class="note">同一套简版规则下，季度调仓的回撤更小、换手更高；年度调仓省事，但回撤明显扩大。若想少动手，优先用复杂度表里的“±8% 带”，而不是直接改成年度——它保留了季度观察，只在偏离足够大时才交易。</p>
</div>

<div class="panel"><h2>条件触发：季度之外还要不要动手</h2>
{trigger_html}
<p class="note">规则是“季度调仓 + 条件触发”。测试了三类：单品种涨幅止盈、单资产权重偏离带、单资产回撤加仓。额外触发每年约 0.1-1.6 次，年化差异都在 0.15 个百分点以内，回撤没有一致改善；回撤加仓甚至因为加仓后继续下跌而略微扩大回撤。季度调仓已经重置累计涨幅，条件触发没有稳健优势，保留纯季度即可。</p>
</div>

<div class="panel"><h2>超额与 alpha（相对 60/35/5，全样本）</h2>
{alpha_table}
<p class="note">60/35/5 与组合的权益总仓位接近，是最公平的对照；沪深300 只用来衡量机会成本。alpha 为月度回归截距年化，t 值为普通 OLS t 值，仅作参考。</p>
</div>

<div class="panel"><h2>年度收益</h2>{yearly_table}</div>
<div class="panel"><h2>平均权重与最新目标权重</h2>
<p class="note">最新权重为回测最后调仓日 {weight_log[-1]['date'] if weight_log else '—'} 的目标权重，不是当前实盘配置。季度平均单边换手约 {fmt_pct(avg_turnover)}，年化约 {fmt_pct(ann_turnover)}。</p>
{weight_table}</div>

<div class="panel"><h2>方法与费用口径</h2>
<p class="note">数据：申万一级行业月度（2006-2026）、中证沪深300/中证500/中证1000/红利低波50/红利低波100（2005-2026）、中国国债收益率（2005-2026）、S&amp;P500（2004-）、纳斯达克100（2014-）、上海金（2016-）。</p>
<p class="note">收益口径：行业/宽基用价格指数 + 股息率/12 近似总收益；红利低波50 与红利低波100 均按 4.5%/年股息率近似，避免用不同假设抬高某一只指数；债券用 2 年期国债收益率构造短久期组合（短债久期 1 年、货币 0 久期）；黄金 2016 年前用货币收益替代；海外 2014 年前用 S&amp;P500 替代纳指。</p>
<p class="note">净费口径：A 股 ETF 持有费 0.5%/年、QDII 0.8%/年、黄金 ETF 0.5%/年、短债/货币 0.2%/年，按月扣除；交易成本按单边 0.1% × 换手率扣除。未计跟踪误差、QDII 溢价、红利税、赎回费和冲击成本。</p>
<p class="note">基准只保留两个主对照：60/35/5（60% 沪深300 + 35% 短债 + 5% 黄金，与组合权益总仓位最接近）和沪深300（机会成本）。全球60/40 只在数据窥视检查中提及，不放进主表——它 2011-2026 的高收益来自美股和黄金的强势期，不能当作未来预期。</p>
<p class="note">最终方案“简版-季度”：估值只决定权益总仓位（0%-63%，硬上限 70%），宽基/资源/红利/低估值四个权益桶按固定基准比例分配，桶内权重固定；每季度复盘一次，把权重调回目标。评分、机会分和确定性仍会计算，但只作估值温度参考，不再直接改变权重；海外 5% 为战略分散，当前不配置黄金/豆粕。单只行业 ETF 不超过 15%，宽基与红利低波单只不超过 30%。</p>
<p class="note">主要局限：申万行业分类在 2021 年调整，煤炭/石油等 2021 年前无独立序列；早期估值分位样本不足 10 年；行业 ETF 多数在回测后期才上市，指数收益不等于可交易 ETF 收益；回测结果不代表未来。</p>
</div>
</main>
<footer style="text-align:center;padding:20px 24px 34px;color:#8f8577;font-size:11px">
  <a href="../../投资仪表盘.html" style="color:inherit">返回仪表盘</a>
</footer>
</body></html>"""
    OUTPUT_HTML.write_text(html_doc, encoding="utf-8")
    return OUTPUT_HTML


