"""主回测 HTML 报告：主策略 + 必要基准 + 调仓频率。"""
from __future__ import annotations

import math
from html import escape as esc
from pathlib import Path

import numpy as np
import pandas as pd

from compass.paths import REPORTS

OUTPUT_HTML = REPORTS / "回测报告.html"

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
.note{font-size:11px;color:var(--muted)}
@media(max-width:800px){.kpis{grid-template-columns:repeat(2,1fr)}}
"""

# 长周期/压力测试报告共用的补充样式；三份报告不再各写一份。
REPORT_CSS = CSS + """
.lead{font-size:14px;color:#4b453d}
.small{font-size:11px;color:#726c62}
"""


def svg_lines(series: dict[str, pd.Series], height=340, width=960) -> str:
    if not series:
        return ""
    df = pd.DataFrame(series).dropna(how="all").ffill()
    palette = ["#0f766e", "#b45309", "#2563eb", "#9ca3af"]
    colors = {name: palette[i % len(palette)] for i, name in enumerate(df.columns)}
    vals_all = [v for s in series.values() for v in s.dropna().tolist()]
    if not vals_all:
        return ""
    lo, hi = min(vals_all), max(vals_all)
    pad = (hi - lo) * 0.08 or 0.1
    lo, hi = lo - pad, hi + pad
    left, right, top, bottom = 56, 18, 24, 48
    w, h = width - left - right, height - top - bottom
    n = len(df)

    def x(i):
        return left + (i / max(n - 1, 1)) * w

    def y(v):
        return top + (1 - (v - lo) / (hi - lo)) * h

    parts = [f'<svg viewBox="0 0 {width} {height}" class="chart">']
    for k in range(5):
        yy = top + k / 4 * h
        val = hi - k / 4 * (hi - lo)
        parts.append(f'<line x1="{left}" y1="{yy:.1f}" x2="{left+w}" y2="{yy:.1f}" class="grid"/>')
        parts.append(f'<text x="{left-8}" y="{yy+4:.1f}" class="axis" text-anchor="end">{val:.2f}</text>')
    for i, (name, s) in enumerate(series.items()):
        pts = " ".join(
            f"{x(j):.1f},{y(float(v)):.1f}" for j, v in enumerate(s.reindex(df.index).values) if pd.notna(v)
        )
        parts.append(f'<polyline points="{pts}" fill="none" stroke="{colors[name]}" stroke-width="2.2"/>')
        lx = left + 10 + i * 170
        parts.append(f'<line x1="{lx}" y1="{height-20}" x2="{lx+18}" y2="{height-20}" stroke="{colors[name]}" stroke-width="2.2"/>')
        parts.append(f'<text x="{lx+24}" y="{height-16}" class="legend">{esc(name)}</text>')
    parts.append(f'<text x="{left}" y="{top-8}" class="axis-title">净值（起点=1）</text>')
    parts.append("</svg>")
    return "".join(parts)


def svg_drawdown(series: pd.Series, label: str = "简版-季度", height=200, width=960) -> str:
    vals = np.concatenate(([1.0], (1 + series).to_numpy(dtype=float)))
    nav = np.cumprod(vals)
    dd = nav / np.maximum.accumulate(nav) - 1
    if len(dd) == 0:
        return ""
    lo = float(dd.min())
    left, right, top, bottom = 56, 18, 20, 30
    w, h = width - left - right, height - top - bottom
    n = len(dd)
    points = " ".join(
        f"{left + (i/max(n-1,1))*w:.1f},{top + (1-(float(v)-lo)/(0-lo or 1))*h:.1f}"
        for i, v in enumerate(dd)
    )
    return (
        f'<svg viewBox="0 0 {width} {height}" class="chart">'
        f'<polygon points="{left},{top} {points} {left+w},{top}" fill="#fee2e2"/>'
        f'<polyline points="{points}" fill="none" stroke="#b91c1c" stroke-width="2"/>'
        f'<text x="{left}" y="{top-6}" class="axis-title">回撤（{esc(label)}） 最低 {lo*100:.1f}%</text>'
        f'</svg>'
    )


def _pct(v) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "—"
    return f"{float(v)*100:.2f}%"


def _metrics_table(stats: dict) -> str:
    rows = []
    for name in ("简版-季度", "简版-年度", "60/40", "60/35/5(黄金可得后)", "沪深300"):
        m = (stats.get("full") or {}).get(name)
        if not m:
            continue
        v = (stats.get("valid") or {}).get(name) or {}
        rows.append(
            "<tr>"
            f"<td>{esc(name)}</td><td>{_pct(m.get('cagr'))}</td><td>{_pct(m.get('max_drawdown'))}</td>"
            f"<td>{float(m.get('sharpe', 0)):.2f}</td><td>{float(m.get('calmar', 0)):.2f}</td>"
            f"<td>{_pct(v.get('cagr'))}</td><td>{_pct(v.get('max_drawdown'))}</td></tr>"
        )
    return (
        "<table><thead><tr><th>组合</th><th>全样本年化</th><th>全样本回撤</th><th>Sharpe</th>"
        "<th>Calmar</th><th>验证期年化</th><th>验证期回撤</th></tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table>"
    )


def generate_report(result: dict, stats: dict) -> Path:
    df = result["returns"]
    choice = "简版-季度"
    full = (stats.get("full") or {}).get(choice) or {}
    valid = (stats.get("valid") or {}).get(choice) or {}
    nav = {
        name: (1 + df[name].dropna()).cumprod()
        for name in ("简版-季度", "60/40", "沪深300")
        if name in df.columns
    }
    freq_rows = []
    for label, item in (result.get("freq") or {}).items():
        s = item["returns"]
        cagr = (1 + s).prod() ** (12 / max(len(s), 1)) - 1
        mdd = ((1 + s).cumprod() / (1 + s).cumprod().cummax() - 1).min()
        turnover = item.get("turnover") or []
        avg = float(np.mean([x[1] for x in turnover])) if turnover else 0.0
        freq_rows.append(
            f"<tr><td>{esc(label)}</td><td>{_pct(cagr)}</td><td>{_pct(mdd)}</td><td>{avg*100:.1f}%</td></tr>"
        )

    year_rows = []
    yearly = (1 + df[choice]).groupby(df.index.year).prod() - 1 if choice in df else pd.Series(dtype=float)
    for year, value in yearly.items():
        year_rows.append(f"<tr><td>{year}</td><td>{_pct(value)}</td></tr>")

    attr = stats.get("attribution") or {}
    attr_rows = "".join(
        f"<tr><td>{esc(str(bucket))}</td><td>{_pct(value)}</td></tr>"
        for bucket, value in (attr.get("by_bucket_annualized") or {}).items()
    )
    sens_rows = ""
    for name, item in (stats.get("sensitivity") or {}).items():
        fm = item.get("full") or {}
        vm = item.get("validation") or {}
        sens_rows += (
            f"<tr><td>{esc(str(name))}</td><td>{_pct(fm.get('cagr'))}</td>"
            f"<td>{_pct(fm.get('max_drawdown'))}</td><td>{_pct(vm.get('cagr'))}</td>"
            f"<td>{_pct(vm.get('max_drawdown'))}</td></tr>"
        )

    benchmark_notes = "；".join(str(item) for item in (result.get("benchmark_notes") or []))
    benchmark_note_html = (
        f'<p class="note">{esc(benchmark_notes)}</p>' if benchmark_notes else ""
    )
    sensitivity_notes = "；".join(str(item) for item in (result.get("sensitivity_notes") or []))
    sensitivity_note_html = (
        f'<p class="note">{esc(sensitivity_notes)}</p>' if sensitivity_notes else ""
    )
    html = f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8"><title>回测报告 · 个人投资罗盘</title>
<style>{CSS}</style></head><body>
<header class="hero"><div class="hero-inner">
<div class="eyebrow">PERSONAL INVESTMENT COMPASS · BACKTEST</div>
<h1>回测报告</h1>
<p class="lede">{esc(stats.get('start', '—'))} 至 {esc(stats.get('end', '—'))} ｜ 净费后 ｜ 季度调仓 ｜ 主策略：简版-季度</p>
</div></header>
<div class="wrap">
<div class="kpis">
<div class="kpi"><span>全样本年化</span><b>{_pct(full.get('cagr'))}</b><em>最大回撤 {_pct(full.get('max_drawdown'))}</em></div>
<div class="kpi"><span>全样本 Sharpe</span><b>{float(full.get('sharpe', 0)):.2f}</b><em>Calmar {float(full.get('calmar', 0)):.2f}</em></div>
<div class="kpi"><span>验证期年化</span><b>{_pct(valid.get('cagr'))}</b><em>最大回撤 {_pct(valid.get('max_drawdown'))}</em></div>
<div class="kpi"><span>验证期 Sharpe</span><b>{float(valid.get('sharpe', 0)):.2f}</b><em>Calmar {float(valid.get('calmar', 0)):.2f}</em></div>
</div>
<div class="panel"><h2>指标对照</h2>{_metrics_table(stats)}{benchmark_note_html}</div>
<div class="panel"><h2>净值曲线</h2>{svg_lines(nav)}</div>
<div class="panel"><h2>回撤</h2>{svg_drawdown(df[choice], choice)}</div>
<div class="panel"><h2>调仓频率</h2>
<table><thead><tr><th>频率</th><th>年化</th><th>最大回撤</th><th>年均换手</th></tr></thead>
<tbody>{''.join(freq_rows)}</tbody></table></div>
<div class="panel"><h2>收益归因（算术年化贡献）</h2>
<table><thead><tr><th>桶</th><th>年化贡献</th></tr></thead><tbody>{attr_rows}</tbody></table>
<p class="note">{esc(attr.get("basis", ""))}；费用 {_pct(attr.get("fee"))}，交易成本 {_pct(attr.get("cost"))}。</p></div>
<div class="panel"><h2>敏感性</h2>
<table><thead><tr><th>变体</th><th>全样本年化</th><th>全样本回撤</th><th>验证期年化</th><th>验证期回撤</th></tr></thead>
<tbody>{sens_rows}</tbody></table>
<p class="note">信号滞后与代理调整为对照口径，不进入正式指标。</p>{sensitivity_note_html}</div>
<div class="panel"><h2>年度收益</h2>
<table><thead><tr><th>年份</th><th>收益</th></tr></thead><tbody>{''.join(year_rows)}</tbody></table></div>
<p class="note">回测使用指数总收益与固定费率近似，不代表实盘结果；数据与口径见 <code>数据集说明.md</code>。不构成投资建议。</p>
</div></body></html>"""
    OUTPUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_HTML.write_text(html, encoding="utf-8")
    return OUTPUT_HTML
