# -*- coding: utf-8 -*-
"""生成自包含 HTML 投资仪表盘"""
from __future__ import annotations

import html
import json
from datetime import datetime
from pathlib import Path
from typing import Any

from common import BASE, DATA, OUTPUT_HTML, fmt_money, fmt_pct, read_json

TEMP_CLASS = {
    "低估": "green",
    "偏低": "teal",
    "合理": "amber",
    "偏高": "orange",
    "高估": "red",
}


def esc(x: Any) -> str:
    return html.escape("" if x is None else str(x))


def num(v: Any, digits: int = 1) -> str:
    if v is None:
        return "—"
    try:
        return f"{float(v):.{digits}f}"
    except Exception:
        return "—"


def badge(temp: str) -> str:
    return f'<span class="badge {TEMP_CLASS.get(temp, "amber")}">{esc(temp)}</span>'


def age_days(value: Any) -> int | None:
    """数据截止日距今天数；无法解析时返回 None。"""
    try:
        d = datetime.strptime(str(value)[:10], "%Y-%m-%d").date()
    except (TypeError, ValueError):
        return None
    return (datetime.now().date() - d).days


def pct_cell(v: float | None, kind: str = "pe") -> str:
    if v is None:
        return '<span class="muted">—</span>'
    cls = ""
    if kind == "dy":
        cls = "good" if v >= 70 else ("bad" if v <= 30 else "")
    else:
        cls = "good" if v <= 30 else ("bad" if v >= 70 else "")
    return f'<span class="pct {cls}">{v:.0f}%</span>'


def score_cell(score: float) -> str:
    cls = "green" if score >= 65 else ("amber" if score >= 45 else "red")
    return f'<span class="score {cls}">{score:.0f}</span>'


def cert_cell(score: float) -> str:
    cls = "green" if score >= 65 else ("amber" if score >= 50 else "red")
    return f'<span class="score {cls}">{score:.0f}</span>'


def svg_scatter(resources: list[dict]) -> str:
    w, h = 720, 420
    left, right, top, bottom = 64, 28, 28, 56
    plot_w = w - left - right
    plot_h = h - top - bottom

    def sx(v: float) -> float:
        return left + (max(0, min(100, v)) / 100) * plot_w

    def sy(v: float) -> float:
        return top + (1 - max(0, min(100, v)) / 100) * plot_h

    parts = [
        f'<svg viewBox="0 0 {w} {h}" class="scatter" role="img" aria-label="资源行业 PE/PB 分位四象限">',
        f'<rect x="{left}" y="{top}" width="{plot_w/2:.1f}" height="{plot_h/2:.1f}" class="q-cheap"/>',
        f'<rect x="{left+plot_w/2:.1f}" y="{top}" width="{plot_w/2:.1f}" height="{plot_h/2:.1f}" class="q-warn"/>',
        f'<rect x="{left}" y="{top+plot_h/2:.1f}" width="{plot_w/2:.1f}" height="{plot_h/2:.1f}" class="q-warn"/>',
        f'<rect x="{left+plot_w/2:.1f}" y="{top+plot_h/2:.1f}" width="{plot_w/2:.1f}" height="{plot_h/2:.1f}" class="q-rich"/>',
    ]
    for v in range(0, 101, 25):
        x = sx(v)
        y = sy(v)
        parts.append(f'<line x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{top+plot_h}" class="grid"/>')
        parts.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left+plot_w}" y2="{y:.1f}" class="grid"/>')
        parts.append(f'<text x="{x:.1f}" y="{top+plot_h+22}" class="axis">{v}</text>')
        parts.append(f'<text x="{left-12}" y="{y+4:.1f}" class="axis" text-anchor="end">{v}</text>')
    parts.append(f'<text x="{left+plot_w/2}" y="{h-12}" class="axis-title" text-anchor="middle">PE 十年分位 →（越左越便宜）</text>')
    parts.append(f'<text x="18" y="{top+plot_h/2}" class="axis-title" transform="rotate(-90 18 {top+plot_h/2})" text-anchor="middle">PB 十年分位 →（越下越便宜）</text>')

    # 标签偏移，避免重叠
    offsets = [(10, -10), (10, 18), (-10, -10), (10, -24), (-10, 20), (12, 6)]
    for i, a in enumerate(resources):
        pe_pct = a.get("pe_pct")
        pb_pct = a.get("pb_pct")
        if pe_pct is None or pb_pct is None:
            continue
        x, y = sx(pe_pct), sy(pb_pct)
        cls = "dot-green" if a["score"] >= 60 else ("dot-amber" if a["score"] >= 45 else "dot-red")
        parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="8" class="{cls}"/>')
        dx, dy = offsets[i % len(offsets)]
        anchor = "end" if dx < 0 else "start"
        parts.append(
            f'<text x="{x+dx:.1f}" y="{y+dy:.1f}" class="dot-label" text-anchor="{anchor}">{esc(a["name"])}</text>'
        )
    parts.append("</svg>")
    return "".join(parts)


def render_industry_rows(industries: list[dict]) -> str:
    rows = []
    for a in industries:
        flags = "；".join((a.get("flags", []) + a.get("certainty_flags", []))[:2])
        cap = a.get("certainty_cap", 0.08) * 100
        rows.append(
            f"""
            <tr data-bucket="{esc(a.get('bucket','other'))}" data-score="{a['score']}" data-temp="{esc(a['temperature'])}">
              <td class="name-cell"><strong>{esc(a['name'])}</strong><span class="sub">{esc(a['code'])} · {a.get('history_years',0):.1f}年 · 置信{esc(a.get('confidence','—'))}</span></td>
              <td>{score_cell(a['score'])}</td>
              <td>{a.get('valuation_score', a['score']):.0f}</td>
              <td>{cert_cell(a.get('certainty_score', 50))}<span class="sub">上限 {cap:.0f}%</span></td>
              <td>{badge(a['temperature'])}</td>
              <td>{num(a.get('pe'),1)}</td>
              <td>{pct_cell(a.get('pe_pct'), 'pe')}</td>
              <td>{num(a.get('pb'),2)}</td>
              <td>{pct_cell(a.get('pb_pct'), 'pb')}</td>
              <td>{num(a.get('dy'),2)}%</td>
              <td>{pct_cell(a.get('dy_pct'), 'dy')}</td>
              <td class="action-cell">{esc(a['action'])}{f'<span class="flag">{esc(flags)}</span>' if flags else ''}</td>
            </tr>
            """
        )
    return "".join(rows)


def render_resource_cards(resources: list[dict]) -> str:
    cards = []
    for a in sorted(resources, key=lambda x: x["score"], reverse=True):
        flags = "；".join((a.get("flags", []) + a.get("certainty_flags", []))[:3])
        cap = a.get("certainty_cap", 0.08) * 100
        cards.append(
            f"""
            <article class="res-card">
              <div class="res-head">
                <div><h3>{esc(a['name'])}</h3><span class="sub">{esc(a['code'])} · {esc(a.get('date',''))}</span></div>
                {badge(a['temperature'])}
              </div>
              <div class="res-score">{a['score']:.0f}<span>机会分</span></div>
              <div class="mini-grid">
                <div><label>PE</label><b>{num(a.get('pe'),1)}</b></div>
                <div><label>PB</label><b>{num(a.get('pb'),2)}</b></div>
                <div><label>股息率</label><b>{num(a.get('dy'),2)}%</b></div>
                <div><label>PE分位</label><b>{num(a.get('pe_pct'),0)}%</b></div>
                <div><label>PB分位</label><b>{num(a.get('pb_pct'),0)}%</b></div>
                <div><label>3年价格分位</label><b>{num(a.get('px_pct_36'),0)}%</b></div>
                <div><label>股息分位</label><b>{num(a.get('dy_pct'),0)}%</b></div>
                <div><label>估值分</label><b>{a.get('valuation_score', a['score']):.0f}</b></div>
                <div><label>确定性</label><b>{a.get('certainty_score', 50):.0f}</b></div>
                <div><label>仓位上限</label><b>{cap:.0f}%</b></div>
              </div>
              <p class="res-action">{esc(a['action'])}</p>
              {f'<p class="res-flag">{esc(flags)}</p>' if flags else ''}
            </article>
            """
        )
    return "".join(cards)


def render_bucket_bars(buckets: list[dict]) -> str:
    rows = []
    for b in buckets:
        if b["id"] in ("ai_watch", "gold", "commodity") and b["target"] <= 0:
            continue
        target = b["target"]
        base = b.get("base_config", b["base"])
        adj = b.get("base_adjusted", base)
        adj_txt = f" · 调整后 {adj*100:.1f}%" if abs(adj - base) > 1e-9 else ""
        width = max(0.5, target * 100)
        base_width = max(0.5, base * 100)
        rows.append(
            f"""
            <div class="bar-row">
              <div class="bar-label"><strong>{esc(b['name'])}</strong><span>{target*100:.1f}% <em>基准 {base*100:.0f}%{adj_txt}</em></span></div>
              <div class="bar-track">
                <div class="bar-target" style="width:{width:.1f}%"></div>
                <div class="bar-base" style="left:{base_width:.1f}%"></div>
              </div>
              <div class="bar-score">{b['score']:.0f}<span>估{b['valuation_score']:.0f} · 确{b['certainty_score']:.0f}</span></div>
            </div>
            """
        )
    return "".join(rows)


def render_plan_rows(instruments: list[dict]) -> str:
    rows = []
    order = ["broad", "resources", "value", "dividend", "overseas", "gold", "commodity", "defensive", "ai_watch"]
    instruments = sorted(instruments, key=lambda x: (order.index(x["bucket"]) if x["bucket"] in order else 99, -x["target_weight"]))
    for x in instruments:
        if x["target_weight"] <= 0:
            continue
        quote = x.get("quote") or {}
        price = quote.get("price")
        rows.append(
            f"""
            <tr data-bucket="{esc(x['bucket'])}" data-code="{esc(x['code'])}">
              <td><span class="tag">{esc(x['bucket_name'])}</span></td>
              <td class="name-cell"><strong>{esc(x['name'])}</strong><span class="sub">{esc(x['code'])} · {esc(x.get('otc',''))}</span></td>
              <td>{x['target_weight']*100:.2f}%</td>
              <td class="amt" data-w="{x['target_weight']}">—</td>
              <td class="amt" data-w="{x['target_weight']}" data-kind="first">—</td>
              <td class="amt" data-w="{x['target_weight']}" data-kind="monthly_lump">—</td>
              <td class="amt" data-w="{x['target_weight']}" data-kind="monthly_new">—</td>
              <td class="amt" data-w="{x['target_weight']}" data-kind="monthly_total_first_year">—</td>
              <td>{f'{price:.3f}' if price else '—'}</td>
            </tr>
            """
        )
    return "".join(rows)


def render_rebalance_rows(rebalance: list[dict]) -> str:
    rows = []
    for r in rebalance:
        rows.append(
            f"""
            <tr data-bucket="{esc(r['id'])}" data-tw="{r['target_weight']}">
              <td><strong>{esc(r['name'])}</strong></td>
              <td>{r['target_weight']*100:.1f}%</td>
              <td><input class="hold-input" type="number" min="0" step="1000" value="0" data-bucket="{esc(r['id'])}" /></td>
              <td class="cur-w">—</td>
              <td class="dev">—</td>
              <td class="rebal-action">—</td>
              <td class="rebal-amount">—</td>
            </tr>
            """
        )
    return "".join(rows)


def _report_table(headers: list[str], rows: list[list[str]], cls: str = "data-table") -> str:
    head = "".join(f"<th>{esc(h)}</th>" for h in headers)
    body = "".join(
        "<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>" for row in rows
    )
    return f'<table class="{cls}"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>'


def _report_pct(v: Any, digits: int = 1) -> str:
    try:
        return fmt_pct(float(v), digits) if v is not None else "—"
    except Exception:
        return "—"


def _report_num(v: Any, digits: int = 2) -> str:
    try:
        return f"{float(v):.{digits}f}" if v is not None else "—"
    except Exception:
        return "—"


def artifact_issues(data: dict, analysis: dict, config: dict) -> list[str]:
    """判断产物是否与当前配置/分析同源；返回人类可读的问题列表。"""
    if not data:
        return ["尚未生成"]
    issues: list[str] = []
    current_ver = str((config.get("meta") or {}).get("version", ""))
    ver = str(data.get("config_version", "") or "")
    if not ver:
        issues.append("缺少 config_version（旧产物）")
    elif current_ver and ver != current_ver:
        issues.append(f"基于旧配置 v{ver}")
    as_of = str(data.get("data_as_of", "") or "")[:10]
    ref = str((analysis.get("as_of") or {}).get("cs", "") or "")[:10]
    if as_of and ref and as_of < ref:
        issues.append(f"数据截止 {as_of}，早于本次分析 {ref}")
    gen = str(data.get("generated_at", "") or "")
    ref_gen = str(analysis.get("generated_at", "") or "")
    if gen and ref_gen and gen < ref_gen:
        issues.append("生成时间早于本次分析")
    return issues


def staleness_banner(analysis: dict, config: dict) -> str:
    specs = [
        ("主回测", "backtest_results.json"),
        ("长周期", "long_backtest_results.json"),
        ("压力测试", "stress_2007_results.json"),
        ("尽调", "diagnostics_results.json"),
        ("主题策略", "theme_erp_results.json"),
        ("卫星规则", "satellite_rules_results.json"),
        ("择时研究", "timing_research_results.json"),
        ("成本对照", "cost_comparison_results.json"),
    ]
    rows = []
    for label, fname in specs:
        data = read_json(DATA / fname, {}) or {}
        issues = artifact_issues(data, analysis, config)
        if issues:
            rows.append(f"<li><b>{esc(label)}</b>：{esc('；'.join(issues))}</li>")
    if not rows:
        return ""
    return (
        '<div class="callout" style="border-left-color:#b91c1c;background:#fef2f2">'
        "<b>产物新鲜度提示</b><ul>" + "".join(rows) + "</ul>"
        "<p class=\"note\">这些结果不会在 <code>update</code> 中自动刷新。请运行 "
        "<code>python -X utf8 invest_system/run.py all</code> 生成同源结果；"
        "在此之前，相关页签的数字仅作历史参考。</p></div>"
    )


def render_validation_panel(analysis: dict | None = None, config: dict | None = None) -> str:
    """把回测、长周期、压力测试和尽调压缩成一个标签页。"""
    analysis = analysis or {}
    config = config or {}
    bs = staleness_banner(analysis, config)
    bt = read_json(DATA / "backtest_results.json", {}) or {}
    lb = read_json(DATA / "long_backtest_results.json", {}) or {}
    st = read_json(DATA / "stress_2007_results.json", {}) or {}
    dg = read_json(DATA / "diagnostics_results.json", {}) or {}

    bt_choice = bt.get("choice") or "主策略"
    bt_full = bt.get("full_metrics") or {}
    bt_valid = bt.get("validation_metrics") or {}
    lb_metrics = lb.get("metrics") or {}
    lb_periods = lb.get("periods") or {}
    lb_yearly = lb.get("yearly") or {}
    lb_dd = lb.get("drawdown") or {}
    dg_metrics = dg.get("metrics") or {}
    attr = dg.get("attribution") or {}
    monitor = dg.get("monitor") or {}

    choice_full = bt_full.get(bt_choice, {}) or {}
    choice_valid = bt_valid.get(bt_choice, {}) or {}
    long_strategy = lb_metrics.get("strategy", {}) or {}

    kpis = f"""
    <div class="kpis">
      <div class="kpi"><span>主回测年化</span><b>{_report_pct(choice_full.get('cagr'))}</b><em>{esc(bt.get('start','2011'))}–{esc(bt.get('end','2026'))}</em></div>
      <div class="kpi"><span>主回测最大回撤</span><b>{_report_pct(choice_full.get('max_drawdown'))}</b><em>Sharpe {_report_num(choice_full.get('sharpe'))}</em></div>
      <div class="kpi"><span>验证期年化</span><b>{_report_pct(choice_valid.get('cagr'))}</b><em>2019 起样本外</em></div>
      <div class="kpi"><span>验证期最大回撤</span><b>{_report_pct(choice_valid.get('max_drawdown'))}</b><em>Calmar {_report_num(choice_valid.get('calmar'))}</em></div>
      <div class="kpi"><span>长周期年化</span><b>{_report_pct(long_strategy.get('cagr'))}</b><em>2007–2026</em></div>
      <div class="kpi"><span>长周期最大回撤</span><b>{_report_pct(long_strategy.get('max_drawdown'))}</b><em>Sharpe {_report_num(long_strategy.get('sharpe'))}</em></div>
      <div class="kpi"><span>七因子 α</span><b>{_report_pct(attr.get('alpha'), 2)}</b><em>t={_report_num(attr.get('alpha_t'))}，R²={_report_num(attr.get('r2'))}</em></div>
      <div class="kpi"><span>当前回撤</span><b>{_report_pct(monitor.get('current_drawdown'))}</b><em>36 个月滚动 Sharpe {_report_num(monitor.get('roll_sharpe_last'))}</em></div>
    </div>
    """

    main_rows = []
    for key, label in ((bt_choice, bt_choice), ("60/35/5", "60/35/5"), ("沪深300", "沪深300")):
        fm = bt_full.get(key, {}) or {}
        vm = bt_valid.get(key, {}) or {}
        main_rows.append([
            esc(label), _report_pct(fm.get("cagr")), _report_pct(fm.get("max_drawdown")),
            _report_num(fm.get("sharpe")), _report_num(fm.get("calmar")), _report_pct(vm.get("cagr")),
        ])
    main_table = _report_table(
        ["方案", "年化", "最大回撤", "Sharpe", "Calmar", "验证期年化"], main_rows
    )

    long_rows = []
    for key, label in (
        ("strategy", "ERP 策略"),
        ("bench_60_35_5", "60/35/5"),
        ("hs300", "沪深300"),
        ("static_current", "当前静态配置"),
    ):
        m = lb_metrics.get(key, {}) or {}
        long_rows.append([
            esc(label), _report_pct(m.get("cagr")), _report_pct(m.get("max_drawdown")),
            _report_num(m.get("sharpe")), _report_num(m.get("calmar")), _report_pct(m.get("total_return")),
        ])
    long_table = _report_table(
        ["方案", "年化", "最大回撤", "Sharpe", "Calmar", "累计收益"], long_rows
    )

    period_rows = []
    for name, p in lb_periods.items():
        s = (p or {}).get("strategy", {}) or {}
        b = (p or {}).get("bench", {}) or {}
        h = (p or {}).get("hs300", {}) or {}
        period_rows.append([
            esc(name), _report_pct(s.get("cagr")), _report_pct(s.get("max_drawdown")),
            _report_pct(b.get("cagr")), _report_pct(b.get("max_drawdown")),
            _report_pct(h.get("cagr")), _report_pct(h.get("max_drawdown")),
        ])
    period_table = _report_table(
        ["区间", "策略年化", "策略回撤", "60/35/5 年化", "60/35/5 回撤", "沪深300 年化", "沪深300 回撤"],
        period_rows,
    )

    stress_rows = []
    y08 = lb_yearly.get("2008", {}) or {}
    if y08:
        stress_rows.append([
            "2008 金融危机", _report_pct(y08.get("strategy")), _report_pct((lb_dd.get("strategy") or {}).get("dd")),
            _report_pct(y08.get("bench")), _report_pct((lb_dd.get("bench") or {}).get("dd")),
            _report_pct(y08.get("hs300")), _report_pct((lb_dd.get("hs300") or {}).get("dd")),
        ])
    for row in dg.get("stress") or []:
        stress_rows.append([esc(str(c)) for c in row])
    stress_table = _report_table(
        ["区间", "策略收益", "策略回撤", "60/35/5 收益", "60/35/5 回撤", "沪深300 收益", "沪深300 回撤"],
        stress_rows,
    )

    factor_rows = []
    betas = attr.get("betas") or {}
    tvals = attr.get("t") or {}
    for factor, beta in sorted(betas.items(), key=lambda kv: -abs(float(kv[1]))):
        factor_rows.append([esc(factor), f"{float(beta):.2f}", _report_num(tvals.get(factor))])
    factor_table = _report_table(["因子", "Beta", "t"], factor_rows)

    sens_rows = []
    for r in dg.get("sensitivity") or []:
        sens_rows.append([
            esc(str(r.get("name", ""))), _report_pct(r.get("cagr")), _report_pct(r.get("dd")),
            _report_num(r.get("sharpe")), _report_num(r.get("calmar")), _report_num(r.get("vcalmar")),
        ])
    sens_table = _report_table(
        ["方案", "年化", "最大回撤", "Sharpe", "Calmar", "验证 Calmar"], sens_rows
    )

    cost_rows = [[esc(str(c)) for c in row] for row in (dg.get("cost") or [])]
    cost_table = _report_table(["假设", "毛收益", "估算净收益", "成本拖累"], cost_rows)

    turnover = dg.get("turnover")
    monitor_html = (
        f"<p class=\"note\">年换手约 {_report_pct(turnover, 0)}；当前回撤 {_report_pct(monitor.get('current_drawdown'))}；"
        f"最近 36 个月滚动 Sharpe 当前 {_report_num(monitor.get('roll_sharpe_last'))}，"
        f"区间 {_report_num(monitor.get('roll_sharpe_min'))} ~ {_report_num(monitor.get('roll_sharpe_max'))}。</p>"
    ) if monitor else '<p class="note">监控数据尚未生成。</p>'

    generated = []
    for label, d in (("主回测", bt), ("长周期", lb), ("压力", st), ("尽调", dg)):
        if d.get("generated_at"):
            generated.append(f"{label} {esc(d['generated_at'])}")
    gen_note = " · ".join(generated) if generated else "尚未生成回测/尽调摘要"

    return f"""
<div class="tab-panel" id="panel-validation" data-tab="validation">
<section id="validation" class="section">
  <div class="section-head">
    <div><span class="kicker">10 / VALIDATION</span><h2>回测、压力与尽调</h2></div>
  </div>
  {bs}
  <p class="lede">把原先分散的 4 份报告压缩成一页：主回测、长周期、压力区间、收益归因、参数与成本敏感性。完整报告已移入 <b>归档/旧报告/</b>，本页只保留会影响决策的结论。</p>
  {kpis}
  <div class="two-col">
    <div class="panel"><h3>主回测 2011–2026</h3>{main_table}<p class="note">主策略为 {esc(bt_choice)}；验证期从 2019 年开始，只作样本外检查。</p></div>
    <div class="panel"><h3>长周期 2007–2026</h3>{long_table}<p class="note">长周期含 2008 金融危机；策略回撤显著低于 60/35/5 与沪深300。</p></div>
  </div>
  <div class="panel"><h3>分区间表现</h3>{period_table}</div>
  <div class="two-col">
    <div class="panel"><h3>压力区间</h3>{stress_table}<p class="note">2008 行用年度收益与全期最大回撤近似；其余区间从区间起点净值 1.0 起算。</p></div>
    <div class="panel"><h3>七因子归因</h3><p class="note">α {_report_pct(attr.get('alpha'), 2)}/年，t={_report_num(attr.get('alpha_t'))}，R²={_report_num(attr.get('r2'))}，样本 {esc(str(attr.get('n','—')))} 个月。t&lt;2 说明 α 不显著，收益主要来自 β/因子配置。</p>{factor_table}</div>
  </div>
  <div class="two-col">
    <div class="panel"><h3>参数敏感性</h3>{sens_table}<p class="note">ERP 仓位 ×0.9/1.0/1.1、红利 22/26/30%、黄金 0/3/5% 的结果差异不大，结论对参数不敏感。</p></div>
    <div class="panel"><h3>成本与监控</h3>{cost_table}{monitor_html}<p class="note">回测已扣持有费和单边 0.1% 交易成本；成本升到单边 0.4% 时年化拖累约 0.2 个百分点。</p></div>
  </div>
  <div class="panel"><h3>结论与局限</h3>
    <p>主回测年化 {_report_pct(choice_full.get('cagr'))}、最大回撤 {_report_pct(choice_full.get('max_drawdown'))}；长周期年化 {_report_pct(long_strategy.get('cagr'))}、最大回撤 {_report_pct(long_strategy.get('max_drawdown'))}。2008 年策略 {_report_pct(y08.get('strategy'))}，同期沪深300 {_report_pct(y08.get('hs300'))}。七因子 α {_report_pct(attr.get('alpha'), 2)}/年、t={_report_num(attr.get('alpha_t'))}，不显著，本质是 β+因子配置。</p>
    <p class="note">局限：样本 2011–2026、单一市场；早期黄金/海外用代理数据；无独立风控。完整报告与明细见 归档/旧报告/。摘要生成时间：{gen_note}。</p>
  </div>
  <div class="panel source-panel">
    <h3>报告归档</h3>
    <p>原来的《回测报告》《长周期回测》《长周期压力测试》《机构化尽调报告》已移到 <b>归档/旧报告/</b>，不再放在根目录；本页由同一批 JSON 摘要自动生成。回测/压力/尽调摘要需在数据更新后运行对应脚本刷新，仪表盘只负责读取 JSON。</p>
  </div>
</section>
</div>
"""


def _metric_row(source: str, name: str, data: dict, note: str = "") -> list[str]:
    if not data:
        return [esc(source), esc(name), "—", "—", "—", "—", esc(note)]
    cagr = data.get("cagr")
    mdd = data.get("mdd", data.get("max_drawdown"))
    return [
        esc(source), esc(name), _report_pct(cagr), _report_pct(mdd),
        _report_num(data.get("sharpe")), _report_num(data.get("calmar")), esc(note),
    ]


def render_research_panel(analysis: dict, config: dict) -> str:
    """策略研究页签：把 theme / satellite / timing / cost 放在同一张可比表里。"""
    analysis = analysis or {}
    config = config or {}
    theme = read_json(DATA / "theme_erp_results.json", {}) or {}
    sat = read_json(DATA / "satellite_rules_results.json", {}) or {}
    timing = read_json(DATA / "timing_research_results.json", {}) or {}
    cost = read_json(DATA / "cost_comparison_results.json", {}) or {}

    rows: list[list[str]] = []
    if theme:
        rows.append(_metric_row("主题策略", "行业主题 ETF + ERP", theme.get("main") or {}, "90% 行业卫星 + 10% 红利"))
        rows.append(_metric_row("主题策略", "同平均仓位静态", theme.get("static") or {}, "全行业等权对照"))
        rows.append(_metric_row("主题策略", "60/40 基准", theme.get("benchmark") or {}, "60% 沪深300 + 40% 防御"))
    if sat:
        labels = {"valuation": "纯估值分位（现状做法）", "gate": "估值门槛（≤35%）", "gate_ex": "门槛+盈利排除"}
        for key, label in labels.items():
            rows.append(_metric_row("卫星规则", label, (sat.get("arms") or {}).get(key) or {}, "卫星合计≤10%，单只≤5%"))
        rows.append(_metric_row("卫星规则", "现有 ERP 动态策略", sat.get("current") or {}, "主基线同口径"))
    main_timing = (timing.get("main") or {}).get("2011-2026") or {}
    if main_timing:
        for name in (
            "v3.2 基线（季度）",
            "仅估值门控 ERP<4.5 减15pp（季末）",
            "仅估值门控 ERP<4.5 减20pp（季末）",
            "仅估值门控 ERP<4.5 减30pp（季末）",
        ):
            item = main_timing.get(name)
            if item:
                rows.append(_metric_row("择时研究", name, item.get("full") or {}, "月频/季末风险开关"))
    if cost:
        for key, label in (("static", "静态 80/20"), ("erp", "静态 + ERP"), ("industry", "行业轮动 + ERP")):
            arm = (cost.get("arms") or {}).get(key) or {}
            rows.append(_metric_row("成本对照", label, arm.get("net") or {}, "按资产类别计费与单边成本"))
    table = _report_table(["来源", "方案", "年化", "最大回撤", "Sharpe", "Calmar", "说明"], rows) if rows else '<p class="note">尚未生成策略研究结果。</p>'

    latest_theme = theme.get("latest") or {}
    theme_picks = "、".join(latest_theme.get("picks") or []) or "—"
    sat_items = (sat.get("contribution") or {}).get("items") or []
    sat_txt = "；".join(
        f"{esc(str(x.get('bucket')))} {_report_pct(x.get('contribution'), 2)}（权重 {_report_pct(x.get('share'), 1)}）"
        for x in sat_items[:6]
    ) or "—"
    cur = timing.get("current") or {}
    timing_txt = (
        f"ERP {_report_num(cur.get('erp'), 2)}%，10Y-2Y {_report_num(cur.get('term'), 2)}pp；"
        f"沪深300 {'低于' if cur.get('trend12') else '高于'} 12 月均线；"
        f"趋势+估值门控 {'触发' if cur.get('trend12_gate4') else '未触发'}。"
    ) if cur else "—"
    conclusion = [str(x).replace("**", "").strip() for x in (timing.get("conclusion") or []) if str(x).strip()]
    conclusion_html = "".join(f"<li>{esc(x)}</li>" for x in conclusion[:4]) or "<li>尚未生成。</li>"

    return f"""
<div class="tab-panel" id="panel-research" data-tab="research">
<section id="research" class="section">
  <div class="section-head">
    <div><span class="kicker">11 / RESEARCH</span><h2>策略研究：候选方案与主策略同口径对比</h2></div>
  </div>
  {staleness_banner(analysis, config)}
  <p class="lede">这里汇总 theme / satellite / timing / cost 四个研究脚本的结果。所有方案使用同一份数据面板、同一费用口径；研究结果只用于判断是否值得替换主策略，不自动进入配置。</p>
  <div class="panel table-panel">
    <table class="data-table">
      <thead><tr><th>来源</th><th>方案</th><th>年化</th><th>最大回撤</th><th>Sharpe</th><th>Calmar</th><th>说明</th></tr></thead>
      <tbody>{''.join('<tr>' + ''.join(f'<td>{c}</td>' for c in r) + '</tr>' for r in rows)}</tbody>
    </table>
  </div>
  <div class="two-col">
    <div class="panel">
      <h3>主题策略最新持仓</h3>
      <p class="note">调仓日 {esc(latest_theme.get('date', '—'))}；ERP {_report_num(latest_theme.get('erp'), 2)}%，权益 {_report_pct(latest_theme.get('equity'), 1)}。</p>
      <p>{theme_picks}</p>
    </div>
    <div class="panel">
      <h3>卫星规则贡献拆解</h3>
      <p class="note">现有 ERP 动态策略的算术收益贡献。</p>
      <p>{sat_txt}</p>
    </div>
  </div>
  <div class="panel">
    <h3>择时研究当前状态</h3>
    <p class="note">{timing_txt}</p>
    <ul class="plain-list">{conclusion_html}</ul>
  </div>
  <div class="panel source-panel">
    <h3>结果来源</h3>
    <p>theme_erp_results.json / satellite_rules_results.json / timing_research_results.json / cost_comparison_results.json。研究结果需运行 <code>run.py research</code> 刷新；如配置或数据已更新，顶部会提示过期。</p>
  </div>
</section>
</div>
"""


def generate(analysis: dict, config: dict) -> Path:
    treasury = analysis["treasury"]
    overall = analysis["overall_score"]
    overall_v = analysis.get("overall_valuation", overall)
    overall_c = analysis.get("overall_certainty", 50)
    equity = analysis["equity_target"]
    defensive = analysis["defensive_target"]
    gold = analysis["gold_target"]
    erp = analysis.get("erp")
    commodity = next((b.get("target", 0) for b in analysis.get("buckets", []) if b.get("id") == "commodity"), 0.0)
    rules = analysis.get("rules", {})
    max_eq = float(rules.get("max_equity", 0.7))
    min_eq = float(rules.get("min_equity", 0.0))
    max_ind = float(rules.get("max_industry_etf", 0.15))
    max_broad = float(rules.get("max_broad", 0.3))
    erp_bands = rules.get("erp_bands", [])
    erp_cap = max((float(w) for _, w in erp_bands), default=max_eq)
    extra_bits = []
    if gold > 0:
        extra_bits.append(f"{gold*100:.0f}% 黄金")
    if commodity > 0:
        extra_bits.append(f"{commodity*100:.0f}% 豆粕")
    extra_txt = "加 " + "、".join(extra_bits) if extra_bits else "不配置黄金/豆粕"
    nonfixed_cap = erp_cap + gold + commodity
    lede = (
        f"ERP（1/PE − 10Y国债）决定权益总仓位，硬上限 {max_eq*100:.0f}%、硬下限 {min_eq*100:.0f}%；"
        f"当前{extra_txt}，非固收上限 {nonfixed_cap*100:.0f}%。红利低波 26% 为核心，行业卫星 13%，"
        f"价值桶医药/食品饮料各半，季度调仓；机会分只作机会温度参考。"
    )
    erp_rows = []
    for th, w in erp_bands:
        label = f"ERP &lt; 0%" if float(th) < 0 else f"ERP ≥ {float(th):.1f}%"
        erp_rows.append(f"<tr><td>{label}</td><td>{float(w)*100:.1f}%</td></tr>")
    erp_table = "".join(erp_rows)
    if erp is not None:
        signal_label = "ERP 权益信号"
        signal_value = f"{erp:.2f}%"
        signal_note = f"权益 {equity*100:.0f}% · 非固收 {(equity+commodity+gold)*100:.0f}%"
    else:
        signal_label = "整体机会温度"
        signal_value = f"{overall:.0f}"
        signal_note = f"估值 {overall_v:.0f} · 确定性 {overall_c:.0f} · {analysis['overall_temperature']}"
    industries = analysis["industries"]
    resources = [a for a in industries if a.get("bucket") == "resources"]
    ai_assets = analysis.get("ai_assets", [])
    buckets = analysis["buckets"]
    instruments = analysis["instruments"]
    rebalance = analysis["rebalance"]
    summary = analysis.get("summary", [])
    as_of = analysis.get("as_of", {})
    ages = {k: age_days(as_of.get(k)) for k in ("sw", "cs", "treasury")}

    def asof_span(key: str, label: str) -> str:
        age = ages[key]
        if age is None:
            return f'<span>{label} —</span>'
        cls = ' class="stale"' if age > 10 else ""
        return f'<span{cls}>{label} {esc(as_of.get(key, "—"))}（{age} 天前）</span>'

    asof_spans = (
        asof_span("sw", "申万行业")
        + asof_span("cs", "中证指数")
        + asof_span("treasury", f"10Y 国债 {treasury:.2f}%")
    )
    stale_days = max((a for a in ages.values() if a is not None), default=None)
    stale_note = (
        f" · <b>数据已过期 {stale_days} 天，请先更新</b>"
        if stale_days is not None and stale_days > 10
        else ""
    )
    bt = read_json(DATA / "backtest_results.json", {})
    bt_choice = bt.get("choice", "简版-季度")
    bt_m = (bt.get("full_metrics") or {}).get(bt_choice, {})
    if bt_m:
        bt_valid = (bt.get("validation_metrics") or {}).get(bt_choice, {})
        bt_note = (
            f"回测 {bt.get('start','—')} ~ {bt.get('end','—')}（净费后，{bt_choice}）：年化 {bt_m.get('cagr',0)*100:.1f}%，"
            f"最大回撤 {bt_m.get('max_drawdown',0)*100:.1f}%；验证期年化 {bt_valid.get('cagr',0)*100:.1f}%。"
        )
    else:
        bt_note = "尚未生成回测报告。"

    # 把 ETF 行情合并进 instruments
    quotes = analysis.get("etf_quotes", {})
    for x in instruments:
        key = f"{x.get('market','sh')}{x['code']}"
        x["quote"] = quotes.get(key, {})

    scatter = svg_scatter(resources)
    industry_rows = render_industry_rows(industries)
    resource_cards = render_resource_cards(resources)
    bucket_bars = render_bucket_bars(buckets)
    plan_rows = render_plan_rows(instruments)
    rebalance_rows = render_rebalance_rows(rebalance)

    bucket_table_rows = []
    for b in buckets:
        if b["id"] in ("ai_watch", "gold", "commodity") and b["target"] <= 0:
            continue
        bucket_table_rows.append(
            f"""
            <tr data-bucket="{esc(b['id'])}">
              <td><strong>{esc(b['name'])}</strong></td>
              <td>{b.get('base_config', b['base'])*100:.0f}%</td>
              <td>{b.get('base_adjusted', b['base'])*100:.1f}%</td>
              <td>{b['target']*100:.1f}%</td>
              <td class="amt" data-w="{b['target']}">—</td>
              <td class="amt" data-w="{b['target']}" data-kind="monthly_new">—</td>
              <td>{b['valuation_score']:.0f}</td>
              <td>{cert_cell(b['certainty_score'])}</td>
              <td>{score_cell(b['score'])}</td>
              <td>{badge(b['temperature'])}</td>
            </tr>
            """
        )

    ai_rows = []
    for a in ai_assets:
        ai_rows.append(
            f"""
            <tr>
              <td><strong>{esc(a['name'])}</strong><span class="sub">{esc(a['code'])}</span></td>
              <td>{score_cell(a['score'])}</td>
              <td>{a.get('valuation_score', a['score']):.0f}</td>
              <td>{cert_cell(a.get('certainty_score', 50))}</td>
              <td>{num(a.get('pe'),1)}</td>
              <td>{pct_cell(a.get('pe_pct'), 'pe')}</td>
              <td>{num(a.get('pb'),2)}</td>
              <td>{pct_cell(a.get('pb_pct'), 'pb')}</td>
              <td>{num(a.get('dy'),2)}%</td>
              <td>{badge(a['temperature'])}</td>
            </tr>
            """
        )

    ai_lookup = {a["name"]: a for a in ai_assets}

    def ai_metric(name: str, key: str, digits: int = 0) -> str:
        v = ai_lookup.get(name, {}).get(key)
        return f"{v:.{digits}f}" if v is not None else "—"

    ai_pb_elec = ai_metric("电子", "pb_pct")
    ai_pb_comm = ai_metric("通信", "pb_pct")
    ai_pe_star = ai_metric("科创50", "pe", 1)

    index_rows = []
    for a in analysis.get("indices", []):
        if a["name"] in ("科创50", "半导体"):
            continue
        dy = a.get("dy")
        spread = (dy - treasury) if dy is not None else None
        index_rows.append(
            f"""
            <tr>
              <td><strong>{esc(a['name'])}</strong><span class="sub">{esc(a['code'])}</span></td>
              <td>{num(a.get('pe'), 1)}</td>
              <td>{pct_cell(a.get('pe_pct'), 'pe')}</td>
              <td>{num(dy, 2)}%</td>
              <td>{num(spread, 2)}%</td>
              <td>{a.get('valuation_score', a['score']):.0f}</td>
              <td>{a.get('certainty_score', 60):.0f}</td>
              <td>{score_cell(a['score'])}</td>
              <td>{badge(a['temperature'])}</td>
            </tr>
            """
        )

    summary_html = "".join(f"<li>{esc(s)}</li>" for s in summary)
    ai_rules = "".join(f"<li>{esc(s)}</li>" for s in analysis["rules"].get("ai_entry_rules", []))
    sell_rules = "".join(f"<li>{esc(s)}</li>" for s in analysis["rules"].get("sell_rules", []))

    data_json = json.dumps(analysis, ensure_ascii=False).replace("</", "<\\/")

    html_doc = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta http-equiv="Cache-Control" content="no-cache, no-store, must-revalidate">
<meta http-equiv="Pragma" content="no-cache">
<meta http-equiv="Expires" content="0">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>个人投资罗盘 · {esc(as_of.get('sw',''))}</title>
<style>
{CSS}
</style>
</head>
<body>
<header class="hero">
  <div class="hero-inner">
    <div class="eyebrow">PERSONAL INVESTMENT COMPASS · V{esc(config.get('meta',{}).get('version','4.0'))} SIMPLE</div>
    <h1>个人投资罗盘</h1>
    <p class="lede">{lede}</p>
    <div class="hero-meta">
      {asof_spans}
      <span><a href="#validation" style="color:inherit;text-decoration:underline">回测与尽调</a></span>
    </div>
  </div>
</header>

<nav class="tabs">
  <div class="tab-buttons">
    <button class="tab active" data-tab="overview">总览</button>
    <button class="tab" data-tab="industries">行业</button>
    <button class="tab" data-tab="sector">行业研判</button>
    <button class="tab" data-tab="resources">资源与AI</button>
    <button class="tab" data-tab="allocation">配置与执行</button>
    <button class="tab" data-tab="rebalance">再平衡与规则</button>
    <button class="tab" data-tab="validation">验证与尽调</button>
    <button class="tab" data-tab="research">策略研究</button>
  </div>
  <div class="tab-inputs">
    <label>本金<input id="capital" type="number" min="0" step="10000" value="{int(config['profile'].get('capital',100000))}"></label>
    <label>月结余<input id="monthly" type="number" min="0" step="1000" value="{int(config['profile'].get('monthly',5000))}"></label>
  </div>
</nav>

<main class="wrap">

<div class="tab-panel active" id="panel-overview" data-tab="overview">
<section id="overview" class="section">
  <div class="section-head">
    <div><span class="kicker">01 / OVERVIEW</span><h2>先看结论</h2></div>
  </div>

  <div class="kpis">
    <div class="kpi"><span>{signal_label}</span><b>{signal_value}</b><em>{signal_note}</em></div>
    <div class="kpi"><span>权益目标</span><b>{equity*100:.0f}%</b><em>宽基 / 资源 / 价值 / 海外</em></div>
    <div class="kpi"><span>{'防御 + 黄金' if gold > 0 else '防御仓'}</span><b>{(defensive+gold)*100:.0f}%</b><em>短债/货币 {defensive*100:.0f}%{f' · 黄金 {gold*100:.0f}%' if gold > 0 else ''}</em></div>
    <div class="kpi"><span>10 年国债</span><b>{treasury:.2f}%</b><em>票息偏薄，仍是弹药</em></div>
  </div>

  <div class="callout">
    <h3>当前结论</h3>
    <ul>{summary_html}</ul>
  </div>

  <div class="two-col">
    <div class="panel">
      <h3>配置骨架</h3>
      <div class="bars">{bucket_bars}</div>
    </div>
    <div class="panel">
      <h3>执行节奏</h3>
      <div class="rhythm">
        <div><b>1</b><span>首月先把防御与固定权益仓打底</span></div>
        <div><b>2</b><span>存量分 12 个月，按目标权重机械买入</span></div>
        <div><b>3</b><span>每月结余按同一权重定投，优先补低配</span></div>
        <div><b>4</b><span>每季度看估值定总仓位，偏离 ±5pp 再平衡</span></div>
      </div>
      <p class="note">预计压力回撤约 <b>{equity*40:.0f}%</b>（按权益 40% 下跌估算），落在你的 30% 上限以内。</p>
      <p class="note">{bt_note} <a href="#validation">查看回测与尽调</a></p>
    </div>
  </div>
</section>
</div>

<div class="tab-panel" id="panel-industries" data-tab="industries">
<section id="industries" class="section">
  <div class="section-head">
    <div><span class="kicker">02 / INDUSTRIES</span><h2>31 个一级行业估值全景</h2></div>
    <div class="filters">
      <button class="chip active" data-filter="all">全部</button>
      <button class="chip" data-filter="resources">资源</button>
      <button class="chip" data-filter="value">低估值</button>
      <button class="chip" data-filter="ai_watch">AI/科技</button>
      <button class="chip" data-filter="cheap">低估</button>
      <button class="chip" data-filter="rich">高估</button>
    </div>
  </div>
  <div class="panel table-panel">
    <table class="data-table" id="industryTable">
      <thead>
        <tr>
          <th>行业</th><th>机会分</th><th>估值</th><th>确定性</th><th>机会温度</th><th>PE</th><th>PE分位</th><th>PB</th><th>PB分位</th><th>股息率</th><th>股息分位</th><th>建议</th>
        </tr>
      </thead>
      <tbody>{industry_rows}</tbody>
    </table>
  </div>
  <p class="note">分位越低越便宜；股息分位越高越有吸引力。确定性决定单行业上限；历史不足 5 年的行业，估值和确定性都会向 50 分收缩。此表是全市场筛选，不等于全部买入，实际组合只取桶内成员。</p>
</section>
</div>

<div class="tab-panel" id="panel-sector" data-tab="sector">
<section id="sector" class="section">
  <div class="section-head">
    <div><span class="kicker">03 / SECTOR CHECK</span><h2>行业研判：贵不贵、安不安全、有没有增长</h2></div>
    <div class="filters" id="sectorFilters">
      <button class="chip active" data-verdict="all">全部</button>
      <button class="chip" data-verdict="priority">优先配置</button>
      <button class="chip" data-verdict="watch">逢低关注</button>
      <button class="chip" data-verdict="neutral">中性观察</button>
      <button class="chip" data-verdict="avoid">偏贵暂缓</button>
    </div>
  </div>
  <div class="kpis" id="sectorKpis"></div>
  <div class="callout">
    <h3>三个问题，一张表看完</h3>
    <ul>
      <li><b>贵不贵：</b>看估值分与 PE/PB 十年分位。分位越低越便宜；估值分越高，说明当前价格相对历史越友好。</li>
      <li><b>现在买入安不安全：</b>看确定性（ROE 5 年均水平、盈利波动、股息稳定性）与股息安全垫（股息率 − 10Y 国债 {treasury:.2f}%）。安全垫越厚、确定性越高，下跌时越有底气。</li>
      <li><b>买入后有没有增长潜力：</b>看近 5 年盈利增速与 ROE 水平。增长分把两者合成一个 0–100 的参考值，高增长不等于一定上涨。</li>
      <li><b>结论只作筛选：</b>行业仓位仍受确定性上限约束（高 15% / 中 8% / 低 4%），实际组合只取桶内成员，不按单行业分位做轮动。</li>
    </ul>
  </div>
  <div class="quad-grid" id="sectorQuadrants"></div>
  <div class="panel table-panel">
    <table class="data-table" id="sectorTable">
      <thead>
        <tr><th>行业</th><th>研判</th><th>机会温度</th><th>机会分</th><th>估值分</th><th>PE</th><th>PE分位</th><th>PB分位</th><th>股息率</th><th>安全垫</th><th>确定性</th><th>5年盈利增速</th><th>ROE（5年均）</th><th>增长潜力</th></tr>
      </thead>
      <tbody></tbody>
    </table>
  </div>
  <p class="note">估值分/机会分/确定性直接来自 invest_system 的 analysis.json；机会温度由机会分映射，不等同于估值高低；安全垫 = 股息率 − 10Y 国债；增长分 = 50 + 5年盈利增速×150 +（ROE − 8%）×200，截断在 0–100，仅作横向比较。数据为申万一级行业月度估值与近 5 年财务代理，不构成投资建议。</p>
</section>
</div>

<div class="tab-panel" id="panel-resources" data-tab="resources">
<section id="resources" class="section">
  <div class="section-head">
    <div><span class="kicker">04 / RESOURCES</span><h2>资源不是一块铁板</h2></div>
    <p class="section-desc">同样是“资源”，有色/化工/钢铁与煤炭/石油的估值位置和确定性完全不同。用 PE/PB/股息 + 行业确定性拆开看。</p>
  </div>
  <div class="res-grid">{resource_cards}</div>
  <p class="note">3 年价格分位只用于判断周期位置：高位（&gt;80%）不追、已有收益可分批兑现；低位（&lt;20%）且机会分 &gt;60 才分批加仓。最终动作仍以机会分为主，避免把周期做成永久高配。</p>
  <div class="panel scatter-panel">
    <div class="scatter-head">
      <h3>资源行业四象限</h3>
      <p>左下：PE、PB 双低，优先；右上：双高，回避；左上/右下：一高一低，等另一维度回落。</p>
    </div>
    {scatter}
  </div>
</section>

<section id="ai" class="section">
  <div class="section-head">
    <div><span class="kicker">05 / AI WATCH</span><h2>AI：看好方向，先不买贵</h2></div>
    <p class="section-desc">AI 是长期方向，但当前电子/通信的 PB 分位偏高、科创50 绝对 PE 不低。按你的判断，AI 仓位维持 {analysis['ai_target']*100:.0f}%，只留观察清单。</p>
  </div>
  <div class="panel table-panel">
    <table class="data-table">
      <thead><tr><th>标的</th><th>机会分</th><th>估值</th><th>确定性</th><th>PE</th><th>PE分位</th><th>PB</th><th>PB分位</th><th>股息率</th><th>机会温度</th></tr></thead>
      <tbody>{''.join(ai_rows)}</tbody>
    </table>
  </div>
  <div class="two-col">
    <div class="panel">
      <h3>什么情况下才买</h3>
      <ul class="plain-list">{ai_rules}</ul>
      <p class="note">触发后也不一把买：上限 {analysis['rules'].get('ai_max_weight',0.08)*100:.0f}%，分 6 个月建仓；单只主题不超过总仓位 5%。</p>
    </div>
    <div class="panel">
      <h3>为什么现在不买</h3>
      <ul class="plain-list">
        <li><b>估值不便宜：</b>电子 PB 分位 {ai_pb_elec}%、通信 PB 分位 {ai_pb_comm}%，科创50 绝对 PE 仍在 {ai_pe_star} 倍。</li>
        <li><b>方向不等于标的：</b>AI 会改变很多行业，但赢家未必是当前高估值的这批公司。</li>
        <li><b>机会成本：</b>同样的钱，当前在有色、化工、医药、非银上能买到更厚的安全垫。</li>
      </ul>
    </div>
  </div>
</section>
</div>

<div class="tab-panel" id="panel-allocation" data-tab="allocation">
<section id="allocation" class="section">
  <div class="section-head">
    <div><span class="kicker">06 / ALLOCATION</span><h2>建议仓位</h2></div>
    <p class="section-desc">桶权重固定为基准比例，只有权益总仓位随估值变化。总权益 {equity*100:.0f}%，防御 {defensive*100:.0f}%{f'，黄金 {gold*100:.0f}%' if gold > 0 else ''}。</p>
  </div>
  <div class="panel table-panel">
    <table class="data-table" id="bucketTable">
      <thead><tr><th>层级</th><th>配置基准</th><th>估值调整后</th><th>建议</th><th>目标金额</th><th>每月定投</th><th>估值</th><th>确定性</th><th>机会分</th><th>机会温度</th></tr></thead>
      <tbody>{''.join(bucket_table_rows)}</tbody>
    </table>
  </div>
  <div class="panel table-panel">
    <table class="data-table">
      <thead><tr><th>指数</th><th>PE</th><th>PE分位</th><th>股息率</th><th>股息率-国债</th><th>估值</th><th>确定性</th><th>机会分</th><th>机会温度</th></tr></thead>
      <tbody>{''.join(index_rows)}</tbody>
    </table>
  </div>
  <p class="note">宽基评分为 PE 分位 70% + “股息率 − 10Y国债”利差 30%；中证官网股息率文件只保留近 20 个交易日，因此不再用股息率历史分位，避免短样本误导。</p>
  <div class="two-col">
    <div class="panel">
      <h3>为什么这样配</h3>
      <ul class="plain-list">
        <li><b>资源内部固定：</b>煤炭、石油、有色、钢铁、化工、电力按固定比例分配，不因为某个行业机会分高就临时加仓；机会分只用来判断是否整体低配或高配权益。</li>
        <li><b>价值方向：</b>医药、食品、非银按固定比例持有，估值分位只作机会温度参考，避免追涨杀跌。</li>
        <li><b>红利低波：</b>银行 40% + 低波50 30% + 低波100 30%，靠指数编制规则做内生再平衡，不预测红利行情。</li>
        <li><b>AI 观察：</b>当前 0% 配置，只留观察清单；估值回落到 50% 分位以下再考虑，不因主题热度加仓。</li>
      </ul>
    </div>
    <div class="panel">
      <h3>风险预算</h3>
      <div class="risk-line"><span>权益仓位</span><b>{equity*100:.0f}%</b></div>
      <div class="risk-line"><span>压力回撤估算</span><b>{equity*40:.0f}%</b></div>
      <div class="risk-line"><span>你的回撤上限</span><b>{config['profile'].get('max_drawdown',0.30)*100:.0f}%</b></div>
      <div class="risk-line"><span>单行业上限</span><b>{analysis['rules'].get('certainty_caps',{}).get('high',0.15)*100:.0f} / {analysis['rules'].get('certainty_caps',{}).get('medium',0.08)*100:.0f} / {analysis['rules'].get('certainty_caps',{}).get('low',0.04)*100:.0f}%</b></div>
      <div class="risk-line"><span>宽基目标</span><b>10 - 15%</b></div>
      <p class="note">如果实际回撤接近上限，先降仓位，不要先砍品种。</p>
    </div>
  </div>
</section>

<section id="plan" class="section">
  <div class="section-head">
    <div><span class="kicker">07 / PLAN</span><h2>执行计划</h2></div>
    <p class="section-desc">存量按 12 个月铺开，首月给防御与高机会方向加速；场外就搜“场外关键词”，场内直接用 ETF 代码。</p>
  </div>
  <div class="panel table-panel">
    <table class="data-table" id="planTable">
      <thead><tr><th>层级</th><th>标的 / 场外关键词</th><th>目标权重</th><th>目标金额</th><th>首月存量</th><th>第2-12月每月</th><th>每月结余</th><th>首年每月合计</th><th>现价</th></tr></thead>
      <tbody>{plan_rows}</tbody>
    </table>
  </div>
  <div class="rhythm-cards">
    <div><span>首月存量合计</span><b id="sumFirst">—</b></div>
    <div><span>第2-12月每月存量</span><b id="sumLump">—</b></div>
    <div><span>每月结余定投</span><b id="sumMonthly">—</b></div>
    <div><span>首年每月合计</span><b id="sumTotal">—</b></div>
  </div>
  <p class="note">首月之后，存量与结余可以合并成一笔买入；金额按目标权重分配，不做主观择时。场外基金注意持有满 7 天，避免 1.5% 惩罚性赎回费。纳指/标普 QDII 有额度和溢价，场内溢价 &gt;3% 时暂停买入，场外注意限购。</p>
</section>
</div>

<div class="tab-panel" id="panel-rebalance" data-tab="rebalance">
<section id="rebalance" class="section">
  <div class="section-head">
    <div><span class="kicker">08 / REBALANCE</span><h2>再平衡计算器</h2></div>
    <p class="section-desc">填入当前各层市值；总市值为 0 时按“计划本金”新建仓。偏离超过 ±5 个百分点才动手。</p>
  </div>
  <div class="panel table-panel">
    <table class="data-table" id="rebalanceTable">
      <thead><tr><th>层级</th><th>目标权重</th><th>当前市值</th><th>当前权重</th><th>偏离</th><th>动作</th><th>金额</th></tr></thead>
      <tbody>{rebalance_rows}</tbody>
    </table>
  </div>
  <div class="btn-row">
    <button class="btn primary" id="calcRebalance">计算再平衡</button>
    <button class="btn" id="saveState">保存到本机</button>
    <button class="btn ghost" id="resetState">重置</button>
  </div>
  <p class="note">优先用新增资金补低配；必须赎回时，先卖高估、后卖低估。季度复盘一次即可，不用天天看。</p>
</section>

<section id="rules" class="section">
  <div class="section-head">
    <div><span class="kicker">09 / RULES</span><h2>规则与纪律</h2></div>
  </div>
  <div class="rules-grid">
    <div class="panel">
      <h3>ERP 权益仓位档位</h3>
      <p class="note">ERP = 沪深300 的 1/PE − 10Y国债，只决定权益总仓位，不按机会分加减仓；硬上限 {max_eq*100:.0f}%，硬下限 {min_eq*100:.0f}%。</p>
      <table class="mini-table">
        <tr><td>档位</td><td>权益总仓位</td></tr>
        {erp_table}
      </table>
    </div>
    <div class="panel">
      <h3>确定性怎么算（仅参考）</h3>
      <ul class="plain-list">
        <li>ROE 代理 = PB/PE；隐含盈利 = 指数点位/PE，取 5 年增速与波动。</li>
        <li>量化确定性 = ROE、盈利增速、盈利波动、股息稳定性四项横截面打分；行业逻辑定性分只作人工复核。</li>
        <li>质量门槛：盈利波动 &gt;50%、ROE&lt;4%、5 年增速&lt;-15%，任一触发则确定性封顶 45、单行业上限 4%。</li>
        <li>确定性只用于单行业上限风控，不用于给行业加权；桶内权重固定。</li>
        <li>周期行业不永久高配：按固定比例持有，季度再平衡自动兑现涨幅。</li>
      </ul>
    </div>
    <div class="panel">
      <h3>卖出与再平衡规则</h3>
      <ul class="plain-list">{sell_rules}</ul>
    </div>
    <div class="panel">
      <h3>AI 观察仓触发条件</h3>
      <ul class="plain-list">{ai_rules}</ul>
      <p class="note">当前 AI 目标仓位：{analysis['ai_target']*100:.0f}%。</p>
    </div>
    <div class="panel">
      <h3>再平衡与红线</h3>
      <ul class="plain-list">
        <li>季度复盘；年度做一次全面体检。</li>
        <li>任一桶偏离目标 ±5 个百分点作为检查线；季度复盘时调回，优先用新增资金补。</li>
        <li>可选止盈：任一持仓自上次调仓涨幅 ≥20% 且高于目标，减回目标、差额转短债；回测增益很小，不做强制。</li>
        <li>总权益 {min_eq*100:.0f}%–{max_eq*100:.0f}%（当前 ERP 信号 {equity*100:.0f}%）；单只行业 ETF ≤ {max_ind*100:.0f}%，宽基/红利单只 ≤ {max_broad*100:.0f}%。</li>
        <li>单行业上限按确定性：高 {analysis['rules'].get('certainty_caps',{}).get('high',0.15)*100:.0f}% / 中 {analysis['rules'].get('certainty_caps',{}).get('medium',0.08)*100:.0f}% / 低 {analysis['rules'].get('certainty_caps',{}).get('low',0.04)*100:.0f}%；不加杠杆、不借钱。</li>
        <li>防御仓只用短融/货币，不再用 10Y 国债做主要安全垫。</li>
        <li>QDII（纳指/标普）场内溢价 &gt;3% 暂停买入；场外注意限购。</li>
        <li>不追热点、不买看不懂的细分主题。</li>
      </ul>
    </div>
  </div>
  <div class="panel source-panel">
    <h3>数据与口径</h3>
    <p>申万一级行业：申万宏源指数分析（月度估值历史 + 最新日度快照），PE/PB/股息率分位按近十年滚动计算；历史不足十年的行业已标注。</p>
    <p>行业确定性：ROE 代理 = PB/PE；隐含盈利 = 指数点位/PE；盈利增速/波动与股息稳定性由近 5 年月度数据计算。行业逻辑定性分只作人工复核，默认不进入评分。它是指数层面的近似，不是公司级财务排雷。</p>
    <p>宽基/红利/AI 指数：中证指数官网 index-perf（PE）与指数估值 XLS（股息率，仅近 20 个交易日）；宽基股息率改用“股息率−10Y国债”绝对利差评分。10 年期国债：东方财富（AKShare）。ETF 现价：腾讯行情。</p>
    <p>数据为免费公开接口，可能有延迟或口径差异；本仪表盘是个人投资纪律工具，不构成投资建议。基金/ETF 不保本，历史收益不代表未来。</p>
  </div>
</section>
</div>

{render_validation_panel(analysis, config)}

{render_research_panel(analysis, config)}

</main>

<footer class="footer">
  <div>个人投资罗盘 · 生成于 {esc(analysis['generated_at'])} · 数据截止 {esc(as_of.get('sw','—'))}（{ages['sw'] if ages['sw'] is not None else '—'} 天前）{stale_note}</div>
  <div>下一次复盘：季度末 · 更新方式：双击“一键更新.bat”</div>
</footer>

<script>
const DATA = {data_json};
{JS}
</script>
</body>
</html>"""

    OUTPUT_HTML.write_text(html_doc, encoding="utf-8")
    return OUTPUT_HTML



def _md_pct(v: Any, digits: int = 1) -> str:
    if v is None:
        return "—"
    try:
        return f"{float(v):.{digits}f}%"
    except Exception:
        return "—"


def _md_num(v: Any, digits: int = 1) -> str:
    if v is None:
        return "—"
    try:
        return f"{float(v):.{digits}f}"
    except Exception:
        return "—"


def _md_table(headers: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(out)


def generate_markdown(analysis: dict, config: dict) -> Path:
    as_of = analysis.get("as_of", {})
    rules = analysis.get("rules", {})
    max_eq = float(rules.get("max_equity", 0.7))
    min_eq = float(rules.get("min_equity", 0.0))
    max_ind = float(rules.get("max_industry_etf", 0.15))
    max_broad = float(rules.get("max_broad", 0.3))
    erp_bands = rules.get("erp_bands", [])
    erp_cap = max((float(w) for _, w in erp_bands), default=max_eq)
    lines: list[str] = []
    lines.append(f"# 个人投资框架 v{config['meta'].get('version','4.0')}（ERP 定仓位 × 红利核心 × 质量价值）")
    lines.append("")
    lines.append(f"> 配置版本：v{config['meta'].get('version','3.2')} ｜ 生成时间：{analysis['generated_at']} ｜ 数据截止：申万 {as_of.get('sw','—')}、中证 {as_of.get('cs','—')}、国债 {as_of.get('treasury','—')}")
    lines.append("> 配套仪表盘：根目录 `投资仪表盘.html` ｜ 软件目录：根目录 `invest_system/` ｜ 本文由程序自动生成，不构成投资建议。")
    lines.append("")
    lines.append("## 0. 一句话")
    lines.append("")
    lines.append(f"用 ERP（1/PE − 10Y国债）决定权益总仓位，硬上限 {max_eq*100:.0f}%、硬下限 {min_eq*100:.0f}%，当前信号 {erp_cap*100:.0f}%；不配置黄金/豆粕，非固收=权益。红利低波 26% 为核心，行业卫星 13%，价值桶医药/食品饮料各半，季度调仓；机会分和确定性只作机会温度参考。")
    lines.append("")
    lines.append("## 1. 当前结论")
    lines.append("")
    lines.append(f"- 整体机会温度 **{analysis['overall_score']:.0f}（估值 {analysis.get('overall_valuation', analysis['overall_score']):.0f} · 确定性 {analysis.get('overall_certainty', 50):.0f}，{analysis['overall_temperature']}）**；权益目标 **{analysis['equity_target']*100:.0f}%**；防御 **{analysis['defensive_target']*100:.0f}%**。")
    for s in analysis.get("summary", [])[1:]:
        lines.append(f"- {s}")
    lines.append("")

    lines.append("## 2. 配置表")
    lines.append("")
    rows = []
    for b in analysis["buckets"]:
        if b["id"] in ("ai_watch", "gold", "commodity") and b["target"] <= 0:
            continue
        rows.append([
            b["name"],
            f"{b.get('base_config', b['base'])*100:.0f}%",
            f"{b.get('base_adjusted', b['base'])*100:.1f}%",
            f"{b['target']*100:.1f}%",
            fmt_money(b["target_amount"]),
            fmt_money(b["monthly_amount"]),
            f"{b.get('valuation_score', b['score']):.0f}",
            f"{b.get('certainty_score', 50):.0f}",
            f"{b['score']:.0f}",
            b["temperature"],
        ])
    lines.append(_md_table(["层级", "配置基准", "估值调整后", "建议", "目标金额", "每月定投", "估值", "确定性", "机会分", "机会温度"], rows))
    lines.append("")

    lines.append("## 3. 行业估值全景")
    lines.append("")
    rows = []
    for a in analysis["industries"]:
        rows.append([
            a["name"],
            f"{a['score']:.0f}",
            f"{a.get('valuation_score', a['score']):.0f}",
            f"{a.get('certainty_score', 50):.0f}",
            f"{a.get('certainty_cap', 0.08)*100:.0f}%",
            _md_num(a.get("pe"), 1) if a.get("pe") is not None else "—",
            _md_num(a.get("pb"), 2) if a.get("pb") is not None else "—",
            _md_pct(a.get("dy"), 2) if a.get("dy") is not None else "—",
            _md_pct(a.get("pe_pct"), 0) if a.get("pe_pct") is not None else "—",
            _md_pct(a.get("pb_pct"), 0) if a.get("pb_pct") is not None else "—",
            _md_pct(a.get("dy_pct"), 0) if a.get("dy_pct") is not None else "—",
            a["temperature"],
            a["action"],
        ])
    lines.append(_md_table(["行业", "机会分", "估值", "确定性", "上限", "PE", "PB", "股息率", "PE分位", "PB分位", "股息分位", "机会温度", "建议"], rows))
    lines.append("")
    lines.append("> 机会分 = 估值 50% + 确定性 50%，只作机会温度参考，不直接改变权重。分位越低越便宜；股息分位越高越有吸引力。确定性只用于单行业上限风控：高 15% / 中 8% / 低 4%。")
    lines.append("")

    lines.append("## 4. 资源专页")
    lines.append("")
    res = [a for a in analysis["industries"] if a.get("bucket") == "resources"]
    rows = []
    for a in sorted(res, key=lambda x: x["score"], reverse=True):
        rows.append([
            a["name"], f"{a['score']:.0f}", f"{a.get('valuation_score', a['score']):.0f}",
            f"{a.get('certainty_score', 50):.0f}", f"{a.get('certainty_cap', 0.08)*100:.0f}%",
            _md_num(a.get("pe"), 2), _md_num(a.get("pb"), 2), _md_pct(a.get("dy"), 2),
            _md_pct(a.get("pe_pct"), 0), _md_pct(a.get("pb_pct"), 0), _md_pct(a.get("dy_pct"), 0),
            a["temperature"], a["action"],
        ])
    lines.append(_md_table(["行业", "机会分", "估值", "确定性", "上限", "PE", "PB", "股息率", "PE分位", "PB分位", "股息分位", "机会温度", "建议"], rows))
    lines.append("")
    lines.append("**结论：** 资源不是一块铁板。有色、化工的机会分相对占优；钢铁确定性低、PB 低位但盈利波动大；煤炭确定性中等但估值不便宜；石油/公用事业偏防御。")
    lines.append("")

    lines.append("## 5. AI 观察")
    lines.append("")
    rows = []
    for a in analysis.get("ai_assets", []):
        rows.append([
            a["name"], f"{a['score']:.0f}", f"{a.get('valuation_score', a['score']):.0f}",
            f"{a.get('certainty_score', 50):.0f}",
            _md_num(a.get("pe"), 1), _md_pct(a.get("pe_pct"), 0),
            _md_num(a.get("pb"), 2), _md_pct(a.get("pb_pct"), 0),
            _md_pct(a.get("dy"), 2), a["temperature"],
        ])
    lines.append(_md_table(["标的", "机会分", "估值", "确定性", "PE", "PE分位", "PB", "PB分位", "股息率", "机会温度"], rows))
    lines.append("")
    lines.append(f"**当前 AI 目标仓位：{analysis['ai_target']*100:.0f}%。** 方向看好，但电子/通信 PB 分位偏高、科创50 绝对 PE 不低；等触发条件满足后再启用。")
    lines.append("")
    for s in analysis["rules"].get("ai_entry_rules", []):
        lines.append(f"- {s}")
    lines.append("")

    lines.append("## 6. 执行计划")
    lines.append("")
    rows = []
    for i in analysis["instruments"]:
        if i["target_weight"] <= 0:
            continue
        rows.append([
            i["bucket_name"], i["name"], i["code"], f"{i['target_weight']*100:.2f}%",
            fmt_money(i["target_amount"]), fmt_money(i["first_month"]), fmt_money(i["monthly_lump"]),
            fmt_money(i["monthly_new"]), fmt_money(i["monthly_total_first_year"]),
        ])
    lines.append(_md_table(["层级", "标的", "代码", "权重", "目标金额", "首月", "第2-12月每月", "每月结余", "首年每月合计"], rows))
    lines.append("")
    lines.append("> 存量按 12 个月铺开；首月给防御与便宜方向加速，红利与 AI 暂缓。场外基金搜索同一指数的 ETF 联接 A 类；注意持有满 7 天，避免 1.5% 惩罚性赎回费。")
    lines.append("")

    lines.append("## 7. 规则")
    lines.append("")
    lines.append("### ERP 权益仓位档位")
    lines.append("")
    lines.append(f"ERP = 沪深300 的 1/PE − 10Y国债，只决定权益总仓位；硬上限 {max_eq*100:.0f}%，硬下限 {min_eq*100:.0f}%。")
    lines.append("")
    erp_rows = []
    for th, w in erp_bands:
        label = "ERP < 0%" if float(th) < 0 else f"ERP ≥ {float(th):.1f}%"
        erp_rows.append([label, f"{float(w)*100:.0f}%"])
    lines.append(_md_table(["ERP 区间", "权益总仓位"], erp_rows))
    lines.append("")
    lines.append("### 行业确定性（仅参考）")
    lines.append("")
    lines.append("- ROE 代理 = PB/PE；隐含盈利 = 指数点位/PE，取近 5 年增速与波动。")
    lines.append("- 量化确定性 = ROE、盈利增速、盈利波动、股息稳定性四项横截面打分。")
    lines.append("- 行业逻辑定性分只作人工复核，不进入权重。")
    lines.append("- 周期行业按固定比例持有，季度再平衡自动兑现涨幅，不做机械价格止盈。")
    lines.append("- 质量门槛：盈利波动 >50%、ROE<4%、5 年增速<-15%，任一触发则确定性封顶 45、单行业上限 4%。")
    lines.append("- 确定性只用于单行业上限风控：高 15% / 中 8% / 低 4%；桶内权重固定。")
    lines.append("")
    lines.append("### 卖出与再平衡规则")
    lines.append("")
    for s in analysis["rules"].get("sell_rules", []):
        lines.append(f"- {s}")
    lines.append("")
    lines.append("### 再平衡与红线")
    lines.append("")
    lines.append(f"- 频率：季度复盘；年度全面体检；季度把权重调回目标，±{rules.get('rebalance_threshold',0.05)*100:.0f} 个百分点作为检查线。")
    lines.append(f"- 总权益 {min_eq*100:.0f}%–{max_eq*100:.0f}%（当前信号 {analysis['equity_target']*100:.0f}%）；单只行业 ETF ≤ {max_ind*100:.0f}%，宽基/红利单只 ≤ {max_broad*100:.0f}%。")
    caps = analysis["rules"].get("certainty_caps", {})
    lines.append(f"- 单行业上限按确定性：高 {caps.get('high',0.15)*100:.0f}% / 中 {caps.get('medium',0.08)*100:.0f}% / 低 {caps.get('low',0.04)*100:.0f}%；不加杠杆、不借钱。")
    lines.append("- 防御仓只用短融/货币，不再用 10Y 国债做主要安全垫。")
    lines.append("- 可选止盈：任一持仓自上次调仓涨幅 ≥20% 且高于目标，减回目标、差额转短债；回测增益很小，不做强制。")
    lines.append("- 优先用新增资金补低配；必须赎回时，先卖高估、后卖低估。")
    lines.append("")

    lines.append("## 8. 软件使用")
    lines.append("")
    lines.append("- 双击根目录 `一键更新.bat`：更新数据、重算、重绘仪表盘。")
    lines.append("- 命令行：`python -X utf8 invest_system/run.py update`；`report` 用缓存重绘；`check` 终端看结论。")
    lines.append("- 仪表盘 `投资仪表盘.html`：顶部可改本金/月结余；执行计划与再平衡计算器会即时重算。")
    lines.append("- 配置文件 `invest_system/config.json`：可改基准权重、上下限、标的池、AI 开关。")
    lines.append("")
    lines.append("### 数据源")
    lines.append("")
    lines.append("- 申万一级行业：申万宏源指数分析（月度估值历史 + 最新日度快照），PE/PB/股息率分位按近十年滚动。")
    lines.append("- 行业确定性：ROE 代理 = PB/PE；隐含盈利 = 指数点位/PE；近 5 年盈利增速/波动与股息稳定性；定性分只作人工复核。")
    lines.append("- 宽基/红利/AI 指数：中证指数官网 index-perf（PE）与指数估值 XLS（股息率）。红利低波50=H30269、红利低波100=930955，分别对应 512890、515100。")
    lines.append("- 10 年期国债：东方财富（AKShare）。ETF 现价：腾讯行情。")
    lines.append("")
    bt = read_json(DATA / "backtest_results.json", {})
    if bt and bt.get("full_metrics"):
        lines.append("## 9. 回测与样本外验证")
        lines.append("")
        lines.append(f"- 区间：{bt.get('start','—')} 至 {bt.get('end','—')}；季度调仓，单边 0.1% 成本，净费后（A股 ETF 0.5%/年、QDII 0.8%/年、短债 0.2%/年；黄金/豆粕仅对照用）。")
        lines.append(f"- 设计期：{bt.get('design_period',['—','—'])[0]} 至 {bt.get('design_period',['—','—'])[1]}；验证期：{bt.get('validation_period',['—','—'])[0]} 至 {bt.get('validation_period',['—','—'])[1]}。")
        lines.append("")
        bt_core = [
            "简版-季度", "简版-年度", "简版-±5%带", "简版-±8%带",
            "中档-纯估值", "复杂-估值×确定性", "60/35/5", "沪深300",
        ]
        for title, key in [("全样本（净费后）", "full_metrics"), ("验证期（净费后）", "validation_metrics")]:
            if not bt.get(key):
                continue
            lines.append(f"### {title}")
            lines.append("")
            bt_rows = []
            for name in bt_core:
                m = bt[key].get(name)
                if not m:
                    continue
                bt_rows.append([
                    name,
                    _md_pct(m.get("cagr", 0) * 100, 2),
                    _md_pct(m.get("max_drawdown", 0) * 100, 2),
                    f"{m.get('sharpe', 0):.2f}",
                    f"{m.get('calmar', 0):.2f}",
                ])
            lines.append(_md_table(["组合", "年化", "最大回撤", "Sharpe", "Calmar"], bt_rows))
            lines.append("")
        if bt.get("frequency"):
            lines.append("### 调仓频率（2011-07 起）")
            lines.append("")
            f_rows = []
            for label, m in bt["frequency"].items():
                f_rows.append([
                    label,
                    _md_pct(m.get("cagr", 0) * 100, 2),
                    _md_pct(m.get("max_drawdown", 0) * 100, 2),
                    f"{m.get('sharpe', 0):.2f}",
                    _md_pct(m.get("annual_turnover", 0) * 100, 1),
                ])
            lines.append(_md_table(["频率", "年化", "最大回撤", "Sharpe", "年化单边换手"], f_rows))
            lines.append("")
        lines.append(f"> 最终版本为“简版-季度”：估值只决定权益总仓位（0%-{erp_cap*100:.0f}%，硬上限 {max_eq*100:.0f}%），宽基/资源/红利/低估值四个权益桶按固定比例分配，桶内权重固定；机会分和确定性只作机会温度参考，不再直接改变权重。")
        lines.append("> 复杂版（估值×确定性、桶级和成员级双重倾斜）相对简版的增量只有约 0.3 个百分点年化和 0.8 个百分点回撤，验证期几乎重合，不值得为此维护整套倾斜规则。")
        lines.append("> 若不想每季度下单，可用“±8% 带”：季度更新目标，任一大类偏离目标 8 个百分点才调回；回测年化略高，但回撤更大、Calmar 更低，每年约动手 0.5 次。")
        lines.append("> 海外 20% 及以上、黄金 10% 在回测中更高，但主要是近年美元资产和黄金强势，属于数据窥视，不据此上调；海外维持 5%，当前不配置黄金/豆粕。")
        lines.append("> 回测用指数/价格代理，不含跟踪误差、QDII 溢价、红利税和申赎费；黄金 2016 年前用货币收益替代（仅用于对照/压力测试）；海外 2014 年前用 S&P500 替代纳指。回测结果不是收益承诺。")
        lines.append("")

    lines.append("## 10. 风险提示")
    lines.append("")
    lines.append("基金/ETF 不保本，历史收益不代表未来；估值分位是概率工具，不是精确预测。最大风险不是错过 AI，而是在情绪高点用重仓参与。")
    lines.append("")

    doc_dir = BASE.parent / "文档"
    doc_dir.mkdir(parents=True, exist_ok=True)
    path = doc_dir / "个人ETF投资框架.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


CSS = r"""
:root{
  --bg:#f3efe6; --panel:#fffdf9; --ink:#171512; --muted:#726c62; --line:#ddd4c6;
  --amber:#b45309; --amber2:#f59e0b; --teal:#0f766e; --green:#15803d;
  --red:#b91c1c; --orange:#c2410c; --blue:#1e40af;
}
*{box-sizing:border-box}
html{scroll-behavior:smooth}
body{margin:0;background:var(--bg);color:var(--ink);font-family:"Microsoft YaHei","PingFang SC","Noto Sans SC",system-ui,-apple-system,sans-serif;line-height:1.65;font-size:15px}
a{color:inherit}
.hero{background:radial-gradient(1200px 500px at 15% -10%,#2f5d50 0%,transparent 55%),radial-gradient(900px 400px at 90% 0%,#7c4a1e 0%,transparent 50%),#141a17;color:#f7f2e7;padding:38px 24px 30px;position:relative;overflow:hidden}
.hero:after{content:"";position:absolute;inset:0;background-image:linear-gradient(rgba(255,255,255,.04) 1px,transparent 1px),linear-gradient(90deg,rgba(255,255,255,.04) 1px,transparent 1px);background-size:48px 48px;pointer-events:none;mask-image:linear-gradient(to bottom,rgba(0,0,0,.8),transparent)}
.hero-inner{max-width:1180px;margin:0 auto;position:relative;z-index:1}
.eyebrow{font-size:10px;letter-spacing:.22em;color:#d6b98c;text-transform:uppercase;margin-bottom:8px}
.hero h1{font-size:clamp(30px,4vw,46px);line-height:1.05;margin:0 0 8px;letter-spacing:-.02em;font-weight:700}
.lede{max-width:760px;color:#e7ddcc;font-size:14px;margin:0 0 14px}
.hero-meta{display:flex;flex-wrap:wrap;gap:8px}
.hero-meta span{border:1px solid rgba(255,255,255,.18);background:rgba(255,255,255,.06);padding:5px 10px;border-radius:999px;font-size:11px;color:#eee4d3}
.hero-meta span.stale{background:rgba(200,60,40,.35);border-color:rgba(255,120,100,.6);color:#fff}
.tabs{position:sticky;top:0;z-index:20;background:rgba(243,239,230,.94);backdrop-filter:blur(12px);border-bottom:1px solid var(--line);display:flex;justify-content:space-between;align-items:center;gap:16px;padding:8px max(24px,calc((100vw - 1180px)/2))}
.tab-buttons{display:flex;gap:4px;overflow-x:auto;scrollbar-width:none}
.tab-buttons::-webkit-scrollbar{display:none}
.tab{border:0;background:transparent;color:var(--muted);font-family:inherit;font-size:13px;padding:8px 14px;border-radius:999px;cursor:pointer;white-space:nowrap}
.tab:hover{background:#e8e0d2;color:var(--ink)}
.tab.active{background:var(--ink);color:#fff}
.tab-inputs{display:flex;gap:8px;align-items:center;flex:0 0 auto}
.tab-inputs label{display:flex;align-items:center;gap:6px;font-size:11px;color:var(--muted);white-space:nowrap}
.tab-inputs input{width:106px;border:1px solid var(--line);background:var(--panel);border-radius:7px;padding:6px 8px;font-size:12px;font-family:inherit;color:var(--ink)}
.tab-inputs input:focus{outline:2px solid #d9b98f;border-color:transparent}
.tab-panel{display:none}
.tab-panel.active{display:block;animation:fadeUp .22s ease}
@keyframes fadeUp{from{opacity:0;transform:translateY(4px)}to{opacity:1;transform:none}}
.wrap{max-width:1180px;margin:0 auto;padding:0 24px 72px}
.section{padding:52px 0 8px;scroll-margin-top:64px}
.section-head{display:flex;justify-content:space-between;align-items:flex-end;gap:24px;margin-bottom:20px;flex-wrap:wrap}
.kicker{font-size:10px;letter-spacing:.18em;color:var(--amber);font-weight:700}
.section h2{font-size:clamp(24px,3vw,34px);margin:4px 0 0;letter-spacing:-.01em}
.section-desc{max-width:560px;color:var(--muted);font-size:13px;margin:0}
.kpis{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin:8px 0 22px}
.kpi{background:var(--panel);border:1px solid var(--line);border-radius:14px;padding:18px 18px 16px;position:relative;overflow:hidden}
.kpi:before{content:"";position:absolute;left:0;top:0;width:4px;height:100%;background:linear-gradient(var(--amber),var(--teal))}
.kpi span{display:block;font-size:12px;color:var(--muted);margin-bottom:4px}
.kpi b{display:block;font-size:30px;line-height:1.1;letter-spacing:-.02em}
.kpi em{display:block;font-style:normal;font-size:11px;color:var(--muted);margin-top:6px}
.callout{background:linear-gradient(135deg,#fffaf0,#f7f1e4);border:1px solid #e6d6b8;border-left:5px solid var(--amber);border-radius:14px;padding:20px 24px;margin-bottom:22px}
.callout h3{margin:0 0 10px;font-size:15px;color:var(--amber)}
.callout ul{margin:0;padding-left:20px}
.callout li{margin:6px 0}
.two-col{display:grid;grid-template-columns:1.35fr 1fr;gap:16px}
.panel{background:var(--panel);border:1px solid var(--line);border-radius:14px;padding:20px 22px;margin-bottom:16px}
.panel h3{margin:0 0 14px;font-size:15px}
.bars{display:flex;flex-direction:column;gap:12px}
.bar-row{display:grid;grid-template-columns:150px 1fr 56px;gap:12px;align-items:center}
.bar-label strong{display:block;font-size:13px}
.bar-label span{font-size:11px;color:var(--muted)}
.bar-label em{font-style:normal;color:#a39887}
.bar-track{height:12px;background:#eee7da;border-radius:999px;position:relative;overflow:hidden}
.bar-target{height:100%;background:linear-gradient(90deg,#0f766e,#65a30d);border-radius:999px;position:absolute;left:0;top:0}
.bar-base{position:absolute;top:-3px;width:2px;height:18px;background:#8a7f6d}
.bar-score{font-size:18px;font-weight:700;text-align:right}
.bar-score span{display:block;font-size:10px;font-weight:400;color:var(--muted)}
.rhythm{display:flex;flex-direction:column;gap:10px}
.rhythm div{display:flex;gap:12px;align-items:flex-start}
.rhythm b{flex:0 0 22px;height:22px;border-radius:50%;background:var(--ink);color:#fff;display:grid;place-items:center;font-size:11px;margin-top:2px}
.rhythm span{font-size:13px;color:#3d3933}
.note{font-size:12px;color:var(--muted);margin:12px 0 0}
.filters{display:flex;gap:6px;flex-wrap:wrap}
.chip{border:1px solid var(--line);background:var(--panel);color:var(--muted);border-radius:999px;padding:6px 12px;font-size:12px;cursor:pointer;font-family:inherit}
.chip:hover{border-color:#c9bda9;color:var(--ink)}
.chip.active{background:var(--ink);border-color:var(--ink);color:#fff}
.table-panel{padding:0;overflow:auto}
.data-table{width:100%;border-collapse:collapse;font-size:13px;min-width:760px}
.data-table th{position:sticky;top:0;background:#f7f2e8;text-align:left;font-size:11px;letter-spacing:.04em;color:#6b6357;font-weight:700;padding:11px 12px;border-bottom:1px solid var(--line);white-space:nowrap;z-index:1}
.data-table td{padding:11px 12px;border-bottom:1px solid #eee7da;vertical-align:middle}
.data-table tbody tr:hover{background:#fbf7ef}
.name-cell strong{display:block;font-size:13px}
.sub{display:block;font-size:10px;color:#9b9183;margin-top:2px}
.badge{display:inline-block;padding:2px 8px;border-radius:999px;font-size:11px;font-weight:700;white-space:nowrap}
.badge.green{background:#dcfce7;color:#166534}
.badge.teal{background:#ccfbf1;color:#115e59}
.badge.amber{background:#fef3c7;color:#92400e}
.badge.orange{background:#ffedd5;color:#9a3412}
.badge.red{background:#fee2e2;color:#991b1b}
.score{font-weight:700;font-size:15px}
.score.green{color:#15803d}.score.amber{color:#b45309}.score.red{color:#b91c1c}
.pct{font-weight:600}
.pct.good{color:#15803d}.pct.bad{color:#b91c1c}
.muted{color:#a39a8c}
.conf{display:block;font-size:11px}
.action-cell{font-size:12px;max-width:190px}
.flag{display:block;color:#9a3412;font-size:10px;margin-top:3px}
.res-grid{display:grid;grid-template-columns:repeat(3,1fr);gap:14px;margin-bottom:16px}
.res-card{background:var(--panel);border:1px solid var(--line);border-radius:14px;padding:16px 16px 14px}
.res-head{display:flex;justify-content:space-between;gap:10px;align-items:flex-start}
.res-head h3{margin:0;font-size:16px}
.res-score{font-size:34px;font-weight:700;line-height:1.1;margin:8px 0 10px;letter-spacing:-.03em}
.res-score span{font-size:12px;color:var(--muted);font-weight:400;margin-left:3px}
.mini-grid{display:grid;grid-template-columns:repeat(3,1fr);gap:6px 10px;border-top:1px solid #eee7da;padding-top:10px}
.mini-grid label{display:block;font-size:10px;color:var(--muted)}
.mini-grid b{font-size:13px}
.res-action{margin:10px 0 0;font-size:12px;font-weight:700;color:var(--amber)}
.res-flag{margin:4px 0 0;font-size:10px;color:#9a3412}
.scatter-panel{padding:20px 22px 10px}
.scatter-head{display:flex;justify-content:space-between;gap:18px;align-items:flex-start;margin-bottom:8px}
.scatter-head h3{margin:0;font-size:15px}
.scatter-head p{margin:0;font-size:11px;color:var(--muted);max-width:420px}
.scatter{width:100%;height:auto;display:block}
.scatter .grid{stroke:#e5ddcf;stroke-width:1}
.scatter .axis{fill:#8f8577;font-size:10px;text-anchor:middle}
.scatter .axis-title{fill:#6b6357;font-size:11px}
.scatter .q-cheap{fill:#ecfdf3}
.scatter .q-warn{fill:#fffbeb}
.scatter .q-rich{fill:#fef2f2}
.scatter .dot-green{fill:#15803d;stroke:#fff;stroke-width:2}
.scatter .dot-amber{fill:#d97706;stroke:#fff;stroke-width:2}
.scatter .dot-red{fill:#b91c1c;stroke:#fff;stroke-width:2}
.scatter .dot-label{fill:#3d3933;font-size:11px;font-weight:600}
.plain-list{margin:0;padding-left:18px}
.plain-list li{margin:8px 0;font-size:13px}
.risk-line{display:flex;justify-content:space-between;border-bottom:1px dashed #e5ddcf;padding:7px 0;font-size:13px}
.risk-line b{font-size:15px}
.rhythm-cards{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin-top:14px}
.rhythm-cards div{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:14px 16px}
.rhythm-cards span{display:block;font-size:11px;color:var(--muted)}
.rhythm-cards b{display:block;font-size:22px;margin-top:4px}
.btn-row{display:flex;gap:10px;flex-wrap:wrap;margin-top:14px}
.btn{border:1px solid var(--line);background:var(--panel);color:var(--ink);border-radius:8px;padding:9px 16px;font-size:13px;cursor:pointer;font-family:inherit}
.btn:hover{border-color:#b9ad98}
.btn.primary{background:var(--ink);border-color:var(--ink);color:#fff}
.btn.ghost{background:transparent}
.hold-input{width:130px;border:1px solid var(--line);border-radius:6px;padding:6px 8px;font-family:inherit;font-size:13px;background:#fffdf9}
.hold-input:focus{outline:2px solid #d9b98f;border-color:transparent}
.cur-w,.dev,.rebal-action,.rebal-amount{font-variant-numeric:tabular-nums}
.rules-grid{display:grid;grid-template-columns:repeat(2,1fr);gap:14px}
.rules-grid > .panel:last-child{grid-column:1/-1}
.mini-table{width:100%;border-collapse:collapse;font-size:12px}
.mini-table td{padding:6px 4px;border-bottom:1px solid #eee7da}
.source-panel p{font-size:12px;color:var(--muted);margin:6px 0}
.footer{border-top:1px solid var(--line);padding:22px 24px 34px;text-align:center;color:#8f8577;font-size:11px}
.tag{display:inline-block;font-size:10px;color:#6b6357;background:#f0e9dc;border-radius:4px;padding:2px 6px;white-space:nowrap}
.quad-grid{display:grid;grid-template-columns:repeat(2,1fr);gap:14px;margin-bottom:16px}
.quad-card{background:var(--panel);border:1px solid var(--line);border-left:4px solid var(--line);border-radius:14px;padding:16px 18px}
.quad-card.q1{border-left-color:var(--green)}
.quad-card.q2{border-left-color:var(--teal)}
.quad-card.q3{border-left-color:var(--amber)}
.quad-card.q4{border-left-color:var(--red)}
.quad-head{display:flex;justify-content:space-between;align-items:baseline;gap:10px}
.quad-head h3{margin:0;font-size:14px}
.quad-head span{font-size:11px;color:var(--muted)}
.quad-desc{margin:6px 0 0;font-size:11px;color:var(--muted)}
.quad-list{display:flex;flex-wrap:wrap;gap:6px;margin-top:10px}
.name-chip{display:inline-flex;align-items:center;gap:5px;background:#f7f2e8;border:1px solid #e9dfcd;border-radius:999px;padding:3px 9px;font-size:11px;color:#3d3933}
.name-chip b{font-size:10px;color:var(--muted);font-weight:600}
.name-chip.green{background:#ecfdf3;border-color:#c7ebd5}
.name-chip.teal{background:#ccfbf1;border-color:#a7e8dc}
.name-chip.amber{background:#fffbeb;border-color:#f0dfb0}
.name-chip.red{background:#fef2f2;border-color:#f3c9c9}
.safety-good{color:#15803d;font-weight:600}
.safety-mid{color:#b45309;font-weight:600}
.safety-bad{color:#b91c1c;font-weight:600}
#sectorTable{min-width:1180px}
#toast{position:fixed;left:50%;bottom:28px;transform:translateX(-50%) translateY(20px);background:#171512;color:#fff;padding:10px 18px;border-radius:999px;font-size:13px;opacity:0;pointer-events:none;transition:.25s;z-index:99}
#toast.show{opacity:1;transform:translateX(-50%) translateY(0)}
@media(max-width:900px){
  .tabs{flex-wrap:wrap;gap:8px}
  .tab-inputs{width:100%;justify-content:flex-end}
  .kpis{grid-template-columns:repeat(2,1fr)}
  .two-col{grid-template-columns:1fr}
  .res-grid{grid-template-columns:repeat(2,1fr)}
  .quad-grid{grid-template-columns:1fr}
  .rhythm-cards{grid-template-columns:repeat(2,1fr)}
  .rules-grid{grid-template-columns:1fr}
  .bar-row{grid-template-columns:110px 1fr 46px}
}
@media(max-width:560px){
  .hero{padding:28px 18px 22px}
  .wrap{padding:0 16px 52px}
  .tab{font-size:12px;padding:7px 10px}
  .tab-inputs label{flex:1}
  .tab-inputs input{width:100%}
  .kpis{grid-template-columns:1fr 1fr}
  .res-grid{grid-template-columns:1fr}
  .section-head{align-items:flex-start}
  .data-table{font-size:12px}
}
@media print{
  .tabs,.btn-row,#toast{display:none!important}
  .tab-panel{display:block!important}
  .hero{background:#fff;color:#000;border-bottom:2px solid #000}
  .hero:after{display:none}
  .panel,.kpi,.res-card{break-inside:avoid}
  body{background:#fff}
}
"""

JS = r"""
const $ = (s, r=document) => r.querySelector(s);
const $$ = (s, r=document) => Array.from(r.querySelectorAll(s));
const state = {capital: Number(DATA.profile.capital)||0, monthly: Number(DATA.profile.monthly)||0, holdings:{}};
const insByCode = Object.fromEntries(DATA.instruments.map(i => [i.code, i]));

function fmtMoney(x){
  if (x === null || x === undefined || !isFinite(x)) return '—';
  const n = Number(x);
  if (Math.abs(n) >= 10000) return (n/10000).toFixed(1) + '万';
  return Math.round(n).toLocaleString('zh-CN');
}
function fmtPct(x, d=1){
  if (x === null || x === undefined || !isFinite(x)) return '—';
  return (x*100).toFixed(d) + '%';
}
function toast(msg){
  let el = $('#toast');
  if(!el){ el = document.createElement('div'); el.id='toast'; document.body.appendChild(el); }
  el.textContent = msg;
  el.classList.add('show');
  clearTimeout(el._t);
  el._t = setTimeout(()=>el.classList.remove('show'), 1800);
}

function loadState(){
  try{
    const s = JSON.parse(localStorage.getItem('invest_compass_v1') || '{}');
    if (s.capital !== undefined && s.capital !== null) state.capital = Number(s.capital) || 0;
    if (s.monthly !== undefined && s.monthly !== null) state.monthly = Number(s.monthly) || 0;
    if (s.holdings && typeof s.holdings === 'object') state.holdings = s.holdings;
  }catch(e){}
}
function saveState(){
  state.capital = Number($('#capital').value) || 0;
  state.monthly = Number($('#monthly').value) || 0;
  $$('.hold-input').forEach(inp => { state.holdings[inp.dataset.bucket] = Number(inp.value) || 0; });
  try {
    localStorage.setItem('invest_compass_v1', JSON.stringify(state));
    toast('已保存到本机浏览器');
  } catch(e) {
    toast('当前浏览器不允许本地保存，本次输入仍然有效');
  }
}

function updateAmounts(){
  const cap = Number(state.capital) || 0;
  const mon = Number(state.monthly) || 0;

  $$('#planTable tbody tr').forEach(tr => {
    const ins = insByCode[tr.dataset.code];
    if (!ins) return;
    $$('.amt', tr).forEach(td => {
      const k = td.dataset.kind || 'target';
      let v = 0;
      if (k === 'target') v = cap * ins.target_weight;
      else if (k === 'first') v = cap * (ins.first_month_ratio || 0);
      else if (k === 'monthly_lump') v = cap * (ins.monthly_lump_ratio || 0);
      else if (k === 'monthly_new') v = mon * (ins.monthly_new_ratio || 0);
      else if (k === 'monthly_total_first_year') v = cap * (ins.monthly_lump_ratio || 0) + mon * (ins.monthly_new_ratio || 0);
      td.textContent = fmtMoney(v);
    });
  });

  $$('#bucketTable tbody tr').forEach(tr => {
    const b = DATA.buckets.find(x => x.id === tr.dataset.bucket);
    if (!b) return;
    $$('.amt', tr).forEach(td => {
      const k = td.dataset.kind || 'target';
      td.textContent = fmtMoney(k === 'monthly_new' ? mon * b.target : cap * b.target);
    });
  });

  let sumFirst = 0, sumLump = 0, sumMonthly = 0;
  DATA.instruments.forEach(i => {
    sumFirst += cap * (i.first_month_ratio || 0);
    sumLump += cap * (i.monthly_lump_ratio || 0);
    sumMonthly += mon * (i.monthly_new_ratio || 0);
  });
  const set = (id, v) => { const el = $('#' + id); if (el) el.textContent = fmtMoney(v); };
  set('sumFirst', sumFirst);
  set('sumLump', sumLump);
  set('sumMonthly', sumMonthly);
  set('sumTotal', sumLump + sumMonthly);
}

function calcRebalance(){
  const rows = $$('#rebalanceTable tbody tr');
  const vals = {};
  let total = 0;
  rows.forEach(tr => {
    const inp = $('.hold-input', tr);
    const v = Number(inp.value) || 0;
    vals[tr.dataset.bucket] = v;
    total += v;
  });
  const denom = total > 0 ? total : (Number(state.capital) || 0);

  rows.forEach(tr => {
    const tw = Number(tr.dataset.tw) || 0;
    const cur = vals[tr.dataset.bucket] || 0;
    const targetAmt = denom * tw;
    const delta = targetAmt - cur;
    const curW = total > 0 ? cur / total : 0;
    const dev = curW - tw;
    tr.querySelector('.cur-w').textContent = total > 0 ? fmtPct(curW) : '—';
    tr.querySelector('.dev').textContent = total > 0 ? ((dev >= 0 ? '+' : '') + fmtPct(dev)) : '—';

    let action = '买入';
    let amount = targetAmt;
    if (total > 0) {
      if (Math.abs(dev) <= 0.05) { action = '持有'; amount = 0; }
      else if (delta > 0) { action = '买入'; amount = delta; }
      else { action = '卖出'; amount = Math.abs(delta); }
    }
    tr.querySelector('.rebal-action').textContent = action;
    tr.querySelector('.rebal-action').className = 'rebal-action ' + (action === '买入' ? 'good' : (action === '卖出' ? 'bad' : ''));
    tr.querySelector('.rebal-amount').textContent = amount > 0 ? fmtMoney(amount) : '—';
  });
}

function applyFilter(f){
  $$('#industryTable tbody tr').forEach(tr => {
    let show = true;
    if (f === 'resources' || f === 'value' || f === 'ai_watch') show = tr.dataset.bucket === f;
    else if (f === 'cheap') show = Number(tr.dataset.score) >= 60;
    else if (f === 'rich') show = Number(tr.dataset.score) < 45;
    tr.style.display = show ? '' : 'none';
  });
}

const SECTOR_TREASURY = Number(DATA.treasury) || 0;
const SECTOR_TEMP_CLASS = {低估:'green', 偏低:'teal', 合理:'amber', 偏高:'orange', 高估:'red'};

function sectorNum(v){
  if (v === null || v === undefined || v === '') return null;
  const n = Number(v);
  return Number.isFinite(n) ? n : null;
}
function sectorNumeric(v, fallback=0){
  const n = sectorNum(v);
  return n === null ? fallback : n;
}
function escHtml(v){
  return String(v ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
}
function sectorGrowth(a){
  const eg = sectorNum(a.earnings_growth);
  const roe = sectorNum(a.roe_avg);
  const score = Math.max(0, Math.min(100, 50 + (eg ?? 0) * 150 + ((roe ?? 0.08) - 0.08) * 200));
  const label = score >= 65 ? '高' : (score >= 45 ? '中' : '低');
  return {score, label, cls: label === '高' ? 'green' : (label === '中' ? 'amber' : 'red')};
}
function sectorSafety(a){
  const dy = sectorNum(a.dy);
  const spread = dy === null ? null : dy - SECTOR_TREASURY;
  const cert = sectorNumeric(a.certainty_score, 50);
  let label = '偏薄', cls = 'safety-bad';
  if (spread !== null && spread >= 0.5 && cert >= 60) { label = '较安全'; cls = 'safety-good'; }
  else if ((spread !== null && spread >= 0) || cert >= 50) { label = '一般'; cls = 'safety-mid'; }
  return {spread, label, cls};
}
function sectorVerdict(a){
  const temp = a.temperature || '';
  const action = a.action || '';
  const opp = sectorNumeric(a.opportunity_score ?? a.score, 50);
  const cert = sectorNumeric(a.certainty_score, 50);
  if (['高估','偏高'].includes(temp) || action.includes('低配') || action.includes('回避')) {
    return {key:'avoid', label:'偏贵·暂缓', cls:'red', rank:3};
  }
  if (opp >= 60 && cert >= 60) return {key:'priority', label:'优先配置', cls:'green', rank:0};
  if (opp >= 60) return {key:'watch', label:'逢低关注', cls:'teal', rank:1};
  return {key:'neutral', label:'中性观察', cls:'amber', rank:2};
}
function sectorPctCell(v, kind='pe'){
  const n = sectorNum(v);
  if (n === null) return '<span class="muted">—</span>';
  let cls = '';
  if (kind === 'dy') cls = n >= 70 ? 'good' : (n <= 30 ? 'bad' : '');
  else cls = n <= 30 ? 'good' : (n >= 70 ? 'bad' : '');
  return '<span class="pct ' + cls + '">' + n.toFixed(0) + '%</span>';
}
function sectorScoreCell(v){
  const n = sectorNumeric(v, 50);
  const cls = n >= 65 ? 'green' : (n >= 45 ? 'amber' : 'red');
  return '<span class="score ' + cls + '">' + n.toFixed(0) + '</span>';
}
function sectorBadge(label, cls){
  return '<span class="badge ' + cls + '">' + label + '</span>';
}
function renderSector(){
  const inds = DATA.industries || [];
  if (!inds.length) return;
  const rows = inds.map(a => ({a, v:sectorVerdict(a), g:sectorGrowth(a), s:sectorSafety(a)}))
    .sort((x, y) => x.v.rank - y.v.rank ||
      sectorNumeric(y.a.opportunity_score ?? y.a.score, 50) - sectorNumeric(x.a.opportunity_score ?? x.a.score, 50));

  const cheap = inds.filter(a => ['低估','偏低'].includes(a.temperature)).length;
  const rich = inds.filter(a => ['高估','偏高'].includes(a.temperature)).length;
  const peVals = inds.map(a => sectorNum(a.pe_pct)).filter(v => v !== null).sort((a, b) => a - b);
  const medianPe = peVals.length ? peVals[Math.floor(peVals.length / 2)] : null;
  const priority = rows.filter(r => r.v.key === 'priority').length;
  $('#sectorKpis').innerHTML =
    '<div class="kpi"><span>机会温度低估 / 偏低</span><b>' + cheap + '</b><em>/ ' + inds.length + ' 个一级行业</em></div>' +
    '<div class="kpi"><span>机会温度高估 / 偏高</span><b>' + rich + '</b><em>/ ' + inds.length + ' 个一级行业</em></div>' +
    '<div class="kpi"><span>PE 分位中位数</span><b>' + (medianPe === null ? '—' : medianPe.toFixed(0) + '%') + '</b><em>越低越便宜</em></div>' +
    '<div class="kpi"><span>优先配置候选</span><b>' + priority + '</b><em>机会分 ≥60 且确定性 ≥60</em></div>';

  const quads = [
    {cls:'q1', title:'便宜且有增长', desc:'估值分 ≥ 55 · 增长分 ≥ 60', test:r => sectorNumeric(r.a.valuation_score, 50) >= 55 && r.g.score >= 60},
    {cls:'q2', title:'便宜但增长弱', desc:'估值分 ≥ 55 · 增长分 < 60', test:r => sectorNumeric(r.a.valuation_score, 50) >= 55 && r.g.score < 60},
    {cls:'q3', title:'好行业但偏贵', desc:'估值分 < 55 · 增长分 ≥ 60', test:r => sectorNumeric(r.a.valuation_score, 50) < 55 && r.g.score >= 60},
    {cls:'q4', title:'又贵又缺增长', desc:'估值分 < 55 · 增长分 < 60', test:r => sectorNumeric(r.a.valuation_score, 50) < 55 && r.g.score < 60}
  ];
  $('#sectorQuadrants').innerHTML = quads.map(q => {
    const list = rows.filter(q.test);
    const chips = list.map(r =>
      '<span class="name-chip ' + r.v.cls + '">' + escHtml(r.a.name) + '<b>' +
      sectorNumeric(r.a.opportunity_score ?? r.a.score, 50).toFixed(0) + '</b></span>'
    ).join('') || '<span class="muted">暂无</span>';
    return '<article class="quad-card ' + q.cls + '"><div class="quad-head"><h3>' + q.title +
      '</h3><span>' + list.length + ' 个</span></div><p class="quad-desc">' + q.desc +
      '</p><div class="quad-list">' + chips + '</div></article>';
  }).join('');

  $('#sectorTable tbody').innerHTML = rows.map(({a, v, g, s}) => {
    const eg = sectorNum(a.earnings_growth);
    const roe = sectorNum(a.roe_avg);
    const pe = sectorNum(a.pe);
    const dy = sectorNum(a.dy);
    const cap = sectorNumeric(a.certainty_cap, 0.08) * 100;
    return '<tr data-verdict="' + v.key + '" data-score="' + sectorNumeric(a.opportunity_score ?? a.score, 50) + '">' +
      '<td class="name-cell"><strong>' + escHtml(a.name) + '</strong><span class="sub">' + escHtml(a.code) +
        ' · 置信' + escHtml(a.confidence || '—') +
        (sectorNum(a.history_years) === null ? '' : ' · ' + sectorNum(a.history_years).toFixed(1) + '年') +
        (a.cyclical ? ' · 周期' : '') + '</span></td>' +
      '<td>' + sectorBadge(v.label, v.cls) + '</td>' +
      '<td>' + sectorBadge(a.temperature || '—', SECTOR_TEMP_CLASS[a.temperature] || 'amber') + '</td>' +
      '<td>' + sectorScoreCell(a.opportunity_score ?? a.score) + '</td>' +
      '<td>' + (sectorNum(a.valuation_score) === null ? '—' : sectorNum(a.valuation_score).toFixed(0)) + '</td>' +
      '<td>' + (pe === null ? '—' : pe.toFixed(1)) + '</td>' +
      '<td>' + sectorPctCell(a.pe_pct, 'pe') + '</td>' +
      '<td>' + sectorPctCell(a.pb_pct, 'pb') + '</td>' +
      '<td>' + (dy === null ? '—' : dy.toFixed(2) + '%') + '</td>' +
      '<td><span class="' + s.cls + '">' + (s.spread === null ? '—' : (s.spread >= 0 ? '+' : '') + s.spread.toFixed(2) + 'pp') + '</span></td>' +
      '<td>' + sectorScoreCell(a.certainty_score) + '<span class="sub">上限 ' + cap.toFixed(0) + '%</span></td>' +
      '<td>' + (eg === null ? '—' : (eg * 100).toFixed(1) + '%') + '</td>' +
      '<td>' + (roe === null ? '—' : (roe * 100).toFixed(1) + '%') + '</td>' +
      '<td>' + sectorBadge(g.label + ' ' + g.score.toFixed(0), g.cls) + '</td>' +
    '</tr>';
  }).join('');
}

function applySectorFilter(f){
  $$('#sectorTable tbody tr').forEach(tr => {
    tr.style.display = (f === 'all' || tr.dataset.verdict === f) ? '' : 'none';
  });
}

function showTab(id, push=true){
  const map = {overview:'overview', industries:'industries', sector:'sector', resources:'resources', ai:'resources', allocation:'allocation', plan:'allocation', rebalance:'rebalance', rules:'rebalance', validation:'validation', research:'research'};
  const target = map[id] || 'overview';
  $$('.tab').forEach(t => t.classList.toggle('active', t.dataset.tab === target));
  $$('.tab-panel').forEach(p => p.classList.toggle('active', p.dataset.tab === target));
  if (push) {
    try { history.replaceState(null, '', '#' + target); }
    catch(e) { try { location.hash = target; } catch(e2) {} }
    const active = $('.tab-panel.active');
    if (active) {
      const top = active.getBoundingClientRect().top + window.scrollY - 56;
      window.scrollTo({top: Math.max(0, top), behavior:'smooth'});
    }
  }
}

function bind(){
  $$('.tab').forEach(t => t.addEventListener('click', () => showTab(t.dataset.tab)));
  window.addEventListener('hashchange', () => showTab(location.hash.replace('#','') || 'overview', false));
  $('#capital').addEventListener('input', () => {
    state.capital = Number($('#capital').value) || 0;
    updateAmounts(); calcRebalance();
  });
  $('#monthly').addEventListener('input', () => {
    state.monthly = Number($('#monthly').value) || 0;
    updateAmounts();
  });
  $$('.hold-input').forEach(inp => inp.addEventListener('input', calcRebalance));
  $('#calcRebalance').addEventListener('click', calcRebalance);
  $('#saveState').addEventListener('click', saveState);
  $('#resetState').addEventListener('click', () => {
    try { localStorage.removeItem('invest_compass_v1'); } catch(e) {}
    location.reload();
  });
  $$('#panel-industries .chip').forEach(btn => btn.addEventListener('click', () => {
    $$('#panel-industries .chip').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    applyFilter(btn.dataset.filter);
  }));
  $$('#sectorFilters .chip').forEach(btn => btn.addEventListener('click', () => {
    $$('#sectorFilters .chip').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    applySectorFilter(btn.dataset.verdict);
  }));
}

document.addEventListener('DOMContentLoaded', () => {
  loadState();
  $('#capital').value = state.capital;
  $('#monthly').value = state.monthly;
  $$('.hold-input').forEach(inp => { inp.value = state.holdings[inp.dataset.bucket] || 0; });
  bind();
  renderSector();
  updateAmounts();
  calcRebalance();
  showTab(location.hash.replace('#','') || 'overview', false);
});
"""
