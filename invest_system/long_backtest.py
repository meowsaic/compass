# -*- coding: utf-8 -*-
"""v3.2 现有策略的最长历史回测（2006-12 → 最新数据）。

为什么从 2006-12 开始：
- 申万一级行业月度估值从 2006-10 才有，策略的资源/价值桶需要它；
- 按季度末调仓，第一个可建仓的季末是 2006-12-31；
- 沪深300 价格从 2005-01 起，PE 用乐咕 2005-04 起的静态 PE 补齐 2011-06 前；
- 2 年期国债与标普500 也都覆盖 2005 年前，满足防御和海外仓。

输出：
- 长周期回测_2006-2026.html
- 长周期回测_2006-2026.md
- invest_system/data/long_backtest_results.json

运行：
    python -X utf8 invest_system/long_backtest.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))

import backtest as bt  # noqa: E402
import common  # noqa: E402
import fetch  # noqa: E402
import stress_2007 as stress  # noqa: E402
from common import ARCHIVE_REPORTS, DATA, load_config, now_str  # noqa: E402
from datasets import snapshot  # noqa: E402

START = "2006-12-31"
DESIGN_END = pd.Timestamp("2018-12-31")
VALID_START = pd.Timestamp("2019-01-01")

OUT_HTML = ARCHIVE_REPORTS / "长周期回测_2006-2026.html"
OUT_MD = ARCHIVE_REPORTS / "长周期回测_2006-2026.md"
OUT_JSON = DATA / "long_backtest_results.json"


def _log(msg: str) -> None:
    print(msg, flush=True)


def pct(x: float | None, d: int = 2) -> str:
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "—"
    return f"{x * 100:.{d}f}%"


def num(x: float | None, d: int = 2) -> str:
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "—"
    return f"{x:.{d}f}"


def nav_series(s: pd.Series, start: str, end: str) -> pd.Series:
    x = s.loc[start:end]
    return (1 + x).cumprod()


def table(headers: list[str], rows: list[list[str]], highlight: int | None = 0) -> str:
    out = ["<table><thead><tr>"]
    out += [f"<th>{h}</th>" for h in headers]
    out += ["</tr></thead><tbody>"]
    for i, row in enumerate(rows):
        cls = ' class="hl"' if highlight is not None and i == highlight else ""
        out.append(f"<tr{cls}>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>")
    out.append("</tbody></table>")
    return "".join(out)


def md_table(headers: list[str], rows: list[list[str]], align: list[str] | None = None) -> str:
    a = align or ["---"] * len(headers)
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(a) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(str(c) for c in row) + " |")
    return "\n".join(lines)


def _load_panels(sw_file: Path | None = None) -> dict[str, Any]:
    """加载面板；默认用已补齐的申万月度数据，避免缺月导致收益序列中断。"""
    path = sw_file or (DATA / "sw_monthly_filled.csv")
    if not path.exists():
        raise FileNotFoundError(f"缺少申万月度数据：{path}，请先运行 python invest_system/run.py data --rebuild")
    return bt.build_panels(sw_file=path, patch_pe=False)


def _last_on_or_before(df: pd.DataFrame, t: pd.Timestamp, col: str) -> float:
    sub = df[df["date"] <= t].dropna(subset=[col])
    if sub.empty:
        return float("nan")
    return float(sub.iloc[-1][col])


def main() -> None:
    cfg = load_config()
    _log("加载长周期面板...")
    panels = _load_panels()
    pe = stress.load_lg_pe()
    p_static, first_cs, filled_rows = stress.patch_panels(panels, pe, "static_pe")
    _log(
        f"面板 {panels['ret'].index.min().date()} → {panels['ret'].index.max().date()}；"
        f"中证 PE 起点 {first_cs.date()}，乐咕补齐 {filled_rows} 个交易日"
    )

    _log("运行 v3.2 长周期回测...")
    s, wlog, turnover_log = bt.run_weights(
        cfg, p_static, start=START, cache={}, wcache={}, tag="long"
    )
    _log(f"完成：{len(s)} 个月，{s.index.min().date()} → {s.index.max().date()}")

    _log("运行对照组合...")
    s_bench = bt.run_static({"cs:000300": 0.60, "defensive": 0.35, "gold": 0.05}, p_static, start=START)
    s_300 = bt.run_static({"cs:000300": 1.0}, p_static, start=START)
    s_static_now = bt.run_static(dict(wlog[-1]["weights"]), p_static, start=START)
    static_2008 = bt.metrics(bt.slice_period(s_static_now, "2008-01-01", "2008-12-31"))

    _log("运行 2011 起主基线（原始申万月度 + 乐咕 PE 补齐，复现现有主回测口径）...")
    base_panels = bt.build_panels(sw_file=DATA / "sw_monthly.csv", patch_pe=True)
    s_base, _, _ = bt.run_weights(cfg, base_panels, start="2011-03-31", cache={}, wcache={}, tag="base")

    full = bt.metrics(s)
    bench = bt.metrics(s_bench)
    hs300 = bt.metrics(s_300)
    static_now = bt.metrics(s_static_now)
    base = bt.metrics(s_base)
    ext_2011 = bt.metrics(bt.slice_period(s, "2011-04-01", s.index.max()))

    periods = [
        ("2007-2010 危机与复苏", "2007-01-01", "2010-12-31"),
        ("2011-2018 设计期", "2011-01-01", "2018-12-31"),
        ("2019-2026 验证期", "2019-01-01", str(s.index.max().date())),
    ]
    period_rows = []
    period_json: dict[str, Any] = {}
    for label, a, b in periods:
        ms = bt.metrics(bt.slice_period(s, a, b))
        mb = bt.metrics(bt.slice_period(s_bench, a, b))
        m3 = bt.metrics(bt.slice_period(s_300, a, b))
        period_json[label] = {"strategy": ms, "bench": mb, "hs300": m3}
        period_rows.append(
            [
                label,
                pct(ms["cagr"]),
                pct(mb["cagr"]),
                pct(m3["cagr"]),
                pct(ms["max_drawdown"]),
                num(ms["sharpe"]),
            ]
        )

    ys = bt.yearly_returns(s)
    yb = bt.yearly_returns(s_bench)
    y3 = bt.yearly_returns(s_300)
    yearly_rows = []
    yearly_json: dict[str, Any] = {}
    for year in range(2007, s.index.max().year + 1):
        key = str(year)
        yearly_json[key] = {
            "strategy": float(ys.get(pd.Timestamp(f"{year}-12-31"), np.nan)),
            "bench": float(yb.get(pd.Timestamp(f"{year}-12-31"), np.nan)),
            "hs300": float(y3.get(pd.Timestamp(f"{year}-12-31"), np.nan)),
        }
        yearly_rows.append(
            [
                key + ("*" if year == 2026 else ""),
                pct(yearly_json[key]["strategy"]),
                pct(yearly_json[key]["bench"]),
                pct(yearly_json[key]["hs300"]),
            ]
        )

    dd = stress.drawdown_detail(s)
    dd_bench = stress.drawdown_detail(s_bench)
    dd_300 = stress.drawdown_detail(s_300)

    # 关键季末的 ERP 与权益路径
    wmap = {r["date"]: r["weights"] for r in wlog}
    cs = p_static["cs"]["000300"]
    tr = p_static["treasury"]
    path_dates = [
        "2006-12-31", "2007-06-30", "2007-09-30", "2007-12-31",
        "2008-06-30", "2008-12-31", "2009-06-30", "2009-12-31",
    ] + [f"{y}-12-31" for y in range(2010, 2026)] + ["2026-09-30"]
    path_rows = []
    path_json = []
    for ds in path_dates:
        t = pd.Timestamp(ds)
        pe_v = _last_on_or_before(cs, t, "pe")
        y10 = _last_on_or_before(tr, t, "cn10y")
        erp = 100.0 / pe_v - y10 if pe_v and pe_v > 0 else float("nan")
        w = wmap.get(ds, {})
        eq = 1.0 - float(w.get("defensive", 0.0)) if w else float("nan")
        path_rows.append(
            [
                ds,
                num(pe_v),
                f"{y10:.2f}%" if np.isfinite(y10) else "—",
                f"{erp:+.2f}%" if np.isfinite(erp) else "—",
                pct(eq, 1),
            ]
        )
        path_json.append(
            {"date": ds, "pe": pe_v, "y10": y10, "erp": erp, "equity": eq}
        )

    avg_equity = float(np.mean([1.0 - r["weights"].get("defensive", 0.0) for r in wlog]))
    latest_w = wlog[-1]
    total_turnover = sum(t for _, t in turnover_log)
    avg_turnover = total_turnover / max(len(turnover_log), 1)

    # 图表
    chart_full = bt.svg_lines(
        {
            "v3.2 长周期": nav_series(s, "2007-01-01", "2026-11-30"),
            "60/35/5": nav_series(s_bench, "2007-01-01", "2026-11-30"),
            "沪深300": nav_series(s_300, "2007-01-01", "2026-11-30"),
        },
        height=400,
    )
    chart_cycle = bt.svg_lines(
        {
            "v3.2 长周期": nav_series(s, "2007-01-01", "2010-12-31"),
            "60/35/5": nav_series(s_bench, "2007-01-01", "2010-12-31"),
            "沪深300": nav_series(s_300, "2007-01-01", "2010-12-31"),
        },
        height=340,
    )
    dd_chart = bt.svg_drawdown(s, "v3.2 长周期", height=230)

    main_rows = [
        ["v3.2 长周期", "2007-01 ~ 2026-11", pct(full["total_return"]),
         pct(full["cagr"]), pct(full["vol"]), num(full["sharpe"]),
         pct(full["max_drawdown"]), num(full["calmar"])],
        ["v3.2 主基线", "2011-04 ~ 2026-11", pct(base["total_return"]),
         pct(base["cagr"]), pct(base["vol"]), num(base["sharpe"]),
         pct(base["max_drawdown"]), num(base["calmar"])],
        ["v3.2 长周期同窗口", "2011-04 ~ 2026-11", pct(ext_2011["total_return"]),
         pct(ext_2011["cagr"]), pct(ext_2011["vol"]), num(ext_2011["sharpe"]),
         pct(ext_2011["max_drawdown"]), num(ext_2011["calmar"])],
        ["60/35/5", "2007-01 ~ 2026-11", pct(bench["total_return"]),
         pct(bench["cagr"]), pct(bench["vol"]), num(bench["sharpe"]),
         pct(bench["max_drawdown"]), num(bench["calmar"])],
        ["沪深300", "2007-01 ~ 2026-11", pct(hs300["total_return"]),
         pct(hs300["cagr"]), pct(hs300["vol"]), num(hs300["sharpe"]),
         pct(hs300["max_drawdown"]), num(hs300["calmar"])],
        ["静态当前配置（前视诊断）", "2007-01 ~ 2026-11", pct(static_now["total_return"]),
         pct(static_now["cagr"]), pct(static_now["vol"]), num(static_now["sharpe"]),
         pct(static_now["max_drawdown"]), num(static_now["calmar"])],
    ]

    excess_full = full["cagr"] - bench["cagr"]
    excess_valid = period_json["2019-2026 验证期"]["strategy"]["cagr"] - period_json[
        "2019-2026 验证期"
    ]["bench"]["cagr"]
    dd_improve = full["max_drawdown"] - bench["max_drawdown"]

    result = {
        "schema_version": 2,
        "config_version": str(cfg.get("meta", {}).get("version", "unknown")),
        "generated_at": now_str(),
        "data_as_of": str(s.index.max().date()),
        "params": {"start": START, "benchmark": "60/35/5", "fees": "同主回测"},
        "window": {"start": "2006-12-31", "end": str(s.index.max().date()), "months": len(s)},
        "data": {
            "sw_monthly_filled": {
                "start": str(panels["ret"].index.min().date()),
                "end": str(panels["ret"].index.max().date()),
                "months": int(len(panels["ret"])),
            },
            "csindex_pe_first": str(first_cs.date()),
            "legulegu_patched_days": int(filled_rows),
            "pe_source": "乐咕乐股静态 PE（2005-04 起）补齐 2011-06 前；之后用中证指数 PE",
            "note": "使用 sw_monthly_filled.csv 的完整月度面板；原始 sw_monthly.csv 缺 6 个月。",
        },
        "metrics": {
            "strategy": full,
            "base_2011": base,
            "extended_2011": ext_2011,
            "bench_60_35_5": bench,
            "hs300": hs300,
            "static_current": static_now,
            "static_current_2008": static_2008,
        },
        "periods": period_json,
        "yearly": yearly_json,
        "drawdown": {"strategy": dd, "bench": dd_bench, "hs300": dd_300},
        "erp_path": path_json,
        "average_equity": avg_equity,
        "average_quarterly_turnover": avg_turnover,
        "latest_weights": latest_w,
        "weight_log": wlog,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, default=float), encoding="utf-8"
    )

    # ------------------------------------------------------------------
    # HTML 报告
    # ------------------------------------------------------------------
    css = bt.CSS
    html = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>长周期回测 2006-2026 · 个人投资罗盘</title>
<style>{css}
.lead{{font-size:14px;color:#4b453d}}
.small{{font-size:11px;color:#726c62}}
.two{{display:grid;grid-template-columns:1fr 1fr;gap:14px}}
@media(max-width:900px){{.two{{grid-template-columns:1fr}}}}
</style></head><body>
<div class="hero"><div class="hero-inner">
<div class="eyebrow">LONG-HORIZON BACKTEST · 2006-12 → 2026-11</div>
<h1>长周期回测：v3.2 现有策略</h1>
<p class="lede">把当前采用的 v3.2 规则放回 2006 年末开始的完整周期：2007 泡沫、2008 崩盘、2009 复苏、2015 股灾、2018 熊市、2020 疫情、2022 股债双杀，以及 2026 年最新数据。不新增规则，不按样本内最优调参。</p>
</div></div>
<div class="wrap">

<div class="kpis">
<div class="kpi"><span>2007-2026 年化</span><b>{pct(full['cagr'])}</b><em>{len(s)} 个月，累计 {pct(full['total_return'])}</em></div>
<div class="kpi"><span>最大回撤</span><b>{pct(full['max_drawdown'])}</b><em>{dd['peak']} → {dd['trough']}</em></div>
<div class="kpi"><span>2008 年</span><b>{pct(yearly_json['2008']['strategy'])}</b><em>沪深300：{pct(yearly_json['2008']['hs300'])}</em></div>
<div class="kpi"><span>相对 60/35/5 年化超额</span><b>{excess_full*100:+.2f}pp</b><em>回撤改善 {dd_improve*100:.2f}pp</em></div>
</div>

<div class="callout green"><b>结论先行：</b>v3.2 在 2007-2026 的 {len(s)} 个月里年化 <b>{pct(full['cagr'])}</b>、最大回撤 <b>{pct(full['max_drawdown'])}</b>、Sharpe {num(full['sharpe'])}、Calmar {num(full['calmar'])}。2008 年只亏 {pct(yearly_json['2008']['strategy'])}，同期 60/35/5 为 {pct(yearly_json['2008']['bench'])}、沪深300 为 {pct(yearly_json['2008']['hs300'])}。代价是 2007 年 Q1 的 36% 权益在 Q2 降到 0%，全年只赚 {pct(yearly_json['2007']['strategy'])}，同期 60/35/5 为 {pct(yearly_json['2007']['bench'])}。</div>

<div class="panel"><h2>1. 核心指标</h2>
{table(['组合', '区间', '累计收益', '年化', '年化波动', 'Sharpe', '最大回撤', 'Calmar'], main_rows)}
<p class="note">“v3.2 主基线”沿用现有 2011 起、未补乐咕 PE 的主回测口径；“v3.2 长周期同窗口”是同一策略在补齐 PE 后 2011-2026 的切片，用于检查延长样本是否改变结论。“静态当前配置”用 2026-09-30 的目标权重从 2007 年静态持有，含前视，只作诊断。成本口径：A股 ETF 0.5%/年、QDII 0.8%/年、短债/货币 0.2%/年；交易成本单边 0.1% × 换手。</p>
</div>

<div class="panel"><h2>2. 分段表现</h2>
{table(['区间', '策略年化', '60/35/5', '沪深300', '策略最大回撤', '策略 Sharpe'], period_rows)}
<p class="note">2007-2010 包含 2008 崩盘与 2009 复苏；2011-2018 与 2019-2026 沿用原主回测的设计期/验证期划分。分段只用于观察稳定性，不用于调参。</p>
</div>

<div class="panel"><h2>3. 年度收益</h2>
{table(['年份', 'v3.2 长周期', '60/35/5', '沪深300'], yearly_rows)}
<p class="note">* 2026 年截至 11 月 30 日，不是完整自然年。2007 年从 1 月开始，因为首次建仓在 2006-12-31。</p>
</div>

<div class="panel"><h2>4. 净值与回撤</h2>
<h3>2007-01 至 2026-11</h3>
{chart_full}
<h3>2007-01 至 2010-12（危机区间放大）</h3>
{chart_cycle}
<h3>v3.2 长周期回撤</h3>
{dd_chart}
<p class="note">净值从 2007-01 的 1.0 起算；策略、60/35/5、沪深300 同起点。回撤峰谷：策略 {dd['peak']} → {dd['trough']}（{pct(dd['dd'])}）；60/35/5 {dd_bench['peak']} → {dd_bench['trough']}（{pct(dd_bench['dd'])}）；沪深300 {dd_300['peak']} → {dd_300['trough']}（{pct(dd_300['dd'])}）。</p>
</div>

<div class="panel"><h2>5. ERP 与权益仓位路径</h2>
{table(['季末', '沪深300 PE', '10Y 国债', 'ERP', '目标权益'], path_rows, highlight=None)}
<p class="note">ERP = 1/PE − 10 年国债收益率。2006-12 至 2011-06 使用乐咕月度静态 PE（季度末取上一可得月末值，避免未来函数）；2011-06 之后使用中证指数 PE。目标权益 = 1 − 防御权重。</p>
</div>

<div class="panel"><h2>6. 数据、方法与最长窗口</h2>
<ul class="lead">
<li><b>为什么是 2006-12：</b>策略的资源/价值桶需要申万一级行业月度估值，数据从 2006-10 起；按季度末建仓，第一个完整季末是 2006-12-31。沪深300 价格 2005-01 起、乐咕 PE 2005-04 起、2 年期国债 2005-01 起、标普500 2004-01 起，都不构成更早的约束。再往前只能用缺失行业桶的残缺配置，不是同一策略。</li>
<li><b>数据面板：</b>申万月度 2006-10 → 2026-11（使用补齐后的完整 242 个月）；沪深300 PE：乐咕 2005-04 → 2011-06，中证 2011-06 → 2026-11；10Y/2Y 国债 2005-01 → 2026-11；标普500 2004-01 →，纳指 2014-02 →（2014 年前海外仓全部用标普500 代理）。</li>
<li><b>回测规则：</b>季度末用当时可得数据重算 ERP、估值分位和桶权重，下一季度持有；不新增止盈、止损或行业轮动规则；换手成本单边 0.1%。</li>
<li><b>关键局限：</b>930955 的 PE 从 2017-05 才有，2017 年前红利桶估值纪律未生效；申万行业分类在 2014、2021 年调整（2006-2013 只有 16 个一级行业）；红利低波指数为回溯编制，早期无可交易 ETF；ETF 用指数收益代理，未计跟踪误差、QDII 溢价、红利税、赎回费和冲击成本。2007-2012 的结果应视为“规则压力参考”，不是可复制的实盘业绩。</li>
<li><b>数据清单：</b>每个缓存文件的来源、频率、时间范围与校验值见 <code>数据集说明.md</code> 与 <code>invest_system/data/manifest.json</code>。</li>
</ul>
</div>

<div class="panel"><h2>7. 结论</h2>
<ol class="lead">
<li><b>规则跨周期成立，但 8% 不能直接外推。</b>2007-2026 年化 {pct(full['cagr'])}，高于 2011 起的 {pct(base['cagr'])}；这主要是 2009 年 {pct(yearly_json['2009']['strategy'])} 与 2014-2015 牛市贡献。长样本被少数强反弹年份拉高，未来中枢更应参考 2011-2026 的 6%-7%，而不是 8% 以上。</li>
<li><b>尾部保护来自 ERP 减仓，不是黄金/短债。</b>2007 年权益从 36% 降到 0%，2008 年中才回到 36%，2008-12 加到 58.5%；2008 年 {pct(yearly_json['2008']['strategy'])}，最大回撤 {pct(full['max_drawdown'])}。不执行 ERP 的静态当前配置，2008 年约 {pct(static_2008['total_return'])}，全期最大回撤 {pct(static_now['max_drawdown'])}。</li>
<li><b>超额主要来自熊市少亏。</b>全期相对 60/35/5 年化超额 {excess_full*100:+.2f}pp，最大回撤少 {dd_improve*100:.2f}pp；验证期 2019-2026 年化超额仍有 {excess_valid*100:+.2f}pp，但没有 2007-2010 那么夸张。</li>
<li><b>最难执行的是 2007 年。</b>Q1 还有 36% 权益，Q2 起连续三个季度 0%，全年只赚 {pct(yearly_json['2007']['strategy'])}，同期 60/35/5 为 {pct(yearly_json['2007']['bench'])}。如果无法接受这段，规则在实盘会被放弃，回测收益没有意义。</li>
<li><b>定位不变：</b>这是一套“熊市少亏、牛市少赚”的规则化配置，不是高收益策略；最长样本只是补足尾部认知，不改变 v3.2 的仓位与标的选择。</li>
</ol>
</div>

<p class="small">生成于 {result['generated_at']} ｜ 数据截止 {result['window']['end']} ｜ 平均权益 {pct(avg_equity, 1)} ｜ 平均季度换手 {pct(avg_turnover, 1)} ｜ 本文由脚本自动生成，不构成投资建议。</p>
<footer class="small"><a href="../../投资仪表盘.html" style="color:inherit">返回仪表盘</a> ｜ <a href="../../数据集说明.md" style="color:inherit">数据集说明</a></footer>
</div></body></html>"""
    OUT_HTML.write_text(html, encoding="utf-8")

    # ------------------------------------------------------------------
    # Markdown 报告
    # ------------------------------------------------------------------
    md = []
    md.append("# 长周期回测：v3.2 现有策略（2006-12 → 2026-11）\n")
    md.append(
        f"> 回测区间：2006-12-31 首次建仓 → {s.index.max().date()}，共 {len(s)} 个月度观测、{len(wlog)} 次季度调仓。\n"
        f"> 数据：申万一级行业月度估值（补齐缺失月份，2006-10 起）、沪深300 价格与 PE、乐咕沪深300 PE（2005-04 起）、10Y/2Y 国债、标普500。\n"
        f"> 基准：60% 沪深300 + 35% 防御 + 5% 黄金；另有沪深300 全仓与静态当前配置作对照。\n"
        f"> 费用：A股 ETF 0.5%/年、QDII 0.8%/年、短债/货币 0.2%/年；单边交易成本 0.1%。\n"
    )
    md.append("## 0. 结论先行\n")
    md.append(
        f"1. **2007-2026 年化 {pct(full['cagr'])}、最大回撤 {pct(full['max_drawdown'])}、Sharpe {num(full['sharpe'])}、Calmar {num(full['calmar'])}。** 累计 {pct(full['total_return'])}，{len(s)} 个月。\n"
        f"2. **2008 年只亏 {pct(yearly_json['2008']['strategy'])}**，同期 60/35/5 为 {pct(yearly_json['2008']['bench'])}、沪深300 为 {pct(yearly_json['2008']['hs300'])}；2009 年反弹 {pct(yearly_json['2009']['strategy'])}。\n"
        f"3. **代价是 2007 年。** Q1 还有 36% 权益，Q2 起连续三个季度 0%，全年只赚 {pct(yearly_json['2007']['strategy'])}，同期 60/35/5 为 {pct(yearly_json['2007']['bench'])}。这是规则主动选择，不是数据缺失。\n"
        f"4. **全期相对 60/35/5 年化超额 {excess_full*100:+.2f}pp，回撤改善 {dd_improve*100:.2f}pp。** 验证期 2019-2026 年化超额 {excess_valid*100:+.2f}pp，优势衰减但仍为正。\n"
        f"5. **8% 不能直接外推。** 2007-2026 年化 {pct(full['cagr'])} 高于 2011 起的 {pct(base['cagr'])}，主要因为 2009 年 {pct(yearly_json['2009']['strategy'])} 与 2014-2015 牛市；未来中枢更应参考 2011-2026 的 6%-7%。\n"
    )
    md.append("## 1. 核心指标\n")
    md.append(
        md_table(
            ["组合", "区间", "累计收益", "年化", "年化波动", "Sharpe", "最大回撤", "Calmar"],
            main_rows,
            ["---", "---", "---:", "---:", "---:", "---:", "---:", "---:"],
        )
    )
    md.append(
        "\n> “v3.2 主基线”沿用现有 2011 起、未补乐咕 PE 的主回测口径；“v3.2 长周期同窗口”是补齐 PE 后 2011-2026 的切片。“静态当前配置”用 2026-09-30 目标权重从 2007 年静态持有，含前视，只作诊断。\n"
    )
    md.append("## 2. 分段表现\n")
    md.append(
        md_table(
            ["区间", "策略年化", "60/35/5", "沪深300", "策略最大回撤", "策略 Sharpe"],
            period_rows,
            ["---", "---:", "---:", "---:", "---:", "---:"],
        )
    )
    md.append("\n## 3. 年度收益\n")
    md.append(
        md_table(
            ["年份", "v3.2 长周期", "60/35/5", "沪深300"],
            yearly_rows,
            ["---", "---:", "---:", "---:"],
        )
    )
    md.append("\n\\* 2026 年截至 11 月 30 日，不是完整自然年。\n")
    md.append("## 4. 回撤明细\n")
    md.append(
        f"- v3.2 长周期：{dd['peak']} → {dd['trough']}，**{pct(dd['dd'])}**\n"
        f"- 60/35/5：{dd_bench['peak']} → {dd_bench['trough']}，{pct(dd_bench['dd'])}\n"
        f"- 沪深300：{dd_300['peak']} → {dd_300['trough']}，{pct(dd_300['dd'])}\n"
    )
    md.append("\n## 5. ERP 与权益仓位路径\n")
    md.append(
        md_table(
            ["季末", "沪深300 PE", "10Y 国债", "ERP", "目标权益"],
            path_rows,
            ["---", "---:", "---:", "---:", "---:"],
        )
    )
    md.append(
        "\n> ERP = 1/PE − 10 年国债收益率。2011-06 前用乐咕月度静态 PE（季度末取上一可得月末值，避免未来函数），之后用中证指数 PE。\n"
    )
    md.append("## 6. 数据、方法与最长窗口\n")
    md.append(
        "- **为什么是 2006-12：** 策略的资源/价值桶需要申万一级行业月度估值，数据从 2006-10 起；按季度末建仓，第一个完整季末是 2006-12-31。沪深300 价格、乐咕 PE、2 年期国债、标普500 都覆盖更早，不构成约束。\n"
        "- **数据面板：** 申万月度 2006-10 → 2026-11（补齐后的完整 242 个月）；沪深300 PE：乐咕 2005-04 → 2011-06，中证 2011-06 → 2026-11；10Y/2Y 国债 2005-01 → 2026-11；标普500 2004-01 →；纳指 2014-02 →（2014 年前海外仓全部用标普500 代理）。\n"
        "- **回测规则：** 季度末用当时可得数据重算 ERP、估值分位和桶权重，下一季度持有；不新增止盈、止损或行业轮动规则；换手成本单边 0.1%。\n"
        "- **关键局限：** 930955 的 PE 从 2017-05 才有，2017 年前红利桶估值纪律未生效；申万行业分类在 2014、2021 年调整（2006-2013 只有 16 个一级行业）；红利低波指数为回溯编制，早期无可交易 ETF；ETF 用指数收益代理，未计跟踪误差、QDII 溢价、红利税、赎回费和冲击成本。2007-2012 的结果应视为规则压力参考，不是可复制实盘业绩。\n"
        "- **数据清单：** 每个缓存文件的来源、频率、时间范围与校验值见 `数据集说明.md` 与 `invest_system/data/manifest.json`。\n"
    )
    md.append("## 7. 复现\n")
    md.append("```powershell\npython -X utf8 invest_system\\long_backtest.py\n```\n")
    md.append(
        f"\n生成于 {result['generated_at']} ｜ 数据截止 {result['window']['end']} ｜ "
        f"平均权益 {pct(avg_equity, 1)} ｜ 平均季度换手 {pct(avg_turnover, 1)} ｜ 不构成投资建议。\n"
    )
    OUT_MD.write_text("\n".join(md), encoding="utf-8")

    _log(f"已生成 {OUT_HTML}")
    _log(f"已生成 {OUT_MD}")
    _log(f"已写入 {OUT_JSON}")
    _log(
        f"2007-2026：年化 {pct(full['cagr'])}，回撤 {pct(full['max_drawdown'])}，"
        f"2008 年 {pct(yearly_json['2008']['strategy'])}，"
        f"相对 60/35/5 超额 {excess_full*100:+.2f}pp"
    )

    snapshot()


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    main()
