"""当前策略的最长历史回测（2006-12 → 最新数据）。

为什么从 2006-12 开始：
- 申万一级行业月度估值从 2006-10 才有，策略的资源/价值桶需要它；
- 按季度末调仓，第一个可建仓的季末是 2006-12-31；
- 沪深300 价格从 2005-01 起，PE 用乐咕 2005-04 起的静态 PE 补齐 2011-06 前；
- 2 年期国债与标普500 也都覆盖 2005 年前，满足防御和海外仓。

输出：
- 长周期回测.html

运行：
    python -m compass validation
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from compass import SCHEMA_VERSION, __version__
from compass.config import load_config, policy_fingerprint
from compass.domain.allocation import erp_value
from compass.domain.metrics import drawdown_detail, metrics, nav_series, slice_period, yearly_returns
from compass.domain.serialization import now_str
from compass.domain.types import Panels
from compass.engine import backtest as bt
from compass.engine.panels import build_panels, panels_fingerprint
from compass.logging import log as _log
from compass.paths import REPORTS
from compass.render.backtest_report import REPORT_CSS, svg_drawdown, svg_lines
from compass.render.html import table
from compass.research import stress
from compass.research.common import num, pct
from compass.storage.repositories import Store

START = "2006-12-31"
OUT_HTML = REPORTS / "长周期回测.html"


def _load_panels(store: Store, config: dict) -> Panels:
    """加载与主回测一致的连续月度面板，避免缺月扭曲收益与年化。"""
    return build_panels(store, config, patch_pe=False)


def _last_on_or_before(df: pd.DataFrame, t: pd.Timestamp, col: str) -> float:
    sub = df[df["date"] <= t].dropna(subset=[col])
    if sub.empty:
        return float("nan")
    return float(sub.iloc[-1][col])


def main(store: Store | None = None, config: dict | None = None) -> dict[str, Any]:
    cfg = config or load_config().raw
    version = str(cfg.get("meta", {}).get("version", "unknown"))
    start = str(((cfg.get("research") or {}).get("long_window") or {}).get("start", START))
    _log("加载长周期面板...")
    store = store or Store()
    panels = _load_panels(store, cfg)
    if panels.ret.index.min() > pd.Timestamp(start):
        raise RuntimeError(
            f"[长周期] 申万月度面板起点 {panels.ret.index.min().date()} 晚于 {start}；"
            "请先运行 python -m compass update 回补完整月度历史"
        )
    pe = stress.load_lg_pe(store=store)
    p_static, first_cs, filled_rows = stress.patch_panels(panels, pe, "static_pe")
    _log(
        f"面板 {panels.ret.index.min().date()} → {panels.ret.index.max().date()}；"
        f"中证 PE 起点 {first_cs.date()}，乐咕补齐 {filled_rows} 个交易日"
    )

    _log(f"运行配置 v{cfg['meta']['version']} / 引擎 {__version__} 长周期回测...")
    s, wlog, turnover_log = bt.run_weights(
        cfg, p_static, start=start, cache={}, wcache={}, tag="long"
    )
    _log(f"完成：{len(s)} 个月，{s.index.min().date()} → {s.index.max().date()}")

    _log("运行对照组合...")
    # 黄金长历史 2016-12 才开始；长周期基准使用全期完整的 60/40，不把早期黄金缺失当 0。
    s_bench = bt.run_static({"cs:000300": 0.60, "defensive": 0.40}, p_static, start=start)
    s_300 = bt.run_static({"cs:000300": 1.0}, p_static, start=start)
    s_static_now = bt.run_static(dict(wlog[-1]["weights"]), p_static, start=start)
    static_2008 = metrics(slice_period(s_static_now, "2008-01-01", "2008-12-31"))

    _log("运行 2011 起主基线（与主回测相同的连续月度面板）...")
    base_panels = build_panels(store, cfg, patch_pe=True)
    s_base, _, _ = bt.run_weights(cfg, base_panels, start="2011-03-31", cache={}, wcache={}, tag="base")

    full = metrics(s)
    bench = metrics(s_bench)
    hs300 = metrics(s_300)
    static_now = metrics(s_static_now)
    base = metrics(s_base)
    ext_2011 = metrics(slice_period(s, "2011-04-01", s.index.max()))
    end = s.index.max()

    periods = [
        ("2007-2010 危机与复苏", "2007-01-01", "2010-12-31"),
        ("2011-2018 设计期", "2011-01-01", "2018-12-31"),
        (f"2019-{end.year} 验证期", "2019-01-01", str(end.date())),
    ]
    period_rows = []
    period_json: dict[str, Any] = {}
    for label, a, b in periods:
        ms = metrics(slice_period(s, a, b))
        mb = metrics(slice_period(s_bench, a, b))
        m3 = metrics(slice_period(s_300, a, b))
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

    ys = yearly_returns(s)
    yb = yearly_returns(s_bench)
    y3 = yearly_returns(s_300)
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
                key + ("*" if year == end.year else ""),
                pct(yearly_json[key]["strategy"]),
                pct(yearly_json[key]["bench"]),
                pct(yearly_json[key]["hs300"]),
            ]
        )

    dd = drawdown_detail(s)
    dd_bench = drawdown_detail(s_bench)
    dd_300 = drawdown_detail(s_300)

    # 关键季末的 ERP 与权益路径
    wmap = {r["date"]: r["weights"] for r in wlog}
    cs = p_static.cs["000300"]
    tr = p_static.treasury
    path_dates = [
        "2006-12-31", "2007-06-30", "2007-09-30", "2007-12-31",
        "2008-06-30", "2008-12-31", "2009-06-30", "2009-12-31",
    ] + [f"{y}-12-31" for y in range(2010, end.year)] + [str(end.date())]
    path_rows = []
    path_json = []
    for ds in path_dates:
        t = pd.Timestamp(ds)
        pe_col = "pe_erp" if "pe_erp" in cs.columns else "pe"
        pe_v = _last_on_or_before(cs, t, pe_col)
        y10 = _last_on_or_before(tr, t, "cn10y")
        try:
            erp = erp_value(pe_v, y10)
        except ValueError:
            erp = float("nan")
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
    chart_full = svg_lines(
        {
            f"v{version} 长周期": nav_series(s, "2007-01-01", str(end.date())),
            "60/40": nav_series(s_bench, "2007-01-01", str(end.date())),
            "沪深300": nav_series(s_300, "2007-01-01", str(end.date())),
        },
        height=400,
    )
    chart_cycle = svg_lines(
        {
            f"v{version} 长周期": nav_series(s, "2007-01-01", "2010-12-31"),
            "60/40": nav_series(s_bench, "2007-01-01", "2010-12-31"),
            "沪深300": nav_series(s_300, "2007-01-01", "2010-12-31"),
        },
        height=340,
    )
    dd_chart = svg_drawdown(s, f"v{version} 长周期", height=230)
    base_start = str(s_base.index.min().date())
    base_end = str(s_base.index.max().date())
    full_label = f"2007-01 ~ {end.strftime('%Y-%m')}"
    base_label = f"{base_start[:7]} ~ {base_end[:7]}"

    def equity_at(day: str) -> float | None:
        w = wmap.get(day)
        return None if w is None else 1 - float(w.get("defensive", 0))

    eq_2008_12 = equity_at("2008-12-31")
    equity_path = " → ".join(
        pct(x, 0) for x in (
            equity_at("2006-12-31"), equity_at("2007-03-31"), equity_at("2007-06-30"),
            equity_at("2008-06-30"), eq_2008_12,
        ) if x is not None
    )
    zero_2007 = sum(
        1 for r in wlog
        if r["date"].startswith("2007") and r["weights"].get("defensive", 0) >= 0.999
    )
    latest_target_date = wlog[-1]["date"]

    main_rows = [
        [f"v{version} 长周期", full_label, pct(full["total_return"]),
         pct(full["cagr"]), pct(full["vol"]), num(full["sharpe"]),
         pct(full["max_drawdown"]), num(full["calmar"])],
        [f"v{version} 主基线", base_label, pct(base["total_return"]),
         pct(base["cagr"]), pct(base["vol"]), num(base["sharpe"]),
         pct(base["max_drawdown"]), num(base["calmar"])],
        [f"v{version} 长周期同窗口", base_label, pct(ext_2011["total_return"]),
         pct(ext_2011["cagr"]), pct(ext_2011["vol"]), num(ext_2011["sharpe"]),
         pct(ext_2011["max_drawdown"]), num(ext_2011["calmar"])],
        ["60/40", full_label, pct(bench["total_return"]),
         pct(bench["cagr"]), pct(bench["vol"]), num(bench["sharpe"]),
         pct(bench["max_drawdown"]), num(bench["calmar"])],
        ["沪深300", full_label, pct(hs300["total_return"]),
         pct(hs300["cagr"]), pct(hs300["vol"]), num(hs300["sharpe"]),
         pct(hs300["max_drawdown"]), num(hs300["calmar"])],
        ["静态当前配置（前视诊断）", full_label, pct(static_now["total_return"]),
         pct(static_now["cagr"]), pct(static_now["vol"]), num(static_now["sharpe"]),
         pct(static_now["max_drawdown"]), num(static_now["calmar"])],
    ]

    excess_full = full["cagr"] - bench["cagr"]
    valid_key = periods[-1][0]
    excess_valid = period_json[valid_key]["strategy"]["cagr"] - period_json[valid_key]["bench"]["cagr"]
    dd_improve = full["max_drawdown"] - bench["max_drawdown"]

    result = {
        "schema_version": SCHEMA_VERSION,
        "engine_version": __version__,
        "config_version": version,
        "config_hash": policy_fingerprint(cfg),
        "data_fingerprint": panels_fingerprint(panels),
        "generated_at": now_str(),
        "data_as_of": str(end.date()),
        "params": {"start": start, "benchmark": "60/40", "fees": "同主回测"},
        "window": {"start": start, "end": str(end.date()), "months": len(s)},
        "data": {
            "sw_monthly_filled": {
                "start": str(panels.ret.index.min().date()),
                "end": str(panels.ret.index.max().date()),
                "months": int(len(panels.ret)),
            },
            "csindex_pe_first": str(first_cs.date()),
            "legulegu_patched_days": int(filled_rows),
            "pe_source": f"乐咕乐股静态 PE（{pe['date'].min().date()} 起）补齐中证 PE 起点之前；之后用中证指数 PE",
            "note": "使用 SQLite 中的连续月度面板，避免缺月扭曲收益与年化。",
        },
        "metrics": {
            "strategy": full,
            "base_2011": base,
            "extended_2011": ext_2011,
            "bench_60_40": bench,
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
    # ------------------------------------------------------------------
    # HTML 报告
    # ------------------------------------------------------------------
    css = REPORT_CSS
    html = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>长周期回测 · 个人投资罗盘 v{version}</title>
<style>{css}</style></head><body>
<div class="hero"><div class="hero-inner">
<div class="eyebrow">LONG-HORIZON BACKTEST · 2006-12 → {end.strftime('%Y-%m')}</div>
<h1>长周期回测：v{version} 现有策略</h1>
<p class="lede">把当前采用的 v{version} 规则放回 2006 年末开始的完整周期：2007 泡沫、2008 崩盘、2009 复苏、2015 股灾、2018 熊市、2020 疫情、2022 股债双杀，以及最新数据。不新增规则，不按样本内最优调参。</p>
</div></div>
<div class="wrap">

<div class="kpis">
<div class="kpi"><span>2007-{end.year} 年化</span><b>{pct(full['cagr'])}</b><em>{len(s)} 个月，累计 {pct(full['total_return'])}</em></div>
<div class="kpi"><span>最大回撤</span><b>{pct(full['max_drawdown'])}</b><em>{dd['peak']} → {dd['trough']}</em></div>
<div class="kpi"><span>2008 年</span><b>{pct(yearly_json['2008']['strategy'])}</b><em>沪深300：{pct(yearly_json['2008']['hs300'])}</em></div>
<div class="kpi"><span>相对 60/40 年化超额</span><b>{excess_full*100:+.2f}pp</b><em>回撤改善 {dd_improve*100:.2f}pp</em></div>
</div>

<div class="callout green"><b>结论先行：</b>v{version} 在 2007-{end.year} 的 {len(s)} 个月里年化 <b>{pct(full['cagr'])}</b>、最大回撤 <b>{pct(full['max_drawdown'])}</b>、Sharpe {num(full['sharpe'])}、Calmar {num(full['calmar'])}。2008 年 {pct(yearly_json['2008']['strategy'])}，同期 60/40 为 {pct(yearly_json['2008']['bench'])}、沪深300 为 {pct(yearly_json['2008']['hs300'])}。代价是 2007 年权益路径 {equity_path}，全年只赚 {pct(yearly_json['2007']['strategy'])}，同期 60/40 为 {pct(yearly_json['2007']['bench'])}。</div>

<div class="panel"><h2>1. 核心指标</h2>
{table(['组合', '区间', '累计收益', '年化', '年化波动', 'Sharpe', '最大回撤', 'Calmar'], main_rows)}
<p class="note">“v{version} 主基线”与主回测使用同一连续月度面板和同一 ERP 口径（2011-06 起中证滚动 PE，更早乐咕静态 PE）；“v{version} 长周期同窗口”是同一策略在静态 PE 压力口径下的同窗口切片，用于检查 PE 口径与延长样本是否改变结论。“静态当前配置”用 {latest_target_date} 的目标权重从 2007 年静态持有，含前视，只作诊断。成本口径：A股 ETF 0.5%/年、QDII 0.8%/年、短债/货币 0.2%/年；交易成本单边 0.1% × 换手。</p>
</div>

<div class="panel"><h2>2. 分段表现</h2>
{table(['区间', '策略年化', '60/40', '沪深300', '策略最大回撤', '策略 Sharpe'], period_rows)}
<p class="note">2007-2010 包含 2008 崩盘与 2009 复苏；2011-2018 与 2019-{end.year} 沿用原主回测的设计期/验证期划分。分段只用于观察稳定性，不用于调参。</p>
</div>

<div class="panel"><h2>3. 年度收益</h2>
{table(['年份', f'v{version} 长周期', '60/40', '沪深300'], yearly_rows)}
<p class="note">* {end.year} 年截至 {end.month} 月，不是完整自然年。2007 年从 1 月开始，因为首次建仓在 2006-12-31。</p>
</div>

<div class="panel"><h2>4. 净值与回撤</h2>
<h3>2007-01 至 {end.strftime('%Y-%m')}</h3>
{chart_full}
<h3>2007-01 至 2010-12（危机区间放大）</h3>
{chart_cycle}
<h3>v{version} 长周期回撤</h3>
{dd_chart}
<p class="note">净值从 2007-01 的 1.0 起算；策略、60/40、沪深300 同起点。回撤峰谷：策略 {dd['peak']} → {dd['trough']}（{pct(dd['dd'])}）；60/40 {dd_bench['peak']} → {dd_bench['trough']}（{pct(dd_bench['dd'])}）；沪深300 {dd_300['peak']} → {dd_300['trough']}（{pct(dd_300['dd'])}）。</p>
</div>

<div class="panel"><h2>5. ERP 与权益仓位路径</h2>
{table(['季末', 'ERP 用 PE', '10Y 国债', 'ERP', '目标权益'], path_rows, highlight=None)}
<p class="note">ERP = 沪深300 盈利收益率 − 10 年国债收益率：中证 PE 覆盖期内（{first_cs.strftime('%Y-%m')} 起）用当日滚动 PE，之前只有乐咕静态 PE 的月度观测、季度末取上一可得月末值，避免未来函数。目标权益 = 1 − 防御权重。</p>
</div>

<div class="panel"><h2>6. 数据、方法与最长窗口</h2>
<ul class="lead">
<li><b>为什么是 2006-12：</b>策略的资源/价值桶需要申万一级行业月度估值，数据从 2006-10 起；按季度末建仓，第一个完整季末是 2006-12-31。沪深300 价格 2005-01 起、乐咕 PE 2005-04 起、2 年期国债 2005-01 起、标普500 2004-01 起，都不构成更早的约束。再往前只能用缺失行业桶的残缺配置，不是同一策略。</li>
<li><b>数据面板：</b>申万月度 {panels.ret.index.min().date()} → {panels.ret.index.max().date()}（{len(panels.ret)} 个月）；沪深300 PE：乐咕 {pe['date'].min().date()} → 中证起点 {first_cs.date()}，之后中证；10Y/2Y 国债 {panels.treasury['date'].min().date()} → {panels.treasury['date'].max().date()}。</li>
<li><b>回测规则：</b>季度末用当时可得数据重算 ERP、估值分位和桶权重，下一季度持有；不新增止盈、止损或行业轮动规则；换手成本单边 0.1%。</li>
<li><b>关键局限：</b>930955 的 PE 从 2017-05 才有，2017 年前红利桶估值纪律未生效；申万行业分类在 2014、2021 年调整（2006-2013 只有 16 个一级行业）；红利低波指数为回溯编制，早期无可交易 ETF；ETF 用指数收益代理，未计跟踪误差、QDII 溢价、红利税、赎回费和冲击成本。2007-2012 的结果应视为“规则压力参考”，不是可复制的实盘业绩。</li>
<li><b>数据清单：</b>每个缓存文件的来源、频率、时间范围与校验值见 <code>数据集说明.md</code> 与 <code>数据集说明.md</code>。</li>
</ul>
</div>

<div class="panel"><h2>7. 结论</h2>
<ol class="lead">
<li><b>规则跨周期成立，但全期年化不能直接外推。</b>2007-{end.year} 年化 {pct(full['cagr'])}，高于 2011 起的 {pct(base['cagr'])}；长样本被少数强反弹年份拉高，未来中枢应更接近主基线，而不是全期。</li>
<li><b>尾部保护来自 ERP 减仓，不是黄金/短债。</b>2007-2008 年权益路径 {equity_path}，2008-12 为 {pct(eq_2008_12, 1)}；2008 年 {pct(yearly_json['2008']['strategy'])}，最大回撤 {pct(full['max_drawdown'])}。不执行 ERP 的静态当前配置，2008 年约 {pct(static_2008['total_return'])}，全期最大回撤 {pct(static_now['max_drawdown'])}。</li>
<li><b>超额主要来自熊市少亏。</b>全期相对 60/40 年化超额 {excess_full*100:+.2f}pp，最大回撤少 {dd_improve*100:.2f}pp；验证期 2019-{end.year} 年化超额 {excess_valid*100:+.2f}pp。</li>
<li><b>最难执行的是 2007 年。</b>权益路径 {equity_path}，2007 年有 {zero_2007} 个季度权益为 0%；全年只赚 {pct(yearly_json['2007']['strategy'])}，同期 60/40 为 {pct(yearly_json['2007']['bench'])}。如果无法接受这段，规则在实盘会被放弃，回测收益没有意义。</li>
<li><b>定位不变：</b>这是一套“熊市少亏、牛市少赚”的规则化配置，不是高收益策略；最长样本只是补足尾部认知，不改变当前版本的仓位与标的选择。</li>
</ol>
</div>

<p class="small">生成于 {result['generated_at']} ｜ 数据截止 {result['window']['end']} ｜ 平均权益 {pct(avg_equity, 1)} ｜ 平均季度换手 {pct(avg_turnover, 1)} ｜ 本文由脚本自动生成，不构成投资建议。</p>
<footer class="small"><a href="../../使用说明.md" style="color:inherit">使用说明</a> ｜ <a href="../../数据集说明.md" style="color:inherit">数据集说明</a></footer>
</div></body></html>"""
    OUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    OUT_HTML.write_text(html, encoding="utf-8")

    _log(f"已生成 {OUT_HTML}")
    _log(
        f"2007-{end.year}：年化 {pct(full['cagr'])}，回撤 {pct(full['max_drawdown'])}，"
        f"2008 年 {pct(yearly_json['2008']['strategy'])}，"
        f"相对 60/40 超额 {excess_full*100:+.2f}pp"
    )
    return result




if __name__ == "__main__":
    main()
