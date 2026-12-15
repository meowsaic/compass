"""长周期压力测试（2007 年起）

目的：用 2005 年起的沪深300 PE 补齐 ERP，检验 2008 式系统性崩盘下
      当前规则的实际表现。结果单列，不并入主回测，也不用于调参。

数据：
- 沪深300 PE：乐咕乐股（akshare stock_index_pe_lg），2005-04 起；
  2011-06 之后沿用中证指数 PE，2011-06 之前用乐咕静态 PE 补齐。
- 申万行业、中证指数、国债、标普：沿用 data 缓存。

局限：
- 930955 的 PE 从 2017-05 才有，2017 年前红利桶估值纪律未生效；
- 红利低波指数为回溯编制，2007-2012 无可交易 ETF，早期结果只作压力参考；
- 未计跟踪误差、QDII 溢价、税费、申赎费和冲击成本。
"""
from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd

from compass import SCHEMA_VERSION, __version__
from compass.config import load_config, policy_fingerprint
from compass.domain.allocation import erp_value
from compass.domain.metrics import drawdown_detail, metrics, nav_series, slice_period
from compass.domain.serialization import now_str
from compass.domain.types import Panels
from compass.engine import backtest as bt
from compass.engine.panels import panels_fingerprint
from compass.logging import log as _log
from compass.paths import REPORTS
from compass.render.backtest_report import CSS, svg_drawdown, svg_lines
from compass.render.html import table
from compass.research.common import pct, year_map
from compass.sources.legulegu import load_lg_pe
from compass.storage.repositories import Store

HTML_OUT = REPORTS / "长周期压力测试.html"


def patch_panels(
    base_panels: Panels, pe: pd.DataFrame, col: str, patch_erp: bool = False
) -> tuple[Panels, pd.Timestamp, int]:
    """把 2011-06 之前的 000300 PE 补进面板；之后的 000300 保持中证口径。

    patch_erp=True 时把 pe_erp 也替换成补丁 PE，用于“纯静态/滚动 PE”压力敏感性；
    默认保留 build_panels 生成的分段 ERP，供长周期研究复用生产口径。
    """
    cs_all = {k: v.copy() for k, v in base_panels.cs.items()}
    cs = cs_all["000300"].copy()
    cs["date"] = pd.to_datetime(cs["date"])
    cs = cs.sort_values("date")
    m = pe[["date", col]].rename(columns={col: "pe_lg"})
    cs = pd.merge_asof(cs, m, on="date", direction="backward")
    first_cs = cs.loc[cs["pe"].notna(), "date"].min()
    mask = (cs["date"] < first_cs) & cs["pe"].isna() & cs["pe_lg"].notna()
    cs.loc[mask, "pe"] = cs.loc[mask, "pe_lg"]
    if patch_erp or "pe_erp" not in cs.columns:
        cs["pe_erp"] = cs["pe"]
    cs_all["000300"] = cs[["date", "close", "pe", "pe_erp", "name"]].copy()
    return replace(base_panels, cs=cs_all), first_cs, int(mask.sum())


def main(store: Store | None = None, config: dict | None = None) -> dict[str, Any]:
    _log("加载面板...")
    cfg = config or load_config().raw
    store = store or Store()
    panels = bt.build_panels(store, cfg, patch_pe=False)
    pe = load_lg_pe(store=store)
    start = str(((cfg.get("research") or {}).get("stress") or {}).get("start", "2007-03-31"))
    version = str(cfg.get("meta", {}).get("version", "unknown"))

    p_static, first_cs, filled_static = patch_panels(panels, pe, "static_pe", patch_erp=True)
    p_roll, _, filled_roll = patch_panels(panels, pe, "rolling_pe", patch_erp=True)
    _log(f"中证 PE 起点 {first_cs.date()}；静态口径补 {filled_static} 个交易日，滚动口径补 {filled_roll} 个")

    _log("运行扩展版（静态 PE）...")
    cache_ext: dict = {}
    wcache_ext: dict = {}
    s_ext, wlog_ext, _ = bt.run_weights(
        cfg, p_static, start=start, cache=cache_ext, wcache=wcache_ext, tag="ext_static"
    )
    _log("运行扩展版（滚动 PE 敏感性）...")
    s_roll, _, _ = bt.run_weights(
        cfg, p_roll, start=start, cache={}, wcache={}, tag="ext_roll"
    )
    _log("运行主基线...")
    # p_static 与扩展版同源；2011 起的调仓日权重可直接复用扩展版缓存
    s_base, _, _ = bt.run_weights(
        cfg, p_static, start="2011-03-31", cache=cache_ext, wcache=wcache_ext, tag="ext_static"
    )

    _log("运行对照...")
    s_bench = bt.run_static({"cs:000300": 0.60, "defensive": 0.40}, p_static, start=start)
    s_300 = bt.run_static({"cs:000300": 1.0}, p_static, start=start)

    # 静态当前配置：假设完全不执行 ERP，按最新目标权重从 2007-04 静态持有
    w_static_now = bt.weights_at(cfg, p_static, p_static.all_dates.max())
    ret = p_static.ret.loc["2007-04-01":"2009-12-31"]
    missing_static = [k for k, w in w_static_now.items() if w > 1e-12 and (k not in ret or ret[k].isna().any())]
    if missing_static:
        raise ValueError(f"静态压力组合在 2007-2009 缺少收益：{sorted(missing_static)}；拒绝按 0 收益处理")
    r_static = sum(ret[k] * w for k, w in w_static_now.items())
    s_static_now = r_static
    static_now_2008 = float((1 + s_static_now.loc["2008-01-01":"2008-12-31"]).prod() - 1)

    ext_m = metrics(s_ext)
    base_m = metrics(s_base)
    bench_m = metrics(s_bench)
    hs300_m = metrics(s_300)
    roll_m = metrics(s_roll)
    static_now_m = metrics(s_static_now)

    ext_stress = metrics(slice_period(s_ext, "2007-04-01", "2009-12-31"))
    roll_stress = metrics(slice_period(s_roll, "2007-04-01", "2009-12-31"))
    bench_stress = metrics(slice_period(s_bench, "2007-04-01", "2009-12-31"))
    hs300_stress = metrics(slice_period(s_300, "2007-04-01", "2009-12-31"))
    ext_2011 = metrics(slice_period(s_ext, "2011-04-01", s_ext.index.max()))

    ext_y = year_map(s_ext)
    roll_y = year_map(s_roll)
    bench_y = year_map(s_bench)
    hs300_y = year_map(s_300)
    ext_dd = drawdown_detail(s_ext)
    bench_dd = drawdown_detail(s_bench)
    hs300_dd = drawdown_detail(s_300)

    # 季度 ERP / 权益路径
    cs = p_static.cs["000300"]
    tr = p_static.treasury
    wmap = {r["date"]: r["weights"] for r in wlog_ext}
    path_rows = []
    for ds in ["2007-03-31", "2007-06-30", "2007-09-30", "2007-12-31",
               "2008-03-31", "2008-06-30", "2008-09-30", "2008-12-31", "2009-03-31",
               "2009-06-30", "2009-09-30", "2009-12-31"]:
        t = pd.Timestamp(ds)
        csub = cs[cs["date"] <= t].dropna(subset=["pe"])
        tsub = tr[tr["date"] <= t].dropna(subset=["cn10y"])
        pe_v = float(csub.iloc[-1]["pe"]) if len(csub) else float("nan")
        y10 = float(tsub.iloc[-1]["cn10y"]) if len(tsub) else float("nan")
        try:
            erp = erp_value(pe_v, y10)
        except ValueError:
            erp = float("nan")
        w = wmap.get(ds)
        eq = (1 - float(w.get("defensive", 0))) if w else float("nan")
        path_rows.append([
            ds, f"{pe_v:.2f}", f"{y10:.2f}%", f"{erp:+.2f}%",
            pct(eq, 0) if np.isfinite(eq) else "—",
        ])

    def equity_at(day: str) -> float | None:
        w = wmap.get(day)
        return None if w is None else 1 - float(w.get("defensive", 0))

    eq_2007 = equity_at("2007-03-31")
    eq_2008_06 = equity_at("2008-06-30")
    eq_2008_12 = equity_at("2008-12-31")
    equity_path = " → ".join(pct(x, 0) for x in (eq_2007, eq_2008_06, eq_2008_12) if x is not None)
    zero_2007 = sum(
        1 for r in wlog_ext
        if r["date"].startswith("2007") and r["weights"].get("defensive", 0) >= 0.999
    )
    eq_2009 = [1 - float(r["weights"].get("defensive", 0)) for r in wlog_ext if r["date"].startswith("2009")]
    eq_2009_range = f"{pct(min(eq_2009), 0)}–{pct(max(eq_2009), 0)}" if eq_2009 else "—"
    static_eq = 1 - float(w_static_now.get("defensive", 0))
    end = s_ext.index.max()
    end_label = str(end.date())
    base_start_label = str(s_base.index.min().date())
    base_end_label = str(s_base.index.max().date())

    # 图
    chart_cycle = svg_lines({
        f"v{version} 扩展": nav_series(s_ext, "2007-04-01", "2010-12-31"),
        "60/40": nav_series(s_bench, "2007-04-01", "2010-12-31"),
        "沪深300": nav_series(s_300, "2007-04-01", "2010-12-31"),
    }, height=360)
    chart_full = svg_lines({
        f"v{version} 扩展": nav_series(s_ext, "2007-04-01", end_label),
        "主基线 2011 起": nav_series(s_base, "2011-04-01", base_end_label),
        "60/40": nav_series(s_bench, "2007-04-01", end_label),
    }, height=360)
    dd_chart = svg_drawdown(s_ext.loc["2007-04-01":"2009-12-31"], f"v{version} 扩展")

    main_rows = [
        [f"v{version} 扩展", f"2007-04 ~ {end_label}", pct(ext_m["cagr"], 2), pct(ext_m["max_drawdown"], 2),
         f"{ext_m['sharpe']:.2f}", f"{ext_m['calmar']:.2f}"],
        [f"v{version} 主基线", f"{base_start_label} ~ {base_end_label}", pct(base_m["cagr"], 2),
         pct(base_m["max_drawdown"], 2), f"{base_m['sharpe']:.2f}", f"{base_m['calmar']:.2f}"],
        ["60/40", f"2007-04 ~ {end_label}", pct(bench_m["cagr"], 2), pct(bench_m["max_drawdown"], 2),
         f"{bench_m['sharpe']:.2f}", f"{bench_m['calmar']:.2f}"],
        ["沪深300", f"2007-04 ~ {end_label}", pct(hs300_m["cagr"], 2), pct(hs300_m["max_drawdown"], 2),
         f"{hs300_m['sharpe']:.2f}", f"{hs300_m['calmar']:.2f}"],
    ]

    stress_rows = [
        [f"v{version} 扩展（静态 PE）", pct(ext_stress["cagr"], 2), pct(ext_stress["max_drawdown"], 2),
         pct(ext_y.get("2008", 0)), equity_path],
        [f"v{version} 扩展（滚动 PE）", pct(roll_stress["cagr"], 2), pct(roll_stress["max_drawdown"], 2),
         pct(roll_y.get("2008", 0)), "同上，入场点略有差异"],
        ["60/40", pct(bench_stress["cagr"], 2), pct(bench_stress["max_drawdown"], 2),
         pct(bench_y.get("2008", 0)), "始终 60% 权益"],
        ["沪深300", pct(hs300_stress["cagr"], 2), pct(hs300_stress["max_drawdown"], 2),
         pct(hs300_y.get("2008", 0)), "始终 100% 权益"],
        ["静态当前配置（不执行 ERP）", "—", pct(static_now_m["max_drawdown"], 2),
         pct(static_now_2008), f"固定 {pct(static_eq, 0)} 权益"],
    ]

    year_rows = []
    for y in ["2007", "2008", "2009", "2010"]:
        label = "2007（4-12 月）" if y == "2007" else y
        year_rows.append([label, pct(ext_y.get(y, 0)), pct(bench_y.get(y, 0)), pct(hs300_y.get(y, 0))])

    sensitivity_rows = [
        ["静态 PE", pct(ext_m["cagr"], 2), pct(ext_m["max_drawdown"], 2), pct(ext_y.get("2008", 0))],
        ["滚动 PE", pct(roll_m["cagr"], 2), pct(roll_m["max_drawdown"], 2), pct(roll_y.get("2008", 0))],
    ]

    result = {
        "schema_version": SCHEMA_VERSION,
        "engine_version": __version__,
        "config_version": str(cfg.get("meta", {}).get("version", "unknown")),
        "config_hash": policy_fingerprint(cfg),
        "data_fingerprint": panels_fingerprint(p_static),
        "generated_at": now_str(),
        "data_as_of": str(s_ext.index.max().date()),
        "params": {"start": start, "benchmark": "60/40", "fees": "同主回测"},
        "data_start": str(s_ext.index.min().date()),
        "data_end": end_label,
        "pe_source": f"乐咕乐股 stock_index_pe_lg 静态市盈率 {pe['date'].min().date()} 起；{first_cs.date()} 后接中证 PE",
        "pe_splice": {"first_cs_pe": str(first_cs.date()), "filled_rows": filled_static},
        "ext_metrics": ext_m,
        "ext_yearly": ext_y,
        "ext_drawdown": ext_dd,
        "ext_stress": ext_stress,
        "ext_2011_2026": ext_2011,
        "roll_metrics": roll_m,
        "roll_yearly": roll_y,
        "roll_stress": roll_stress,
        "base_metrics": base_m,
        "bench_metrics": bench_m,
        "bench_yearly": bench_y,
        "bench_drawdown": bench_dd,
        "bench_stress": bench_stress,
        "hs300_metrics": hs300_m,
        "hs300_yearly": hs300_y,
        "hs300_drawdown": hs300_dd,
        "hs300_stress": hs300_stress,
        "static_now_metrics": static_now_m,
        "weights": wlog_ext,
    }
    css = CSS
    html = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>长周期压力测试 · 个人投资罗盘 v{version}</title>
<style>{css}
.lead{{font-size:14px;color:#4b453d}}
.small{{font-size:11px;color:#726c62}}
.two{{display:grid;grid-template-columns:1fr 1fr;gap:14px}}
@media(max-width:900px){{.two{{grid-template-columns:1fr}}}}
</style></head><body>
<div class="hero"><div class="hero-inner">
<div class="eyebrow">LONG-CYCLE STRESS TEST · 2007-{end.year}</div>
<h1>长周期压力测试</h1>
<p class="lede">用 2005 年起的沪深300 PE 补齐 ERP，把 v{version} 放回 2007 年泡沫与 2008 年崩盘，检验规则在系统性尾部风险下的真实表现。结果单列，不并入主基线，也不用于调参。</p>
</div></div>
<div class="wrap">

<div class="kpis">
<div class="kpi"><span>2007-{end.year} 年化</span><b>{pct(ext_m['cagr'], 2)}</b><em>含 2008 崩盘</em></div>
<div class="kpi"><span>最大回撤</span><b>{pct(ext_m['max_drawdown'], 2)}</b><em>{ext_dd['peak']} → {ext_dd['trough']}</em></div>
<div class="kpi"><span>2008 年</span><b>{pct(ext_y.get('2008', 0))}</b><em>同期 60/40：{pct(bench_y.get('2008', 0))}</em></div>
<div class="kpi"><span>2009 年</span><b>{pct(ext_y.get('2009', 0))}</b><em>2008-12 权益 {pct(eq_2008_12, 0)}</em></div>
</div>

<div class="callout green"><b>结论：</b>ERP 规则在 2008 压力区间的权益路径为 {equity_path}；2008 年 {pct(ext_y.get('2008', 0))}，最大回撤 {pct(ext_m['max_drawdown'], 2)}，与主基线 {pct(base_m['max_drawdown'], 2)} 同量级。代价是 2007 年（4-12 月）收益 {pct(ext_y.get('2007', 0))}，同期 60/40 为 {pct(bench_y.get('2007', 0))}——2007 年有 {zero_2007} 个季度权益为 0%，这是规则最难执行的一段。</div>

<div class="panel"><h2>1. 核心指标</h2>
{table(['方案', '区间', '年化', '最大回撤', 'Sharpe', 'Calmar'], main_rows, highlight=0)}
<p class="note">成本口径与主回测一致：A股 ETF 0.5%/年、QDII 0.8%/年、短债/货币 0.2%/年；交易成本单边 0.1% × 换手。主基线为 {base_start_label} 至 {base_end_label}，扩展版为 {result['data_start']} 至 {end_label}。</p>
</div>

<div class="panel"><h2>2. 2007-2009：压力区间</h2>
{table(['方案', '年化', '最大回撤', '2008 年', '权益路径'], stress_rows, highlight=0)}
<p class="note">“静态当前配置”假设完全不执行 ERP，从 2007-04 起按当前 {pct(static_eq, 0)} 权益目标权重静态持有到 2009-12；它是规则失效/不执行时的最坏情形，不是策略的实际路径。</p>
<div class="callout"><b>关键差别：</b>同样面对 2008 年，执行 ERP 的扩展版最大回撤 {pct(ext_stress['max_drawdown'], 2)}（滚动 PE 口径 {pct(roll_stress['max_drawdown'], 2)}）；不执行 ERP 的静态配置 {pct(static_now_m['max_drawdown'], 1)}。这套策略的尾部保护不是黄金或短债，而是 ERP 在泡沫末期的减仓。</div>
</div>

<div class="panel"><h2>3. 年度收益对比</h2>
{table(['年份', f'v{version} 扩展', '60/40', '沪深300'], year_rows)}
<p class="note">2007 年的大幅跑输是规则主动选择：ERP 在 2006 年底已转负，策略全程防御。2009 年权益区间为 {eq_2009_range}，参与了一部分反弹。</p>
</div>

<div class="panel"><h2>4. 净值与回撤</h2>
<h3>2007-04 至 2010-12</h3>
{chart_cycle}
<h3>2007-04 至 {end_label}</h3>
{chart_full}
<h3>2007-2009 回撤</h3>
{dd_chart}
</div>

<div class="panel"><h2>5. ERP 与权益仓位路径</h2>
{table(['季末', '沪深300 PE', '10Y 国债', 'ERP', '目标权益'], path_rows)}
<p class="note">PE 为乐咕静态市盈率（{first_cs.strftime('%Y-%m')} 前）/ 中证 PE（之后）；ERP = 1/PE − 10Y 国债。乐咕为月度数据，季度末遇非交易日时使用上一可得月末 PE，避免未来函数；因此 2007-03 使用的是 2 月 PE。权益目标由 config.json 的 erp_bands 决定，目标权益为 0% 时全部转入短债/货币。</p>
</div>

<div class="panel"><h2>6. PE 口径敏感性</h2>
{table(['PE 口径', '年化', '最大回撤', '2008 年'], sensitivity_rows, highlight=0)}
<p class="note">静态 PE 与滚动 PE 的 2007-2009 压力区间回撤分别为 {pct(ext_stress['max_drawdown'], 2)} 与 {pct(roll_stress['max_drawdown'], 2)}。结论不依赖单一 PE 口径。</p>
</div>

<div class="panel"><h2>7. 数据与方法</h2>
<ul class="lead">
<li><b>PE 来源：</b>乐咕乐股（akshare <code>stock_index_pe_lg</code>）沪深300 静态市盈率，数据起点 {pe['date'].min().date()}；中证 PE 起点 {first_cs.date()}，之前用乐咕 PE 补齐。</li>
<li><b>资产收益：</b>沿用主回测的申万行业价格 + 股息/12、中证指数价格 + 固定股息率、2 年期国债构造短债/货币、标普500 价格；黄金 2016 年前保持缺失，不使用货币收益代理。实际正权重持仓若缺少收益，回测直接报错；未持有资产的缺失不影响结果。</li>
<li><b>调仓：</b>季度末按当时可得数据重算 ERP 和目标权重，下一季度持有；交易成本单边 0.1%。</li>
<li><b>关键局限：</b>930955 的 PE 从 2017-05 才有，2017 年前红利桶估值纪律未生效；红利低波指数为回溯编制，2007-2012 无可交易 ETF；申万行业分类在 2021 年调整；早期估值分位样本不足 10 年。以上都会让 2007-2010 的结果带有“后见之明”，只能当作压力参考，不能当作可复制的实盘业绩。</li>
<li><b>定位：</b>本报告不改变 v{version} 主基线，也不据此调参；它只回答一个问题——如果 2008 重来，这套规则大概会怎样。</li>
</ul>
</div>

<div class="panel"><h2>8. 结论</h2>
<ol class="lead">
<li><b>规则有效：</b>2008 年压力区间最大回撤 {pct(ext_stress['max_drawdown'], 2)}（滚动 PE {pct(roll_stress['max_drawdown'], 2)}），同期 60/40 为 {pct(bench_stress['max_drawdown'], 2)}、沪深300 为 {pct(hs300_stress['max_drawdown'], 2)}；2009 年收益 {pct(ext_y.get('2009', 0))}。</li>
<li><b>代价真实：</b>2007 年（4-12 月）收益 {pct(ext_y.get('2007', 0))}，同期 60/40 为 {pct(bench_y.get('2007', 0))}。这不是模型瑕疵，而是 ERP 泡沫减仓的必然成本；能否接受这段，比回测数字更重要。</li>
<li><b>尾部保险是 ERP，不是黄金/短债：</b>不执行 ERP 的静态配置最大回撤约 {pct(static_now_m['max_drawdown'], 1)}；执行 ERP 后为 {pct(ext_stress['max_drawdown'], 2)}。</li>
<li><b>主基线不变：</b>2011-{end.year} 切片 {pct(ext_2011['cagr'], 2)} / {pct(ext_2011['max_drawdown'], 2)}，与主基线 {pct(base_m['cagr'], 2)} / {pct(base_m['max_drawdown'], 2)} 基本一致。长周期只补尾部认知，不改变结论。</li>
</ol>
</div>

<p class="small">生成于 {result['generated_at']} ｜ 数据截止 {result['data_end']} ｜ 本文由脚本自动生成，不构成投资建议。</p>
</div></body></html>"""

    HTML_OUT.parent.mkdir(parents=True, exist_ok=True)
    HTML_OUT.write_text(html, encoding="utf-8")
    _log(f"已生成 {HTML_OUT}")
    _log(
        f"扩展版 2007-{end.year}：年化 {pct(ext_m['cagr'], 2)}，回撤 {pct(ext_m['max_drawdown'], 2)}，"
        f"2008 年 {pct(ext_y.get('2008', 0))}；滚动 PE：{pct(roll_m['cagr'], 2)} / "
        f"{pct(roll_m['max_drawdown'], 2)}；静态不执行 ERP：{pct(static_now_m['max_drawdown'], 2)}"
    )
    return result


if __name__ == "__main__":
    main()
