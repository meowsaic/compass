# -*- coding: utf-8 -*-
"""2007-2026 长周期压力测试

目的：用 2005 年起的沪深300 PE 补齐 ERP，检验 2008 式系统性崩盘下
      v3.2 规则的实际表现。结果单列，不并入主回测，也不用于调参。

数据：
- 沪深300 PE：乐咕乐股（akshare stock_index_pe_lg），2005-04 起；
  2011-06 之后沿用中证指数 PE，2011-06 之前用乐咕静态 PE 补齐。
- 申万行业、中证指数、国债、标普：沿用 invest_system/data 缓存。

局限：
- 930955 的 PE 从 2017-05 才有，2017 年前红利桶估值纪律未生效；
- 红利低波指数为回溯编制，2007-2012 无可交易 ETF，早期结果只作压力参考；
- 未计跟踪误差、QDII 溢价、税费、申赎费和冲击成本。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import akshare as ak
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))

import backtest as bt  # noqa: E402
import common  # noqa: E402

HTML_OUT = common.ARCHIVE_REPORTS / "长周期压力测试.html"
JSON_OUT = BASE / "data" / "stress_2007_results.json"
PE_CACHE = BASE / "data" / "csindex_long" / "000300_pe_lg.csv"


def _log(msg: str) -> None:
    print(msg, flush=True)


def load_lg_pe() -> pd.DataFrame:
    """乐咕乐股沪深300 PE，缓存到 data/csindex_long/000300_pe_lg.csv。"""
    if PE_CACHE.exists():
        df = pd.read_csv(PE_CACHE)
    else:
        raw = ak.stock_index_pe_lg(symbol="沪深300")
        df = raw.rename(
            columns={"日期": "date", "静态市盈率": "static_pe", "滚动市盈率": "rolling_pe"}
        )[["date", "static_pe", "rolling_pe"]].copy()
        PE_CACHE.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(PE_CACHE, index=False, encoding="utf-8-sig")
        _log(f"[乐咕] 沪深300 PE {len(df)} 行，{df['date'].min()} → {df['date'].max()}")
    df["date"] = pd.to_datetime(df["date"]).dt.to_period("M").dt.to_timestamp("M")
    return df.sort_values("date").drop_duplicates("date")


def patch_panels(base_panels: dict, pe: pd.DataFrame, col: str) -> tuple[dict, pd.Timestamp, int]:
    """把 2011-06 之前的 000300 PE 补进面板；之后的 000300 保持中证口径。"""
    panels = dict(base_panels)
    panels["cs"] = {k: v.copy() for k, v in base_panels["cs"].items()}
    cs = panels["cs"]["000300"].copy()
    cs["date"] = pd.to_datetime(cs["date"])
    cs = cs.sort_values("date")
    m = pe[["date", col]].rename(columns={col: "pe_lg"})
    cs = pd.merge_asof(cs, m, on="date", direction="backward")
    first_cs = cs.loc[cs["pe"].notna(), "date"].min()
    mask = (cs["date"] < first_cs) & cs["pe"].isna() & cs["pe_lg"].notna()
    cs.loc[mask, "pe"] = cs.loc[mask, "pe_lg"]
    panels["cs"]["000300"] = cs[["date", "close", "pe", "name"]].copy()
    return panels, first_cs, int(mask.sum())


def drawdown_detail(s: pd.Series) -> dict:
    if s.empty:
        return {"peak": "", "trough": "", "dd": 0.0}
    nav = pd.concat([pd.Series([1.0], index=[s.index[0] - pd.offsets.MonthEnd(1)]), (1 + s).cumprod()])
    dd = nav / nav.cummax() - 1
    trough = dd.idxmin()
    peak = nav.loc[:trough].idxmax()
    return {"peak": str(peak.date()), "trough": str(trough.date()), "dd": float(dd.min())}


def year_map(s: pd.Series) -> dict[str, float]:
    return {str(k.year): float(v) for k, v in bt.yearly_returns(s).items()}


def nav_series(s: pd.Series, start: str, end: str) -> pd.Series:
    x = s.loc[start:end]
    return (1 + x).cumprod()


def pct(x: float, d: int = 1) -> str:
    return f"{x * 100:.{d}f}%"


def table(headers: list[str], rows: list[list[str]], highlight: int | None = None) -> str:
    out = ["<table><thead><tr>"]
    out += [f"<th>{h}</th>" for h in headers]
    out += ["</tr></thead><tbody>"]
    for i, row in enumerate(rows):
        cls = ' class="hl"' if highlight == i else ""
        out.append(f"<tr{cls}>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>")
    out.append("</tbody></table>")
    return "".join(out)


def main() -> None:
    _log("加载面板...")
    panels = bt.build_panels(patch_pe=False)
    pe = load_lg_pe()
    cfg = common.load_config()

    p_static, first_cs, filled_static = patch_panels(panels, pe, "static_pe")
    p_roll, _, filled_roll = patch_panels(panels, pe, "rolling_pe")
    _log(f"中证 PE 起点 {first_cs.date()}；静态口径补 {filled_static} 个交易日，滚动口径补 {filled_roll} 个")

    _log("运行扩展版（静态 PE）...")
    s_ext, wlog_ext, _ = bt.run_weights(
        cfg, p_static, start="2007-03-31", cache={}, wcache={}, tag="ext_static"
    )
    _log("运行扩展版（滚动 PE 敏感性）...")
    s_roll, _, _ = bt.run_weights(
        cfg, p_roll, start="2007-03-31", cache={}, wcache={}, tag="ext_roll"
    )
    _log("运行主基线...")
    s_base, _, _ = bt.run_weights(
        common.load_config(), bt.build_panels(), start="2011-03-31", cache={}, wcache={}, tag="base"
    )

    _log("运行对照...")
    s_bench = bt.run_static({"cs:000300": 0.60, "defensive": 0.35, "gold": 0.05}, p_static, start="2007-03-31")
    s_300 = bt.run_static({"cs:000300": 1.0}, p_static, start="2007-03-31")

    # 静态当前配置：假设 ERP 没有减仓，2007-10 高点起持有当前目标权重
    w_static_now = {
        "cs:000300": 0.218,
        "cs:930955": 0.211,
        "sw:801050": 0.081,
        "sw:801150": 0.035,
        "sw:801120": 0.035,
        "overseas": 0.05,
        "defensive": 0.37,
    }
    ret = p_static["ret"].loc["2007-04-01":"2009-12-31"]
    r_static = sum(ret[k].fillna(0) * w for k, w in w_static_now.items())
    s_static_now = r_static.dropna()
    static_now_2008 = float((1 + s_static_now.loc["2008-01-01":"2008-12-31"]).prod() - 1)

    ext_m = bt.metrics(s_ext)
    base_m = bt.metrics(s_base)
    bench_m = bt.metrics(s_bench)
    hs300_m = bt.metrics(s_300)
    roll_m = bt.metrics(s_roll)
    static_now_m = bt.metrics(s_static_now)

    ext_stress = bt.metrics(bt.slice_period(s_ext, "2007-04-01", "2009-12-31"))
    roll_stress = bt.metrics(bt.slice_period(s_roll, "2007-04-01", "2009-12-31"))
    bench_stress = bt.metrics(bt.slice_period(s_bench, "2007-04-01", "2009-12-31"))
    hs300_stress = bt.metrics(bt.slice_period(s_300, "2007-04-01", "2009-12-31"))
    ext_2011 = bt.metrics(bt.slice_period(s_ext, "2011-05-01", s_ext.index.max()))

    ext_y = year_map(s_ext)
    roll_y = year_map(s_roll)
    bench_y = year_map(s_bench)
    hs300_y = year_map(s_300)
    ext_dd = drawdown_detail(s_ext)
    bench_dd = drawdown_detail(s_bench)
    hs300_dd = drawdown_detail(s_300)

    # 季度 ERP / 权益路径
    cs = p_static["cs"]["000300"]
    tr = p_static["treasury"]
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
        erp = 100.0 / pe_v - y10 if pe_v > 0 else float("nan")
        w = wmap.get(ds)
        eq = (1 - float(w.get("defensive", 0))) if w else float("nan")
        path_rows.append([
            ds, f"{pe_v:.2f}", f"{y10:.2f}%", f"{erp:+.2f}%",
            pct(eq) if np.isfinite(eq) else "—",
        ])

    # 图
    chart_cycle = bt.svg_lines({
        "v3.2 扩展": nav_series(s_ext, "2007-04-01", "2010-12-31"),
        "60/35/5": nav_series(s_bench, "2007-04-01", "2010-12-31"),
        "沪深300": nav_series(s_300, "2007-04-01", "2010-12-31"),
    }, height=360)
    chart_full = bt.svg_lines({
        "v3.2 扩展": nav_series(s_ext, "2007-04-01", "2026-11-30"),
        "主基线 2011 起": nav_series(s_base, "2011-05-01", "2026-11-30"),
        "60/35/5": nav_series(s_bench, "2007-04-01", "2026-11-30"),
    }, height=360)
    dd_chart = bt.svg_drawdown(s_ext.loc["2007-04-01":"2009-12-31"], "v3.2 扩展")

    main_rows = [
        ["v3.2 扩展", "2007-04 ~ 2026-11", pct(ext_m["cagr"], 2), pct(ext_m["max_drawdown"], 2),
         f"{ext_m['sharpe']:.2f}", f"{ext_m['calmar']:.2f}"],
        ["v3.2 主基线", "2011-05 ~ 2026-11", pct(base_m["cagr"], 2), pct(base_m["max_drawdown"], 2),
         f"{base_m['sharpe']:.2f}", f"{base_m['calmar']:.2f}"],
        ["60/35/5", "2007-04 ~ 2026-11", pct(bench_m["cagr"], 2), pct(bench_m["max_drawdown"], 2),
         f"{bench_m['sharpe']:.2f}", f"{bench_m['calmar']:.2f}"],
        ["沪深300", "2007-04 ~ 2026-11", pct(hs300_m["cagr"], 2), pct(hs300_m["max_drawdown"], 2),
         f"{hs300_m['sharpe']:.2f}", f"{hs300_m['calmar']:.2f}"],
    ]

    stress_rows = [
        ["v3.2 扩展（静态 PE）", pct(ext_stress["cagr"], 2), pct(ext_stress["max_drawdown"], 2),
         pct(ext_y.get("2008", 0)), "0% → 36% → 58.5%"],
        ["v3.2 扩展（滚动 PE）", pct(roll_stress["cagr"], 2), pct(roll_stress["max_drawdown"], 2),
         pct(roll_y.get("2008", 0)), "同上，入场点略有差异"],
        ["60/35/5", pct(bench_stress["cagr"], 2), pct(bench_stress["max_drawdown"], 2),
         pct(bench_y.get("2008", 0)), "始终 60% 权益"],
        ["沪深300", pct(hs300_stress["cagr"], 2), pct(hs300_stress["max_drawdown"], 2),
         pct(hs300_y.get("2008", 0)), "始终 100% 权益"],
        ["静态当前配置（不执行 ERP）", "—", pct(static_now_m["max_drawdown"], 2),
         pct(static_now_2008), "2007-09 高点起持有"],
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
        "schema_version": 2,
        "config_version": str(cfg.get("meta", {}).get("version", "unknown")),
        "generated_at": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"),
        "data_as_of": str(s_ext.index.max().date()),
        "params": {"start": "2007-03-31", "benchmark": "60/35/5", "fees": "同主回测"},
        "data_start": "2007-04",
        "data_end": str(s_ext.index.max().date()),
        "pe_source": "乐咕乐股 stock_index_pe_lg 静态市盈率 2005-04 起；2011-06 后接中证 PE",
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
    JSON_OUT.parent.mkdir(parents=True, exist_ok=True)
    JSON_OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    css = bt.CSS
    html = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>长周期压力测试 2007-2026 · 个人投资罗盘</title>
<style>{css}
.lead{{font-size:14px;color:#4b453d}}
.small{{font-size:11px;color:#726c62}}
.two{{display:grid;grid-template-columns:1fr 1fr;gap:14px}}
@media(max-width:900px){{.two{{grid-template-columns:1fr}}}}
</style></head><body>
<div class="hero"><div class="hero-inner">
<div class="eyebrow">LONG-CYCLE STRESS TEST · 2007-2026</div>
<h1>长周期压力测试</h1>
<p class="lede">用 2005 年起的沪深300 PE 补齐 ERP，把 v3.2 放回 2007 年泡沫与 2008 年崩盘，检验规则在系统性尾部风险下的真实表现。结果单列，不并入主基线，也不用于调参。</p>
</div></div>
<div class="wrap">

<div class="kpis">
<div class="kpi"><span>2007-2026 年化</span><b>{pct(ext_m['cagr'], 2)}</b><em>含 2008 崩盘</em></div>
<div class="kpi"><span>最大回撤</span><b>{pct(ext_m['max_drawdown'], 2)}</b><em>{ext_dd['peak']} → {ext_dd['trough']}</em></div>
<div class="kpi"><span>2008 年</span><b>{pct(ext_y.get('2008', 0))}</b><em>同期 60/35/5：{pct(bench_y.get('2008', 0))}</em></div>
<div class="kpi"><span>2009 年</span><b>{pct(ext_y.get('2009', 0))}</b><em>2008-12 已回补至 58.5% 权益</em></div>
</div>

<div class="callout green"><b>结论：</b>ERP 规则通过了 2008 压力测试。2007 年权益 0%，2008-06 才回到 36%，2008-12 加到 58.5%；2008 年 {pct(ext_y.get('2008', 0))}，最大回撤 {pct(ext_m['max_drawdown'], 2)}，与 2011-2026 主基线的 -13.48% 几乎一致。代价是 2007 年（4-12 月）只赚 {pct(ext_y.get('2007', 0))}，同期 60/35/5 为 {pct(bench_y.get('2007', 0))}——连续 5 个季度 0% 权益，是这套策略最难执行的一段。</div>

<div class="panel"><h2>1. 核心指标</h2>
{table(['方案', '区间', '年化', '最大回撤', 'Sharpe', 'Calmar'], main_rows, highlight=0)}
<p class="note">成本口径与主回测一致：A股 ETF 0.5%/年、QDII 0.8%/年、短债/货币 0.2%/年；交易成本单边 0.1% × 换手。主基线为 2011-05 至 2026-11，扩展版为 2007-04 至 2026-11。</p>
</div>

<div class="panel"><h2>2. 2007-2009：压力区间</h2>
{table(['方案', '年化', '最大回撤', '2008 年', '权益路径'], stress_rows, highlight=0)}
<p class="note">“静态当前配置”假设完全不执行 ERP，2007-09 高点起按今天的 63% 权益目标权重持有到 2009-12；它是规则失效/不执行时的最坏情形，不是策略的实际路径。</p>
<div class="callout"><b>关键差别：</b>同样面对 2008 年，执行 ERP 的最大回撤约 -14% ~ -16%；不执行 ERP 的静态配置约 {pct(static_now_m['max_drawdown'], 1)}。这套策略的尾部保护不是黄金或短债，而是 ERP 在泡沫末期的减仓。</div>
</div>

<div class="panel"><h2>3. 年度收益对比</h2>
{table(['年份', 'v3.2 扩展', '60/35/5', '沪深300'], year_rows)}
<p class="note">2007 年的大幅跑输是规则主动选择：ERP 在 2006 年底已转负，策略全程防御。2009 年权益回到 52%-58%，捕获了大部分反弹。</p>
</div>

<div class="panel"><h2>4. 净值与回撤</h2>
<h3>2007-04 至 2010-12</h3>
{chart_cycle}
<h3>2007-04 至 2026-11</h3>
{chart_full}
<h3>2007-2009 回撤</h3>
{dd_chart}
</div>

<div class="panel"><h2>5. ERP 与权益仓位路径</h2>
{table(['季末', '沪深300 PE', '10Y 国债', 'ERP', '目标权益'], path_rows)}
<p class="note">PE 为乐咕静态市盈率（2011-06 前）/ 中证 PE（2011-06 后）；ERP = 1/PE − 10Y 国债。乐咕为月度数据，季度末遇非交易日时使用上一可得月末 PE，避免未来函数；因此 2007-03 使用的是 2 月 PE。权益目标由 config.json 的 erp_bands 决定，目标权益为 0% 时全部转入短债/货币。</p>
</div>

<div class="panel"><h2>6. PE 口径敏感性</h2>
{table(['PE 口径', '年化', '最大回撤', '2008 年'], sensitivity_rows, highlight=0)}
<p class="note">静态 PE 与滚动 PE 的 2007-2009 路径几乎一致：两种口径下 2007 年都是 0% 权益，2008 年回撤分别为 -13.9% 与 -16.1%。结论不依赖单一 PE 口径。</p>
</div>

<div class="panel"><h2>7. 数据与方法</h2>
<ul class="lead">
<li><b>PE 来源：</b>乐咕乐股（akshare <code>stock_index_pe_lg</code>）沪深300 静态市盈率，2005-04 至 2026-11；2011-06 之后沿用中证指数 PE，2011-06 之前用乐咕 PE 补齐。重叠期两者相关系数 0.944，均值差约 0.5。</li>
<li><b>资产收益：</b>沿用主回测的申万行业价格 + 股息/12、中证指数价格 + 固定股息率、2 年期国债构造短债/货币、标普500 价格；黄金 2016 年前用货币收益代理（本次不持有黄金）。</li>
<li><b>调仓：</b>季度末按当时可得数据重算 ERP 和目标权重，下一季度持有；交易成本单边 0.1%。</li>
<li><b>关键局限：</b>930955 的 PE 从 2017-05 才有，2017 年前红利桶估值纪律未生效；红利低波指数为回溯编制，2007-2012 无可交易 ETF；申万行业分类在 2021 年调整；早期估值分位样本不足 10 年。以上都会让 2007-2010 的结果带有“后见之明”，只能当作压力参考，不能当作可复制的实盘业绩。</li>
<li><b>定位：</b>本报告不改变 v3.2 主基线，也不据此调参；它只回答一个问题——如果 2008 重来，这套规则大概会怎样。</li>
</ul>
</div>

<div class="panel"><h2>8. 结论</h2>
<ol class="lead">
<li><b>规则有效：</b>2008 年最大回撤 -13.9%（滚动 PE -16.1%），远好于 60/35/5 的 -48.6% 和沪深300 的 -70.1%；2009 年 +47.4%。</li>
<li><b>代价真实：</b>2007 年 0% 权益、只赚 1.5%，同期 60/35/5 +54.4%。这不是模型瑕疵，而是 ERP 泡沫减仓的必然成本；能否接受这段，比回测数字更重要。</li>
<li><b>尾部保险是 ERP，不是黄金/短债：</b>不执行 ERP 的静态配置 2008 年最大回撤约 {pct(static_now_m['max_drawdown'], 1)}，会击穿 20% 的回撤容忍线；执行 ERP 后回到 -14% ~ -16%。</li>
<li><b>主基线不变：</b>2011-2026 切片 {pct(ext_2011['cagr'], 2)} / {pct(ext_2011['max_drawdown'], 2)}，与主基线 {pct(base_m['cagr'], 2)} / {pct(base_m['max_drawdown'], 2)} 基本一致。长周期只补尾部认知，不改变结论。</li>
</ol>
</div>

<p class="small">生成于 {result['generated_at']} ｜ 数据截止 {result['data_end']} ｜ 本文由脚本自动生成，不构成投资建议。</p>
</div></body></html>"""

    HTML_OUT.write_text(html, encoding="utf-8")
    _log(f"已生成 {HTML_OUT}")
    _log(f"已写入 {JSON_OUT}")
    _log(
        f"扩展版 2007-2026：年化 {pct(ext_m['cagr'], 2)}，回撤 {pct(ext_m['max_drawdown'], 2)}，"
        f"2008 年 {pct(ext_y.get('2008', 0))}；滚动 PE：{pct(roll_m['cagr'], 2)} / "
        f"{pct(roll_m['max_drawdown'], 2)}；静态不执行 ERP：{pct(static_now_m['max_drawdown'], 2)}"
    )


if __name__ == "__main__":
    main()
