# -*- coding: utf-8 -*-
"""框架 Markdown 文档生成。"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from core.format import fmt_money, fmt_pct
from core.io import read_json
from core.paths import DATA, DOCS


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

    DOCS.mkdir(parents=True, exist_ok=True)
    path = DOCS / "个人ETF投资框架.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path
