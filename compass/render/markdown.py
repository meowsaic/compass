"""框架 Markdown 文档生成。"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from compass.domain.format import fmt_money
from compass.paths import DOCS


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


def generate_markdown(analysis: dict, config: dict, backtest: dict | None = None) -> Path:
    as_of = analysis.get("as_of", {})
    rules = analysis.get("rules", {})
    max_eq = float(rules.get("max_equity", 0.7))
    min_eq = float(rules.get("min_equity", 0.0))
    cap_txt = "、".join(
        f"{b['name']} {float(b.get('max', 0))*100:.0f}%"
        for b in analysis.get("buckets", [])
        if b.get("id") in ("broad", "resources", "dividend", "value")
    )
    erp_bands = rules.get("erp_bands", [])
    erp_cap = max((float(w) for _, w in erp_bands), default=max_eq)
    bucket_by_id = {b["id"]: b for b in analysis.get("buckets", [])}
    dividend_members = [m["name"] for m in bucket_by_id.get("dividend", {}).get("members", [])]
    value_members = [m["name"] for m in bucket_by_id.get("value", {}).get("members", [])]
    dividend_txt = "、".join(dividend_members) or "红利低波"
    value_txt = "、".join(value_members) or "价值方向"
    lines: list[str] = []
    lines.append(f"# 个人投资框架 v{config['meta'].get('version','4.3')}（ERP 定仓位 × 红利核心 × 质量价值）")
    lines.append("")
    lines.append(f"> 配置版本：v{config['meta'].get('version','3.2')} ｜ 生成时间：{analysis['generated_at']} ｜ 数据截止：申万 {as_of.get('sw','—')}、中证 {as_of.get('cs','—')}、国债 {as_of.get('treasury','—')}")
    lines.append("> 日常入口：`python -m compass` 启动本地 Web 工作台 ｜ 数据：`data/compass.db` ｜ 本文由程序自动生成，不构成投资建议。")
    lines.append("")
    lines.append("## 0. 一句话")
    lines.append("")
    gold_target = float(analysis.get("gold_target", 0) or 0)
    commodity_target = float(analysis.get("commodity_target", 0) or 0)
    non_equity_note = "当前不配置黄金/豆粕，非固收风险资产等于权益" if gold_target == 0 and commodity_target == 0 else f"当前黄金目标 {gold_target*100:.0f}%、商品目标 {commodity_target*100:.0f}%，实际权益需按持仓另行计算"
    lines.append(f"用 ERP（沪深300 盈利收益率 − 10Y国债）决定权益总预算，硬上限 {max_eq*100:.0f}%、硬下限 {min_eq*100:.0f}%，当前权益目标 {analysis['equity_target']*100:.0f}%（不是实际持仓权重）；{non_equity_note}。红利成员为{dividend_txt}，价值成员为{value_txt}，季度调仓；机会分只作展示，确定性只用于单行业上限。")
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
        if float(b["target"]) <= 0:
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
    lines.append(f"**当前 AI 目标仓位：{analysis['ai_target']*100:.0f}%。** AI 仅作观察清单，系统不会通过配置开关自动分配仓位；若未来另行验证并启用，再执行下列触发与仓位约束。")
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
    lines.append("> 存量目标按 12 个月等额铺开，不按估值评分或桶类型加速；每月结余另按目标权重定投。场外基金搜索同一指数的 ETF 联接 A 类；注意持有满 7 天，避免 1.5% 惩罚性赎回费。")
    lines.append("")

    lines.append("## 7. 规则")
    lines.append("")
    lines.append("### ERP 权益仓位档位")
    lines.append("")
    lines.append(f"ERP = 沪深300 盈利收益率 − 10Y国债（2011-06 起中证滚动 PE 日频，更早为乐咕静态 PE 月频），只决定权益总仓位；硬上限 {max_eq*100:.0f}%，硬下限 {min_eq*100:.0f}%。")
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
    lines.append(f"- 总权益 {min_eq*100:.0f}%–{max_eq*100:.0f}%（当前信号 {analysis['equity_target']*100:.0f}%）；单只上限由各桶 max 控制（{cap_txt}）。")
    caps = analysis["rules"].get("certainty_caps", {})
    lines.append(f"- 单行业上限按确定性：高 {caps.get('high',0.15)*100:.0f}% / 中 {caps.get('medium',0.08)*100:.0f}% / 低 {caps.get('low',0.04)*100:.0f}%；不加杠杆、不借钱。")
    lines.append("- 防御仓只用短融/货币，不再用 10Y 国债做主要安全垫。")
    lines.append("- 不执行单品涨幅止盈或回撤加仓等额外触发；季度复盘与偏离带已足够，历史实验无稳健优势。")
    lines.append("- 优先用新增资金补低配；必须赎回时，先卖高估、后卖低估。")
    lines.append("")

    lines.append("## 8. 软件使用")
    lines.append("")
    lines.append("- 双击根目录 `一键更新.bat`：日常全量刷新（数据、主回测、长周期/压力），完成后启动本地 Web。")
    lines.append("- 命令行：`python -m compass update` 只刷新当期结论；`all` 跑日常全量；`validation` 单独跑长周期/压力；`check` 终端看结论。")
    lines.append("- Web `python -m compass`：总览/配置/持仓/行业/资金面/回测/数据七页；资金面支持多区间趋势与数值表，本金/月结余保存后即时重算金额。")
    lines.append("- 配置文件 `config.json`：可改基准权重、上下限、标的池和 ERP 档位；AI 仅为观察清单，没有自动建仓开关。")
    lines.append("")
    lines.append("### 数据源")
    lines.append("")
    lines.append("- 申万一级行业：申万宏源指数分析（月度估值历史 + 最新日度快照），PE/PB/股息率分位按近十年滚动。")
    lines.append("- 行业确定性：ROE 代理 = PB/PE；隐含盈利 = 指数点位/PE；近 5 年盈利增速/波动与股息稳定性；定性分只作人工复核。")
    lines.append("- 宽基/红利/AI 指数：中证指数官网 index-perf（PE）与指数估值 XLS（股息率）。红利低波50=H30269、红利低波100=930955，分别对应 512890、515100。")
    lines.append("- 10 年期国债：东方财富（AKShare）。ETF 现价：腾讯行情。")
    lines.append("")
    bt = backtest or {}
    if bt and bt.get("full_metrics"):
        lines.append("## 9. 回测与样本外验证")
        lines.append("")
        lines.append(f"- 区间：{bt.get('start','—')} 至 {bt.get('end','—')}；季度调仓，单边 0.1% 成本，净费后（A股 ETF 0.5%/年、QDII 0.8%/年、短债 0.2%/年；黄金/豆粕仅对照用）。")
        lines.append(f"- 设计期：{bt.get('design_period',['—','—'])[0]} 至 {bt.get('design_period',['—','—'])[1]}；验证期：{bt.get('validation_period',['—','—'])[0]} 至 {bt.get('validation_period',['—','—'])[1]}。")
        lines.append("")
        bt_core = ["简版-季度", "简版-年度", "60/40", "60/35/5(黄金可得后)", "沪深300"]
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
            freq_start = next(
                (m.get("start") for m in bt["frequency"].values() if m.get("start")),
                "2011-07",
            )
            lines.append(f"### 调仓频率（{freq_start} 起）")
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
        lines.append("> 估值×确定性双重倾斜、偏离带调仓等复杂方案在历史实验中未体现稳健优势，因此不进入生产规则；本仓库只保留可复现的固定权重 + ERP 总仓位。")
        lines.append("> 海外与黄金的更高配比主要受近年行情驱动，长样本不稳定，不据此上调；海外维持当前比例，当前不配置黄金/豆粕。")
        lines.append("> 回测用指数/价格代理，不含跟踪误差、QDII 溢价、红利税和申赎费；海外按 S&P500 计价。回测结果不是收益承诺。")
        lines.append("")

    lines.append("## 10. 风险提示")
    lines.append("")
    lines.append("基金/ETF 不保本，历史收益不代表未来；估值分位是概率工具，不是精确预测。最大风险不是错过 AI，而是在情绪高点用重仓参与。")
    lines.append("")

    DOCS.mkdir(parents=True, exist_ok=True)
    path = DOCS / "个人ETF投资框架.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path
