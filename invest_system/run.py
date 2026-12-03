# -*- coding: utf-8 -*-
"""个人投资罗盘 CLI

用法：
    python -X utf8 invest_system/run.py update       # 更新数据 + 重算 + 生成仪表盘
    python -X utf8 invest_system/run.py report       # 用缓存重绘仪表盘
    python -X utf8 invest_system/run.py check        # 终端查看当前结论
    python -X utf8 invest_system/run.py check --verify-docs  # 校验文档数字是否过期
    python -X utf8 invest_system/run.py data         # 刷新数据资产清单
    python -X utf8 invest_system/run.py data --rebuild       # 重建 sw_monthly_filled.csv
    python -X utf8 invest_system/run.py backtest     # 主回测
    python -X utf8 invest_system/run.py validation   # 长周期/压力/尽调
    python -X utf8 invest_system/run.py research     # 策略研究（theme/satellite/timing/cost）
    python -X utf8 invest_system/run.py all          # 全量：update + backtest + validation + research + report
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent
if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))

from core.config import load_config  # noqa: E402
from core.io import read_json  # noqa: E402
from core.paths import DATA  # noqa: E402
from datasource import datasets  # noqa: E402
from datasource import sources as fetch  # noqa: E402
import model  # noqa: E402
from render import dashboard as report  # noqa: E402
from render import markdown  # noqa: E402


def cmd_update(args: argparse.Namespace) -> None:
    config = load_config()
    raw = fetch.build_raw(config)
    analysis = model.build_analysis(raw, config)
    path = report.generate(analysis, config)
    md = markdown.generate_markdown(analysis, config)
    print_summary(analysis)
    print(f"\n仪表盘已生成：{path}")
    print(f"框架文档已生成：{md}")
    datasets.rebuild_filled()
    datasets.snapshot()


def cmd_data(args: argparse.Namespace) -> None:
    if getattr(args, "rebuild", False):
        datasets.rebuild_filled()
    datasets.snapshot()


def cmd_report(args: argparse.Namespace) -> None:
    config = load_config()
    analysis = read_json(DATA / "analysis.json")
    if not analysis:
        raise SystemExit("没有缓存分析结果，请先运行：python invest_system/run.py update")
    path = report.generate(analysis, config)
    md = markdown.generate_markdown(analysis, config)
    print(f"仪表盘已重绘：{path}")
    print(f"框架文档已重写：{md}")


def cmd_check(args: argparse.Namespace) -> None:
    analysis = read_json(DATA / "analysis.json")
    if not analysis:
        raise SystemExit("没有缓存分析结果，请先运行：python invest_system/run.py update")
    print_summary(analysis)
    if getattr(args, "verify_docs", False) and not verify_docs(analysis):
        raise SystemExit(1)


def cmd_backtest(args: argparse.Namespace) -> None:
    from engine import backtest

    backtest.main()


def cmd_validation(args: argparse.Namespace) -> None:
    from research import diagnostics, long_window, stress

    long_window.main()
    stress.main()
    diagnostics.main()


def cmd_research(args: argparse.Namespace) -> None:
    from research import cost, satellite, theme_erp, timing

    theme_erp.main()
    satellite.main()
    timing.main()
    cost.main()


def cmd_all(args: argparse.Namespace) -> None:
    cmd_update(args)
    cmd_backtest(args)
    cmd_validation(args)
    cmd_research(args)
    config = load_config()
    analysis = read_json(DATA / "analysis.json")
    report.generate(analysis, config)
    markdown.generate_markdown(analysis, config)
    datasets.snapshot()
    print("\n全量更新完成：数据、仪表盘、回测、验证与研究结果已刷新。")


def verify_docs(analysis: dict) -> bool:
    """校验使用说明中的关键数字是否与当前产物一致，防止手写漂移。"""
    doc = (Path(__file__).resolve().parent.parent / "使用说明.md").read_text(encoding="utf-8")
    checks: list[tuple[str, list[str]]] = []
    erp = analysis.get("erp")
    if erp is not None:
        checks.append(("ERP", [f"{float(erp):.2f}%", f"{float(erp):.1f}%"]))
    equity = float(analysis.get("equity_target", 0)) * 100
    checks.append(("权益仓位", [f"{equity:.0f}%"]))
    bt = read_json(DATA / "backtest_results.json", {}) or {}
    m = (bt.get("full_metrics") or {}).get(bt.get("choice", ""), {}) or {}
    if m:
        checks.append(("回测年化", [f"{float(m.get('cagr', 0))*100:.2f}%", f"{float(m.get('cagr', 0))*100:.1f}%"]))
        checks.append(("回测最大回撤", [f"{float(m.get('max_drawdown', 0))*100:.2f}%", f"{float(m.get('max_drawdown', 0))*100:.1f}%"]))
    version = f"v{analysis.get('config_version', '')}"
    checks.append(("配置版本", [version]))
    missing = []
    for label, candidates in checks:
        if not any(c in doc for c in candidates):
            missing.append(f"{label}（期望出现 {' / '.join(candidates)}）")
    if missing:
        print("\n[文档校验] 使用说明.md 可能已过期：")
        for item in missing:
            print(f"  - {item}")
        return False
    print("\n[文档校验] 使用说明.md 关键数字与产物一致。")
    return True


def print_summary(a: dict) -> None:
    print("\n" + "=" * 70)
    print(f"整体机会温度：{a['overall_score']:.0f}（估值 {a['overall_valuation']:.0f} · 确定性 {a['overall_certainty']:.0f}，{a['overall_temperature']}）")
    print(f"权益总仓位目标：{a['equity_target']*100:.0f}%  |  防御：{a['defensive_target']*100:.0f}%")
    if a.get("gold_target", 0) > 0:
        print(f"黄金：{a['gold_target']*100:.0f}%")
    commodity = next((b.get("target", 0) for b in a.get("buckets", []) if b.get("id") == "commodity"), 0)
    if commodity > 0:
        print(f"商品：{commodity*100:.0f}%")
    print(f"10Y国债：{a['treasury']:.2f}%")
    print("-" * 70)
    print(f"{'桶':<10}{'基准':>8}{'建议':>8}{'机会分':>8}{'估值':>7}{'确定性':>8}  温度")
    for b in a["buckets"]:
        if b["id"] in ("ai_watch", "gold", "commodity") and b["target"] <= 0:
            continue
        print(f"{b['name']:<10}{b['base']*100:>7.0f}%{b['target']*100:>8.1f}%{b['score']:>8.0f}{b['valuation_score']:>7.0f}{b['certainty_score']:>8.0f}  {b['temperature']}")
    print("-" * 70)
    print("资源内部（按机会分排序）：")
    for x in [i for i in a["industries"] if i.get("bucket") == "resources"]:
        print(f"  {x['name']:<8} 机会 {x['score']:>5.1f}  估值 {x['valuation_score']:>5.1f}  确定性 {x['certainty_score']:>5.1f}  {x['temperature']}  上限 {x.get('certainty_cap',0)*100:.0f}%")
    print("-" * 70)
    print("价值方向（前 6）：")
    for x in [i for i in a["industries"] if i.get("bucket") == "value"][:6]:
        print(f"  {x['name']:<8} 机会 {x['score']:>5.1f}  估值 {x['valuation_score']:>5.1f}  确定性 {x['certainty_score']:>5.1f}  {x['temperature']}  上限 {x.get('certainty_cap',0)*100:.0f}%")
    print("=" * 70)


def main() -> None:
    parser = argparse.ArgumentParser(description="个人投资罗盘")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("update", help="更新数据并生成仪表盘")
    p.set_defaults(func=cmd_update)
    p = sub.add_parser("report", help="用缓存重绘仪表盘")
    p.set_defaults(func=cmd_report)
    p = sub.add_parser("check", help="终端查看当前结论")
    p.add_argument("--verify-docs", action="store_true", help="校验使用说明.md 的关键数字")
    p.set_defaults(func=cmd_check)
    p = sub.add_parser("data", help="刷新数据资产清单（来源/时间范围/校验）")
    p.add_argument("--rebuild", action="store_true", help="重建 sw_monthly_filled.csv")
    p.set_defaults(func=cmd_data)
    p = sub.add_parser("backtest", help="运行主回测")
    p.set_defaults(func=cmd_backtest)
    p = sub.add_parser("validation", help="运行长周期/压力/尽调")
    p.set_defaults(func=cmd_validation)
    p = sub.add_parser("research", help="运行策略研究")
    p.set_defaults(func=cmd_research)
    p = sub.add_parser("all", help="全量更新：数据+回测+验证+研究+仪表盘")
    p.set_defaults(func=cmd_all)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    main()
