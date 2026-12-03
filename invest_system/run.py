# -*- coding: utf-8 -*-
"""个人投资罗盘 CLI

用法：
    python -X utf8 invest_system/run.py update     # 更新数据 + 重算 + 生成仪表盘
    python -X utf8 invest_system/run.py report     # 用缓存重绘仪表盘
    python -X utf8 invest_system/run.py check      # 终端查看当前结论
    python -X utf8 invest_system/run.py data       # 刷新数据资产清单
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent
if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))

from common import DATA, load_config, read_json  # noqa: E402
import datasets  # noqa: E402
import fetch  # noqa: E402
import model  # noqa: E402
import report  # noqa: E402


def cmd_update(args: argparse.Namespace) -> None:
    config = load_config()
    raw = fetch.build_raw(config)
    analysis = model.build_analysis(raw, config)
    path = report.generate(analysis, config)
    md = report.generate_markdown(analysis, config)
    print_summary(analysis)
    print(f"\n仪表盘已生成：{path}")
    print(f"框架文档已生成：{md}")
    datasets.snapshot()


def cmd_data(args: argparse.Namespace) -> None:
    datasets.snapshot()


def cmd_report(args: argparse.Namespace) -> None:
    config = load_config()
    analysis = read_json(DATA / "analysis.json")
    if not analysis:
        raise SystemExit("没有缓存分析结果，请先运行：python invest_system/run.py update")
    path = report.generate(analysis, config)
    md = report.generate_markdown(analysis, config)
    print(f"仪表盘已重绘：{path}")
    print(f"框架文档已重写：{md}")


def cmd_check(args: argparse.Namespace) -> None:
    analysis = read_json(DATA / "analysis.json")
    if not analysis:
        raise SystemExit("没有缓存分析结果，请先运行：python invest_system/run.py update")
    print_summary(analysis)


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
    p.set_defaults(func=cmd_check)
    p = sub.add_parser("data", help="刷新数据资产清单（来源/时间范围/校验）")
    p.set_defaults(func=cmd_data)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    main()
