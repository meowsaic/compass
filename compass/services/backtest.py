"""回测用例：engine 只负责计算，落盘与 HTML 报告在本层完成。"""
from __future__ import annotations

from typing import Any

from compass.config import Config
from compass.engine.backtest import build_backtest_payload
from compass.logging import log as _log
from compass.render.backtest_report import generate_report
from compass.storage.repositories import Store


def publish_backtest(store: Store, config: Config) -> dict[str, Any]:
    """运行回测、写入 backtest artifact 并生成 HTML 报告，返回 payload。"""
    run = build_backtest_payload(store, config)
    payload = run.payload
    store.artifacts.put(
        "backtest", payload, config_version=config.version, data_as_of=payload["data_as_of"],
        config_hash=payload["config_hash"], engine_version=payload["engine_version"],
    )

    path = generate_report(run.result, run.stats)

    df = run.result["returns"]
    full = run.stats["full"]
    valid = run.stats["valid"]
    choice = payload["choice"]
    _log("\n全样本（净费后）：")
    for name in df.columns:
        m = full[name]
        _log(f"  {name}: 年化 {m['cagr']*100:.2f}% | 回撤 {m['max_drawdown']*100:.2f}% | Sharpe {m['sharpe']:.2f} | Calmar {m['calmar']:.2f}")
    _log("\n验证期（净费后）：")
    for name in df.columns:
        m = valid[name]
        _log(f"  {name}: 年化 {m['cagr']*100:.2f}% | 回撤 {m['max_drawdown']*100:.2f}% | Sharpe {m['sharpe']:.2f} | Calmar {m['calmar']:.2f}")
    _log(f"\n最终选择：{choice}（ERP 只调总仓位，桶权重和桶内权重固定）")
    _log("\n调仓频率（2011-07 起）：")
    for label, m in (payload.get("frequency") or {}).items():
        _log(f"  {label}: 年化 {m['cagr']*100:.2f}% | 回撤 {m['max_drawdown']*100:.2f}% | Sharpe {m['sharpe']:.2f} | 年化换手 {m['annual_turnover']*100:.1f}%")
    _log(f"\n回测报告：{path}")
    return payload
