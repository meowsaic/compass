"""使用说明关键数字校验。"""
from __future__ import annotations

from compass import __version__
from compass.config import Config
from compass.paths import ROOT
from compass.storage.repositories import Store


def verify_docs(store: Store, config: Config) -> bool:
    doc_path = ROOT / "使用说明.md"
    if not doc_path.exists():
        print("[文档校验] 缺少 使用说明.md")
        return False
    doc = doc_path.read_text(encoding="utf-8")
    analysis = store.artifacts.get("analysis") or {}
    bt = store.artifacts.get("backtest") or {}
    checks: list[tuple[str, list[str]]] = []
    artifact_engine = str(analysis.get("engine_version") or "")
    backtest_engine = str(bt.get("engine_version") or "")
    if artifact_engine and artifact_engine != __version__:
        print(f"[文档校验] 分析产物引擎版本 {artifact_engine} 与当前 {__version__} 不一致，请重算")
        return False
    if backtest_engine and backtest_engine != __version__:
        print(f"[文档校验] 回测产物引擎版本 {backtest_engine} 与当前 {__version__} 不一致，请重算")
        return False
    checks.append(("引擎版本", [f"引擎 **{__version__}**"]))
    erp = analysis.get("erp")
    if erp is not None:
        checks.append(("ERP", [f"{float(erp):.2f}%", f"ERP **{float(erp):.2f}%**"]))
    equity = float(analysis.get("equity_target", 0)) * 100
    checks.append(("权益仓位", [f"权益目标 **{equity:.0f}%**", f"权益总仓位目标：{equity:.0f}%"]))
    m = (bt.get("full_metrics") or {}).get(bt.get("choice", ""), {}) or {}
    if m:
        checks.append(("回测年化", [f"**{float(m.get('cagr', 0))*100:.2f}%**"]))
        checks.append(("回测最大回撤", [f"**{float(m.get('max_drawdown', 0))*100:.2f}%**"]))
    v = (bt.get("validation_metrics") or {}).get(bt.get("choice", ""), {}) or {}
    if v:
        checks.append(("验证期年化", [f"**{float(v.get('cagr', 0))*100:.2f}%**"]))
    long_metrics = ((store.artifacts.get("long_backtest") or {}).get("metrics") or {}).get("strategy") or {}
    if long_metrics:
        checks.append(("长周期年化", [f"**{float(long_metrics.get('cagr', 0))*100:.2f}%**"]))
        checks.append(("长周期最大回撤", [f"**{float(long_metrics.get('max_drawdown', 0))*100:.2f}%**"]))
    checks.append(("配置版本", [f"v{config.version}"]))
    missing = [label for label, candidates in checks if not any(c in doc for c in candidates)]
    if missing:
        print("[文档校验] 使用说明.md 可能已过期：" + "、".join(missing))
        return False
    dataset_doc = ROOT / "数据集说明.md"
    if not dataset_doc.exists():
        print("[文档校验] 缺少 数据集说明.md")
        return False
    from compass.services.reports import dataset_doc_text

    doc_text = dataset_doc.read_text(encoding="utf-8")
    # 恒定要求独立表出现在文档中，避免生成器与校验器同源遗漏时自证通过。
    if "| nt_holders |" not in doc_text:
        print("[文档校验] 数据集说明.md 缺少独立表 nt_holders，请重新生成")
        return False
    if doc_text != dataset_doc_text(store):
        print("[文档校验] 数据集说明.md 与数据库元数据不一致，请运行：python -m compass docs")
        return False
    print("[文档校验] 使用说明.md 关键数字与产物一致；数据集说明.md 与元数据一致。")
    return True
