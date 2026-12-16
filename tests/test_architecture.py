from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path

import pytest

from compass.config import load_config, policy_fingerprint

ROOT = Path(__file__).resolve().parents[1]


def test_domain_does_not_depend_on_adapters_or_frameworks() -> None:
    forbidden = (
        "compass.storage",
        "compass.services",
        "compass.sources",
        "compass.tui",
        "compass.render",
        "compass.engine",
        "compass.web",
        "compass.cli",
        "fastapi",
        "textual",
    )
    violations = []
    for path in (ROOT / "compass" / "domain").glob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            names: list[str] = []
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            for name in names:
                if name == "compass.domain" or name.startswith("compass.domain."):
                    continue
                if name.startswith(forbidden):
                    violations.append(f"{path.name}:{node.lineno}: {name}")
    assert violations == []


def test_sources_do_not_depend_on_engine() -> None:
    # 抓取层只产出原始数据，不得反向依赖回测口径；配置派生的代码集合走 domain。
    violations = []
    for path in (ROOT / "compass" / "sources").glob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            names: list[str] = []
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            for name in names:
                if name == "compass.engine" or name.startswith("compass.engine."):
                    violations.append(f"{path.name}:{node.lineno}: {name}")
    assert violations == []


def test_engine_does_not_depend_on_services() -> None:
    # 回测与面板只依赖 domain 与 storage；分析流水线已下沉 domain，
    # engine 不得再反向依赖用例编排层。
    violations = []
    for path in (ROOT / "compass" / "engine").glob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            names: list[str] = []
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            for name in names:
                if name == "compass.services" or name.startswith("compass.services."):
                    violations.append(f"{path.name}:{node.lineno}: {name}")
    assert violations == []


def test_engine_does_not_depend_on_render() -> None:
    # 计算层不生成 HTML/产物；渲染与落盘由 services 编排，保证 engine 可纯测试。
    violations = []
    for path in (ROOT / "compass" / "engine").glob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            names: list[str] = []
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            for name in names:
                if name == "compass.render" or name.startswith("compass.render."):
                    violations.append(f"{path.name}:{node.lineno}: {name}")
    assert violations == []


def test_advisory_domain_is_independent() -> None:
    # 建议层是独立只读链路：domain/advisory 只做纯计算，不依赖存储/服务/引擎/Web/框架，
    # 也不反向依赖核心决策层，避免建议与核心策略耦合。
    forbidden = (
        "compass.storage",
        "compass.services",
        "compass.sources",
        "compass.render",
        "compass.engine",
        "compass.web",
        "compass.cli",
        "compass.domain.decision",
        "fastapi",
    )
    violations = []
    for path in (ROOT / "compass" / "domain" / "advisory").rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            names: list[str] = []
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            for name in names:
                if name == "compass.domain.advisory" or name.startswith("compass.domain.advisory."):
                    continue
                if name.startswith(forbidden):
                    violations.append(f"{path.name}:{node.lineno}: {name}")
    assert violations == []


def test_core_decision_and_backtest_do_not_depend_on_advisory() -> None:
    # 建议层不得进入核心决策/回测口径：核心模块不能 import advisory。
    targets = [
        ROOT / "compass" / "services" / "decision.py",
        ROOT / "compass" / "domain" / "ledger.py",
        *sorted((ROOT / "compass" / "domain" / "decision").rglob("*.py")),
        *sorted((ROOT / "compass" / "engine").rglob("*.py")),
    ]
    violations = []
    for path in targets:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            names: list[str] = []
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            for name in names:
                if (
                    name == "compass.domain.advisory"
                    or name.startswith("compass.domain.advisory.")
                    or name == "compass.services.advisory"
                    or name.startswith("compass.services.advisory.")
                ):
                    violations.append(f"{path.relative_to(ROOT)}:{node.lineno}: {name}")
    assert violations == []


def test_services_do_not_touch_sql_directly() -> None:
    # 用例层只通过 storage 仓库层读写数据库：直接 conn.execute 会把事务边界和
    # 表结构口径散落到 services，并绕开 PortfolioStore 的行级语义。
    violations = []
    for path in (ROOT / "compass" / "services").glob("*.py"):
        text = path.read_text(encoding="utf-8")
        for lineno, line in enumerate(text.splitlines(), start=1):
            if ".execute(" in line or "sqlite3" in line:
                violations.append(f"{path.name}:{lineno}: {line.strip()}")
    assert violations == []


def test_policy_fingerprint_is_stable_and_sensitive() -> None:
    config = load_config()
    assert policy_fingerprint(config.raw) == "bb52e983f96639b7dc650aaf0dcc7c1cde66650b8344173896ea74536fc477d3"
    changed = json.loads(json.dumps(config.raw))
    changed["rules"]["max_equity"] = 0.71
    assert policy_fingerprint(changed) != policy_fingerprint(config.raw)


def test_frozen_policy_evidence_matches_current_config() -> None:
    evidence = ROOT / "归档" / "基线证据" / "policy-config.json"
    if not evidence.exists():
        pytest.skip(
            f"缺少冻结基线证据：{evidence}；请把 v5 基线的 backtest.json 与 "
            "policy-config.json 放入 归档/基线证据/（该目录可提交），"
            "没有它无法核对冻结策略指纹"
        )
    frozen = json.loads(evidence.read_text(encoding="utf-8"))
    keys = ("rules", "buckets", "instruments", "engine", "industry_meta")
    canonical = json.dumps({k: frozen.get(k) for k in keys}, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    assert hashlib.sha256(canonical).hexdigest() == policy_fingerprint(load_config().raw)
