from __future__ import annotations

import ast
import hashlib
import json
import subprocess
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


# --- P0-3 层边界矩阵与调用级门禁 ---

COMPASS = ROOT / "compass"

# 迁移期 allowlist：必须精确到「文件 → 符号」，并写明清理条件；清理后删除条目。
# 禁止整层跳过，也禁止模块前缀匹配（符号必须与违规项完全一致）。
IMPORT_ALLOWLIST: dict[str, dict[str, str]] = {
    "compass/engine/backtest.py": {
        "compass.config.load_config": (
            "TODO: 迁移期保留 build_backtest_payload(store, None) 的默认配置回退；"
            "待公开调用方全部显式注入 config 后清理该导入与 None 回退"
        ),
    },
}
CALL_ALLOWLIST: dict[str, dict[str, str]] = {}


def _layer_files(*parts: str) -> list[Path]:
    base = COMPASS.joinpath(*parts)
    if base.is_dir():
        return sorted(base.rglob("*.py"))
    return [base] if base.exists() else []


def _all_python_files() -> list[Path]:
    return sorted(COMPASS.rglob("*.py"))


def _rel(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def _module_names(tree: ast.AST, path: Path) -> list[tuple[int, str]]:
    """收集精确导入符号；`from pkg import name` 记录 `pkg.name` 供逐符号门禁。"""
    out: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                out.append((node.lineno, alias.name))
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if node.level:
                pkg_parts = list(path.relative_to(COMPASS).with_suffix("").parts[:-1])
                trim = node.level - 1
                base = pkg_parts[: len(pkg_parts) - trim] if trim else pkg_parts
                module = ".".join(["compass", *base, *([module] if module else [])])
            if not module:
                continue
            if not node.names:
                out.append((node.lineno, module))
            for alias in node.names:
                out.append((node.lineno, module if alias.name == "*" else f"{module}.{alias.name}"))
    return out


def _matches(name: str, prefixes: tuple[str, ...]) -> bool:
    return any(name == prefix or name.startswith(prefix + ".") for prefix in prefixes)


def _root_name(node: ast.AST) -> str:
    while isinstance(node, ast.Attribute):
        node = node.value
    return node.id if isinstance(node, ast.Name) else ""


def _literal_open_mode(node: ast.Call, *, method: bool) -> str | None:
    """提取 open 的 mode：内置 open 在 args[1]，Path.open 等方法在 args[0]。"""
    if method:
        mode_node: ast.AST | None = node.args[0] if node.args else None
    else:
        mode_node = node.args[1] if len(node.args) >= 2 else None
    for keyword in node.keywords:
        if keyword.arg == "mode":
            mode_node = keyword.value
    if isinstance(mode_node, ast.Constant) and isinstance(mode_node.value, str):
        return mode_node.value
    return None


def _is_path_replace(node: ast.Call) -> bool:
    """Path.replace(target) 只有一个位置参数，或显式 target=；字符串 replace 需两个参数。"""
    if any(keyword.arg == "target" for keyword in node.keywords):
        return True
    string_like_keywords = {"old", "new", "to_replace", "value"}
    return len(node.args) == 1 and not any(
        keyword.arg in string_like_keywords for keyword in node.keywords
    )


def _write_violations(tree: ast.AST) -> list[tuple[int, str]]:
    """文件写入调用：write_text/write_bytes、open(..., "w")、dump/to_csv 等。"""
    out: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if isinstance(func, ast.Name) and func.id == "open":
            mode = _literal_open_mode(node, method=False)
            if mode and any(ch in mode for ch in "wax+"):
                out.append((node.lineno, f'open(..., "{mode}")'))
        elif isinstance(func, ast.Attribute):
            attr = func.attr
            root = _root_name(func.value)
            if attr == "open":
                mode = _literal_open_mode(node, method=True)
                if mode and any(ch in mode for ch in "wax+"):
                    out.append((node.lineno, f'open(..., "{mode}")'))
            elif attr in {
                "write_text",
                "write_bytes",
                "writelines",
                "to_csv",
                "to_pickle",
                "to_excel",
                "to_parquet",
            }:
                out.append((node.lineno, attr))
            elif attr in {"mkdir", "makedirs", "unlink", "rmdir", "touch"}:
                out.append((node.lineno, f"{root}.{attr}" if root else attr))
            elif attr == "remove" and root in {"os", "shutil"}:
                out.append((node.lineno, f"{root}.remove"))
            elif attr in {"copy", "copy2", "copyfile", "copytree", "move"} and root == "shutil":
                out.append((node.lineno, f"shutil.{attr}"))
            elif attr == "replace":
                if root in {"os", "shutil"}:
                    out.append((node.lineno, f"{root}.replace"))
                elif _is_path_replace(node):
                    out.append((node.lineno, f"{root}.replace" if root else "replace"))
            elif attr == "dump" and root in {"pickle", "json", "marshal"}:
                out.append((node.lineno, f"{root}.dump"))
    return out


def _call_violations(tree: ast.AST) -> list[tuple[int, str]]:
    """调用级边界：db.transaction、conn= 与原始 execute/executemany 等。"""
    out: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        for keyword in node.keywords:
            if keyword.arg == "conn":
                out.append((node.lineno, "conn="))
        func = node.func
        if isinstance(func, ast.Attribute):
            if func.attr == "transaction":
                out.append((node.lineno, "db.transaction"))
            elif func.attr in {"execute", "executemany", "executescript"}:
                out.append((node.lineno, func.attr))
    return out


def _allowed(table: dict[str, dict[str, str]], rel_path: str, symbol: str) -> bool:
    """allowlist 必须精确到文件→符号：只做完全相等匹配，禁止模块前缀放行。"""
    return symbol in table.get(rel_path, {})


def _layer_violations(rule: dict) -> list[str]:
    violations: list[str] = []
    for path in rule["files"]():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        rel_path = _rel(path)
        for lineno, name in _module_names(tree, path):
            if _matches(name, rule["forbidden_imports"]) and not _allowed(
                IMPORT_ALLOWLIST, rel_path, name
            ):
                violations.append(f"{rel_path}:{lineno}: import {name}")
        forbidden_calls = rule["forbidden_calls"]
        if "file_write" in forbidden_calls:
            for lineno, label in _write_violations(tree):
                if not _allowed(CALL_ALLOWLIST, rel_path, label):
                    violations.append(f"{rel_path}:{lineno}: {label}")
        for lineno, label in _call_violations(tree):
            if label in forbidden_calls and not _allowed(CALL_ALLOWLIST, rel_path, label):
                violations.append(f"{rel_path}:{lineno}: {label}")
    return violations


LAYER_RULES: dict[str, dict] = {
    "domain": {
        "files": lambda: _layer_files("domain"),
        "forbidden_imports": (
            "compass.config",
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
            "sqlite3",
        ),
        "forbidden_calls": (
            "file_write",
            "conn=",
            "db.transaction",
            "execute",
            "executemany",
            "executescript",
        ),
    },
    "engine": {
        "files": lambda: _layer_files("engine"),
        "forbidden_imports": (
            "compass.storage",
            "compass.config",
            "compass.services",
            "compass.sources",
            "compass.render",
            "compass.web",
            "compass.cli",
            "sqlite3",
        ),
        "forbidden_calls": (
            "file_write",
            "conn=",
            "db.transaction",
            "execute",
            "executemany",
            "executescript",
        ),
    },
    "services": {
        "files": lambda: _layer_files("services"),
        "forbidden_imports": ("compass.storage.db", "compass.storage.export", "sqlite3"),
        "forbidden_calls": ("conn=", "db.transaction", "execute", "executemany", "executescript"),
    },
    "sources": {
        "files": lambda: _layer_files("sources"),
        "forbidden_imports": (
            "compass.config",
            "compass.services",
            "compass.engine",
            "compass.web",
            "compass.cli",
            "sqlite3",
        ),
        "forbidden_calls": (
            "file_write",
            "conn=",
            "db.transaction",
            "execute",
            "executemany",
            "executescript",
        ),
    },
    "web.py": {
        "files": lambda: _layer_files("web.py"),
        "forbidden_imports": ("compass.storage", "sqlite3"),
        "forbidden_calls": ("conn=", "db.transaction", "execute", "executemany", "executescript"),
    },
    "cli.py": {
        "files": lambda: _layer_files("cli.py"),
        "forbidden_imports": ("compass.storage", "sqlite3"),
        "forbidden_calls": ("conn=", "db.transaction", "execute", "executemany", "executescript"),
    },
}


@pytest.mark.parametrize("layer", list(LAYER_RULES))
def test_layer_boundary_matrix(layer: str) -> None:
    violations = _layer_violations(LAYER_RULES[layer])
    assert violations == [], f"{layer} 违反层边界：\n" + "\n".join(violations)


def test_architecture_matrix_covers_every_module() -> None:
    restricted = set()
    for rule in LAYER_RULES.values():
        restricted.update(rule["files"]())
    unrestricted = set(_layer_files("storage")) | set(_layer_files("render")) | set(
        _layer_files("research")
    )
    unrestricted.update(
        path
        for path in sorted(COMPASS.glob("*.py"))
        if path.name not in {"web.py", "cli.py"}
    )
    all_files = set(_all_python_files())
    missing = sorted(_rel(path) for path in all_files - restricted - unrestricted)
    assert missing == [], f"以下模块未纳入层边界矩阵：{missing}"
    assert not (restricted & unrestricted)


def test_architecture_allowlist_is_precise_and_documented() -> None:
    for table in (IMPORT_ALLOWLIST, CALL_ALLOWLIST):
        for rel_path, entries in table.items():
            assert (ROOT / rel_path).is_file(), f"allowlist 文件不存在：{rel_path}"
            for symbol, reason in entries.items():
                assert symbol and "*" not in symbol and not symbol.endswith("."), (
                    f"allowlist 符号必须精确：{rel_path}:{symbol}"
                )
                assert reason.strip() and ("TODO" in reason or "清理" in reason), (
                    f"allowlist 必须写明后续清理条件：{rel_path}:{symbol}"
                )


def test_architecture_allowlist_never_prefix_matches() -> None:
    table = {"a.py": {"compass.config.load_config": "TODO: 清理条件"}}
    assert _allowed(table, "a.py", "compass.config.load_config") is True
    assert _allowed(table, "a.py", "compass.config") is False
    assert _allowed(table, "a.py", "compass.config.load_config.extra") is False
    assert _allowed(table, "b.py", "compass.config.load_config") is False


def _write_labels(code: str) -> list[str]:
    return [label for _, label in _write_violations(ast.parse(code))]


def _call_labels(code: str) -> list[str]:
    return [label for _, label in _call_violations(ast.parse(code))]


def test_architecture_write_detector_catches_all_write_forms() -> None:
    cases = {
        'p.open("w")': "open",
        'p.open(mode="wb")': "open",
        'open("x", "w")': "open",
        'open("x", mode="a")': "open",
        "p.replace(target)": "replace",
        'Path("a").replace("b")': "replace",
        "os.remove(path)": "os.remove",
        "os.replace(a, b)": "os.replace",
        "shutil.copy(a, b)": "shutil.copy",
        "shutil.copy2(a, b)": "shutil.copy2",
        "shutil.copyfile(a, b)": "shutil.copyfile",
        "shutil.move(a, b)": "shutil.move",
        "p.touch()": "touch",
        'p.write_text("x")': "write_text",
        'p.write_bytes(b"x")': "write_bytes",
    }
    for code, expected in cases.items():
        labels = _write_labels(code)
        assert any(expected in label for label in labels), f"{code!r} 未被拦截：{labels}"
    # 只读与普通字符串替换不得误报。
    assert _write_labels('p.open("rb")') == []
    assert _write_labels('p.open(mode="r")') == []
    assert _write_labels('s.replace(",", "")') == []


def test_architecture_call_detector_catches_db_cursor_forms() -> None:
    cases = {
        "db.transaction(path)": "db.transaction",
        "conn.execute(sql)": "execute",
        "conn.executemany(sql, rows)": "executemany",
        "conn.executescript(sql)": "executescript",
        "portfolio.transactions(conn=conn)": "conn=",
    }
    for code, expected in cases.items():
        labels = _call_labels(code)
        assert any(expected in label for label in labels), f"{code!r} 未被拦截：{labels}"


def _attribute_chain(node: ast.Attribute) -> str:
    parts: list[str] = []
    current: ast.AST = node
    while isinstance(current, ast.Attribute):
        parts.append(current.attr)
        current = current.value
    if isinstance(current, ast.Name):
        parts.append(current.id)
    return ".".join(reversed(parts))


def test_web_adapter_uses_services_instead_of_store_internals() -> None:
    forbidden_suffixes = (
        ".store.artifacts",
        ".store.market",
        ".store.portfolio",
        ".db_module",
    )
    violations: list[str] = []
    for rel_path in ("compass/web.py", "compass/contracts.py"):
        tree = ast.parse((ROOT / rel_path).read_text(encoding="utf-8"), filename=rel_path)
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute):
                chain = _attribute_chain(node)
                if any(chain.endswith(suffix) for suffix in forbidden_suffixes):
                    violations.append(f"{rel_path}:{node.lineno}: {chain}")
            elif isinstance(node, ast.Name) and node.id == "db_module":
                violations.append(f"{rel_path}:{node.lineno}: db_module")
    assert violations == []


@pytest.mark.skipif(
    not (ROOT / "data" / "compass.db").exists(),
    reason="缺少 data/compass.db，跳过 r3 注册表核对",
)
def test_contract_gate_registry_matches_r3() -> None:
    from compass import registry
    from compass.storage.repositories import Store

    store = Store(ROOT / "data" / "compass.db", readonly=True)
    observed = {info.key for info in store.market.list_datasets()}
    assert len(observed) == 29
    assert observed <= set(registry.DATASET_SPECS)
    for key in observed:
        assert registry.DATASET_SPECS[key].storage_kind == "observations"
    for key, spec in registry.DATASET_SPECS.items():
        if spec.storage_kind == "observations" and key not in observed:
            assert spec.allow_missing, f"{key} 未入库但未声明 allow_missing"
    registry.validate_observation_datasets(sorted(observed))


def test_contract_gate_api_routes_and_snapshot_manifest() -> None:
    import re

    from compass import contracts

    assert set(contracts.API_ROUTES) == (
        set(contracts.SNAPSHOT_ROUTE_FILES)
        | {contracts.FLOW_ROUTE}
        | set(contracts.SNAPSHOT_UNAVAILABLE_ROUTES)
    )
    keys = contracts.snapshot_file_keys()
    assert len(keys) == len(set(keys)) == len(contracts.SNAPSHOT_ROUTE_FILES) + 12
    assert keys[: len(contracts.SNAPSHOT_ROUTE_FILES)] == list(
        contracts.SNAPSHOT_ROUTE_FILES.values()
    )
    api_ts = (ROOT / "web" / "src" / "api.ts").read_text(encoding="utf-8")
    block = re.search(
        r"const SNAPSHOT_FILES: Record<string, string> = \{(.*?)\n\}",
        api_ts,
        re.DOTALL,
    )
    assert block is not None
    frontend = dict(re.findall(r"'([^']+)':\s*'([^']+)'", block.group(1)))
    assert frontend == contracts.SNAPSHOT_ROUTE_FILES


def test_contract_gate_quality_keys_single_source() -> None:
    from compass import contracts
    from compass.services import snapshot

    assert snapshot.QUALITY_KEYS is contracts.QUALITY_KEYS
    assert snapshot.TRANSACTION_KEYS is contracts.TRANSACTION_KEYS
    assignments: list[tuple[str, str]] = []
    for path in _all_python_files():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                targets = [target for target in node.targets if isinstance(target, ast.Name)]
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                targets = [node.target]
            else:
                continue
            for target in targets:
                if target.id in {"QUALITY_KEYS", "TRANSACTION_KEYS"}:
                    assignments.append((_rel(path), target.id))
    assert sorted(assignments) == [
        ("compass/contracts.py", "QUALITY_KEYS"),
        ("compass/contracts.py", "TRANSACTION_KEYS"),
    ]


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


def test_repository_has_no_gitlinks_or_archive_artifacts() -> None:
    # 防止把嵌套仓库（gitlink，mode 160000）与传输/压缩产物（*.bundle、*.db.gz）误提交进仓库
    if not (ROOT / ".git").exists():
        pytest.skip("非 git 工作区，跳过仓库索引检查")
    result = subprocess.run(
        ["git", "-c", "core.quotepath=false", "ls-files", "-s"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if result.returncode != 0:
        pytest.skip("无法读取 git 索引")
    violations: list[str] = []
    for line in result.stdout.splitlines():
        meta, _, path = line.partition("\t")
        mode = meta.split()[0] if meta.split() else ""
        if mode == "160000":
            violations.append(f"gitlink: {path}")
        elif path.endswith((".bundle", ".db.gz")):
            violations.append(f"产物文件: {path}")
    assert violations == []
