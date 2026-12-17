from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path

import pandas as pd
import pytest

from compass import contracts, registry

ROOT = Path(__file__).resolve().parents[1]
R3_DB = ROOT / "data" / "compass.db"
NOW = datetime(2026, 12, 9, 12, 0)


def _put(store, dataset: str, ref: str, field: str, value: float = 1.0) -> None:
    store.market.upsert_series(
        dataset,
        ref,
        pd.DataFrame({"date": ["2026-12-08"], field: [value]}),
        [field],
    )


def test_registry_exports_and_derived_constants() -> None:
    assert len(registry.DATASET_SPECS) == len(registry.DATASETS) == 39
    assert registry.ANALYSIS_INPUTS == (
        "sw_monthly", "sw_daily", "cs_index", "cs_dividend", "treasury", "legulegu_pe",
    )
    assert registry.CATEGORY_ORDER == [
        "核心估值", "市场与宏观", "资金面与 ETF", "基金持仓研究", "赔率与另类资产", "其他",
    ]
    for key, spec in registry.DATASET_SPECS.items():
        assert isinstance(spec, registry.DatasetSpec)
        assert set(spec.required_fields) <= set(spec.fields)
        assert spec.storage_kind in {"observations", "table", "external"}
        assert spec.category in registry.CATEGORY_ORDER
        assert registry.DATASETS[key]["required_fields"] == list(spec.required_fields)
        assert registry.DATASETS[key]["fields"] == list(spec.fields)
    from compass.services.update import ANALYSIS_INPUTS as update_inputs

    assert update_inputs == registry.ANALYSIS_INPUTS
    from compass.services.data_quality import CATEGORY_ORDER, DATASETS

    assert DATASETS is registry.DATASETS
    assert CATEGORY_ORDER is registry.CATEGORY_ORDER


def test_optional_r3_fields_are_registered_but_not_gate_required() -> None:
    optional = {
        "cs_index": ("amount",),
        "cs_dividend": ("pe1", "pe2"),
        "treasury": ("cn2y",),
        "legulegu_pe": ("rolling_pe",),
    }
    for key, fields in optional.items():
        spec = registry.DATASET_SPECS[key]
        for field in fields:
            assert field in spec.fields
            assert field not in spec.required_fields
    # 既有门禁字段保持不变。
    assert registry.DATASET_SPECS["cs_index"].required_fields == ("close", "pe")
    assert registry.DATASET_SPECS["cs_dividend"].required_fields == ("dy1", "dy2")
    assert registry.DATASET_SPECS["treasury"].required_fields == ("cn10y",)
    assert registry.DATASET_SPECS["legulegu_pe"].required_fields == ("static_pe",)


def test_optional_fields_do_not_create_gate_issues(store) -> None:
    from compass.services.data_quality import assess_data_quality

    # 只提供旧门禁字段；新增可选字段缺失不得产生 missing_required_field。
    _put(store, "cs_index", "000300", "close", 4000.0)
    _put(store, "cs_index", "000300", "pe", 12.0)
    _put(store, "treasury", "", "cn10y", 2.0)
    _put(store, "legulegu_pe", "000300", "static_pe", 12.0)
    _put(store, "sw_monthly", "", "close", 100.0)
    _put(store, "sw_monthly", "", "pe", 12.0)
    _put(store, "sw_monthly", "", "pb", 1.2)
    _put(store, "sw_monthly", "", "dy", 2.0)
    quality = assess_data_quality(store, {"buckets": []}, now=NOW)
    checked = {
        (issue.get("dataset"), issue.get("field"))
        for issue in quality["issues"]
        if issue.get("code") == "missing_required_field"
    }
    assert ("cs_index", "amount") not in checked
    assert ("cs_dividend", "pe1") not in checked
    assert ("treasury", "cn2y") not in checked
    assert ("legulegu_pe", "rolling_pe") not in checked


@pytest.mark.skipif(not R3_DB.exists(), reason="缺少 data/compass.db，跳过 r3 注册表核对")
def test_registry_covers_r3_observation_datasets() -> None:
    from compass.storage.repositories import Store

    store = Store(R3_DB, readonly=True)
    observed = {info.key for info in store.market.list_datasets()}
    assert len(observed) == 29
    assert observed <= set(registry.DATASET_SPECS)
    for key in observed:
        assert registry.DATASET_SPECS[key].storage_kind == "observations"
    # 未出现在 r3 observations 的注册项必须显式声明 allow_missing。
    for key, spec in registry.DATASET_SPECS.items():
        if spec.storage_kind != "observations" or key in observed:
            continue
        assert spec.allow_missing, f"{key} 未入库但未声明 allow_missing"
    assert {"etf_universe_checkpoint", "fund_issuance_daily", "ndx"} <= observed
    assert registry.DATASET_SPECS["nt_holders"].storage_kind == "table"


def test_unregistered_observation_dataset_fails_gate(store) -> None:
    # 契约门禁在测试/CI 检查注册表覆盖；运行时质量评估仍保留未注册项可见，
    # 以免临时派生序列阻断既有决策/CLI 流程。
    with pytest.raises(ValueError, match="未注册"):
        registry.validate_observation_datasets(["sw_monthly", "mystery_dataset"])
    _put(store, "mystery_dataset", "X", "close", 1.0)
    observed = [info.key for info in store.market.list_datasets()]
    with pytest.raises(ValueError, match="未注册"):
        registry.validate_observation_datasets(observed)


def test_quality_and_transaction_keys_have_single_source() -> None:
    from compass.services import snapshot

    assert snapshot.QUALITY_KEYS is contracts.QUALITY_KEYS
    assert snapshot.TRANSACTION_KEYS is contracts.TRANSACTION_KEYS
    web_source = (ROOT / "compass" / "web.py").read_text(encoding="utf-8")
    snapshot_source = (ROOT / "compass" / "services" / "snapshot.py").read_text(encoding="utf-8")
    assert "QUALITY_KEYS = (" not in web_source
    assert "QUALITY_KEYS = (" not in snapshot_source
    assert "TRANSACTION_KEYS = (" not in web_source
    assert "TRANSACTION_KEYS = (" not in snapshot_source
    assert contracts.SNAPSHOT_ROUTE_FILES.get("/api/source-health") == "source-health"


def test_route_table_and_snapshot_file_contract() -> None:
    assert set(contracts.SNAPSHOT_ROUTE_FILES) <= set(contracts.API_ROUTES)
    assert contracts.FLOW_ROUTE == "/api/flows"
    assert contracts.FLOW_ROUTE in contracts.API_ROUTES
    assert contracts.SNAPSHOT_UNAVAILABLE_ROUTES.isdisjoint(contracts.SNAPSHOT_ROUTE_FILES)
    assert set(contracts.API_ROUTES) == (
        set(contracts.SNAPSHOT_ROUTE_FILES)
        | {contracts.FLOW_ROUTE}
        | set(contracts.SNAPSHOT_UNAVAILABLE_ROUTES)
    )
    assert all(callable(builder) for builder in contracts.API_ROUTES.values())
    keys = contracts.snapshot_file_keys()
    assert len(keys) == len(set(keys)) == len(contracts.SNAPSHOT_ROUTE_FILES) + 12

    api_ts = (ROOT / "web" / "src" / "api.ts").read_text(encoding="utf-8")
    block = re.search(
        r"const SNAPSHOT_FILES: Record<string, string> = \{(.*?)\n\}",
        api_ts,
        re.DOTALL,
    )
    assert block is not None
    frontend = dict(re.findall(r"'([^']+)':\s*'([^']+)'", block.group(1)))
    assert frontend == contracts.SNAPSHOT_ROUTE_FILES
    assert contracts.SNAPSHOT_ROUTE_FILES["/api/source-health"] == "source-health"


def test_snapshot_export_matches_route_file_list(seeded_store, tmp_path) -> None:
    from compass.services.snapshot import export_snapshot

    seeded_store.market.log_fetch("margin", "", "ok")
    output = tmp_path / "snapshot"
    result = export_snapshot(output, db_path=seeded_store.path)
    expected = {f"{key}.json" for key in contracts.snapshot_file_keys()}
    actual = {path.name for path in output.glob("*.json")}
    assert actual == expected
    assert result["file_count"] == len(expected)
    # source-health 不再是没有 JSON 的 404 映射。
    health = json.loads((output / "source-health.json").read_text(encoding="utf-8"))
    assert any(item["dataset"] == "margin" for item in health["sources"])
    assert "checked_at" in health
