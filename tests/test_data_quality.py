from __future__ import annotations

import pandas as pd
import pytest

from compass.services.data_quality import CATEGORY_ORDER, assess_data_quality
from compass.storage.repositories import Store

NOW = pd.Timestamp("2026-12-09 12:00").to_pydatetime()


def put(store: Store, dataset: str, ref: str, date: str, field: str = "close", value: float = 1.0) -> None:
    store.market.upsert_series(dataset, ref, pd.DataFrame({"date": [date], field: [value]}), [field])


def test_missing_and_stale_core_data_are_located(store: Store) -> None:
    put(store, "treasury", "", "2026-01-01", "cn10y", 2.0)
    quality = assess_data_quality(store, {"buckets": []}, now=NOW)
    assert quality["decision_ready"] is False
    treasury = next(d for d in quality["datasets"] if d["key"] == "treasury")
    assert treasury["status"] == "error"
    assert treasury["issues"][0]["code"] == "stale"
    assert any(i["dataset"] == "cs_index" and i["code"] == "missing_dataset" for i in quality["issues"])


def test_current_core_data_is_ready_and_failed_fetch_is_warning(store: Store) -> None:
    for dataset, field in (("sw_monthly", "close"), ("cs_index", "close"), ("treasury", "cn10y"), ("legulegu_pe", "static_pe")):
        put(store, dataset, "000300" if dataset in ("cs_index", "legulegu_pe") else "", "2026-12-08", field)
    quality = assess_data_quality(store, {"buckets": []}, now=NOW)
    assert quality["decision_ready"] is True, quality["issues"]
    store.market.log_fetch("treasury", "", "failed", "network down")
    quality = assess_data_quality(store, {"buckets": []}, now=NOW)
    assert quality["decision_ready"] is True
    treasury = next(d for d in quality["datasets"] if d["key"] == "treasury")
    assert treasury["status"] == "warning"
    assert treasury["issues"][-1]["code"] == "latest_fetch_failed"


def test_nt_holders_report_period_staleness_is_checked(store: Store) -> None:
    # nt_holders 不在 observations 目录中，质量清单必须单独纳入并检查报告期。
    store.market.upsert_nt_holders(pd.DataFrame([{
        "code": "510300", "period": "2025-12-31", "holder": "中央汇金投资有限责任公司",
        "shares": 1e8, "pct": 50.0, "group": "汇金投资",
    }]))
    quality = assess_data_quality(store, {"buckets": []}, now=NOW)
    holders = next(d for d in quality["datasets"] if d["key"] == "nt_holders")
    assert holders["rows"] == 1
    assert holders["last_date"] == "2025-12-31"
    assert holders["status"] == "warning"
    assert any(i["dataset"] == "nt_holders" and i["code"] == "stale" for i in quality["issues"])
    # 定期报告陈旧是警告，不阻断当前决策。
    assert not any(i["dataset"] == "nt_holders" and i["severity"] == "error" for i in quality["issues"])


def test_empty_nt_holders_is_visible_as_warning(store: Store) -> None:
    quality = assess_data_quality(store, {"buckets": []}, now=NOW)
    holders = next(d for d in quality["datasets"] if d["key"] == "nt_holders")
    assert holders["rows"] == 0
    assert holders["status"] == "warning"
    assert any(i["dataset"] == "nt_holders" and i["code"] == "empty" for i in quality["issues"])


def test_configured_etf_missing_from_nt_shares_is_warning(store: Store) -> None:
    from compass.config import load_config

    config = load_config().raw
    config["flows"]["national_team"]["etfs"] = [
        {"code": "510300", "market": "sh", "name": "a", "group": "g", "kind": "broad"},
        {"code": "999999", "market": "sh", "name": "b", "group": "g", "kind": "broad"},
    ]
    put(store, "nt_shares", "510300", "2026-12-08", "shares", 1e8)
    quality = assess_data_quality(store, config, now=NOW)
    issue = next(i for i in quality["issues"] if i["dataset"] == "nt_shares" and i["code"] == "missing_required_ref")
    assert issue["ref"] == "999999"
    # 资金面数据缺失是警告，不阻断仓位决策。
    assert issue["severity"] == "warning"


def test_unregistered_nt_datasets_configured_are_visible(store: Store) -> None:
    from compass.config import load_config

    config = load_config().raw
    config["flows"]["national_team"]["etfs"] = [
        {"code": "510300", "market": "sh", "name": "a", "group": "g", "kind": "broad"},
    ]
    quality = assess_data_quality(store, config, now=NOW)
    keys = {d["key"] for d in quality["datasets"]}
    assert {"nt_shares", "nt_prices"} <= keys
    assert any(i["dataset"] == "nt_shares" and i["code"] == "missing_dataset" for i in quality["issues"])
    assert any(i["dataset"] == "nt_prices" and i["code"] == "missing_dataset" for i in quality["issues"])


def test_configured_etf_missing_from_nt_prices_is_warning(store: Store) -> None:
    from compass.config import load_config

    config = load_config().raw
    config["flows"]["national_team"]["etfs"] = [
        {"code": "510300", "market": "sh", "name": "a", "group": "g", "kind": "broad"},
        {"code": "999999", "market": "sh", "name": "b", "group": "g", "kind": "broad"},
    ]
    put(store, "nt_prices", "510300", "2026-12-08", "close", 4.0)
    quality = assess_data_quality(store, config, now=NOW)
    issue = next(i for i in quality["issues"] if i["dataset"] == "nt_prices" and i["code"] == "missing_required_ref")
    assert issue["ref"] == "999999"
    assert issue["severity"] == "warning"


def test_missing_core_fields_block_even_when_dates_are_fresh(store: Store) -> None:
    from compass.config import load_config

    config = load_config().raw
    for dataset, ref, field in (
        ("cs_index", "510300", "close"),
        ("treasury", "", "cn10y"),
        ("legulegu_pe", "000300", "static_pe"),
        ("sw_monthly", "801050", "close"),
    ):
        put(store, dataset, ref, "2026-12-08", field)
    quality = assess_data_quality(store, config, now=NOW)
    assert quality["decision_ready"] is False
    codes = {(i["dataset"], i["code"], i.get("field")) for i in quality["issues"]}
    assert ("treasury", "missing_required_field", "cn10y") not in codes  # 已提供
    assert any(i["code"] == "missing_required_field" and i.get("field") == "pe" for i in quality["issues"])
    assert any(i["dataset"] == "sw_monthly" and i.get("field") == "pe" for i in quality["issues"])


def test_field_own_freshness_and_positive_values_are_checked(store: Store) -> None:
    from compass.config import load_config

    config = load_config().raw
    put(store, "cs_index", "000300", "2026-12-08", "close")
    put(store, "cs_index", "000300", "2026-01-01", "pe", 12.0)
    put(store, "treasury", "", "2026-12-08", "cn10y")
    put(store, "legulegu_pe", "000300", "2026-12-08", "static_pe")
    quality = assess_data_quality(store, config, now=NOW)
    assert any(i["code"] == "stale_field" and i.get("field") == "pe" for i in quality["issues"])
    put(store, "cs_index", "000300", "2026-12-08", "pe", -5.0)
    quality = assess_data_quality(store, config, now=NOW)
    assert any(i["code"] == "invalid_field_value" and i.get("field") == "pe" for i in quality["issues"])


def test_required_ref_staleness_is_not_hidden_by_other_refs(store: Store) -> None:
    config = {"buckets": [{"members": [{"ref": "cs:000300", "active": True}, {"ref": "cs:000905", "active": True}]}]}
    put(store, "cs_index", "000300", "2026-12-08")
    put(store, "cs_index", "000905", "2026-01-01")
    put(store, "treasury", "", "2026-12-08", "cn10y")
    put(store, "legulegu_pe", "000300", "2026-12-08", "static_pe")
    put(store, "sw_monthly", "", "2026-12-08")
    quality = assess_data_quality(store, config, now=NOW)
    issue = next(i for i in quality["issues"] if i["code"] == "stale_ref")
    assert issue["ref"] == "000905"
    assert issue["last_date"] == "2026-01-01"


def test_dataset_catalog_includes_unregistered_and_reports_field_coverage(store: Store) -> None:
    for dataset, ref, field, value in (
        ("treasury", "", "cn10y", 2.0),
        ("cs_index", "000300", "close", 1.0),
        ("sw_monthly", "801050", "close", 1.0),
        ("legulegu_pe", "000300", "static_pe", 1.0),
        ("lg_valuation", "all_a", "dy", 2.0),
        ("lg_valuation", "all_a", "pe_ttm_median", 15.0),
    ):
        put(store, dataset, ref, "2026-12-08", field, value)
    quality = assess_data_quality(store, {"buckets": []}, now=NOW)
    datasets = {d["key"]: d for d in quality["datasets"]}
    # gold 未入库也必须出现在目录中并明确标记为空，而不是从列表里消失。
    gold = datasets["gold"]
    assert gold["rows"] == 0
    assert gold["in_database"] is False
    assert gold["freshness_status"] == "empty"
    assert gold["category"] == "赔率与另类资产"
    assert gold["field_coverage"]["missing"] == ["close"]
    # 已入库但缺字段（如 pb_median）也给出字段覆盖，而非留空。
    lg = datasets["lg_valuation"]
    assert lg["in_database"] is True
    assert "pb_median" in lg["field_coverage"]["missing"]
    assert "dy" in lg["field_coverage"]["present"]
    assert lg["field_coverage"]["ratio"] == pytest.approx(0.5)
    # 目录按类别顺序连续分组。
    categories = [d["category"] for d in quality["datasets"]]
    assert categories == sorted(
        categories,
        key=lambda c: CATEGORY_ORDER.index(c) if c in CATEGORY_ORDER else len(CATEGORY_ORDER),
    )


def test_freshness_status_and_decision_impact_are_explicit(store: Store) -> None:
    put(store, "treasury", "", "2026-01-01", "cn10y", 2.0)
    quality = assess_data_quality(store, {"buckets": []}, now=NOW)
    treasury = next(d for d in quality["datasets"] if d["key"] == "treasury")
    assert treasury["status"] == "error"
    assert treasury["freshness_status"] == "stale"
    assert treasury["affects_decision_ready"] is True
    # 非阻断的缺失/警告数据不标记为影响 decision_ready。
    gold = next(d for d in quality["datasets"] if d["key"] == "gold")
    assert gold["affects_decision_ready"] is False
    assert gold["status"] == "warning"
