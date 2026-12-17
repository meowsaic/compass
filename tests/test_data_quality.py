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
    assert quality["analysis_ready"] is False
    assert quality["decision_ready"] is False
    treasury = next(d for d in quality["datasets"] if d["key"] == "treasury")
    assert treasury["status"] == "error"
    assert treasury["issues"][0]["code"] == "stale"
    assert any(i["dataset"] == "cs_index" and i["code"] == "missing_dataset" for i in quality["issues"])


def test_current_core_data_is_ready_and_failed_fetch_is_warning(store: Store) -> None:
    for dataset, field in (("sw_monthly", "close"), ("cs_index", "close"), ("treasury", "cn10y"), ("legulegu_pe", "static_pe")):
        put(store, dataset, "000300" if dataset in ("cs_index", "legulegu_pe") else "", "2026-12-08", field)
    quality = assess_data_quality(store, {"buckets": []}, now=NOW)
    assert quality["analysis_ready"] is True, quality["issues"]
    store.market.log_fetch("treasury", "", "failed", "network down")
    quality = assess_data_quality(store, {"buckets": []}, now=NOW)
    assert quality["analysis_ready"] is True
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
    assert quality["analysis_ready"] is False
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
    # affects_decision_ready 由新决策门禁计算：treasury 陈旧属于 analysis critical error，
    # 但决策 ERP 使用 treasury_long，因此不直接标记 treasury 影响 decision_ready。
    assert treasury["affects_decision_ready"] is False
    # 非阻断的缺失/警告数据不标记为影响 readiness。
    gold = next(d for d in quality["datasets"] if d["key"] == "gold")
    assert gold["affects_decision_ready"] is False
    assert gold["status"] == "warning"


# ---------------------------------------------------------------------------
# 决策输入门禁：与 analysis 旧门禁分离，按决策实际输入给出 blockers/warnings


def _upsert(store: Store, dataset: str, ref: str, frame: pd.DataFrame, fields: list[str]) -> None:
    store.market.upsert_series(dataset, ref, frame, fields)


def _seed_decision_inputs(
    store: Store,
    *,
    include_pb_median: bool = False,
    fund_months: int = 48,
    fund_end: str = "2026-11-30",
    sw_date: str = "2026-12-08",
    y10_end: str = "2026-11-30",
) -> None:
    """构造足以覆盖决策输入与 analysis 旧门禁的最小库。"""
    from compass.domain.types import Quote

    months = pd.date_range(end="2026-11-30", periods=48, freq="ME")
    fields = ["broken_net_ratio", "dy", "pe_ttm_median"] + (["pb_median"] if include_pb_median else [])
    lg = pd.DataFrame({"date": months, **{f: 1.0 for f in fields}})
    _upsert(store, "lg_valuation", "all_a", lg, fields)
    _upsert(
        store, "market_monthly", "",
        pd.DataFrame({"date": months, "turnover_mcap": 0.2}), ["turnover_mcap"],
    )
    fund_dates = pd.date_range(end=fund_end, periods=max(1, fund_months), freq="ME")
    _upsert(
        store, "fund_issuance", "",
        pd.DataFrame({"date": fund_dates, "shares_equity": 100.0}), ["shares_equity"],
    )
    margin = pd.DataFrame({
        "date": months, "margin_balance": 15000.0, "avg_guarantee_ratio": 260.0,
    })
    _upsert(store, "margin", "", margin, ["margin_balance", "avg_guarantee_ratio"])
    y10_dates = pd.date_range(end=y10_end, periods=48, freq="ME")
    _upsert(
        store, "cs_index_long", "000300",
        pd.DataFrame({"date": months, "pe": 12.0, "close": 4000.0}), ["pe", "close"],
    )
    _upsert(
        store, "treasury_long", "",
        pd.DataFrame({"date": y10_dates, "cn10y": 2.5}), ["cn10y"],
    )
    daily = pd.bdate_range(end="2026-12-08", periods=300)
    _upsert(
        store, "cs_index_long", "000985",
        pd.DataFrame({"date": daily, "close": 3800.0}), ["close"],
    )
    # analysis 旧门禁 critical 数据
    _upsert(
        store, "sw_monthly", "",
        pd.DataFrame({"date": [sw_date], "close": [100.0], "pe": [10.0], "pb": [1.0], "dy": [2.0]}),
        ["close", "pe", "pb", "dy"],
    )
    _upsert(
        store, "cs_index", "000300",
        pd.DataFrame({"date": ["2026-12-08"], "close": [4000.0], "pe": [12.0]}),
        ["close", "pe"],
    )
    _upsert(
        store, "treasury", "",
        pd.DataFrame({"date": ["2026-12-08"], "cn10y": [2.5]}), ["cn10y"],
    )
    _upsert(
        store, "legulegu_pe", "000300",
        pd.DataFrame({"date": ["2026-12-08"], "static_pe": [12.0]}), ["static_pe"],
    )
    quotes = [
        Quote(
            key=f"sh{code}", code=code, market="sh", name=code,
            price=1.0, updated_at="20261208150000",
        )
        for code in ("510300", "563360", "510500", "512100", "513500", "513100", "518880")
    ]
    store.portfolio.save_quotes(quotes)


def test_pb_median_missing_is_warning_with_conservative_note(store: Store) -> None:
    _seed_decision_inputs(store)
    quality = assess_data_quality(store, {"buckets": []}, now=NOW)
    assert quality["decision_ready"] is True, quality["blockers"]
    pb_warnings = [w for w in quality["warnings"] if w["input"] == "pb_median"]
    assert pb_warnings
    assert pb_warnings[0]["severity"] == "warning"
    assert "赔率分按 6 项权重保守计算" in pb_warnings[0]["message"]
    assert not any(b["input"] == "pb_median" for b in quality["blockers"])


def test_fund_issuance_short_history_and_future_date_are_warnings(store: Store, tmp_path) -> None:
    _seed_decision_inputs(store, fund_months=12)
    quality = assess_data_quality(store, {"buckets": []}, now=NOW)
    assert any(
        w["input"] == "fund_issuance" and w["code"] == "insufficient_history"
        for w in quality["warnings"]
    )
    assert quality["decision_ready"] is True

    # 未来日期：dataset issue 与决策 warning 都要显式暴露。
    future_store = Store(tmp_path / "future.db")
    future_store.init()
    _seed_decision_inputs(future_store, fund_months=40, fund_end="2026-12-31")
    quality = assess_data_quality(future_store, {"buckets": []}, now=NOW)
    dataset = next(d for d in quality["datasets"] if d["key"] == "fund_issuance")
    assert any(i["code"] == "future_date" and i["severity"] == "warning" for i in dataset["issues"])
    # 顶层 issues 去重后保留 decision 条目并合并 dataset future_date 说明。
    merged = [
        i for i in quality["issues"]
        if i["dataset"] == "fund_issuance" and i["severity"] == "warning"
    ]
    assert any(
        i["consumer"] == "decision"
        and i["code"] == "partial_month"
        and "晚于今天" in i["message"]
        for i in merged
    )
    assert not any(
        i["consumer"] == "dataset" and i["code"] == "future_date"
        for i in quality["issues"]
    )


def test_fund_issuance_daily_fallback_satisfies_history_without_partial_warning(tmp_path) -> None:
    store = Store(tmp_path / "fund_fallback.db")
    store.init()
    _seed_decision_inputs(store, fund_months=12)
    dates = pd.bdate_range("2021-01-04", "2026-12-08")
    daily = pd.DataFrame(
        {
            "date": dates,
            "shares_equity": 2.0,
            "release_date": dates + pd.Timedelta(days=1),
        }
    )
    store.market.upsert_series("fund_issuance_daily", "", daily, ["shares_equity"])
    quality = assess_data_quality(store, {"buckets": []}, now=NOW)
    fund_issues = [
        i for i in quality["issues"]
        if i.get("input") == "fund_issuance" or i.get("dataset") == "fund_issuance"
    ]
    assert not any(i["code"] == "insufficient_history" for i in fund_issues)
    # 日频最新行落在当前未完成月，但聚合层排除该月，不应误报 partial_month。
    assert not any(i["code"] == "partial_month" for i in fund_issues)


def test_gold_missing_is_warning_when_weight_zero_and_blocker_when_positive(store: Store) -> None:
    _seed_decision_inputs(store)
    quality = assess_data_quality(store, {"buckets": []}, now=NOW)
    gold_warnings = [w for w in quality["warnings"] if w["input"] == "gold"]
    assert gold_warnings and gold_warnings[0]["code"] == "gold_missing_weight_zero"
    assert quality["decision_ready"] is True
    assert not any(b["input"] == "gold" for b in quality["blockers"])

    from compass.domain.decision.policy import load_decision_policy

    policy = load_decision_policy()
    policy["core"]["gold_commodity"]["target_weight"] = 0.05
    blocked = assess_data_quality(store, {"buckets": []}, now=NOW, policy=policy)
    assert any(
        b["input"] == "gold" and b["code"] == "gold_missing" and b["severity"] == "error"
        for b in blocked["blockers"]
    )
    assert blocked["decision_ready"] is False
    # 旧前端兼容：decision blocker 写入顶层 issues，blocking_issue_count 统计总阻断数。
    assert blocked["blocking_issue_count"] == 1
    assert blocked["decision_blocker_count"] == 1
    assert any(
        i.get("consumer") == "decision"
        and i["code"] == "gold_missing"
        and i["dataset"] == "gold"
        and i["severity"] == "error"
        for i in blocked["issues"]
    )
    assert blocked["decision_issues"]
    assert blocked["status"] != "error"  # status 保持旧 analysis 语义
    assert blocked["analysis_ready"] is True  # policy-only 阻断不影响 analysis
    gold = next(d for d in blocked["datasets"] if d["key"] == "gold")
    assert gold["affects_decision_ready"] is True

    # config.json gold 桶 base=0.1 只阻断 analysis/旧回测，不把 decision_ready 判 false。
    config_positive = {
        "buckets": [
            {"id": "gold", "base": 0.1, "min": 0.0, "max": 0.1, "members": []},
            {"id": "commodity", "base": 0.2, "min": 0.0, "max": 0.2, "members": []},
        ]
    }
    blocked_config = assess_data_quality(store, config_positive, now=NOW)
    assert blocked_config["analysis_ready"] is False
    assert blocked_config["decision_ready"] is True
    assert not blocked_config["blockers"]
    assert blocked_config["blocking_issue_count"] == 1
    assert any(
        i.get("consumer") == "dataset"
        and i["dataset"] == "gold"
        and i["code"] == "gold_missing_config"
        and i["severity"] == "error"
        for i in blocked_config["issues"]
    )
    assert blocked_config["status"] == "error"

    # 两边都为 0：均不阻断。
    zero_config = {
        "buckets": [
            {"id": "gold", "base": 0.0, "min": 0.0, "max": 0.0, "members": []},
            {"id": "commodity", "base": 0.2, "min": 0.0, "max": 0.2, "members": []},
        ]
    }
    zero_policy = load_decision_policy()
    zero_policy["core"]["gold_commodity"]["target_weight"] = 0.0
    both_zero = assess_data_quality(store, zero_config, now=NOW, policy=zero_policy)
    assert both_zero["analysis_ready"] is True
    assert both_zero["decision_ready"] is True


def test_decision_issues_are_tagged_with_consumer_and_analysis_ignores_them(store: Store) -> None:
    _seed_decision_inputs(store)
    from compass.domain.decision.policy import load_decision_policy

    policy = load_decision_policy()
    policy["core"]["gold_commodity"]["target_weight"] = 0.05
    quality = assess_data_quality(store, {"buckets": []}, now=NOW, policy=policy)
    # 决策阻断进入顶层 issues / blocking_issue_count，但不影响 analysis_ready / run_update。
    assert quality["decision_ready"] is False
    assert quality["analysis_ready"] is True
    assert quality["blocking_issue_count"] == 1
    decision_issues = [i for i in quality["issues"] if i.get("consumer") == "decision"]
    assert decision_issues and all(i["consumer"] == "decision" for i in decision_issues)
    assert quality["decision_issues"] == decision_issues
    assert all(i.get("consumer") == "dataset" for i in quality["issues"] if i not in decision_issues)


def test_analysis_ready_and_decision_ready_are_separated(store: Store, tmp_path) -> None:
    # 决策输入齐全但旧 analysis critical 数据（sw_monthly）陈旧：分析不可用，决策可用。
    _seed_decision_inputs(store, sw_date="2026-01-01")
    quality = assess_data_quality(store, {"buckets": []}, now=NOW)
    assert quality["analysis_ready"] is False
    assert any(i["dataset"] == "sw_monthly" and i["code"] == "stale" for i in quality["issues"])
    assert quality["decision_ready"] is True, quality["blockers"]

    # 旧 analysis critical 数据齐全但决策输入 10Y 国债陈旧：分析可重算，决策不可用。
    stale_y10 = Store(tmp_path / "stale-y10.db")
    stale_y10.init()
    _seed_decision_inputs(stale_y10, y10_end="2025-12-31")
    quality = assess_data_quality(stale_y10, {"buckets": []}, now=NOW)
    assert quality["analysis_ready"] is True
    assert quality["decision_ready"] is False
    assert any(b["input"] == "erp.y10" and b["code"] == "erp_y10_stale" for b in quality["blockers"])
    # dataset stale/stale_field 与 decision stale 去重后保留 decision 条目。
    y10_issues = [i for i in quality["issues"] if i.get("dataset") == "treasury_long"]
    assert any(i.get("consumer") == "decision" and i["code"] == "erp_y10_stale" for i in y10_issues)
    assert not any(
        i.get("consumer") == "dataset" and i["code"] in ("stale", "stale_field")
        for i in y10_issues
    )


def test_dedup_field_match_requires_same_ref(tmp_path) -> None:
    store = Store(tmp_path / "dedup-ref.db")
    store.init()
    frame = pd.DataFrame({"date": ["2025-01-01"], "close": [100.0], "pe": [10.0]})
    store.market.upsert_series("cs_index_long", "000300", frame, ["close", "pe"])
    store.market.upsert_series("cs_index_long", "000985", frame, ["close", "pe"])
    quality = assess_data_quality(store, {"buckets": []}, now=NOW)
    cl = [i for i in quality["issues"] if i.get("dataset") == "cs_index_long"]
    # 000985 的 dataset stale_field(close) 与 decision stale 同 ref -> 合并为 decision；
    # 000300 的同类 dataset field 问题 ref 不同，必须保留，不能误合并。
    assert any(
        i.get("consumer") == "decision" and i.get("ref") == "000985"
        for i in cl
    )
    assert any(
        i.get("consumer") == "dataset"
        and i.get("ref") == "000300"
        and i.get("field") == "close"
        for i in cl
    )
    assert not any(
        i.get("consumer") == "dataset"
        and i.get("ref") == "000985"
        and i.get("field") == "close"
        for i in cl
    )


def test_duplicate_dataset_and_decision_issue_is_deduped(store: Store) -> None:
    _seed_decision_inputs(store)
    quality = assess_data_quality(store, {"buckets": []}, now=NOW)
    pb_issues = [
        i for i in quality["issues"]
        if i.get("dataset") == "lg_valuation"
        and (i.get("field") == "pb_median" or i.get("input") == "pb_median")
    ]
    assert len(pb_issues) == 1
    assert pb_issues[0]["consumer"] == "decision"
    assert "赔率分按 6 项权重保守计算" in pb_issues[0]["message"]
    # 去重后 issue_count 不再把同一问题计两次。
    assert quality["issue_count"] == len(quality["issues"])
    assert quality["status"] != "error"


def test_future_date_issue_is_listed_separately(store: Store) -> None:
    put(store, "fund_issuance", "", "2026-12-31", "shares_equity", 100.0)
    quality = assess_data_quality(store, {"buckets": []}, now=NOW)
    future = [i for i in quality["issues"] if i["dataset"] == "fund_issuance" and i["code"] == "future_date"]
    assert future
    assert future[0]["severity"] == "warning"
    dataset = next(d for d in quality["datasets"] if d["key"] == "fund_issuance")
    assert any(i["code"] == "future_date" for i in dataset["issues"])


def test_sw_monthly_audit_covers_all_31_industries(store: Store) -> None:
    from compass.services.data_quality import SW_MONTHLY_INDUSTRIES

    for code in SW_MONTHLY_INDUSTRIES[:-1]:
        put(store, "sw_monthly", code, "2026-11-30", "close", 100.0)
        for field in ("pe", "pb", "dy"):
            put(store, "sw_monthly", code, "2026-11-30", field, 1.0)
    quality = assess_data_quality(store, {"buckets": []}, now=NOW)
    issue = next(i for i in quality["issues"] if i["code"] == "sw_monthly_missing_industries")
    assert SW_MONTHLY_INDUSTRIES[-1] in issue["message"]


def test_imp_proxy_series_warns_without_blocking_decision(store: Store) -> None:
    from compass.storage import db

    _seed_decision_inputs(store)
    put(store, "sw_monthly", "801950", "2026-12-08", "close", 100.0)
    for field, value in (("pe", 80.0), ("pb", 5.0), ("dy", 0.4)):
        put(store, "sw_monthly", "801950", "2026-12-08", field, value)
    with db.transaction(store.path) as conn:
        conn.execute(
            "UPDATE series_meta SET name='Imp_国防军工' "
            "WHERE dataset='sw_monthly' AND ref='801950' AND field='dy'"
        )
    quality = assess_data_quality(store, {"buckets": []}, now=NOW)
    assert quality["decision_ready"] is True, quality["blockers"]
    assert quality["analysis_ready"] is True
    imp = [i for i in quality["issues"] if i["code"] == "sw_monthly_imp_proxy_series"]
    assert imp
    assert imp[0]["severity"] == "warning"
    assert imp[0]["ref"] == "801950"
    assert not any(b["code"] == "sw_monthly_imp_proxy_series" for b in quality["blockers"])


def test_sw_monthly_audit_checks_month_continuity_and_fields(store: Store) -> None:
    from compass.services.data_quality import SW_MONTHLY_INDUSTRIES

    for code in SW_MONTHLY_INDUSTRIES:
        for date in ("2026-10-30", "2026-12-31"):
            put(store, "sw_monthly", code, date, "close", 100.0)
            put(store, "sw_monthly", code, date, "pe", 1.0)
            put(store, "sw_monthly", code, date, "pb", 1.0)
            if not (code == "801050" and date == "2026-10-30"):
                put(store, "sw_monthly", code, date, "dy", 1.0)
    quality = assess_data_quality(store, {"buckets": []}, now=NOW)
    codes = {i["code"] for i in quality["issues"] if i["dataset"] == "sw_monthly"}
    assert "sw_monthly_missing_month" in codes
    assert "sw_monthly_missing_field" in codes
    field_issue = next(
        i for i in quality["issues"]
        if i["dataset"] == "sw_monthly" and i["code"] == "sw_monthly_missing_field"
    )
    assert field_issue["field"] == "dy"
    assert field_issue["severity"] == "error"


def test_input_metrics_excludes_future_available_after_shared_pit_refactor() -> None:
    from compass.services.data_quality import _input_metrics

    frame = pd.DataFrame(
        {
            "date": pd.to_datetime(["2026-11-30", "2026-12-05"]),
            "value": [1.0, 2.0],
            "available_date": pd.to_datetime(["2026-12-01", "2026-12-20"]),
        }
    )
    metrics = _input_metrics(frame, NOW)
    assert metrics["rows"] == 1
    assert metrics["months"] == 1
    assert metrics["latest_value"] == pytest.approx(1.0)
    assert metrics["latest_date"] == pd.Timestamp("2026-11-30")
    assert metrics["latest_available"] == pd.Timestamp("2026-12-01")
    assert metrics["age_days"] == 8
