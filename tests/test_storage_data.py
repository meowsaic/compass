from __future__ import annotations

import sqlite3

import pandas as pd

from compass.registry import COLD_ARCHIVE_SPECS, DATASET_SPECS
from compass.services.data_quality import assess_data_quality
from compass.services.docs import write_dataset_doc


def _tables(path) -> set[str]:
    conn = sqlite3.connect(str(path))
    try:
        return {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    finally:
        conn.close()


def test_schema_v10_tables_and_no_legacy_artifacts(store):
    tables = _tables(store.path)
    assert {"decision_runs", "decision_feedback", "backtest_runs", "portfolio_flows", "portfolio_nav"} <= tables
    assert "artifacts" not in tables and "artifact_runs" not in tables
    verification = store.verify_database(quick=True)
    assert verification["ok"] is True
    assert verification["schema_version"] == 10


def test_migration_from_v9_drops_artifacts_and_keeps_data(tmp_path):
    from compass.storage import db
    from compass.storage.repositories import Store

    path = tmp_path / "v9.db"
    s = Store(path)
    s.init()
    s.market.upsert_series(
        "cs_index", "000300", pd.DataFrame({"date": ["2026-01-05"], "close": [4000.0]}), ["close"], name="沪深300"
    )
    # 模拟 v9：删除新表，恢复旧 artifacts 表，user_version 置 9
    conn = sqlite3.connect(str(path))
    for table in ("decision_runs", "decision_feedback", "backtest_runs", "portfolio_flows", "portfolio_nav"):
        conn.execute(f"DROP TABLE IF EXISTS {table}")
    conn.execute("CREATE TABLE artifacts (name TEXT PRIMARY KEY, schema_version INTEGER NOT NULL, config_version TEXT NOT NULL, data_as_of TEXT, generated_at TEXT NOT NULL, payload TEXT NOT NULL, config_hash TEXT NOT NULL DEFAULT '', engine_version TEXT NOT NULL DEFAULT '')")
    conn.execute("CREATE TABLE artifact_runs (id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL, schema_version INTEGER NOT NULL, config_version TEXT NOT NULL, config_hash TEXT NOT NULL DEFAULT '', engine_version TEXT NOT NULL DEFAULT '', data_as_of TEXT, generated_at TEXT NOT NULL, payload TEXT NOT NULL)")
    conn.execute("DELETE FROM schema_migrations WHERE version >= 10")
    conn.execute("PRAGMA user_version=9")
    conn.commit()
    conn.close()

    backup = db.init_db(path)
    assert backup is not None and backup.exists()
    tables = _tables(path)
    assert "artifacts" not in tables and "artifact_runs" not in tables
    assert {"decision_runs", "decision_feedback", "backtest_runs", "portfolio_flows", "portfolio_nav"} <= tables
    assert Store(path).market.load_series("cs_index", ref="000300").shape[0] == 1
    assert db.database_version(path) == 10


def test_decision_backtest_and_portfolio_stores(store):
    run_id = store.decisions.save_run(
        {"as_of": "2026-11-30", "equity_target": 0.4, "orders": [{"code": "510300"}], "guardrail": {"status": "ok"}},
        as_of="2026-11-30",
        generated_at="2026-11-30 20:00:00",
        status="ready",
        policy_version="7.0.0",
        policy_hash="abc",
        decision_policy_fingerprint="def",
    )
    latest = store.decisions.latest()
    assert latest["id"] == run_id
    assert latest["payload"]["equity_target"] == 0.4
    assert store.decisions.get_run(run_id)["status"] == "ready"
    history = store.decisions.history(5)
    assert history[0]["orders_count"] == 1
    fb = store.decisions.add_feedback(run_id, "510300", "executed", "已下单")
    assert fb["action"] == "executed"
    assert store.decisions.feedback(run_id)[0]["order_id"] == "510300"
    try:
        store.decisions.add_feedback(run_id, "510300", "invalid")
        raise AssertionError("应拒绝非法反馈动作")
    except ValueError:
        pass
    try:
        store.decisions.add_feedback(999, "510300", "skipped")
        raise AssertionError("应拒绝不存在的快照")
    except ValueError:
        pass

    bt_id = store.backtests.save({"generated_at": "2026-11-30 21:00:00", "metrics": {"full": {"cagr": 0.03}}}, policy_hash="abc", data_as_of="2026-11-30")
    assert store.backtests.latest()["id"] == bt_id
    assert store.backtests.latest()["payload"]["metrics"]["full"]["cagr"] == 0.03
    assert store.backtests.history(3)[0]["policy_hash"] == "abc"

    flow = store.portfolio.add_flow("2026-11-01", 1000.0, "月定投")
    assert flow["amount"] == 1000.0
    assert store.portfolio.flows()[0]["note"] == "月定投"
    assert store.portfolio.delete_flow(flow["id"]) is True
    assert store.portfolio.flows() == []


def test_registry_covers_live_database_and_cold_archive(live_store):
    assert "fund_holdings_sample" in COLD_ARCHIVE_SPECS
    for removed in ("cs_index_long", "treasury_long", "erp_history", "etf_real", "sw_weekly", "soybean", "cs_dividend", "fund_holdings_sample"):
        assert removed not in DATASET_SPECS
    live = {item.key for item in live_store.market.list_datasets()}
    # nt_holders 是独立表，不在 observations/datasets 中
    live.discard("nt_holders")
    unknown = live - set(DATASET_SPECS)
    assert not unknown, f"正式库存在未登记数据集：{unknown}"
    verification = live_store.verify_database(quick=True)
    assert verification["ok"] is True
    assert verification["schema_version"] == 10
    for removed in ("cs_index_long", "treasury_long", "etf_real", "fund_holdings_sample"):
        assert live_store.market.load_series(removed).empty


def test_empty_store_quality_and_docs(store, cfg, tmp_path):
    quality = assess_data_quality(store, cfg)
    assert quality["decision_ready"] is False
    assert quality["decision_blocker_count"] > 0
    assert "cs_index" in quality["definitions"]
    assert "cs_index_long" not in quality["definitions"]
    path = write_dataset_doc(store, cfg, tmp_path / "数据集说明.md")
    text = path.read_text(encoding="utf-8")
    assert "## 主库数据集" in text
    assert "fund_holdings_sample" in text and "冷归档" in text
    assert cfg.policy_hash in text
