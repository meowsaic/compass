from __future__ import annotations

import json
import subprocess
import sys

import pytest
from fastapi.testclient import TestClient

from compass.application import AppContext
from compass.domain.ledger import PortfolioError
from compass.domain.types import Quote
from compass.services.advisory import cached_advisory_snapshot
from compass.services.decision import cached_decision_snapshot
from compass.services.holdings import build_holdings_view
from compass.web import create_app


def _holdings_snapshot_stub():
    return {
        "as_of": "2026-11-30",
        "generated_at": "2026-11-30 20:00:00",
        "total_assets": 105200.0,
        "cash": 100000.0,
        "core_allocations": {
            "etfs": [{"code": "510300", "target_weight": 0.3, "target_amount": 31560.0, "ref": "cs:000300"}],
            "substitutes": [],
            "defensive_holdings": [],
            "buckets": {},
        },
        "current_equity": 4000.0 / 105200.0,
        "equity_target": 0.3,
        "execution_target": 0.3,
        "guardrail": {"status": "ok"},
        "portfolio": {"status": "ok"},
        "drawdown": 0.0,
        "orders": [],
        "valuation_incomplete": {"any": False},
    }


def test_holdings_classification_and_portfolio_ledger(store, cfg, monkeypatch):
    store.portfolio.set_cash(100000.0)
    store.portfolio.save_quotes(
        [
            Quote(key="sh510300", code="510300", market="sh", name="沪深300ETF华泰柏瑞", price=4.0, updated_at="2026-11-30"),
            Quote(key="sh512890", code="512890", market="sh", name="红利低波ETF华泰柏瑞", price=1.0, updated_at="2026-11-30"),
            Quote(key="sh123456", code="123456", market="sh", name="未登记标的", price=2.0, updated_at="2026-11-30"),
        ]
    )
    store.portfolio.add_transaction(cfg.raw, side="buy", code="510300", shares=1000, price=4.0, fee=0.0, date="2026-11-01")
    store.portfolio.add_transaction(cfg.raw, side="buy", code="512890", shares=1000, price=1.0, fee=0.0, date="2026-11-02")
    store.portfolio.add_transaction(cfg.raw, side="buy", code="123456", shares=100, price=2.0, fee=0.0, date="2026-11-03")
    with pytest.raises(PortfolioError):
        store.portfolio.add_transaction(cfg.raw, side="sell", code="510300", shares=5000, price=4.0, date="2026-11-04")

    monkeypatch.setattr("compass.services.holdings.cached_decision_snapshot", lambda *a, **k: _holdings_snapshot_stub())
    view = build_holdings_view(store, cfg)
    by_code = {item["code"]: item for item in view["holdings"]}
    assert by_code["510300"]["classification"] == "core" and by_code["510300"]["role"] == "core_target"
    assert by_code["512890"]["classification"] == "non_core"
    assert by_code["123456"]["classification"] == "unmapped"
    assert by_code["510300"]["name"] == "沪深300ETF华泰柏瑞"  # 从登记表补全
    assert view["cash"] == 100000.0
    assert view["total_assets"] == pytest.approx(105200.0)
    assert view["equity_weight"] == pytest.approx(4000.0 / 105200.0, rel=1e-4)
    assert by_code["510300"]["deviation_amount"] == pytest.approx(31560.0 - 4000.0, abs=0.01)


def test_live_decision_and_advisory_snapshots(live_store, cfg):
    snapshot = cached_decision_snapshot(live_store, config=cfg.raw)
    assert snapshot["schema"] == "decision_snapshot.v1"
    assert snapshot["as_of"]
    assert 0.0 <= snapshot["equity_target"] <= 0.8 + 1e-9
    assert 0.0 <= snapshot["execution_target"] <= 0.8 + 1e-9
    assert snapshot["decision_policy_fingerprint"] == cfg.fingerprints["decision"]
    guard = snapshot["guardrail"]
    assert guard["status"] in ("ok", "triggered", "unavailable")
    if guard["status"] == "unavailable":
        assert snapshot["drawdown"] is None
    core_codes = {"510300", "563360", "510500", "512100", "513500", "513100", "518880"}
    for order in snapshot["orders"]:
        assert order["code"] in core_codes
    advisory_codes = {"512890", "515100", "512010", "515170", "512880", "512400"}
    assert not advisory_codes & {e["code"] for e in snapshot["core_allocations"]["etfs"]}
    assert isinstance(snapshot["reasons"], list) and snapshot["reasons"]

    advisory = cached_advisory_snapshot(live_store, config=cfg.raw)
    assert advisory["schema"] == "advisory_snapshot.v1"
    assert advisory["scope"]["produces_orders"] is False
    assert advisory["scope"]["affects_core_weight"] is False
    assert advisory["scope"]["enters_core_backtest"] is False
    assert len(advisory["items"]) >= 8
    for item in advisory["items"]:
        assert "target_weight" not in item and "target_amount" not in item and "order_id" not in item
        assert "target_weight" not in (item.get("vehicle") or {})
    assert advisory["summary"]["total"] == len(advisory["items"])


def test_national_team_trend_drops_holiday_bins_and_supports_daily(live_store, cfg):
    from compass.services.flows import national_team_view

    week = national_team_view(live_store, cfg, trend_range="1y", granularity="week")
    assert "2026-02-20" not in week["broad_index_trend"]["dates"]
    assert all(item["date"] != "2026-02-20" for item in week["trend"])
    # 每个保留的周都必须至少有一个宽基有观测，不能再出现全体断线的空周期
    assert week["broad_index_trend"]["dates"]
    for pos in range(len(week["broad_index_trend"]["dates"])):
        assert any((vals[pos] is not None) for vals in week["broad_index_trend"]["shares"].values())
    day = national_team_view(live_store, cfg, trend_range="1y", granularity="day")
    assert len(day["broad_index_trend"]["dates"]) > 200
    assert len(day["trend"]) == len(day["broad_index_trend"]["dates"]) > 200


def test_fund_industry_view_restores_sample_trend_and_crowding(live_store, cfg):
    from compass.services.flows import fund_industry_view

    view = fund_industry_view(live_store, cfg)
    trend = view.get("trend") or []
    assert len(trend) > 3  # 长历史明细已冷归档，但聚合层 sample 口径应补全趋势
    assert any(item.get("scope") == "sample" for item in trend)
    assert view.get("history_scope", {}).get("periods", 0) > 0
    latest_rows = (view.get("latest") or {}).get("rows") or []
    assert latest_rows
    assert {"crowding", "benchmark_pct", "over_pp", "pct_rank", "delta_pp", "value_yi"} <= set(latest_rows[0])


def test_api_live_readonly_endpoints(live_store, cfg):
    context = AppContext.open(initialize=False)
    client = TestClient(create_app(context))
    health = client.get("/api/health")
    assert health.status_code == 200 and health.json()["schema_version"] == 10
    config_resp = client.get("/api/config")
    assert config_resp.status_code == 200
    assert config_resp.json()["policy_hash"] == cfg.policy_hash
    assert "fingerprints" in config_resp.json()
    history = client.get("/api/decision/history?limit=5")
    assert history.status_code == 200 and "snapshots" in history.json()
    sig_history = client.get("/api/decision/signal-history?months=3")
    assert sig_history.status_code == 200
    sig_payload = sig_history.json()
    assert {s["key"] for s in sig_payload["series"]} == {"odds", "erp", "trend", "risk_state", "risk_score"}
    assert len(sig_payload["dates"]) == 3
    assert all(len(s["points"]) == 3 for s in sig_payload["series"])
    bad_months = client.get("/api/decision/signal-history?months=2")
    assert bad_months.status_code == 400
    backtest = client.get("/api/backtest")
    assert backtest.status_code == 200 and "history" in backtest.json()
    summary = client.get("/api/data/summary")
    assert summary.status_code == 200 and "decision_ready" in summary.json()
    data = client.get("/api/data")
    assert data.status_code == 200
    assert "definitions" in data.json() and "cs_index" in data.json()["definitions"]
    assert "artifacts" not in data.json()
    bad = client.get("/api/decision?as_of=not-a-date")
    assert bad.status_code == 400 and bad.json()["error"]["code"] == "invalid_input"


def test_api_writes_security_and_profile_update(tmp_path, tmp_config_dir):
    db_path = tmp_path / "api.db"
    context = AppContext.open(db_path, tmp_config_dir, initialize=True)
    client = TestClient(create_app(context))
    # 缺少本地写校验头
    denied = client.put("/api/config/profile", json={"capital": 12000, "monthly": 600})
    assert denied.status_code == 403
    updated = client.put(
        "/api/config/profile",
        json={"capital": 12000, "monthly": 600},
        headers={"x-compass-request": "1"},
    )
    assert updated.status_code == 200
    assert updated.json()["profile"]["capital"] == 12000.0
    assert json.loads((tmp_config_dir / "profile.json").read_text(encoding="utf-8"))["capital"] == 12000.0
    # 外部资金流记录
    flow = client.post(
        "/api/portfolio/flows",
        json={"date": "2026-11-01", "amount": 500, "note": "定投"},
        headers={"x-compass-request": "1"},
    )
    assert flow.status_code == 200 and flow.json()["flows"][0]["amount"] == 500.0
    listed = client.get("/api/portfolio/flows")
    assert len(listed.json()["flows"]) == 1
    bad_range = client.get("/api/flows?range=bad")
    assert bad_range.status_code == 422
    assert bad_range.json()["error"]["code"] == "validation_error"
    unknown = client.get("/api/nope")
    assert unknown.status_code == 404 and unknown.json()["error"]["code"] == "not_found"


def test_cli_data_status_on_temp_db(tmp_path, cfg):
    db_path = tmp_path / "cli.db"
    result = subprocess.run(
        [sys.executable, "-m", "compass", "--db", str(db_path), "data", "migrate", "--json"],
        cwd=cfg.path.parent,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["schema_version"] == 10 and payload["ok"] is True
