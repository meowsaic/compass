from __future__ import annotations

import time

import pytest
from fastapi.testclient import TestClient

from compass.application import AppContext
from compass.web import create_app


@pytest.fixture()
def client(store, tmp_path):
    import json

    from compass.config import load_config, save_config
    from compass.paths import CONFIG

    raw = json.loads(CONFIG.read_text(encoding="utf-8"))
    config_path = tmp_path / "config.json"
    save_config(raw, config_path)
    context = AppContext(store, load_config(config_path))
    with TestClient(create_app(context)) as c:
        yield c


def test_health_and_empty_read_models(client) -> None:
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json()["ok"] is True
    assert client.get("/api/overview").status_code == 200
    assert client.get("/api/flows").status_code == 200
    status = client.get("/api/industry-position")
    assert status.status_code == 200
    body = status.json()
    assert body["note"] and body["trend"] == []
    assert client.get("/api/backtest").status_code == 200
    assert client.get("/api/data").status_code == 200


def test_write_requires_custom_header_and_same_origin(client) -> None:
    payload = {"capital": 100000, "monthly": 500}
    assert client.put("/api/config/profile", json=payload).status_code == 403
    response = client.put(
        "/api/config/profile",
        json=payload,
        headers={"X-Compass-Request": "1", "Origin": "http://evil.example"},
    )
    assert response.status_code == 403
    response = client.put("/api/config/profile", json=payload, headers={"X-Compass-Request": "1"})
    assert response.status_code == 200


def test_portfolio_write_roundtrip_and_validation(client) -> None:
    headers = {"X-Compass-Request": "1"}
    tx = {
        "side": "buy", "code": "510300", "shares": 100, "price": 4.0,
        "fee": 1, "date": "2026-01-02",
    }
    response = client.post("/api/portfolio/transactions", json=tx, headers=headers)
    assert response.status_code == 200, response.text
    tx_id = response.json()["transaction"]["id"]
    sell = {**tx, "side": "sell", "shares": 101, "date": "2026-01-03"}
    assert client.post("/api/portfolio/transactions", json=sell, headers=headers).status_code == 400
    cash = client.put("/api/portfolio/cash", json={"amount": 1000}, headers=headers)
    assert cash.status_code == 200
    assert cash.json()["cash"] == 1000
    removed = client.delete(f"/api/portfolio/transactions/{tx_id}", headers=headers)
    assert removed.status_code == 200
    assert client.get("/api/portfolio").json()["transactions"] == []


def test_invalid_range_is_structured_422(client) -> None:
    response = client.get("/api/flows?range=100y")
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "validation_error"


def test_overview_reports_failed_analysis_task(client) -> None:
    """分析任务失败后，页面必须能看到“仍是上一轮结论”，而不是静默展示旧产物。"""
    manager = client.app.state.tasks
    assert client.get("/api/overview").json()["analysis_status"]["task"] is None

    def job(log):
        raise RuntimeError("数据质量阻断，分析未更新")

    task = manager.submit("recalculate", job)
    current = manager.get(task["id"])
    for _ in range(100):
        current = manager.get(task["id"])
        if current["status"] in {"completed", "partial", "failed"}:
            break
        time.sleep(0.02)
    assert current["status"] == "failed"

    status = client.get("/api/overview").json()["analysis_status"]
    assert status["task"]["kind"] == "recalculate"
    assert status["task"]["status"] == "failed"
    assert "数据质量阻断" in status["task"]["error"]["message"]
    assert status["artifact_generated_at"] is None


def test_partial_refresh_is_not_reported_as_full_success(client) -> None:
    manager = client.app.state.tasks

    def job(log):
        return {"status": "partial", "sources": {"margin": "failed: network"}}

    task = manager.submit("update", job)
    for _ in range(50):
        current = manager.get(task["id"])
        if current["status"] in {"completed", "partial", "failed"}:
            break
        time.sleep(0.02)
    assert current["status"] == "partial"
    assert "失败" in current["message"]
    assert current["result"]["sources"]["margin"].startswith("failed")


def test_flows_task_reports_partial_from_real_job(client, monkeypatch) -> None:
    """完整链路：/api/tasks/flows → 真实 job → 数据源部分失败 → partial。"""
    from compass.sources import etf_universe, fund_industry, fund_position, margin, national_team

    monkeypatch.setattr(margin, "fetch_margin", lambda *args, **kwargs: 0)
    monkeypatch.setattr(
        national_team,
        "refresh",
        lambda *args, **kwargs: {"counts": {"shares": 0}, "failed": {"shares": ["sh@2026-01-02"]}},
    )
    monkeypatch.setattr(etf_universe, "refresh", lambda *a, **k: {"counts": {}, "failed": {}})
    monkeypatch.setattr(fund_position, "refresh", lambda *a, **k: {"counts": {}, "failed": {}})
    monkeypatch.setattr(fund_industry, "refresh", lambda *a, **k: {"counts": {}, "failed": {}})
    response = client.post("/api/tasks/flows", headers={"X-Compass-Request": "1"})
    assert response.status_code == 200
    task_id = response.json()["id"]
    current = response.json()
    for _ in range(100):
        current = client.get(f"/api/tasks/{task_id}").json()
        if current["status"] in {"completed", "partial", "failed"}:
            break
        time.sleep(0.02)
    assert current["status"] == "partial", current
    # 失败键统一为“步骤名.子源”，值统一为字符串，CLI 与 Web 一致。
    assert "sh@2026-01-02" in current["result"]["failed"]["national_team.shares"]


def test_flows_task_isolates_margin_failure(client, monkeypatch) -> None:
    """两融失败不能中断国家队刷新，整体仍应返回 partial 并保留失败源。"""
    from compass.sources import etf_universe, fund_industry, fund_position, margin, national_team

    called = {"refresh": False}

    def broken_margin(*args, **kwargs):
        raise RuntimeError("network down")

    def refresh(*args, **kwargs):
        called["refresh"] = True
        return {"counts": {"shares": 10}, "failed": {}}

    monkeypatch.setattr(margin, "fetch_margin", broken_margin)
    monkeypatch.setattr(national_team, "refresh", refresh)
    # 全市场聚合会联网抓取交易所目录与跟踪标的，单元测试必须隔离。
    monkeypatch.setattr(etf_universe, "refresh", lambda *a, **k: {"counts": {}, "failed": {}})
    monkeypatch.setattr(fund_position, "refresh", lambda *a, **k: {"counts": {}, "failed": {}})
    monkeypatch.setattr(fund_industry, "refresh", lambda *a, **k: {"counts": {}, "failed": {}})
    response = client.post("/api/tasks/flows", headers={"X-Compass-Request": "1"})
    task_id = response.json()["id"]
    current = response.json()
    for _ in range(100):
        current = client.get(f"/api/tasks/{task_id}").json()
        if current["status"] in {"completed", "partial", "failed"}:
            break
        time.sleep(0.02)
    assert current["status"] == "partial", current
    assert called["refresh"] is True
    assert "margin" in current["result"]["failed"]


def test_flows_task_writes_fetch_log(client, monkeypatch) -> None:
    """Web 刷新与 CLI 一样逐源写 fetch_log，否则 source_health 看不到真实状态。"""
    from compass.sources import etf_universe, fund_industry, fund_position, margin, national_team, sw_benchmark

    def broken_margin(*args, **kwargs):
        raise RuntimeError("network down")

    monkeypatch.setattr(margin, "fetch_margin", broken_margin)
    monkeypatch.setattr(national_team, "refresh", lambda *a, **k: {"counts": {}, "failed": {}})
    monkeypatch.setattr(etf_universe, "refresh", lambda *a, **k: {"counts": {}, "failed": {"prices": "empty"}})
    monkeypatch.setattr(fund_position, "refresh", lambda *a, **k: {"counts": {}, "failed": {}})
    monkeypatch.setattr(fund_industry, "refresh", lambda *a, **k: {"counts": {}, "failed": {}})
    monkeypatch.setattr(sw_benchmark, "refresh", lambda *a, **k: {"counts": {}, "failed": {}})

    response = client.post("/api/tasks/flows", headers={"X-Compass-Request": "1"})
    task_id = response.json()["id"]
    current = response.json()
    for _ in range(100):
        current = client.get(f"/api/tasks/{task_id}").json()
        if current["status"] in {"completed", "partial", "failed"}:
            break
        time.sleep(0.02)
    assert current["status"] == "partial", current

    status = client.app.state.context.store.market.latest_fetch_status()
    assert status["margin"]["status"] == "failed"
    assert "network down" in status["margin"]["message"]
    assert status["national_team"]["status"] == "ok"
    assert status["etf_universe"]["status"] == "failed"
    assert "prices" in status["etf_universe"]["message"]
    assert status["fund_position"]["status"] == "ok"
    assert status["fund_industry"]["status"] == "ok"
    assert status["sw_benchmark"]["status"] == "ok"


def test_background_task_serialization(client, monkeypatch) -> None:
    headers = {"X-Compass-Request": "1"}

    def slow(*args, **kwargs):
        time.sleep(0.2)
        return {}

    monkeypatch.setattr("compass.services.update.run_update", slow)
    first = client.post("/api/tasks/recalculate", headers=headers)
    second = client.post("/api/tasks/recalculate", headers=headers)
    assert first.status_code == 200
    assert second.status_code == 409
    task_id = first.json()["id"]
    for _ in range(50):
        task = client.get(f"/api/tasks/{task_id}").json()
        if task["status"] in {"completed", "failed"}:
            break
        time.sleep(0.02)
    assert task["status"] == "completed", task
    assert client.get("/api/tasks").json()["tasks"][0]["id"] == task_id
