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


def test_config_exposes_decision_policy_fingerprint_and_conflicts(client) -> None:
    from compass.domain.decision import decision_policy_fingerprint, load_decision_policy

    response = client.get("/api/config")
    assert response.status_code == 200
    body = response.json()
    assert body["decision_policy_fingerprint"] == decision_policy_fingerprint(load_decision_policy())
    assert body["decision_policy_error"] is None
    conflicts = body["config_conflicts"]
    assert isinstance(conflicts, list)
    assert body["config_conflicts_blocking"] is False
    assert all(item["severity"] == "warning" for item in conflicts)
    assert any(item["code"] == "equity_cap_mismatch" for item in conflicts)
    assert any(item["code"] == "etf_duplicate_same_bucket" for item in conflicts)


def test_config_endpoint_reports_policy_error_when_policy_load_fails(client, monkeypatch) -> None:
    import compass.domain.decision as decision_module

    def boom(*args, **kwargs):
        raise RuntimeError("decision policy broken")

    monkeypatch.setattr(decision_module, "load_decision_policy", boom)
    response = client.get("/api/config")
    assert response.status_code == 200
    body = response.json()
    assert body["decision_policy_error"] == "decision policy broken"
    assert body["decision_policy_fingerprint"] is None
    assert body["config_conflicts"] == []
    assert body["config_conflicts_blocking"] is False


def test_config_endpoint_reports_blocker_conflict_for_invalid_mapping(store, tmp_path) -> None:
    import json

    from compass.config import load_config, save_config
    from compass.paths import CONFIG

    raw = json.loads(CONFIG.read_text(encoding="utf-8"))
    for ins in raw["instruments"]:
        if ins.get("code") == "513500":
            ins["bucket"] = "defensive"
            ins["ref"] = None
            break
    config_path = tmp_path / "blocker-config.json"
    save_config(raw, config_path)
    context = AppContext(store, load_config(config_path))
    with TestClient(create_app(context)) as c:
        response = c.get("/api/config")
    assert response.status_code == 200
    body = response.json()
    assert body["config_conflicts_blocking"] is True
    assert any(
        item["code"] == "defensive_mapping_conflict" and item["severity"] == "blocker"
        for item in body["config_conflicts"]
    )


def test_unknown_api_returns_json_404_without_hiding_spa(client) -> None:
    """未知 API 不能落到 SPA 的 200 HTML，否则前端会把错误当空数据渲染。"""
    response = client.get("/api/does-not-exist")
    assert response.status_code == 404
    assert response.headers["content-type"].startswith("application/json")
    assert response.json()["error"]["code"] == "not_found"
    assert client.get("/api").status_code == 404
    wrong_method = client.post("/api/health", headers={"X-Compass-Request": "1"})
    assert wrong_method.status_code == 404
    assert wrong_method.headers["content-type"].startswith("application/json")
    write = client.post("/api/does-not-exist", headers={"X-Compass-Request": "1"})
    assert write.status_code == 404
    assert write.headers["content-type"].startswith("application/json")
    # 正常 SPA 路由不受影响，仍返回构建后的入口页。
    spa = client.get("/some/spa/route")
    assert spa.status_code == 200
    assert spa.headers["content-type"].startswith("text/html")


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


def _seed_quality_inputs(store) -> None:
    """按真实“今天”构造完整决策/分析输入，仅留 gold 缺失用于契约测试。"""
    import pandas as pd

    from compass.config import load_config
    from compass.domain.types import Quote

    today = pd.Timestamp.now().normalize()
    yesterday = today - pd.Timedelta(days=1)
    month_end = (today.replace(day=1) - pd.Timedelta(days=1)).normalize()
    months = pd.date_range(end=month_end, periods=48, freq="ME")
    lg = pd.DataFrame({
        "date": months, "broken_net_ratio": 1.0, "dy": 2.0, "pe_ttm_median": 15.0,
    })
    store.market.upsert_series(
        "lg_valuation", "all_a", lg, ["broken_net_ratio", "dy", "pe_ttm_median"]
    )
    store.market.upsert_series(
        "market_monthly", "",
        pd.DataFrame({"date": months, "turnover_mcap": 0.2}), ["turnover_mcap"],
    )
    store.market.upsert_series(
        "fund_issuance", "",
        pd.DataFrame({"date": months, "shares_equity": 100.0}), ["shares_equity"],
    )
    store.market.upsert_series(
        "margin", "",
        pd.DataFrame({
            "date": months, "margin_balance": 15000.0, "avg_guarantee_ratio": 260.0,
        }),
        ["margin_balance", "avg_guarantee_ratio"],
    )
    store.market.upsert_series(
        "cs_index_long", "000300",
        pd.DataFrame({"date": months, "pe": 12.0, "close": 4000.0}), ["pe", "close"],
    )
    y10_dates = months.append(pd.DatetimeIndex([yesterday]))
    store.market.upsert_series(
        "treasury_long", "",
        pd.DataFrame({"date": y10_dates, "cn10y": 2.5}), ["cn10y"],
    )
    daily = pd.bdate_range(end=yesterday, periods=300)
    store.market.upsert_series(
        "cs_index_long", "000985",
        pd.DataFrame({"date": daily, "close": 3800.0}), ["close"],
    )

    cfg = load_config().raw
    cs_refs = sorted({
        str(m.get("ref", "")).split(":", 1)[1]
        for b in cfg.get("buckets", [])
        for m in b.get("members", [])
        if m.get("active", True) and str(m.get("ref", "")).startswith("cs:")
    })
    sw_refs = sorted({
        str(m.get("ref", "")).split(":", 1)[1]
        for b in cfg.get("buckets", [])
        for m in b.get("members", [])
        if m.get("active", True) and str(m.get("ref", "")).startswith("sw:")
    })
    for code in cs_refs:
        store.market.upsert_series(
            "cs_index", code,
            pd.DataFrame({"date": [yesterday], "close": [4000.0], "pe": [12.0]}),
            ["close", "pe"],
        )
    for code in sw_refs:
        store.market.upsert_series(
            "sw_monthly", code,
            pd.DataFrame({
                "date": [yesterday], "close": [100.0], "pe": [10.0],
                "pb": [1.0], "dy": [2.0],
            }),
            ["close", "pe", "pb", "dy"],
        )
    store.market.upsert_series(
        "treasury", "",
        pd.DataFrame({"date": [yesterday], "cn10y": [2.5]}), ["cn10y"],
    )
    store.market.upsert_series(
        "legulegu_pe", "000300",
        pd.DataFrame({"date": [yesterday], "static_pe": [12.0]}), ["static_pe"],
    )
    updated = yesterday.strftime("%Y%m%d150000")
    store.portfolio.save_quotes([
        Quote(
            key=f"sh{code}", code=code, market="sh", name=code,
            price=1.0, updated_at=updated,
        )
        for code in ("510300", "563360", "510500", "512100", "513500", "513100", "518880")
    ])


def _positive_gold_policy() -> dict:
    from compass.domain.decision.policy import load_decision_policy

    policy = load_decision_policy()
    policy["core"]["gold_commodity"]["target_weight"] = 0.05
    return policy


def test_api_data_and_overview_decision_gold_blocker_contract(store, tmp_path, monkeypatch) -> None:
    import json

    from compass.config import load_config, save_config
    from compass.paths import CONFIG
    from compass.services import data_quality

    _seed_quality_inputs(store)
    policy = _positive_gold_policy()
    monkeypatch.setattr(data_quality, "_decision_policy", lambda policy=None: _positive_policy_copy())
    raw = json.loads(CONFIG.read_text(encoding="utf-8"))
    config_path = tmp_path / "config.json"
    save_config(raw, config_path)
    context = AppContext(store, load_config(config_path))
    with TestClient(create_app(context)) as c:
        data = c.get("/api/data").json()
        assert data["analysis_ready"] is True
        assert data["decision_ready"] is False
        assert data["blocking_issue_count"] == 1
        assert data["decision_blocker_count"] == 1
        assert data["decision_issues"]
        reasons = [i for i in data["issues"] if i.get("consumer") == "decision" and i["severity"] == "error"]
        assert len(reasons) == 1
        assert reasons[0]["code"] == "gold_missing"
        assert reasons[0]["dataset"] == "gold"
        assert "gold 缺失，禁止回测/建议" in reasons[0]["message"]
        assert data["decision_ready"] is False

        overview_quality = c.get("/api/overview").json()["quality"]
        assert overview_quality["analysis_ready"] is True
        assert overview_quality["decision_ready"] is False
        assert overview_quality["blocking_issue_count"] == 1
        assert overview_quality["decision_blocker_count"] == 1
        assert any(
            i["code"] == "gold_missing" and i["severity"] == "error"
            for i in overview_quality["issues"]
        )

        # 静态快照与实时 API 的 quality 字段保持同一契约。
        from compass.services.snapshot import QUALITY_KEYS, export_snapshot

        snapshot_dir = tmp_path / "snapshot"
        export_snapshot(snapshot_dir, db_path=store.path, config_path=config_path)
        snap_quality = json.loads((snapshot_dir / "overview.json").read_text(encoding="utf-8"))["quality"]
        for key in (
            "analysis_ready", "decision_ready", "decision_blocker_count",
            "decision_warning_count", "blockers", "warnings", "decision_issues",
        ):
            assert key in QUALITY_KEYS
            assert key in snap_quality
        assert snap_quality["decision_ready"] is False
        assert snap_quality["blocking_issue_count"] == 1
        assert snap_quality["decision_blocker_count"] == 1
        decision_snap = json.loads((snapshot_dir / "decision.json").read_text(encoding="utf-8"))
        assert decision_snap["schema"] == "decision_snapshot.v1"
        assert decision_snap["data_quality"]["decision_ready"] is False
        assert "blockers" in decision_snap["data_quality"]
        assert "skipped" in decision_snap
        advisory_path = snapshot_dir / "advisory.json"
        assert advisory_path.exists()
        advisory_snap = json.loads(advisory_path.read_text(encoding="utf-8"))
        assert advisory_snap["schema"] == "advisory_snapshot.v1"
        assert isinstance(advisory_snap["items"], list)
        assert advisory_snap["items"]
        assert isinstance(advisory_snap["summary"], dict)
        assert advisory_snap["scope"]["produces_orders"] is False
        assert advisory_snap["scope"]["affects_core_weight"] is False
        assert advisory_snap["scope"]["enters_core_backtest"] is False
    assert policy["core"]["gold_commodity"]["target_weight"] == 0.05


def _positive_policy_copy() -> dict:
    return _positive_gold_policy()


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


def _web_context(tmp_path):
    import json

    from compass.config import save_config
    from compass.paths import CONFIG

    raw = json.loads(CONFIG.read_text(encoding="utf-8"))
    config_path = tmp_path / "config.json"
    save_config(raw, config_path)
    return AppContext.open(tmp_path / "web.db", config_path)


def test_web_read_path_never_opens_writable_connections(tmp_path, monkeypatch) -> None:
    """Web 读接口必须只读：后台刷新写连接由 db.transaction 单独建立。"""
    from compass.storage import db as db_module

    context = _web_context(tmp_path)
    assert context.store.readonly is True
    # 默认不自动裁剪，只有显式配置 retention 才启用。
    assert context.store.artifacts.keep_runs is None
    assert context.config.artifact_runs_keep is None

    calls: list[tuple[bool, bool]] = []
    real = db_module.connect

    def spy(path=None, *, readonly=False, immutable=True):
        calls.append((bool(readonly), bool(immutable)))
        return real(path, readonly=readonly, immutable=immutable)

    monkeypatch.setattr(db_module, "connect", spy)
    with TestClient(create_app(context)) as c:
        for endpoint in (
            "/api/overview",
            "/api/industries",
            "/api/portfolio",
            "/api/backtest",
            "/api/decision-snapshots",
            "/api/source-health",
            "/api/data",
        ):
            assert c.get(endpoint).status_code == 200, endpoint
    assert calls, "读接口应至少打开一次连接"
    assert all(readonly for readonly, _ in calls), f"Web 读接口出现可写连接：{calls}"
    assert all(not immutable for _, immutable in calls), f"Web 读接口应使用 WAL 快照：{calls}"


def test_web_writes_work_when_context_store_is_readonly(tmp_path) -> None:
    """读路径只读不等于 Web 只读：写接口仍用独立短生命周期写事务。"""
    context = _web_context(tmp_path)
    headers = {"X-Compass-Request": "1"}
    with TestClient(create_app(context)) as c:
        tx = {"side": "buy", "code": "510300", "shares": 100, "price": 4.0, "fee": 1, "date": "2026-01-02"}
        response = c.post("/api/portfolio/transactions", json=tx, headers=headers)
        assert response.status_code == 200, response.text
        assert c.put("/api/portfolio/cash", json={"amount": 1000}, headers=headers).json()["cash"] == 1000
        profile = c.put("/api/config/profile", json={"capital": 120000, "monthly": 800}, headers=headers)
        assert profile.status_code == 200
        assert profile.json()["profile"]["capital"] == 120000
        assert len(c.get("/api/portfolio").json()["transactions"]) == 1


def test_web_reads_see_committed_snapshot_without_blocking_writer(tmp_path) -> None:
    """只读连接按 WAL 快照读取：写事务未提交时读到旧值，提交后读到新值。"""
    import pandas as pd

    from compass.storage import db as db_module
    from compass.storage.repositories import Store

    path = tmp_path / "concurrent.db"
    writer_store = Store(path)
    writer_store.init()
    writer_store.market.upsert_series(
        "demo", "X", pd.DataFrame({"date": ["2026-01-01"], "close": [1.0]}), ["close"]
    )
    reader = Store(path, readonly=True, concurrent_reads=True)

    conn = db_module.connect(path)
    try:
        conn.execute("BEGIN IMMEDIATE")
        conn.execute(
            "INSERT INTO observations(dataset,ref,date,field,value) VALUES('demo','X','2026-01-02','close',2.0)"
        )
        # 读连接既不能被未提交写事务阻塞，也不能看到未提交数据。
        started = time.perf_counter()
        assert reader.market.latest_date("demo", "X") == "2026-01-01"
        assert time.perf_counter() - started < 2.0
        conn.commit()
    finally:
        conn.close()
    assert reader.market.latest_date("demo", "X") == "2026-01-02"


def _seeded_web_client(store, tmp_path):
    import json

    from compass.config import save_config
    from compass.paths import CONFIG

    _seed_quality_inputs(store)
    raw = json.loads(CONFIG.read_text(encoding="utf-8"))
    config_path = tmp_path / "decision-config.json"
    save_config(raw, config_path)
    # 与真实 Web 一致：读路径使用只读 Store，不持有可写连接。
    context = AppContext.open(store.path, config_path)
    return TestClient(create_app(context)), raw, config_path


def test_decision_endpoint_returns_full_snapshot_and_caches(store, tmp_path, monkeypatch) -> None:
    import compass.services.decision as decision_service

    client, _, _ = _seeded_web_client(store, tmp_path)
    real = decision_service.build_decision_snapshot
    calls = {"n": 0}

    def counting(*args, **kwargs):
        calls["n"] += 1
        return real(*args, **kwargs)

    monkeypatch.setattr(decision_service, "build_decision_snapshot", counting)
    with client as c:
        response = c.get("/api/decision")
        assert response.status_code == 200, response.text
        body = response.json()
        for key in (
            "equity_target", "execution_target", "risk_score", "signal_coverage",
            "confidence", "signals", "guardrail", "portfolio", "drawdown",
            "cash_basis", "core_allocations", "orders", "skipped", "rebalance",
            "initial_buildup", "initial_buildup_cap", "initial_buildup_executed",
            "valuation_incomplete", "data_quality", "config_conflicts",
            "decision_policy_fingerprint", "reasons",
        ):
            assert key in body, key
        signals = body["signals"]
        assert set(signals) >= {"odds", "erp", "trend", "risk_state"}
        odds = signals["odds"]
        assert len(odds["indicators"]) == 6
        assert odds["available_count"] + sum(
            1 for item in odds["indicators"] if item["status"] != "ok"
        ) == 6
        assert body["data_quality"]["analysis_ready"] in (True, False)
        assert body["data_quality"]["decision_ready"] in (True, False)
        assert isinstance(body["data_quality"]["blockers"], list)
        assert isinstance(body["data_quality"]["warnings"], list)
        assert all(item.get("severity") == "error" for item in body["data_quality"]["blockers"])
        assert all("message" in item for item in body["data_quality"]["warnings"])
        assert calls["n"] == 1
        # 同一 data_stamp + policy fingerprint + as_of 命中读时缓存。
        cached = c.get("/api/decision")
        assert cached.status_code == 200
        assert cached.json()["as_of"] == body["as_of"]
        assert calls["n"] == 1
        # 不同 as_of 重新计算，不被默认日期缓存污染。
        historical = c.get("/api/decision?as_of=2025-12-31")
        assert historical.status_code == 200
        assert historical.json()["as_of"] == "2025-12-31"
        assert calls["n"] == 2
        # 任意 policy 查询参数被忽略，仍使用服务端默认策略。
        ignored = c.get("/api/decision?policy=/tmp/not-a-policy.json")
        assert ignored.status_code == 200
        assert calls["n"] == 2


def test_decision_endpoint_rejects_unparseable_as_of(client) -> None:
    response = client.get("/api/decision?as_of=bad-date")
    assert response.status_code == 400
    body = response.json()
    assert body["error"]["code"] == "invalid_input"
    assert "as_of" in body["error"]["message"]


def test_decision_snapshot_cache_invalidates_on_data_config_policy_version(store, monkeypatch) -> None:
    import copy
    import json

    import compass.services.decision as decision_service
    from compass.domain.decision import load_decision_policy
    from compass.paths import CONFIG
    from compass.services import frame_cache

    _seed_quality_inputs(store)
    raw = copy.deepcopy(json.loads(CONFIG.read_text(encoding="utf-8")))
    real = decision_service.build_decision_snapshot
    calls = {"n": 0}

    def counting(*args, **kwargs):
        calls["n"] += 1
        return real(*args, **kwargs)

    monkeypatch.setattr(decision_service, "build_decision_snapshot", counting)

    def strip_timestamps(payload: dict) -> dict:
        result = copy.deepcopy(payload)
        result.pop("generated_at", None)
        result.get("data_quality", {}).pop("checked_at", None)
        return result

    first = decision_service.cached_decision_snapshot(store, config=raw)
    assert calls["n"] == 1
    second = decision_service.cached_decision_snapshot(store, config=raw)
    assert calls["n"] == 1
    assert strip_timestamps(second) == strip_timestamps(first)
    for key in (
        "schema", "as_of", "equity_target", "execution_target", "risk_score",
        "signals", "guardrail", "portfolio", "orders", "skipped", "rebalance",
        "data_quality", "config_conflicts", "decision_policy_fingerprint", "reasons",
    ):
        assert key in first

    # 账本写入改变 data_stamp 后必须重算。
    store.portfolio.set_cash(12345.0)
    decision_service.cached_decision_snapshot(store, config=raw)
    assert calls["n"] == 2

    # 配置指纹变化后必须重算。
    raw_gold = copy.deepcopy(raw)
    for bucket in raw_gold.get("buckets") or []:
        if bucket.get("id") == "gold":
            bucket["base"] = 0.05
    decision_service.cached_decision_snapshot(store, config=raw_gold)
    assert calls["n"] == 3

    # 决策策略指纹变化后必须重算。
    policy = copy.deepcopy(load_decision_policy())
    policy.setdefault("core", {}).setdefault("gold_commodity", {})["target_weight"] = 0.05
    monkeypatch.setattr(
        decision_service, "load_decision_policy", lambda *args, **kwargs: copy.deepcopy(policy)
    )
    decision_service.cached_decision_snapshot(store, config=raw_gold)
    assert calls["n"] == 4

    # 程序版本变化后必须重算。
    monkeypatch.setattr(frame_cache, "__version__", "test-version-bump")
    decision_service.cached_decision_snapshot(store, config=raw_gold)
    assert calls["n"] == 5


def test_cached_decision_snapshot_resolves_default_config(store, monkeypatch) -> None:
    import json
    from types import SimpleNamespace

    import compass.config as config_module
    import compass.services.decision as decision_service
    from compass.paths import CONFIG

    _seed_quality_inputs(store)
    raw_gold_on = json.loads(CONFIG.read_text(encoding="utf-8"))
    for bucket in raw_gold_on.get("buckets") or []:
        if bucket.get("id") == "gold":
            bucket["base"] = 0.05
    raw_gold_off = json.loads(CONFIG.read_text(encoding="utf-8"))
    current = {"raw": raw_gold_on}

    def fake_load_config(*args, **kwargs):
        return SimpleNamespace(raw=current["raw"])

    monkeypatch.setattr(config_module, "load_config", fake_load_config)

    with_gold = decision_service.cached_decision_snapshot(store, config=None)
    assert with_gold["config_loaded"] is True
    # 质量评估必须使用解析后的正式 config：config 黄金桶 > 0 而 gold 缺失 → 阻断 analysis
    assert with_gold["data_quality"]["analysis_ready"] is False
    assert any(
        item.get("code") == "gold_missing_config"
        for item in with_gold["data_quality"]["blocking_issues"]
    )
    assert with_gold["config_conflicts"]
    # 配置指纹参与缓存键：切换到黄金权重为 0 的 config 后不能命中旧缓存。
    current["raw"] = raw_gold_off
    without_gold = decision_service.cached_decision_snapshot(store, config=None)
    assert without_gold["data_quality"]["analysis_ready"] is True
    assert not any(
        item.get("code") == "gold_missing_config"
        for item in without_gold["data_quality"]["blocking_issues"]
    )


def test_export_snapshot_relative_paths_do_not_false_positive_privacy_check(
    store, tmp_path, monkeypatch
) -> None:
    import json

    from compass.config import save_config
    from compass.paths import CONFIG
    from compass.services.snapshot import export_snapshot
    from compass.storage.db import backup

    _seed_quality_inputs(store)
    raw = json.loads(CONFIG.read_text(encoding="utf-8"))
    save_config(raw, tmp_path / "config.json")
    (tmp_path / "data").mkdir()
    backup(store.path, tmp_path / "data" / "compass.db")
    monkeypatch.chdir(tmp_path)
    output = tmp_path / "snapshot"
    result = export_snapshot(output, db_path="data/compass.db", config_path="config.json")
    assert result["file_count"] > 0
    decision_file = output / "decision.json"
    assert decision_file.exists()
    decision_payload = json.loads(decision_file.read_text(encoding="utf-8"))
    assert decision_payload["schema"] == "decision_snapshot.v1"


def test_decision_endpoint_maps_policy_error_to_400(client, monkeypatch) -> None:
    import compass.services.decision as decision_service
    from compass.domain.decision.policy import PolicyError

    def boom(*args, **kwargs):
        raise PolicyError("决策层参数非法")

    monkeypatch.setattr(decision_service, "load_decision_policy", boom)
    response = client.get("/api/decision")
    assert response.status_code == 400
    body = response.json()
    assert body["error"]["code"] == "invalid_input"
    assert "决策层参数非法" in body["error"]["message"]


def test_decision_endpoint_maps_unexpected_errors_to_500(client, monkeypatch) -> None:
    import compass.services.decision as decision_service

    def boom(*args, **kwargs):
        raise RuntimeError("decision exploded")

    monkeypatch.setattr(decision_service, "build_decision_snapshot", boom)
    with TestClient(client.app, raise_server_exceptions=False) as c:
        response = c.get("/api/decision")
    assert response.status_code == 500
    body = response.json()
    assert body["error"]["code"] == "internal_error"
    assert body["error"]["message"]
    assert body["error"]["error_id"]


def test_decision_read_path_never_opens_writable_connections(
    store, tmp_path, monkeypatch
) -> None:
    from compass.storage import db as db_module

    client, _, _ = _seeded_web_client(store, tmp_path)
    calls: list[tuple[bool, bool]] = []
    real = db_module.connect

    def spy(path=None, *, readonly=False, immutable=True):
        calls.append((bool(readonly), bool(immutable)))
        return real(path, readonly=readonly, immutable=immutable)

    monkeypatch.setattr(db_module, "connect", spy)
    with client as c:
        response = c.get("/api/decision")
    assert response.status_code == 200, response.text
    assert calls
    assert all(readonly for readonly, _ in calls), calls
    assert all(not immutable for _, immutable in calls), calls


def test_decision_snapshots_parse_only_latest_run_per_day(store, monkeypatch) -> None:
    """36 份历史只需解析每个自然日最新的一份（12 份），重复请求命中结果缓存。"""
    import compass.storage.repositories as repositories
    from compass.config import load_config
    from compass.services.queries import Queries

    for day in range(12):
        for run in range(3):
            store.artifacts.put(
                "analysis",
                {
                    "generated_at": f"2026-12-{day + 1:02d} 0{run}:00",
                    "erp": 4.0 + day * 0.1 + run * 0.01,
                    "equity_target": 0.5,
                    "buckets": [{"id": "broad", "name": "宽基", "target": 0.3}],
                },
                config_version="1",
                data_as_of="2026-12-12",
            )

    calls = {"n": 0}
    real = repositories._load_payload

    def counting(text: str) -> dict:
        calls["n"] += 1
        return real(text)

    monkeypatch.setattr(repositories, "_load_payload", counting)
    queries = Queries(store, load_config())
    result = queries.decision_snapshots(limit=12)
    assert len(result["snapshots"]) == 12
    assert calls["n"] == 12
    # 同一天三次运行只保留最后一次。
    assert result["latest"]["erp"] == 4.0 + 11 * 0.1 + 2 * 0.01

    queries.decision_snapshots(limit=12)
    assert calls["n"] == 12
