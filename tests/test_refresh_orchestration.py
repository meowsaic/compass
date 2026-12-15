"""P1 刷新编排一致性：CLI、Web 与 update 共用同一份步骤清单与失败语义。"""
from __future__ import annotations

import json
import time

import pytest
from fastapi.testclient import TestClient

from compass.application import AppContext
from compass.config import load_config, save_config
from compass.paths import CONFIG
from compass.services import refresh as refresh_mod


@pytest.fixture()
def config_path(tmp_path):
    raw = json.loads(CONFIG.read_text(encoding="utf-8"))
    path = tmp_path / "config.json"
    save_config(raw, path)
    return path


@pytest.fixture()
def client(store, config_path):
    context = AppContext(store, load_config(config_path))
    with TestClient(_app(context)) as c:
        yield c


def _app(context: AppContext):
    from compass.web import create_app

    return create_app(context)


def _stub_flows_sources(monkeypatch, *, failed=None, calls=None) -> dict[str, list[dict]]:
    """替换资金面各源，记录调用参数，用于断言 force/顺序/开关。"""
    failed = failed or {}
    calls = calls if calls is not None else {}

    def install(name: str, module, attr: str, default) -> None:
        def fn(*args, **kwargs):
            calls.setdefault(name, []).append(kwargs)
            result = failed.get(name, default)
            if isinstance(result, Exception):
                raise result
            return result

        monkeypatch.setattr(module, attr, fn)

    install("margin", refresh_mod.margin, "fetch_margin", 0)
    install("national_team", refresh_mod.national_team, "refresh", {"counts": {"shares": 1}, "failed": {}})
    install("etf_universe", refresh_mod.etf_universe, "refresh", {"counts": {}, "failed": {}})
    install("fund_position", refresh_mod.fund_position, "refresh", {"counts": {}, "failed": {}})
    install("fund_industry", refresh_mod.fund_industry, "refresh", {"counts": {}, "failed": {}})
    install("sw_benchmark", refresh_mod.sw_benchmark, "refresh", {"counts": {"rows": 1}, "failed": {}})
    return calls


def _stub_core_sources(monkeypatch, calls: list[str] | None = None) -> list[str]:
    """把决策数据各源替换为轻量返回值，避免联网。"""
    seen = calls if calls is not None else []

    def note(name, value=0):
        def fn(*args, **kwargs):
            seen.append(name)
            return value

        return fn

    for name in ("refresh_monthly", "refresh_weekly", "refresh_daily"):
        monkeypatch.setattr(refresh_mod.sw, name, note(f"sw.{name}"))
    monkeypatch.setattr(refresh_mod.csindex, "refresh_history", note("cs_index"))
    monkeypatch.setattr(refresh_mod.csindex, "refresh_dividend", note("cs_dividend"))
    monkeypatch.setattr(refresh_mod, "load_lg_pe", lambda *a, **k: None)
    monkeypatch.setattr(refresh_mod.long_history, "refresh_cs_long", note("cs_index_long"))
    monkeypatch.setattr(refresh_mod.long_history, "refresh_asset", note("long_asset"))
    monkeypatch.setattr(
        refresh_mod.long_history, "refresh_etf_real",
        lambda *a, **k: {"counts": {"rows": 0}, "failed": {}},
    )
    # 综合赔率输入源：离线测试不得真实联网，统一替换为轻量返回。
    monkeypatch.setattr(refresh_mod, "refresh_all_a_valuation", note("lg_valuation"))
    monkeypatch.setattr(refresh_mod.macro_cn, "refresh", note("macro_cn"))
    monkeypatch.setattr(refresh_mod.market_monthly, "refresh", note("market_monthly"))
    monkeypatch.setattr(refresh_mod.bond_index, "refresh", note("bond_index"))
    monkeypatch.setattr(refresh_mod.fund_issuance, "refresh", note("fund_issuance"))
    monkeypatch.setattr(refresh_mod.market_snapshot, "refresh", note("market_snapshot"))
    # 赔率历史回补是一次性动作，测试里视为「已回补且无缺日」，避免真实抓 5000 只股票。
    monkeypatch.setattr(refresh_mod.market_history, "is_backfilled", lambda *a, **k: True)
    monkeypatch.setattr(refresh_mod.market_history, "recent_missing_days", lambda *a, **k: [])
    monkeypatch.setattr(refresh_mod, "refresh_etf_quotes", note("etf_quotes"))
    monkeypatch.setattr(refresh_mod, "refresh_portfolio_quotes", note("portfolio_quotes"))
    monkeypatch.setattr(refresh_mod.treasury, "refresh", note("treasury"))
    return seen


def _wait(client: TestClient, task: dict) -> dict:
    current = task
    for _ in range(200):
        current = client.get(f"/api/tasks/{task['id']}").json()
        if current["status"] in {"completed", "partial", "failed"}:
            break
        time.sleep(0.02)
    return current


def _logged(client: TestClient, run_id: str) -> list[str]:
    rows = client.app.state.context.store.market.fetch_log(200)
    # fetch_log 按 id 倒序返回，恢复成写入顺序再比较步骤顺序。
    return [row["dataset"] for row in reversed(rows) if row["run_id"] == run_id]


def test_flows_step_list_is_shared_and_ordered(store) -> None:
    config = load_config()
    names = [step.name for step in refresh_mod.flows_steps(store, config)]
    assert names == ["margin", "national_team", "etf_universe", "fund_position", "fund_industry", "sw_benchmark"]
    without = [step.name for step in refresh_mod.flows_steps(store, config, include_sw_benchmark=False)]
    assert without == names[:-1]

    # update 的日常刷新复用同一份资金面步骤，只是不包含行业基准权重。
    core = [step.name for step in refresh_mod.core_steps(store, config)]
    assert core[-len(without):] == without
    assert "sw_benchmark" not in core
    assert [name for name in core if name.startswith("cs_index_long/")]


def test_web_flows_refresh_logs_every_step_with_run_id(client, monkeypatch) -> None:
    calls = _stub_flows_sources(monkeypatch)
    current = _wait(client, client.post("/api/tasks/flows", headers={"X-Compass-Request": "1"}).json())
    assert current["status"] == "completed", current
    result = current["result"]
    assert result["status"] == "completed"
    assert result["run_id"]
    assert result["failed"] == {}
    assert result["counts"]["national_team"] == {"shares": 1}
    assert result["counts"]["sw_benchmark"] == {"rows": 1}

    expected = [step.name for step in refresh_mod.flows_steps(client.app.state.context.store, client.app.state.context.config)]
    assert _logged(client, result["run_id"]) == expected
    # Web 默认不带 force、包含行业基准权重；差异由参数表达而不是复制一份循环。
    assert calls["margin"] == [{"force": False}]
    assert calls["sw_benchmark"] == [{"force": False}]
    assert calls["fund_position"] == [{"force": False, "full": False}]


def test_cli_flows_refresh_matches_web_steps(store, config_path, monkeypatch, capsys) -> None:
    from compass.cli import main

    calls = _stub_flows_sources(monkeypatch)
    main(["--db", str(store.path), "--config", str(config_path), "flows", "--refresh", "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert "refresh_failed" not in payload

    run_id = payload["refresh_run_id"]
    rows = [row for row in store.market.fetch_log(200) if row["run_id"] == run_id]
    datasets = [row["dataset"] for row in reversed(rows)]
    assert datasets == [step.name for step in refresh_mod.flows_steps(store, load_config(config_path))]
    assert all(row["status"] == "ok" for row in rows)
    assert calls["sw_benchmark"] == [{"force": False}]


def test_partial_failure_is_isolated_and_logged(store, monkeypatch) -> None:
    config = load_config()
    _stub_flows_sources(
        monkeypatch,
        failed={
            "margin": RuntimeError("network down"),
            "etf_universe": {"counts": {}, "failed": {"prices": "empty"}},
        },
    )
    result = refresh_mod.refresh_flows(store, config, log=lambda message: None)

    assert result.status == "partial"
    assert "network down" in result.failures["margin"]
    assert result.failures["etf_universe.prices"] == "empty"
    # 单源失败不能中断后续步骤。
    assert result.steps["sw_benchmark"] == "ok"

    status = store.market.latest_fetch_status()
    assert status["margin"]["status"] == "failed"
    assert "network down" in status["margin"]["message"]
    assert status["etf_universe"]["status"] == "failed"
    assert "prices" in status["etf_universe"]["message"]
    assert status["fund_position"]["status"] == "ok"
    assert status["sw_benchmark"]["status"] == "ok"


def test_cli_force_and_benchmark_switch_are_explicit_params(store, config_path, monkeypatch, capsys) -> None:
    from compass.cli import main

    calls = _stub_flows_sources(monkeypatch)
    main(
        [
            "--db", str(store.path), "--config", str(config_path),
            "flows", "--refresh", "--force", "--no-sw-benchmark", "--json",
        ]
    )
    json.loads(capsys.readouterr().out)

    assert "sw_benchmark" not in calls
    assert calls["margin"] == [{"force": True}]
    assert calls["national_team"] == [{"force": True}]
    assert calls["etf_universe"] == [{"force": True}]
    assert calls["fund_position"] == [{"force": True, "full": True}]
    assert calls["fund_industry"] == [{"force": True, "full": True}]


def test_cli_backfill_is_separate_step_and_does_not_write_fetch_log(
    store, config_path, monkeypatch, capsys
) -> None:
    from compass.cli import main

    _stub_flows_sources(monkeypatch)
    seen: dict[str, object] = {}

    def fake_backfill(store_, config_, *, periods: int, max_fetch: int):
        seen.update({"periods": periods, "max_fetch": max_fetch})
        return {"counts": {}, "failed": {"000001": "empty"}}

    monkeypatch.setattr(refresh_mod.fund_industry, "backfill", fake_backfill)
    main(["--db", str(store.path), "--config", str(config_path), "flows", "--refresh", "--backfill", "2", "--json"])
    payload = json.loads(capsys.readouterr().out)

    assert seen["periods"] == 2
    assert payload["refresh_failed"]["fund_industry.backfill.000001"] == "empty"
    # 回补不是日常抓取：只记录本轮 6 个刷新步骤，避免污染数据源健康度。
    rows = store.market.fetch_log(200)
    assert [row["dataset"] for row in rows][::-1] == [
        step.name for step in refresh_mod.flows_steps(store, load_config(config_path))
    ]


def test_cli_shares_backfill_runs_without_refresh(store, config_path, monkeypatch, capsys) -> None:
    from compass.cli import main

    calls = _stub_flows_sources(monkeypatch)
    monkeypatch.setattr(
        refresh_mod.national_team,
        "fetch_shares",
        lambda store_, config_, force=False: (12, ["510300"]),
    )
    main(["--db", str(store.path), "--config", str(config_path), "flows", "--backfill-shares", "--json"])
    payload = json.loads(capsys.readouterr().out)

    assert calls == {}
    assert "510300" in payload["refresh_failed"]["national_team.shares_backfill.fetch"]
    assert store.market.fetch_log(200) == []


def test_retry_failed_reruns_only_failed_steps(store, monkeypatch) -> None:
    config = load_config()
    calls = _stub_flows_sources(monkeypatch)
    store.market.log_fetch("margin", "", "failed", "network down")
    store.market.log_fetch("etf_universe", "", "failed", "prices: empty")

    dry = refresh_mod.retry_failed(store, config, dry_run=True, log=lambda message: None)
    assert set(dry["steps"]) == {"margin", "etf_universe"}
    assert dry["entries"] == 2
    assert calls == {}

    result = refresh_mod.retry_failed(store, config, log=lambda message: None)
    assert result["run"]["status"] == "ok"
    assert set(calls) == {"margin", "etf_universe"}
    status = store.market.latest_fetch_status()
    assert status["margin"]["status"] == "ok"
    assert status["etf_universe"]["status"] == "ok"


def test_refresh_all_logs_one_run_id_and_skips_sw_benchmark(store, monkeypatch) -> None:
    config = load_config()
    _stub_core_sources(monkeypatch)
    calls = _stub_flows_sources(monkeypatch)
    result = refresh_mod.refresh_all(store, config, log=lambda message: None)
    assert result.status == "ok"
    assert result.run_id
    assert "sw_benchmark" not in calls

    rows = store.market.fetch_log(500)
    assert rows and {row["run_id"] for row in rows} == {result.run_id}
    datasets = [row["dataset"] for row in rows]
    assert "sw_benchmark" not in datasets
    assert {"sw_monthly", "treasury", "margin", "national_team"} <= set(datasets)
    # 长历史按标的拆成多个步骤，fetch_log 的 dataset 统一为 cs_index_long。
    assert "cs_index_long" in datasets
    assert result.steps["treasury"] == "ok"
