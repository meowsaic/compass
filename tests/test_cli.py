from __future__ import annotations

import pytest

from compass.cli import build_parser


def test_no_args_defaults_to_web(monkeypatch) -> None:
    import compass.cli as cli

    parser = build_parser()
    args = parser.parse_args([])
    assert args.cmd is None
    called = []
    monkeypatch.setattr(cli, "cmd_web", lambda a: called.append(a))
    cli.main([])
    assert called and called[0].host == "127.0.0.1"


def test_parser_has_core_commands() -> None:
    parser = build_parser()
    actions = [a for a in parser._actions if a.dest == "cmd"]
    commands = set(actions[0].choices) if actions else set()
    assert {"web", "update", "all", "check", "backtest", "portfolio", "data", "validation", "docs"} <= commands


def test_baseline_compare_requires_explicit_existing_baseline(tmp_path, capsys) -> None:
    """不再默认读取 gitignored 的 .trae/；缺参数或缺文件都要给出可读错误。"""
    from compass.cli import build_parser, main

    args = build_parser().parse_args(["baseline-compare", "--old", "baseline.json"])
    assert args.out == "报告/基线对照"

    with pytest.raises(SystemExit) as required:
        main(["baseline-compare"])
    assert required.value.code == 2

    db = tmp_path / "baseline-compare.db"
    with pytest.raises(SystemExit) as missing:
        main(["--db", str(db), "baseline-compare", "--old", str(tmp_path / "absent.json")])
    assert missing.value.code == 1
    assert "找不到冻结基线文件" in capsys.readouterr().err
    # 校验发生在建库之前，不能因为参数错误顺手创建空库。
    assert not db.exists()


def test_backtest_command_calls_publish_backtest_once(monkeypatch, tmp_path) -> None:
    """CLI 只做接线：调用 services 一次，并把 payload 的 end/choice 原样透传。"""
    import compass.services.backtest as backtest_service
    from compass.cli import build_parser, cmd_backtest

    calls = []

    def fake_publish(store, config):
        calls.append((store, config))
        return {"end": "2026-01-31", "choice": "简版-季度"}

    monkeypatch.setattr(backtest_service, "publish_backtest", fake_publish)

    args = build_parser().parse_args(["--db", str(tmp_path / "cli-backtest.db"), "backtest"])
    payload = cmd_backtest(args)

    assert len(calls) == 1
    assert payload["end"] == "2026-01-31"
    assert payload["choice"] == "简版-季度"


@pytest.mark.integration
def test_flows_human_output_handles_stale_aggregate(store, tmp_path, capsys) -> None:
    import json

    import pandas as pd

    from compass.cli import main
    from compass.config import save_config
    from compass.paths import CONFIG

    raw = json.loads(CONFIG.read_text(encoding="utf-8"))
    save_config(raw, tmp_path / "config.json")
    broad = [i["code"] for i in raw["flows"]["national_team"]["etfs"] if i.get("kind") == "broad"][:2]
    for code, dates in ((broad[0], ["2026-11-25", "2026-11-26", "2026-11-27"]), (broad[1], ["2026-01-05", "2026-01-06"])):
        store.market.upsert_series("nt_shares", code, pd.DataFrame({"date": dates, "shares": [1.0e8] * len(dates)}), ["shares"])
        store.market.upsert_series("nt_prices", code, pd.DataFrame({"date": dates, "close": [4.0] * len(dates)}), ["close"])

    main(["--db", str(store.path), "--config", str(tmp_path / "config.json"), "flows"])
    out = capsys.readouterr().out
    assert "宽基合计 缺失" in out
    assert "份额陈旧" in out
    assert "宽基合计 0 亿份" not in out


@pytest.mark.integration
def test_flows_json_is_pure_json(seeded_store, capsys) -> None:
    import json

    from compass.cli import main

    main(["--db", str(seeded_store.path), "flows", "--json"])
    output = capsys.readouterr().out
    payload = json.loads(output)
    assert "margin" in payload and "national_team" in payload


def test_data_verify_missing_db_does_not_create(tmp_path, capsys) -> None:
    import json

    from compass.cli import main

    missing = tmp_path / "none.db"
    with pytest.raises(SystemExit) as info:
        main(["--db", str(missing), "data", "verify", "--json"])
    assert info.value.code == 1
    assert not missing.exists()
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is False
    assert payload["checks"]["database_exists"] is False


def test_readonly_commands_never_create_or_migrate(tmp_path) -> None:
    from compass.cli import main
    from compass.storage import db
    from compass.storage.repositories import Store

    missing = tmp_path / "absent.db"
    with pytest.raises(SystemExit, match="不存在"):
        main(["--db", str(missing), "check"])
    assert not missing.exists()

    old = tmp_path / "old.db"
    Store(old).init()
    with db.transaction(old) as conn:
        conn.execute("PRAGMA user_version=4")
    with pytest.raises(SystemExit, match="data migrate"):
        main(["--db", str(old), "check"])
    with pytest.raises(SystemExit, match="data migrate"):
        main(["--db", str(old), "data", "status"])


def test_data_migrate_reports_actual_backup(tmp_path, capsys) -> None:
    from compass.cli import main
    from compass.storage import db
    from compass.storage.repositories import Store

    path = tmp_path / "v4.db"
    Store(path).init()
    with db.transaction(path) as conn:
        conn.execute("PRAGMA user_version=4")
    main(["--db", str(path), "data", "migrate"])
    out = capsys.readouterr().out
    # 迁移必须由 init_db 一次完成并如实报告备份，不能被预初始化静默吞掉。
    assert "迁移前备份" in out
    assert "无需迁移" not in out
    assert list(tmp_path.glob("*.bak.db"))


def test_data_migrate_repair_schema_recovers_missing_table(tmp_path, capsys) -> None:
    import sqlite3

    from compass.cli import main
    from compass.storage import db
    from compass.storage.repositories import Store

    path = tmp_path / "drift.db"
    Store(path).init()
    with db.transaction(path) as conn:
        conn.execute("DROP TABLE etf_catalog")
    # 默认仍阻断，且不修改数据库。
    with pytest.raises(SystemExit) as info:
        main(["--db", str(path), "data", "migrate"])
    assert info.value.code == 1
    assert "etf_catalog" in capsys.readouterr().err
    main(["--db", str(path), "data", "migrate", "--repair-schema"])
    assert "迁移前备份" in capsys.readouterr().out
    conn = sqlite3.connect(str(path))
    try:
        tables = {str(r[0]) for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    finally:
        conn.close()
    assert "etf_catalog" in tables


def test_data_prune_runs_keeps_latest_artifact(tmp_path, capsys) -> None:
    import json

    from compass.cli import main
    from compass.storage.repositories import Store

    path = tmp_path / "prune.db"
    store = Store(path)
    store.init()
    for i in range(5):
        store.artifacts.put("analysis", {"n": i}, config_version="1", data_as_of=None)

    main(["--db", str(path), "data", "prune-runs", "--keep", "2", "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert payload["keep"] == 2
    assert payload["deleted"] == 3
    assert payload["names"]["analysis"] == {"before": 5, "after": 2, "deleted": 3}
    assert store.artifacts.get("analysis")["n"] == 4
    assert len(store.artifacts.history("analysis", 10)) == 2


def test_data_prune_runs_requires_keep_without_config(tmp_path, capsys) -> None:
    """没有 --keep 且配置未设置保留数时必须报错，不能静默清空历史。"""
    import json

    from compass.cli import main
    from compass.config import save_config
    from compass.paths import CONFIG
    from compass.storage.repositories import Store

    path = tmp_path / "prune-required.db"
    store = Store(path)
    store.init()
    for i in range(3):
        store.artifacts.put("analysis", {"n": i}, config_version="1", data_as_of=None)
    raw = json.loads(CONFIG.read_text(encoding="utf-8"))
    raw.pop("retention", None)
    config_path = tmp_path / "config.json"
    save_config(raw, config_path)

    with pytest.raises(SystemExit) as info:
        main(["--db", str(path), "--config", str(config_path), "data", "prune-runs"])
    assert info.value.code == 1
    assert "--keep" in capsys.readouterr().err
    assert len(store.artifacts.history("analysis", 10)) == 3


def test_data_prune_runs_dry_run_never_writes(tmp_path, capsys) -> None:
    import json

    from compass.cli import main
    from compass.storage.repositories import Store

    path = tmp_path / "prune-dry.db"
    store = Store(path)
    store.init()
    for i in range(5):
        store.artifacts.put("analysis", {"n": i}, config_version="1", data_as_of=None)

    main(["--db", str(path), "data", "prune-runs", "--keep", "2", "--dry-run", "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert payload["dry_run"] is True
    assert payload["deleted"] == 3
    assert len(store.artifacts.history("analysis", 10)) == 5
    assert store.artifacts.get("analysis")["n"] == 4


def test_data_prune_fetch_log_dry_run_and_json(tmp_path, capsys) -> None:
    import json

    from compass.cli import main
    from compass.storage.repositories import Store

    path = tmp_path / "prune-fetch-log.db"
    store = Store(path)
    store.init()
    for i in range(4):
        store.market.log_fetch("fund_positions", "000001", "ok", f"row-{i}")

    main(["--db", str(path), "data", "prune-fetch-log", "--keep", "2", "--dry-run", "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert payload["keep"] == 2
    assert payload["dry_run"] is True
    assert payload["deleted"] == 2
    assert payload["datasets"]["fund_positions"] == {"before": 4, "after": 2, "deleted": 2}
    assert len(store.market.fetch_log(10)) == 4

    main(["--db", str(path), "data", "prune-fetch-log", "--keep", "2", "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert payload["dry_run"] is False
    assert payload["deleted"] == 2
    assert len(store.market.fetch_log(10)) == 2


def test_data_prune_fetch_log_rejects_keep_below_one(tmp_path, capsys) -> None:
    from compass.cli import main
    from compass.storage.repositories import Store

    path = tmp_path / "prune-fetch-log-invalid.db"
    Store(path).init()
    with pytest.raises(SystemExit) as info:
        main(["--db", str(path), "data", "prune-fetch-log", "--keep", "0"])
    assert info.value.code == 1
    assert "≥ 1" in capsys.readouterr().err


def test_data_prune_runs_uses_config_retention(tmp_path, capsys) -> None:
    """配置了 retention 时，不传 --keep 也按配置裁剪。"""
    import json

    from compass.cli import main
    from compass.config import save_config
    from compass.paths import CONFIG
    from compass.storage.repositories import Store

    path = tmp_path / "prune-config.db"
    store = Store(path)
    store.init()
    for i in range(4):
        store.artifacts.put("analysis", {"n": i}, config_version="1", data_as_of=None)
    raw = json.loads(CONFIG.read_text(encoding="utf-8"))
    raw["retention"] = {"artifact_runs_per_name": 2}
    config_path = tmp_path / "config.json"
    save_config(raw, config_path)

    main(["--db", str(path), "--config", str(config_path), "data", "prune-runs", "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert payload["keep"] == 2
    assert payload["deleted"] == 2
    assert len(store.artifacts.history("analysis", 10)) == 2
    assert store.artifacts.get("analysis")["n"] == 3


def test_cli_and_web_share_current_profile_amounts(store, tmp_path, capsys) -> None:
    import json

    from compass.cli import main
    from compass.config import save_config

    config_path = tmp_path / "config.json"
    from compass.paths import CONFIG

    raw = json.loads(CONFIG.read_text(encoding="utf-8"))
    raw["profile"] = {"capital": 120000, "monthly": 800}
    save_config(raw, config_path)
    store.init()
    store.artifacts.put("analysis", {"profile": {"capital": 1, "monthly": 1}, "buckets": [], "instruments": []}, config_version="1", data_as_of=None)
    main(["--db", str(store.path), "--config", str(config_path), "check", "--json"])
    output = json.loads(capsys.readouterr().out)
    assert output["profile"]["capital"] == 120000
    assert store.artifacts.get("analysis")["profile"]["capital"] == 1


@pytest.mark.integration
def test_check_json(seeded_store, capsys) -> None:
    from compass.cli import main

    main(["--db", str(seeded_store.path), "check", "--json"])
    out = capsys.readouterr().out
    assert '"equity_target"' in out
