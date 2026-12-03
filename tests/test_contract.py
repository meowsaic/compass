# -*- coding: utf-8 -*-
"""契约测试：配置枚举、产物版本、filled 面板可重建、渲染不崩溃。"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "invest_system" / "data"


def _config() -> dict:
    from core.config import load_config

    return load_config()


def test_config_enum_rejects_invalid_weighting() -> None:
    from datasource.validate import DataValidationError, validate_config

    cfg = _config()
    bad = json.loads(json.dumps(cfg))
    bad["rules"]["weighting"] = "Simple"
    with pytest.raises(DataValidationError):
        validate_config(bad)


def test_analysis_contract() -> None:
    a = json.loads((DATA / "analysis.json").read_text(encoding="utf-8"))
    cfg = _config()
    assert a["schema_version"] == 2
    assert a["config_version"] == cfg["meta"]["version"]
    assert a["as_of"]["sw"] and a["as_of"]["cs"]
    total = sum(float(i["target_weight"]) for i in a["instruments"])
    assert total == pytest.approx(1.0, abs=1e-4)
    config_bases = {b["id"]: float(b["base"]) for b in cfg["buckets"]}
    for b in a["buckets"]:
        assert "base_config" in b and "base_adjusted" in b
        assert float(b["base_config"]) == pytest.approx(config_bases[b["id"]], abs=1e-9)


def test_artifact_contracts() -> None:
    cfg = _config()
    files = [
        "backtest_results.json",
        "long_backtest_results.json",
        "stress_2007_results.json",
        "diagnostics_results.json",
        "theme_erp_results.json",
        "satellite_rules_results.json",
        "timing_research_results.json",
        "cost_comparison_results.json",
    ]
    for name in files:
        path = DATA / name
        if not path.exists():
            continue
        obj = json.loads(path.read_text(encoding="utf-8"))
        assert obj.get("schema_version") == 2, name
        assert obj.get("config_version") == cfg["meta"]["version"], name
        assert obj.get("data_as_of"), name


def test_filled_panel_rebuildable() -> None:
    from datasource.datasets import build_filled_sw

    raw = pd.read_csv(DATA / "sw_monthly.csv", encoding="utf-8-sig")
    filled = build_filled_sw(raw)
    assert filled["date"].nunique() == 242
    assert not filled.duplicated(["date", "code"]).any()
    for month, min_pe in (("2011-04-30", 10), ("2018-12-31", 20), ("2022-08-31", 20)):
        sub = filled[filled["date"] == pd.Timestamp(month)]
        assert len(sub) >= 20
        assert sub["pe"].notna().sum() >= min_pe


def test_dashboard_panels_render() -> None:
    from render import dashboard

    a = json.loads((DATA / "analysis.json").read_text(encoding="utf-8"))
    cfg = _config()
    assert "回测" in dashboard.render_validation_panel(a, cfg)
    research = dashboard.render_research_panel(a, cfg)
    assert "策略研究" in research
    assert "主题策略" in research or "卫星规则" in research


def test_dashboard_handles_missing_artifacts(monkeypatch) -> None:
    from render import dashboard

    monkeypatch.setattr(dashboard, "read_json", lambda *args, **kwargs: {})
    assert "回测" in dashboard.render_validation_panel({}, {})
    assert "策略研究" in dashboard.render_research_panel({}, {})


def test_research_smoke_uses_shared_engine() -> None:
    from datasource.panels import build_panels
    from research import satellite, theme_erp

    cfg = _config()
    panels = build_panels(sw_file=DATA / "sw_monthly_filled.csv", patch_pe=True)
    t = pd.Timestamp("2024-03-31")

    p = theme_erp.research_params(cfg)
    w, info = theme_erp.target_weights(
        panels, t, cfg, **{k: v for k, v in p.items() if k != "start"}
    )
    assert abs(sum(w.values()) - 1.0) < 1e-6
    assert info["equity"] >= 0.0

    s = satellite.research_params(cfg)
    w2, info2 = satellite.target_weights(
        panels, cfg, t, "gate_ex", **{k: v for k, v in s.items() if k != "start"}
    )
    assert abs(sum(w2.values()) - 1.0) < 1e-6
    assert info2["sat_used"] <= s["sat_total"] + 1e-9
