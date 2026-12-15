from __future__ import annotations

import copy

import pandas as pd
import pytest

from compass.config import ConfigError, load_config, validate_config
from compass.services.analysis import build_analysis

BUCKET_TARGETS = {
    "broad": 0.196077,
    "resources": 0.049525,
    "dividend": 0.183949,
    "value": 0.04245,
    "overseas": 0.05,
    "gold": 0.0,
    "commodity": 0.0,
    "defensive": 0.478,
    "ai_watch": 0.0,
}


def _base_config() -> dict:
    return copy.deepcopy(load_config().raw)


def _sw_history(codes: dict[str, str]) -> pd.DataFrame:
    months = pd.date_range("2025-01-31", periods=14, freq="ME")
    rows = []
    for i, (code, name) in enumerate(codes.items()):
        for j, month in enumerate(months):
            rows.append(
                {
                    "date": month,
                    "code": code,
                    "name": name,
                    "close": 100.0 + j + i,
                    "pe": 12.0 + i,
                    "pb": 1.5 + 0.1 * i,
                    "dy": 2.0 + 0.1 * i,
                }
            )
    return pd.DataFrame(rows)


def _cs_history(code: str, name: str) -> pd.DataFrame:
    months = pd.date_range("2025-01-31", periods=14, freq="ME")
    return pd.DataFrame(
        {
            "date": months,
            "code": code,
            "name": name,
            "close": [100.0 + i for i in range(len(months))],
            "pe": [13.0] * len(months),
        }
    )


def _raw() -> dict:
    """只覆盖启用成员的最小分析输入；ERP 直接给定，避免依赖正式库。"""
    return {
        "sw_monthly": _sw_history({"801050": "有色金属", "801150": "医药生物", "801120": "食品饮料"}),
        "sw_daily": pd.DataFrame(columns=["date", "code", "name", "close", "pe", "pb", "dy"]),
        "cs_hist": {
            "000300": _cs_history("000300", "沪深300"),
            "930955": _cs_history("930955", "红利低波100"),
        },
        "cs_dy": {},
        "treasury": {"value": 2.0, "date": "2026-01-01"},
        "erp": 3.0,
        "etf_quotes": {},
    }


def _without_buckets(config: dict, *bucket_ids: str) -> dict:
    for bid in bucket_ids:
        config["buckets"] = [b for b in config["buckets"] if b["id"] != bid]
        config["instruments"] = [i for i in config["instruments"] if i["bucket"] != bid]
    return config


def _targets(analysis: dict) -> dict[str, float]:
    return {b["id"]: float(b["target"]) for b in analysis["buckets"]}


def _assert_weights_sum_to_one(analysis: dict) -> None:
    total = sum(float(i["target_weight"]) for i in analysis["instruments"])
    assert total == pytest.approx(1.0, abs=1e-5)


def test_unchanged_config_keeps_analysis_result() -> None:
    analysis = build_analysis(_raw(), _base_config(), write=False)
    assert analysis["missing_buckets"] == []
    assert analysis["equity_target"] == pytest.approx(0.522)
    assert analysis["defensive_target"] == pytest.approx(0.478)
    assert _targets(analysis) == pytest.approx(BUCKET_TARGETS, abs=1e-6)
    assert not any("缺少桶" in line for line in analysis["summary"])
    _assert_weights_sum_to_one(analysis)


def test_drop_ai_watch_keeps_allocation_and_skips_ai_section() -> None:
    config = _without_buckets(_base_config(), "ai_watch")
    validate_config(config)
    analysis = build_analysis(_raw(), config, write=False)
    assert analysis["missing_buckets"] == ["ai_watch"]
    assert "ai_watch" not in _targets(analysis)
    assert analysis["ai_assets"] == []
    assert _targets(analysis) == pytest.approx(
        {k: v for k, v in BUCKET_TARGETS.items() if k != "ai_watch"}, abs=1e-6
    )
    assert any("缺少桶：ai_watch" in line for line in analysis["summary"])
    _assert_weights_sum_to_one(analysis)


def test_drop_resources_degrades_without_key_error() -> None:
    config = _without_buckets(_base_config(), "resources")
    validate_config(config)
    analysis = build_analysis(_raw(), config, write=False)
    assert analysis["missing_buckets"] == ["resources"]
    assert "resources" not in _targets(analysis)
    assert all(i["bucket"] != "resources" for i in analysis["instruments"])
    assert analysis["defensive_target"] == pytest.approx(0.478)
    assert any("缺少桶：resources" in line for line in analysis["summary"])
    _assert_weights_sum_to_one(analysis)


def test_drop_value_degrades_without_key_error() -> None:
    config = _without_buckets(_base_config(), "value")
    validate_config(config)
    analysis = build_analysis(_raw(), config, write=False)
    assert analysis["missing_buckets"] == ["value"]
    assert "value" not in _targets(analysis)
    assert all(i["bucket"] != "value" for i in analysis["instruments"])
    assert any("缺少桶：value" in line for line in analysis["summary"])
    _assert_weights_sum_to_one(analysis)


def test_missing_instruments_key_raises_readable_error() -> None:
    config = _base_config()
    config.pop("instruments")
    with pytest.raises(ValueError, match="instruments"):
        build_analysis(_raw(), config, write=False)


def test_only_broad_bucket_degrades() -> None:
    config = _without_buckets(_base_config(), "resources", "dividend", "value")
    # 只剩宽基时，权益预算全部落在宽基上，需把 broad.max 放宽到足以容纳 ERP 预算。
    next(b for b in config["buckets"] if b["id"] == "broad")["max"] = 0.7
    validate_config(config)
    analysis = build_analysis(_raw(), config, write=False)
    assert analysis["missing_buckets"] == ["resources", "dividend", "value"]
    assert _targets(analysis)["broad"] == pytest.approx(0.472)
    assert _targets(analysis)["overseas"] == pytest.approx(0.05)
    assert _targets(analysis)["defensive"] == pytest.approx(0.478)
    _assert_weights_sum_to_one(analysis)


def test_all_tactical_buckets_missing_raises_actionable_error() -> None:
    config = _without_buckets(_base_config(), "broad", "resources", "dividend", "value")
    with pytest.raises(ConfigError, match="战术桶 base"):
        validate_config(config)
    with pytest.raises(ValueError, match="缺少全部战术桶"):
        build_analysis(_raw(), config, write=False)


def test_defensive_budget_without_active_instrument_blocks_instead_of_merging_into_equity() -> None:
    """防御桶有目标预算但没有启用标的时必须报错，不能静默把预算并入权益。"""
    config = _base_config()
    for ins in config["instruments"]:
        if ins["bucket"] == "defensive":
            ins["active"] = False
    with pytest.raises(ValueError, match="没有启用任何标的") as excinfo:
        build_analysis(_raw(), config, write=False)
    message = str(excinfo.value)
    # 47.8% 就是原实现里被静默摊进权益的防御预算。
    assert "47.8%" in message
    assert "启用" in message


def test_missing_defensive_bucket_blocks_instead_of_merging_into_equity() -> None:
    config = _without_buckets(_base_config(), "defensive")
    with pytest.raises(ValueError, match="缺少 defensive 桶") as excinfo:
        build_analysis(_raw(), config, write=False)
    assert "47.8%" in str(excinfo.value)
