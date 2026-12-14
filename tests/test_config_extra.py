from __future__ import annotations

import copy

import pytest

from compass.config import ConfigError, load_config, validate_config


def _raw() -> dict:
    return copy.deepcopy(load_config().raw)


def test_current_config_is_valid() -> None:
    validate_config(_raw())


def test_score_bands_must_be_descending() -> None:
    raw = _raw()
    raw["rules"]["score_bands"] = [[30, "低"], [75, "高"]]
    with pytest.raises(ConfigError, match="score_bands"):
        validate_config(raw)


def test_erp_weights_must_increase_with_erp() -> None:
    raw = _raw()
    raw["rules"]["erp_bands"] = [[5.0, 0.36], [0.0, 0.63]]
    with pytest.raises(ConfigError, match="erp_bands"):
        validate_config(raw)


def test_profile_must_be_non_negative() -> None:
    raw = _raw()
    raw["profile"]["capital"] = -1
    with pytest.raises(ConfigError, match="profile.capital"):
        validate_config(raw)


def test_active_instrument_requires_active_member() -> None:
    raw = _raw()
    raw["instruments"].append(
        {
            "code": "999999",
            "name": "孤儿标的",
            "bucket": "value",
            "market": "sh",
            "ref": "sw:801780",
            "active": True,
            "weight": 0.1,
        }
    )
    with pytest.raises(ConfigError, match="未启用成员"):
        validate_config(raw)


def test_bucket_valuation_control_metric_must_be_known() -> None:
    raw = _raw()
    raw["rules"]["bucket_valuation_control"]["buckets"] = {"dividend": {"metric": "unknown"}}
    with pytest.raises(ConfigError, match="metric"):
        validate_config(raw)
