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


def test_artifact_runs_retention_must_be_positive_integer() -> None:
    from compass.config import retention_keep

    raw = _raw()
    raw["retention"] = {"artifact_runs_per_name": 0}
    with pytest.raises(ConfigError, match="artifact_runs_per_name"):
        validate_config(raw)
    raw["retention"] = {"artifact_runs_per_name": True}
    with pytest.raises(ConfigError, match="artifact_runs_per_name"):
        validate_config(raw)
    raw["retention"] = {"unknown": 1}
    with pytest.raises(ConfigError, match="未知配置项"):
        validate_config(raw)
    # 省略保留键（甚至整块）表示保留全部历史，不影响策略指纹。
    raw.pop("retention")
    validate_config(raw)
    assert retention_keep(raw) is None
    raw["retention"] = {"artifact_runs_per_name": 25}
    validate_config(raw)
    assert retention_keep(raw) == 25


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


def _custom_bucket(bucket_id: str, **extra) -> dict:
    return {
        "id": bucket_id,
        "name": "自定义桶",
        "base": 0.0,
        "min": 0.0,
        "max": 0.1,
        "score_type": "watch",
        "members": [],
        **extra,
    }


def test_unknown_bucket_id_requires_explicit_declaration() -> None:
    raw = _raw()
    raw["buckets"].append(_custom_bucket("resource"))
    with pytest.raises(ConfigError, match="自定义桶"):
        validate_config(raw)


def test_unknown_bucket_accepts_role_or_custom_flag() -> None:
    raw = _raw()
    raw["buckets"].append(_custom_bucket("resource", role="资源行业轮动"))
    validate_config(raw)

    raw = _raw()
    raw["buckets"].append(_custom_bucket("resource", custom=True))
    validate_config(raw)

