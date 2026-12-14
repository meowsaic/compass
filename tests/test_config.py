from __future__ import annotations

import json

import pytest

from compass.config import ConfigError, load_config, save_config, validate_config
from compass.paths import CONFIG


def test_load_config_v6() -> None:
    cfg = load_config()
    assert cfg.version == "6.0.0"
    assert len(cfg.buckets) == 9
    assert cfg.raw["engine"]["start"] == "2011-03-31"


def test_reject_unknown_rule() -> None:
    raw = json.loads(CONFIG.read_text(encoding="utf-8"))
    raw["rules"]["equity_signal"] = "score"
    with pytest.raises(ConfigError):
        validate_config(raw)


def test_reject_bad_erp_bands() -> None:
    raw = json.loads(CONFIG.read_text(encoding="utf-8"))
    raw["rules"]["erp_bands"] = [[5.0, 0.63], [6.0, 0.7]]
    with pytest.raises(ConfigError):
        validate_config(raw)


def test_reject_duplicate_or_unknown_kind_etf() -> None:
    raw = json.loads(CONFIG.read_text(encoding="utf-8"))
    etfs = raw["flows"]["national_team"]["etfs"]
    etfs.append(dict(etfs[0]))
    with pytest.raises(ConfigError, match="重复"):
        validate_config(raw)

    raw = json.loads(CONFIG.read_text(encoding="utf-8"))
    raw["flows"]["national_team"]["etfs"][0]["kind"] = "index"
    with pytest.raises(ConfigError, match="kind"):
        validate_config(raw)


def test_save_profile_atomic(tmp_path) -> None:
    raw = json.loads(CONFIG.read_text(encoding="utf-8"))
    path = tmp_path / "config.json"
    save_config(raw, path)
    cfg = load_config(path)
    cfg.save_profile(200000, 8000)
    reloaded = load_config(path)
    assert reloaded.profile["capital"] == 200000
    assert reloaded.profile["monthly"] == 8000
