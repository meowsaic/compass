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


def test_reject_tactical_bucket_without_active_members() -> None:
    """战术桶有启用标的但 members 为空：目标权重会静默为 0，必须直接报错。"""
    raw = json.loads(CONFIG.read_text(encoding="utf-8"))
    bucket = next(b for b in raw["buckets"] if b["id"] == "value")
    bucket["members"] = []
    # 同时去掉 ref，否则更早的“ref 不在任何桶成员中”检查会先命中。
    for ins in raw["instruments"]:
        if ins["bucket"] == "value":
            ins.pop("ref", None)
    with pytest.raises(ConfigError, match="members"):
        validate_config(raw)


def test_reject_tactical_instrument_missing_from_members() -> None:
    """启用标的的 ref 不在该桶启用成员中：桶内权重同样会被静默算成 0。"""
    raw = json.loads(CONFIG.read_text(encoding="utf-8"))
    bucket = next(b for b in raw["buckets"] if b["id"] == "value")
    for member in bucket["members"]:
        if member["ref"] == "sw:801150":
            member["active"] = False
    for ins in raw["instruments"]:
        if ins.get("ref") == "sw:801150":
            ins.pop("ref")
    with pytest.raises(ConfigError, match="目标权重为 0"):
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


def test_probe_codes_are_validated_in_their_own_flow_block() -> None:
    """fund_industry.probe_codes 曾因校验写在 fund_position 分支而完全漏检。"""
    raw = json.loads(CONFIG.read_text(encoding="utf-8"))
    raw["flows"]["fund_industry"]["probe_codes"] = ["ABC123"]
    with pytest.raises(ConfigError, match="flows.fund_industry.probe_codes"):
        validate_config(raw)

    raw = json.loads(CONFIG.read_text(encoding="utf-8"))
    raw["flows"]["fund_position"]["probe_codes"] = ["12345"]
    with pytest.raises(ConfigError, match="flows.fund_position.probe_codes"):
        validate_config(raw)

    raw = json.loads(CONFIG.read_text(encoding="utf-8"))
    raw["flows"]["fund_industry"]["probe_codes"] = "000001"
    with pytest.raises(ConfigError, match="flows.fund_industry.probe_codes"):
        validate_config(raw)


def test_sources_tls_insecure_hosts_rejects_non_host_entries() -> None:
    """证书豁免只能写主机名；写成 URL 会静默失效，必须直接报错。"""
    raw = json.loads(CONFIG.read_text(encoding="utf-8"))
    raw["sources"] = {"tls": {"insecure_hosts": ["https://fundf10.eastmoney.com"]}}
    with pytest.raises(ConfigError, match="fundf10.eastmoney.com"):
        validate_config(raw)

    raw["sources"] = {"tls": {"insecure_hosts": ["fundf10.eastmoney.com"]}}
    validate_config(raw)
