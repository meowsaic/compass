from __future__ import annotations

import json

import pytest

from compass.config import ConfigError, load_config, policy_fingerprint
from compass.domain.advisory import advisory_policy_fingerprint, load_advisory_policy
from compass.domain.advisory.policy import AdvisoryPolicyError
from compass.domain.decision import (
    PolicyError,
    decision_policy_fingerprint,
    load_decision_policy,
    validate_policy,
)


def test_load_config_splits_domains_and_enriches_registry(cfg):
    assert cfg.version == "7.0.0"
    assert len(cfg.fingerprints) == 5  # registry/decision/advisory/research/sources
    assert len(cfg.policy_hash) == 64
    assert len(cfg.registry) >= 70
    core = cfg.decision_policy["core"]
    assert [etf["code"] for etf in core["a_share_broad"]["etfs"]] == ["510300", "563360", "510500", "512100"]
    assert [etf["code"] for etf in core["overseas_broad"]["etfs"]] == ["513500", "513100"]
    assert [etf["code"] for etf in core["gold_commodity"]["etfs"]] == ["518880"]
    # 登记表的替代标的与 ref 被解析进运行期策略
    broad = {etf["code"]: etf for etf in core["a_share_broad"]["etfs"]}
    assert "510310" in broad["510300"]["substitutes"]
    assert broad["510300"]["ref"] == "cs:000300"
    # 25% 回撤硬线
    assert cfg.decision_policy["core_equity"]["max_drawdown"] == 0.25
    thresholds = [g["threshold"] for g in cfg.decision_policy["budget"]["guardrails"]]
    assert thresholds == [0.15, 0.22, 0.25]
    # 已确认采纳的探索推荐参数
    assert cfg.decision_policy["core"]["overseas_broad"]["target_weight"] == 0.10
    assert cfg.decision_policy["core"]["gold_commodity"]["target_weight"] == 0.05
    assert cfg.decision_policy["reentry"] == {
        "max_drawdown": 0.25,
        "min_risk_score": 0.45,
        "min_gap": 0.02,
        "max_increase_per_month": 0.25,
    }
    assert cfg.advisory_policy["weights"] == {
        "valuation": 0.50,
        "trend": 0.25,
        "relative_strength": 0.25,
        "flow": 0.0,
    }
    # 合并后的数据集名称
    assert cfg.decision_policy["erp"]["pe_dataset"] == "cs_index"
    assert cfg.decision_policy["erp"]["y10_dataset"] == "treasury"
    assert cfg.advisory_policy["valuation"]["cs"]["dataset"] == "cs_index"
    # 运行期 flows 从登记表派生
    assert len(cfg.flows["national_team"]["etfs"]) == 58
    assert cfg.flows["national_team"]["universe"]["catalog_limit"] == 300
    # 运行期 instruments 兼容账本使用
    assert len(cfg.instruments) == len(cfg.registry)
    defensive = [i for i in cfg.instruments if i["bucket"] == "defensive"]
    assert {i["code"] for i in defensive} >= {"511360", "511990"}


def test_fingerprint_deterministic_and_changes_with_domain_file(cfg, tmp_config_dir):
    again = load_config(tmp_config_dir)
    assert again.policy_hash == cfg.policy_hash
    assert policy_fingerprint(cfg.raw) == cfg.policy_hash
    decision_path = tmp_config_dir / "decision.json"
    raw = json.loads(decision_path.read_text(encoding="utf-8"))
    raw["reentry"]["max_increase_per_month"] = 0.12
    decision_path.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
    changed = load_config(tmp_config_dir)
    assert changed.policy_hash != cfg.policy_hash
    assert changed.fingerprints["decision"] != cfg.fingerprints["decision"]
    assert changed.fingerprints["sources"] == cfg.fingerprints["sources"]


def test_profile_save_only_touches_profile_file(cfg, tmp_config_dir):
    before = {p.name: p.read_bytes() for p in tmp_config_dir.glob("*.json")}
    local = load_config(tmp_config_dir)
    local.save_profile(20000, 800)
    after = {p.name: p.read_bytes() for p in tmp_config_dir.glob("*.json")}
    changed = [name for name in before if before[name] != after[name]]
    assert changed == ["profile.json"]
    assert local.profile["capital"] == 20000.0
    assert local.profile["monthly"] == 800.0
    # 金额不参与策略指纹
    assert local.policy_hash == cfg.policy_hash
    reloaded = load_config(tmp_config_dir)
    assert reloaded.profile["capital"] == 20000.0
    with pytest.raises(ConfigError):
        local.save_profile(-1, 10)


def test_invalid_configs_raise_clear_errors(tmp_config_dir):
    decision_path = tmp_config_dir / "decision.json"
    raw = json.loads(decision_path.read_text(encoding="utf-8"))
    raw["signal_weights"]["odds"] = 0.5
    decision_path.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(ConfigError, match="权重和"):
        load_config(tmp_config_dir)

    registry_path = tmp_config_dir / "etf_registry.json"
    reg = json.loads(registry_path.read_text(encoding="utf-8"))
    reg["etfs"].append(dict(reg["etfs"][0]))
    registry_path.write_text(json.dumps(reg, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(tmp_config_dir)

    # 删除必需域文件
    (tmp_config_dir / "sources.json").unlink()
    with pytest.raises(ConfigError, match="配置文件不存在"):
        load_config(tmp_config_dir)


def test_policy_validation_accepts_custom_weights_and_25pct_line(cfg):
    policy = json.loads(json.dumps(cfg.decision_raw, ensure_ascii=False))
    policy["signal_weights"] = {"odds": 0.4, "erp": 0.1, "trend": 0.25, "risk_state": 0.25}
    loaded = load_decision_policy(policy)  # dict input
    assert loaded["signal_weights"]["odds"] == 0.4
    raw = json.loads(json.dumps(cfg.decision_raw, ensure_ascii=False))
    raw["core_equity"]["max_drawdown"] = 0.2
    raw["budget"]["guardrails"][-1]["threshold"] = 0.25
    with pytest.raises(PolicyError, match="硬约束"):
        validate_policy(raw)
    bad = json.loads(json.dumps(cfg.decision_raw, ensure_ascii=False))
    bad["core_equity"]["max_drawdown"] = 0.9
    with pytest.raises(PolicyError):
        validate_policy(bad)


def test_load_decision_policy_from_default_path(cfg):
    loaded = load_decision_policy()
    assert decision_policy_fingerprint(loaded) == cfg.fingerprints["decision"]
    assert loaded["core"]["a_share_broad"]["etfs"][0]["name"] == "沪深300ETF华泰柏瑞"


def test_advisory_policy_validation_accepts_custom_weights(cfg):
    advisory = json.loads(json.dumps(cfg.advisory_raw, ensure_ascii=False))
    advisory["weights"] = {"valuation": 0.5, "trend": 0.25, "relative_strength": 0.25, "flow": 0.0}
    loaded = load_advisory_policy(advisory)
    assert loaded["weights"]["flow"] == 0.0
    bad = json.loads(json.dumps(cfg.advisory_raw, ensure_ascii=False))
    bad["weights"]["flow"] = 0.5
    with pytest.raises(AdvisoryPolicyError, match="权重和"):
        load_advisory_policy(bad)
    assert advisory_policy_fingerprint(load_advisory_policy()) == cfg.fingerprints["advisory"]
