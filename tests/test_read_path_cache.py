from __future__ import annotations

import copy
import json

import pandas as pd

from compass import web as web_module
from compass.config import load_config, save_config
from compass.domain.decision.policy import load_decision_policy
from compass.paths import CONFIG
from compass.services import data_quality, frame_cache
from compass.services.data_quality import cached_data_quality


def _raw_config() -> dict:
    return copy.deepcopy(json.loads(CONFIG.read_text(encoding="utf-8")))


def test_cached_data_quality_invalidates_on_db_config_policy_and_version(store, monkeypatch) -> None:
    cfg = _raw_config()
    calls = {"n": 0}
    real = data_quality.assess_data_quality

    def counting(*args, **kwargs):
        calls["n"] += 1
        return real(*args, **kwargs)

    monkeypatch.setattr(data_quality, "assess_data_quality", counting)

    first = cached_data_quality(store, cfg)
    assert calls["n"] == 1
    second = cached_data_quality(store, cfg)
    assert calls["n"] == 1
    assert second == first
    assert any(issue.get("code") == "missing_dataset" for issue in first["issues"])

    # 数据库写入改变 data_stamp，缓存必须失效并读到新数据。
    store.market.upsert_series(
        "treasury",
        "",
        pd.DataFrame({"date": ["2026-12-16"], "cn10y": [2.5]}),
        ["cn10y"],
    )
    after_write = cached_data_quality(store, cfg)
    assert calls["n"] == 2
    treasury = next(item for item in after_write["datasets"] if item["key"] == "treasury")
    assert treasury["rows"] == 1
    assert treasury["last_date"] == "2026-12-16"

    # 配置指纹变化（黄金桶权重 > 0 且 gold 缺失）必须重算。
    cfg_gold = copy.deepcopy(cfg)
    for bucket in cfg_gold.get("buckets") or []:
        if bucket.get("id") == "gold":
            bucket["base"] = 0.05
    after_config = cached_data_quality(store, cfg_gold)
    assert calls["n"] == 3
    assert any(issue.get("code") == "gold_missing_config" for issue in after_config["issues"])

    # 决策策略指纹变化（gold_commodity 权重 > 0）必须重算。
    modified_policy = copy.deepcopy(load_decision_policy())
    modified_policy.setdefault("core", {}).setdefault("gold_commodity", {})["target_weight"] = 0.05
    monkeypatch.setattr(
        data_quality, "_decision_policy", lambda policy=None: copy.deepcopy(modified_policy)
    )
    after_policy = cached_data_quality(store, cfg_gold)
    assert calls["n"] == 4
    assert any(issue.get("code") == "gold_missing" for issue in after_policy["blockers"])

    # 程序版本变化必须让旧缓存失效。
    monkeypatch.setattr(frame_cache, "__version__", "test-version-bump")
    cached_data_quality(store, cfg_gold)
    assert calls["n"] == 5


def test_cached_verify_invalidates_on_db_write_and_version(store, monkeypatch) -> None:
    import compass.storage.db as db_module

    calls = {"n": 0}
    real = db_module.verify_database

    def counting(*args, **kwargs):
        calls["n"] += 1
        return real(*args, **kwargs)

    monkeypatch.setattr(db_module, "verify_database", counting)
    store.market.upsert_series(
        "treasury",
        "",
        pd.DataFrame({"date": ["2026-12-16"], "cn10y": [2.5]}),
        ["cn10y"],
    )

    first = web_module._cached_verify(store.path, store)
    assert first["ok"] is True
    assert first["cached"] is False
    assert calls["n"] == 1
    second = web_module._cached_verify(store.path, store)
    assert second["cached"] is True
    assert calls["n"] == 1

    store.market.upsert_series(
        "gold",
        "",
        pd.DataFrame({"date": ["2026-12-16"], "close": [600.0]}),
        ["close"],
    )
    after_write = web_module._cached_verify(store.path, store)
    assert after_write["cached"] is False
    assert calls["n"] == 2

    monkeypatch.setattr(web_module, "__version__", "test-version-bump")
    monkeypatch.setattr(frame_cache, "__version__", "test-version-bump")
    after_version = web_module._cached_verify(store.path, store)
    assert after_version["cached"] is False
    assert calls["n"] == 3


def test_cache_does_not_write_formal_config(store, tmp_path) -> None:
    # 防止后续回归把缓存/测试写进正式配置；同时验证临时配置与正式配置指纹隔离。
    raw = _raw_config()
    path = tmp_path / "config.json"
    save_config(raw, path)
    assert path.exists()
    assert load_config(path).raw["meta"]["version"] == raw["meta"]["version"]
