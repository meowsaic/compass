from __future__ import annotations

import pandas as pd

from compass import __version__
from compass.config import load_config, policy_fingerprint
from compass.services.queries import Queries


def _put_analysis(store, config, *, as_of: str, config_hash: str, engine: str) -> None:
    payload = {
        "as_of": {"sw": as_of, "cs": as_of, "treasury": as_of},
        "config_hash": config_hash,
        "engine_version": engine,
        "buckets": [],
        "instruments": [],
        "rules": {},
    }
    store.artifacts.put(
        "analysis",
        payload,
        config_version=config.version,
        data_as_of=as_of,
        config_hash=config_hash,
        engine_version=engine,
    )


def _put_series(store, dataset: str, ref: str, dates: list[str], values: list[float]) -> None:
    frame = pd.DataFrame(
        {
            "date": pd.to_datetime(dates),
            "close": values,
        }
    )
    store.market.upsert_series(dataset, ref, frame, ["close"])


def test_data_fingerprint_changes_with_values(store) -> None:
    _put_series(store, "sw_daily", "801050", ["2026-12-10", "2026-12-11"], [100.0, 101.0])
    first = store.data_fingerprint(["sw_daily"])
    _put_series(store, "sw_daily", "801050", ["2026-12-11"], [102.0])
    second = store.data_fingerprint(["sw_daily"])
    assert first and second and first != second


def test_freshness_detects_config_hash_change(store) -> None:
    config = load_config()
    _put_analysis(store, config, as_of="2026-12-11", config_hash="old-hash", engine=__version__)
    report = Queries(store, config).freshness()
    assert report["stale"] is True
    assert any("配置指纹" in reason for reason in report["reasons"])
    assert report["config_hash"] == policy_fingerprint(config.raw)


def test_freshness_detects_newer_core_data(store) -> None:
    config = load_config()
    _put_analysis(store, config, as_of="2026-12-10", config_hash=policy_fingerprint(config.raw), engine=__version__)
    _put_series(store, "sw_daily", "801050", ["2026-12-11"], [101.0])
    _put_series(store, "cs_index", "000300", ["2026-12-11"], [4000.0])
    _put_series(store, "treasury", "", ["2026-12-11"], [1.5])
    report = Queries(store, config).freshness()
    assert report["stale"] is True
    assert any("已更新到" in reason for reason in report["reasons"])


def test_freshness_detects_engine_version_change(store) -> None:
    config = load_config()
    _put_analysis(store, config, as_of="2026-12-11", config_hash=policy_fingerprint(config.raw), engine="0.0.0")
    report = Queries(store, config).freshness()
    assert report["stale"] is True
    assert any("引擎版本" in reason for reason in report["reasons"])
