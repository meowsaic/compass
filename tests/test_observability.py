from __future__ import annotations

import pytest

from compass.config import load_config
from compass.services.queries import Queries


def _put(store, generated_at: str, erp: float, equity: float, bucket_target: float) -> None:
    config = load_config()
    store.artifacts.put(
        "analysis",
        {
            "generated_at": generated_at,
            "erp": erp,
            "equity_target": equity,
            "buckets": [{"id": "equity", "name": "权益", "target": bucket_target}],
        },
        config_version=config.version,
        data_as_of="2026-09-30",
    )


def test_decision_snapshots_reports_changes_between_days(store) -> None:
    _put(store, "2026-09-01 10:00:00", 6.0, 0.60, 0.60)
    _put(store, "2026-09-10 10:00:00", 5.5, 0.55, 0.55)

    snap = Queries(store, load_config()).decision_snapshots()
    assert len(snap["snapshots"]) == 2
    labels = {c["label"]: c for c in snap["changes"]}
    assert labels["ERP"]["delta"] == pytest.approx(-0.5)
    assert labels["权益目标"]["delta"] == pytest.approx(-0.05)
    assert snap["bucket_changes"][0]["delta"] == pytest.approx(-0.05)


def test_decision_snapshots_dedupes_same_day_runs(store) -> None:
    _put(store, "2026-09-10 09:00:00", 5.5, 0.55, 0.55)
    _put(store, "2026-09-10 18:00:00", 5.5, 0.55, 0.55)

    snap = Queries(store, load_config()).decision_snapshots()
    # 同一天多次重算只保留最后一条，否则“没有变化”会被噪声淹没。
    assert len(snap["snapshots"]) == 1
    assert snap["changes"] == []


def test_decision_snapshots_ignores_float_noise(store) -> None:
    _put(store, "2026-09-01 10:00:00", 6.0, 0.6000000001, 0.6000000001)
    _put(store, "2026-09-10 10:00:00", 6.0, 0.6, 0.6)

    snap = Queries(store, load_config()).decision_snapshots()
    assert snap["changes"] == []
    assert snap["bucket_changes"] == []


def test_source_health_aggregates_fetch_log(store) -> None:
    store.market.log_fetch("margin", "", "ok")
    store.market.log_fetch("margin", "", "failed", "timeout")

    health = Queries(store, load_config()).source_health()
    row = next(item for item in health["sources"] if item["dataset"] == "margin")
    assert row["checks"] == 2
    assert row["failed"] == 1
    assert row["fail_ratio"] == pytest.approx(50.0)
    assert row["last_status"].startswith("failed")
    assert row["latest_date"] is None
