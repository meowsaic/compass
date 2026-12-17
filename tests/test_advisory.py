from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from compass.application import AppContext
from compass.config import load_config, policy_fingerprint
from compass.domain.advisory import (
    ADVISORY_SCHEMA,
    AdvisoryPolicyError,
    advisory_policy_fingerprint,
    compose_components,
    expanding_percentile,
    load_advisory_policy,
    month_completed,
    monthly_series,
    score_flow,
    score_relative_strength,
    score_trend,
    score_valuation,
    select_vehicles,
    sort_flags,
)
from compass.services.advisory import (
    build_advisory_snapshot,
    cached_advisory_snapshot,
    parse_as_of,
)
from compass.storage.repositories import Store
from compass.web import create_app

ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN_KEYS = {"orders", "target_weight", "shares", "amount"}


def _forbidden_paths(value, path: str = "") -> list[str]:
    found: list[str] = []
    if isinstance(value, dict):
        for key, child in value.items():
            if str(key) in FORBIDDEN_KEYS:
                found.append(f"{path}/{key}")
            found.extend(_forbidden_paths(child, f"{path}/{key}"))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            found.extend(_forbidden_paths(child, f"{path}/{index}"))
    return found


def _monthly_frame(values: list[float] | np.ndarray, *, end: str = "2026-11-30") -> pd.DataFrame:
    dates = pd.date_range(end=end, periods=len(values), freq="ME")
    return pd.DataFrame({"date": dates, "value": [float(v) for v in values]})


def _components(score_map: dict[str, float], coverage_map: dict[str, float]) -> dict:
    return {
        key: {
            "key": key,
            "score": score_map.get(key, 0.0),
            "coverage": coverage_map.get(key, 0.0),
            "reasons": [],
            "risks": [],
            "flags": [],
        }
        for key in ("valuation", "trend", "relative_strength", "flow")
    }


def _seed_store(store: Store) -> None:
    month_ends = pd.date_range(end="2026-11-30", periods=60, freq="ME")
    idx = np.arange(len(month_ends))
    close = 1000.0 + idx * 8.0
    pe = 15.0 + np.sin(idx / 5.0)
    pe[-1] = 8.0
    store.market.upsert_series(
        "cs_index_long",
        "930955",
        pd.DataFrame({"date": month_ends, "close": close, "pe": pe}),
        ["close", "pe"],
        name="红利低波100",
    )
    bench_close = 1000.0 + idx * 2.0
    store.market.upsert_series(
        "cs_index_long",
        "000985",
        pd.DataFrame({"date": month_ends, "close": bench_close}),
        ["close"],
        name="中证全指",
    )
    share_dates = pd.bdate_range(end="2026-12-15", periods=30)
    share_idx = np.arange(len(share_dates))
    store.market.upsert_series(
        "nt_shares",
        "515100",
        pd.DataFrame({"date": share_dates, "shares": 1.0e8 * (1.0 + share_idx * 0.01)}),
        ["shares"],
        name="红利100",
    )
    store.market.upsert_etf_catalog(
        [
            {
                "code": "515100",
                "name": "红利100",
                "market": "sh",
                "tracking": "中证红利低波动100指数",
            }
        ]
    )
    profile_date = pd.Timestamp("2026-12-16")
    store.market.upsert_series(
        "etf_profile",
        "515100",
        pd.DataFrame(
            [
                {
                    "date": profile_date,
                    "aum_yi": 50.0,
                    "fee_total_pct": 0.6,
                    "mgmt_fee_pct": 0.5,
                    "custody_fee_pct": 0.1,
                    "inception_date": 20200522,
                    "inception_scale_yi": 12.0,
                    "fund_shares_yi": 35.0,
                }
            ]
        ),
        [
            "aum_yi",
            "fee_total_pct",
            "mgmt_fee_pct",
            "custody_fee_pct",
            "inception_date",
            "inception_scale_yi",
            "fund_shares_yi",
        ],
        name="红利100",
    )
    from compass.domain.types import Quote

    store.portfolio.save_quotes(
        [
            Quote(
                key="sh515100",
                code="515100",
                market="sh",
                name="红利100",
                price=1.5,
                pre_close=1.5,
                change_pct=0.0,
                pe_ttm=None,
                pb=None,
                updated_at="20261216150000",
            )
        ]
    )


def test_policy_load_validate_and_fingerprint() -> None:
    policy = load_advisory_policy()
    assert policy["scope"]["produces_orders"] is False
    assert policy["scope"]["affects_core_weight"] is False
    assert policy["scope"]["enters_core_backtest"] is False
    assert policy["weights"] == {
        "valuation": 0.35,
        "trend": 0.25,
        "relative_strength": 0.25,
        "flow": 0.15,
    }
    ids = {item["id"] for item in policy["exposures"]}
    assert {"dividend_lowvol_100", "dividend_lowvol", "semiconductor", "star50"}.issubset(ids)
    assert {"sw_electronics", "sw_banks", "sw_pharma", "sw_food_beverage"}.issubset(ids)
    assert any(item.get("watch_only") and item.get("benchmark") is None for item in policy["exposures"])

    fingerprint = advisory_policy_fingerprint(policy)
    assert fingerprint == advisory_policy_fingerprint(load_advisory_policy())
    changed_desc = copy.deepcopy(policy)
    changed_desc["description"] = "changed description"
    assert advisory_policy_fingerprint(changed_desc) == fingerprint
    changed = copy.deepcopy(policy)
    changed["version"] = "1.0.1"
    assert advisory_policy_fingerprint(changed) != fingerprint

    broken = copy.deepcopy(policy)
    broken["scope"]["produces_orders"] = True
    with pytest.raises(AdvisoryPolicyError):
        load_advisory_policy(broken)
    broken_weights = copy.deepcopy(policy)
    broken_weights["weights"]["valuation"] = 0.4
    with pytest.raises(AdvisoryPolicyError):
        load_advisory_policy(broken_weights)
    duplicate = copy.deepcopy(policy)
    duplicate["exposures"][1]["tracking_exact"] = duplicate["exposures"][0]["tracking_exact"]
    with pytest.raises(AdvisoryPolicyError):
        load_advisory_policy(duplicate)


def test_expanding_percentile_is_pit_and_monotonic() -> None:
    values = pd.Series([1.0, 2.0, 3.0, 2.5, 100.0])
    scores = expanding_percentile(values, min_periods=3, direction=1)
    assert pd.isna(scores.iloc[0]) and pd.isna(scores.iloc[1])
    assert scores.iloc[2] == pytest.approx(1.0)
    # 后续值只影响后续分位，不回写历史点
    assert scores.iloc[3] == pytest.approx(0.75)
    lower = expanding_percentile(values, min_periods=3, direction=-1)
    assert lower.iloc[2] == pytest.approx(0.0)


def test_monthly_series_only_completed_months_and_pit() -> None:
    dates = pd.to_datetime(["2026-10-30", "2026-11-30", "2026-12-16"])
    frame = pd.DataFrame(
        {
            "date": dates,
            "value": [10.0, 11.0, 99.0],
            "available_date": dates,
        }
    )
    trading = [pd.Timestamp("2026-10-30"), pd.Timestamp("2026-11-30"), pd.Timestamp("2026-12-16")]
    monthly = monthly_series(frame, as_of=pd.Timestamp("2026-12-16"), trading_dates=trading)
    assert [str(d.date()) for d in monthly["date"]] == ["2026-10-30", "2026-11-30"]
    assert monthly["value"].iloc[-1] == 11.0
    # 2026-10-30 是 10 月最后交易日：日历显示下一个交易日已落入 11 月，10 月视为走完
    assert month_completed(pd.Timestamp("2026-10-31"), pd.Timestamp("2026-10-30"), trading) is True
    assert month_completed(pd.Timestamp("2026-12-31"), pd.Timestamp("2026-12-16"), trading) is False


def test_valuation_sw_negative_earnings_and_insufficient_history() -> None:
    policy = load_advisory_policy()
    months = 40
    pe = [20.0 - i * 0.2 for i in range(months)]
    pb = [2.0 - i * 0.02 for i in range(months)]
    dy = [2.0 + i * 0.05 for i in range(months)]
    raw = {
        "pe": _monthly_frame(pe),
        "pb": _monthly_frame(pb),
        "dy": _monthly_frame(dy),
    }
    component = score_valuation(
        raw,
        as_of=pd.Timestamp("2026-12-16"),
        policy=policy,
        benchmark_type="sw",
    )
    assert component["coverage"] == pytest.approx(1.0)
    assert component["score"] > 0.8
    assert component["flags"] == []

    negative_pe = list(pe)
    negative_pe[-1] = -3.0
    component_negative = score_valuation(
        {"pe": _monthly_frame(negative_pe), "pb": raw["pb"], "dy": raw["dy"]},
        as_of=pd.Timestamp("2026-12-16"),
        policy=policy,
        benchmark_type="sw",
    )
    assert component_negative["score"] == 0.0
    assert component_negative["coverage"] == pytest.approx(1.0)
    assert "negative_earnings" in component_negative["flags"]

    short = score_valuation(
        {
            "pe": _monthly_frame(pe[-10:]),
            "pb": _monthly_frame(pb[-10:]),
            "dy": _monthly_frame(dy[-10:]),
        },
        as_of=pd.Timestamp("2026-12-16"),
        policy=policy,
        benchmark_type="sw",
    )
    assert short["score"] == 0.0
    assert short["coverage"] == 0.0
    assert "valuation_insufficient_history" in short["flags"]

    csi = score_valuation(
        {"pe": _monthly_frame(pe)},
        as_of=pd.Timestamp("2026-12-16"),
        policy=policy,
        benchmark_type="cs",
    )
    assert csi["coverage"] == pytest.approx(1.0)
    assert csi["score"] > 0.8


def test_trend_three_conditions_and_history() -> None:
    policy = load_advisory_policy()
    rising = score_trend(
        _monthly_frame(list(range(1, 13))),
        as_of=pd.Timestamp("2026-12-16"),
        policy=policy,
    )
    assert rising["coverage"] == pytest.approx(1.0)
    assert rising["score"] == pytest.approx(1.0)
    assert all(rising["details"]["conditions"].values())

    falling = score_trend(
        _monthly_frame(list(range(12, 0, -1))),
        as_of=pd.Timestamp("2026-12-16"),
        policy=policy,
    )
    assert falling["score"] == pytest.approx(0.0)

    short = score_trend(
        _monthly_frame(list(range(1, 7))),
        as_of=pd.Timestamp("2026-12-16"),
        policy=policy,
    )
    assert short["score"] == 0.0
    assert short["coverage"] == 0.0
    assert "trend_insufficient_history" in short["flags"]


def test_relative_strength_expanding_percentile_and_min_months() -> None:
    policy = load_advisory_policy()
    months = 40
    idx = np.arange(months)
    bench = _monthly_frame(100.0 * (1.01**idx))
    exp = _monthly_frame(100.0 * (1.02**idx))
    component = score_relative_strength(
        exp,
        bench,
        as_of=pd.Timestamp("2026-12-16"),
        policy=policy,
        benchmark_ref="000985",
    )
    assert component["coverage"] == pytest.approx(1.0)
    assert component["score"] >= 0.90
    assert component["details"]["observations"] == months - 6

    short = score_relative_strength(
        _monthly_frame(100.0 * (1.02**np.arange(20))),
        _monthly_frame(100.0 * (1.01**np.arange(20))),
        as_of=pd.Timestamp("2026-12-16"),
        policy=policy,
    )
    assert short["coverage"] == 0.0
    assert short["score"] == 0.0
    assert "relative_strength_insufficient_history" in short["flags"]

    missing_bench = score_relative_strength(
        exp,
        pd.DataFrame(),
        as_of=pd.Timestamp("2026-12-16"),
        policy=policy,
    )
    assert missing_bench["coverage"] == 0.0
    assert "relative_strength_missing" in missing_bench["flags"]


def test_flow_twenty_day_change_lag_and_missing() -> None:
    policy = load_advisory_policy()
    dates = pd.bdate_range(end="2026-12-15", periods=21)
    frame = pd.DataFrame(
        {
            "date": dates,
            "value": np.linspace(100.0, 110.0, len(dates)),
        }
    )
    component = score_flow(
        frame,
        as_of=pd.Timestamp("2026-12-16"),
        policy=policy,
        source_dataset="nt_shares",
        code="515100",
    )
    assert component["coverage"] == pytest.approx(1.0)
    assert component["score"] == pytest.approx(1.0)
    assert component["details"]["change_pct"] == pytest.approx(0.10)
    assert component["data_date"] == str(dates[-1].date())
    assert component["available_date"] == "2026-12-16"

    # as_of 等于份额观测日：date+1 尚未可用，不能使用当日份额
    lagged = score_flow(
        frame,
        as_of=pd.Timestamp("2026-12-15"),
        policy=policy,
        source_dataset="nt_shares",
        code="515100",
    )
    assert lagged["coverage"] == 0.0
    assert lagged["status"] == "insufficient_history"
    assert "flow_insufficient_history" in lagged["flags"]

    stale = score_flow(
        frame,
        as_of=pd.Timestamp("2027-01-10"),
        policy=policy,
        source_dataset="nt_shares",
        code="515100",
    )
    assert stale["coverage"] == 0.0
    assert stale["status"] == "stale"
    assert "flow_stale" in stale["flags"]

    missing = score_flow(None, as_of=pd.Timestamp("2026-12-16"), policy=policy)
    assert missing["score"] == 0.0
    assert missing["coverage"] == 0.0
    assert "flow_missing" in missing["flags"]


def test_compose_grades_and_fixed_flag_order() -> None:
    policy = load_advisory_policy()
    attention = compose_components(
        _components(
            {"valuation": 0.8, "trend": 0.8, "flow": 0.8},
            {"valuation": 1.0, "trend": 1.0, "flow": 1.0},
        ),
        policy,
    )
    assert attention["score"] == pytest.approx(0.60)
    assert attention["coverage"] == pytest.approx(0.75)
    assert attention["stance"] == "关注"

    not_now = compose_components(
        _components(
            {"valuation": 0.3, "flow": 0.3},
            {"valuation": 1.0, "flow": 1.0},
        ),
        policy,
    )
    assert not_now["score"] <= 0.40
    assert not_now["coverage"] == pytest.approx(0.50)
    assert not_now["stance"] == "暂不关注"

    insufficient = compose_components(
        _components(
            {"valuation": 0.8},
            {"valuation": 1.0},
        ),
        policy,
    )
    assert insufficient["coverage"] == pytest.approx(0.35)
    assert insufficient["stance"] == "数据不足"

    observe = compose_components(
        _components(
            {key: 0.5 for key in ("valuation", "trend", "relative_strength", "flow")},
            {key: 1.0 for key in ("valuation", "trend", "relative_strength", "flow")},
        ),
        policy,
    )
    assert observe["stance"] == "观察"

    assert sort_flags(["universe_pit_false", "flow_missing", "negative_earnings"]) == [
        "negative_earnings",
        "flow_missing",
        "universe_pit_false",
    ]


def test_vehicle_selection_sorting_and_filters() -> None:
    policy = load_advisory_policy()
    exposure = next(
        item for item in policy["exposures"] if item["id"] == "dividend_lowvol_100"
    )
    tracking = "中证红利低波动100指数"
    catalog = pd.DataFrame(
        [
            {"code": "A", "name": "A", "market": "sh", "tracking": tracking},
            {"code": "B", "name": "B", "market": "sh", "tracking": tracking},
            {"code": "C", "name": "C", "market": "sh", "tracking": tracking},
            {"code": "D", "name": "D", "market": "sh", "tracking": tracking},
            {"code": "F", "name": "F", "market": "sh", "tracking": tracking},
            {"code": "G", "name": "G", "market": "sh", "tracking": tracking},
            {"code": "H", "name": "H", "market": "sh", "tracking": tracking},
            {"code": "X", "name": "X", "market": "sh", "tracking": "其他指数"},
        ]
    )
    profiles = {
        "A": {"aum_yi": 100.0, "fee_total_pct": 0.6, "inception_date": 20200101},
        "B": {"aum_yi": 50.0, "fee_total_pct": 0.6, "inception_date": 20190101},
        "C": {"aum_yi": 50.0, "fee_total_pct": 0.5, "inception_date": 20210101},
        "D": {"aum_yi": 1.0, "fee_total_pct": 0.6, "inception_date": 20190101},
        "F": {"aum_yi": 80.0, "fee_total_pct": 0.6, "inception_date": 20261001},
        "G": {"aum_yi": 80.0, "fee_total_pct": 0.6, "inception_date": 20190101},
        "H": {"aum_yi": 80.0, "fee_total_pct": 0.6, "inception_date": 20190101},
        "X": {"aum_yi": 100.0, "fee_total_pct": 0.5, "inception_date": 20190101},
    }
    prices = {
        "A": {"price": 1.0, "price_date": "2026-12-16", "source": "quotes"},
        "B": {"price": 1.0, "price_date": "2026-12-16", "source": "quotes"},
        "C": {"price": 1.0, "price_date": "2026-12-16", "source": "quotes"},
        "D": {"price": 1.0, "price_date": "2026-12-16", "source": "quotes"},
        "F": {"price": 1.0, "price_date": "2026-12-16", "source": "quotes"},
        "G": {"price": 1.0, "price_date": "2026-11-01", "source": "quotes"},
        "X": {"price": 1.0, "price_date": "2026-12-16", "source": "quotes"},
    }
    vehicle, warnings = select_vehicles(
        exposure,
        catalog=catalog,
        profiles=profiles,
        prices=prices,
        as_of=pd.Timestamp("2026-12-16"),
        reference_date=pd.Timestamp("2026-12-16"),
        policy=policy,
    )
    assert vehicle["primary"]["code"] == "A"
    assert [item["code"] for item in vehicle["alternatives"]] == ["C", "B"]
    assert vehicle["eligible_count"] == 3
    assert vehicle["candidate_count"] == 7
    assert vehicle["rejected_reason_counts"] == {
        "aum_below_min": 1,
        "listed_days_short": 1,
        "price_missing": 1,
        "price_stale": 1,
    }
    assert vehicle["liquidity_basis"] == "aum_proxy"
    assert vehicle["liquidity_verified"] is False
    assert vehicle["primary"]["liquidity_basis"] == "aum_proxy"
    assert vehicle["primary"]["liquidity_verified"] is False
    assert warnings == []


def test_service_snapshot_contract_pit_and_cache(store, monkeypatch) -> None:
    _seed_store(store)
    config = load_config().raw
    snapshot = build_advisory_snapshot(store, as_of="2026-12-16", config=config)
    assert snapshot["schema"] == ADVISORY_SCHEMA
    assert snapshot["scope"]["produces_orders"] is False
    assert snapshot["scope"]["affects_core_weight"] is False
    assert snapshot["scope"]["enters_core_backtest"] is False
    assert snapshot["pit"]["universe_pit"] is True
    assert _forbidden_paths(snapshot) == []

    item = next(
        row for row in snapshot["items"] if row["exposure"]["id"] == "dividend_lowvol_100"
    )
    assert item["stance"] == "关注"
    assert item["coverage"] == pytest.approx(1.0)
    assert item["score"] >= 0.60
    assert item["vehicle"]["primary"]["code"] == "515100"
    assert item["components"]["flow"]["status"] == "ok"
    assert item["components"]["flow"]["details"]["source_dataset"] == "nt_shares"
    assert item["data_date"] == "2026-12-15"
    for key in ("exposure", "stance", "direction", "score", "coverage", "components", "vehicle", "reasons", "risks", "flags", "data_date"):
        assert key in item
    reason_text = "；".join(item["reasons"])
    positions = [
        reason_text.find(label)
        for label in ("估值得分", "趋势", "相对强弱得分", "资金流")
    ]
    assert all(pos >= 0 for pos in positions)
    assert positions == sorted(positions)

    # snapshot_id 排除 generated_at：手工重算应一致
    import hashlib

    clone = {k: v for k, v in snapshot.items() if k not in ("snapshot_id", "generated_at")}
    canonical = json.dumps(
        clone, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str
    ).encode("utf-8")
    assert snapshot["snapshot_id"] == hashlib.sha256(canonical).hexdigest()
    changed_generated = copy.deepcopy(snapshot)
    changed_generated["generated_at"] = "2099-01-01 00:00:00"
    clone2 = {
        k: v for k, v in changed_generated.items() if k not in ("snapshot_id", "generated_at")
    }
    assert hashlib.sha256(
        json.dumps(
            clone2, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str
        ).encode("utf-8")
    ).hexdigest() == snapshot["snapshot_id"]

    # 历史 as_of：标记 universe_pit=false 且仅作诊断；信号按 as_of 截断
    historical = build_advisory_snapshot(store, as_of="2026-11-30", config=config)
    assert historical["pit"]["universe_pit"] is False
    historical_item = next(
        row for row in historical["items"] if row["exposure"]["id"] == "dividend_lowvol_100"
    )
    assert historical_item["universe_pit"] is False
    assert historical_item["diagnostic_only"] is True
    assert "universe_pit_false" in historical_item["flags"]
    assert historical_item["components"]["valuation"]["data_date"] <= "2026-11-30"
    assert historical_item["components"]["trend"]["data_date"] <= "2026-11-30"
    assert historical_item["components"]["relative_strength"]["data_date"] <= "2026-11-30"
    assert historical_item["components"]["flow"]["data_date"] <= "2026-11-29"
    assert _forbidden_paths(historical) == []

    # 缓存 key 含 schema、建议策略指纹、核心策略指纹、as_of
    captured: list[tuple] = []

    def fake_cached_frame(key, store_arg, build, extra=()):
        captured.append(key)
        return build()

    monkeypatch.setattr(
        "compass.services.advisory.frame_cache.cached_frame", fake_cached_frame
    )
    cached = cached_advisory_snapshot(store, as_of="2026-12-16", config=config)
    assert cached["schema"] == ADVISORY_SCHEMA
    assert captured
    key = captured[-1]
    assert key[1] == ADVISORY_SCHEMA
    assert key[2] == advisory_policy_fingerprint(load_advisory_policy())
    assert key[3] == policy_fingerprint(config)
    assert key[4] == "2026-12-16"
    with pytest.raises(ValueError):
        cached_advisory_snapshot(store, as_of="2026-13-01", config=config)
    assert parse_as_of("2026-12-16") == pd.Timestamp("2026-12-16")


def test_cached_snapshot_uses_frame_cache(store) -> None:
    _seed_store(store)
    config = load_config().raw
    first = cached_advisory_snapshot(store, as_of="2026-12-16", config=config)
    second = cached_advisory_snapshot(store, as_of="2026-12-16", config=config)
    assert first is second


def test_cached_advisory_snapshot_contract_and_invalidation(store) -> None:
    _seed_store(store)
    config = load_config().raw
    first = cached_advisory_snapshot(store, as_of="2026-12-16", config=config)

    def strip_timestamps(payload: dict) -> dict:
        result = copy.deepcopy(payload)
        result.pop("generated_at", None)
        return result

    second = cached_advisory_snapshot(store, as_of="2026-12-16", config=config)
    assert second is first
    assert strip_timestamps(second) == strip_timestamps(first)
    for key in (
        "schema", "as_of", "policy_version", "advisory_policy_fingerprint",
        "core_policy_fingerprint", "scope", "pit", "summary", "warnings",
        "items", "snapshot_id", "generated_at",
    ):
        assert key in first

    # 数据库写入（ETF 概况规模变化）后缓存失效并反映新值。
    profile_date = pd.Timestamp("2026-12-16")
    store.market.upsert_series(
        "etf_profile",
        "515100",
        pd.DataFrame(
            [
                {
                    "date": profile_date,
                    "aum_yi": 75.0,
                    "fee_total_pct": 0.6,
                    "mgmt_fee_pct": 0.5,
                    "custody_fee_pct": 0.1,
                    "inception_date": 20200522,
                    "inception_scale_yi": 12.0,
                    "fund_shares_yi": 35.0,
                }
            ]
        ),
        [
            "aum_yi", "fee_total_pct", "mgmt_fee_pct", "custody_fee_pct",
            "inception_date", "inception_scale_yi", "fund_shares_yi",
        ],
        name="红利100",
    )
    after_write = cached_advisory_snapshot(store, as_of="2026-12-16", config=config)
    assert after_write is not first
    item = next(row for row in after_write["items"] if row["exposure"]["id"] == "dividend_lowvol_100")
    assert item["vehicle"]["primary"]["aum_yi"] == pytest.approx(75.0)

    # 建议策略指纹变化不能命中旧缓存。
    changed_policy = copy.deepcopy(load_advisory_policy())
    changed_policy["version"] = "1.0.1"
    after_policy = cached_advisory_snapshot(
        store, as_of="2026-12-16", config=config, policy=changed_policy
    )
    assert after_policy["policy_version"] == "1.0.1"
    assert after_policy is not after_write

    # 核心配置指纹变化不能命中旧缓存。
    changed_config = copy.deepcopy(config)
    changed_config["engine"] = {**(changed_config.get("engine") or {}), "cache_contract_probe": 1}
    after_config = cached_advisory_snapshot(store, as_of="2026-12-16", config=changed_config)
    assert after_config["core_policy_fingerprint"] == policy_fingerprint(changed_config)
    assert after_config["core_policy_fingerprint"] != after_write["core_policy_fingerprint"]


def test_api_advisory_ok_invalid_as_of_and_empty_store(tmp_path) -> None:
    seeded = Store(tmp_path / "seeded.db")
    seeded.init()
    _seed_store(seeded)
    context = AppContext(seeded, load_config())
    with TestClient(create_app(context)) as client:
        response = client.get("/api/advisory?as_of=2026-12-16")
        assert response.status_code == 200
        body = response.json()
        assert body["schema"] == ADVISORY_SCHEMA
        assert body["scope"]["produces_orders"] is False
        assert body["scope"]["affects_core_weight"] is False
        assert body["scope"]["enters_core_backtest"] is False
        assert _forbidden_paths(body) == []
        item = next(
            row for row in body["items"] if row["exposure"]["id"] == "dividend_lowvol_100"
        )
        assert item["vehicle"]["primary"]["code"] == "515100"
        for bad in ("2026-13-01", "2026-02-30", "not-a-date", ""):
            invalid = client.get(f"/api/advisory?as_of={bad}")
            assert invalid.status_code == 400, bad
            assert invalid.json()["error"]["code"] == "invalid_input"

    empty = Store(tmp_path / "empty.db")
    empty.init()
    empty_context = AppContext(empty, load_config())
    with TestClient(create_app(empty_context)) as client:
        response = client.get("/api/advisory")
        assert response.status_code == 200
        body = response.json()
        assert body["schema"] == ADVISORY_SCHEMA
        assert body["warnings"]
        assert body["items"]
        assert all(item["stance"] == "数据不足" for item in body["items"])
        assert all(item["coverage"] == 0.0 for item in body["items"])
        assert _forbidden_paths(body) == []


def test_prepare_observation_release_date_priority_after_shared_pit_refactor() -> None:
    from compass.domain.advisory import prepare_observation

    frame = pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-01-31", "2024-02-29"]),
            "value": [1.0, 2.0],
            "available_date": pd.to_datetime([pd.NaT, pd.Timestamp("2024-03-05")]),
            "release_date": pd.to_datetime(["2024-02-05", "2024-03-01"]),
        }
    )
    obs = prepare_observation(frame, as_of=pd.Timestamp("2024-03-04"))
    assert list(obs["date"]) == [pd.Timestamp("2024-01-31")]
    assert obs["available_date"].iloc[0] == pd.Timestamp("2024-02-05")
