from __future__ import annotations

import gzip
import json
import logging
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from compass.domain.fund_reports import disclosure_deadline
from compass.domain.pit import (
    aggregate_to_monthly,
    align_pit,
    align_pit_fresh,
    available_date_for,
    fund_report_available_date,
    month_completed,
    normalize_observations,
)

ROOT = Path(__file__).resolve().parents[1]
GOLDEN_DIR = ROOT / "tests" / "golden" / "p0_2"


# ---------------------------------------------------------------------------
# available_date_for / normalize_observations


def test_available_date_for_priority_lag_once_and_date_only() -> None:
    date = pd.Series(pd.to_datetime(["2024-01-31", "2024-02-29"]))
    available = pd.Series(pd.to_datetime(["2024-02-05", pd.NaT]))
    release = pd.Series(pd.to_datetime(["2024-02-01", "2024-03-05"]))

    # available_date 优先；为 NaT 时回退 release_date；lag_days 只叠加一次
    resolved = available_date_for(
        date, available_date=available, release_date=release, lag_days=2
    )
    assert list(resolved) == [
        pd.Timestamp("2024-02-07"),
        pd.Timestamp("2024-03-07"),
    ]

    # priority 为空：忽略 available/release，等价于 date + lag（建议层份额口径）
    date_only = available_date_for(
        date, available_date=available, release_date=release, priority=(), lag_days=1
    )
    assert list(date_only) == [pd.Timestamp("2024-02-01"), pd.Timestamp("2024-03-01")]

    # 标量输入
    scalar = available_date_for(
        pd.Timestamp("2024-01-31"),
        available_date=pd.NaT,
        release_date=pd.Timestamp("2024-02-05"),
    )
    assert scalar == pd.Timestamp("2024-02-05")


def test_normalize_observations_pit_cutoff_and_lag_applied_once() -> None:
    frame = pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-01-31", "2024-02-29", "2024-03-31"]),
            "value": [1.0, 2.0, 3.0],
            "available_date": pd.to_datetime(["2024-02-05", "2024-03-05", "2024-04-05"]),
            "release_date": pd.to_datetime(["2024-02-01", "2024-03-01", "2024-04-01"]),
        }
    )
    # 未来观测（date > as_of）与 date <= as_of < available_date 都必须排除
    out = normalize_observations(frame, as_of="2024-02-29", lag_days=0)
    assert list(out["date"]) == [pd.Timestamp("2024-01-31")]
    assert out["value"].tolist() == [pytest.approx(1.0)]

    # lag_days 只叠加一次：available_date 2/5 + 2 天 = 2/7
    lagged = normalize_observations(frame.iloc[[0]], lag_days=2)
    assert lagged["available_date"].iloc[0] == pd.Timestamp("2024-02-07")


def test_normalize_observations_business_key_dedup_and_conflicts(caplog) -> None:
    frame = pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-01-31", "2024-01-31", "2024-01-31", "2024-02-29"]),
            "value": [10.0, 5.0, 7.0, 2.0],
            "available_date": pd.to_datetime(
                ["2024-02-01", "2024-02-05", "2024-02-05", "2024-03-05"]
            ),
        }
    )
    caplog.set_level(logging.WARNING, logger="compass.domain.pit")
    out = normalize_observations(frame, as_of="2024-03-31", log_conflicts=True)
    # 同业务键保留可用日最新；同业务键同可用日冲突保留输入最后一条（7.0）
    assert len(out) == 2
    jan = out[out["date"] == pd.Timestamp("2024-01-31")].iloc[0]
    assert jan["value"] == pytest.approx(7.0)
    assert jan["available_date"] == pd.Timestamp("2024-02-05")
    assert any("冲突" in record.message for record in caplog.records)

    # 冲突策略可配：error 抛错；keep_first 保留第一条
    conflict = frame.iloc[[1, 2]]
    with pytest.raises(ValueError, match="冲突"):
        normalize_observations(conflict, conflict_policy="error")
    first = normalize_observations(conflict, conflict_policy="keep_first")
    assert first["value"].iloc[0] == pytest.approx(5.0)

    # 业务键包含额外列时，同一天不同 ref/field 不应互相覆盖
    multi = pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-01-31", "2024-01-31"]),
            "value": [1.0, 2.0],
            "available_date": pd.to_datetime(["2024-02-05", "2024-02-05"]),
            "ref": ["all_a", "all_b"],
            "field": ["pb_median", "pb_median"],
        }
    )
    kept = normalize_observations(
        multi,
        extra_columns=("ref", "field"),
        dedup_key=("date", "ref", "field"),
    )
    assert len(kept) == 2
    assert set(kept["ref"]) == {"all_a", "all_b"}


# ---------------------------------------------------------------------------
# month_completed


def test_month_completed_natural_month_end_and_current_period() -> None:
    assert month_completed(
        pd.Timestamp("2024-02-29"), pd.Timestamp("2024-02-29"), strategy="natural_month_end"
    )
    assert not month_completed(
        pd.Timestamp("2024-02-29"), pd.Timestamp("2024-02-28"), strategy="natural_month_end"
    )
    # 质量层口径：即使 as_of 正好是月末，当前自然月仍排除
    assert not month_completed(
        pd.Timestamp("2024-02-29"),
        pd.Timestamp("2024-02-29"),
        strategy="exclude_current_period",
    )
    assert month_completed(
        pd.Timestamp("2024-02-29"),
        pd.Timestamp("2024-03-01"),
        strategy="exclude_current_period",
    )


def test_month_completed_last_trading_day_weekend_spring_and_national_day() -> None:
    # 月末周末：2024-03-31 周日，最后交易日 3/29
    weekend_calendar = [pd.Timestamp("2024-03-01"), pd.Timestamp("2024-03-29")]
    assert month_completed(
        pd.Timestamp("2024-03-31"),
        pd.Timestamp("2024-03-29"),
        weekend_calendar,
        strategy="last_trading_day",
    )
    assert not month_completed(
        pd.Timestamp("2024-03-31"),
        pd.Timestamp("2024-03-28"),
        weekend_calendar,
        strategy="last_trading_day",
    )

    # 春节：2025-01-27 是春节前最后交易日，下一交易日 2/5 已跨月
    spring_calendar = [
        pd.Timestamp("2025-01-02"),
        pd.Timestamp("2025-01-27"),
        pd.Timestamp("2025-02-05"),
    ]
    assert month_completed(
        pd.Timestamp("2025-01-31"),
        pd.Timestamp("2025-01-27"),
        spring_calendar,
        strategy="last_trading_day",
    )
    # 日历只到 1/27：用节假日/工作日规则回退到春节前最后交易日 1/27
    assert month_completed(
        pd.Timestamp("2025-01-31"),
        pd.Timestamp("2025-01-27"),
        [pd.Timestamp("2025-01-02"), pd.Timestamp("2025-01-27")],
        strategy="last_trading_day",
    )
    assert not month_completed(
        pd.Timestamp("2025-01-31"),
        pd.Timestamp("2025-01-26"),
        [pd.Timestamp("2025-01-02"), pd.Timestamp("2025-01-27")],
        strategy="last_trading_day",
    )

    # 国庆：9/30 为节前最后交易日，下一交易日 10/9 已跨月
    national_calendar = [
        pd.Timestamp("2025-09-29"),
        pd.Timestamp("2025-09-30"),
        pd.Timestamp("2025-10-09"),
    ]
    assert month_completed(
        pd.Timestamp("2025-09-30"),
        pd.Timestamp("2025-09-30"),
        national_calendar,
        strategy="last_trading_day",
    )
    assert not month_completed(
        pd.Timestamp("2025-09-30"),
        pd.Timestamp("2025-09-29"),
        national_calendar,
        strategy="last_trading_day",
    )


def test_month_completed_sparse_calendar() -> None:
    # 稀疏日历：10/30 是 10 月最后交易日，下一交易日 11/2 已落入下月
    calendar = [pd.Timestamp("2026-10-30"), pd.Timestamp("2026-11-02")]
    assert month_completed(
        pd.Timestamp("2026-10-31"),
        pd.Timestamp("2026-10-30"),
        calendar,
        strategy="sparse_calendar",
    )
    assert not month_completed(
        pd.Timestamp("2026-10-31"),
        pd.Timestamp("2026-10-29"),
        calendar,
        strategy="sparse_calendar",
    )
    # 无日历且未到自然月末：不能判定完成
    assert not month_completed(
        pd.Timestamp("2026-10-31"),
        pd.Timestamp("2026-10-30"),
        None,
        strategy="sparse_calendar",
    )
    assert not month_completed(
        pd.Timestamp("2026-10-31"),
        pd.Timestamp("2026-10-30"),
        [],
        strategy="sparse_calendar",
    )
    # as_of 已到自然月末：直接完成
    assert month_completed(
        pd.Timestamp("2026-10-31"),
        pd.Timestamp("2026-10-31"),
        None,
        strategy="sparse_calendar",
    )


# ---------------------------------------------------------------------------
# aggregate_to_monthly


def _daily_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": pd.to_datetime(
                ["2024-01-10", "2024-01-31", "2024-02-05", "2024-02-15", "2024-03-15"]
            ),
            "value": [1.0, 2.0, 3.0, 4.0, 99.0],
            "release_date": pd.to_datetime(
                ["2024-01-11", "2024-02-01", "2024-02-06", "2024-02-16", "2024-03-16"]
            ),
        }
    )


def test_aggregate_to_monthly_sum_last_and_pit_truncation() -> None:
    frame = _daily_frame()
    summed = aggregate_to_monthly(
        frame,
        agg="sum",
        as_of="2024-02-20",
        drop_provisional=False,
        month_strategy="last_trading_day",
        pit_filter="date_and_available",
        include_provisional=True,
    )
    assert list(summed["date"]) == [pd.Timestamp("2024-01-31"), pd.Timestamp("2024-02-29")]
    assert summed["value"].tolist() == [pytest.approx(3.0), pytest.approx(7.0)]
    assert summed["available_date"].tolist() == [
        pd.Timestamp("2024-02-01"),
        pd.Timestamp("2024-02-16"),
    ]
    assert summed["provisional"].tolist() == [False, True]

    # 默认排除未完成月；未来月直接截断
    complete = aggregate_to_monthly(
        frame, agg="sum", as_of="2024-02-20", month_strategy="last_trading_day"
    )
    assert list(complete["date"]) == [pd.Timestamp("2024-01-31")]

    # date <= as_of < available_date 的观测在聚合前被排除
    late = frame.copy()
    late.loc[len(late)] = [pd.Timestamp("2024-01-25"), 100.0, pd.Timestamp("2024-02-25")]
    cut = aggregate_to_monthly(
        late, agg="sum", as_of="2024-02-20", month_strategy="last_trading_day"
    )
    assert cut["value"].tolist() == [pytest.approx(3.0)]

    # last：取月内最后一条观测；month_date 控制输出自然月末还是观测日
    last_obs = aggregate_to_monthly(
        frame,
        agg="last",
        as_of="2024-02-29",
        month_strategy="last_trading_day",
        month_date="observation",
    )
    assert list(last_obs["date"]) == [pd.Timestamp("2024-01-31"), pd.Timestamp("2024-02-15")]
    assert last_obs["value"].tolist() == [pytest.approx(2.0), pytest.approx(4.0)]
    assert last_obs["available_date"].tolist() == [
        pd.Timestamp("2024-02-01"),
        pd.Timestamp("2024-02-16"),
    ]
    last_month = aggregate_to_monthly(
        frame,
        agg="last",
        as_of="2024-02-29",
        month_strategy="last_trading_day",
        month_date="month_end",
    )
    assert list(last_month["date"]) == [pd.Timestamp("2024-01-31"), pd.Timestamp("2024-02-29")]


def test_aggregate_to_monthly_quality_policy_only_excludes_current_month() -> None:
    # 质量层口径：不按 available_date 截断；仅排除当前自然月（月末当天也排除）
    frame = pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-01-10", "2024-02-10"]),
            "value": [1.0, 2.0],
            "release_date": pd.to_datetime(["2024-03-01", "2024-03-01"]),
        }
    )
    out = aggregate_to_monthly(
        frame,
        agg="sum",
        as_of="2024-02-29",
        month_strategy="exclude_current_period",
        pit_filter="date_only",
    )
    assert list(out["date"]) == [pd.Timestamp("2024-01-31")]
    assert out["value"].tolist() == [pytest.approx(1.0)]
    assert out["available_date"].tolist() == [pd.Timestamp("2024-03-01")]

    # 对比：严格自然月末在 2/29 当天会认为 2 月已完成
    natural = aggregate_to_monthly(
        frame,
        agg="sum",
        as_of="2024-02-29",
        month_strategy="natural_month_end",
        pit_filter="date_only",
    )
    assert list(natural["date"]) == [pd.Timestamp("2024-01-31"), pd.Timestamp("2024-02-29")]


# ---------------------------------------------------------------------------
# align_pit / align_pit_fresh


def test_align_pit_uses_available_date_and_marks_fresh() -> None:
    obs = pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-01-31", "2024-02-29"]),
            "value": [10.0, 20.0],
            "available_date": pd.to_datetime(["2024-02-05", "2024-03-05"]),
        }
    )
    calendar = pd.DatetimeIndex(
        pd.to_datetime(["2024-02-05", "2024-02-29", "2024-03-05", "2024-04-05"])
    )
    values, fresh = align_pit_fresh(obs, calendar, max_age_days=40)
    assert values.tolist() == [pytest.approx(10.0), pytest.approx(10.0), pytest.approx(20.0), pytest.approx(20.0)]
    assert fresh.tolist() == [True, False, True, False]
    assert align_pit(obs, calendar, max_age_days=40).tolist() == values.tolist()
    # 超龄后不得前向填充
    stale = align_pit(obs, calendar, max_age_days=30)
    assert pd.isna(stale.iloc[-1])


# ---------------------------------------------------------------------------
# 基金报告期披露截止日 / 建议层份额 date+lag 与 release_date


def test_fund_report_available_date_reuses_disclosure_deadline() -> None:
    cases = [
        date(2025, 12, 31),
        date(2026, 6, 30),
        date(2026, 3, 31),
        date(2026, 9, 30),
        date(2026, 5, 15),
    ]
    for period in cases:
        assert fund_report_available_date(period) == pd.Timestamp(disclosure_deadline(period))
    assert fund_report_available_date(date(2025, 12, 31)) == pd.Timestamp("2026-03-31")
    assert fund_report_available_date(date(2026, 6, 30)) == pd.Timestamp("2026-08-31")
    assert fund_report_available_date(date(2026, 3, 31)) == pd.Timestamp("2026-04-25")
    assert fund_report_available_date(date(2026, 9, 30)) == pd.Timestamp("2026-10-28")
    assert fund_report_available_date(date(2026, 5, 15)) == pd.Timestamp(
        date(2026, 5, 15) + timedelta(days=120)
    )


def test_advisory_share_flow_ignores_release_date_and_uses_date_plus_lag() -> None:
    from compass.domain.advisory import load_advisory_policy, score_flow

    policy = load_advisory_policy()
    dates = pd.bdate_range(end="2026-12-15", periods=21)
    frame = pd.DataFrame(
        {
            "date": dates,
            "shares": np.linspace(100.0, 110.0, len(dates)),
            # 份额口径忽略 release_date/available_date，只按 date+1 可用
            "release_date": pd.Timestamp("2026-12-25"),
            "available_date": pd.Timestamp("2026-12-25"),
        }
    )
    component = score_flow(
        frame,
        as_of=pd.Timestamp("2026-12-16"),
        policy=policy,
        source_dataset="nt_shares",
        code="515100",
    )
    assert component["status"] == "ok"
    assert component["coverage"] == pytest.approx(1.0)
    assert component["data_date"] == str(dates[-1].date())
    assert component["available_date"] == "2026-12-16"
    # as_of 等于最新观测日：date+1 尚未可用
    lagged = score_flow(
        frame,
        as_of=pd.Timestamp("2026-12-15"),
        policy=policy,
        source_dataset="nt_shares",
        code="515100",
    )
    assert lagged["coverage"] == 0.0
    assert lagged["status"] == "insufficient_history"


# ---------------------------------------------------------------------------
# Golden 对比：重构前后输出逐字段一致（仅忽略 generated_at 时间戳）


def _compare_json(before, after, path: str = "") -> list[str]:
    diffs: list[str] = []
    if isinstance(before, dict) and isinstance(after, dict):
        for key in sorted(set(before) | set(after)):
            if key == "generated_at":
                continue
            if key not in before:
                diffs.append(f"{path}/{key}: 仅重构后存在")
            elif key not in after:
                diffs.append(f"{path}/{key}: 仅重构前存在")
            else:
                diffs.extend(_compare_json(before[key], after[key], f"{path}/{key}"))
        return diffs
    if isinstance(before, list) and isinstance(after, list):
        if len(before) != len(after):
            diffs.append(f"{path}: 长度 {len(before)} != {len(after)}")
        for idx, (left, right) in enumerate(zip(before, after, strict=False)):
            diffs.extend(_compare_json(left, right, f"{path}[{idx}]"))
        return diffs
    if isinstance(before, (int, float)) and isinstance(after, (int, float)):
        if float(before) != float(after):
            diffs.append(f"{path}: {before!r} != {after!r}")
        return diffs
    if before != after:
        diffs.append(f"{path}: {before!r} != {after!r}")
    return diffs


def _load_golden(name: str):
    with gzip.open(GOLDEN_DIR / f"{name}.json.gz", "rt", encoding="utf-8") as handle:
        return json.load(handle)


@pytest.mark.skipif(
    not (ROOT / "data" / "compass.db").exists(),
    reason="缺少 data/compass.db，跳过 r3 黄金快照对比",
)
def test_golden_outputs_match_pre_refactor_snapshots() -> None:
    from compass.config import load_config
    from compass.domain.serialization import clean_json
    from compass.services.advisory import build_advisory_snapshot
    from compass.services.data_quality import assess_data_quality
    from compass.services.decision import build_decision_snapshot
    from compass.services.flows import margin_view, national_team_view
    from compass.services.flows_fund import fund_industry_view, fund_position_view
    from compass.storage.repositories import Store

    store = Store(ROOT / "data" / "compass.db", readonly=True)
    config = load_config()
    now = datetime(2026, 12, 17, 12, 0)
    builders = {
        "decision_default": lambda: build_decision_snapshot(store),
        "decision_2025-12-31": lambda: build_decision_snapshot(store, as_of="2025-12-31"),
        "advisory_default": lambda: build_advisory_snapshot(store),
        "advisory_2025-12-31": lambda: build_advisory_snapshot(store, as_of="2025-12-31"),
        "data_quality_2026-12-17": lambda: assess_data_quality(store, config, now=now),
        "national_team_2025-12-31": lambda: national_team_view(
            store, config, as_of="2025-12-31"
        ),
        "margin_default": lambda: margin_view(store),
        "fund_position_2025-12-31": lambda: fund_position_view(
            store, config, as_of="2025-12-31"
        ),
        "fund_industry_2025-12-31": lambda: fund_industry_view(
            store, config, as_of="2025-12-31"
        ),
    }
    failures: list[str] = []
    for name, builder in builders.items():
        current = json.loads(json.dumps(clean_json(builder()), ensure_ascii=False))
        diffs = _compare_json(_load_golden(name), current)
        if diffs:
            failures.append(f"{name}: " + "; ".join(diffs[:5]))
    assert failures == [], "重构前后输出不一致：\n" + "\n".join(failures)
