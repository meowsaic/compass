"""PIT（point-in-time）共享模块：时点对齐、月度完成判定与聚合。

本模块是纯 domain 代码，不依赖 storage/services/config。各链路的既有语义差异
（available 优先级、lag_days、去重/冲突策略、月份完成策略、聚合方式）通过显式
参数表达，不强行收敛口径，保证重构前后输出等价。
"""
from __future__ import annotations

import bisect
import logging
import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from compass.domain.fund_reports import disclosure_deadline

logger = logging.getLogger(__name__)

OBSERVATION_COLUMNS = ["date", "value", "available_date"]

# 最小中国 A 股节假日表（覆盖近年春节/国庆等跨月末假期）；库内交易日历优先。
CN_MARKET_HOLIDAY_RANGES = (
    ("2024-01-01", "2024-01-01"),
    ("2024-02-09", "2024-02-17"),
    ("2024-04-04", "2024-04-06"),
    ("2024-05-01", "2024-05-05"),
    ("2024-06-08", "2024-06-10"),
    ("2024-09-15", "2024-09-17"),
    ("2024-10-01", "2024-10-07"),
    ("2025-01-01", "2025-01-01"),
    ("2025-01-28", "2025-02-04"),
    ("2025-04-04", "2025-04-06"),
    ("2025-05-01", "2025-05-05"),
    ("2025-05-31", "2025-06-02"),
    ("2025-10-01", "2025-10-08"),
    ("2026-01-01", "2026-01-03"),
    ("2026-02-15", "2026-02-23"),
    ("2026-04-04", "2026-04-06"),
    ("2026-05-01", "2026-05-05"),
    ("2026-06-19", "2026-06-21"),
    ("2026-09-25", "2026-09-27"),
    ("2026-10-01", "2026-10-07"),
)


def _expand_holiday_ranges(ranges: Sequence[tuple[str, str]]) -> frozenset[pd.Timestamp]:
    days: set[pd.Timestamp] = set()
    for start, end in ranges:
        days.update(pd.Timestamp(day).normalize() for day in pd.date_range(start, end, freq="D"))
    return frozenset(days)


CN_MARKET_HOLIDAYS = _expand_holiday_ranges(CN_MARKET_HOLIDAY_RANGES)

_CALENDAR_CACHE: dict[int, tuple[object, list[pd.Timestamp]]] = {}


def normalize_trading_dates(
    trading_dates: list[pd.Timestamp] | tuple[pd.Timestamp, ...] | pd.DatetimeIndex | None,
) -> list[pd.Timestamp] | None:
    """交易日历归一化（去重升序）；None 保持 None，空列表返回 []。"""
    if trading_dates is None:
        return None
    cache_key = id(trading_dates)
    cached = _CALENDAR_CACHE.get(cache_key)
    if cached is not None and cached[0] is trading_dates:
        return cached[1]
    values = list(trading_dates)
    if not values:
        result: list[pd.Timestamp] = []
    else:
        parsed = pd.DatetimeIndex(pd.to_datetime(values, errors="coerce")).normalize()
        result = sorted(set(parsed[parsed.notna()]))
    if len(_CALENDAR_CACHE) >= 8:
        _CALENDAR_CACHE.clear()
    _CALENDAR_CACHE[cache_key] = (trading_dates, result)
    return result


def last_trading_day_fallback(
    month_end: pd.Timestamp,
    holidays: frozenset[pd.Timestamp] | None = None,
) -> pd.Timestamp:
    """自然月末往前回退到工作日/非节假日（中国节假日表）。"""
    holiday_set = CN_MARKET_HOLIDAYS if holidays is None else holidays
    cursor = pd.Timestamp(month_end).normalize()
    while cursor.weekday() >= 5 or cursor in holiday_set:
        cursor -= pd.Timedelta(days=1)
    return cursor


def _scalar_like(value: Any) -> bool:
    return not isinstance(value, (pd.Series, pd.Index, list, tuple, np.ndarray))


def available_date_for(
    dates: Any,
    *,
    available_date: Any = None,
    release_date: Any = None,
    priority: Sequence[str] = ("available_date", "release_date"),
    lag_days: int = 0,
    fallback_to_date: bool = True,
    normalize_day: bool = False,
) -> Any:
    """按 priority 取可用日，缺失回退观测日，最后统一叠加一次 lag_days。

    - priority 默认 ``("available_date", "release_date")``：available_date 优先，
      为 NaT/缺失时回退 release_date，仍缺失再回退 date。
    - priority 为空时等价于 ``date + lag_days``（如建议层份额口径，忽略发布日字段）。
    - 支持标量或 Series/Index/数组；输入为 Series 时返回同索引 Series。
    """
    scalar = _scalar_like(dates)
    if scalar:
        parsed_date = pd.to_datetime(dates, errors="coerce")
        resolved: Any = pd.NaT
        sources = {"available_date": available_date, "release_date": release_date}
        for name in priority:
            if name not in sources:
                continue
            value = sources[name]
            if value is None:
                continue
            parsed = pd.to_datetime(value, errors="coerce")
            if pd.isna(resolved) and pd.notna(parsed):
                resolved = parsed
        if pd.isna(resolved) and fallback_to_date:
            resolved = parsed_date
        if pd.notna(resolved):
            resolved = pd.Timestamp(resolved)
            if normalize_day:
                resolved = resolved.normalize()
            resolved = resolved + pd.Timedelta(days=int(lag_days))
        return resolved

    date_series = dates if isinstance(dates, pd.Series) else pd.Series(pd.to_datetime(dates, errors="coerce"))
    date_series = pd.to_datetime(date_series, errors="coerce")
    target_dtype = date_series.dtype
    resolved_series = pd.Series(pd.NaT, index=date_series.index, dtype=target_dtype)
    sources = {"available_date": available_date, "release_date": release_date}
    for name in priority:
        if name not in sources:
            continue
        value = sources[name]
        if value is None:
            continue
        parsed = pd.to_datetime(value, errors="coerce")
        if isinstance(parsed, pd.Series):
            if not parsed.index.equals(date_series.index):
                parsed = parsed.reindex(date_series.index)
        else:
            parsed = pd.Series(parsed, index=date_series.index)
        if parsed.dtype != target_dtype:
            parsed = parsed.astype(target_dtype)
        resolved_series = resolved_series.fillna(parsed)
    if fallback_to_date:
        resolved_series = resolved_series.fillna(date_series)
    if normalize_day:
        resolved_series = resolved_series.dt.normalize()
    return resolved_series + pd.Timedelta(days=int(lag_days))


def normalize_observations(
    frame: pd.DataFrame | None,
    *,
    as_of: Any = None,
    field: str | None = None,
    value_column: str | None = None,
    auto_value_column: bool = False,
    allow_index_date: bool = False,
    require_value_column: bool = False,
    allow_shares_fallback: bool = True,
    available_priority: Sequence[str] = ("available_date", "release_date"),
    lag_days: int = 0,
    normalize_day: bool = False,
    scale: float = 1.0,
    drop_nonfinite: bool = True,
    value_dtype: str | None = None,
    extra_columns: Sequence[str] = (),
    dedup_key: Sequence[str] | None = ("date",),
    dedup: str = "last",
    conflict_policy: str = "keep_last",
    log_conflicts: bool = False,
    conflict_logger: logging.Logger | None = None,
    sort_by: Sequence[str] = ("date", "available_date"),
    sort_kind: str = "mergesort",
    filter_as_of: bool = True,
) -> pd.DataFrame:
    """统一观测为 date/value/available_date，并做 PIT 截断、去重与冲突处理。

    - available_date 与 release_date 的优先级由 ``available_priority`` 显式指定；
      ``lag_days`` 只在 available_date_for 中叠加一次。
    - ``dedup``: ``"last"`` / ``"first"`` / ``"none"``，按 ``dedup_key`` 业务键去重。
    - ``conflict_policy``: ``"keep_last"`` / ``"keep_first"`` / ``"error"``；
      同业务键同可用日出现不同值且 ``log_conflicts=True`` 时记录警告。
    - ``as_of`` 给定时同时要求 ``date <= as_of`` 且 ``available_date <= as_of``。
    """
    base_cols = list(OBSERVATION_COLUMNS)
    if frame is None or frame.empty:
        return pd.DataFrame(columns=base_cols)
    work = frame.copy()
    if field and "field" in work.columns:
        work = work[work["field"].astype(str) == str(field)]
        if work.empty:
            return pd.DataFrame(columns=base_cols)
    if require_value_column and "value" not in work.columns:
        return pd.DataFrame(columns=base_cols)
    if "value" not in work.columns:
        if value_column and value_column in work.columns:
            work = work.rename(columns={value_column: "value"})
        elif field and field in work.columns:
            work = work.rename(columns={field: "value"})
        elif allow_shares_fallback and "shares" in work.columns:
            work = work.rename(columns={"shares": "value"})
        elif auto_value_column:
            candidates = [
                col for col in work.columns if col not in {"date", "value", "available_date", "release_date"}
            ]
            if not candidates:
                return pd.DataFrame(columns=base_cols)
            work = work.rename(columns={candidates[0]: "value"})
        else:
            return pd.DataFrame(columns=base_cols)
    if "date" not in work.columns:
        if allow_index_date:
            work = work.reset_index().rename(columns={work.index.name or "index": "date"})
        else:
            return pd.DataFrame(columns=base_cols)

    extra_present = [col for col in extra_columns if col in work.columns]
    out_cols = base_cols + extra_present
    dates = pd.to_datetime(work["date"], errors="coerce")
    values = pd.to_numeric(work["value"], errors="coerce")
    if value_dtype:
        values = values.astype(value_dtype)
    available = available_date_for(
        dates,
        available_date=work["available_date"] if "available_date" in work.columns else None,
        release_date=work["release_date"] if "release_date" in work.columns else None,
        priority=available_priority,
        lag_days=lag_days,
        fallback_to_date=True,
        normalize_day=normalize_day,
    )
    if normalize_day:
        dates = dates.dt.normalize()
    out = pd.DataFrame(
        {
            "date": dates,
            "value": values,
            "available_date": available,
        }
    )
    for col in extra_present:
        out[col] = work[col]
    if drop_nonfinite:
        out = out.replace([np.inf, -np.inf], np.nan)
    out = out.dropna(subset=["date", "available_date", "value"])
    if not math.isclose(scale, 1.0):
        out["value"] = out["value"] * float(scale)
    if as_of is not None and filter_as_of:
        cutoff = pd.Timestamp(as_of).normalize()
        out = out[(out["date"] <= cutoff) & (out["available_date"] <= cutoff)]
    if out.empty:
        return pd.DataFrame(columns=out_cols)

    sort_cols = [col for col in sort_by if col in out.columns]
    if sort_cols:
        out = out.sort_values(sort_cols, kind=sort_kind)

    if dedup != "none" and dedup_key:
        keys = [col for col in dedup_key if col in out.columns]
        if keys:
            conflict_subset = [*keys, "available_date"]
            mask = out.duplicated(subset=conflict_subset, keep=False)
            if bool(mask.any()):
                conflict_groups = 0
                for _key, group in out.loc[mask].groupby(conflict_subset, dropna=False):
                    if group["value"].nunique(dropna=False) > 1:
                        conflict_groups += 1
                if conflict_groups:
                    if conflict_policy == "error":
                        raise ValueError(
                            f"观测存在同业务键同可用日的冲突值（{conflict_groups} 组）"
                        )
                    if log_conflicts:
                        (conflict_logger or logger).warning(
                            "观测存在同业务键同可用日的冲突值，已按输入顺序保留最后一条（%d 组）",
                            conflict_groups,
                        )
            keep = "first" if (dedup == "first" or conflict_policy == "keep_first") else "last"
            out = out.drop_duplicates(subset=keys, keep=keep)
    return out[out_cols].reset_index(drop=True)


def _month_completed_in_calendar(
    end: pd.Timestamp,
    cutoff: pd.Timestamp,
    calendar: list[pd.Timestamp],
) -> bool:
    if not calendar:
        return False
    month_start = end.replace(day=1)
    next_month = month_start + pd.DateOffset(months=1)
    left = bisect.bisect_left(calendar, month_start)
    right = bisect.bisect_left(calendar, next_month)
    if right > left and calendar[right - 1] > cutoff:
        return False
    future_index = bisect.bisect_right(calendar, cutoff)
    if future_index < len(calendar):
        return calendar[future_index] > end
    return False


def month_completed(
    month_end: pd.Timestamp,
    as_of: pd.Timestamp,
    trading_dates: list[pd.Timestamp] | tuple[pd.Timestamp, ...] | pd.DatetimeIndex | None = None,
    *,
    strategy: str = "sparse_calendar",
    holidays: frozenset[pd.Timestamp] | None = None,
) -> bool:
    """判断某月是否已经走完；用 bisect 在交易日历上判定。

    strategy:
    - ``"sparse_calendar"``：建议层口径。as_of >= 自然月末直接算完成；否则依赖
      交易日历（稀疏事件数据不要求月末当天有观测），无日历或日历无法判定返回 False。
    - ``"last_trading_day"``：决策层口径。优先交易日历；日历只到 as_of 或为空时，
      用节假日/工作日规则回退到本月最后交易日（春节/国庆跨月末）。
    - ``"natural_month_end"``：严格自然月末，仅 as_of >= 自然月末算完成。
    - ``"exclude_current_period"``：质量层口径，只认早于 as_of 所属自然月的月份
      （即使 as_of 正好是月末，当前自然月仍排除）。
    """
    end = pd.Timestamp(month_end).normalize()
    cutoff = pd.Timestamp(as_of).normalize()
    if strategy == "natural_month_end":
        return bool(cutoff >= end)
    if strategy == "exclude_current_period":
        return bool(cutoff.to_period("M") > end.to_period("M"))
    if strategy not in ("sparse_calendar", "last_trading_day"):
        raise ValueError(f"未知月份完成策略：{strategy}")
    if strategy == "sparse_calendar":
        if cutoff >= end:
            return True
        if trading_dates is None:
            return False
        calendar = normalize_trading_dates(trading_dates) or []
        return _month_completed_in_calendar(end, cutoff, calendar)

    calendar = normalize_trading_dates(trading_dates) or []
    month_start = end.replace(day=1)
    next_month = month_start + pd.DateOffset(months=1)
    left = bisect.bisect_left(calendar, month_start)
    right = bisect.bisect_left(calendar, next_month)
    if right > left:
        if calendar[right - 1] > cutoff:
            return False
        future_index = bisect.bisect_right(calendar, cutoff)
        if future_index < len(calendar):
            # 下一个交易日已落到下个月，说明本月最后交易日已经过去（如春节前最后交易日）
            return bool(calendar[future_index] > end)
        if cutoff >= end:
            return True
        # 日历只到 as_of 为止：用节假日/工作日规则判断本月是否已走完
        return bool(cutoff >= last_trading_day_fallback(end, holidays))
    return bool(cutoff >= last_trading_day_fallback(end, holidays))


def aggregate_to_monthly(
    frame: pd.DataFrame | None,
    *,
    agg: str = "last",
    as_of: Any = None,
    drop_provisional: bool = True,
    trading_dates: list[pd.Timestamp] | tuple[pd.Timestamp, ...] | pd.DatetimeIndex | None = None,
    month_strategy: str = "sparse_calendar",
    pit_filter: str = "date_and_available",
    field: str | None = None,
    available_priority: Sequence[str] = ("available_date", "release_date"),
    lag_days: int = 0,
    normalize_day: bool = False,
    scale: float = 1.0,
    drop_nonfinite: bool = False,
    value_dtype: str | None = None,
    require_value_column: bool = False,
    dedup_key: Sequence[str] | None = None,
    dedup: str = "none",
    conflict_policy: str = "keep_last",
    log_conflicts: bool = False,
    conflict_logger: logging.Logger | None = None,
    sort_by: Sequence[str] = ("date", "available_date"),
    sort_kind: str = "mergesort",
    month_date: str = "month_end",
    include_provisional: bool = False,
    holidays: frozenset[pd.Timestamp] | None = None,
) -> pd.DataFrame:
    """把日/月观测聚合为月频。

    - ``agg``：``"last"`` 取月内最后一条观测（按 date/available_date 排序）；
      ``"sum"`` 求和并把 available_date 取月内最大值。
    - ``as_of`` 截断：始终要求 date <= as_of；``pit_filter="date_and_available"``
      时同时要求 available_date <= as_of（as_of 为 None 时不按可用日截断）。
    - 未完成月用 ``month_completed(strategy=month_strategy)`` 判定，默认排除；
      ``include_provisional=True`` 时输出 provisional 列。
    - ``month_date="observation"`` 保留月内最后一条观测的实际日期（建议层月线口径），
      默认 ``"month_end"`` 输出自然月末标签。
    """
    if agg not in ("last", "sum"):
        raise ValueError(f"未知月度聚合方式：{agg}")
    base_cols = list(OBSERVATION_COLUMNS)
    out_cols = base_cols + (["provisional"] if include_provisional else [])
    if frame is None or frame.empty:
        return pd.DataFrame(columns=out_cols)
    obs = normalize_observations(
        frame,
        as_of=None,
        field=field,
        available_priority=available_priority,
        lag_days=lag_days,
        normalize_day=normalize_day,
        scale=scale,
        drop_nonfinite=drop_nonfinite,
        value_dtype=value_dtype,
        require_value_column=require_value_column,
        dedup_key=dedup_key,
        dedup=dedup,
        conflict_policy=conflict_policy,
        log_conflicts=log_conflicts,
        conflict_logger=conflict_logger,
        sort_by=sort_by,
        sort_kind=sort_kind,
        filter_as_of=False,
    )
    if obs.empty:
        return pd.DataFrame(columns=out_cols)
    reference = (
        pd.Timestamp(as_of).normalize()
        if as_of is not None
        else pd.Timestamp(obs["date"].max()).normalize()
    )
    work = obs[obs["date"] <= reference]
    if as_of is not None and pit_filter == "date_and_available":
        work = work[work["available_date"] <= reference]
    if work.empty:
        return pd.DataFrame(columns=out_cols)
    work = work.copy()
    work["_month"] = work["date"].dt.to_period("M").dt.to_timestamp("M")
    if agg == "sum":
        grouped = work.groupby("_month", as_index=False).agg(
            value=("value", "sum"),
            available_date=("available_date", "max"),
        )
        grouped = grouped.rename(columns={"_month": "date"})
        month_ends = grouped["date"]
    else:
        ordered = work.sort_values(["date", "available_date"], kind="mergesort")
        last_rows = ordered.drop_duplicates(subset=["_month"], keep="last").sort_values("_month")
        last_rows = last_rows.reset_index(drop=True)
        grouped = pd.DataFrame(
            {
                "_month": last_rows["_month"],
                "date": (
                    last_rows["_month"] if month_date == "month_end" else last_rows["date"]
                ),
                "value": last_rows["value"],
                "available_date": last_rows["available_date"],
            }
        )
        month_ends = grouped["_month"]
    provisional = [
        not month_completed(
            month_end,
            reference,
            trading_dates,
            strategy=month_strategy,
            holidays=holidays,
        )
        for month_end in month_ends
    ]
    grouped["provisional"] = provisional
    if drop_provisional:
        grouped = grouped[~grouped["provisional"]]
    return grouped[out_cols].reset_index(drop=True)


def align_pit_fresh(
    obs: pd.DataFrame | None,
    calendar: pd.DatetimeIndex,
    *,
    max_age_days: int | None,
) -> tuple[pd.Series, pd.Series]:
    """PIT 对齐，并标出每个日历点是否匹配到一条新观测（非前向填充）。"""
    if not isinstance(calendar, pd.DatetimeIndex):
        calendar = pd.DatetimeIndex(pd.to_datetime(calendar, errors="coerce")).normalize()
    if len(calendar) == 0:
        return pd.Series(dtype=float), pd.Series(dtype=bool)
    out = pd.Series(np.nan, index=calendar, dtype=float)
    fresh = pd.Series(False, index=calendar, dtype=bool)
    if obs is None or obs.empty:
        return out, fresh
    right = obs[["available_date", "date", "value"]].sort_values(["available_date", "date"])
    left = pd.DataFrame({"t": calendar})
    merged = pd.merge_asof(left, right, left_on="t", right_on="available_date", direction="backward")
    age = (merged["t"] - merged["available_date"]).dt.days
    valid = merged["available_date"].notna() & (merged["date"] <= merged["t"])
    if max_age_days is not None:
        valid &= age <= int(max_age_days)
    values = merged["value"].where(valid)
    out.iloc[:] = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float)
    previous = merged["available_date"].shift(1)
    fresh_mask = valid & merged["available_date"].notna() & (merged["available_date"] != previous)
    fresh.iloc[:] = fresh_mask.fillna(False).to_numpy(dtype=bool)
    return out, fresh


def align_pit(
    obs: pd.DataFrame | None,
    calendar: pd.DatetimeIndex,
    *,
    max_age_days: int | None,
) -> pd.Series:
    """把观测按可用日落到日历：t 只用 available_date <= t 且未超龄的最后一条。"""
    values, _ = align_pit_fresh(obs, calendar, max_age_days=max_age_days)
    return values


def fund_report_available_date(period: Any) -> pd.Timestamp:
    """基金报告期 -> 完整可用日；复用 domain/fund_reports.py 的披露截止日规则。"""
    parsed = pd.Timestamp(period).date()
    return pd.Timestamp(disclosure_deadline(parsed))
