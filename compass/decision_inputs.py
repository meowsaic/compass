"""决策层输入加载器：实盘快照与核心回测共用同一份 PIT 读取/月度聚合逻辑。"""
from __future__ import annotations

from datetime import datetime
from typing import Any

import pandas as pd

from compass.domain import pit
from compass.storage.repositories import Store

_CN_MARKET_HOLIDAYS = pit.CN_MARKET_HOLIDAYS


def load_field(store: Store, dataset: str, ref: str, field: str) -> pd.DataFrame:
    """读取单字段长表并标准化为 date/value/available_date（不做 as_of 截断）。"""
    long = store.market.load_series(dataset, ref=ref, fields=[field], with_release=True)
    if long is None or long.empty:
        return pd.DataFrame(columns=["date", "value", "available_date"])
    return pit.normalize_observations(
        long[["date", "value", "available_date"]],
        available_priority=("available_date",),
        normalize_day=False,
        drop_nonfinite=False,
        dedup="none",
        dedup_key=None,
        sort_by=(),
        filter_as_of=False,
    )


def last_trading_day_fallback(month_end: pd.Timestamp) -> pd.Timestamp:
    return pit.last_trading_day_fallback(month_end, _CN_MARKET_HOLIDAYS)


def month_has_ended(
    month_end: pd.Timestamp,
    reference: pd.Timestamp,
    calendar_dates: list[pd.Timestamp],
) -> bool:
    return pit.month_completed(
        month_end,
        reference,
        calendar_dates,
        strategy="last_trading_day",
        holidays=_CN_MARKET_HOLIDAYS,
    )


def aggregate_daily_to_monthly(
    frame: pd.DataFrame,
    *,
    as_of: str | datetime | pd.Timestamp | None = None,
    drop_provisional: bool = True,
    trading_dates: list[Any] | tuple[Any, ...] | pd.DatetimeIndex | None = None,
) -> pd.DataFrame:
    return pit.aggregate_to_monthly(
        frame,
        agg="sum",
        as_of=as_of,
        drop_provisional=drop_provisional,
        trading_dates=trading_dates,
        month_strategy="last_trading_day",
        pit_filter="date_and_available",
        available_priority=("available_date", "release_date"),
        normalize_day=False,
        drop_nonfinite=False,
        require_value_column=True,
        dedup="none",
        dedup_key=None,
        sort_by=(),
        include_provisional=True,
        holidays=_CN_MARKET_HOLIDAYS,
    )


def month_count(frame: pd.DataFrame) -> int:
    if frame is None or frame.empty:
        return 0
    dates = pd.to_datetime(frame["date"], errors="coerce").dropna()
    return int(dates.dt.to_period("M").nunique())


def load_trading_dates(store: Store) -> list[pd.Timestamp]:
    dates: set[pd.Timestamp] = set()
    for dataset in ("cs_index", "trade_calendar"):
        try:
            values = store.market.available_dates(dataset)
        except Exception:  # noqa: BLE001
            continue
        if not values:
            continue
        parsed = pd.DatetimeIndex(pd.to_datetime(values, errors="coerce")).normalize()
        dates.update(parsed[parsed.notna()])
    return sorted(dates)


def load_odds_inputs(
    store: Store,
    policy: dict[str, Any],
    *,
    as_of: str | datetime | pd.Timestamp | None = None,
    trading_dates: list[Any] | tuple[Any, ...] | pd.DatetimeIndex | None = None,
) -> dict[str, pd.DataFrame]:
    raw: dict[str, pd.DataFrame] = {}
    calendar = trading_dates
    for spec in (policy.get("odds") or {}).get("indicators") or []:
        key = str(spec["key"])
        frame = load_field(store, str(spec["dataset"]), str(spec.get("ref", "")), str(spec["field"]))
        if spec.get("fallback_dataset"):
            fallback = load_field(
                store,
                str(spec["fallback_dataset"]),
                str(spec.get("fallback_ref", "")),
                str(spec.get("fallback_field", spec["field"])),
            )
            if not fallback.empty:
                if calendar is None:
                    calendar = load_trading_dates(store)
                fallback = aggregate_daily_to_monthly(fallback, as_of=as_of, trading_dates=calendar)
                fallback = fallback[["date", "value", "available_date"]]
                if frame.empty or month_count(fallback) > month_count(frame):
                    frame = fallback
        raw[key] = frame
    return raw


def load_index_inputs(store: Store, cfg: dict[str, Any]) -> tuple[pd.DataFrame, str]:
    source = str(cfg.get("source") or "cs_index")
    field = str(cfg.get("field") or "close")
    primary_ref = str(cfg.get("ref") or "000985")
    frame = load_field(store, source, primary_ref, field)
    if not frame.empty:
        return frame, primary_ref
    fallback_ref = cfg.get("fallback_ref")
    if fallback_ref:
        fallback = load_field(store, source, str(fallback_ref), field)
        if not fallback.empty:
            return fallback, str(fallback_ref)
    return frame, primary_ref


def default_as_of(store: Store) -> pd.Timestamp:
    candidates: list[str] = []
    for dataset, ref in (("cs_index", "000985"), ("cs_index", "000300"), ("treasury", "")):
        latest = store.market.latest_date(dataset, ref)
        if latest:
            candidates.append(str(latest))
    if not candidates:
        raise ValueError("数据库没有可用于决策的核心行情数据（需要指数/国债观测）")
    return pd.Timestamp(max(candidates)).normalize()
