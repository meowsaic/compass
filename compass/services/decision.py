"""决策层编排：从本地库读取公开观测，计算核心权益仓位快照（只读、不写库）。"""
from __future__ import annotations

import bisect
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from compass.domain import ledger
from compass.domain.decision import (
    apply_position_controls,
    build_core_rebalance,
    build_erp_score,
    build_odds_score,
    build_risk_state_score,
    build_trend_score,
    combine_risk_score,
    decision_policy_fingerprint,
    detect_config_conflicts,
    evaluate_budget,
    flow_adjusted_drawdown,
    initial_buildup_cap,
    load_decision_policy,
)
from compass.domain.decision.portfolio import normalize_price_history, price_on
from compass.services import frame_cache
from compass.storage.repositories import Store

EPS = 1e-9


def _load_field(store: Store, dataset: str, ref: str, field: str) -> pd.DataFrame:
    long = store.market.load_series(dataset, ref=ref, fields=[field], with_release=True)
    if long is None or long.empty:
        return pd.DataFrame(columns=["date", "value", "available_date"])
    out = long[["date", "value", "available_date"]].copy()
    out["date"] = pd.to_datetime(out["date"], errors="coerce")
    out["available_date"] = pd.to_datetime(out["available_date"], errors="coerce")
    out["value"] = pd.to_numeric(out["value"], errors="coerce")
    return out.dropna(subset=["date", "value"]).reset_index(drop=True)


# 最小中国 A 股节假日表（覆盖近年春节/国庆等跨月末假期）；库内交易日历优先。
_CN_MARKET_HOLIDAY_RANGES = (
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


def _expand_holiday_ranges(ranges: tuple[tuple[str, str], ...]) -> frozenset[pd.Timestamp]:
    days: set[pd.Timestamp] = set()
    for start, end in ranges:
        days.update(pd.Timestamp(day).normalize() for day in pd.date_range(start, end, freq="D"))
    return frozenset(days)


_CN_MARKET_HOLIDAYS = _expand_holiday_ranges(_CN_MARKET_HOLIDAY_RANGES)


def _last_trading_day_fallback(month_end: pd.Timestamp) -> pd.Timestamp:
    cursor = pd.Timestamp(month_end).normalize()
    while cursor.weekday() >= 5 or cursor in _CN_MARKET_HOLIDAYS:
        cursor -= pd.Timedelta(days=1)
    return cursor


def _month_has_ended(
    month_end: pd.Timestamp,
    reference: pd.Timestamp,
    calendar_dates: list[pd.Timestamp],
) -> bool:
    """判断某月是否已走完；稀疏事件数据不要求月末当天有观测。"""
    month_end = pd.Timestamp(month_end).normalize()
    ref = pd.Timestamp(reference).normalize()
    month_start = month_end.replace(day=1)
    next_month = month_start + pd.DateOffset(months=1)
    left = bisect.bisect_left(calendar_dates, month_start)
    right = bisect.bisect_left(calendar_dates, next_month)
    if right > left:
        if calendar_dates[right - 1] > ref:
            return False
        future_index = bisect.bisect_right(calendar_dates, ref)
        if future_index < len(calendar_dates):
            # 下一个交易日已落到下个月，说明本月最后交易日已经过去（如春节前最后交易日）
            return calendar_dates[future_index] > month_end
        if ref >= month_end:
            return True
        # 日历只到 ref 为止：用节假日/工作日规则判断本月是否已走完
        return ref >= _last_trading_day_fallback(month_end)
    return ref >= _last_trading_day_fallback(month_end)


def _aggregate_daily_to_monthly(
    frame: pd.DataFrame,
    *,
    as_of: str | datetime | pd.Timestamp | None = None,
    drop_provisional: bool = True,
    trading_dates: list[Any] | tuple[Any, ...] | pd.DatetimeIndex | None = None,
) -> pd.DataFrame:
    """日频聚合到月频：PIT 截断、保留该月最大可用日、未完成月标记 provisional 并默认排除。"""
    columns = ["date", "value", "available_date", "provisional"]
    if frame is None or frame.empty:
        return pd.DataFrame(columns=columns)
    work = frame.copy()
    if "value" not in work.columns:
        return pd.DataFrame(columns=columns)
    work["date"] = pd.to_datetime(work["date"], errors="coerce")
    work["value"] = pd.to_numeric(work["value"], errors="coerce")
    available = pd.Series(pd.NaT, index=work.index)
    for col in ("available_date", "release_date"):
        if col in work.columns:
            parsed = pd.to_datetime(work[col], errors="coerce")
            available = available.fillna(parsed)
    available = available.fillna(work["date"])
    work["available_date"] = available
    work = work.dropna(subset=["date", "value"])
    if work.empty:
        return pd.DataFrame(columns=columns)
    reference = (
        pd.Timestamp(as_of).normalize()
        if as_of is not None
        else pd.Timestamp(work["date"].max()).normalize()
    )
    # 聚合前 PIT 截断：不能输出未来月；as_of 给定时同时要求观测已可用
    work = work[work["date"] <= reference]
    if as_of is not None:
        work = work[work["available_date"] <= reference]
    if work.empty:
        return pd.DataFrame(columns=columns)

    calendar: list[pd.Timestamp] = []
    if trading_dates is not None and len(trading_dates):
        parsed = pd.DatetimeIndex(pd.to_datetime(trading_dates, errors="coerce")).normalize()
        calendar = sorted(set(parsed[parsed.notna()]))

    work["month"] = work["date"].dt.to_period("M").dt.to_timestamp("M")
    grouped = work.groupby("month", as_index=False).agg(
        value=("value", "sum"),
        available_date=("available_date", "max"),
    )
    grouped = grouped.rename(columns={"month": "date"})
    provisional_flags: list[bool] = []
    for row in grouped.itertuples(index=False):
        provisional_flags.append(not _month_has_ended(row.date, reference, calendar))
    grouped["provisional"] = provisional_flags
    if drop_provisional:
        grouped = grouped[~grouped["provisional"]]
    return grouped[columns].reset_index(drop=True)


def _month_count(frame: pd.DataFrame) -> int:
    if frame is None or frame.empty:
        return 0
    dates = pd.to_datetime(frame["date"], errors="coerce").dropna()
    return int(dates.dt.to_period("M").nunique())


def _load_odds_inputs(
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
        frame = _load_field(store, str(spec["dataset"]), str(spec.get("ref", "")), str(spec["field"]))
        if spec.get("fallback_dataset"):
            fallback = _load_field(
                store,
                str(spec["fallback_dataset"]),
                str(spec.get("fallback_ref", "")),
                str(spec.get("fallback_field", spec["field"])),
            )
            if not fallback.empty:
                if calendar is None:
                    calendar = _load_trading_dates(store)
                fallback = _aggregate_daily_to_monthly(
                    fallback, as_of=as_of, trading_dates=calendar
                )
                fallback = fallback[["date", "value", "available_date"]]
                # 主表可能因上游只保留近三年而历史偏短；回退表（逐只成立日明细）
                # 覆盖更长历史时优先使用，避免赔率分位只建立在少数月份上。
                if frame.empty or _month_count(fallback) > _month_count(frame):
                    frame = fallback
        raw[key] = frame
    return raw


def _load_index_inputs(store: Store, cfg: dict[str, Any]) -> tuple[pd.DataFrame, str]:
    source = str(cfg.get("source") or "cs_index_long")
    field = str(cfg.get("field") or "close")
    primary_ref = str(cfg.get("ref") or "000985")
    frame = _load_field(store, source, primary_ref, field)
    if not frame.empty:
        return frame, primary_ref
    fallback_ref = cfg.get("fallback_ref")
    if fallback_ref:
        fallback = _load_field(store, source, str(fallback_ref), field)
        if not fallback.empty:
            return fallback, str(fallback_ref)
    return frame, primary_ref


def _default_as_of(store: Store) -> pd.Timestamp:
    candidates: list[str] = []
    for dataset, ref in (
        ("cs_index_long", "000985"),
        ("cs_index_long", "000300"),
        ("cs_index", "000300"),
        ("treasury_long", ""),
        ("treasury", ""),
    ):
        latest = store.market.latest_date(dataset, ref)
        if latest:
            candidates.append(str(latest))
    if not candidates:
        raise ValueError("数据库没有可用于决策的核心行情数据（需要指数/国债观测）")
    return pd.Timestamp(max(candidates)).normalize()


def _coerce_nav_input(value: Any) -> Any:
    if isinstance(value, (str, Path)):
        path = Path(value)
        if not path.exists():
            raise ValueError(f"组合净值文件不存在：{path}")
        suffix = path.suffix.lower()
        if suffix == ".csv":
            return pd.read_csv(path)
        if suffix in (".json", ".js"):
            raw = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                return raw.get("nav") or raw.get("data") or raw.get("series") or raw
            return raw
        raise ValueError(f"不支持组合净值文件类型：{suffix}（支持 .csv / .json）")
    if isinstance(value, dict):
        if {"nav", "data", "series"} & set(value):
            return value.get("nav") or value.get("data") or value.get("series")
        return pd.Series(value)
    return value


def _normalize_ref_code(ref: Any) -> str:
    text = str(ref or "").strip().lower()
    if text.isdigit() and len(text) == 6:
        return text
    match = re.search(r"(\d{6})", text)
    if match:
        return match.group(1)
    return ""


def _load_price_state(
    store: Store,
    as_of: pd.Timestamp,
    policy: dict[str, Any],
    external_price_history: Any = None,
    *,
    codes: set[str] | None = None,
) -> dict[str, Any]:
    """按本次涉及代码加载 PIT 价格历史与报价；每个来源独立保留，供最大年龄校验。"""
    prices_cfg = policy.get("prices") or {}
    max_age = int(prices_cfg.get("max_age_days", 5))
    basis = str(prices_cfg.get("max_age_basis", "calendar_days"))
    datasets = list(prices_cfg.get("history_datasets") or [])
    sources: dict[str, list[tuple[int, str, pd.Series]]] = {}
    wanted = {str(code) for code in codes if code} if codes is not None else None

    def add_source(code: str, priority: int, source: str, series: pd.Series) -> None:
        if not code or series is None or series.empty:
            return
        clean = pd.to_numeric(series, errors="coerce")
        clean = clean[(clean > 0) & clean.index.notna()]
        if clean.empty:
            return
        sources.setdefault(code, []).append((priority, source, clean.sort_index()))

    ext = normalize_price_history(external_price_history)
    for code, series in ext.items():
        target_code = _normalize_ref_code(code) or str(code)
        add_source(target_code, 0, "explicit_price_history", series[series.index <= as_of])

    preferred_fields = ("nav", "close", "price", "unit_nav", "adj_nav", "value")
    ref_variants: list[str] | None = None
    if wanted is not None:
        ref_variants = []
        for code in sorted(wanted):
            ref_variants.extend([code, f"sh{code}", f"sz{code}", f"{code}.SH", f"{code}.SZ"])
        ref_variants = list(dict.fromkeys(ref_variants))
    for dataset_idx, dataset in enumerate(datasets):
        try:
            long = store.market.load_series(dataset, with_release=True, refs=ref_variants)
        except Exception:  # noqa: BLE001 - 可选数据集不存在/读取失败按缺失处理
            continue
        if long is None or long.empty:
            continue
        frame = long.copy()
        frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
        if "available_date" in frame.columns:
            frame["available_date"] = pd.to_datetime(frame["available_date"], errors="coerce")
        else:
            frame["available_date"] = frame["date"]
        frame["available_date"] = frame["available_date"].fillna(frame["date"])
        frame = frame[
            frame["date"].notna()
            & (frame["date"] <= as_of)
            & frame["available_date"].notna()
            & (frame["available_date"] <= as_of)
        ]
        if frame.empty:
            continue
        present = [f for f in preferred_fields if f in set(frame["field"].astype(str))]
        if not present:
            present = sorted(set(frame["field"].astype(str)))[:1]
        for field_idx, field in enumerate(present):
            sub = frame[frame["field"].astype(str) == field]
            if sub.empty:
                continue
            for ref, group in sub.groupby("ref"):
                code = _normalize_ref_code(ref)
                if not code or (wanted is not None and code not in wanted):
                    continue
                work = group[["date", "value"]].copy()
                work["value"] = pd.to_numeric(work["value"], errors="coerce")
                work = work.dropna().sort_values("date").drop_duplicates("date", keep="last")
                if work.empty:
                    continue
                series = pd.Series(
                    work["value"].to_numpy(dtype=float),
                    index=pd.DatetimeIndex(work["date"]).normalize(),
                )
                priority = 10 + dataset_idx * 10 + field_idx
                add_source(code, priority, f"{dataset}:{field}", series)

    try:
        quota = store.portfolio.quotes()
    except Exception:  # noqa: BLE001
        quota = {}
    for key, quote in quota.items():
        code = str(quote.code or key)
        if wanted is not None and code not in wanted:
            continue
        if quote.price is None or quote.price <= 0 or not quote.updated_at:
            continue
        when = pd.to_datetime(quote.updated_at, errors="coerce")
        if pd.isna(when):
            continue
        when = pd.Timestamp(when).normalize()
        if when > as_of:
            continue
        series = pd.Series([float(quote.price)], index=pd.DatetimeIndex([when]))
        add_source(code, 10_000, "quotes", series)

    merged_history: dict[str, pd.Series] = {}
    for code, items in sources.items():
        points: dict[pd.Timestamp, float] = {}
        for _priority, _source, series in sorted(items, key=lambda item: item[0]):
            for ts, value in series.items():
                day = pd.Timestamp(ts).normalize()
                if day <= as_of and day not in points and float(value) > 0:
                    points[day] = float(value)
        if points:
            merged_history[code] = pd.Series(points, dtype=float).sort_index()
    return {
        "max_age_days": max_age,
        "max_age_basis": basis,
        "sources": sources,
        "merged_history": merged_history,
    }


def _resolve_price(
    price_state: dict[str, Any],
    code: str,
    as_of: pd.Timestamp,
    max_age_days: int | None = None,
) -> dict[str, Any]:
    max_age = price_state.get("max_age_days", 5) if max_age_days is None else max_age_days
    best: dict[str, Any] | None = None
    for priority, source, series in price_state.get("sources", {}).get(str(code), []):
        value, price_date, age = price_on(series, as_of, int(max_age))
        if value is None or price_date is None or age is None:
            continue
        candidate = {
            "price": float(value),
            "price_date": price_date,
            "age_days": int(age),
            "source": source,
            "priority": priority,
        }
        if best is None or (
            candidate["price_date"] > best["price_date"]
            or (
                candidate["price_date"] == best["price_date"]
                and candidate["priority"] < best["priority"]
            )
        ):
            best = candidate
    if best is not None:
        best.pop("priority", None)
        best["reason"] = ""
        return best
    basis = price_state.get("max_age_basis", "calendar_days")
    return {
        "price": None,
        "price_date": None,
        "age_days": None,
        "source": None,
        "reason": f"无可用价格（历史价格缺失或最新报价超过最大年龄 {max_age} 个自然日；basis={basis}）",
    }


def _tx_cash_flow(tx: dict[str, Any]) -> float:
    shares = float(tx.get("shares") or 0.0)
    price = float(tx.get("price") or 0.0)
    fee = float(tx.get("fee") or 0.0)
    if str(tx.get("side")) == "sell":
        return shares * price - fee
    return -(shares * price + fee)


def _reconstruct_cash(
    transactions: list[dict[str, Any]],
    current_cash: float,
    as_of: pd.Timestamp,
    opening_cash: float | None = None,
    *,
    account_updated_at: str | None = None,
) -> dict[str, Any]:
    """现金基准：显式期初余额 + as_of 前流水；历史 as_of 无期初现金时不得用当前余额反推。"""
    ordered = sorted(
        transactions,
        key=lambda tx: (str(tx.get("date") or ""), tx.get("seq") if tx.get("seq") is not None else 2**63 - 1),
    )
    flow_to_asof = 0.0
    flow_after_asof = 0.0
    future_count = 0
    ledger_dates: list[pd.Timestamp] = []
    for tx in ordered:
        date = pd.to_datetime(tx.get("date"), errors="coerce")
        if pd.isna(date):
            continue
        day = pd.Timestamp(date).normalize()
        ledger_dates.append(day)
        flow = _tx_cash_flow(tx)
        if day <= as_of:
            flow_to_asof += flow
        else:
            flow_after_asof += flow
            future_count += 1
    if account_updated_at:
        parsed = pd.to_datetime(account_updated_at, errors="coerce")
        if pd.notna(parsed):
            ledger_dates.append(pd.Timestamp(parsed).normalize())
    latest_ledger_date = max(ledger_dates) if ledger_dates else None
    base = {
        "current_cash": round(float(current_cash), 2),
        "account_updated_at": account_updated_at,
        "latest_ledger_date": str(latest_ledger_date.date()) if latest_ledger_date else None,
        "as_of": str(as_of.date()),
        "transactions_after_as_of": future_count,
        "cash_flow_to_as_of": round(flow_to_asof, 2),
        "cash_flow_after_as_of": round(flow_after_asof, 2),
    }
    if opening_cash is not None:
        opening = float(opening_cash)
        source = "provided_opening_cash"
        if opening < -1e-6:
            return {
                **base,
                "opening_cash": round(opening, 2),
                "source": source,
                "cash": None,
                "reconstructable": False,
                "reason": f"显式期初现金为负（{opening:.2f}），无法重建 as_of 现金",
            }
        daily_flow: dict[pd.Timestamp, float] = {}
        for tx in ordered:
            date = pd.to_datetime(tx.get("date"), errors="coerce")
            if pd.isna(date) or pd.Timestamp(date).normalize() > as_of:
                continue
            day = pd.Timestamp(date).normalize()
            daily_flow[day] = daily_flow.get(day, 0.0) + _tx_cash_flow(tx)
        running = opening
        for day in sorted(daily_flow):
            running += daily_flow[day]
            # 按日终校验：同日多笔交易（如先买后卖）只看当日结束余额
            if running < -1e-6:
                return {
                    **base,
                    "opening_cash": round(opening, 2),
                    "source": source,
                    "cash": None,
                    "reconstructable": False,
                    "reason": (
                        f"期初现金 + 流水在 {day.date()} 日终穿负（{running:.2f}），"
                        "无法重建 as_of 现金"
                    ),
                }
        return {
            **base,
            "opening_cash": round(opening, 2),
            "source": source,
            "cash": round(running, 2),
            "reconstructable": True,
            "reason": "",
        }

    if latest_ledger_date is None or as_of >= latest_ledger_date:
        return {
            **base,
            "opening_cash": None,
            "source": "current_balance_as_of",
            "cash": round(float(current_cash), 2),
            "reconstructable": True,
            "reason": "",
        }
    return {
        **base,
        "opening_cash": None,
        "source": "unavailable_historical_without_opening_cash",
        "cash": None,
        "reconstructable": False,
        "reason": (
            f"历史 as_of {as_of.date()} 早于账本最新可用日 {latest_ledger_date.date()}，"
            "且未提供 --opening-cash：不得用当前现金余额反推历史现金；阻断买入（风险递减卖出仍允许）"
        ),
    }


def _load_trading_dates(store: Store) -> list[pd.Timestamp]:
    dates: set[pd.Timestamp] = set()
    for dataset in ("cs_index_long", "cs_index", "trade_calendar"):
        try:
            values = store.market.available_dates(dataset)
        except Exception:  # noqa: BLE001
            continue
        if not values:
            continue
        parsed = pd.DatetimeIndex(pd.to_datetime(values, errors="coerce")).normalize()
        dates.update(parsed[parsed.notna()])
    return sorted(dates)


def _load_account_context(
    store: Store,
    as_of: pd.Timestamp,
    config: dict[str, Any] | None,
    policy: dict[str, Any],
    *,
    price_history: Any = None,
    opening_cash: float | None = None,
) -> dict[str, Any]:
    transactions_all = [tx.to_dict() for tx in store.portfolio.transactions()]
    account_state = store.portfolio.account_state()
    current_cash = float(account_state.get("cash") or 0.0)
    cash_info = _reconstruct_cash(
        transactions_all,
        current_cash,
        as_of,
        opening_cash,
        account_updated_at=account_state.get("updated_at"),
    )
    transactions_asof = []
    for tx in transactions_all:
        date = pd.to_datetime(tx.get("date"), errors="coerce")
        if pd.notna(date) and pd.Timestamp(date).normalize() <= as_of:
            transactions_asof.append(tx)
    cash_for_positions = float(cash_info["cash"]) if cash_info.get("reconstructable") else 0.0
    pf = ledger.portfolio_from_rows(transactions_asof, cash_for_positions)
    positions = ledger.position_map(pf, config or {}) if transactions_asof else {}

    config_instruments: dict[str, dict[str, Any]] = {}
    for ins in (config or {}).get("instruments") or []:
        code = str(ins.get("code") or "")
        if code:
            config_instruments[code] = ins

    core_refs = {
        str(etf.get("ref") or etf["code"])
        for bucket_id in ("a_share_broad", "overseas_broad", "gold_commodity")
        for etf in ((policy.get("core") or {}).get(bucket_id) or {}).get("etfs") or []
        if etf.get("enabled", True)
    }
    core_codes = {
        str(etf["code"])
        for bucket_id in ("a_share_broad", "overseas_broad", "gold_commodity")
        for etf in ((policy.get("core") or {}).get(bucket_id) or {}).get("etfs") or []
        if etf.get("enabled", True)
    }
    exposure_map: dict[str, str] = {}
    for code, ins in config_instruments.items():
        ref = str(ins.get("ref") or "")
        if ref and ref in core_refs:
            exposure_map[code] = ref
        if str(ins.get("bucket") or "") == "defensive":
            exposure_map[code] = "defensive"
    for bucket_id in ("a_share_broad", "overseas_broad", "gold_commodity"):
        for etf in ((policy.get("core") or {}).get(bucket_id) or {}).get("etfs") or []:
            if not etf.get("enabled", True):
                continue
            code = str(etf["code"])
            ref = str(etf.get("ref") or code)
            exposure_map[code] = ref
            for sub in etf.get("substitutes") or []:
                exposure_map[str(sub)] = ref

    # 价格状态只加载本次涉及代码（当前持仓 + 核心清单 ETF）
    needed_codes = set(core_codes)
    for pos in positions.values():
        code = str(pos.get("code") or "")
        if code:
            needed_codes.add(code)
    price_state = _load_price_state(
        store,
        as_of,
        policy,
        external_price_history=price_history,
        codes=needed_codes,
    )
    price_records: dict[str, dict[str, Any]] = {}

    def price_record(code: str) -> dict[str, Any]:
        if code not in price_records:
            price_records[code] = _resolve_price(price_state, code, as_of)
        return price_records[code]

    holdings: list[dict[str, Any]] = []
    price_missing_holdings: list[str] = []
    core_price_missing_holdings: list[str] = []
    non_core_price_missing_holdings: list[str] = []
    for _key, pos in positions.items():
        shares = float(pos.get("shares") or 0.0)
        if shares <= 1e-9:
            continue
        code = str(pos.get("code") or "")
        ins = config_instruments.get(code) or {}
        record = price_record(code)
        if record["price"] is None:
            price_missing_holdings.append(code)
            exposure = exposure_map.get(code)
            if exposure in core_refs:
                core_price_missing_holdings.append(code)
            elif exposure != "defensive":
                non_core_price_missing_holdings.append(code)
        price = record["price"] or 0.0
        holdings.append(
            {
                "code": code,
                "market": str(pos.get("market") or ins.get("market") or ""),
                "name": str(pos.get("name") or ins.get("name") or code),
                "shares": shares,
                "price": record["price"],
                "value": shares * price if record["price"] is not None else 0.0,
                "price_source": record["source"],
                "price_date": record["price_date"],
                "price_age_days": record["age_days"],
                "price_missing_reason": record["reason"],
                "avg_cost": float(pos.get("cost") or 0.0) / shares if shares > 0 else 0.0,
                "bucket": str(pos.get("bucket") or ins.get("bucket") or ""),
                "ref": str(ins.get("ref") or ""),
            }
        )

    for code in sorted(core_codes):
        price_record(code)
    prices = {
        code: float(record["price"])
        for code, record in price_records.items()
        if record["price"] is not None
    }
    return {
        "transactions_all": transactions_all,
        "transactions_as_of": transactions_asof,
        "cash_info": cash_info,
        "cash": cash_for_positions,
        "holdings": holdings,
        "prices": prices,
        "price_records": price_records,
        "price_state": price_state,
        "price_missing_holdings": price_missing_holdings,
        "core_price_missing_holdings": core_price_missing_holdings,
        "non_core_price_missing_holdings": non_core_price_missing_holdings,
        "exposure_map": exposure_map,
        "trading_dates": _load_trading_dates(store),
    }


def _derive_current_equity(
    context: dict[str, Any],
    policy: dict[str, Any],
) -> tuple[float | None, dict[str, Any]]:
    if not context["cash_info"].get("reconstructable"):
        return None, {
            "source": "unavailable",
            "reason": context["cash_info"].get("reason") or "现金不可重建",
        }
    exposure_bucket: dict[str, str] = {}
    for bucket_id in ("a_share_broad", "overseas_broad", "gold_commodity"):
        for etf in ((policy.get("core") or {}).get(bucket_id) or {}).get("etfs") or []:
            if etf.get("enabled", True):
                ref = str(etf.get("ref") or etf["code"])
                exposure_bucket[ref] = bucket_id
    exposure_bucket["defensive"] = "defensive"
    # 影响核心预算的持仓（核心/替代/防御）缺价 → 无法可靠估值 total_assets，当前仓位不可推导
    core_budget_missing = [
        str(holding["code"])
        for holding in context["holdings"]
        if holding["code"]
        and context["exposure_map"].get(str(holding["code"]))
        and holding.get("price") is None
    ]
    if core_budget_missing:
        return None, {
            "source": "unavailable",
            "valuation": "unavailable",
            "reason": f"核心/防御持仓缺少有效价格：{'、'.join(core_budget_missing)}，无法估值当前权益仓位",
            "core_valuation_incomplete": True,
        }
    total_assets = float(context["cash"]) + sum(float(item["value"]) for item in context["holdings"])
    if total_assets <= 0:
        return None, {
            "source": "unavailable",
            "valuation": "unavailable",
            "reason": "总资产为 0，无法推导当前权益仓位",
            "non_core_valuation_incomplete": bool(context["price_missing_holdings"]),
        }
    core_value = 0.0
    for holding in context["holdings"]:
        exposure = context["exposure_map"].get(str(holding["code"]))
        if exposure and exposure_bucket.get(exposure) in ("a_share_broad", "overseas_broad"):
            core_value += float(holding["value"])
    weight = core_value / total_assets
    missing_codes = list(context.get("price_missing_holdings") or [])
    valuation = "upper_bound" if missing_codes else "exact"
    return weight, {
        "source": "derived_ledger",
        "valuation": valuation,
        "core_equity_value": round(core_value, 2),
        "total_assets": round(total_assets, 2),
        "weight": round(weight, 6),
        "non_core_valuation_incomplete": bool(missing_codes),
        "missing_price_codes": missing_codes,
        "note": (
            "非核心持仓缺价按 0 计入总资产，当前权益仓位为 upper_bound（偏高）；"
            "目标差额卖出已停用，不会造成超卖（仅告警）"
            if missing_codes
            else ""
        ),
    }


def _load_portfolio_drawdown(
    store: Store,
    policy: dict[str, Any],
    as_of: pd.Timestamp,
    *,
    portfolio_nav: Any = None,
) -> dict[str, Any]:
    """组合回撤唯一来源：显式 portfolio_nav（CLI/observations）；禁止现金/交易反推。"""
    portfolio_cfg = policy.get("portfolio") or {}
    min_points = int(portfolio_cfg.get("min_history_points", 2))
    if portfolio_nav is not None:
        result = flow_adjusted_drawdown(
            _coerce_nav_input(portfolio_nav),
            as_of,
            min_points=min_points,
            source="explicit_portfolio_nav",
        )
        result["has_portfolio_nav"] = True
        return result
    saw_nav = False
    try:
        long = store.market.load_series("portfolio_nav", with_release=True)
    except Exception:  # noqa: BLE001
        long = pd.DataFrame()
    if long is not None and not long.empty:
        saw_nav = True
        frame = long.copy()
        frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
        frame["available_date"] = pd.to_datetime(frame.get("available_date"), errors="coerce")
        if "field" in frame.columns:
            preferred = frame[frame["field"].astype(str).isin(["nav", "value", "close"])]
            if not preferred.empty:
                frame = preferred
        cutoff = as_of.normalize()
        mask = frame["date"].notna() & (frame["date"] <= cutoff)
        if "available_date" in frame.columns:
            mask &= frame["available_date"].notna() & (frame["available_date"] <= cutoff)
        frame = frame.loc[mask]
        if not frame.empty:
            series_frame = frame[["date", "value"]].copy()
            series_frame["value"] = pd.to_numeric(series_frame["value"], errors="coerce")
            series_frame = series_frame.dropna()
            if not series_frame.empty:
                result = flow_adjusted_drawdown(
                    series_frame,
                    as_of,
                    min_points=min_points,
                    source="observations:portfolio_nav",
                )
                result["has_portfolio_nav"] = True
                return result
    return {
        "status": "unavailable",
        "drawdown": None,
        "signed_drawdown": None,
        "max_drawdown": None,
        "points": 0,
        "latest_date": None,
        "latest_value": None,
        "peak_date": None,
        "peak_value": None,
        "source": "unavailable",
        "has_portfolio_nav": bool(saw_nav),
        "reason": (
            "observations:portfolio_nav 在 as_of 之前没有可用净值点"
            if saw_nav
            else (
                "未提供显式 portfolio_nav（--portfolio-nav 或 observations:portfolio_nav）；"
                "20% 护栏不接受账本现金/交易反推净值作为依据"
            )
        ),
    }


def _detect_initial_buildup(
    context: dict[str, Any],
    portfolio: dict[str, Any],
    policy: dict[str, Any],
    current_equity: float | None = None,
) -> tuple[bool, float, str]:
    """识别全新账户：无交易、无持仓、无组合净值（含 observations:portfolio_nav）且现金 > 0。"""
    cap = initial_buildup_cap(policy)
    if current_equity is not None and float(current_equity) > EPS:
        return False, cap, ""
    if context.get("transactions_all") or context.get("holdings"):
        return False, cap, ""
    if portfolio.get("has_portfolio_nav") or str(portfolio.get("source") or "unavailable") != "unavailable":
        return False, cap, ""
    if str(portfolio.get("status") or "unavailable") == "ok":
        return False, cap, ""
    cash_info = context.get("cash_info") or {}
    if not cash_info.get("reconstructable"):
        return False, cap, ""
    cash = float(context.get("cash") or 0.0)
    if cash <= EPS:
        return False, cap, ""
    reason = (
        f"全新账户（无交易、无持仓、无组合净值），现金 {cash:.2f} > 0；"
        "按风险预算首次建仓，有组合净值/持仓历史后恢复 0–80%"
    )
    return True, cap, reason


def _summarize_skipped_orders(skipped: list[dict[str, Any]]) -> str:
    grouped: dict[str, list[str]] = {}
    for item in skipped:
        reason = str(item.get("reason") or "").strip()
        if not reason:
            continue
        codes = grouped.setdefault(reason, [])
        code = str(item.get("code") or "")
        if code and code != "*" and code not in codes:
            codes.append(code)
    parts = []
    for reason, codes in grouped.items():
        parts.append(f"{reason}（{'、'.join(codes)}）" if codes else reason)
    return "；".join(parts)


def _signal_envelope(
    key: str,
    result: dict[str, Any],
    *,
    weight: float,
    data_age_days: int | None,
) -> dict[str, Any]:
    out = dict(result)
    out["key"] = key
    out["weight"] = float(weight)
    out["data_age_days"] = data_age_days
    return out


def build_decision_snapshot(
    store: Store,
    *,
    as_of: str | datetime | pd.Timestamp | None = None,
    current_equity: float | None = None,
    policy: dict[str, Any] | str | Path | None = None,
    portfolio_nav: Any = None,
    price_history: Any = None,
    config: dict[str, Any] | None = None,
    opening_cash: float | None = None,
    data_quality: dict[str, Any] | None = None,
    allow_incomplete: bool = False,
    config_load_error: str | None = None,
    config_for_conflicts: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """生成 DecisionSnapshot；只读存储层，不写库、不联网。"""
    decision_policy_error: str | None = None
    try:
        policy_obj = load_decision_policy(policy)
    except Exception as exc:  # noqa: BLE001 - 显式 policy 路径不可用时降级到默认策略并记录错误
        decision_policy_error = str(exc)
        if policy is None or isinstance(policy, dict):
            raise
        policy_obj = load_decision_policy(None)
    if config is None:
        # 未显式传入 config 时加载正式 config.json，确保防御工具（如 511360/511990）可识别
        try:
            from compass.config import load_config

            config = load_config().raw
        except Exception as exc:  # noqa: BLE001 - 配置不可用时按空配置降级并 fail-closed
            config = {}
            config_load_error = str(exc)
    if as_of is None:
        ts = _default_as_of(store)
    else:
        ts = pd.Timestamp(as_of).normalize()

    config_conflicts = detect_config_conflicts(
        config_for_conflicts if config_for_conflicts is not None else config,
        policy_obj,
    )
    config_conflicts_blocking = any(
        item.get("severity") == "blocker" for item in config_conflicts
    )
    try:
        from compass.config import policy_fingerprint

        policy_hash = policy_fingerprint(config) if isinstance(config, dict) and config else None
    except Exception:  # noqa: BLE001
        policy_hash = None
    weights = policy_obj.get("signal_weights") or {}
    odds = build_odds_score(_load_odds_inputs(store, policy_obj, as_of=ts), ts, policy_obj)

    erp_cfg = policy_obj.get("erp") or {}
    pe_frame = _load_field(
        store, str(erp_cfg.get("pe_dataset") or "cs_index_long"), str(erp_cfg.get("pe_ref") or "000300"), str(erp_cfg.get("pe_field") or "pe")
    )
    pe_fallback = pd.DataFrame()
    if erp_cfg.get("pe_fallback_dataset"):
        pe_fallback = _load_field(
            store,
            str(erp_cfg["pe_fallback_dataset"]),
            str(erp_cfg.get("pe_fallback_ref") or erp_cfg.get("pe_ref") or "000300"),
            str(erp_cfg.get("pe_fallback_field") or "static_pe"),
        )
    y10_frame = _load_field(
        store, str(erp_cfg.get("y10_dataset") or "treasury_long"), str(erp_cfg.get("y10_ref") or ""), str(erp_cfg.get("y10_field") or "cn10y")
    )
    erp = build_erp_score(pe_frame, y10_frame, ts, policy_obj, pe_fallback_frame=pe_fallback)

    trend_cfg = policy_obj.get("trend") or {}
    trend_index, trend_ref = _load_index_inputs(store, trend_cfg)
    trend = build_trend_score(trend_index, ts, policy_obj)
    trend["index_ref"] = trend_ref

    risk_cfg = policy_obj.get("risk_state") or {}
    risk_index, risk_ref = _load_index_inputs(store, risk_cfg)
    risk_state = build_risk_state_score(risk_index, ts, policy_obj)
    risk_state["index_ref"] = risk_ref

    odds_age = max(
        [int(item["age_days"]) for item in odds.get("indicators") or [] if item.get("age_days") is not None],
        default=None,
    )
    signals = {
        "odds": _signal_envelope("odds", odds, weight=float(weights.get("odds", 0.0)), data_age_days=odds_age),
        "erp": _signal_envelope("erp", erp, weight=float(weights.get("erp", 0.0)), data_age_days=erp.get("age_days")),
        "trend": _signal_envelope("trend", trend, weight=float(weights.get("trend", 0.0)), data_age_days=trend.get("age_days")),
        "risk_state": _signal_envelope(
            "risk_state", risk_state, weight=float(weights.get("risk_state", 0.0)), data_age_days=risk_state.get("age_days")
        ),
    }
    combined = combine_risk_score(signals, policy_obj)
    risk_score = combined["score"]
    risk_score_value = float(risk_score) if risk_score is not None else 0.0

    context = _load_account_context(
        store,
        ts,
        config,
        policy_obj,
        price_history=price_history,
        opening_cash=opening_cash,
    )
    portfolio = _load_portfolio_drawdown(store, policy_obj, ts, portfolio_nav=portfolio_nav)
    config_loaded = config is not None and bool((config or {}).get("instruments"))
    portfolio_dd = float(portfolio["drawdown"]) if portfolio.get("status") == "ok" and portfolio.get("drawdown") is not None else None
    market_dd = risk_state.get("market_drawdown")
    budget = evaluate_budget(risk_score_value if risk_score is not None else None, portfolio_dd, policy_obj)

    if current_equity is not None:
        current_eq = float(current_equity)
        if current_eq < 0 or current_eq > 1:
            raise ValueError("当前权益仓位必须在 0–1 之间")
        current_eq_source = {"source": "explicit", "valuation": "exact"}
        current_equity_valuation = "exact"
    else:
        current_eq, current_eq_source = _derive_current_equity(context, policy_obj)
        current_equity_valuation = (
            str(current_eq_source.get("valuation"))
            if current_eq is not None
            else ("unavailable" if current_eq_source.get("source") == "unavailable" else "exact")
        )
        if current_eq is None:
            current_equity_valuation = "unavailable"

    initial_buildup, initial_buildup_cap_value, initial_buildup_reason = _detect_initial_buildup(
        context, portfolio, policy_obj, current_equity=current_eq
    )
    budget_target = float(budget["target"])
    if initial_buildup:
        budget_target = min(budget_target, initial_buildup_cap_value)
    controls = apply_position_controls(
        budget_target,
        current_eq,
        portfolio_drawdown=portfolio_dd,
        risk_score=risk_score_value if risk_score is not None else None,
        guardrail=budget["guardrail"],
        policy=policy_obj,
        initial_buildup=initial_buildup,
    )
    target = float(controls["target"])
    execution_target = float(controls.get("execution_target", target))
    control = controls["guardrail_control"]
    reentry = controls["reentry"]
    if initial_buildup and control.get("action") == "initial_buildup":
        budget["guardrail"] = {
            **budget["guardrail"],
            "action": "initial_buildup",
            "new_buys_allowed": True,
            "reason": control.get("reason"),
        }
        budget["reasons"] = [
            str(reason).replace(
                "不应用剩余回撤预算压缩，仅限制新增买入",
                "不应用剩余回撤预算压缩；本次按首次建仓规则放行新增买入",
            )
            for reason in budget.get("reasons") or []
        ]
    guardrail = {
        **budget["guardrail"],
        "executed_action": control.get("action"),
        "new_buys_allowed": control.get("new_buys_allowed"),
        "applied": control.get("applied"),
        "forced_zero": control.get("forced_zero"),
        "requires_current_equity": control.get("requires_current_equity"),
        "control_reason": control.get("reason"),
        "execution_target": control.get("execution_target"),
    }

    data_ages: dict[str, Any] = {
        "odds_indicators": {
            item["key"]: {
                "data_date": item.get("data_date"),
                "available_date": item.get("available_date"),
                "age_days": item.get("age_days"),
                "status": item.get("status"),
            }
            for item in odds.get("indicators") or []
        },
        "erp": {"data_date": erp.get("data_date"), "age_days": erp.get("age_days")},
        "trend": {"data_date": trend.get("data_date"), "age_days": trend.get("age_days")},
        "risk_state": {"data_date": risk_state.get("data_date"), "age_days": risk_state.get("age_days")},
        "portfolio": {
            "status": portfolio.get("status"),
            "source": portfolio.get("source"),
            "latest_date": portfolio.get("latest_date"),
            "peak_date": portfolio.get("peak_date"),
            "points": portfolio.get("points"),
        },
    }

    reasons: list[str] = []
    if decision_policy_error:
        reasons.append(
            f"[policy] decision_policy 加载失败，已降级使用默认策略：{decision_policy_error}"
        )
    if config_load_error:
        reasons.append(
            f"[config] config.json 加载失败：{config_load_error}；"
            "已按空配置降级并 fail-closed（存在持仓/订单时阻断全部订单），"
            "防御工具（如 511360/511990）可能无法识别，请修复或显式传入 config"
        )
    if config_conflicts:
        blockers = [item for item in config_conflicts if item.get("severity") == "blocker"]
        warnings = [item for item in config_conflicts if item.get("severity") == "warning"]
        blocker_text = (
            "；阻断项：" + "；".join(str(item.get("message") or "") for item in blockers)
            if blockers
            else ""
        )
        parts = []
        if blockers:
            parts.append(f"blocker {len(blockers)} 项")
        if warnings:
            parts.append(f"warning {len(warnings)} 项")
        reasons.append(f"[config] 跨配置冲突：{'、'.join(parts)}{blocker_text}")
    for key in ("odds", "erp", "trend", "risk_state"):
        for reason in signals[key].get("reasons") or []:
            reasons.append(f"[{key}] {reason}")
    reasons.extend(combined.get("reasons") or [])
    if market_dd is not None:
        reasons.append(f"[budget] 市场指数回撤 {float(market_dd):.1%} 仅作为风险状态信号输入，不触发组合回撤护栏")
    if portfolio.get("status") == "ok":
        reasons.append(
            f"[portfolio] 组合回撤 {float(portfolio_dd):.1%}（来源 {portfolio.get('source')}，"
            f"峰值 {portfolio.get('peak_date')}，最新 {portfolio.get('latest_date')}）"
        )
    else:
        reasons.append(f"[portfolio] {portfolio.get('reason') or '组合回撤不可用'}")
    reasons.extend(budget.get("reasons") or [])
    if initial_buildup:
        reasons.append(f"[initial_buildup] {initial_buildup_reason}")
    reasons.append(f"[guardrail] {control.get('reason')}")
    reasons.append(f"[reentry] {reentry['reason']}")
    reasons.append(
        f"[equity] 当前核心权益仓位 {current_eq if current_eq is None else f'{current_eq:.1%}'}"
        f"（来源 {current_eq_source.get('source')}）；目标 {target:.1%}，本月执行目标 {execution_target:.1%}"
    )

    block_reason: str | None = None
    if not context["cash_info"].get("reconstructable"):
        block_reason = context["cash_info"].get("reason") or "现金无法重建，仅阻断买入"
    elif context.get("core_price_missing_holdings"):
        block_reason = (
            f"核心持仓缺少有效价格（报价超龄/无价格历史）：{'、'.join(context['core_price_missing_holdings'])}；"
            "阻断买入，已知价格持仓的风险递减卖出继续"
        )
    orders_blocked_reason: str | None = None
    if control.get("requires_current_equity"):
        orders_blocked_reason = (
            "hard_constraint_mode=gradual 需要当前仓位计算逐月降仓步长，但 current_equity 不可推导："
            "已阻断订单，请显式传入 --current-equity（zero 模式仍按硬约束全额清算）"
        )
    data_quality_fail_closed = False
    allow_incomplete_applied = False
    allow_incomplete_reason: str | None = None
    quality_check_failed = False
    dq_reason: str | None = None
    if data_quality is not None:
        quality_issues = [
            issue for issue in data_quality.get("issues") or [] if isinstance(issue, dict)
        ]
        quality_issue_codes = {str(issue.get("code") or "") for issue in quality_issues}
        quality_check_failed = bool(
            data_quality.get("check_failed") is True
            or "data_quality_check_failed" in quality_issue_codes
        )
        blocking_count = int(
            data_quality.get("blocking_issue_count")
            if data_quality.get("blocking_issue_count") is not None
            else sum(1 for issue in quality_issues if issue.get("severity") == "error")
        )
        if quality_check_failed:
            data_quality_fail_closed = True
            dq_reason = (
                "数据质量检查自身失败（data_quality_check_failed / "
                f"status={data_quality.get('status')}）：已阻断全部订单；"
                "--allow-incomplete 只能放行已知数据缺口，不能覆盖检查失败"
            )
            allow_incomplete_reason = dq_reason
        elif data_quality.get("decision_ready") is False:
            if allow_incomplete:
                allow_incomplete_applied = True
                allow_incomplete_reason = (
                    f"数据质量 decision_ready=false（阻断问题 {blocking_count} 项），"
                    "已因 --allow-incomplete 放行订单"
                )
            else:
                data_quality_fail_closed = True
                dq_reason = (
                    f"数据质量未通过（decision_ready=false，阻断问题 {blocking_count} 项）："
                    "已阻断全部订单；如确认数据仍可用请显式传入 --allow-incomplete"
                )
        if data_quality_fail_closed and dq_reason:
            orders_blocked_reason = (
                f"{orders_blocked_reason}；{dq_reason}" if orders_blocked_reason else dq_reason
            )
    guardrail_triggered = bool(
        int(budget["guardrail"].get("level") or 0) > 0
        or str(control.get("action") or "none") not in ("none", "restrict_new_buys", "initial_buildup")
    )
    rebalance_result = build_core_rebalance(
        execution_target,
        policy_obj,
        ts,
        holdings=context["holdings"],
        cash=float(context["cash"]) if context["cash_info"].get("reconstructable") else 0.0,
        prices=context["prices"],
        exposure_map=context["exposure_map"],
        allow_buys=bool(control.get("new_buys_allowed", True)),
        trading_dates=context["trading_dates"],
        block_reason=block_reason,
        guardrail_triggered=guardrail_triggered,
        orders_blocked_reason=orders_blocked_reason,
        reserve_buy_fee_buffer=initial_buildup,
        initial_buildup_cap=initial_buildup_cap_value if initial_buildup else None,
    )
    core_allocations = rebalance_result["core_allocations"]
    core_allocations["decision_equity_target"] = round(target, 6)
    core_allocations["execution_target"] = round(execution_target, 6)
    core_allocations["cash_reconstruction"] = context["cash_info"]
    orders = rebalance_result["orders"]
    rebalance = rebalance_result["rebalance"]
    cash_present = bool(
        float(context.get("cash") or 0.0) > EPS
        or float((context.get("cash_info") or {}).get("current_cash") or 0.0) > EPS
    )
    config_fail_closed = bool(
        config_load_error and (context["holdings"] or orders or cash_present)
    )
    config_conflict_fail_closed = bool(
        config_conflicts_blocking and (context["holdings"] or orders or cash_present)
    )
    policy_fail_closed = bool(
        decision_policy_error and (context["holdings"] or orders or cash_present)
    )
    extra_block_reasons: list[str] = []
    if policy_fail_closed:
        extra_block_reasons.append(
            f"decision_policy 加载失败（{decision_policy_error}）：已降级默认策略并 fail-closed 阻断全部订单"
        )
    if config_fail_closed:
        extra_block_reasons.append(
            f"config.json 加载失败（{config_load_error}）：防御工具（如 511360/511990）与核心映射可能缺失，"
            "已按 fail-closed 阻断全部订单；请修复配置后重试"
        )
    if config_conflict_fail_closed:
        blocker_messages = [
            str(item.get("message") or "")
            for item in config_conflicts
            if item.get("severity") == "blocker"
        ]
        extra_block_reasons.append(
            "配置冲突阻断（blocker）："
            + "；".join(message for message in blocker_messages if message)
            + "；已按 fail-closed 清空全部订单"
        )
    if extra_block_reasons:
        extra_reason = "；".join(extra_block_reasons)
        orders_blocked_reason = (
            f"{orders_blocked_reason}；{extra_reason}" if orders_blocked_reason else extra_reason
        )
    if (
        policy_fail_closed
        or config_fail_closed
        or data_quality_fail_closed
        or config_conflict_fail_closed
    ):
        orders = []
        skipped = list(rebalance.get("skipped") or [])
        if orders_blocked_reason and not any(
            item.get("side") == "*" and item.get("reason") == orders_blocked_reason
            for item in skipped
        ):
            skipped.append({"code": "*", "side": "*", "reason": orders_blocked_reason})
        rebalance = {
            **rebalance,
            "orders_count": 0,
            "sell_notional": 0.0,
            "buy_notional": 0.0,
            "total_fees": 0.0,
            "cash_after": rebalance.get("cash_before"),
            "orders_blocked_reason": orders_blocked_reason,
            "buys_allowed": False,
            "skipped": skipped,
        }
    buy_orders = [order for order in orders if order.get("side") == "buy"]
    initial_buildup_executed = bool(initial_buildup and buy_orders)
    orders_skipped_reason: str | None = None
    if not buy_orders:
        skipped_items = list(rebalance.get("skipped") or [])
        if skipped_items:
            orders_skipped_reason = _summarize_skipped_orders(skipped_items)
        elif initial_buildup:
            orders_skipped_reason = (
                "风险预算目标为 0，未生成买单"
                if execution_target <= EPS
                else "首次建仓规则允许，但未满足下单条件"
            )
    elif rebalance.get("skipped"):
        skipped_items = [item for item in rebalance.get("skipped") or [] if item.get("side") in ("buy", "*")]
        if skipped_items:
            orders_skipped_reason = _summarize_skipped_orders(skipped_items)
    buckets = core_allocations["buckets"]
    reasons.append(
        f"[alloc] 核心权益执行目标 {execution_target:.1%} 分配："
        f"A股宽基 {buckets['a_share_broad']['target_weight']:.1%}、"
        f"海外宽基 {buckets['overseas_broad']['target_weight']:.1%}、"
        f"黄金商品 {buckets['gold_commodity']['target_weight']:.1%}、"
        f"防御 {buckets['defensive']['target_weight']:.1%}"
    )
    if core_allocations.get("target_capped_by_investable"):
        reasons.append(
            f"[alloc] 目标受非核心持仓约束：总资产 {core_allocations['total_assets']:.2f}，"
            f"非核心 {core_allocations['non_core_value']:.2f}，可投资产 {core_allocations['investable_assets']:.2f}；"
            f"有效权益目标 {core_allocations['effective_equity_target']:.1%}（请求 {core_allocations['requested_equity_target']:.1%}）"
        )
    reasons.append(
        f"[orders] 生成 {len(orders)} 笔订单（卖 {sum(1 for o in orders if o['side'] == 'sell')} / "
        f"买 {sum(1 for o in orders if o['side'] == 'buy')}），T+1 执行日 {rebalance['trade_date']}"
        f"（来源 {rebalance['trade_date_source']}），再平衡窗口内={rebalance['in_rebalance_window']}，"
        f"现金 {rebalance['cash_before']:.2f} → {rebalance['cash_after']:.2f}"
    )
    if initial_buildup and not initial_buildup_executed:
        reasons.append(
            f"[initial_buildup] 首次建仓规则允许但未生成订单：{orders_skipped_reason or '未满足下单条件'}"
        )
    elif orders_skipped_reason:
        label = "部分买单跳过" if buy_orders else "未生成买单"
        reasons.append(f"[orders] {label}：{orders_skipped_reason}")
    if block_reason:
        reasons.append(f"[orders] 买入阻断：{block_reason}")
    if core_allocations.get("core_valuation_incomplete"):
        label = str(core_allocations.get("core_valuation_label") or "核心")
        reasons.append(
            f"[valuation] {label}估值不完整（缺价："
            + "、".join(core_allocations.get("core_missing_prices") or [])
            + "）：买入/目标差额单停用；仅当执行目标为 0 时对已定价核心全额卖出，"
            "执行目标 > 0 时按执行目标比例减仓已定价核心持仓"
        )
    if core_allocations.get("non_core_valuation_incomplete"):
        reasons.append(
            "[valuation] 非核心缺价仅告警（缺价："
            + "、".join(core_allocations.get("non_core_missing_prices") or [])
            + "）：允许按已知资产的目标差额买入（受剩余核心预算封顶），停用正常目标差额卖出以避免超卖；"
            "护栏触发或执行目标为 0 的风险递减卖出仍放行"
        )
    if orders_blocked_reason:
        reasons.append(f"[orders] 订单阻断：{orders_blocked_reason}")
    current_equity_valuation_note = ""
    if current_equity_valuation == "upper_bound":
        current_equity_valuation_note = (
            "非核心持仓缺价按 0 计入总资产，current_equity 为 upper_bound（上限估计）："
            "偏差 = 缺失非核心市值 / (已知总资产 + 缺失非核心市值)，真实仓位 = "
            "核心市值 / (已知总资产 + 缺失非核心市值) ≤ 当前值；目标差额卖出已停用，不会超卖"
        )
        reasons.append(f"[equity] {current_equity_valuation_note}")
    if context.get("non_core_price_missing_holdings"):
        reasons.append(
            f"[prices] 非核心持仓缺少有效价格（不阻断核心订单）：{'、'.join(context['non_core_price_missing_holdings'])}"
        )
    unrecognized = core_allocations.get("unrecognized_equity_holdings") or []
    if unrecognized:
        reasons.append(
            "[alloc] 存在未识别宽基持仓（非白名单且无法按 ref 识别，归非核心，硬约束下无法减仓）："
            + "、".join(f"{item['code']}" for item in unrecognized)
        )

    data_quality_summary: dict[str, Any] | None = None
    if data_quality is not None:
        issues = list(data_quality.get("issues") or [])
        blocking_issues = [
            issue
            for issue in issues
            if isinstance(issue, dict) and issue.get("severity") == "error"
        ]
        quality_blockers = [
            item for item in data_quality.get("blockers") or [] if isinstance(item, dict)
        ]
        quality_warnings = [
            item for item in data_quality.get("warnings") or [] if isinstance(item, dict)
        ]
        data_quality_summary = {
            "analysis_ready": data_quality.get("analysis_ready"),
            "decision_ready": data_quality.get("decision_ready"),
            "status": data_quality.get("status"),
            "analysis_status": data_quality.get("analysis_status"),
            "decision_status": data_quality.get("decision_status"),
            "issue_count": data_quality.get("issue_count", len(issues)),
            "blocking_issue_count": data_quality.get(
                "blocking_issue_count", len(blocking_issues)
            ),
            "decision_blocker_count": data_quality.get(
                "decision_blocker_count", len(quality_blockers)
            ),
            "decision_warning_count": data_quality.get(
                "decision_warning_count", len(quality_warnings)
            ),
            "blockers": quality_blockers,
            "warnings": quality_warnings,
            "check_failed": bool(quality_check_failed),
            "allow_incomplete": bool(allow_incomplete),
            "allow_incomplete_applied": bool(allow_incomplete_applied),
            "allow_incomplete_reason": allow_incomplete_reason,
            "blocked": bool(data_quality_fail_closed),
            "blocking_issues": blocking_issues[:10],
        }
    if allow_incomplete_reason and (allow_incomplete_applied or quality_check_failed):
        reasons.append(f"[data_quality] {allow_incomplete_reason}")

    return {
        "schema": "decision_snapshot.v1",
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "as_of": str(ts.date()),
        "policy_version": str(policy_obj.get("version") or ""),
        "policy_hash": policy_hash,
        "decision_policy_fingerprint": decision_policy_fingerprint(policy_obj),
        "decision_policy_error": decision_policy_error,
        "scope": {
            "layer": "core_equity",
            "includes": ["核心层权益目标", "核心层资产配置", "核心 ETF 调仓建议单"],
            "excludes": ["红利", "价值", "行业", "主题", "Web UI", "交易执行", "非核心持仓自动清仓"],
            "note": "本快照计算核心层权益目标、核心资产配置持仓感知调仓建议单；订单不执行交易、不下发券商，非核心持仓不自动清仓。",
        },
        "equity_target": round(target, 6),
        "equity_target_pct": round(target * 100.0, 2),
        "execution_target": round(execution_target, 6),
        "execution_target_pct": round(execution_target * 100.0, 2),
        "risk_score": round(float(risk_score), 6) if risk_score is not None else None,
        "signal_coverage": combined["coverage"],
        "confidence": combined["confidence"],
        "current_equity": round(current_eq, 6) if current_eq is not None else None,
        "current_equity_valuation": current_equity_valuation,
        "current_equity_valuation_note": current_equity_valuation_note,
        "current_equity_source": current_eq_source,
        "valuation_incomplete": {
            "any": bool(core_allocations.get("valuation_incomplete")),
            "core": bool(core_allocations.get("core_valuation_incomplete")),
            "non_core": bool(core_allocations.get("non_core_valuation_incomplete")),
            "core_missing_prices": core_allocations.get("core_missing_prices") or [],
            "non_core_missing_prices": core_allocations.get("non_core_missing_prices") or [],
        },
        "drawdown": round(portfolio_dd, 6) if portfolio_dd is not None else None,
        "portfolio_drawdown": round(portfolio_dd, 6) if portfolio_dd is not None else None,
        "market_drawdown": round(float(market_dd), 6) if market_dd is not None else None,
        "drawdown_source": portfolio.get("source") if portfolio.get("status") == "ok" else "unavailable",
        "portfolio": {
            **portfolio,
            "price_policy": {
                "max_age_days": context["price_state"]["max_age_days"],
                "max_age_basis": context["price_state"].get("max_age_basis", "calendar_days"),
                "loaded_codes": sorted(context["price_records"].keys()),
            },
        },
        "cash_basis": context["cash_info"],
        "initial_buildup": bool(initial_buildup),
        "initial_buildup_cap": round(initial_buildup_cap_value, 6) if initial_buildup else None,
        "initial_buildup_policy_cap": round(initial_buildup_cap_value, 6),
        "initial_buildup_reason": initial_buildup_reason if initial_buildup else None,
        "initial_buildup_executed": bool(initial_buildup_executed),
        "orders_skipped_reason": orders_skipped_reason,
        "guardrail": guardrail,
        "guardrail_control": control,
        "signals": signals,
        "budget": budget,
        "reentry": reentry,
        "core_allocations": core_allocations,
        "config_loaded": config_loaded,
        "config_load_error": config_load_error,
        "config_conflicts": config_conflicts,
        "config_conflicts_blocking": bool(config_conflicts_blocking),
        "data_quality": data_quality_summary,
        "data_quality_blocked": bool(data_quality_fail_closed),
        "allow_incomplete": bool(allow_incomplete),
        "allow_incomplete_applied": bool(allow_incomplete_applied),
        "allow_incomplete_reason": allow_incomplete_reason,
        "orders_blocked_reason": orders_blocked_reason,
        "orders": orders,
        "skipped": list(rebalance.get("skipped") or []),
        "rebalance": rebalance,
        "data_ages": data_ages,
        "reasons": reasons,
    }


def cached_decision_snapshot(
    store: Store,
    *,
    as_of: str | datetime | pd.Timestamp | None = None,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """读时缓存决策快照：失效键为 data_stamp（由 frame_cache 版本带入）+ 策略指纹 + as_of。

    `as_of` 为空表示服务端默认日期（数据库最新核心行情日）；缓存快照同时包含
    数据质量门禁结论，因此调用方不需要在每次请求时重新全量加载与评估。
    """
    policy_obj = load_decision_policy()
    policy_key = decision_policy_fingerprint(policy_obj)
    try:
        as_of_key = (
            str(pd.Timestamp(as_of).normalize().date()) if as_of is not None else ""
        )
    except Exception:  # noqa: BLE001 - 非法日期留给 build_decision_snapshot 抛出原错误
        as_of_key = str(as_of)
    # 与 build_decision_snapshot 使用同一方式解析正式 config，确保质量评估、
    # 冲突检测与缓存指纹都基于同一份实际配置，而不是空配置。
    resolved_config = config
    config_load_error: str | None = None
    if resolved_config is None:
        try:
            from compass.config import load_config

            resolved_config = load_config().raw
        except Exception as exc:  # noqa: BLE001 - 配置不可用时按空配置降级并 fail-closed
            resolved_config = {}
            config_load_error = str(exc)
    config_key = ""
    if isinstance(resolved_config, dict) and resolved_config:
        try:
            from compass.config import policy_fingerprint

            config_key = policy_fingerprint(resolved_config)
        except Exception:  # noqa: BLE001 - 配置指纹仅用于缓存失效
            config_key = ""

    def build() -> dict[str, Any]:
        from compass.services import data_quality as data_quality_module

        try:
            quality = data_quality_module.cached_data_quality(store, resolved_config or {})
        except Exception as exc:  # noqa: BLE001 - 质量检查失败按阻断处理
            quality = {
                "analysis_ready": False,
                "decision_ready": False,
                "status": "error",
                "check_failed": True,
                "issue_count": 1,
                "blocking_issue_count": 1,
                "issues": [
                    {
                        "code": "data_quality_check_failed",
                        "severity": "error",
                        "message": f"数据质量检查失败：{exc}",
                    }
                ],
            }
        extra_kwargs: dict[str, Any] = {}
        if config_load_error:
            extra_kwargs["config_load_error"] = config_load_error
        return build_decision_snapshot(
            store,
            as_of=as_of,
            config=resolved_config,
            policy=policy_obj,
            data_quality=quality,
            **extra_kwargs,
        )

    return frame_cache.cached_frame(
        ("decision_snapshot", policy_key, as_of_key),
        store,
        build,
        extra=(config_key, datetime.now().date().isoformat()),
    )
