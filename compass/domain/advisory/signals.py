"""建议层信号计算：估值、趋势、相对强弱、资金流与合成等级。

口径：
- PIT：只取 as_of 及之前已可用观测，只使用已经走完的月份；
- 扩展分位：只用当期及之前的样本，不复用按最新日期取十年窗口的 pct_rank；
- 缺失不插补、不向前填充超龄数据：缺失组件记 0 分、0 覆盖；
- 合成不按可得权重重算分母：score=Σ(权重×组件分)，coverage=Σ(权重×组件覆盖)。
"""
from __future__ import annotations

import bisect
from typing import Any

import numpy as np
import pandas as pd

COMPONENT_ORDER = ("valuation", "trend", "relative_strength", "flow")
COMPONENT_NAMES = {
    "valuation": "估值",
    "trend": "趋势",
    "relative_strength": "相对强弱",
    "flow": "资金流",
}
FLAG_ORDER = (
    "negative_earnings",
    "valuation_missing",
    "valuation_insufficient_history",
    "trend_missing",
    "trend_insufficient_history",
    "relative_strength_missing",
    "relative_strength_insufficient_history",
    "flow_missing",
    "flow_insufficient_history",
    "flow_stale",
    "vehicle_missing",
    "vehicle_insufficient_candidates",
    "watch_only_no_benchmark",
    "universe_pit_false",
)
_FLAG_INDEX = {flag: idx for idx, flag in enumerate(FLAG_ORDER)}


def clamp(value: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, float(value)))


def sort_flags(flags: list[str] | tuple[str, ...] | set[str]) -> list[str]:
    unique = {str(flag) for flag in flags if str(flag)}
    return sorted(unique, key=lambda flag: (_FLAG_INDEX.get(flag, len(FLAG_ORDER)), flag))


def _date_str(value: Any) -> str | None:
    if value is None:
        return None
    parsed = pd.to_datetime(value, errors="coerce")
    if pd.isna(parsed):
        return None
    return str(pd.Timestamp(parsed).normalize().date())


def _component(
    key: str,
    weight: float,
    *,
    score: float = 0.0,
    coverage: float = 0.0,
    status: str = "missing",
    data_date: str | None = None,
    available_date: str | None = None,
    reasons: list[str] | None = None,
    risks: list[str] | None = None,
    flags: list[str] | None = None,
    details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "key": key,
        "name": COMPONENT_NAMES[key],
        "weight": round(float(weight), 6),
        "score": round(clamp(score), 6),
        "coverage": round(clamp(coverage), 6),
        "status": status,
        "data_date": data_date,
        "available_date": available_date,
        "reasons": list(reasons or []),
        "risks": list(risks or []),
        "flags": sort_flags(flags or []),
        "details": details or {},
    }


def missing_component(
    key: str,
    *,
    policy: dict[str, Any],
    flag: str,
    risk: str,
    details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """构造缺失组件（0 分、0 覆盖），用于无基准的观察名单或整体缺失。"""
    return _component(
        key,
        float(policy["weights"][key]),
        status="missing",
        risks=[risk] if risk else [],
        flags=[flag] if flag else [],
        details=details or {},
    )


def prepare_observation(
    frame: pd.DataFrame | None,
    *,
    as_of: pd.Timestamp,
    field: str | None = None,
) -> pd.DataFrame:
    """整理为 date/value/available_date 并按 PIT 截断；缺失不填充。"""
    columns = ["date", "value", "available_date"]
    if frame is None or frame.empty:
        return pd.DataFrame(columns=columns)
    work = frame
    if field and "field" in work.columns:
        work = work[work["field"].astype(str) == str(field)]
        if work.empty:
            return pd.DataFrame(columns=columns)
    if "value" not in work.columns:
        if field and field in work.columns:
            work = work.rename(columns={field: "value"})
        elif "shares" in work.columns:
            work = work.rename(columns={"shares": "value"})
        else:
            return pd.DataFrame(columns=columns)
    if "date" not in work.columns:
        return pd.DataFrame(columns=columns)
    dates = pd.to_datetime(work["date"], errors="coerce")
    values = pd.to_numeric(work["value"], errors="coerce").astype("float64")
    available = pd.Series(pd.NaT, index=work.index)
    for col in ("available_date", "release_date"):
        if col in work.columns:
            available = available.fillna(pd.to_datetime(work[col], errors="coerce"))
    available = available.fillna(dates)
    out = pd.DataFrame(
        {
            "date": dates.dt.normalize(),
            "value": values,
            "available_date": available.dt.normalize(),
        }
    )
    finite = np.isfinite(out["value"].to_numpy())
    valid = out["date"].notna().to_numpy() & out["available_date"].notna().to_numpy() & finite
    out = out.loc[valid]
    cutoff = pd.Timestamp(as_of).normalize()
    out = out[(out["date"] <= cutoff) & (out["available_date"] <= cutoff)]
    if out.empty:
        return pd.DataFrame(columns=columns)
    out = out.sort_values(["date", "available_date"], kind="mergesort")
    out = out.drop_duplicates(subset=["date"], keep="last")
    return out[columns].reset_index(drop=True)


_CALENDAR_CACHE: dict[int, tuple[object, list[pd.Timestamp]]] = {}


def _normalize_trading_dates(
    trading_dates: list[pd.Timestamp] | tuple[pd.Timestamp, ...] | pd.DatetimeIndex | None,
) -> list[pd.Timestamp] | None:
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
) -> bool:
    """判断某月是否已经走完；日历优先，缺失时回退到自然月末。"""
    end = pd.Timestamp(month_end).normalize()
    cutoff = pd.Timestamp(as_of).normalize()
    if cutoff >= end:
        return True
    if trading_dates is not None:
        calendar = _normalize_trading_dates(trading_dates)
        return _month_completed_in_calendar(end, cutoff, calendar or [])
    return False


def monthly_series(
    frame: pd.DataFrame | None,
    *,
    as_of: pd.Timestamp,
    field: str | None = None,
    trading_dates: list[pd.Timestamp] | tuple[pd.Timestamp, ...] | pd.DatetimeIndex | None = None,
) -> pd.DataFrame:
    """把日/月观测整理成已走完月份的月度序列（每月取最后一条观测）。"""
    columns = ["month", "date", "available_date", "value"]
    obs = prepare_observation(frame, as_of=as_of, field=field)
    if obs.empty:
        return pd.DataFrame(columns=columns)
    work = obs
    work["month_period"] = work["date"].dt.to_period("M")
    work = work.sort_values(["date", "available_date"], kind="mergesort")
    monthly = work.drop_duplicates(subset=["month_period"], keep="last").copy()
    cutoff = pd.Timestamp(as_of).normalize()
    calendar = _normalize_trading_dates(trading_dates)
    keep: list[int] = []
    for idx, period in zip(monthly.index, monthly["month_period"], strict=False):
        month_end = pd.Timestamp(period.end_time).normalize()
        if cutoff >= month_end or (
            calendar is not None and _month_completed_in_calendar(month_end, cutoff, calendar)
        ):
            keep.append(idx)
    monthly = monthly.loc[keep].copy()
    if monthly.empty:
        return pd.DataFrame(columns=columns)
    monthly["month"] = monthly["month_period"].dt.to_timestamp("M")
    return monthly[columns].reset_index(drop=True)


def expanding_percentile(
    values: pd.Series,
    *,
    min_periods: int,
    direction: int = 1,
) -> pd.Series:
    """扩展分位得分：t 时只用 <=t 的非缺失观测，返回 [0,1]。"""
    numeric = pd.to_numeric(values, errors="coerce").to_numpy(dtype="float64")
    out = np.full(len(numeric), np.nan, dtype="float64")
    seen: list[float] = []
    for idx, value in enumerate(numeric):
        if np.isnan(value):
            continue
        bisect.insort(seen, float(value))
        if len(seen) >= int(min_periods):
            rank = bisect.bisect_right(seen, float(value)) / len(seen)
            out[idx] = rank if direction > 0 else 1.0 - rank
    return pd.Series(out, index=values.index)


_FIELD_LABELS = {"pe": "PE", "pb": "PB", "dy": "股息率"}


def score_valuation(
    raw_metrics: dict[str, pd.DataFrame | None],
    *,
    as_of: pd.Timestamp | str,
    policy: dict[str, Any],
    benchmark_type: str,
    trading_dates: list[pd.Timestamp] | tuple[pd.Timestamp, ...] | pd.DatetimeIndex | None = None,
) -> dict[str, Any]:
    """估值组件：申万 pe/pb/dy 或中证 pe，扩展分位，至少 36 个月。"""
    ts = pd.Timestamp(as_of).normalize()
    cfg = policy["valuation"]
    block = cfg[benchmark_type]
    min_months = int(cfg.get("min_months", 36))
    negative_flag = str(cfg.get("negative_earnings_flag") or "negative_earnings")
    weight = float(policy["weights"]["valuation"])
    total_score = 0.0
    total_coverage = 0.0
    metric_rows: list[dict[str, Any]] = []
    flags: list[str] = []
    reasons: list[str] = []
    risks: list[str] = []
    data_dates: list[str] = []
    available_dates: list[str] = []
    saw_insufficient = False
    negative_earnings_any = False

    for metric in block.get("metrics") or []:
        field = str(metric["field"])
        direction = int(metric.get("direction", -1))
        metric_weight = float(metric.get("weight", 1.0))
        label = _FIELD_LABELS.get(field, field.upper())
        monthly = monthly_series(
            raw_metrics.get(field),
            as_of=ts,
            field=field,
            trading_dates=trading_dates,
        )
        if monthly.empty:
            flags.append("valuation_missing")
            risks.append(f"估值缺失：{label} 无可用月度数据（不插补）")
            metric_rows.append(
                {
                    "field": field,
                    "label": label,
                    "weight": round(metric_weight, 6),
                    "status": "missing",
                    "value": None,
                    "score": 0.0,
                    "coverage": 0.0,
                    "percentile": None,
                    "data_date": None,
                    "available_date": None,
                    "observations": 0,
                    "negative_earnings": False,
                }
            )
            continue
        latest = monthly.iloc[-1]
        value = float(latest["value"])
        data_date = _date_str(latest["date"])
        available_date = _date_str(latest["available_date"])
        if data_date:
            data_dates.append(data_date)
        if available_date:
            available_dates.append(available_date)
        negative_earnings = field == "pe" and value <= 0
        if negative_earnings:
            negative_earnings_any = True
            metric_score = 0.0
            percentile = None
            flags.append(negative_flag)
            if len(monthly) < min_months:
                metric_coverage = 0.0
                status = "insufficient_history"
                saw_insufficient = True
                flags.append("valuation_insufficient_history")
                risks.append(
                    f"PE<=0（{value:.2f}）且有效月度样本 {len(monthly)} < {min_months} 个月："
                    f"估值分记 0 分并标记 {negative_flag}"
                )
            else:
                metric_coverage = 1.0
                status = "ok"
                risks.append(f"PE<=0（{value:.2f}）：估值分记 0 分并标记 {negative_flag}")
        else:
            scores = expanding_percentile(
                monthly["value"], min_periods=min_months, direction=direction
            )
            current_score = scores.iloc[-1]
            percentile = float(current_score) if pd.notna(current_score) else None
            if pd.isna(current_score):
                metric_score = 0.0
                metric_coverage = 0.0
                status = "insufficient_history"
                saw_insufficient = True
                flags.append("valuation_insufficient_history")
                risks.append(
                    f"估值历史不足：{label} 有效月度样本 {len(monthly)} < {min_months} 个月"
                )
            else:
                metric_score = float(current_score)
                metric_coverage = 1.0
                status = "ok"
        total_score += metric_weight * metric_score
        total_coverage += metric_weight * metric_coverage
        metric_rows.append(
            {
                "field": field,
                "label": label,
                "weight": round(metric_weight, 6),
                "status": status,
                "value": round(value, 6),
                "score": round(metric_score, 6),
                "coverage": round(metric_coverage, 6),
                "percentile": None if percentile is None else round(percentile, 6),
                "data_date": data_date,
                "available_date": available_date,
                "observations": int(len(monthly)),
                "negative_earnings": bool(negative_earnings),
            }
        )

    coverage = clamp(total_coverage)
    score = clamp(total_score)
    if negative_earnings_any:
        # PE<=0 时估值分统一记 0 分；PB/股息率明细仍保留用于诊断，但不抬高组件得分。
        score = 0.0
    if coverage >= 1.0 - 1e-9:
        status = "ok"
    elif coverage > 0:
        status = "partial"
    elif saw_insufficient:
        status = "insufficient_history"
    else:
        status = "missing"
    if status in ("ok", "partial"):
        value_parts = [
            f"{row['label']} {row['value']:.2f}"
            for row in metric_rows
            if row["value"] is not None
        ]
        reasons.append(
            f"估值得分 {score:.2f}（{benchmark_type.upper()} 扩展分位，"
            f"{'、'.join(value_parts) if value_parts else '无可用值'}）"
        )
    return _component(
        "valuation",
        weight,
        score=score,
        coverage=coverage,
        status=status,
        data_date=max(data_dates) if data_dates else None,
        available_date=max(available_dates) if available_dates else None,
        reasons=reasons,
        risks=risks,
        flags=flags,
        details={
            "benchmark_type": benchmark_type,
            "min_months": min_months,
            "method": "expanding_percentile",
            "metrics": metric_rows,
        },
    )


def score_trend(
    raw_close: pd.DataFrame | None,
    *,
    as_of: pd.Timestamp | str,
    policy: dict[str, Any],
    trading_dates: list[pd.Timestamp] | tuple[pd.Timestamp, ...] | pd.DatetimeIndex | None = None,
) -> dict[str, Any]:
    """趋势组件：月线 close 对 MA6/MA12 三条件，各占 1/3。"""
    ts = pd.Timestamp(as_of).normalize()
    cfg = policy["trend"]
    fast = int(cfg.get("fast_ma_months", 6))
    slow = int(cfg.get("slow_ma_months", 12))
    min_months = int(cfg.get("min_months", slow))
    weight = float(policy["weights"]["trend"])
    monthly = monthly_series(raw_close, as_of=ts, field="close", trading_dates=trading_dates)
    if monthly.empty:
        return _component(
            "trend",
            weight,
            status="missing",
            reasons=[],
            risks=["趋势缺失：无可用月线收盘价（不插补）"],
            flags=["trend_missing"],
            details={
                "fast_ma_months": fast,
                "slow_ma_months": slow,
                "min_months": min_months,
                "observations": 0,
            },
        )
    data_date = _date_str(monthly.iloc[-1]["date"])
    available_date = _date_str(monthly.iloc[-1]["available_date"])
    if len(monthly) < max(slow, min_months):
        return _component(
            "trend",
            weight,
            status="insufficient_history",
            data_date=data_date,
            available_date=available_date,
            risks=[f"趋势历史不足：月线样本 {len(monthly)} < {max(slow, min_months)} 个月"],
            flags=["trend_insufficient_history"],
            details={
                "fast_ma_months": fast,
                "slow_ma_months": slow,
                "min_months": min_months,
                "observations": int(len(monthly)),
            },
        )
    closes = pd.to_numeric(monthly["value"], errors="coerce").astype(float)
    latest = float(closes.iloc[-1])
    ma_fast = float(closes.iloc[-fast:].mean())
    ma_slow = float(closes.iloc[-slow:].mean())
    conditions = {
        "close_gt_ma_fast": bool(latest > ma_fast),
        "close_gt_ma_slow": bool(latest > ma_slow),
        "ma_fast_gt_ma_slow": bool(ma_fast > ma_slow),
    }
    passed = sum(1 for value in conditions.values() if value)
    score = passed / 3.0
    reasons = [
        f"趋势 {passed}/3 条件满足（close {latest:.2f}，MA{fast} {ma_fast:.2f}，MA{slow} {ma_slow:.2f}）"
    ]
    risks: list[str] = []
    if passed == 0:
        risks.append("趋势三项条件均未满足")
    return _component(
        "trend",
        weight,
        score=score,
        coverage=1.0,
        status="ok",
        data_date=data_date,
        available_date=available_date,
        reasons=reasons,
        risks=risks,
        details={
            "fast_ma_months": fast,
            "slow_ma_months": slow,
            "min_months": min_months,
            "observations": int(len(monthly)),
            "close": round(latest, 6),
            "ma_fast": round(ma_fast, 6),
            "ma_slow": round(ma_slow, 6),
            "conditions": conditions,
            "passed": int(passed),
        },
    )


def score_relative_strength(
    raw_close: pd.DataFrame | None,
    benchmark_close: pd.DataFrame | None,
    *,
    as_of: pd.Timestamp | str,
    policy: dict[str, Any],
    benchmark_ref: str = "",
    trading_dates: list[pd.Timestamp] | tuple[pd.Timestamp, ...] | pd.DatetimeIndex | None = None,
) -> dict[str, Any]:
    """相对强弱组件：6 个月相对中证全指 000985 的超额收益扩展分位，至少 24 个月。"""
    ts = pd.Timestamp(as_of).normalize()
    cfg = policy["relative_strength"]
    lookback = int(cfg.get("lookback_months", 6))
    min_months = int(cfg.get("min_months", 24))
    weight = float(policy["weights"]["relative_strength"])
    exp = monthly_series(raw_close, as_of=ts, field="close", trading_dates=trading_dates)
    bench = monthly_series(benchmark_close, as_of=ts, field="close", trading_dates=trading_dates)
    base_details = {
        "lookback_months": lookback,
        "min_months": min_months,
        "benchmark_ref": benchmark_ref or str((cfg.get("benchmark") or {}).get("ref") or ""),
        "method": str(cfg.get("method") or "lookback_return_diff"),
        "observations": 0,
    }
    if exp.empty:
        return _component(
            "relative_strength",
            weight,
            risks=["相对强弱缺失：标的月线收盘价不可用"],
            flags=["relative_strength_missing"],
            details=base_details,
        )
    if bench.empty:
        return _component(
            "relative_strength",
            weight,
            risks=["相对强弱缺失：基准 000985 月线收盘价不可用"],
            flags=["relative_strength_missing"],
            details=base_details,
        )
    merged = (
        exp[["month", "date", "value"]]
        .rename(columns={"value": "exp_value"})
        .merge(
            bench[["month", "value"]].rename(columns={"value": "bench_value"}),
            on="month",
            how="inner",
        )
        .sort_values("month")
    )
    data_date = _date_str(merged.iloc[-1]["date"]) if not merged.empty else None
    if len(merged) <= lookback:
        return _component(
            "relative_strength",
            weight,
            status="insufficient_history",
            data_date=data_date,
            risks=[f"相对强弱历史不足：对齐月度样本 {len(merged)} <= {lookback} 个月"],
            flags=["relative_strength_insufficient_history"],
            details={**base_details, "observations": int(len(merged))},
        )
    exp_prev = merged["exp_value"].shift(lookback).where(merged["exp_value"].shift(lookback) > 0)
    bench_prev = merged["bench_value"].shift(lookback).where(merged["bench_value"].shift(lookback) > 0)
    exp_ret = merged["exp_value"] / exp_prev - 1.0
    bench_ret = merged["bench_value"] / bench_prev - 1.0
    rel = (exp_ret - bench_ret).replace([np.inf, -np.inf], np.nan)
    rel_frame = merged.assign(relative_return=rel).dropna(subset=["relative_return"])
    if len(rel_frame) < min_months:
        return _component(
            "relative_strength",
            weight,
            status="insufficient_history",
            data_date=data_date,
            risks=[
                f"相对强弱历史不足：有效月度样本 {len(rel_frame)} < {min_months} 个月"
            ],
            flags=["relative_strength_insufficient_history"],
            details={**base_details, "observations": int(len(rel_frame))},
        )
    scores = expanding_percentile(
        rel_frame["relative_return"], min_periods=min_months, direction=1
    )
    current_score = scores.iloc[-1]
    latest = rel_frame.iloc[-1]
    score = float(current_score) if pd.notna(current_score) else 0.0
    coverage = 1.0 if pd.notna(current_score) else 0.0
    reasons = [
        f"相对强弱得分 {score:.2f}（近 {lookback} 个月超额收益 "
        f"{float(latest['relative_return']):+.2%}，扩展分位 {score:.2f}）"
    ]
    return _component(
        "relative_strength",
        weight,
        score=score,
        coverage=coverage,
        status="ok" if coverage > 0 else "insufficient_history",
        data_date=_date_str(latest["date"]),
        reasons=reasons,
        flags=[] if coverage > 0 else ["relative_strength_insufficient_history"],
        details={
            **base_details,
            "observations": int(len(rel_frame)),
            "latest_relative_return": round(float(latest["relative_return"]), 6),
            "percentile": round(score, 6),
        },
    )


def score_flow(
    frame: pd.DataFrame | None,
    *,
    as_of: pd.Timestamp | str,
    policy: dict[str, Any],
    source_dataset: str = "",
    code: str = "",
) -> dict[str, Any]:
    """资金流组件：20 日份额变化；缺失记 0 分 0 覆盖，不重算分母。"""
    ts = pd.Timestamp(as_of).normalize()
    cfg = policy["flow"]
    field = str(cfg.get("field") or "shares")
    window = int(cfg.get("window_days", 20))
    min_points = int(cfg.get("min_points", window + 1))
    max_age = int(cfg.get("max_age_days", 10))
    lag_days = int(cfg.get("available_lag_days", 1))
    scale = float(cfg.get("score_scale_pct", 0.10))
    weight = float(policy["weights"]["flow"])
    base_details = {
        "window_days": window,
        "min_points": min_points,
        "max_age_days": max_age,
        "available_lag_days": lag_days,
        "score_scale_pct": scale,
        "source_dataset": source_dataset,
        "code": code,
        "observations": 0,
    }
    if frame is None or frame.empty:
        return _component(
            "flow",
            weight,
            risks=["资金流缺失：无可用份额数据（记 0 分、0 覆盖，不重算分母）"],
            flags=["flow_missing"],
            details=base_details,
        )
    work = frame.copy()
    if "field" in work.columns:
        work = work[work["field"].astype(str) == field]
    if "value" not in work.columns:
        if field in work.columns:
            work = work.rename(columns={field: "value"})
        elif "shares" in work.columns:
            work = work.rename(columns={"shares": "value"})
        else:
            return _component(
                "flow",
                weight,
                risks=["资金流缺失：份额数据缺少 value 列"],
                flags=["flow_missing"],
                details=base_details,
            )
    if "date" not in work.columns or work.empty:
        return _component(
            "flow",
            weight,
            risks=["资金流缺失：份额数据为空"],
            flags=["flow_missing"],
            details=base_details,
        )
    dates = pd.to_datetime(work["date"], errors="coerce").dt.normalize()
    values = pd.to_numeric(work["value"], errors="coerce")
    available = dates + pd.Timedelta(days=lag_days)
    obs = pd.DataFrame({"date": dates, "value": values, "available_date": available})
    obs = obs.replace([np.inf, -np.inf], np.nan).dropna(subset=["date", "value", "available_date"])
    obs = obs[(obs["date"] <= ts) & (obs["available_date"] <= ts)]
    if obs.empty:
        return _component(
            "flow",
            weight,
            risks=["资金流缺失：as_of 前无已可用份额观测"],
            flags=["flow_missing"],
            details=base_details,
        )
    obs = obs.sort_values(["date", "available_date"], kind="mergesort")
    obs = obs.drop_duplicates(subset=["date"], keep="last").reset_index(drop=True)
    latest = obs.iloc[-1]
    latest_date = pd.Timestamp(latest["date"]).normalize()
    available_date = pd.Timestamp(latest["available_date"]).normalize()
    age_days = int(max(0, (ts - available_date).days))
    details = {
        **base_details,
        "observations": int(len(obs)),
        "data_date": _date_str(latest_date),
        "available_date": _date_str(available_date),
        "age_days": age_days,
        "latest_value": round(float(latest["value"]), 6),
    }
    if age_days > max_age:
        return _component(
            "flow",
            weight,
            status="stale",
            data_date=_date_str(latest_date),
            available_date=_date_str(available_date),
            risks=[f"资金流份额数据超龄（可用日年龄 {age_days} 天 > {max_age} 天，不前向填充）"],
            flags=["flow_stale"],
            details=details,
        )
    if len(obs) < min_points:
        return _component(
            "flow",
            weight,
            status="insufficient_history",
            data_date=_date_str(latest_date),
            available_date=_date_str(available_date),
            risks=[f"资金流历史不足：份额样本 {len(obs)} < {min_points} 条"],
            flags=["flow_insufficient_history"],
            details=details,
        )
    base = float(obs["value"].iloc[-1 - window])
    current = float(obs["value"].iloc[-1])
    if base <= 0 or current < 0:
        return _component(
            "flow",
            weight,
            status="missing",
            data_date=_date_str(latest_date),
            available_date=_date_str(available_date),
            risks=["资金流缺失：份额基数无效（<=0），不插补、不重算分母"],
            flags=["flow_missing"],
            details=details,
        )
    change_pct = current / base - 1.0
    score = clamp(0.5 + change_pct / (2.0 * scale))
    details = {
        **details,
        "base_value": round(base, 6),
        "change_pct": round(change_pct, 6),
        "score": round(score, 6),
    }
    reasons = [
        f"资金流 {window} 日份额变化 {change_pct:+.2%}（{source_dataset or '份额'}，得分 {score:.2f}）"
    ]
    return _component(
        "flow",
        weight,
        score=score,
        coverage=1.0,
        status="ok",
        data_date=_date_str(latest_date),
        available_date=_date_str(available_date),
        reasons=reasons,
        details=details,
    )


def compose_components(
    components: dict[str, dict[str, Any]],
    policy: dict[str, Any],
) -> dict[str, Any]:
    """按固定权重合成 score/coverage 与等级；缺项不重算分母。"""
    weights = policy["weights"]
    score = 0.0
    coverage = 0.0
    for key in COMPONENT_ORDER:
        weight = float(weights[key])
        component = components.get(key) or {}
        score += weight * float(component.get("score") or 0.0)
        coverage += weight * float(component.get("coverage") or 0.0)
    score = clamp(score)
    coverage = clamp(coverage)
    grades = policy["grades"]
    attention = grades["attention"]
    not_now = grades["not_now"]
    insufficient = grades["insufficient"]
    observe = grades["observe"]
    if (
        score >= float(attention.get("score_min", 0.60)) - 1e-12
        and coverage >= float(attention.get("coverage_min", 0.75)) - 1e-12
    ):
        stance = str(attention.get("stance") or "关注")
        direction = str(attention.get("direction") or "positive")
    elif (
        score <= float(not_now.get("score_max", 0.40)) + 1e-12
        and coverage >= float(not_now.get("coverage_min", 0.50)) - 1e-12
    ):
        stance = str(not_now.get("stance") or "暂不关注")
        direction = str(not_now.get("direction") or "negative")
    elif coverage < float(insufficient.get("coverage_below", 0.50)) - 1e-12:
        stance = str(insufficient.get("stance") or "数据不足")
        direction = str(insufficient.get("direction") or "insufficient")
    else:
        stance = str(observe.get("stance") or "观察")
        direction = str(observe.get("direction") or "neutral")
    return {
        "score": round(score, 6),
        "coverage": round(coverage, 6),
        "stance": stance,
        "direction": direction,
    }


def collect_item_reasons_risks_flags(
    components: dict[str, dict[str, Any]],
    *,
    grade: dict[str, Any],
    extra_reasons: list[str] | None = None,
    extra_risks: list[str] | None = None,
    extra_flags: list[str] | None = None,
) -> tuple[list[str], list[str], list[str]]:
    """按固定顺序汇总理由/风险/flags：组件顺序 valuation→trend→relative_strength→flow。"""
    reasons: list[str] = []
    risks: list[str] = []
    flags: list[str] = []
    for key in COMPONENT_ORDER:
        component = components.get(key) or {}
        reasons.extend(str(item) for item in component.get("reasons") or [])
        risks.extend(str(item) for item in component.get("risks") or [])
        flags.extend(str(item) for item in component.get("flags") or [])
    reasons.append(
        f"综合得分 {float(grade['score']):.2f}、覆盖率 {float(grade['coverage']):.2f} → {grade['stance']}"
    )
    for item in extra_reasons or []:
        if item:
            reasons.append(str(item))
    for item in extra_risks or []:
        if item:
            risks.append(str(item))
    flags.extend(str(item) for item in extra_flags or [] if str(item))
    return reasons, risks, sort_flags(flags)
