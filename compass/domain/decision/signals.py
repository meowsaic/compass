"""决策层信号计算：赔率分、ERP、趋势与风险状态。

所有函数遵循同一组口径：
- point-in-time：只用决策日及之前已可用的观测（`available_date`，缺省为观测日+滞后）；
- 扩展分位：历史分位只用当期及之前的样本，不使用全样本分位；
- 缺数据不插补、不归一化：缺失项保持 None，加权合成时缺失项贡献 0，
  分母仍是配置中的全部权重，不按可得权重重算。
"""
from __future__ import annotations

import bisect
import logging
import math
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def _clamp(value: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, float(value)))


def _clean_obs(
    frame: pd.DataFrame | None,
    *,
    as_of: pd.Timestamp | None = None,
    lag_days: int = 0,
    scale: float = 1.0,
) -> pd.DataFrame:
    """把原始观测整理为 date/value/available_date，并按 PIT 截断。"""
    columns = ["date", "value", "available_date"]
    if frame is None or frame.empty:
        return pd.DataFrame(columns=columns)
    work = frame.copy()
    if "value" not in work.columns:
        # 兼容传入单列序列：取除 date/available_date/release_date 外的第一列
        candidates = [
            col for col in work.columns if col not in {"date", "value", "available_date", "release_date"}
        ]
        if not candidates:
            return pd.DataFrame(columns=columns)
        work = work.rename(columns={candidates[0]: "value"})
    if "date" not in work.columns:
        work = work.reset_index().rename(columns={work.index.name or "index": "date"})
    dates = pd.to_datetime(work["date"], errors="coerce")
    avail = pd.Series([pd.NaT] * len(work), index=work.index)
    for col in ("available_date", "release_date"):
        if col in work.columns:
            parsed = pd.to_datetime(work[col], errors="coerce")
            avail = avail.fillna(parsed)
    avail = avail.fillna(dates) + pd.Timedelta(days=int(lag_days))
    values = pd.to_numeric(work["value"], errors="coerce")
    out = pd.DataFrame({"date": dates, "value": values, "available_date": avail})
    extra_columns = [col for col in ("ref", "field") if col in work.columns]
    for col in extra_columns:
        out[col] = work[col]
    out = out.replace([np.inf, -np.inf], np.nan).dropna(subset=["date", "available_date", "value"])
    if not math.isclose(scale, 1.0):
        out["value"] = out["value"] * float(scale)
    if as_of is not None:
        cutoff = pd.Timestamp(as_of).normalize()
        out = out[(out["date"] <= cutoff) & (out["available_date"] <= cutoff)]
    if out.empty:
        return pd.DataFrame(columns=columns + extra_columns)
    # 业务键去重：同一报告期/指标按最新可用日保留，不按 value 大小排序，
    # 且同一天可用的不同报告期/指标不会被误删。同业务键同可用日冲突值
    # 按输入顺序确定性保留最后一条并记录警告。
    business_key = ["date", *extra_columns]
    out = out.sort_values(["available_date", "date"], kind="mergesort")
    conflict_mask = out.duplicated(subset=[*business_key, "available_date"], keep=False)
    if bool(conflict_mask.any()):
        conflict_groups = 0
        for _key, group in out.loc[conflict_mask].groupby(
            [*business_key, "available_date"], dropna=False
        ):
            if group["value"].nunique(dropna=False) > 1:
                conflict_groups += 1
        if conflict_groups:
            logger.warning(
                "观测存在同业务键同可用日的冲突值，已按输入顺序保留最后一条（%d 组）",
                conflict_groups,
            )
    out = out.drop_duplicates(subset=business_key, keep="last")
    return out[columns + extra_columns].reset_index(drop=True)


def _decision_calendar(
    frames: list[pd.DataFrame], as_of: pd.Timestamp
) -> pd.DatetimeIndex:
    """按自然月末生成评价日历；as_of 非月末时追加 as_of 作为当前点。"""
    dates = [frame["date"].min() for frame in frames if frame is not None and not frame.empty]
    if not dates:
        return pd.DatetimeIndex([])
    start = min(dates).to_period("M").to_timestamp("M")
    if start < min(dates):
        start = (start.to_period("M") + 1).to_timestamp("M")
    months = pd.date_range(start=start, end=as_of, freq="ME")
    points = list(months)
    if not points or points[-1] < as_of:
        points.append(as_of)
    return pd.DatetimeIndex(sorted(set(points)))


def _align_pit_fresh(
    obs: pd.DataFrame,
    calendar: pd.DatetimeIndex,
    *,
    max_age_days: int | None,
) -> tuple[pd.Series, pd.Series]:
    """PIT 对齐，并标出每个日历点是否匹配到一条新观测（非前向填充）。"""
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


def _align_pit(
    obs: pd.DataFrame,
    calendar: pd.DatetimeIndex,
    *,
    max_age_days: int | None,
) -> pd.Series:
    """把观测按可用日落到日历：t 只用 available_date <= t 且未超龄的最后一条。"""
    values, _ = _align_pit_fresh(obs, calendar, max_age_days=max_age_days)
    return values


def _latest_observation(obs: pd.DataFrame, as_of: pd.Timestamp) -> dict[str, Any] | None:
    if obs is None or obs.empty:
        return None
    row = obs.iloc[-1]
    data_date = pd.Timestamp(row["date"]).normalize()
    available = pd.Timestamp(row["available_date"]).normalize()
    return {
        "data_date": str(data_date.date()),
        "available_date": str(available.date()),
        "age_days": int(max(0, (as_of - available).days)),
        "observation_age_days": int(max(0, (as_of - data_date).days)),
        "raw_value": float(row["value"]),
    }


def _freshness(age_days: int | None, max_age_days: int | None, policy: dict[str, Any]) -> float:
    if age_days is None or max_age_days is None or int(max_age_days) <= 0:
        return 0.0
    ratio = float((policy.get("confidence") or {}).get("freshness_full_age_ratio", 0.5))
    full = float(max_age_days) * _clamp(ratio, 0.0, 1.0)
    age = float(age_days)
    if age <= full:
        return 1.0
    span = float(max_age_days) - full
    if span <= 0:
        return 0.0
    return _clamp(1.0 - (age - full) / span)


def _confidence_tier(score: float, policy: dict[str, Any]) -> str:
    cfg = policy.get("confidence") or {}
    if score >= float(cfg.get("high", 0.8)):
        return "高"
    if score >= float(cfg.get("medium", 0.5)):
        return "中"
    return "低"


def _expanding_z(s: pd.Series, min_periods: int = 2) -> pd.Series:
    mean = s.expanding(min_periods=min_periods).mean()
    std = s.expanding(min_periods=min_periods).std(ddof=1)
    return (s - mean) / std.where(std > 0)


def _expanding_ecdf(s: pd.Series, min_periods: int = 36) -> pd.Series:
    """扩展经验分布：[0,1]，t 时只用 <=t 的非缺失观测。"""
    values = pd.to_numeric(s, errors="coerce").to_numpy(dtype="float64")
    out = np.full(len(values), np.nan)
    seen: list[float] = []
    for idx, value in enumerate(values):
        if np.isnan(value):
            continue
        below = bisect.bisect_right(seen, float(value))
        bisect.insort(seen, float(value))
        if len(seen) >= min_periods:
            out[idx] = (below + 1) / len(seen)
    return pd.Series(out, index=s.index)


def expanding_percentile_score(
    values: pd.Series, *, min_periods: int = 36, direction: int = 1
) -> pd.Series:
    """PIT 扩展分位得分：先做扩展 Z 值，再映射到扩展经验分布；方向 -1 取反。"""
    s = pd.to_numeric(values, errors="coerce")
    z = _expanding_z(s, min_periods=2)
    rank = _expanding_ecdf(z, min_periods=min_periods)
    return rank if direction > 0 else 1.0 - rank


def _latest_value(series: pd.Series) -> float | None:
    if series is None or len(series) == 0:
        return None
    value = series.iloc[-1]
    return None if pd.isna(value) else float(value)


def _status_reason(
    meta: dict[str, Any] | None,
    *,
    stale: bool,
    value: float | None,
    score: float | None,
    min_months: int,
    max_age_days: int | None,
) -> tuple[str, str]:
    if meta is None:
        return "missing", "无可用观测数据"
    if stale:
        return "missing", f"最新观测已超龄（{meta['age_days']} 天 > {max_age_days} 天）"
    if value is None:
        return "missing", "当前时点没有可用观测（未发布或数据缺口）"
    if score is None:
        return "insufficient_history", f"扩展分位有效样本不足（需要至少 {min_months} 个月）"
    return "ok", ""


def build_odds_score(
    raw: dict[str, pd.DataFrame | None],
    as_of: pd.Timestamp | str,
    policy: dict[str, Any],
) -> dict[str, Any]:
    """六项核心赔率分：全部 PIT 扩展分位；缺失不插补、合成不按可得权重重算。"""
    ts = pd.Timestamp(as_of).normalize()
    odds_cfg = policy.get("odds") or {}
    specs = list(odds_cfg.get("indicators") or [])
    min_months = int(odds_cfg.get("min_months", 36))
    cleaned: dict[str, pd.DataFrame] = {}
    for spec in specs:
        key = str(spec["key"])
        cleaned[key] = _clean_obs(
            raw.get(key),
            as_of=ts,
            lag_days=int(spec.get("lag_days", 0)),
            scale=float(spec.get("scale", 1.0)),
        )
    calendar = _decision_calendar(list(cleaned.values()), ts)
    total_weight = sum(float(spec.get("weight", 1.0)) for spec in specs)
    rows: list[dict[str, Any]] = []
    weighted_sum = 0.0
    available_weight = 0.0
    freshness_sum = 0.0
    sources_ok = 0
    usable_period_sum = 0

    for spec in specs:
        key = str(spec["key"])
        obs = cleaned[key]
        max_age = spec.get("max_age_days")
        max_age_int = int(max_age) if max_age is not None else None
        weight = float(spec.get("weight", 1.0))
        aligned, fresh = _align_pit_fresh(obs, calendar, max_age_days=max_age_int)
        transform = str(spec.get("transform") or "")
        if transform == "yoy12":
            values = aligned.pct_change(12, fill_method=None) * 100.0
        elif transform:
            raise ValueError(f"未知赔率变换：{transform}")
        else:
            values = aligned
        direction = int(spec.get("direction", 1))
        # 只有新观测进入扩展分位样本，避免同一前向填充值被重复计数
        scores_unique = expanding_percentile_score(
            values.where(fresh), min_periods=min_months, direction=direction
        )
        scores = scores_unique.ffill().where(values.notna())
        meta = _latest_observation(obs, ts)
        stale = bool(
            meta is not None and max_age_int is not None and meta["age_days"] > max_age_int
        )
        current_value = _latest_value(values)
        current_score = _latest_value(scores)
        status, reason = _status_reason(
            meta,
            stale=stale,
            value=current_value,
            score=current_score,
            min_months=min_months,
            max_age_days=max_age_int,
        )
        usable_periods = int(scores_unique.notna().sum())
        hist_coverage = (usable_periods / len(calendar)) if len(calendar) else 0.0
        freshness = _freshness(meta["age_days"] if meta else None, max_age_int, policy)
        if status == "ok" and current_score is not None:
            weighted_sum += weight * current_score
            available_weight += weight
            freshness_sum += weight * freshness
            sources_ok += 1
            usable_period_sum += usable_periods
        row = {
            "key": key,
            "name": str(spec.get("name") or key),
            "dataset": str(spec.get("dataset") or ""),
            "field": str(spec.get("field") or ""),
            "direction": direction,
            "weight": weight,
            "unit": str(spec.get("unit") or ""),
            "status": status,
            "value": current_value,
            "score": current_score,
            "coverage": round(hist_coverage, 4),
            "usable_periods": usable_periods,
            "calendar_periods": int(len(calendar)),
            "min_periods": min_months,
            "data_date": meta["data_date"] if meta else None,
            "available_date": meta["available_date"] if meta else None,
            "age_days": meta["age_days"] if meta else None,
            "observation_age_days": meta["observation_age_days"] if meta else None,
            "freshness": round(freshness, 4) if status == "ok" else 0.0,
            "reason": reason,
        }
        rows.append(row)

    coverage = (available_weight / total_weight) if total_weight > 0 else 0.0
    # 关键口径：分母是全部配置权重，缺项不插补、不按可得权重归一化。
    score = _clamp(weighted_sum / total_weight) if (available_weight > 0 and total_weight > 0) else None
    freshness = (freshness_sum / available_weight) if available_weight > 0 else 0.0
    confidence_score = _clamp(coverage * freshness)
    missing = [row["name"] for row in rows if row["status"] != "ok"]
    reasons: list[str] = []
    if score is None:
        reasons.append("六项赔率指标均不可用，赔率分保持缺失")
    else:
        if missing:
            reasons.append(f"缺失项：{'、'.join(missing)}；未插补、未按可得权重归一化")
        reasons.append(
            f"赔率分 {score:.3f}（覆盖率 {coverage:.0%}、置信度 {_confidence_tier(confidence_score, policy)}）"
        )
    return {
        "score": score,
        "status": "ok" if score is not None else "missing",
        "coverage": round(coverage, 4),
        "confidence": {
            "score": round(confidence_score, 4),
            "tier": _confidence_tier(confidence_score, policy),
            "freshness": round(freshness, 4),
        },
        "freshness": round(freshness, 4),
        "available_count": sources_ok,
        "total_count": len(rows),
        "usable_periods": usable_period_sum,
        "min_periods": min_months,
        "as_of": str(ts.date()),
        "calendar_periods": int(len(calendar)),
        "indicators": rows,
        "reasons": reasons,
    }


def build_erp_score(
    pe_frame: pd.DataFrame | None,
    y10_frame: pd.DataFrame | None,
    as_of: pd.Timestamp | str,
    policy: dict[str, Any],
    *,
    pe_fallback_frame: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """ERP = 100/PE − 10Y 国债；PIT 月度对齐后取扩展分位。"""
    ts = pd.Timestamp(as_of).normalize()
    cfg = policy.get("erp") or {}
    min_months = int(cfg.get("min_months", 36))
    pe_lag = int(cfg.get("pe_lag_days", 0))
    y10_lag = int(cfg.get("y10_lag_days", 0))
    pe_obs = _clean_obs(pe_frame, as_of=ts, lag_days=pe_lag)
    pe_fb = _clean_obs(pe_fallback_frame, as_of=ts, lag_days=pe_lag)
    y10_obs = _clean_obs(y10_frame, as_of=ts, lag_days=y10_lag)
    calendar = _decision_calendar([pe_obs, pe_fb, y10_obs], ts)
    pe_primary = _align_pit(pe_obs, calendar, max_age_days=cfg.get("pe_max_age_days", 60))
    pe_backup = _align_pit(pe_fb, calendar, max_age_days=cfg.get("pe_max_age_days", 60))
    pe = pe_primary.combine_first(pe_backup)
    y10 = _align_pit(y10_obs, calendar, max_age_days=cfg.get("y10_max_age_days", 15))
    erp = 100.0 / pe.where(pe > 0) - y10
    direction = int(cfg.get("direction", 1))
    scores = expanding_percentile_score(erp, min_periods=min_months, direction=direction)
    current_erp = _latest_value(erp)
    current_score = _latest_value(scores)
    meta_pe_primary = _latest_observation(pe_obs, ts)
    meta_pe_fallback = _latest_observation(pe_fb, ts)
    current_pe_primary = _latest_value(pe_primary)
    current_pe_fallback = _latest_value(pe_backup)
    if current_pe_primary is not None:
        meta_pe = meta_pe_primary
        pe_source = "primary"
    elif current_pe_fallback is not None:
        meta_pe = meta_pe_fallback
        pe_source = "fallback"
    else:
        meta_pe = meta_pe_primary or meta_pe_fallback
        pe_source = None
    meta_y10 = _latest_observation(y10_obs, ts)
    max_age_pe = cfg.get("pe_max_age_days", 60)
    max_age_y10 = cfg.get("y10_max_age_days", 15)
    stale_pe = bool(meta_pe is not None and meta_pe["age_days"] > int(max_age_pe))
    stale_y10 = bool(meta_y10 is not None and meta_y10["age_days"] > int(max_age_y10))
    stale = stale_pe or stale_y10
    status = "ok"
    reason = ""
    if meta_pe is None or meta_y10 is None:
        status = "missing"
        missing = []
        if meta_pe is None:
            missing.append("沪深300 PE")
        if meta_y10 is None:
            missing.append("10Y 国债")
        reason = f"缺少 {'、'.join(missing)}"
    elif stale:
        status = "missing"
        reason = "PE 或 10Y 国债最新观测超龄"
    elif current_erp is None:
        status = "missing"
        reason = "当前时点没有可用 ERP（PE>0 且 10Y 同时可得才计算）"
    elif current_score is None:
        status = "insufficient_history"
        reason = f"ERP 扩展分位有效样本不足（需要至少 {min_months} 个月）"
    ages = [meta["age_days"] for meta in (meta_pe, meta_y10) if meta is not None]
    age_days = max(ages) if ages else None
    freshness = _freshness(age_days, max(int(max_age_pe), int(max_age_y10)), policy)
    usable_periods = int(scores.notna().sum())
    reasons = [reason] if reason else []
    if current_score is not None:
        reasons.append(f"ERP {current_erp:.2f}% → 得分 {current_score:.3f}")
    data_dates = [meta["data_date"] for meta in (meta_pe, meta_y10) if meta is not None]
    return {
        "score": current_score,
        "coverage": 1.0 if status == "ok" and current_score is not None else 0.0,
        "value": current_erp,
        "pe": _latest_value(pe),
        "y10": _latest_value(y10),
        "pe_source": pe_source,
        "direction": direction,
        "min_periods": min_months,
        "usable_periods": usable_periods,
        "calendar_periods": int(len(calendar)),
        "status": status,
        "data_date": max(data_dates) if data_dates else None,
        "age_days": age_days,
        "freshness": round(freshness, 4) if status == "ok" else 0.0,
        "reasons": reasons,
    }


def _index_daily_series(
    frame: pd.DataFrame | None,
    as_of: pd.Timestamp,
    *,
    max_age_days: int | None,
    lag_days: int = 0,
) -> tuple[pd.Series, dict[str, Any] | None, bool]:
    obs = _clean_obs(frame, as_of=as_of, lag_days=lag_days)
    meta = _latest_observation(obs, as_of)
    stale = bool(meta is not None and max_age_days is not None and meta["age_days"] > int(max_age_days))
    if obs.empty:
        return pd.Series(dtype=float), None, False
    # 日频序列按观测日落点（同一日只留最后一条）
    daily = obs[["date", "value"]].drop_duplicates(subset=["date"], keep="last").sort_values("date")
    series = pd.Series(
        pd.to_numeric(daily["value"], errors="coerce").to_numpy(dtype=float),
        index=pd.DatetimeIndex(daily["date"]),
        name="close",
    ).dropna()
    return series, meta, stale


def build_trend_score(
    index_frame: pd.DataFrame | None,
    as_of: pd.Timestamp | str,
    policy: dict[str, Any],
) -> dict[str, Any]:
    """趋势分：收盘价/均线多空组合，全部使用尾部窗口，不含未来。"""
    ts = pd.Timestamp(as_of).normalize()
    cfg = policy.get("trend") or {}
    max_age = cfg.get("max_age_days", 10)
    series, meta, stale = _index_daily_series(index_frame, ts, max_age_days=max_age)
    specs = list(cfg.get("components") or [])
    total_weight = sum(float(item.get("weight", 1.0)) for item in specs)
    components: list[dict[str, Any]] = []
    weighted_sum = 0.0
    available_weight = 0.0
    reasons: list[str] = []
    if series.empty or meta is None:
        reasons.append("缺少核心指数收盘价，趋势分缺失")
    elif stale:
        reasons.append(f"核心指数数据超龄（{meta['age_days']} 天 > {max_age} 天），趋势分缺失")
    latest_close = float(series.iloc[-1]) if len(series) else None
    latest_date = str(series.index[-1].date()) if len(series) else None
    if not series.empty and not stale:
        for spec in specs:
            weight = float(spec.get("weight", 1.0))
            kind = str(spec.get("kind") or "close_gt_ma")
            name = str(spec.get("name") or kind)
            condition: bool | None = None
            detail: dict[str, Any] = {"name": name, "kind": kind, "weight": weight}
            if kind == "close_gt_ma":
                window = int(spec["window"])
                detail["window"] = window
                if len(series) >= window:
                    ma = float(series.rolling(window, min_periods=window).mean().iloc[-1])
                    detail["ma"] = ma
                    condition = bool(latest_close is not None and latest_close > ma)
                else:
                    detail["reason"] = f"历史不足 {window} 个交易日"
            elif kind == "ma_gt_ma":
                fast = int(spec["fast"])
                slow = int(spec["slow"])
                detail.update({"fast": fast, "slow": slow})
                if len(series) >= slow:
                    fast_ma = float(series.rolling(fast, min_periods=fast).mean().iloc[-1])
                    slow_ma = float(series.rolling(slow, min_periods=slow).mean().iloc[-1])
                    detail.update({"fast_ma": fast_ma, "slow_ma": slow_ma})
                    condition = bool(fast_ma > slow_ma)
                else:
                    detail["reason"] = f"历史不足 {slow} 个交易日"
            else:
                detail["reason"] = f"未知趋势组件类型：{kind}"
            detail["condition"] = condition
            detail["available"] = condition is not None
            if condition is not None:
                value = 1.0 if condition else 0.0
                detail["score"] = value
                weighted_sum += weight * value
                available_weight += weight
            else:
                detail["score"] = None
            components.append(detail)
    coverage = (available_weight / total_weight) if total_weight > 0 else 0.0
    score = (
        _clamp(weighted_sum / total_weight)
        if (available_weight > 0 and total_weight > 0 and not stale and not series.empty)
        else None
    )
    if score is not None:
        met = sum(1 for item in components if item["condition"] is True)
        total_avail = sum(1 for item in components if item["available"])
        reasons.append(f"趋势分 {score:.3f}（{met}/{total_avail} 项多头条件成立）")
    elif not reasons:
        reasons.append("趋势分历史样本不足")
    age_days = meta["age_days"] if meta else None
    freshness = _freshness(age_days, max_age, policy)
    return {
        "score": score,
        "coverage": round(coverage, 4),
        "latest_close": latest_close,
        "components": components,
        "status": "ok" if score is not None else ("missing" if (series.empty or stale) else "insufficient_history"),
        "data_date": latest_date,
        "age_days": age_days,
        "freshness": round(freshness, 4) if score is not None else 0.0,
        "reasons": reasons,
    }


def build_risk_state_score(
    index_frame: pd.DataFrame | None,
    as_of: pd.Timestamp | str,
    policy: dict[str, Any],
) -> dict[str, Any]:
    """风险状态分：回撤深度与波动率分位越高表示越有利（越平静）。"""
    ts = pd.Timestamp(as_of).normalize()
    cfg = policy.get("risk_state") or {}
    core_cfg = policy.get("core_equity") or {}
    max_dd = float(core_cfg.get("max_drawdown", 0.2))
    max_age = cfg.get("max_age_days", 10)
    series, meta, stale = _index_daily_series(index_frame, ts, max_age_days=max_age)
    reasons: list[str] = []
    dd_mag: float | None = None
    dd_score: float | None = None
    vol_latest: float | None = None
    vol_score: float | None = None
    if series.empty or meta is None:
        reasons.append("缺少核心指数收盘价，风险状态分缺失")
    elif stale:
        reasons.append(f"核心指数数据超龄（{meta['age_days']} 天 > {max_age} 天），风险状态分缺失")
    else:
        window = int(cfg.get("drawdown_window", 252))
        min_dd = int(cfg.get("drawdown_min_periods", min(window, 60)))
        if len(series) >= min_dd:
            rolling_max = series.rolling(window, min_periods=min_dd).max()
            drawdown = series / rolling_max - 1.0
            raw_dd = _latest_value(drawdown)
            if raw_dd is not None:
                dd_mag = max(0.0, -float(raw_dd))
                dd_score = _clamp(1.0 - dd_mag / max_dd)
        if dd_mag is None:
            reasons.append("回撤历史不足，回撤分缺失")

        vol_window = int(cfg.get("vol_window", 20))
        vol_min = int(cfg.get("vol_min_periods", 252))
        annualize = float(cfg.get("vol_annualize", 252))
        if len(series) >= vol_window + 1:
            returns = series.pct_change(fill_method=None)
            vol = returns.rolling(vol_window, min_periods=vol_window).std(ddof=1) * math.sqrt(annualize) * 100.0
            vol_scores = expanding_percentile_score(vol, min_periods=vol_min, direction=-1)
            vol_latest = _latest_value(vol)
            vol_score = _latest_value(vol_scores)
        if vol_score is None:
            reasons.append("波动率历史不足，波动分缺失")

    weights = cfg.get("weights") or {"drawdown": 0.5, "volatility": 0.5}
    total_weight = sum(float(v) for v in weights.values())
    weighted_sum = 0.0
    available_weight = 0.0
    if dd_score is not None:
        weighted_sum += float(weights.get("drawdown", 0.0)) * dd_score
        available_weight += float(weights.get("drawdown", 0.0))
    if vol_score is not None:
        weighted_sum += float(weights.get("volatility", 0.0)) * vol_score
        available_weight += float(weights.get("volatility", 0.0))
    blocked = bool(series.empty or meta is None or stale)
    coverage = 0.0 if blocked else ((available_weight / total_weight) if total_weight > 0 else 0.0)
    score = (
        _clamp(weighted_sum / total_weight)
        if (not blocked and available_weight > 0 and total_weight > 0)
        else None
    )
    if score is not None:
        vol_text = f"{vol_score:.3f}" if vol_score is not None else "缺失"
        dd_text = f"{dd_mag:.1%}" if dd_mag is not None else "缺失"
        reasons.append(f"风险状态分 {score:.3f}（市场回撤 {dd_text}，波动分 {vol_text}）")
    age_days = meta["age_days"] if meta else None
    freshness = _freshness(age_days, max_age, policy)
    return {
        "score": score,
        "coverage": round(coverage, 4),
        "market_drawdown": round(dd_mag, 6) if dd_mag is not None else None,
        "market_drawdown_score": round(dd_score, 4) if dd_score is not None else None,
        "volatility": round(vol_latest, 4) if vol_latest is not None else None,
        "volatility_score": round(vol_score, 4) if vol_score is not None else None,
        "weights": weights,
        "status": "ok" if score is not None else ("missing" if blocked else "insufficient_history"),
        "data_date": str(series.index[-1].date()) if len(series) else None,
        "age_days": age_days,
        "freshness": round(freshness, 4) if score is not None else 0.0,
        "reasons": reasons,
    }


def combine_risk_score(
    signals: dict[str, dict[str, Any]], policy: dict[str, Any]
) -> dict[str, Any]:
    """按 30/20/25/25 权重合成风险分数；缺项贡献 0、不按可得权重重算。"""
    weights = policy.get("signal_weights") or {}
    total_weight = sum(float(value) for value in weights.values())
    weighted_signal = 0.0
    available_weight = 0.0
    coverage_weighted = 0.0
    freshness_sum = 0.0
    missing: list[str] = []
    for key, raw_weight in weights.items():
        weight = float(raw_weight)
        item = signals.get(key) or {}
        score = item.get("score")
        coverage = float(item.get("coverage") or 0.0)
        coverage_weighted += weight * coverage
        if score is not None and math.isfinite(float(score)):
            weighted_signal += weight * _clamp(float(score))
            available_weight += weight
            freshness_sum += weight * float(item.get("freshness") or 0.0)
        else:
            missing.append(key)
    coverage = coverage_weighted / total_weight if total_weight > 0 else 0.0
    available_coverage = available_weight / total_weight if total_weight > 0 else 0.0
    freshness = freshness_sum / available_weight if available_weight > 0 else 0.0
    score = weighted_signal / total_weight if (available_weight > 0 and total_weight > 0) else None
    limiting_coverage = min(
        (float((signals.get(key) or {}).get("coverage") or 0.0) for key in weights),
        default=0.0,
    )
    # 总置信度不能高于任一权重信号的覆盖率（例如赔率覆盖 50% 时不得标高）
    confidence_score = _clamp(min(coverage * freshness, limiting_coverage))
    reasons: list[str] = []
    if score is None:
        reasons.append("全部信号缺失，风险分数保持缺失")
    if missing:
        reasons.append(f"缺失信号：{'、'.join(missing)}；缺失项按 0 计入，不按可得权重归一化")
    score_text = "缺失" if score is None else f"{score:.3f}"
    reasons.append(
        f"风险分数 {score_text}（信号覆盖率 {coverage:.0%}、信号可用权重 {available_coverage:.0%}、"
        f"置信度 {_confidence_tier(confidence_score, policy)}）"
    )
    return {
        "score": _clamp(score) if score is not None else None,
        "coverage": round(coverage, 4),
        "available_coverage": round(available_coverage, 4),
        "confidence": {
            "score": round(confidence_score, 4),
            "tier": _confidence_tier(confidence_score, policy),
            "freshness": round(freshness, 4),
        },
        "weights": {key: float(value) for key, value in weights.items()},
        "available_weight": round(available_weight, 4),
        "total_weight": round(total_weight, 4),
        "missing": missing,
        "reasons": reasons,
    }
