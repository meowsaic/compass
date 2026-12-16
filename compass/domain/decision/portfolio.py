"""组合 flow-adjusted 净值回撤与价格解析。

护栏只使用显式 `portfolio_nav`（CLI / observations），不使用市场指数回撤替代，
也不从当前现金余额反推历史净值。ETF 买卖/外部存取款不影响显式 flow-adjusted NAV。
"""
from __future__ import annotations

from typing import Any

import pandas as pd


def _to_series(frame: Any, value_columns: tuple[str, ...] = ("nav", "value", "close")) -> pd.Series:
    """把 Series / DataFrame / 记录列表统一成 date -> value 序列。"""
    if frame is None:
        return pd.Series(dtype=float)
    if isinstance(frame, pd.Series):
        series = pd.to_numeric(frame, errors="coerce")
        index = pd.to_datetime(series.index, errors="coerce")
        out = pd.Series(series.to_numpy(dtype=float), index=pd.DatetimeIndex(index))
        out = out[~out.index.isna()].sort_index()
        return out[~out.index.duplicated(keep="last")]
    if isinstance(frame, pd.DataFrame):
        work = frame.copy()
        if "date" in work.columns:
            dates = pd.to_datetime(work["date"], errors="coerce")
            work = work.reset_index(drop=True)
        else:
            dates = pd.to_datetime(work.index, errors="coerce")
            work = work.reset_index(drop=True)
        column = next((col for col in value_columns if col in work.columns), None)
        if column is None:
            numeric = [
                col
                for col in work.columns
                if col not in {"date", "available_date", "release_date"}
                and pd.api.types.is_numeric_dtype(pd.to_numeric(work[col], errors="coerce"))
            ]
            column = numeric[0] if numeric else None
        if column is None:
            return pd.Series(dtype=float)
        out = pd.Series(
            pd.to_numeric(work[column], errors="coerce").to_numpy(dtype=float),
            index=pd.DatetimeIndex(dates),
        )
        out = out.dropna()
        out = out[~out.index.isna()].sort_index()
        return out[~out.index.duplicated(keep="last")]
    if isinstance(frame, list):
        return _to_series(pd.DataFrame(frame), value_columns)
    return pd.Series(dtype=float)


def flow_adjusted_drawdown(
    nav: Any,
    as_of: pd.Timestamp | str | None = None,
    *,
    min_points: int = 2,
    source: str = "",
) -> dict[str, Any]:
    """计算 flow-adjusted 净值相对历史峰值的回撤（magnitude，0 表示无回撤）。"""
    series = _to_series(nav, ("nav", "value", "close"))
    if as_of is not None:
        cutoff = pd.Timestamp(as_of).normalize()
        series = series[series.index <= cutoff]
    series = series[series > 0]
    if len(series) < min_points:
        return {
            "status": "unavailable",
            "drawdown": None,
            "signed_drawdown": None,
            "max_drawdown": None,
            "points": int(len(series)),
            "latest_date": str(series.index[-1].date()) if len(series) else None,
            "latest_value": float(series.iloc[-1]) if len(series) else None,
            "peak_date": None,
            "peak_value": None,
            "source": source,
            "reason": f"组合净值历史不足（{len(series)} 个点，至少需要 {min_points} 个）",
        }
    peak = series.cummax()
    drawdown = series / peak - 1.0
    latest_signed = float(drawdown.iloc[-1])
    latest_mag = max(0.0, -latest_signed)
    latest_idx = series.index[-1]
    peak_value = float(peak.iloc[-1])
    peak_date = series.loc[:latest_idx][series.loc[:latest_idx] == peak_value].index[0]
    return {
        "status": "ok",
        "drawdown": round(latest_mag, 6),
        "signed_drawdown": round(latest_signed, 6),
        "points": int(len(series)),
        "first_date": str(series.index[0].date()),
        "latest_date": str(latest_idx.date()),
        "latest_value": round(float(series.iloc[-1]), 6),
        "peak_date": str(pd.Timestamp(peak_date).date()),
        "peak_value": round(peak_value, 6),
        "max_drawdown": round(max(0.0, -float(drawdown.min())), 6),
        "source": source,
        "method": "flow_adjusted_nav_vs_peak",
        "reason": "",
    }


def price_on(series: pd.Series | None, day: pd.Timestamp, max_age_days: int) -> tuple[float | None, str | None, int | None]:
    """取 day 及之前、且年龄（自然日）不超过上限的最后价格；不无限续平。"""
    if series is None or series.empty:
        return None, None, None
    sub = series[series.index <= day]
    if sub.empty:
        return None, None, None
    when = pd.Timestamp(sub.index[-1]).normalize()
    age = int((pd.Timestamp(day).normalize() - when).days)
    if max_age_days is not None and age > int(max_age_days):
        return None, str(when.date()), age
    value = float(sub.iloc[-1])
    if value <= 0:
        return None, str(when.date()), age
    return value, str(when.date()), age


def normalize_price_history(price_history: Any) -> dict[str, pd.Series]:
    """规范化价格历史字典：{code: date -> positive price}。"""
    out: dict[str, pd.Series] = {}
    if not isinstance(price_history, dict):
        return out
    for code, frame in price_history.items():
        series = _to_series(frame, ("nav", "close", "price", "value"))
        series = series[series > 0]
        if not series.empty:
            out[str(code)] = series.sort_index()
    return out
