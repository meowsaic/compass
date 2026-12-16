"""组合/核心权益 sleeve 的 flow-adjusted 净值与峰值回撤。

护栏只使用组合自身回撤，不使用市场指数回撤替代：
- 外部可直接提供 flow-adjusted 净值序列（date, nav/value）；
- 也可从交易记录 + 价格序列重建核心权益 sleeve 的 flow-adjusted 净值：
  t 日收益 = (t 日市值 - t 日净流入) / t-1 日市值 - 1，再累乘成净值；
  买入/卖出只作为资金流，不计入收益，避免加仓被误判为创新高。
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
        return out[~out.index.isna()].sort_index()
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


def _price_map(
    price_history: Any,
    transactions: list[dict[str, Any]],
    quotes: Any,
    as_of: pd.Timestamp,
) -> dict[str, pd.Series]:
    """合并价格来源：price_history > quote > 交易价（同一天覆盖）。"""
    raw: dict[str, dict[pd.Timestamp, float]] = {}

    def put(code: str, date: Any, value: Any) -> None:
        ts = pd.to_datetime(date, errors="coerce")
        num = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
        if pd.isna(ts) or pd.isna(num) or float(num) <= 0:
            return
        ts = pd.Timestamp(ts).normalize()
        if ts > as_of:
            return
        raw.setdefault(str(code), {})[ts] = float(num)

    for tx in transactions:
        put(str(tx["code"]), tx["date"], tx["price"])

    quote_items = quotes.items() if isinstance(quotes, dict) else []
    for _key, quote in quote_items:
        if not isinstance(quote, dict):
            continue
        code = str(quote.get("code") or "")
        if not code:
            continue
        when = quote.get("updated_at") or quote.get("time") or quote.get("date")
        if when:
            put(code, when, quote.get("price"))

    if isinstance(price_history, dict):
        for code, frame in price_history.items():
            series = _to_series(frame, ("close", "price", "value", "nav"))
            for ts, value in series.items():
                put(str(code), ts, value)
    return {
        code: pd.Series(points, dtype=float).sort_index()
        for code, points in raw.items()
        if points
    }


def _qt_value(series: pd.Series | None, when: pd.Timestamp) -> float | None:
    if series is None or series.empty:
        return None
    sub = series[series.index <= when]
    if sub.empty:
        return None
    return float(sub.iloc[-1])


def sleeve_nav_from_transactions(
    transactions: list[dict[str, Any]],
    *,
    as_of: pd.Timestamp | str | None = None,
    sleeve_buckets: list[str] | tuple[str, ...] | None = ("broad",),
    instrument_buckets: dict[str, str] | None = None,
    price_history: Any = None,
    quotes: Any = None,
) -> pd.DataFrame:
    """从交易历史重建核心权益 sleeve 的 flow-adjusted 净值序列。"""
    columns = ["date", "nav", "market_value", "flow"]
    if not transactions:
        return pd.DataFrame(columns=columns)
    cutoff = pd.Timestamp(as_of).normalize() if as_of is not None else None
    instrument_buckets = instrument_buckets or {}
    bucket_filter = set(str(item) for item in sleeve_buckets) if sleeve_buckets is not None else None
    txs: list[dict[str, Any]] = []
    for item in transactions:
        tx = dict(item)
        date = pd.to_datetime(tx.get("date"), errors="coerce")
        if pd.isna(date):
            continue
        date = pd.Timestamp(date).normalize()
        if cutoff is not None and date > cutoff:
            continue
        code = str(tx.get("code") or "")
        bucket = str(tx.get("bucket") or instrument_buckets.get(code) or "")
        if bucket_filter is not None and bucket not in bucket_filter:
            continue
        tx["_date"] = date
        tx["_code"] = code
        tx["_seq"] = tx.get("seq") if tx.get("seq") is not None else 2**63 - 1
        txs.append(tx)
    if not txs:
        return pd.DataFrame(columns=columns)
    txs.sort(key=lambda item: (item["_date"], item["_seq"]))

    prices = _price_map(price_history, txs, quotes, cutoff or pd.Timestamp.max.normalize())
    dates: set[pd.Timestamp] = {tx["_date"] for tx in txs}
    for series in prices.values():
        dates.update(pd.Timestamp(index).normalize() for index in series.index)
    if cutoff is not None:
        dates.add(cutoff)
    first_date = txs[0]["_date"]
    valuation_dates = sorted(day for day in dates if day >= first_date and (cutoff is None or day <= cutoff))

    shares: dict[str, float] = {}
    shares_last: dict[str, float] = {}
    rows: list[dict[str, Any]] = []
    tx_idx = 0
    nav = 1.0
    initialized = False
    prev_mv = 0.0
    for day in valuation_dates:
        day_flow = 0.0
        while tx_idx < len(txs) and txs[tx_idx]["_date"] <= day:
            tx = txs[tx_idx]
            tx_idx += 1
            code = tx["_code"]
            qty = float(tx.get("shares") or 0.0)
            price = float(tx.get("price") or 0.0)
            fee = float(tx.get("fee") or 0.0)
            if str(tx.get("side")) == "sell":
                shares[code] = max(0.0, shares.get(code, 0.0) - qty)
                if tx["_date"] == day:
                    day_flow -= qty * price - fee
            else:
                shares[code] = shares.get(code, 0.0) + qty
                if tx["_date"] == day:
                    day_flow += qty * price + fee
            if price > 0:
                shares_last[code] = price
        market_value = 0.0
        for code, qty in shares.items():
            if qty <= 1e-12:
                continue
            price = _qt_value(prices.get(code), day)
            if price is None:
                price = shares_last.get(code, 0.0)
            market_value += qty * price
        if not initialized:
            if market_value <= 0 and day_flow == 0:
                continue
            nav = 1.0
            initialized = True
        elif prev_mv > 0:
            r = (market_value - day_flow) / prev_mv - 1.0
            nav = nav * (1.0 + r)
        rows.append(
            {"date": day, "nav": nav, "market_value": market_value, "flow": day_flow}
        )
        prev_mv = market_value
    if not rows:
        return pd.DataFrame(columns=columns)
    return pd.DataFrame(rows, columns=columns)
