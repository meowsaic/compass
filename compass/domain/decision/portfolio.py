"""组合/完整账户的 flow-adjusted 净值与峰值回撤。

护栏只使用组合自身回撤，不使用市场指数回撤替代，也不把单一 broad sleeve 当组合：
- 首选显式 `portfolio_nav`（已是 flow-adjusted 净值）；
- 或仅当能重建完整账户（现金 + 防御/海外/黄金等全部持仓）且所有持仓都有足够新、
  point-in-time 的价格历史时，才从交易与现金重建；
- ETF 买卖是账户内部资产转换，不是外部资金流；只有外部出入金才计 flow（当前无外部
  流水表，重建时 flow=0）；
- 做不到就返回 unavailable / drawdown=null，不使用最后成交价/成本价续平，也不伪造 0 回撤。
"""
from __future__ import annotations

from typing import Any

import pandas as pd

EPS = 1e-9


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
    """取 day 及之前、且年龄不超过上限的最后价格；不无限续平。"""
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


def account_nav_from_transactions(
    transactions: list[dict[str, Any]],
    *,
    as_of: pd.Timestamp | str | None = None,
    cash_at_as_of: float,
    price_history: Any,
    max_age_days: int = 5,
    min_points: int = 2,
) -> dict[str, Any]:
    """完整账户重建：现金 + 全部持仓；仅在价格历史完整时返回 NAV 回撤。

    ETF 买卖视为内部资产转换（现金 ↔ 持仓），只有外部出入金计 flow；当前没有外部
    现金流记录，因此重建序列 flow=0，不把交易当外部 flow。
    """
    cutoff = pd.Timestamp(as_of).normalize() if as_of is not None else None
    txs: list[dict[str, Any]] = []
    for item in transactions or []:
        tx = dict(item)
        date = pd.to_datetime(tx.get("date"), errors="coerce")
        if pd.isna(date):
            continue
        date = pd.Timestamp(date).normalize()
        if cutoff is not None and date > cutoff:
            continue
        tx["_date"] = date
        tx["_seq"] = tx.get("seq") if tx.get("seq") is not None else 2**63 - 1
        tx["_code"] = str(tx.get("code") or "")
        txs.append(tx)
    if not txs:
        return {
            "status": "unavailable",
            "drawdown": None,
            "source": "ledger_full_account",
            "points": 0,
            "reason": "缺少组合净值与完整账户交易历史，无法重建组合回撤",
        }
    txs.sort(key=lambda item: (item["_date"], item["_seq"]))
    prices = normalize_price_history(price_history)
    codes = sorted({tx["_code"] for tx in txs})
    missing_codes = [code for code in codes if code not in prices or prices[code].empty]
    if missing_codes:
        return {
            "status": "unavailable",
            "drawdown": None,
            "source": "ledger_full_account",
            "points": 0,
            "reason": f"完整账户价格历史缺失：{'、'.join(missing_codes)}（不使用成交价/成本价续平）",
        }

    # 候选估值日：价格历史日 ∪ 交易日 ∪ as_of；必须有完整持仓价格覆盖
    candidate: set[pd.Timestamp] = set()
    for series in prices.values():
        candidate.update(pd.Timestamp(index).normalize() for index in series.index)
    candidate.update(tx["_date"] for tx in txs)
    if cutoff is not None:
        candidate.add(cutoff)
    first_date = txs[0]["_date"]
    candidate = sorted(day for day in candidate if day >= first_date and (cutoff is None or day <= cutoff))

    shares: dict[str, float] = {}
    tx_idx = 0
    values: list[tuple[pd.Timestamp, float, float, float]] = []
    for day in candidate:
        while tx_idx < len(txs) and txs[tx_idx]["_date"] <= day:
            tx = txs[tx_idx]
            tx_idx += 1
            code = tx["_code"]
            qty = float(tx.get("shares") or 0.0)
            if str(tx.get("side")) == "sell":
                shares[code] = max(0.0, shares.get(code, 0.0) - qty)
            else:
                shares[code] = shares.get(code, 0.0) + qty
        held = [code for code, qty in shares.items() if qty > EPS]
        market_value = 0.0
        complete = True
        for code in held:
            price, _price_date, _age = price_on(prices[code], day, max_age_days)
            if price is None:
                complete = False
                break
            market_value += shares[code] * price
        if not complete:
            continue
        # 用 as_of 现金倒推历史现金：ETF 买卖只是内部转换；未记录外部出入金，flow=0
        future_flows = 0.0
        for tx in txs:
            if tx["_date"] <= day:
                continue
            qty = float(tx.get("shares") or 0.0)
            price = float(tx.get("price") or 0.0)
            fee = float(tx.get("fee") or 0.0)
            flow = (-(qty * price + fee)) if str(tx.get("side")) != "sell" else (qty * price - fee)
            future_flows += flow
        cash_day = float(cash_at_as_of) - future_flows
        if cash_day < -1e-6:
            return {
                "status": "unavailable",
                "drawdown": None,
                "source": "ledger_full_account",
                "points": int(len(values)),
                "reason": f"{day.date()} 重建现金为负，无法重建完整账户净值",
            }
        total = cash_day + market_value
        if total > 0:
            values.append((day, total, cash_day, market_value))
    if len(values) < min_points:
        return {
            "status": "unavailable",
            "drawdown": None,
            "source": "ledger_full_account",
            "points": int(len(values)),
            "reason": f"完整账户价格历史不足（有效 {len(values)} 点，至少需要 {min_points} 个）",
        }
    first_total = values[0][1]
    nav_series = pd.Series(
        [item[1] / first_total for item in values],
        index=pd.DatetimeIndex([item[0] for item in values]),
    )
    result = flow_adjusted_drawdown(
        nav_series,
        cutoff,
        min_points=min_points,
        source="ledger_full_account",
    )
    result["method"] = "full_account_nav_internal_trades_not_flow"
    result["cost_basis_rebuilt"] = True
    result["flow_note"] = "ETF 买卖按内部资产转换处理（非外部资金流）；未记录外部出入金"
    result["points"] = int(len(values))
    if result.get("status") == "ok":
        result["date_range"] = {
            "first": str(values[0][0].date()),
            "last": str(values[-1][0].date()),
        }
    return result
