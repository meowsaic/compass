"""两融与国家队 ETF 视图：从 SQLite 计算，不依赖 CSV。

主动权益基金仓位与行业配置已拆到 services/flows_fund.py，此处保留导入以兼容既有调用。
"""
from __future__ import annotations

from datetime import date
from typing import Any

import numpy as np
import pandas as pd

from compass.config import Config
from compass.domain.fund_reports import disclosure_deadline
from compass.services.flows_fund import fund_industry_view, fund_position_view  # noqa: F401
from compass.services.frame_cache import cached_frame as _cached_frame
from compass.sources.national_team import (
    HOLDER_REPORTS_DATASET,
    classify_holder,
    publish_value_to_date,
)
from compass.storage.repositories import Store

MARGIN_METRICS = [
    "margin_balance",
    "balance_ratio",
    "trade_amt_ratio",
    "avg_guarantee_ratio",
    "investor_num",
    "margin_liab_investor_num",
]
MARGIN_SERIES = MARGIN_METRICS + ["fin_balance", "loan_balance", "margin_trade_amt"]

SPLIT_LOG = 0.2
SPLIT_WINDOW = 3
SPLIT_TOL = 0.35

CONFIRMED_HOLDINGS_NOTE = (
    "确认持仓来自基金定期报告前十大持有人：报告期（期末）与实际公告日/可用日分开，"
    "按判断时点只展示已公告期数，不把报告期当成实时仓位，也不对缺失报告期做前值填充。"
)
SHARE_FLOW_PROXY_NOTE = (
    "日频份额变动来自交易所披露的 ETF 总份额，包含全部投资者申购赎回，只是资金流/流动性代理；"
    "不能直接据此推算国家队持仓，也不等同于确认持仓。"
)


def _data_basis() -> dict[str, Any]:
    return {
        "confirmed_holdings": {
            "basis": "report_period",
            "is_confirmed_holding": True,
            "frequency": "半年 / 年度（定期报告前十大持有人）",
            "note": CONFIRMED_HOLDINGS_NOTE,
        },
        "share_flow_proxy": {
            "basis": "daily_share_flow_proxy",
            "is_confirmed_holding": False,
            "frequency": "日频（交易所 ETF 份额）",
            "note": SHARE_FLOW_PROXY_NOTE,
        },
    }

def _pct_rank(series: pd.Series, value: Any) -> float | None:
    s = series.dropna()
    if s.empty or value is None or pd.isna(value):
        return None
    return float((s <= float(value)).mean() * 100)


def _change(series: pd.Series, periods: int) -> float | None:
    s = series.dropna()
    if len(s) <= periods:
        return None
    return float(s.iloc[-1] - s.iloc[-1 - periods])


def _yoy(data: pd.DataFrame, field: str, latest_value: Any) -> dict[str, Any]:
    """同比变化：与一年前最近一个有效观测比较；历史不足一年时诚实返回空值。"""
    empty: dict[str, Any] = {"delta": None, "pct": None, "base_date": None, "base": None}
    if field not in data or latest_value is None or pd.isna(latest_value):
        return empty
    frame = data[["date", field]].dropna()
    if frame.empty:
        return empty
    last_date = pd.Timestamp(frame["date"].iloc[-1])
    prior = frame[frame["date"] <= last_date - pd.DateOffset(years=1)]
    if prior.empty:
        return empty
    base = float(prior[field].iloc[-1])
    delta = float(latest_value) - base
    return {
        "delta": delta,
        "pct": (delta / base * 100) if base else None,
        "base_date": str(pd.Timestamp(prior["date"].iloc[-1]).date()),
        "base": base,
    }


def _trend_start(latest: pd.Timestamp, range_key: str) -> pd.Timestamp | None:
    years = {"1y": 1, "3y": 3, "5y": 5}.get(str(range_key).lower())
    return latest - pd.DateOffset(years=years) if years else None


def _resample_rule(granularity: str) -> str:
    return {"day": "D", "week": "W-FRI", "month": "ME"}.get(granularity, "W-FRI")


def _range_changes(frame: pd.DataFrame, fields: list[str]) -> dict[str, float | None]:
    result = {}
    for field in fields:
        values = frame[field].dropna() if field in frame else pd.Series(dtype=float)
        result[field] = float(values.iloc[-1] - values.iloc[0]) if len(values) >= 2 else None
    return result


def margin_view(store: Store, months: int = 120, *, trend_range: str = "3y", granularity: str = "week") -> dict[str, Any]:
    data = _cached_frame(("margin",), store, lambda: store.market.load_frame("margin", ref=""))
    if data.empty:
        return {}
    data = data.reset_index().sort_values("date").reset_index(drop=True)
    last = data.iloc[-1]
    three_years = data[data["date"] >= last["date"] - pd.DateOffset(years=3)]

    latest = {m: (None if m not in last or pd.isna(last[m]) else float(last[m])) for m in MARGIN_METRICS}
    latest["fin_balance"] = None if pd.isna(last.get("fin_balance")) else float(last["fin_balance"])
    latest["loan_balance"] = None if pd.isna(last.get("loan_balance")) else float(last["loan_balance"])
    latest["margin_trade_amt"] = (
        None if pd.isna(last.get("margin_trade_amt")) else float(last["margin_trade_amt"])
    )
    latest["total_guarantee"] = (
        None if pd.isna(last.get("total_guarantee")) else float(last["total_guarantee"])
    )

    pct_all = {m: _pct_rank(data[m], latest[m]) if m in data else None for m in MARGIN_METRICS}
    pct_3y = {m: _pct_rank(three_years[m], latest[m]) if m in three_years else None for m in MARGIN_METRICS}
    change = {
        m: {f"{n}d": _change(data[m], n) for n in (5, 20, 60)}
        for m in ("margin_balance", "balance_ratio", "avg_guarantee_ratio", "investor_num") if m in data
    }
    yoy = {
        m: _yoy(data, m, latest.get(m))
        for m in ("margin_balance", "balance_ratio", "avg_guarantee_ratio", "investor_num", "fin_balance", "loan_balance")
    }

    implied: dict[str, float | None] = {"float_mv": None, "turnover": None}
    if latest["balance_ratio"]:
        implied["float_mv"] = float(latest["margin_balance"] / (latest["balance_ratio"] / 100))
    if latest["trade_amt_ratio"] and latest["margin_trade_amt"]:
        implied["turnover"] = float(latest["margin_trade_amt"] / (latest["trade_amt_ratio"] / 100))

    available_series = [m for m in MARGIN_SERIES if m in data]
    monthly = (
        data.set_index("date")[available_series].resample("ME").last().tail(months).dropna(how="all")
    )
    series = [
        {
            "month": str(idx.date())[:7],
            **{m: (None if pd.isna(v) else float(v)) for m, v in row.items()},
        }
        for idx, row in monthly.iterrows()
    ]
    start = _trend_start(last["date"], trend_range)
    trend_source = data[data["date"] >= start] if start is not None else data
    rule = _resample_rule(granularity)
    trend_values = trend_source.set_index("date")[available_series].resample(rule).last().dropna(how="all")
    trend = [
        {
            "date": str(idx.date()),
            **{m: (None if pd.isna(v) else float(v)) for m, v in row.items()},
        }
        for idx, row in trend_values.iterrows()
    ]
    trend_fields = ["margin_balance", "balance_ratio", "trade_amt_ratio", "avg_guarantee_ratio", "investor_num"]
    return {
        "as_of": str(last["date"].date()),
        "rows": int(len(data)),
        "start": str(data["date"].min().date()),
        "latest": latest,
        "pct_all": pct_all,
        "pct_3y": pct_3y,
        "change": change,
        "yoy": yoy,
        "implied": implied,
        "series": series,
        "trend": trend,
        "trend_range": trend_range,
        "granularity": granularity,
        "trend_start": str(trend_values.index.min().date()) if len(trend_values) else None,
        "trend_end": str(trend_values.index.max().date()) if len(trend_values) else None,
        "range_change": _range_changes(trend_values.reset_index().rename(columns={"index": "date"}), trend_fields),
        "metrics": MARGIN_METRICS,
    }


def _split_mask(shares: np.ndarray, close: np.ndarray) -> np.ndarray:
    n = len(shares)
    mask = np.zeros(n, dtype=bool)
    if n < 3:
        return mask
    ls = np.zeros(n)
    lp = np.zeros(n)
    with np.errstate(divide="ignore", invalid="ignore"):
        ls[1:] = np.log(shares[1:] / shares[:-1])
        lp[1:] = np.log(close[1:] / close[:-1])
    for i in range(1, n):
        if not np.isfinite(ls[i]) or abs(ls[i]) <= SPLIT_LOG:
            continue
        lo, hi = max(1, i - SPLIT_WINDOW), min(n, i + SPLIT_WINDOW + 1)
        for j in range(lo, hi):
            if j == i or not np.isfinite(lp[j]) or abs(lp[j]) <= SPLIT_LOG:
                continue
            if ls[i] * lp[j] < 0 and abs(ls[i] + lp[j]) < SPLIT_TOL:
                mask[i] = True
                mask[j] = True
                break
    return mask


def _flow_frame(shares: pd.DataFrame, prices: pd.DataFrame) -> pd.DataFrame:
    cols = ["date", "code", "shares", "close", "d_shares", "net_amount", "split"]
    if shares.empty:
        return pd.DataFrame(columns=cols)
    df = shares.merge(prices[["date", "code", "close"]], on=["date", "code"], how="left")
    df = df.sort_values(["code", "date"]).reset_index(drop=True)
    df["d_shares"] = df.groupby("code")["shares"].diff()
    df["net_amount"] = df["d_shares"] * df["close"]
    df["split"] = False
    for _, idx in df.groupby("code").groups.items():
        sub = df.loc[idx]
        mask = _split_mask(sub["shares"].to_numpy(dtype=float), sub["close"].to_numpy(dtype=float))
        if mask.any():
            df.loc[idx, "split"] = mask
    df.loc[df["split"], ["d_shares", "net_amount"]] = np.nan
    return df


def _period_freq(rule: str) -> str:
    """把 Groupby 频率转换为 to_period 语法（ME→M）。"""
    return {"ME": "M"}.get(rule, rule)


def _aggregate_flow_periods(
    frame: pd.DataFrame,
    rule: str,
    codes: list[str] | None = None,
) -> pd.Series:
    """逐 ETF 检查每个周期；样本内任一 ETF 整期无观测、缺价或份额拆分，则该期金额未知。

    codes 给出固定样本；未显式给出时以 frame 中出现过的代码为样本。代码在其首个
    观测日所在周期之后（含）都必须有观测，否则该期不能把其余 ETF 的部分合计
    当成全池净申购——那会把未知伪装成完整。实现保持全向量化，避免逐期标量索引
    在 40+ ETF × 数百周时把首屏拖到数秒。
    """
    if frame.empty:
        return pd.Series(dtype=float, index=pd.DatetimeIndex([]))
    universe = sorted(set(codes) if codes is not None else set(frame["code"].astype(str)))
    df = frame.copy()
    # 日频直接用交易日自身分组，避免把周末/节假日变成空点。
    if str(rule).upper() == "D":
        df["period"] = df["date"].dt.normalize()
    else:
        df["period"] = (
            df["date"].dt.to_period(_period_freq(rule)).dt.to_timestamp(how="end").dt.normalize()
        )
    df["bad"] = df["split"].fillna(False) | (df["d_shares"].notna() & df["net_amount"].isna())
    df["amount"] = df["net_amount"].where(df["d_shares"].notna() & ~df["split"].fillna(False))
    grouped = df.groupby(["period", "code"], sort=True)
    # 无有效变化（如首个观测月）且无异常时为 0；出现拆分/缺价则整组未知。
    amounts = grouped["amount"].sum(min_count=1)
    amounts = amounts.where(amounts.notna(), 0.0).astype(float)
    amounts[grouped["bad"].any()] = float("nan")
    wide = amounts.unstack("code")
    first = frame.groupby("code")["date"].min()
    periods = wide.index
    needed = pd.DataFrame(
        {code: (first[code] <= periods) for code in universe if code in first.index},
        index=periods,
        dtype=bool,
    )
    sample = wide.reindex(columns=list(needed.columns))
    complete = (sample.notna() | ~needed).all(axis=1)
    totals = sample.sum(axis=1, min_count=1)
    return totals.where(complete).sort_index()


def _window_delta(series: pd.Series, periods: int) -> float | None:
    """最近 periods 个有效观测的份额变化；历史不足时用全部可得样本。"""
    s = series.dropna()
    if len(s) < 2:
        return None
    span = min(periods, len(s) - 1)
    return float(s.iloc[-1] - s.iloc[-1 - span])


def _broad_index_trend(
    broad_flow: pd.DataFrame,
    items: list[dict[str, Any]],
    *,
    rule: str,
    is_day: bool,
    window_start: pd.Timestamp | None,
    last_date: pd.Timestamp,
) -> dict[str, Any]:
    """按宽基（配置池跟踪标的）拆分的份额与估算市值趋势。

    成员自其首个份额观测日起纳入：上市前不计入“缺失”，上市后若整期没有观测，
    该组该期为未知，而不是拿其余成员的部分合计冒充完整。市值只接受同期的
    真实收盘价，缺价即整期未知；不做前值填充（日/周/月频同一规则）。
    """
    names = list(dict.fromkeys(str(i.get("group") or "") for i in items if i.get("kind") == "broad"))
    shares_map: dict[str, pd.Series] = {}
    value_map: dict[str, pd.Series] = {}
    count_map: dict[str, int] = {}
    for name in names:
        codes = [
            str(i["code"])
            for i in items
            if i.get("kind") == "broad" and str(i.get("group") or "") == name
        ]
        sub = broad_flow[broad_flow["code"].astype(str).isin(codes)]
        present = set(sub["code"].astype(str))
        cols = [c for c in codes if c in present]
        if not cols or sub.empty:
            continue
        shares = sub.pivot_table(index="date", columns="code", values="shares", aggfunc="last").sort_index()
        closes = sub.pivot_table(index="date", columns="code", values="close", aggfunc="last").sort_index()
        if not is_day:
            shares = shares.resample(rule).last()
            closes = closes.resample(rule).last()
        shares = shares.reindex(columns=cols)
        closes = closes.reindex(columns=cols).reindex(shares.index)
        # 周期期末标签可能晚于最后一个真实观测日：标到实际截止日，杜绝未来日期。
        if len(shares.index) and shares.index[-1] > last_date:
            shares = shares.set_axis(shares.index[:-1].append(pd.DatetimeIndex([last_date])))
            closes = closes.set_axis(shares.index)
        first = sub.groupby("code")["date"].min()
        active = pd.DataFrame(
            {code: shares.index >= pd.Timestamp(first[code]) for code in cols},
            index=shares.index,
        )
        complete = (shares.notna() | ~active).all(axis=1)
        shares_map[name] = shares.sum(axis=1, min_count=1).where(complete) / 1e8
        # 不做前值填充：缺价期直接为未知，不能用上一期收盘价冒充当期价格。
        value = shares * closes
        value_complete = (value.notna() | ~active).all(axis=1)
        value_map[name] = value.sum(axis=1, min_count=1).where(value_complete) / 1e8
        count_map[name] = len(cols)

    if not shares_map:
        return {"dates": [], "shares": {}, "value": {}, "indexes": [], "note": ""}
    grid = pd.DatetimeIndex(sorted(set().union(*(set(s.index) for s in shares_map.values()))))
    if window_start is not None:
        grid = grid[grid >= window_start]
    if grid.empty:
        return {"dates": [], "shares": {}, "value": {}, "indexes": [], "note": ""}

    def as_list(series: pd.Series) -> list[float | None]:
        values = series.reindex(grid).to_numpy(dtype=float)
        return [None if np.isnan(v) else round(float(v), 2) for v in values]

    def last_known(series: pd.Series) -> float | None:
        known = series.dropna()
        return None if known.empty else round(float(known.iloc[-1]), 2)

    shares_out = {name: as_list(series) for name, series in shares_map.items()}
    value_out = {name: as_list(series) for name, series in value_map.items()}
    meta: list[dict[str, Any]] = []
    for name, series in shares_map.items():
        known = series.dropna()
        meta.append(
            {
                "index": name,
                "etf_count": count_map[name],
                "start": None if known.empty else str(known.index[0].date()),
                "as_of": None if known.empty else str(known.index[-1].date()),
                "shares_yi": last_known(series),
                "value_yi": last_known(value_map[name]),
            }
        )
    meta.sort(key=lambda m: -(m.get("shares_yi") or 0))
    order = [m["index"] for m in meta]
    return {
        "dates": [str(d.date()) for d in grid],
        "shares": {name: shares_out[name] for name in order},
        "value": {name: value_out[name] for name in order},
        "indexes": meta,
        "note": (
            "按配置池 ETF 的跟踪标的归并为宽基；成员自上市（首个份额观测）日起纳入，"
            "当期任一已上市成员缺份额则整组为空，不用部分合计冒充完整。"
            "因此与“全部合计”的固定可比样本不同：期间新上市的宽基只出现在拆分视图。"
            "市值 = 同期份额 × 同期收盘价；缺价期直接为空，不做前值填充。"
        ),
    }


def _universe_view(store: Store, config: Config, *, as_of: str | None = None) -> dict[str, Any]:
    """全市场同指数 ETF 聚合：份额、窗口变化、当日净申购与白名单覆盖率。

    只使用已建立跟踪标的映射的代码；映射缺失如实暴露，不能把“未收录”当成“全市场”。
    日频数据按 as_of 截断，不读取判断时点之后的观测。
    """
    from compass.sources.etf_universe import match_indexes

    catalog = store.market.load_etf_catalog()
    base: dict[str, Any] = {
        "index_aggregates": [],
        "catalog_count": 0,
        "mapped_count": 0,
        "tracking_missing": 0,
        "as_of": None,
        "basis": "daily_share_flow_proxy",
        "is_confirmed_holding": False,
    }
    if catalog.empty:
        return base
    mapped = match_indexes(catalog, config)
    active = mapped[mapped["index"] != ""]
    base.update(
        {
            "catalog_count": int(len(catalog)),
            "mapped_count": int(len(active)),
            "tracking_missing": int((catalog["tracking"].astype(str) == "").sum()),
        }
    )
    shares = store.market.load_wide("etf_universe_shares", "shares", end=as_of)
    if active.empty or shares.empty:
        return base
    prices = store.market.load_wide("etf_universe_prices", "close", end=as_of)
    latest_date = shares.index.max()
    base["as_of"] = str(latest_date.date())
    # 市值与当日净申购共用同一个新鲜度窗口：停在旧日期的价格既不能乘最新份额算市值，
    # 也不能用来给当日份额变化计价。
    fresh_before = latest_date - pd.Timedelta(days=7)

    def last_valid(frame: pd.DataFrame) -> pd.Series:
        if frame.empty:
            return pd.Series(dtype=float)
        return frame.apply(lambda col: col.dropna().iloc[-1] if col.notna().any() else np.nan)

    latest_prices = last_valid(prices)
    # 市值必须用当期价格：停在旧日期的价格乘最新份额是伪造当前规模，不能计入。
    price_last = (
        {
            str(c): pd.Timestamp(prices[c].dropna().index.max())
            for c in prices.columns
            if prices[c].notna().any()
        }
        if not prices.empty
        else {}
    )
    # 当日净申购只接受窗口内的价格；不使用跨缺失日的前值填充序列。
    today_prices = latest_prices.loc[
        [
            c
            for c in latest_prices.index
            if str(c) in price_last and price_last[str(c)] >= fresh_before
        ]
    ]

    cfg = (config.flows.get("national_team") or {})
    pool = {str(e["code"]): str(e.get("group") or "") for e in (cfg.get("etfs") or [])}
    windows = [int(w) for w in (cfg.get("windows") or [5, 20, 60])]
    rows: list[dict[str, Any]] = []
    for rule in ((cfg.get("universe") or {}).get("indexes") or []):
        name = str(rule.get("name") or "")
        codes = [c for c in active.loc[active["index"] == name, "code"] if c in shares.columns]
        if not codes:
            continue
        sub = shares[codes]
        last_dates = {c: sub[c].dropna().index.max() for c in codes if sub[c].notna().any()}
        stale = [c for c in codes if c not in last_dates or pd.Timestamp(last_dates[c]) < latest_date]
        latest_values = last_valid(sub)
        known = latest_values.dropna()
        row: dict[str, Any] = {
            "index": name,
            "etf_count": len(known),
            "stale_count": len(stale),
            "as_of": str(latest_date.date()),
            "shares_yi": float(known.sum()) / 1e8 if not known.empty else None,
            "pool_count": len([c for c in codes if pool.get(c) == name]),
            "basis": "daily_share_flow_proxy",
            "is_confirmed_holding": False,
        }
        for w in windows:
            deltas = [_window_delta(sub[c], w) for c in codes]
            known_deltas = [v for v in deltas if v is not None]
            row[f"d_shares_{w}_yi"] = float(sum(known_deltas)) / 1e8 if known_deltas else None

        amount = 0.0
        priced = 0
        for code in codes:
            s = sub[code].dropna()
            if len(s) < 2 or pd.Timestamp(s.index[-1]) != latest_date:
                continue
            price = today_prices.get(code)
            if price is None or pd.isna(price):
                continue
            amount += float(s.iloc[-1] - s.iloc[-2]) * float(price)
            priced += 1
        row["net_today_yi"] = amount / 1e8 if priced else None
        row["priced_count"] = priced
        row["missing_price_count"] = len([c for c in codes if c not in latest_prices.index or pd.isna(latest_prices.get(c))])
        # 全市场口径市值同样不能拿“已计价部分”冒充总量：缺价、价格陈旧或成员无份额时置空。
        value_codes = [
            c for c in codes
            if c in known.index and c in price_last and pd.Timestamp(price_last[c]) >= fresh_before
        ]
        row["value_priced_count"] = len(value_codes)
        row["value_yi"] = (
            float(sum(float(latest_values[c]) * float(latest_prices[c]) for c in value_codes) / 1e8)
            if value_codes and len(value_codes) == len(codes)
            else None
        )
        pool_values = [latest_values.get(c) for c in codes if pool.get(c) == name]
        pool_known = [float(v) for v in pool_values if v is not None and not pd.isna(v)]
        pool_shares = sum(pool_known) if pool_known else None
        row["pool_shares_yi"] = None if pool_shares is None else pool_shares / 1e8
        row["coverage_pct"] = (
            None if not row["shares_yi"] or pool_shares is None else pool_shares / (row["shares_yi"] * 1e8) * 100
        )
        rows.append(row)
    rows.sort(key=lambda r: -(r.get("shares_yi") or 0))
    base["index_aggregates"] = rows
    return base


def national_team_view(
    store: Store,
    config: Config,
    *,
    trend_range: str = "3y",
    granularity: str = "week",
    as_of: Any = None,
) -> dict[str, Any]:
    items = list((config.flows.get("national_team") or {}).get("etfs") or [])
    if not items:
        return {}
    today = pd.Timestamp(as_of if as_of is not None else date.today()).normalize()
    today_str = str(today.date())
    universe = _universe_view(store, config, as_of=today_str)
    universe_meta = {k: universe[k] for k in ("catalog_count", "mapped_count", "tracking_missing", "as_of")}
    windows = [int(w) for w in ((config.flows.get("national_team") or {}).get("windows") or [5, 20, 60])]
    shares_long = _cached_frame(
        ("nt_shares", today_str), store, lambda: store.market.load_series("nt_shares", end=today_str)
    )
    prices_long = _cached_frame(
        ("nt_prices", today_str), store, lambda: store.market.load_series("nt_prices", end=today_str)
    )
    if shares_long.empty:
        # 完全没抓到份额时也要暴露配置池与缺失代码，不能返回空对象让调用方
        # 以为“没有这个功能”；同时保持与正常结构同形，前端无需特判。
        return {
            "range_change": {"shares_yi": None, "shares_pct": None},
            "price_coverage": {"priced_count": 0, "etf_count": 0, "missing_price_count": 0},
            "as_of": {"shares": None, "prices": None, "holders": None, "view": today_str},
            "windows": windows,
            "groups": [],
            "etfs": [],
            "broad": {},
            "total": {},
            "configured_count": len(items),
            "missing_codes": [str(i["code"]) for i in items],
            "series": [],
            "monthly_flow": [],
            "trend": [],
            "trend_range": trend_range,
            "granularity": granularity,
            "trend_basis": "尚未抓取 ETF 份额数据",
            "trend_etf_count": 0,
            "trend_start": None,
            "trend_note": "尚未抓取 ETF 份额数据，请先刷新或运行数据更新。",
            "split_days": 0,
            "holders": [],
            "holders_total": {"basis": "report_period", "is_confirmed_holding": True},
            "empty_reason": "no_share_data",
            "index_aggregates": universe["index_aggregates"],
            "universe": universe_meta,
            "data_basis": _data_basis(),
            "confirmed_holdings": {
                "basis": "report_period",
                "is_confirmed_holding": True,
                "as_of": None,
                "report_period_as_of": None,
                "available_as_of": None,
                "etf_count": 0,
                "shares_yi": None,
                "value_yi": None,
                "priced_count": 0,
                "missing_price_count": 0,
                "note": CONFIRMED_HOLDINGS_NOTE,
            },
            "share_flow_proxy": {
                "basis": "daily_share_flow_proxy",
                "is_confirmed_holding": False,
                "as_of": None,
                "etf_count": 0,
                "priced_count": 0,
                "stale_count": 0,
                "shares_yi": None,
                "value_yi": None,
                "net_20d_yi": None,
                "net_20d_coverage": "0/0",
                "monthly_flow": [],
                "note": SHARE_FLOW_PROXY_NOTE,
            },
            "broad_index_trend": {"dates": [], "shares": {}, "value": {}, "indexes": [], "note": "尚未抓取 ETF 份额数据"},
        }
    shares = shares_long.rename(columns={"ref": "code"})[["date", "code", "value"]].rename(columns={"value": "shares"})
    prices = prices_long.rename(columns={"ref": "code"})[["date", "code", "value"]].rename(columns={"value": "close"})
    holders = _cached_frame(
        ("nt_holders", today_str), store, store.market.load_nt_holders
    )
    reports_long = _cached_frame(
        ("nt_holder_reports", "v2", today_str),
        store,
        lambda: store.market.load_series(
            HOLDER_REPORTS_DATASET, with_release=True, include_release_raw=True
        ),
    )
    report_meta: dict[tuple[str, str], dict[str, Any]] = {}
    if not reports_long.empty:
        for (ref, day), sub in reports_long.groupby(["ref", "date"]):
            code_key = str(ref)
            period_key = str(pd.Timestamp(day).date())
            if "release_date" in sub.columns:
                unique_releases = sorted(
                    {
                        pd.Timestamp(v).normalize()
                        for v in pd.to_datetime(sub["release_date"].dropna())
                    }
                )
            else:
                unique_releases = []
            release_values = unique_releases
            release_max = release_values[-1] if release_values else None
            publish_values = sorted(
                {
                    parsed
                    for value in sub.loc[sub["field"] == "publish_date", "value"].dropna()
                    if (parsed := publish_value_to_date(value))
                }
            )
            publish = (
                pd.Timestamp(publish_values[-1]).normalize() if len(publish_values) == 1 else None
            )
            conflict = len(release_values) > 1 or len(publish_values) > 1
            if publish is not None:
                # 实际公告日是权威值；写入端保证 release_date 与之一致。
                available = publish
                if release_max is not None and release_max != publish:
                    conflict = True
            elif release_max is not None:
                available = release_max
            else:
                available = pd.Timestamp(disclosure_deadline(pd.Timestamp(day).date()))
            report_meta[(code_key, period_key)] = {
                "publish_date": publish,
                "available_date": available,
                "metadata_conflict": conflict,
            }

    def holder_availability(code: str, period: Any) -> dict[str, Any]:
        report_date = pd.Timestamp(period).normalize()
        entry = report_meta.get((str(code), str(report_date.date())))
        if entry:
            publish = entry.get("publish_date")
            available = entry.get("available_date")
            if pd.isna(available):
                # 元数据 release_date 为 NULL：按法定披露截止日上界保守判定可用，
                # 绝不能把 available_date=date 的兼容值当成报告期当日可用。
                available = pd.Timestamp(disclosure_deadline(report_date.date()))
                basis = "statutory_deadline"
            else:
                available = pd.Timestamp(available).normalize()
                basis = "actual_publish_date" if publish is not None else "statutory_deadline"
            return {
                "report_date": report_date,
                "publish_date": publish,
                "available_date": available,
                "availability_basis": basis,
                "metadata_conflict": bool(entry.get("metadata_conflict")),
            }
        # 没有元数据的旧库记录：按法定披露截止日上界保守判定可用，绝不提前使用。
        return {
            "report_date": report_date,
            "publish_date": None,
            "available_date": pd.Timestamp(disclosure_deadline(report_date.date())),
            "availability_basis": "statutory_deadline",
            "metadata_conflict": False,
        }

    meta = {i["code"]: i for i in items}
    # 缓存键必须带判断时点：_flow_frame 的结果依赖截断到 as_of 的 shares/prices，
    # 固定键会让不同 as_of 复用第一次计算的帧（内存与磁盘缓存同时受影响）。
    flow = _cached_frame(
        ("flow_frame", today_str), store, lambda: _flow_frame(shares, prices)
    ).copy()
    flow["group"] = flow["code"].map(lambda c: meta.get(c, {}).get("group", "其他"))
    flow["kind"] = flow["code"].map(lambda c: meta.get(c, {}).get("kind", "broad"))
    split_days = int(flow["split"].sum()) if not flow.empty else 0
    shares_latest = pd.Timestamp(shares["date"].max()) if not shares.empty else None

    latest_close = prices.sort_values("date").groupby("code")["close"].last().to_dict() if not prices.empty else {}
    latest_shares = shares.sort_values("date").groupby("code")["shares"].last().to_dict()
    price_last = prices.sort_values("date").groupby("code")["date"].last().to_dict() if not prices.empty else {}

    # 一次性预计算：逐代码窗口金额/份额变化与最后观测日，避免 summarize 反复扫描长表。
    shares_last = shares.groupby("code")["date"].max()
    stale_set = {
        str(code) for code, last in shares_last.items()
        if shares_latest is not None and pd.Timestamp(last) < shares_latest - pd.Timedelta(days=7)
    }

    def price_usable(code: str) -> bool:
        """估算市值要求价格与份额近同时点；停在旧日期的价格不能乘最新份额。"""
        last_price = price_last.get(code)
        last_share = shares_last.get(code)
        if last_price is None or last_share is None:
            return False
        return pd.Timestamp(last_price) >= pd.Timestamp(last_share) - pd.Timedelta(days=7)

    # 逐 ETF 的窗口统计改用 numpy 切片：40+ 只 × 多个窗口时，逐组 pandas
    # tail/loc 会在首屏产生上千次 Series 构造，是资金面的主要计算开销。
    window_stats: dict[tuple[str, int], tuple[float | None, float | None]] = {}
    code_values = flow["code"].astype(str).to_numpy()
    split_values = flow["split"].fillna(False).to_numpy(dtype=bool)
    dshare_values = flow["d_shares"].to_numpy(dtype=float)
    amount_values = flow["net_amount"].to_numpy(dtype=float)
    for code in flow["code"].unique():
        key = str(code)
        mask = code_values == key
        dshares = dshare_values[mask]
        amounts = amount_values[mask]
        splits = split_values[mask]
        stale = key in stale_set
        for w in windows:
            if stale or dshares.size == 0:
                window_stats[(key, w)] = (None, None)
                continue
            tail_shares = dshares[-w:]
            tail_amounts = amounts[-w:]
            tail_splits = splits[-w:]
            changed = ~np.isnan(tail_shares) & ~tail_splits
            if tail_splits.any() or np.any(changed & np.isnan(tail_amounts)):
                amount = None
            else:
                amount = float(tail_amounts[changed].sum())
            known = tail_shares[~np.isnan(tail_shares)]
            window_stats[(key, w)] = (amount, float(known.sum()) if known.size else None)

    def summarize(codes: list[str]) -> dict[str, Any]:
        present = [code for code in codes if code in shares_last.index]
        if not present:
            return {}
        stale = sorted(code for code in present if code in stale_set)
        as_of = min(pd.Timestamp(shares_last[code]) for code in present)
        priced = [code for code in present if latest_close.get(code) is not None and price_usable(code)]
        stale_price = sorted(
            code for code in present
            if latest_close.get(code) is not None and not price_usable(code)
        )
        aggregate = len(codes) > 1
        # 聚合口径混入陈旧 ETF 时，总量不再是“截至最新”的完整数字；单只 ETF 仍显示
        # 自己的最后已知值，并用 as_of/stale_codes 标明时点。
        shares_total = float(sum(latest_shares[code] for code in present) / 1e8)
        value_total = (
            float(sum(latest_shares[code] * float(latest_close[code]) for code in priced) / 1e8)
            if priced
            else None
        )
        proxy_value = (
            None if aggregate and (stale or len(priced) < len(present)) else value_total
        )
        out: dict[str, Any] = {
            "as_of": str(as_of.date()),
            "shares_yi": None if aggregate and stale else shares_total,
            # 缺价的聚合市值只是“已计价部分”，不能冒充完整总量。
            "value_yi": proxy_value,
            # 显式别名：日频份额流代理口径的估算市值（最新份额 × 最新收盘价）。
            "proxy_value_yi": proxy_value,
            "value_basis": "daily_share_flow_proxy: latest_shares_x_latest_close",
            "etf_count": len(present),
            "priced_count": len(priced),
            "missing_price_count": len(present) - len(priced),
            "stale_codes": stale,
            "stale_count": len(stale),
            "stale_price_codes": stale_price,
            "stale_price_count": len(stale_price),
            "stock_status": "stale" if stale else "complete",
            "basis": "daily_share_flow_proxy",
            "is_confirmed_holding": False,
        }
        for w in windows:
            pairs = [window_stats.get((code, w), (None, None)) for code in present]
            amounts = [pair[0] for pair in pairs]
            deltas = [pair[1] for pair in pairs]
            known_amounts = [v for v in amounts if v is not None]
            known_deltas = [v for v in deltas if v is not None]
            out[f"net_{w}d_yi"] = float(sum(known_amounts) / 1e8) if amounts and len(known_amounts) == len(amounts) else None
            out[f"net_{w}d_coverage"] = f"{len(known_amounts)}/{len(amounts)}"
            out[f"dshares_{w}d_yi"] = float(sum(known_deltas) / 1e8) if known_deltas else None
        ref = 20 if 20 in windows else max(windows)
        delta = out.get(f"dshares_{ref}d_yi")
        base = None if out["shares_yi"] is None else out["shares_yi"] - (delta or 0.0)
        out["chg_pct"] = None if not delta or base is None or base <= 0 else delta / base * 100
        out["ref_window"] = ref
        return out

    groups: list[dict[str, Any]] = []
    for g in dict.fromkeys(i["group"] for i in items):
        codes = [i["code"] for i in items if i["group"] == g]
        kind = next(i["kind"] for i in items if i["group"] == g)
        row = summarize(codes)
        if row:
            row.update({"group": g, "kind": kind})
            groups.append(row)
    groups.sort(key=lambda r: (r["kind"] != "broad", -abs(r.get("net_20d_yi") or 0)))

    etf_rows: list[dict[str, Any]] = []
    for item in items:
        row = summarize([item["code"]])
        if not row:
            continue
        row.update(
            {
                "code": item["code"],
                "market": item["market"],
                "name": item["name"],
                "group": item["group"],
                "kind": item["kind"],
                "close": latest_close.get(item["code"]),
            }
        )
        etf_rows.append(row)
    etf_rows.sort(key=lambda r: -abs(r.get("net_20d_yi") or 0))

    broad_codes = [i["code"] for i in items if i["kind"] == "broad"]
    all_codes = [i["code"] for i in items]
    broad = summarize(broad_codes)
    total = summarize(all_codes)
    # 配置池中存在但从未入库的代码必须显式暴露，不能被“只统计已有数据”静默吞掉。
    missing_codes = [code for code in all_codes if code not in latest_shares]

    broad_flow = flow[flow["code"].isin(broad_codes)]
    series: list[dict[str, Any]] = []
    monthly_flow: list[dict[str, Any]] = []
    trend: list[dict[str, Any]] = []
    trend_note = ""
    trend_window_start: pd.Timestamp | None = None
    broad_index_trend: dict[str, Any] = {"dates": [], "shares": {}, "value": {}, "indexes": [], "note": ""}
    if not broad_flow.empty:
        daily = broad_flow.groupby("date")["shares"].sum().sort_index()
        weekly = daily[daily.index.to_series().dt.dayofweek == 4]
        if weekly.empty:
            weekly = daily
        series = [{"date": str(pd.Timestamp(d).date()), "shares_yi": float(v / 1e8)} for d, v in weekly.items()]
        monthly = _aggregate_flow_periods(broad_flow, "ME")
        monthly_flow = [
            {"month": str(idx.date())[:7], "net_yi": None if pd.isna(v) else float(v / 1e8)}
            for idx, v in monthly.items() if pd.isna(v) or v != 0
        ]

        latest_date = pd.Timestamp(broad_flow["date"].max())
        requested_start = _trend_start(latest_date, trend_range)
        data_first = pd.Timestamp(shares["date"].min())
        # 固定可比样本的窗口不能早于数据首日；否则“5 年”会因没有任何 ETF
        # 覆盖全窗口而返回空图。裁剪后必须明确告知实际起点。
        window_start = max(requested_start, data_first) if requested_start is not None else data_first
        trend_window_start = window_start
        eligible_codes = []
        for code in broad_codes:
            first = shares.loc[shares["code"] == code, "date"].min()
            if pd.notna(first) and first <= window_start:
                eligible_codes.append(code)
        trend_note = ""
        if requested_start is not None and requested_start < data_first:
            label = {"1y": "1 年", "3y": "3 年", "5y": "5 年"}.get(str(trend_range).lower(), str(trend_range))
            trend_note = f"ETF 份额数据自 {data_first.date()} 起，{label}区间按可得样本裁剪"
        elif requested_start is None:
            trend_note = f"固定可比样本自数据首日 {data_first.date()} 起"
        comparable = broad_flow[broad_flow["code"].isin(eligible_codes)].copy()
        rule = _resample_rule(granularity)
        stock = comparable.pivot_table(index="date", columns="code", values="shares", aggfunc="last").sort_index()
        # 不做 ffill：整期无观测就是未知，不能用上一期存量伪装成“份额不变”。
        is_day = str(granularity).lower() == "day"
        if is_day:
            stock_r = stock.reindex(columns=eligible_codes)
            flow_r = _aggregate_flow_periods(comparable, "D", codes=eligible_codes)
            price_daily = comparable.pivot_table(
                index="date", columns="code", values="close", aggfunc="last"
            ).sort_index()
            price_r = price_daily.reindex(columns=eligible_codes)
        else:
            stock_r = stock.resample(rule).last().reindex(columns=eligible_codes)
            flow_r = _aggregate_flow_periods(comparable, rule, codes=eligible_codes)
            price_daily = comparable.pivot_table(
                index="date", columns="code", values="close", aggfunc="last"
            ).sort_index()
            price_r = price_daily.resample(rule).last().reindex(columns=eligible_codes)
        stock_long = stock_r.sum(axis=1, min_count=len(eligible_codes)) / 1e8
        flow_long = flow_r / 1e8
        # 周期期末标签可能晚于最后一个观测（如 12-08 落在 12-11 周标签），
        # 未来日期会让人误以为已有该日数据；把最后一段标到实际截止日。
        if len(stock_r.index) and stock_r.index[-1] > latest_date:
            clamped = stock_r.index[:-1].append(pd.DatetimeIndex([latest_date]))
            stock_r = stock_r.set_axis(clamped)
            if len(price_r.index) == len(clamped):
                price_r = price_r.set_axis(clamped)
            stock_long = stock_r.sum(axis=1, min_count=len(eligible_codes)) / 1e8
            if len(flow_r.index) == len(clamped):
                flow_r = flow_r.set_axis(clamped)
                flow_long = flow_r / 1e8
        if window_start is not None:
            stock_long = stock_long[stock_long.index >= window_start]
            flow_long = flow_long[flow_long.index >= window_start]
        # 合计市值与合计份额同口径（固定可比样本）：任一成员缺价就用空值；
        # 不做前值填充，缺价期明确标未知。
        price_aligned = price_r.reindex(stock_r.index)
        value_long = (
            (stock_r * price_aligned).sum(axis=1, min_count=len(eligible_codes)) / 1e8
        )
        value_values_all = value_long.reindex(stock_long.index).to_numpy(dtype=float)
        # known_cumulative 是“已知期间合计”：跳过未知期继续累计；完整累计另行按
        # 是否出现过未知期决定是否为 null，两者不能混用。
        cumulative_known = flow_long.fillna(0).cumsum()
        complete_cumulative = flow_long.notna().cummin()
        stock_notna = stock_r.notna().to_numpy()
        price_notna = price_r.notna().to_numpy()
        stock_position = {index: pos for pos, index in enumerate(stock_r.index)}
        price_position = {index: pos for pos, index in enumerate(price_r.index)}
        shares_values = stock_long.to_numpy(dtype=float)
        net_values = flow_long.reindex(stock_long.index).to_numpy(dtype=float)
        cumulative_values = cumulative_known.reindex(stock_long.index).to_numpy(dtype=float)
        complete_values = complete_cumulative.reindex(stock_long.index, fill_value=False).to_numpy(dtype=bool)
        for pos, idx in enumerate(stock_long.index):
            stock_pos = stock_position.get(idx)
            price_pos = price_position.get(idx)
            coverage = int(stock_notna[stock_pos].sum()) if stock_pos is not None else 0
            price_coverage = int(price_notna[price_pos].sum()) if price_pos is not None else 0
            missing_prices = (
                int((stock_notna[stock_pos] & ~price_notna[price_pos]).sum())
                if stock_pos is not None and price_pos is not None
                else 0
            )
            shares_value = shares_values[pos]
            net_value = net_values[pos]
            cumulative_value = cumulative_values[pos]
            value_value = value_values_all[pos]
            trend.append({
                "date": str(idx.date()),
                "shares_yi": None if np.isnan(shares_value) else float(shares_value),
                # 份额×收盘价；缺价期为未知，不能把“已计价部分”当成全池市值。
                "value_yi": None if np.isnan(value_value) else float(value_value),
                "net_yi": None if np.isnan(net_value) else float(net_value),
                "cumulative_net_yi": None if not bool(complete_values[pos]) else float(cumulative_value),
                "known_cumulative_net_yi": None if np.isnan(cumulative_value) else float(cumulative_value),
                "cumulative_basis": "出现任一未知价格期间时，完整累计为 null；known_cumulative 仅为已知期间合计，不是完整累计",
                "coverage": coverage,
                "price_coverage": price_coverage,
                "missing_price_count": missing_prices,
                "etf_count": len(eligible_codes),
            })
        # 按宽基拆分：回答“总量里谁在贡献”，与合计的固定可比样本口径分开披露。
        broad_index_trend = _broad_index_trend(
            broad_flow,
            items,
            rule=rule,
            is_day=is_day,
            window_start=window_start,
            last_date=latest_date,
        )

    holder_rows: list[dict[str, Any]] = []
    holder_period = ""
    if not holders.empty:
        # 只有名称匹配到国家队主体的记录才能计入；旧版本可能已把普通持有人写进 grp。
        recognized = holders["holder"].map(classify_holder)
        nt = holders[recognized != ""].copy()
        nt["group"] = recognized[recognized != ""]
        if not nt.empty:
            for code, code_history in nt.groupby("code"):
                code = str(code)
                periods = [
                    p
                    for p in sorted(code_history["period"].unique(), reverse=True)
                    if holder_availability(code, p)["available_date"] <= today
                ]
                if not periods:
                    continue
                cur = code_history[code_history["period"] == periods[0]]
                prev = code_history[code_history["period"] == periods[1]] if len(periods) > 1 else pd.DataFrame()
                cur_shares = float(cur["shares"].sum())
                prev_shares = float(prev["shares"].sum()) if not prev.empty else None
                close = latest_close.get(code) if price_usable(code) else None
                holder_period = max(holder_period, periods[0])
                etf_shares = float(latest_shares[code]) if code in latest_shares else None
                availability = holder_availability(code, periods[0])
                publish = availability["publish_date"]
                holding_value = None if not close else cur_shares * float(close) / 1e8
                price_day = price_last.get(code)
                share_day = shares_last.get(code)
                holder_rows.append(
                    {
                        "code": code,
                        "name": meta.get(code, {}).get("name", code),
                        "group": meta.get(code, {}).get("group", "其他"),
                        "period": periods[0],
                        "report_date": str(availability["report_date"].date()),
                        "publish_date": None if publish is None else str(publish.date()),
                        "available_date": str(availability["available_date"].date()),
                        "availability_basis": availability["availability_basis"],
                        "metadata_consistent": not availability.get("metadata_conflict", False),
                        "basis": "confirmed_holding",
                        "is_confirmed_holding": True,
                        "nt_shares_yi": cur_shares / 1e8,
                        "nt_pct": float(cur["pct"].sum()),
                        "delta_yi": None if prev_shares is None else (cur_shares - prev_shares) / 1e8,
                        "value_yi": holding_value,
                        "holding_value_yi": holding_value,
                        "price_as_of": None if price_day is None else str(pd.Timestamp(price_day).date()),
                        "value_basis": "report_period_nt_shares_x_latest_close",
                        "holders": "、".join(f"{r['holder']}({r['group']})" for _, r in cur.iterrows()),
                        "etf_shares_yi": None if etf_shares is None else etf_shares / 1e8,
                        "latest_etf_shares_yi": None if etf_shares is None else etf_shares / 1e8,
                        "latest_etf_shares_as_of": (
                            None if share_day is None else str(pd.Timestamp(share_day).date())
                        ),
                        "etf_shares_basis": "latest_daily_etf_shares_not_report_period",
                        "must_reduce": bool(etf_shares is not None and cur_shares > etf_shares),
                    }
                )
            holder_rows.sort(key=lambda r: -abs(r["nt_shares_yi"]))

    holder_values = [r["holding_value_yi"] for r in holder_rows if r["holding_value_yi"] is not None]
    period_counts: dict[str, int] = {}
    for row in holder_rows:
        period_counts[row["period"]] = period_counts.get(row["period"], 0) + 1
    available_dates = [r["available_date"] for r in holder_rows if r.get("available_date")]
    holder_total = {
        "shares_yi": sum(r["nt_shares_yi"] for r in holder_rows),
        "value_yi": sum(holder_values) if holder_values else None,
        "holding_value_yi": sum(holder_values) if holder_values else None,
        "value_basis": "report_period_nt_shares_x_latest_close",
        "etf_count": len(holder_rows),
        "priced_count": len(holder_values),
        "missing_price_count": len(holder_rows) - len(holder_values),
        "must_reduce_count": sum(1 for r in holder_rows if r["must_reduce"]),
        # 不同 ETF 的最后报告期可能不同；只展示“最新报告期”会掩盖旧数据成员。
        "periods": period_counts,
        "oldest_period": min(period_counts) if period_counts else None,
        "mixed_periods": len(period_counts) > 1,
        "basis": "report_period",
        "is_confirmed_holding": True,
        # 报告期与“数据可用日”拆开：前者是数据所属期末，后者是信息可得时点。
        "report_period_as_of": holder_period or None,
        "available_as_of": max(available_dates) if available_dates else None,
        "publish_date_known_count": sum(1 for r in holder_rows if r["publish_date"]),
        "note": CONFIRMED_HOLDINGS_NOTE,
    }

    trend_shares = [row["shares_yi"] for row in trend if row.get("shares_yi") is not None]
    return {
        "range_change": {
            "shares_yi": trend_shares[-1] - trend_shares[0] if len(trend_shares) >= 2 else None,
            "shares_pct": ((trend_shares[-1] / trend_shares[0] - 1) * 100) if len(trend_shares) >= 2 and trend_shares[0] else None,
        },
        "price_coverage": {
            "priced_count": total.get("priced_count", 0),
            "etf_count": total.get("etf_count", 0),
            "missing_price_count": total.get("missing_price_count", 0),
        },
        "as_of": {
            "shares": str(pd.Timestamp(shares["date"].max()).date()),
            "prices": str(pd.Timestamp(prices["date"].max()).date()) if not prices.empty else None,
            "holders": holder_period or None,
            "view": today_str,
        },
        "windows": windows,
        "groups": groups,
        "etfs": etf_rows,
        "broad": broad,
        "total": total,
        "configured_count": len(all_codes),
        "missing_codes": missing_codes,
        "series": series,
        "monthly_flow": monthly_flow,
        "trend": trend,
        "trend_range": trend_range,
        "granularity": granularity,
        "trend_basis": "区间起点前已有份额数据的宽基 ETF 固定可比样本；份额为存量，净申购为流量，累计流量由各期净申购累加",
        "trend_etf_count": len(eligible_codes) if broad_flow is not None and not broad_flow.empty else 0,
        "trend_start": None if trend_window_start is None else str(trend_window_start.date()),
        "trend_note": trend_note,
        "split_days": split_days,
        "holders": holder_rows,
        "holders_total": holder_total,
        "data_basis": _data_basis(),
        "confirmed_holdings": {
            "basis": "report_period",
            "is_confirmed_holding": True,
            "as_of": holder_period or None,
            "report_period_as_of": holder_period or None,
            "available_as_of": holder_total["available_as_of"],
            "etf_count": len(holder_rows),
            "shares_yi": holder_total["shares_yi"],
            "value_yi": holder_total["value_yi"],
            "priced_count": holder_total["priced_count"],
            "missing_price_count": holder_total["missing_price_count"],
            "publish_date_known_count": sum(1 for r in holder_rows if r["publish_date"]),
            "note": CONFIRMED_HOLDINGS_NOTE,
        },
        "share_flow_proxy": {
            "basis": "daily_share_flow_proxy",
            "is_confirmed_holding": False,
            "as_of": str(pd.Timestamp(shares["date"].max()).date()),
            "etf_count": (broad or total).get("etf_count", 0),
            "priced_count": (broad or total).get("priced_count", 0),
            "stale_count": (broad or total).get("stale_count", 0),
            "shares_yi": (broad or total).get("shares_yi"),
            "value_yi": (broad or total).get("value_yi"),
            "net_20d_yi": (broad or total).get("net_20d_yi"),
            "net_20d_coverage": (broad or total).get("net_20d_coverage"),
            "monthly_flow": monthly_flow,
            "note": SHARE_FLOW_PROXY_NOTE,
        },
        "index_aggregates": universe["index_aggregates"],
        "universe": universe_meta,
        "broad_index_trend": broad_index_trend,
    }
