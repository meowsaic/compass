"""周频净值曲线：季度调仓与月频信号不变，只把估值频率提高到周。

正式指标仍以月频回测为准；本模块给 Web 回测页提供可观察年内回撤路径的
周频净值序列。周频收益来自申万周报、中证日频、国债日频与标普500日频，
在每月信号后的首个周收盘执行，避免使用信号日之前的价格。
"""
from __future__ import annotations

from typing import Any

import pandas as pd

from compass.domain.metrics import metrics
from compass.domain.types import StoreReader
from compass.engine.backtest import asset_fee_rate, drift_weights
from compass.engine.panels import DY_CONST

PERIODS_PER_YEAR = 52


def weekly_calendar(store: StoreReader) -> pd.DatetimeIndex:
    """申万周报的实际发布日期；节假日无报告周不在日历中。"""
    close = store.market.load_wide("sw_weekly", "close")
    if close.empty:
        return pd.DatetimeIndex([])
    return pd.DatetimeIndex(close.index).sort_values()


def _merged_daily(store: StoreReader, datasets: tuple[str, ...], ref: str) -> pd.DataFrame:
    frames = [store.market.load_frame(dataset, ref=ref) for dataset in datasets]
    frames = [f for f in frames if not f.empty]
    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames).sort_index()
    return out[~out.index.duplicated(keep="last")]


def _weekly_from_daily(store: StoreReader, dataset: str, field: str, dates: pd.DatetimeIndex) -> pd.Series:
    frame = store.market.load_frame(dataset, ref="")
    if frame.empty or field not in frame.columns:
        return pd.Series(dtype=float, index=dates)
    s = frame[field].dropna().sort_index()
    if s.empty:
        return pd.Series(dtype=float, index=dates)
    return s.reindex(dates, method="ffill")


def build_weekly_returns(store: StoreReader, dates: pd.DatetimeIndex, cs_codes: list[str]) -> pd.DataFrame:
    """按申万周报日历构造资产周收益；缺失保留 NaN，由实际持仓检查阻断。"""
    ret = pd.DataFrame(index=dates)

    close = store.market.load_wide("sw_weekly", "close")
    if not close.empty:
        # 与月频口径一致：某周缺报时该周收益是“未知”，不是 0。ffill 价格会把
        # 缺失周伪装成价格不变（0 收益），系统性低估回撤；这里保留 NaN，由
        # 实际持仓检查阻断。股息率变化缓慢，仍沿用最近一次观测，不影响价格缺口判定。
        close = close.reindex(dates)
        dy = store.market.load_wide("sw_weekly", "dy").reindex(dates).ffill()
        sw_ret = close.pct_change(fill_method=None) + dy.shift(1) / 100.0 / PERIODS_PER_YEAR
        for code in sw_ret.columns:
            ret[f"sw:{code}"] = sw_ret[code]

    for code in cs_codes:
        cs = _merged_daily(store, ("cs_index_long", "cs_index"), code)
        if cs.empty or "close" not in cs.columns:
            continue
        s = cs["close"].dropna().sort_index()
        if s.empty:
            continue
        weekly = s.reindex(dates, method="ffill")
        ret[f"cs:{code}"] = weekly.pct_change(fill_method=None) + DY_CONST.get(code, 0.0) / 100.0 / PERIODS_PER_YEAR

    treasury = _merged_daily(store, ("treasury_long", "treasury"), "")
    if not treasury.empty and "cn2y" in treasury.columns:
        y2 = treasury["cn2y"].dropna().sort_index().reindex(dates, method="ffill")
        # 与月频短债口径一致：1 年久期近似，票息按周计。
        short = y2 / 100.0 / PERIODS_PER_YEAR - y2.diff() / 100.0
        money = y2 / 100.0 / PERIODS_PER_YEAR
        ret["defensive"] = 0.6 * short + 0.4 * money

    for key, dataset in (("overseas", "spx"), ("gold", "gold"), ("soybean", "soybean")):
        s = _weekly_from_daily(store, dataset, "close", dates)
        if not s.empty:
            ret[key] = s.pct_change(fill_method=None)
    if "overseas" in ret.columns:
        ret["spx"] = ret["overseas"]
    return ret


def execution_schedule(weight_log: list[dict[str, Any]], dates: pd.DatetimeIndex, start: str) -> list[dict[str, Any]]:
    """把月频信号映射到信号日后的首个周收盘；同一周只保留最后一个信号。"""
    picks: dict[pd.Timestamp, dict[str, Any]] = {}
    for item in weight_log:
        signal = pd.Timestamp(item["date"])
        if signal < pd.Timestamp(start):
            continue
        idx = dates.searchsorted(signal, side="left")
        if idx >= len(dates):
            continue
        exec_date = pd.Timestamp(dates[idx])
        picks[exec_date] = {
            "signal": signal,
            "date": exec_date,
            "weights": dict(item["weights"]),
        }
    return [picks[d] for d in sorted(picks)]


def run_weekly_weights(
    schedule: list[dict[str, Any]],
    weekly_ret: pd.DataFrame,
    dates: pd.DatetimeIndex,
    *,
    fee: bool = True,
    cost_rate: float = 0.001,
    fee_overrides: dict[str, float] | None = None,
) -> tuple[pd.Series, list[tuple[pd.Timestamp, float]]]:
    """按季度目标权重计算周收益；仓位在周内随行情漂移，调仓周扣交易成本。"""
    current: dict[str, float] = {"defensive": 1.0}
    values: list[float] = []
    index: list[pd.Timestamp] = []
    turnover_log: list[tuple[pd.Timestamp, float]] = []
    for i, item in enumerate(schedule):
        t = item["date"]
        target = item["weights"]
        turnover = sum(abs(target.get(k, 0.0) - current.get(k, 0.0)) for k in set(target) | set(current))
        turnover_log.append((t, turnover))
        current = dict(target)
        next_t = schedule[i + 1]["date"] if i + 1 < len(schedule) else pd.Timestamp(dates.max()) + pd.Timedelta(days=7)
        weeks = [d for d in dates if d > t and d <= next_t]
        for wi, d in enumerate(weeks):
            missing = [
                k for k, w in current.items()
                if w > 1e-12 and (k not in weekly_ret.columns or pd.isna(weekly_ret.loc[d, k]))
            ]
            if missing:
                raise ValueError(
                    f"周频回测在 {pd.Timestamp(d).date()} 缺少实际持仓资产的收益：{sorted(missing)}；"
                    "拒绝按 0 收益或现金替代。请补齐周频数据或剔除该有效样本区间。"
                )
            asset_returns = {k: float(weekly_ret.loc[d, k]) for k in current if k in weekly_ret.columns}
            r = sum(w * asset_returns[k] for k, w in current.items() if k in asset_returns)
            if fee:
                r -= sum(
                    w * asset_fee_rate(k, fee_overrides) / PERIODS_PER_YEAR
                    for k, w in current.items() if k in weekly_ret.columns
                )
            if wi == 0:
                r -= cost_rate * turnover
            values.append(r)
            index.append(d)
            current = drift_weights(current, asset_returns)
    return pd.Series(values, index=pd.to_datetime(index)).sort_index(), turnover_log


def run_weekly_static(
    weights: dict[str, float],
    weekly_ret: pd.DataFrame,
    dates: pd.DatetimeIndex,
    schedule_dates: list[pd.Timestamp],
    *,
    fee: bool = True,
    cost_rate: float = 0.001,
    fee_overrides: dict[str, float] | None = None,
) -> pd.Series:
    """固定权重基准的周频版本；首个调仓日不再收一次初始建仓成本。"""
    current = dict(weights)
    values: list[float] = []
    index: list[pd.Timestamp] = []
    for i, t in enumerate(schedule_dates):
        target = dict(weights)
        turnover = sum(abs(target.get(k, 0.0) - current.get(k, 0.0)) for k in set(target) | set(current))
        current = target
        next_t = schedule_dates[i + 1] if i + 1 < len(schedule_dates) else pd.Timestamp(dates.max()) + pd.Timedelta(days=7)
        weeks = [d for d in dates if d > t and d <= next_t]
        for wi, d in enumerate(weeks):
            missing = [
                k for k, w in current.items()
                if w > 1e-12 and (k not in weekly_ret.columns or pd.isna(weekly_ret.loc[d, k]))
            ]
            if missing:
                raise ValueError(f"周频基准在 {pd.Timestamp(d).date()} 缺少收益：{sorted(missing)}；请补齐周频数据")
            asset_returns = {k: float(weekly_ret.loc[d, k]) for k in current if k in weekly_ret.columns}
            r = sum(w * asset_returns[k] for k, w in current.items() if k in asset_returns)
            if fee:
                r -= sum(
                    w * asset_fee_rate(k, fee_overrides) / PERIODS_PER_YEAR
                    for k, w in current.items() if k in weekly_ret.columns
                )
            if wi == 0:
                r -= cost_rate * turnover
            values.append(r)
            index.append(d)
            current = drift_weights(current, asset_returns)
    return pd.Series(values, index=pd.to_datetime(index)).sort_index()


def build_weekly_curve(
    store: StoreReader,
    *,
    cs_codes: list[str],
    weight_log: list[dict[str, Any]],
    start: str,
    cost_rate: float = 0.001,
    fee_overrides: dict[str, float] | None = None,
) -> dict[str, Any]:
    """生成周频净值产物；缺少申万周频数据时返回空字典，不伪造曲线。"""
    dates = weekly_calendar(store)
    if len(dates) < 10:
        return {}
    warmup = pd.Timestamp(start) - pd.Timedelta(days=60)
    dates = dates[dates >= warmup]
    schedule = execution_schedule(weight_log, dates, start)
    if not schedule:
        return {}
    weekly_ret = build_weekly_returns(store, dates, cs_codes)
    strat, _ = run_weekly_weights(
        schedule, weekly_ret, dates, cost_rate=cost_rate, fee_overrides=fee_overrides
    )
    schedule_dates = [item["date"] for item in schedule]
    bench = run_weekly_static(
        {"cs:000300": 0.60, "defensive": 0.40},
        weekly_ret, dates, schedule_dates, cost_rate=cost_rate, fee_overrides=fee_overrides,
    )
    hs300 = run_weekly_static(
        {"cs:000300": 1.0},
        weekly_ret, dates, schedule_dates, cost_rate=cost_rate, fee_overrides=fee_overrides,
    )
    frame = pd.DataFrame(
        {"简版-季度": strat, "60/40": bench, "沪深300": hs300}
    ).sort_index().dropna(how="all")
    if frame.empty:
        return {}
    stats = {name: metrics(frame[name], periods_per_year=PERIODS_PER_YEAR) for name in frame.columns}
    for summary in stats.values():
        summary["weeks"] = summary.pop("months")
    return {
        "choice": "简版-季度",
        "start": str(frame.index.min().date()),
        "end": str(frame.index.max().date()),
        "periods_per_year": PERIODS_PER_YEAR,
        "execution": "月末信号后首个周收盘执行；季度调仓",
        "note": "周频只改变估值频率，不改变月频信号与季度调仓；官方指标仍按月频口径。",
        "max_drawdown": float(stats["简版-季度"]["max_drawdown"]),
        "metrics": stats,
        "returns": [
            {
                "date": str(pd.Timestamp(index).date()),
                **{name: (None if pd.isna(row[name]) else float(row[name])) for name in frame.columns},
            }
            for index, row in frame.iterrows()
        ],
    }
