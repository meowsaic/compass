"""受控研究的公共工具：指标、桶映射与最新权重。

所有研究都只在内存里复制配置，不写正式 config.json，也不改变正式策略指纹。
"""

from __future__ import annotations

import pandas as pd

from compass.domain.metrics import metrics
from compass.engine.backtest import weights_at
from compass.engine.panels import Panels


def pct(x: float, digits: int = 1) -> str:
    return f"{float(x) * 100:.{digits}f}%"


def num(x: float, digits: int = 2) -> str:
    return f"{float(x):.{digits}f}"


def year_map(series: pd.Series) -> dict[str, float]:
    """按自然年复利的年度收益，键为年份字符串。"""
    if series is None or len(series) == 0:
        return {}
    s = series.dropna()
    if s.empty:
        return {}
    grouped = (1.0 + s).groupby(s.index.year).prod() - 1.0
    return {str(int(year)): float(value) for year, value in grouped.items()}


def metric_row(series: pd.Series, valid_start: str) -> dict[str, float]:
    full = metrics(series)
    valid = metrics(series.loc[valid_start:])
    return {
        "cagr": full["cagr"],
        "max_drawdown": full["max_drawdown"],
        "sharpe": full["sharpe"],
        "calmar": full["calmar"],
        "validation_cagr": valid["cagr"],
        "validation_max_drawdown": valid["max_drawdown"],
        "validation_sharpe": valid["sharpe"],
    }


def bucket_map(config: dict) -> dict[str, str]:
    """收益键 -> 桶 id；overseas/defensive/gold/commodity 是固定键。"""
    key_bucket: dict[str, str] = {}
    for instrument in config.get("instruments", []):
        if instrument.get("active"):
            key_bucket[str(instrument["ref"])] = str(instrument["bucket"])
    for fixed in ("overseas", "defensive", "gold", "commodity"):
        key_bucket[fixed] = fixed
    return key_bucket


def bucket_weights(config: dict, weights: dict[str, float]) -> dict[str, float]:
    key_bucket = bucket_map(config)
    out: dict[str, float] = {}
    for key, weight in weights.items():
        bucket = key_bucket.get(key, "other")
        out[bucket] = out.get(bucket, 0.0) + float(weight)
    return out


def latest_weights(config: dict, panels: Panels, tag: str) -> dict[str, float]:
    return weights_at(config, panels, panels.all_dates.max(), cache={}, wcache={}, tag=tag)


def avg_quarterly_turnover(turnover: list[tuple]) -> float:
    return sum(x[1] for x in turnover) / len(turnover) if turnover else 0.0


def yearly_bucket_contrib(
    config: dict,
    weight_log: list[dict],
    panels: Panels,
) -> dict[str, dict[str, float]]:
    """按年度的桶贡献（季度目标权重 × 月度收益的算术近似，未计权重漂移）。

    用于判断“某桶的收益贡献是否集中在少数年份”，不用于正式归因数字。
    """
    key_bucket = bucket_map(config)
    out: dict[str, dict[str, float]] = {}
    for i, entry in enumerate(weight_log):
        t = pd.Timestamp(entry["date"])
        end = pd.Timestamp(weight_log[i + 1]["date"]) if i + 1 < len(weight_log) else panels.all_dates.max()
        months = [d for d in panels.all_dates if t < d <= end]
        for m in months:
            year = str(m.year)
            bucket_year = out.setdefault(year, {})
            for key, weight in entry["weights"].items():
                if key not in panels.ret.columns or pd.isna(panels.ret.loc[m, key]):
                    continue
                bucket = key_bucket.get(key, "other")
                bucket_year[bucket] = bucket_year.get(bucket, 0.0) + float(weight) * float(panels.ret.loc[m, key])
    return out
