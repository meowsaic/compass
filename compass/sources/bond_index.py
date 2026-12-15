"""中债-新综合指数：风险比价维度里的债券端。

研报的「股债年度波动差」= 股票年化波动率 − 债券年化波动率，债券端必须是
债券指数收益（不得用国债收益率变动冒名）。`bond_new_composite_index_cbond`
提供 2002 年以来的中债-新综合指数日值，用它算债券年化波动率。
"""
from __future__ import annotations

import pandas as pd

from compass.logging import log
from compass.storage.repositories import Store

DATASET = "bond_index"


def parse_bond_index(raw: pd.DataFrame) -> pd.DataFrame:
    if raw is None or raw.empty:
        raise RuntimeError("[中债] 接口返回空")
    out = raw.rename(columns={"date": "date", "value": "close"}).copy()
    out["date"] = pd.to_datetime(out["date"], errors="coerce")
    out["close"] = pd.to_numeric(out["close"], errors="coerce")
    out = out[["date", "close"]].dropna(subset=["date", "close"]).sort_values("date")
    if out.empty:
        raise RuntimeError("[中债] 无有效数据")
    return out


def refresh(store: Store) -> int:
    import akshare as ak

    try:
        out = parse_bond_index(ak.bond_new_composite_index_cbond())
        store.market.register_dataset(
            DATASET,
            "中债-新综合指数",
            "input",
            provider="中国债券信息网（经乐咕/akshare）",
            frequency="daily",
            notes="财富指数口径；用于债券年化波动率，不得用国债收益率变动替代",
        )
        count = store.market.upsert_series(DATASET, "", out, ["close"], name="中债新综合")
        log(f"[中债] 入库 {count} 行，最新 {out['date'].max().date()}")
        return count
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"[中债] 抓取失败：{type(exc).__name__} {str(exc)[:120]}") from exc
