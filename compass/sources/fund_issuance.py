"""新成立基金月度发行份额：交易结构情绪维度的「量」端。

研报用基金发行量刻画增量资金的亢奋程度。数据源 `fund_new_found_em` 只保留
近三年成立记录（接口特性），因此该序列的历史长度显著短于其他输入，SPEC 里
显式标注起点，不用其他口径补齐。

口径：按「成立日期」归属月份，汇总募集份额（亿份）；同时给出权益类
（股票型 + 混合型）子口径。保留已清盘基金不影响历史月度汇总。
"""
from __future__ import annotations

import pandas as pd

from compass.logging import log
from compass.storage.repositories import Store

DATASET = "fund_issuance"


def _equity_mask(types: pd.Series) -> pd.Series:
    text = types.fillna("").astype(str)
    return text.str.contains("股票", na=False) | text.str.contains("混合", na=False)


def parse_fund_issuance(raw: pd.DataFrame) -> pd.DataFrame:
    if raw is None or raw.empty:
        raise RuntimeError("[基金发行] 接口返回空")
    out = raw.rename(
        columns={"成立日期": "date", "募集份额": "shares", "基金类型": "fund_type"}
    ).copy()
    out["date"] = pd.to_datetime(out["date"], errors="coerce")
    out["shares"] = pd.to_numeric(out["shares"], errors="coerce")
    out = out.dropna(subset=["date", "shares"])
    if out.empty:
        raise RuntimeError("[基金发行] 无有效成立记录")
    out["is_equity"] = _equity_mask(out["fund_type"])
    out["month"] = out["date"].dt.to_period("M").dt.to_timestamp("M")
    grouped = out.groupby("month").apply(
        lambda g: pd.Series(
            {
                "shares_all": float(g["shares"].sum()),
                "shares_equity": float(g.loc[g["is_equity"], "shares"].sum()),
                "count_equity": int(g["is_equity"].sum()),
            }
        ),
        include_groups=False,
    )
    grouped = grouped.reset_index().rename(columns={"month": "date"})
    # 成立即发行完成，发行数据最迟在成立次日可观测；保守取 +1 天。
    grouped["release_date"] = grouped["date"] + pd.Timedelta(days=1)
    return grouped.sort_values("date")


def refresh(store: Store) -> int:
    import akshare as ak

    try:
        out = parse_fund_issuance(ak.fund_new_found_em())
        store.market.register_dataset(
            DATASET,
            "新成立基金发行份额",
            "input",
            provider="东方财富",
            frequency="monthly",
            notes="按成立日期汇总募集份额（亿份）；接口仅保留近三年，历史起点以实际为准",
        )
        count = store.market.upsert_series(
            DATASET,
            "",
            out,
            ["shares_all", "shares_equity", "count_equity"],
            name="新发基金",
            meta={"coverage": "近三年", "source_limit": True},
        )
        log(f"[基金发行] 入库 {count} 行，最新 {out['date'].max().date()}")
        return count
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"[基金发行] 抓取失败：{type(exc).__name__} {str(exc)[:120]}") from exc
