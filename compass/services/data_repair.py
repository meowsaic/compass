"""可追溯的数据缺口审计与官方源修复。"""
from __future__ import annotations

from typing import Any

import pandas as pd

from compass.storage.repositories import Store


def sw_missing_months(store: Store, codes: list[str] | None = None) -> list[dict[str, Any]]:
    """找出“已有月度价格、但 pe/pb/dy 缺失”的具体月份。"""
    long = store.market.load_series("sw_monthly")
    if long.empty:
        return []
    if codes:
        long = long[long["ref"].isin(codes)]
    rows: list[dict[str, Any]] = []
    for code, group in long.groupby("ref"):
        frame = group.pivot_table(index="date", columns="field", values="value", aggfunc="last")
        if "close" not in frame:
            continue
        frame.index = pd.to_datetime(frame.index)
        for field in ("close", "pe", "pb", "dy"):
            if field not in frame:
                frame[field] = float("nan")
        valid = frame["close"].first_valid_index()
        if valid is None:
            continue
        missing = frame.loc[valid:]
        for date, row in missing.iterrows():
            absent = [f for f in ("close", "pe", "pb", "dy") if pd.isna(row[f])]
            if absent:
                rows.append({"dataset": "sw_monthly", "ref": str(code), "date": date.strftime("%Y-%m-%d"), "missing_fields": absent})
    return rows


def repair_sw_from_daily(store: Store, issues: list[dict[str, Any]], *, log=print) -> int:
    """用官方日度接口的月内最后有效值补缺失字段，不覆盖已有非空观测。

    月度观测的日期是当月最后交易日（如 2013-06-28），不是自然月末；补写时
    必须沿用该月已有日期，否则同一月份会出现两个日期标签。
    """
    from compass.sources.sw import fetch_daily

    if not issues:
        return 0
    by_month: dict[str, dict[str, set[str]]] = {}
    for issue in issues:
        month = str(issue["date"])[:7]
        by_month.setdefault(month, {}).setdefault(str(issue["date"]), set()).add(str(issue["ref"]))
    total = 0
    for month, by_date in sorted(by_month.items()):
        month_start = pd.Timestamp(month + "-01")
        start = (month_start - pd.Timedelta(days=10)).strftime("%Y%m%d")
        end = (month_start + pd.offsets.MonthEnd(0) + pd.Timedelta(days=7)).strftime("%Y%m%d")
        daily = fetch_daily(start, end).sort_values(["code", "date"])
        for date_text, codes in sorted(by_date.items()):
            target = pd.Timestamp(date_text)
            month_rows = daily[(daily["date"] >= month_start) & (daily["date"] <= target)]
            for code in sorted(codes):
                code_rows = month_rows[month_rows["code"].astype(str) == str(code)]
                if code_rows.empty:
                    log(f"[修复] {month} {code} 官方日度仍无数据")
                    continue
                for field in ("close", "pe", "pb", "dy"):
                    if field not in code_rows:
                        continue
                    valid = code_rows.dropna(subset=[field])
                    if valid.empty:
                        continue
                    # 只补该月缺失字段；先读取现有值，避免覆盖历史月报。
                    existing = store.market.load_frame(
                        "sw_monthly", ref=str(code), fields=[field], start=date_text, end=date_text
                    )
                    if not existing.empty and field in existing.columns and pd.notna(existing.iloc[-1][field]):
                        continue
                    row = valid.tail(1).copy()
                    row["date"] = target
                    total += store.market.upsert_series(
                        "sw_monthly", str(code), row[["date", field]], [field],
                        name=str(row.iloc[-1].get("name") or code),
                    )
            log(f"[修复] {month} 官方月内最后有效字段处理完成：{', '.join(sorted(codes))}")
    return total
