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
    """用官方日度接口的月内最后交易日快照补缺失字段，不覆盖已有非空观测。"""
    from compass.sources.sw import fetch_daily

    if not issues:
        return 0
    by_month: dict[str, set[str]] = {}
    for issue in issues:
        by_month.setdefault(issue["date"][:7], set()).add(issue["ref"])
    total = 0
    for month, codes in sorted(by_month.items()):
        month_start = pd.Timestamp(month + "-01")
        start = (month_start - pd.Timedelta(days=10)).strftime("%Y%m%d")
        end = (month_start + pd.offsets.MonthEnd(0) + pd.Timedelta(days=7)).strftime("%Y%m%d")
        daily = fetch_daily(start, end)
        daily = daily[(daily["date"] >= month_start) & (daily["date"] <= month_start + pd.offsets.MonthEnd(0))]
        daily = daily.sort_values(["code", "date"])
        for code in sorted(codes):
            code_rows = daily[daily["code"].astype(str) == str(code)]
            if code_rows.empty:
                log(f"[修复] {month} {code} 官方日度仍无数据")
                continue
            month_end = month_start + pd.offsets.MonthEnd(0)
            for field in ("close", "pe", "pb", "dy"):
                if field not in code_rows:
                    continue
                valid = code_rows.dropna(subset=[field])
                if valid.empty:
                    continue
                row = valid.tail(1).copy()
                row["date"] = month_end
                # 只补该月缺失字段；先读取现有值，避免覆盖历史月报。
                existing = store.market.load_frame("sw_monthly", ref=str(code), fields=[field], start=month_end, end=month_end)
                if not existing.empty and field in existing.columns and pd.notna(existing.iloc[-1][field]):
                    continue
                total += store.market.upsert_series(
                    "sw_monthly", str(code), row[["date", field]], [field],
                    name=str(row.iloc[-1].get("name") or code),
                )
        log(f"[修复] {month} 官方月内最后有效字段处理完成：{', '.join(sorted(codes))}")
    return total
