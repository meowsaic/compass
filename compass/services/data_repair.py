"""可追溯的数据缺口审计与官方源修复。"""
from __future__ import annotations

from typing import Any

import pandas as pd

from compass.sources.csindex import CS_LONG_BASE_DATE, pseudo_row_reasons
from compass.storage.repositories import Store

# r2 库取证：801950 在 2014-02~2016-12 的 35 个月为 Imp_国防军工代理行；
# 2021-12 起才是真实煤炭历史。清理范围固定、可重复执行。
SW_IMP_REF = "801950"
SW_IMP_START = "2014-02-01"
SW_IMP_END = "2016-12-31"
SW_IMP_REAL_NAME = "煤炭"
CS_CLEAN_DATASETS = ("cs_index", "cs_index_long")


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


def repair_sw_imp_proxy(
    store: Store,
    *,
    ref: str = SW_IMP_REF,
    start: str = SW_IMP_START,
    end: str = SW_IMP_END,
    name: str = SW_IMP_REAL_NAME,
    log=print,
) -> dict[str, Any]:
    """移除 801950 误拼接的 Imp_国防军工代理行，并修正 series_meta 名称。

    保留 2021-12 起的真实煤炭历史；重复执行时 deleted_rows=0。审计输出删除
    行数、实际删除日期范围与清理后的剩余区间，便于 manifest 追溯。
    """
    meta_before = store.market.series_meta_map("sw_monthly").get(str(ref), {})
    names_before = {field: item.get("name", "") for field, item in meta_before.items()}
    result = store.market.delete_observations_range(
        "sw_monthly", str(ref), start, end, rename=name
    )
    meta_after = store.market.series_meta_map("sw_monthly").get(str(ref), {})
    names_after = {field: item.get("name", "") for field, item in meta_after.items()}
    result.update(
        {
            "date_from": str(start)[:10],
            "date_to": str(end)[:10],
            "meta_names_before": names_before,
            "meta_names_after": names_after,
        }
    )
    log(
        f"[修复] sw_monthly {ref} {result['date_from']}~{result['date_to']} 清理 "
        f"{result['deleted_rows']} 行（{result['deleted_first'] or '—'} ~ {result['deleted_last'] or '—'}）；"
        f"剩余 {result['remaining_rows']} 行（{result['remaining_first'] or '—'} ~ {result['remaining_last'] or '—'}）"
    )
    return result


def _detect_cs_pseudo_rows(store: Store, dataset: str) -> dict[str, list[dict[str, Any]]]:
    """按确定性规则找出 cs_index/cs_index_long 的非交易日伪行（ref -> 明细）。"""
    long = store.market.load_series(dataset, fields=["close", "pe", "amount"])
    if long.empty:
        return {}
    long = long.copy()
    long["ref"] = long["ref"].astype(str)
    frame = (
        long.pivot_table(index=["ref", "date"], columns="field", values="value", aggfunc="last")
        .reset_index()
        .sort_values(["ref", "date"])
    )
    protect = {CS_LONG_BASE_DATE} if dataset == "cs_index_long" else set()
    found: dict[str, list[dict[str, Any]]] = {}
    for ref, group in frame.groupby("ref", sort=True):
        group = group.reset_index(drop=True)
        reasons = pseudo_row_reasons(group, protect_dates=protect)
        bad = group[reasons.ne("")].copy()
        if bad.empty:
            continue
        bad["reason"] = reasons[reasons.ne("")].to_numpy()
        items: list[dict[str, Any]] = []
        for row in bad.itertuples():
            day = pd.Timestamp(row.date).strftime("%Y-%m-%d")
            items.append(
                {
                    "date": day,
                    "reason": str(row.reason),
                    "close": None if pd.isna(row.close) else float(row.close),
                    "pe": None if not hasattr(row, "pe") or pd.isna(row.pe) else float(row.pe),
                    "amount": None if not hasattr(row, "amount") or pd.isna(row.amount) else float(row.amount),
                }
            )
        found[str(ref)] = items
    return found


def clean_csindex_pseudo_rows(
    store: Store,
    *,
    dry_run: bool = False,
    log=print,
) -> dict[str, Any]:
    """清理 cs_index / cs_index_long 的非交易日伪行（规则见 pseudo_row_reasons）。

    保留 cs_index_long 2005-01-01 基期行；删除后重建 series_meta。重复执行
    不会继续删行，适合审计与回滚核对。
    """
    datasets: dict[str, Any] = {}
    for dataset in CS_CLEAN_DATASETS:
        candidates = _detect_cs_pseudo_rows(store, dataset)
        selections = {
            ref: [item["date"] for item in rows]
            for ref, rows in candidates.items()
            if rows
        }
        candidate_dates = sum(len(v) for v in selections.values())
        detail = {
            ref: [
                {"date": item["date"], "reason": item["reason"]}
                for item in rows
            ]
            for ref, rows in candidates.items()
            if rows
        }
        all_candidate_dates = [d for dates in selections.values() for d in dates]
        if dry_run:
            result: dict[str, Any] = {
                "dataset": dataset,
                "dry_run": True,
                "deleted_rows": 0,
                "candidate_dates": candidate_dates,
                "refs": sorted(selections),
                "first_date": min(all_candidate_dates) if all_candidate_dates else None,
                "last_date": max(all_candidate_dates) if all_candidate_dates else None,
                "per_ref": detail,
            }
        else:
            deleted = store.market.delete_observations_dates(dataset, selections)
            per_ref: dict[str, Any] = {}
            for ref in sorted(detail):
                per_ref[ref] = {
                    "dates": detail[ref],
                    "deleted_rows": int((deleted.get("per_ref") or {}).get(ref, {}).get("rows", 0)),
                }
            result = {
                "dataset": dataset,
                "dry_run": False,
                "deleted_rows": deleted["deleted_rows"],
                "candidate_dates": candidate_dates,
                "refs": deleted["refs"],
                "first_date": deleted["first_date"],
                "last_date": deleted["last_date"],
                "per_ref": per_ref,
            }
        verb = "将删除" if dry_run else "已删除"
        log(
            f"[清理] {dataset} {verb} {result['deleted_rows']} 行观测"
            f"（{candidate_dates} 个标的-日期，{result['first_date'] or '—'} ~ {result['last_date'] or '—'}）"
        )
        datasets[dataset] = result
    return {"dry_run": dry_run, "datasets": datasets}
