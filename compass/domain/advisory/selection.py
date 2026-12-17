"""建议层选车：按显式白名单 tracking 匹配 ETF，并按规模/费率/成立日/代码排序。"""
from __future__ import annotations

from typing import Any

import pandas as pd

from compass.domain.advisory.signals import _date_str


def parse_inception_date(value: Any) -> pd.Timestamp | None:
    """解析 etf_profile 的 inception_date（YYYYMMDD 数字或日期字符串）。"""
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        text = str(int(value))
    else:
        text = str(value).strip()
    if not text:
        return None
    if len(text) == 8 and text.isdigit():
        parsed = pd.to_datetime(text, format="%Y%m%d", errors="coerce")
    else:
        parsed = pd.to_datetime(text, errors="coerce")
    if pd.isna(parsed):
        return None
    return pd.Timestamp(parsed).normalize()


def _as_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _price_record(prices: dict[str, dict[str, Any]] | None, code: str) -> dict[str, Any] | None:
    if not prices:
        return None
    record = prices.get(str(code))
    if not isinstance(record, dict):
        return None
    price = _as_float(record.get("price"))
    price_date = pd.to_datetime(record.get("price_date"), errors="coerce")
    if price is None or price <= 0 or pd.isna(price_date):
        return None
    return {
        "price": price,
        "price_date": pd.Timestamp(price_date).normalize(),
        "source": str(record.get("source") or ""),
    }


def select_vehicles(
    exposure: dict[str, Any],
    *,
    catalog: pd.DataFrame | None,
    profiles: dict[str, dict[str, Any]] | None,
    prices: dict[str, dict[str, Any]] | None,
    as_of: pd.Timestamp | str,
    reference_date: pd.Timestamp | str | None,
    policy: dict[str, Any],
) -> tuple[dict[str, Any], list[str]]:
    """从目录/概况/行情选出主选 + 最多 2 只替代；返回 (vehicle, warnings)。"""
    ts = pd.Timestamp(as_of).normalize()
    ref = pd.Timestamp(reference_date).normalize() if reference_date is not None else ts
    cfg = policy["vehicle"]
    min_aum = float(cfg.get("min_aum_yi", 5.0))
    min_listed = int(cfg.get("min_listed_days", 180))
    max_price_age = int(cfg.get("max_price_age_days", 10))
    max_alternatives = int(cfg.get("max_alternatives", 2))
    liquidity_basis = str(cfg.get("liquidity_basis") or "aum_proxy")
    liquidity_verified = bool(cfg.get("liquidity_verified", False))
    tracking_set = {
        str(item).strip() for item in exposure.get("tracking_exact") or [] if str(item).strip()
    }
    profile_map = profiles or {}
    price_map = prices or {}
    warnings: list[str] = []
    exposure_id = str(exposure.get("id") or "")
    exposure_name = str(exposure.get("name") or exposure_id)

    candidates: list[dict[str, Any]] = []
    rejected_counts: dict[str, int] = {}
    if catalog is None or catalog.empty:
        warnings.append(f"[{exposure_id}] ETF 目录为空，无法选择 {exposure_name} 的候选 ETF")
    else:
        if "tracking" in catalog.columns:
            trackings = catalog["tracking"].astype(str).str.strip()
            matched = catalog[trackings.isin(tracking_set)]
        else:
            matched = catalog.iloc[0:0]
        columns = [str(column) for column in matched.columns]
        for values in matched.itertuples(index=False, name=None):
            row = dict(zip(columns, values, strict=False))
            tracking = str(row.get("tracking") or "").strip()
            if tracking not in tracking_set:
                continue
            code = str(row.get("code") or "").strip()
            if not code:
                continue
            profile = profile_map.get(code) or {}
            aum = _as_float(profile.get("aum_yi"))
            fee = _as_float(profile.get("fee_total_pct"))
            if fee is None:
                mgmt = _as_float(profile.get("mgmt_fee_pct"))
                custody = _as_float(profile.get("custody_fee_pct"))
                if mgmt is not None and custody is not None:
                    fee = round(mgmt + custody, 4)
            inception = parse_inception_date(profile.get("inception_date"))
            price = _price_record(price_map, code)
            reason = ""
            if not profile:
                reason = "profile_missing"
            elif aum is None or aum < min_aum:
                reason = "aum_below_min"
            elif inception is None:
                reason = "inception_missing"
            elif (ref - inception).days < min_listed:
                reason = "listed_days_short"
            elif price is None:
                reason = "price_missing"
            else:
                age = int((ref - price["price_date"]).days)
                if age < 0:
                    reason = "price_after_reference"
                elif age > max_price_age:
                    reason = "price_stale"
            if reason:
                rejected_counts[reason] = rejected_counts.get(reason, 0) + 1
                continue
            age = int((ref - price["price_date"]).days)
            listed_days = int((ref - inception).days)
            candidates.append(
                {
                    "code": code,
                    "name": str(row.get("name") or ""),
                    "market": str(row.get("market") or ""),
                    "tracking": tracking,
                    "aum_yi": round(float(aum), 4),
                    "fee_total_pct": None if fee is None else round(float(fee), 4),
                    "inception_date": _date_str(inception),
                    "listed_days": listed_days,
                    "price": round(float(price["price"]), 6),
                    "price_date": _date_str(price["price_date"]),
                    "price_age_days": age,
                    "price_source": price["source"],
                    "liquidity_basis": liquidity_basis,
                    "liquidity_verified": liquidity_verified,
                    "_sort": (
                        -float(aum),
                        float("inf") if fee is None else float(fee),
                        inception,
                        code,
                    ),
                }
            )

    candidates.sort(key=lambda item: item["_sort"])
    for item in candidates:
        item.pop("_sort", None)
    primary = candidates[0] if candidates else None
    alternatives = candidates[1 : 1 + max_alternatives] if len(candidates) > 1 else []
    vehicle = {
        "primary": primary,
        "alternatives": alternatives,
        "candidate_count": int(sum(rejected_counts.values())) + len(candidates),
        "eligible_count": len(candidates),
        "rejected_count": int(sum(rejected_counts.values())),
        "rejected_reason_counts": dict(sorted(rejected_counts.items())),
        "liquidity_basis": liquidity_basis,
        "liquidity_verified": liquidity_verified,
        "selection_rule": "aum_desc,fee_asc,inception_date_asc,code_asc",
    }
    if primary is None:
        detail = (
            f"候选 {vehicle['candidate_count']} 只均不满足条件（{vehicle['rejected_reason_counts']}）"
            if vehicle["candidate_count"]
            else "白名单 tracking 未匹配到目录 ETF"
        )
        warnings.append(f"[{exposure_id}] {exposure_name} 无合格主选 ETF：{detail}")
    return vehicle, warnings
