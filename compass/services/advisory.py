"""建议层编排：只读加载本地公开数据，计算研究建议快照（不写库、不联网）。"""
from __future__ import annotations

import hashlib
import json
import re
from datetime import date, datetime
from typing import Any

import pandas as pd

from compass.config import policy_fingerprint
from compass.domain.advisory import (
    ADVISORY_SCHEMA,
    advisory_policy_fingerprint,
    collect_item_reasons_risks_flags,
    compose_components,
    load_advisory_policy,
    missing_component,
    score_flow,
    score_relative_strength,
    score_trend,
    score_valuation,
    select_vehicles,
)
from compass.services import frame_cache
from compass.storage.repositories import Store

_EMPTY_COLUMNS = ["date", "ref", "field", "value", "available_date"]


def parse_as_of(value: Any) -> pd.Timestamp | None:
    """解析 as_of；只接受 YYYY-MM-DD（或日期对象），非法值抛 ValueError。"""
    if value is None:
        return None
    if isinstance(value, pd.Timestamp):
        if pd.isna(value):
            raise ValueError("as_of 不是合法日期")
        return pd.Timestamp(value).normalize()
    if isinstance(value, (datetime, date)):
        return pd.Timestamp(value).normalize()
    text = str(value).strip()
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
        raise ValueError(f"as_of 不是合法日期（需要 YYYY-MM-DD）：{value}")
    try:
        parsed = datetime.strptime(text, "%Y-%m-%d")
    except ValueError as exc:
        raise ValueError(f"as_of 不是合法日期（需要 YYYY-MM-DD）：{value}") from exc
    return pd.Timestamp(parsed).normalize()


def _default_as_of(store: Store) -> pd.Timestamp:
    for dataset, ref in (
        ("cs_index_long", "000985"),
        ("cs_index_long", None),
        ("cs_index", None),
        ("sw_monthly", None),
        ("etf_profile", None),
    ):
        latest = (
            store.market.latest_date(dataset, ref=ref)
            if ref is not None
            else store.market.latest_date(dataset)
        )
        if latest:
            parsed = pd.to_datetime(latest, errors="coerce")
            if pd.notna(parsed):
                return pd.Timestamp(parsed).normalize()
    return pd.Timestamp.today().normalize()


def _load_long(
    store: Store,
    dataset: str,
    *,
    ref: str | None = None,
    fields: list[str] | None = None,
) -> pd.DataFrame:
    try:
        long = store.market.load_series(dataset, ref=ref, fields=fields, with_release=True)
    except Exception:  # noqa: BLE001 - 可选数据集缺失按无数据处理
        return pd.DataFrame(columns=_EMPTY_COLUMNS)
    if long is None or long.empty:
        return pd.DataFrame(columns=_EMPTY_COLUMNS)
    frame = long.copy()
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    frame["available_date"] = pd.to_datetime(frame.get("available_date"), errors="coerce")
    frame["available_date"] = frame["available_date"].fillna(frame["date"])
    frame["value"] = pd.to_numeric(frame["value"], errors="coerce")
    frame = frame.dropna(subset=["date", "value"]).reset_index(drop=True)
    return frame


def _trading_dates(store: Store) -> list[pd.Timestamp]:
    dates: set[pd.Timestamp] = set()
    for dataset in ("cs_index_long", "cs_index", "trade_calendar"):
        try:
            values = store.market.available_dates(dataset)
        except Exception:  # noqa: BLE001
            continue
        if not values:
            continue
        parsed = pd.DatetimeIndex(pd.to_datetime(values, errors="coerce")).normalize()
        dates.update(parsed[parsed.notna()])
    return sorted(dates)


def _parse_quote_date(value: Any) -> pd.Timestamp | None:
    if value is None or value == "":
        return None
    text = str(value).strip()
    digits = re.sub(r"\D", "", text)
    if len(digits) >= 8:
        try:
            return pd.Timestamp(datetime.strptime(digits[:8], "%Y%m%d")).normalize()
        except ValueError:
            pass
    parsed = pd.to_datetime(text, errors="coerce")
    if pd.isna(parsed):
        return None
    return pd.Timestamp(parsed).normalize()


def _load_profiles(store: Store) -> tuple[dict[str, dict[str, Any]], pd.Timestamp | None]:
    long = _load_long(store, "etf_profile")
    if long.empty:
        return {}, None
    profiles: dict[str, dict[str, Any]] = {}
    # 按 (ref, field) 取最后一条即可；原来的嵌套 groupby 会逐字段构造
    # 子 DataFrame，1.2 万行逐组迭代耗时接近 2 秒。
    ordered = long.sort_values(["date", "available_date"], kind="mergesort")
    last_rows = ordered.drop_duplicates(subset=["ref", "field"], keep="last")
    for code, field, value in zip(
        last_rows["ref"], last_rows["field"], last_rows["value"], strict=False
    ):
        profiles.setdefault(str(code), {})[str(field)] = value
    max_date = last_rows["date"].max()
    return profiles, (pd.Timestamp(max_date).normalize() if pd.notna(max_date) else None)


def _load_prices(
    store: Store,
    *,
    reference_date: pd.Timestamp,
) -> dict[str, dict[str, Any]]:
    """加载最新价：quotes（当前快照）+ nt_prices / etf_universe_prices（按参考日截断）。"""
    prices: dict[str, dict[str, Any]] = {}
    priorities: dict[str, int] = {}

    def put(code: str, price: float, price_date: pd.Timestamp, source: str, priority: int) -> None:
        code = str(code or "").strip()
        if not code or price is None or price <= 0 or pd.isna(price_date):
            return
        day = pd.Timestamp(price_date).normalize()
        if day > reference_date:
            return
        current = prices.get(code)
        if current is not None:
            current_day = pd.Timestamp(current["price_date"]).normalize()
            if current_day > day:
                return
            if current_day == day and priorities.get(code, 99) <= priority:
                return
        prices[code] = {
            "price": float(price),
            "price_date": day,
            "source": source,
        }
        priorities[code] = priority

    try:
        quotes = store.portfolio.quotes()
    except Exception:  # noqa: BLE001
        quotes = {}
    for key, quote in quotes.items():
        code = str(getattr(quote, "code", "") or key)
        price = getattr(quote, "price", None)
        day = _parse_quote_date(getattr(quote, "updated_at", None))
        if price is None or day is None:
            continue
        put(code, float(price), day, "quotes", 0)

    for priority, dataset in ((1, "nt_prices"), (2, "etf_universe_prices")):
        long = _load_long(store, dataset, fields=["close"])
        if long.empty:
            continue
        frame = long[
            (long["date"] <= reference_date) & (long["available_date"] <= reference_date)
        ]
        if frame.empty:
            continue
        frame = frame.sort_values(["date", "available_date"], kind="mergesort")
        for ref, group in frame.groupby("ref"):
            last = group.iloc[-1]
            put(str(ref), float(last["value"]), pd.Timestamp(last["date"]), dataset, priority)
    return prices


def _universe_snapshot_date(store: Store, profile_date: pd.Timestamp | None) -> pd.Timestamp | None:
    dates: list[pd.Timestamp] = []
    if profile_date is not None:
        dates.append(profile_date)
    for dataset in ("etf_profile", "etf_universe_prices", "nt_prices"):
        latest = store.market.latest_date(dataset)
        if latest:
            parsed = pd.to_datetime(latest, errors="coerce")
            if pd.notna(parsed):
                dates.append(pd.Timestamp(parsed).normalize())
    try:
        quotes = store.portfolio.quotes()
    except Exception:  # noqa: BLE001
        quotes = {}
    for quote in quotes.values():
        parsed = _parse_quote_date(getattr(quote, "updated_at", None))
        if parsed is not None:
            dates.append(parsed)
    return max(dates) if dates else None


def _resolve_core_config(config: Any) -> dict[str, Any]:
    if config is None:
        try:
            from compass.config import load_config

            return load_config().raw
        except Exception:  # noqa: BLE001 - 配置不可用时按空配置降级
            return {}
    if hasattr(config, "raw"):
        raw = config.raw
        return raw if isinstance(raw, dict) else {}
    return config if isinstance(config, dict) else {}


def _core_fingerprint(config: Any) -> str:
    raw = _resolve_core_config(config)
    if not raw:
        return ""
    try:
        return policy_fingerprint(raw)
    except Exception:  # noqa: BLE001
        return ""


def _flow_for_code(
    store: Store,
    code: str,
    *,
    as_of: pd.Timestamp,
    policy: dict[str, Any],
) -> dict[str, Any]:
    cfg = policy["flow"]
    field = str(cfg.get("field") or "shares")
    datasets = [str(item) for item in cfg.get("datasets") or []]

    def rank(component: dict[str, Any]) -> int:
        status = str(component.get("status") or "")
        if status == "ok":
            return 3
        if status in ("stale", "insufficient_history"):
            return 2
        return 1

    best: dict[str, Any] | None = None
    for dataset in datasets:
        frame = _load_long(store, dataset, ref=code, fields=[field])
        component = score_flow(
            frame,
            as_of=as_of,
            policy=policy,
            source_dataset=dataset,
            code=code,
        )
        if component["status"] == "ok":
            return component
        if best is None or rank(component) > rank(best):
            best = component
    return best or score_flow(None, as_of=as_of, policy=policy, code=code)


def _empty_component(key: str, policy: dict[str, Any], *, flag: str, risk: str) -> dict[str, Any]:
    return missing_component(key, policy=policy, flag=flag, risk=risk)


def _summary(items: list[dict[str, Any]], policy: dict[str, Any]) -> dict[str, Any]:
    by_stance: dict[str, int] = {}
    for item in items:
        stance = str(item.get("stance") or "")
        by_stance[stance] = by_stance.get(stance, 0) + 1
    groups_cfg = list(policy.get("groups") or [])
    group_ids = [str(group.get("id")) for group in groups_cfg]
    for item in items:
        group_id = str((item.get("exposure") or {}).get("group") or "")
        if group_id and group_id not in group_ids:
            group_ids.append(group_id)
    by_group: dict[str, Any] = {}
    for group_id in group_ids:
        meta = next(
            (group for group in groups_cfg if str(group.get("id")) == group_id),
            {"id": group_id, "name": group_id},
        )
        group_items = [
            item
            for item in items
            if str((item.get("exposure") or {}).get("group") or "") == group_id
        ]
        by_group[group_id] = {
            "name": str(meta.get("name") or group_id),
            "total": len(group_items),
            "attention": sum(1 for item in group_items if item.get("stance") == "关注"),
            "observe": sum(1 for item in group_items if item.get("stance") == "观察"),
            "not_now": sum(1 for item in group_items if item.get("stance") == "暂不关注"),
            "insufficient": sum(1 for item in group_items if item.get("stance") == "数据不足"),
            "watch_only": sum(1 for item in group_items if item.get("watch_only")),
        }
    return {
        "total": len(items),
        "attention": by_stance.get("关注", 0),
        "observe": by_stance.get("观察", 0),
        "not_now": by_stance.get("暂不关注", 0),
        "insufficient": by_stance.get("数据不足", 0),
        "watch_only": sum(1 for item in items if item.get("watch_only")),
        "by_group": by_group,
    }


def _snapshot_id(payload: dict[str, Any]) -> str:
    clone = {
        key: value
        for key, value in payload.items()
        if key not in ("snapshot_id", "generated_at")
    }
    canonical = json.dumps(
        clone,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def build_advisory_snapshot(
    store: Store,
    *,
    as_of: str | date | datetime | pd.Timestamp | None = None,
    policy: dict[str, Any] | str | None = None,
    config: Any = None,
) -> dict[str, Any]:
    """生成建议层快照；只读存储层，不写库、不联网、不产生订单。"""
    policy_obj = load_advisory_policy(policy)
    ts = parse_as_of(as_of) or _default_as_of(store)
    core_fp = _core_fingerprint(config)
    advisory_fp = advisory_policy_fingerprint(policy_obj)

    trading_dates = _trading_dates(store)
    catalog = store.market.load_etf_catalog()
    profiles, profile_date = _load_profiles(store)
    snapshot_date = _universe_snapshot_date(store, profile_date)
    universe_pit = bool(snapshot_date is not None and ts >= snapshot_date)
    reference_date = max(ts, snapshot_date) if snapshot_date is not None else ts
    prices = _load_prices(store, reference_date=reference_date)

    benchmark_cfg = policy_obj["relative_strength"]["benchmark"]
    benchmark_long = _load_long(
        store,
        str(benchmark_cfg.get("dataset") or "cs_index_long"),
        ref=str(benchmark_cfg.get("ref") or "000985"),
        fields=[str(benchmark_cfg.get("field") or "close")],
    )
    benchmark_ref = str(benchmark_cfg.get("ref") or "000985")

    items: list[dict[str, Any]] = []
    warnings: list[str] = []
    if not universe_pit:
        warnings.append(
            "历史 as_of 使用当前 ETF 目录/概况/行情快照（universe_pit=false），"
            "车辆选择与价格年龄仅作诊断"
        )
    if snapshot_date is None:
        warnings.append("缺少 ETF 目录/概况/行情快照，车辆选择不可用")

    data_cache: dict[tuple[str, str, tuple[str, ...]], pd.DataFrame] = {}

    def cached_long(dataset: str, ref: str, fields: list[str]) -> pd.DataFrame:
        key = (dataset, ref, tuple(sorted(fields)))
        if key not in data_cache:
            data_cache[key] = _load_long(store, dataset, ref=ref, fields=fields)
        return data_cache[key]

    for exposure in policy_obj.get("exposures") or []:
        exposure_id = str(exposure.get("id") or "")
        exposure_name = str(exposure.get("name") or exposure_id)
        benchmark = exposure.get("benchmark")
        watch_only = bool(exposure.get("watch_only", False))
        vehicle, vehicle_warnings = select_vehicles(
            exposure,
            catalog=catalog,
            profiles=profiles,
            prices=prices,
            as_of=ts,
            reference_date=reference_date,
            policy=policy_obj,
        )
        warnings.extend(vehicle_warnings)

        if isinstance(benchmark, dict):
            kind = str(benchmark.get("type") or "")
            ref = str(benchmark.get("ref") or "")
            if kind == "sw":
                valuation_cfg = policy_obj["valuation"]["sw"]
                dataset = str(valuation_cfg.get("dataset") or "sw_monthly")
                fields = sorted(
                    {str(metric["field"]) for metric in valuation_cfg.get("metrics") or []}
                    | {"close"}
                )
            else:
                kind = "cs"
                valuation_cfg = policy_obj["valuation"]["cs"]
                dataset = str(valuation_cfg.get("dataset") or "cs_index_long")
                fields = sorted(
                    {str(metric["field"]) for metric in valuation_cfg.get("metrics") or []}
                    | {"close"}
                )
            exposure_long = cached_long(dataset, ref, fields)
            raw_metrics = {
                str(metric["field"]): exposure_long
                for metric in valuation_cfg.get("metrics") or []
            }
            valuation = score_valuation(
                raw_metrics,
                as_of=ts,
                policy=policy_obj,
                benchmark_type=kind,
                trading_dates=trading_dates,
            )
            trend = score_trend(
                exposure_long,
                as_of=ts,
                policy=policy_obj,
                trading_dates=trading_dates,
            )
            relative_strength = score_relative_strength(
                exposure_long,
                benchmark_long,
                as_of=ts,
                policy=policy_obj,
                benchmark_ref=benchmark_ref,
                trading_dates=trading_dates,
            )
        else:
            valuation = _empty_component(
                "valuation",
                policy_obj,
                flag="valuation_missing",
                risk="估值缺失：无基准的主题只进观察名单，不强行映射",
            )
            trend = _empty_component(
                "trend",
                policy_obj,
                flag="trend_missing",
                risk="趋势缺失：无基准的主题只进观察名单，不强行映射",
            )
            relative_strength = _empty_component(
                "relative_strength",
                policy_obj,
                flag="relative_strength_missing",
                risk="相对强弱缺失：无基准的主题只进观察名单，不强行映射",
            )

        primary = vehicle.get("primary")
        if isinstance(primary, dict) and primary.get("code"):
            flow = _flow_for_code(
                store,
                str(primary["code"]),
                as_of=ts,
                policy=policy_obj,
            )
        else:
            flow = _empty_component(
                "flow",
                policy_obj,
                flag="flow_missing",
                risk="资金流缺失：无主选 ETF（记 0 分、0 覆盖，不重算分母）",
            )

        components = {
            "valuation": valuation,
            "trend": trend,
            "relative_strength": relative_strength,
            "flow": flow,
        }
        grade = compose_components(components, policy_obj)

        extra_reasons: list[str] = []
        extra_risks: list[str] = []
        extra_flags: list[str] = []
        if watch_only:
            extra_flags.append("watch_only_no_benchmark")
            extra_risks.append("无基准的主题只进观察名单，不强行映射")
        if not universe_pit:
            extra_flags.append("universe_pit_false")
            extra_risks.append(
                "历史 as_of 使用当前 ETF 目录/概况/行情快照，universe_pit=false，车辆选择仅作诊断"
            )
        if isinstance(primary, dict):
            fee_text = (
                f"{primary['fee_total_pct']:.2f}%"
                if primary.get("fee_total_pct") is not None
                else "—"
            )
            extra_reasons.append(
                f"主选 ETF {primary['code']} {primary.get('name') or ''}"
                f"（AUM {primary.get('aum_yi')} 亿，费率 {fee_text}，"
                f"价格年龄 {primary.get('price_age_days')} 天；流动性口径 aum_proxy，未验证）"
            )
        else:
            extra_flags.append("vehicle_missing")
            if int(vehicle.get("candidate_count") or 0) > 0:
                extra_flags.append("vehicle_insufficient_candidates")
            extra_risks.append("无合格主选 ETF：请检查目录/概况/价格新鲜度或白名单 tracking")
        reasons, risks, flags = collect_item_reasons_risks_flags(
            components,
            grade=grade,
            extra_reasons=extra_reasons,
            extra_risks=extra_risks,
            extra_flags=extra_flags,
        )
        component_dates = [
            str(component["data_date"])
            for component in components.values()
            if component.get("data_date")
        ]
        item = {
            "exposure": {
                "id": exposure_id,
                "name": exposure_name,
                "group": str(exposure.get("group") or ""),
                "kind": str(exposure.get("kind") or ""),
                "watch_only": watch_only,
                "benchmark": benchmark if isinstance(benchmark, dict) else None,
            },
            "watch_only": watch_only,
            "stance": grade["stance"],
            "direction": grade["direction"],
            "score": grade["score"],
            "coverage": grade["coverage"],
            "components": components,
            "vehicle": vehicle,
            "reasons": reasons,
            "risks": risks,
            "flags": flags,
            "data_date": max(component_dates) if component_dates else str(ts.date()),
            "universe_pit": universe_pit,
            "diagnostic_only": not universe_pit,
        }
        items.append(item)
        if float(grade["coverage"]) < 1.0:
            warnings.append(
                f"[{exposure_id}] {exposure_name} 覆盖不完整（coverage={grade['coverage']:.2f}，"
                f"flags={'、'.join(flags) if flags else '无'}）"
            )

    if items and all(float(item.get("coverage") or 0.0) <= 0.0 for item in items):
        warnings.append("建议层所需数据缺失：全部标的按数据不足处理")

    # 固定顺序去重 warnings，避免依赖集合遍历顺序。
    warnings = list(dict.fromkeys(warnings))

    payload: dict[str, Any] = {
        "schema": ADVISORY_SCHEMA,
        "as_of": str(ts.date()),
        "policy_version": str(policy_obj.get("version") or ""),
        "advisory_policy_fingerprint": advisory_fp,
        "core_policy_fingerprint": core_fp,
        "scope": {
            "layer": str((policy_obj.get("scope") or {}).get("layer") or "advisory"),
            "produces_orders": False,
            "affects_core_weight": False,
            "enters_core_backtest": False,
            "note": str(
                (policy_obj.get("scope") or {}).get("note")
                or "只给研究建议，不占核心权重、不进核心回测、不生成订单"
            ),
        },
        "pit": {
            "as_of": str(ts.date()),
            "universe_snapshot_date": str(snapshot_date.date()) if snapshot_date is not None else None,
            "universe_pit": universe_pit,
            "monthly_completed_only": True,
            "share_available_lag_days": int((policy_obj.get("flow") or {}).get("available_lag_days", 1)),
            "note": (
                "月度信号只取已走完月份；按 as_of 截断；份额按 date+1 可用；"
                "目录/概况/行情为当前快照，历史 as_of 标记 universe_pit=false 且仅作诊断"
            ),
        },
        "summary": _summary(items, policy_obj),
        "warnings": warnings,
        "items": items,
    }
    payload["snapshot_id"] = _snapshot_id(payload)
    payload["generated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    return payload


def cached_advisory_snapshot(
    store: Store,
    *,
    as_of: str | date | datetime | pd.Timestamp | None = None,
    policy: dict[str, Any] | str | None = None,
    config: Any = None,
) -> dict[str, Any]:
    """读时缓存建议快照：key 含 schema、建议策略指纹、核心策略指纹、as_of。"""
    policy_obj = load_advisory_policy(policy)
    advisory_fp = advisory_policy_fingerprint(policy_obj)
    resolved_config = _resolve_core_config(config)
    core_fp = _core_fingerprint(resolved_config)
    parsed_as_of = parse_as_of(as_of)
    as_of_key = str(parsed_as_of.date()) if parsed_as_of is not None else ""
    key = ("advisory_snapshot", ADVISORY_SCHEMA, advisory_fp, core_fp, as_of_key)

    def build() -> dict[str, Any]:
        return build_advisory_snapshot(
            store,
            as_of=parsed_as_of,
            policy=policy_obj,
            config=resolved_config,
        )

    return frame_cache.cached_frame(key, store, build)
