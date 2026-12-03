# -*- coding: utf-8 -*-
"""输入数据校验：结构或取值不合法时直接中止，不做静默兜底。

设计原则：
- 结构性错误（缺列、空表、日期不可解析、最新 PE 缺失）抛 DataValidationError；
- 新鲜度只告警，不阻塞离线使用；过期天数由仪表盘展示。
"""
from __future__ import annotations

from typing import Any, Callable

import pandas as pd

Warn = Callable[[str], None]
DAILY_STALE_DAYS = 15
MONTHLY_STALE_DAYS = 45


class DataValidationError(RuntimeError):
    """输入数据校验失败。"""


def _fail(name: str, msg: str) -> None:
    raise DataValidationError(f"[{name}] {msg}")


def _require_columns(name: str, df: pd.DataFrame, cols: list[str]) -> None:
    if df is None or df.empty:
        _fail(name, "数据为空")
    missing = [c for c in cols if c not in df.columns]
    if missing:
        _fail(name, f"缺少列 {missing}")


def _parse_dates(name: str, series: pd.Series) -> pd.Series:
    d = pd.to_datetime(series, errors="coerce")
    bad = int(d.isna().sum())
    if bad:
        _fail(name, f"有 {bad} 行日期无法解析")
    return d


def _warn_age(name: str, latest: pd.Timestamp, limit: int, warn: Warn) -> None:
    age = (pd.Timestamp.now().normalize() - latest.normalize()).days
    if age > limit:
        warn(f"[数据新鲜度] {name} 最新 {latest.date()}，已 {age} 天未更新（阈值 {limit} 天）")


def validate_sw_monthly(df: pd.DataFrame, warn: Warn = print) -> None:
    name = "sw_monthly"
    _require_columns(name, df, ["date", "code", "close", "pe", "pb", "dy"])
    d = _parse_dates(name, df["date"])
    if df.assign(_d=d).duplicated(["_d", "code"]).any():
        _fail(name, "同一日期存在重复行业代码")
    pe = pd.to_numeric(df["pe"], errors="coerce")
    if pe.notna().mean() < 0.5:
        _fail(name, "PE 有效率低于 50%")
    latest = d.max()
    recent = pe[d == latest]
    if recent.empty or float((recent > 0).mean()) < 0.5:
        _fail(name, "最新月份 PE 正常值不足一半")
    _warn_age(name, latest, MONTHLY_STALE_DAYS, warn)


def validate_sw_daily(df: pd.DataFrame, warn: Warn = print) -> None:
    name = "sw_daily"
    _require_columns(name, df, ["date", "code", "close", "pe", "pb", "dy"])
    d = _parse_dates(name, df["date"])
    latest = d.max()
    latest_rows = df.loc[d == latest]
    if len(latest_rows) < 20:
        _fail(name, f"最新快照只有 {len(latest_rows)} 个行业，少于 20")
    close = pd.to_numeric(latest_rows["close"], errors="coerce")
    if close.notna().sum() < 20 or (close > 0).sum() < 20:
        _fail(name, "最新快照收盘价有效值不足 20 个")
    _warn_age(name, latest, DAILY_STALE_DAYS, warn)


def validate_cs_history(df: pd.DataFrame, code: str, warn: Warn = print) -> None:
    name = f"csindex/{code}"
    _require_columns(name, df, ["date", "close", "pe"])
    if len(df) < 250:
        _fail(name, f"仅 {len(df)} 行，历史不足")
    d = _parse_dates(name, df["date"])
    close = pd.to_numeric(df["close"], errors="coerce")
    if float((close > 0).mean()) < 0.95:
        _fail(name, "收盘价有效值低于 95%")
    last = df.loc[d.idxmax()]
    if pd.isna(pd.to_numeric(pd.Series([last.get("pe")]), errors="coerce").iloc[0]):
        _fail(name, "最新一条记录缺少 PE")
    _warn_age(name, d.max(), DAILY_STALE_DAYS, warn)


def validate_cs_dy(df: pd.DataFrame, code: str, warn: Warn = print) -> None:
    name = f"csindex_dy/{code}"
    _require_columns(name, df, ["date", "pe1", "pe2", "dy1", "dy2"])
    if len(df) < 5:
        _fail(name, f"仅 {len(df)} 行，不足 5 行")
    d = _parse_dates(name, df["date"])
    _warn_age(name, d.max(), DAILY_STALE_DAYS, warn)


def validate_treasury(treasury: dict[str, Any], warn: Warn = print) -> None:
    name = "treasury"
    value = treasury.get("value")
    try:
        value = float(value)
    except (TypeError, ValueError):
        _fail(name, f"10Y 国债收益率无效：{treasury.get('value')!r}")
    if not 0.0 < value < 20.0:
        _fail(name, f"10Y 国债收益率超出合理区间：{value}")
    try:
        date = pd.Timestamp(str(treasury.get("date")))
    except (TypeError, ValueError):
        _fail(name, f"日期无效：{treasury.get('date')!r}")
    _warn_age(name, date, DAILY_STALE_DAYS, warn)


def validate_treasury_long(df: pd.DataFrame) -> None:
    name = "treasury_long"
    _require_columns(name, df, ["date", "cn2y", "cn10y"])
    if len(df) < 1000:
        _fail(name, f"仅 {len(df)} 行，长历史不足")
    d = _parse_dates(name, df["date"])
    if pd.to_numeric(df["cn10y"], errors="coerce").notna().sum() < 1000:
        _fail(name, "cn10y 有效值不足 1000 行")
    if not d.is_monotonic_increasing:
        _fail(name, "日期未按升序排列")


def validate_quotes(quotes: dict[str, dict], instruments: list[dict]) -> None:
    name = "etf_quotes"
    if not quotes:
        _fail(name, "行情为空")
    missing: list[str] = []
    for ins in instruments:
        if not ins.get("active", True):
            continue
        key = f"{ins.get('market', 'sh')}{ins['code']}"
        price = (quotes.get(key) or {}).get("price")
        if price is None or float(price) <= 0:
            missing.append(key)
    if missing:
        _fail(name, f"启用标的缺少有效价格：{missing}")


def validate_config(config: dict[str, Any]) -> None:
    """配置结构与枚举校验：非法值直接报错，避免静默切换算法。"""
    name = "config"
    if not isinstance(config, dict):
        _fail(name, "必须是 JSON 对象")
    meta = config.get("meta") or {}
    if not str(meta.get("version", "")).strip():
        _fail(name, "缺少 meta.version")
    rules = config.get("rules")
    if not isinstance(rules, dict):
        _fail(name, "缺少 rules")
    if rules.get("weighting") not in ("simple", "scored"):
        _fail(name, f"rules.weighting 非法：{rules.get('weighting')!r}（只允许 simple / scored）")
    if rules.get("equity_signal") not in ("erp", "score"):
        _fail(name, f"rules.equity_signal 非法：{rules.get('equity_signal')!r}（只允许 erp / score）")
    bands = rules.get("erp_bands")
    if not isinstance(bands, list) or len(bands) < 2:
        _fail(name, "rules.erp_bands 必须是至少两档的列表")
    prev = None
    for item in bands:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            _fail(name, f"erp_bands 档位格式错误：{item!r}")
        th, w = float(item[0]), float(item[1])
        if not 0.0 <= w <= 1.0:
            _fail(name, f"erp_bands 权重超出 0-1：{item!r}")
        if prev is not None and th >= prev:
            _fail(name, "erp_bands 阈值必须严格降序")
        prev = th
    buckets = config.get("buckets")
    if not isinstance(buckets, list) or not buckets:
        _fail(name, "buckets 不能为空")
    ids: set[str] = set()
    refs: set[str] = set()
    for b in buckets:
        bid = str(b.get("id", ""))
        if not bid or bid in ids:
            _fail(name, f"bucket id 为空或重复：{bid!r}")
        ids.add(bid)
        lo, hi = float(b.get("min", 0.0)), float(b.get("max", 1.0))
        if not 0.0 <= lo <= hi <= 1.0:
            _fail(name, f"bucket {bid} 的 min/max 非法：{lo}/{hi}")
        if float(b.get("base", 0.0)) < 0:
            _fail(name, f"bucket {bid} 的 base 不能为负")
        for m in b.get("members", []):
            ref = str(m.get("ref", ""))
            if not ref or ref in refs:
                _fail(name, f"bucket {bid} 的成员 ref 为空或重复：{ref!r}")
            refs.add(ref)
            if float(m.get("weight", 0.0)) < 0:
                _fail(name, f"成员 {ref} 的 weight 不能为负")
    for ins in config.get("instruments", []):
        if ins.get("bucket") not in ids:
            _fail(name, f"标的 {ins.get('name')} 引用了不存在的 bucket：{ins.get('bucket')!r}")
        if not str(ins.get("code", "")).strip():
            _fail(name, f"标的 {ins.get('name')} 缺少 code")
    cyclical = (config.get("industry_meta") or {}).get("cyclical")
    if not isinstance(cyclical, list) or not all(isinstance(x, str) for x in cyclical):
        _fail(name, "industry_meta.cyclical 必须是字符串代码列表")


def validate_raw(raw: dict[str, Any], config: dict[str, Any], warn: Warn = print) -> None:
    """校验实时更新链路的全部输入；任一项失败即中止。"""
    validate_sw_monthly(raw.get("sw_monthly"), warn)
    validate_sw_daily(raw.get("sw_daily"), warn)
    cs_hist = raw.get("cs_hist") or {}
    if not cs_hist:
        _fail("csindex", "没有中证指数历史")
    for code, df in cs_hist.items():
        validate_cs_history(df, code, warn)
    for code, df in (raw.get("cs_dy") or {}).items():
        validate_cs_dy(df, code, warn)
    validate_treasury(raw.get("treasury") or {}, warn)
    validate_quotes(raw.get("etf_quotes") or {}, config.get("instruments", []))
