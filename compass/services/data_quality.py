"""数据集目录、新鲜度、覆盖和抓取健康度。"""
from __future__ import annotations

import re
from datetime import date, datetime
from typing import Any

import pandas as pd

from compass.config import Config, policy_fingerprint
from compass.sources.csindex import CS_PE_JUMP_RATIO
from compass.storage.repositories import Store

# max_age 是自然日；阈值覆盖周末和常见节假日。long/optional 数据不阻断当前决策。
# category 用于 Web 数据页按类别分组展示；未登记的运行库数据集归入“其他”。
DATASETS: dict[str, dict[str, Any]] = {
    "sw_monthly": {"title": "申万一级行业月度估值", "category": "核心估值", "provider": "申万宏源", "frequency": "monthly", "unit": "点 / 倍 / %", "max_age": 50, "critical": True, "fields": ["close", "pe", "pb", "dy"]},
    "sw_weekly": {"title": "申万一级行业周度估值", "category": "核心估值", "provider": "申万宏源", "frequency": "weekly", "unit": "点 / 倍 / %", "max_age": 20, "critical": False, "fields": ["close", "dy"]},
    "sw_daily": {"title": "申万一级行业日度估值", "category": "核心估值", "provider": "申万宏源", "frequency": "daily", "unit": "点 / 倍 / %", "max_age": 12, "critical": False, "fields": ["close", "pe", "pb", "dy"]},
    "cs_index": {"title": "中证指数日度行情与 PE", "category": "核心估值", "provider": "中证指数", "frequency": "daily", "unit": "点 / 倍", "max_age": 10, "critical": True, "fields": ["close", "pe"]},
    "cs_dividend": {"title": "中证指数股息率", "category": "核心估值", "provider": "中证指数", "frequency": "daily", "unit": "%", "max_age": 15, "critical": False, "fields": ["dy1", "dy2"]},
    "erp_history": {"title": "ERP 历史（日频）", "category": "核心估值", "provider": "本地派生", "frequency": "daily", "unit": "%", "max_age": 20, "critical": False, "fields": ["erp"]},
    "sw_benchmark": {"title": "申万一级行业基准权重（中证全指）", "category": "核心估值", "provider": "中证指数", "frequency": "monthly", "unit": "%", "max_age": 45, "critical": False, "fields": ["weight_pct"]},
    "treasury": {"title": "10 年期国债收益率", "category": "核心估值", "provider": "东方财富", "frequency": "daily", "unit": "%", "max_age": 10, "critical": True, "fields": ["cn10y"]},
    "legulegu_pe": {"title": "沪深300静态 PE（仅长历史补缺）", "category": "核心估值", "provider": "乐咕乐股", "frequency": "daily", "unit": "倍", "max_age": 15, "critical": False, "fields": ["static_pe"]},
    "margin": {"title": "融资融券（沪深京合计）", "category": "资金面与 ETF", "provider": "东方财富", "frequency": "daily", "unit": "亿元 / % / 人", "max_age": 10, "critical": False, "fields": ["margin_balance", "balance_ratio", "trade_amt_ratio"]},
    "nt_shares": {"title": "ETF 交易所份额", "category": "资金面与 ETF", "provider": "沪深交易所", "frequency": "daily", "unit": "份", "max_age": 10, "critical": False, "fields": ["shares"]},
    "nt_prices": {"title": "ETF 收盘价", "category": "资金面与 ETF", "provider": "新浪财经", "frequency": "daily", "unit": "元", "max_age": 10, "critical": False, "fields": ["close"]},
    "nt_holders": {"title": "ETF 前十大持有人定期报告", "category": "资金面与 ETF", "provider": "基金定期报告", "frequency": "半年 / 年度", "unit": "份 / %", "max_age": 220, "critical": False, "fields": ["shares", "pct"]},
    "nt_holder_reports": {"title": "ETF 定期报告持有人可用日与汇总", "category": "资金面与 ETF", "provider": "基金定期报告 / 东方财富公告", "frequency": "半年 / 年度", "unit": "只 / 份 / %", "max_age": None, "critical": False, "fields": []},
    "etf_universe_shares": {"title": "全市场同指数 ETF 份额", "category": "资金面与 ETF", "provider": "沪深交易所", "frequency": "daily", "unit": "份", "max_age": 10, "critical": False, "fields": ["shares"]},
    "etf_universe_prices": {"title": "全市场同指数 ETF 最新价", "category": "资金面与 ETF", "provider": "新浪财经", "frequency": "daily", "unit": "元", "max_age": 10, "critical": False, "fields": ["close"]},
    "etf_profile": {"title": "ETF 基金概况快照（成立日/规模/费率）", "category": "资金面与 ETF", "provider": "天天基金 F10", "frequency": "snapshot", "unit": "亿元 / % / YYYYMMDD", "max_age": None, "critical": False, "fields": []},
    "etf_nav": {"title": "宽基 ETF 日频净值", "category": "资金面与 ETF", "provider": "东方财富", "frequency": "daily", "unit": "元", "max_age": 10, "critical": False, "fields": ["nav", "acc_nav"]},
    "cs_index_long": {"title": "中证指数长历史", "category": "市场与宏观", "provider": "历史归档 / 中证指数", "frequency": "daily", "unit": "点 / 倍", "max_age": 45, "critical": False, "fields": ["close", "pe"]},
    # 综合赔率输入：只检查新鲜度（不阻断决策），字段缺失由 research odds 的覆盖率报告暴露。
    "lg_valuation": {"title": "全A估值（乐咕）", "category": "赔率与另类资产", "provider": "乐咕乐股", "frequency": "daily/monthly", "unit": "倍 / 比例 / %", "max_age": 15, "critical": False, "fields": ["pb_median", "broken_net_ratio", "dy", "pe_ttm_median"]},
    "macro_cn": {"title": "中国季度 GDP", "category": "市场与宏观", "provider": "国家统计局", "frequency": "quarterly", "unit": "% / 亿元", "max_age": 130, "critical": False, "fields": ["gdp_yoy_nominal", "gdp_ttm"]},
    "market_monthly": {"title": "沪深股市月度市值与成交额", "category": "市场与宏观", "provider": "沪深交易所", "frequency": "monthly", "unit": "亿元", "max_age": 50, "critical": False, "fields": ["total_mcap", "amount", "turnover_mcap"]},
    "bond_index": {"title": "中债-新综合指数", "category": "市场与宏观", "provider": "中国债券信息网", "frequency": "daily", "unit": "点", "max_age": 15, "critical": False, "fields": ["close"]},
    "fund_issuance": {"title": "新成立基金发行份额", "category": "市场与宏观", "provider": "东方财富", "frequency": "monthly", "unit": "亿份", "max_age": 45, "critical": False, "fields": ["shares_equity"]},
    "market_snapshot": {"title": "全市场个股快照聚合", "category": "市场与宏观", "provider": "腾讯行情", "frequency": "daily", "unit": "家 / 倍 / 比例", "max_age": 10, "critical": False, "fields": ["breadth_pct", "concentration"]},
    "market_snapshot_history": {"title": "全市场横截面聚合（历史回补）", "category": "市场与宏观", "provider": "腾讯行情", "frequency": "daily", "unit": "家 / 亿元 / 比例", "max_age": None, "critical": False, "fields": ["breadth_pct", "concentration"]},
    "treasury_long": {"title": "国债长历史（2Y/10Y）", "category": "市场与宏观", "provider": "历史归档 / 东方财富", "frequency": "daily", "unit": "%", "max_age": 45, "critical": False, "fields": ["cn2y", "cn10y"]},
    "spx": {"title": "标普500长历史", "category": "赔率与另类资产", "provider": "历史归档", "frequency": "daily", "unit": "点", "max_age": 45, "critical": False, "fields": ["close"]},
    "gold": {"title": "黄金长历史", "category": "赔率与另类资产", "provider": "上海黄金交易所 / 新浪财经（沪金主力连续 AU0）", "frequency": "daily", "unit": "元/克", "max_age": 45, "critical": False, "fields": ["close"]},
    "soybean": {"title": "豆粕长历史", "category": "赔率与另类资产", "provider": "历史归档", "frequency": "daily", "unit": "点", "max_age": 45, "critical": False, "fields": ["close"]},
    # 资金面数据不参与正式决策，但必须可见；只检查新鲜度，不把行业字段当必填。
    "fund_positions": {"title": "主动权益基金股票仓位", "category": "基金持仓研究", "provider": "天天基金", "frequency": "quarterly", "unit": "%", "max_age": 120, "critical": False, "fields": []},
    "fund_holdings_top10": {"title": "主动权益基金前十大重仓", "category": "基金持仓研究", "provider": "天天基金", "frequency": "quarterly", "unit": "%", "max_age": 120, "critical": False, "fields": []},
    "fund_holdings_full": {"title": "主动权益基金全量持仓", "category": "基金持仓研究", "provider": "天天基金", "frequency": "semi-annual", "unit": "%", "max_age": 220, "critical": False, "fields": []},
    "fund_holdings_sample": {"title": "头部基金长历史样本持仓（2014-2024 冻结）", "category": "基金持仓研究", "provider": "天天基金", "frequency": "semi-annual", "unit": "%", "max_age": None, "critical": False, "fields": []},
    "fund_industry_agg": {"title": "主动权益基金行业配置聚合", "category": "基金持仓研究", "provider": "本地派生", "frequency": "semi-annual", "unit": "%", "max_age": 220, "critical": False, "fields": []},
    "fund_nav": {"title": "基金规模/净值", "category": "基金持仓研究", "provider": "天天基金", "frequency": "quarterly", "unit": "亿元", "max_age": 120, "critical": False, "fields": []},
}

CATEGORY_ORDER = ["核心估值", "市场与宏观", "资金面与 ETF", "基金持仓研究", "赔率与另类资产", "其他"]

# 申万一级行业 2021 版 31 个代码；质量检查必须覆盖全部行业，而不只是配置启用的子集。
SW_MONTHLY_INDUSTRIES = (
    "801010", "801030", "801040", "801050", "801080", "801110", "801120", "801130",
    "801140", "801150", "801160", "801170", "801180", "801200", "801210", "801230",
    "801710", "801720", "801730", "801740", "801750", "801760", "801770", "801780",
    "801790", "801880", "801890", "801950", "801960", "801970", "801980",
)
SW_MONTHLY_FIELDS = ("close", "pe", "pb", "dy")
# 2017-01~2021-11 上游月报/日度均只返回 27 个行业（无 801950），是申万分类口径
# 调整导致的真实空缺，不是抓取失败；连续性检查对该区间单独豁免。
SW_KNOWN_REF_GAPS = {"801950": (pd.Period("2017-01", freq="M"), pd.Period("2021-11", freq="M"))}
SW_IMP_PROXY_PREFIX = "Imp_"
# 中证 PE 起点晚于收盘价起点超过该天数（或样本不足 36 个月）时只展示覆盖/起点，不补值。
CS_PE_SHORT_LAG_DAYS = 90


def _sw_monthly_audit(store: Store) -> list[dict[str, Any]]:
    """申万月度完整性审计：31 行业覆盖、月度连续性、全历史字段缺失。"""
    long = store.market.load_series("sw_monthly", fields=list(SW_MONTHLY_FIELDS))
    if long.empty:
        return []
    long = long.copy()
    long["ref"] = long["ref"].astype(str)
    long = long[long["ref"].str.fullmatch(r"\d{6}", na=False)]
    if long.empty:
        return []
    issues: list[dict[str, Any]] = []
    refs = sorted(set(long["ref"]))
    missing_refs = sorted(set(SW_MONTHLY_INDUSTRIES) - set(refs))
    if missing_refs:
        # 小样本合成库不把“缺少其余行业”升级为阻断，真实全量库缺行业才阻断。
        severity = "error" if len(refs) >= 16 else "warning"
        issues.append({
            "code": "sw_monthly_missing_industries",
            "severity": severity,
            "ref": "",
            "last_date": None,
            "message": (
                f"申万月度缺少 {len(missing_refs)} 个一级行业："
                f"{', '.join(missing_refs[:8])}{' 等' if len(missing_refs) > 8 else ''}"
            ),
        })
    # 只解析一次日期，避免全表解析后再逐行业重复 parse。
    long["_month"] = pd.to_datetime(long["date"], errors="coerce").dt.to_period("M")
    months = sorted(set(long["_month"].dropna()))
    if len(months) >= 2:
        expected = pd.period_range(months[0], months[-1], freq="M")
        missing_months = [str(p) for p in expected if p not in set(months)]
        if missing_months:
            issues.append({
                "code": "sw_monthly_missing_month",
                "severity": "error",
                "ref": "",
                "last_date": str(months[-1]),
                "message": (
                    f"申万月度日期不连续：缺 {len(missing_months)} 个月"
                    f"（{', '.join(missing_months[:6])}{' 等' if len(missing_months) > 6 else ''}）"
                ),
            })
    ref_month_sets = {
        str(ref): set(group["_month"].dropna())
        for ref, group in long.groupby("ref", sort=False)
    }
    for ref, month_set in sorted(ref_month_sets.items()):
        ref_months = sorted(month_set)
        if len(ref_months) < 2:
            continue
        expected = pd.period_range(ref_months[0], ref_months[-1], freq="M")
        gaps = [p for p in expected if p not in month_set]
        known = SW_KNOWN_REF_GAPS.get(str(ref))
        if known is not None:
            gaps = [p for p in gaps if not (known[0] <= p <= known[1])]
        if gaps:
            issues.append({
                "code": "sw_monthly_ref_gap",
                "severity": "error",
                "ref": str(ref),
                "last_date": str(ref_months[-1]),
                "message": (
                    f"行业 {ref} 月度不连续：缺 {len(gaps)} 个月"
                    f"（{', '.join(str(p) for p in gaps[:6])}{' 等' if len(gaps) > 6 else ''}）"
                ),
            })
    pivot = long.pivot_table(index=["ref", "date"], columns="field", values="value", aggfunc="last")
    for field in SW_MONTHLY_FIELDS:
        if field not in pivot.columns:
            continue
        if field == "close":
            mask = pivot[field].isna()
        else:
            mask = pivot["close"].notna() & pivot[field].isna()
        bad = pivot[mask]
        if bad.empty:
            continue
        bad_dates = pd.to_datetime(bad.index.get_level_values("date"), errors="coerce")
        bad_periods = bad_dates.to_period("M")
        bad_months = sorted({str(p) for p in bad_periods[~bad_periods.isna()]})
        bad_refs = sorted({str(r) for r in bad.index.get_level_values("ref")})
        issues.append({
            "code": "sw_monthly_missing_field",
            "severity": "error",
            "ref": "",
            "field": field,
            "last_date": str(months[-1]) if months else None,
            "message": (
                f"申万月度 {field} 缺失 {len(bad)} 个行业月"
                f"（月份：{', '.join(bad_months[:6])}{' 等' if len(bad_months) > 6 else ''}；"
                f"行业：{', '.join(bad_refs[:6])}{' 等' if len(bad_refs) > 6 else ''}）"
            ),
        })
    meta = store.market.series_meta_map("sw_monthly")
    for ref in sorted(meta):
        fields = meta.get(ref) or {}
        imp_fields = sorted(
            field
            for field, item in fields.items()
            if str(item.get("name") or "").startswith(SW_IMP_PROXY_PREFIX)
        )
        if not imp_fields:
            continue
        last_date = next(
            (item.get("last_date") for item in fields.values() if item.get("last_date")),
            None,
        )
        issues.append({
            "code": "sw_monthly_imp_proxy_series",
            "severity": "warning",
            "ref": str(ref),
            "field": ",".join(imp_fields),
            "last_date": str(last_date) if last_date else None,
            "message": (
                f"行业 {ref} 存在 Imp_ 代理序列（字段：{', '.join(imp_fields)}），"
                "不进入估值统计（非阻断告警）"
            ),
        })
    return issues


def _cs_pe_coverage(
    store: Store, dataset: str, *, pe_long: pd.DataFrame | None = None
) -> list[dict[str, Any]]:
    """中证指数 PE 覆盖/起点：只展示覆盖，不补值。"""
    meta = store.market.series_meta_map(dataset)
    if pe_long is None:
        pe_long = store.market.load_series(dataset, fields=["pe"])
    months_by_ref: dict[str, int] = {}
    if not pe_long.empty:
        work = pe_long.copy()
        work["ref"] = work["ref"].astype(str)
        work["month"] = pd.to_datetime(work["date"], errors="coerce").dt.to_period("M")
        work = work.dropna(subset=["month"])
        for ref, group in work.groupby("ref"):
            months_by_ref[str(ref)] = int(group["month"].nunique())
    rows: list[dict[str, Any]] = []
    for ref in sorted(meta):
        close_meta = (meta.get(ref) or {}).get("close") or {}
        pe_meta = (meta.get(ref) or {}).get("pe") or {}
        if not pe_meta:
            continue
        close_first = close_meta.get("first_date")
        pe_first = pe_meta.get("first_date")
        lag_days = None
        if close_first and pe_first:
            lag_days = int((pd.Timestamp(pe_first) - pd.Timestamp(close_first)).days)
        pe_months = months_by_ref.get(str(ref), 0)
        rows.append(
            {
                "ref": str(ref),
                "close_first_date": close_first,
                "pe_first_date": pe_first,
                "pe_last_date": pe_meta.get("last_date"),
                "pe_rows": int(pe_meta.get("row_count") or 0),
                "pe_months": pe_months,
                "starts_later_days": lag_days,
                "short_36m": bool(0 < pe_months < 36),
                "short_history": bool(
                    (lag_days is not None and lag_days > CS_PE_SHORT_LAG_DAYS)
                    or (0 < pe_months < 36)
                ),
            }
        )
    return rows


def _cs_index_audit(
    store: Store,
    dataset: str,
    *,
    pe_long: pd.DataFrame | None = None,
    pe_coverage: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """中证指数非阻断审计：PE 水平跳变告警（不改值）与短 PE 历史覆盖展示。"""
    issues: list[dict[str, Any]] = []
    if pe_long is None:
        pe_long = store.market.load_series(dataset, fields=["pe"])
    if not pe_long.empty:
        work = pe_long.copy()
        work["ref"] = work["ref"].astype(str)
        work["value"] = pd.to_numeric(work["value"], errors="coerce")
        work["date"] = pd.to_datetime(work["date"], errors="coerce")
        work = work.dropna(subset=["date", "value"]).sort_values(["ref", "date"])
        work["prev"] = work.groupby("ref")["value"].shift(1)
        work["ratio"] = work["value"] / work["prev"]
        jumps = work[
            work["prev"].notna()
            & (work["prev"] > 0)
            & (
                (work["ratio"] >= CS_PE_JUMP_RATIO)
                | (work["ratio"] <= 1 / CS_PE_JUMP_RATIO)
            )
        ]
        for row in jumps.itertuples():
            date_text = pd.Timestamp(row.date).strftime("%Y-%m-%d")
            prev_value = float(row.prev)
            current_value = float(row.value)
            ratio = float(row.ratio)
            issues.append({
                "code": "cs_pe_level_jump",
                "severity": "warning",
                "ref": str(row.ref),
                "field": "pe",
                "date": date_text,
                "last_date": date_text,
                "prev": round(prev_value, 4),
                "current": round(current_value, 4),
                "ratio": round(ratio, 4),
                "multiple": round(ratio, 2),
                "note": "上游口径待核验；历史值未修改",
                "message": (
                    f"{row.ref} PE 在 {date_text} 由 {prev_value:.2f} 变为 {current_value:.2f}"
                    f"（{ratio:.2f}x），上游口径待核验（仅告警，未修改历史值）"
                ),
            })
    if dataset == "cs_index":
        coverage_items = (
            pe_coverage if pe_coverage is not None else _cs_pe_coverage(store, dataset, pe_long=pe_long)
        )
        for item in coverage_items:
            if not item["short_history"]:
                continue
            months_text = f"{item['pe_months']} 个月"
            if item["short_36m"]:
                months_text += "（不足 36 个月）"
            issues.append({
                "code": "short_pe_history",
                "severity": "warning",
                "ref": item["ref"],
                "field": "pe",
                "last_date": item["pe_last_date"],
                "pe_first_date": item["pe_first_date"],
                "pe_months": item["pe_months"],
                "starts_later_days": item["starts_later_days"],
                "note": "仅展示覆盖/起点，不补值",
                "message": (
                    f"{item['ref']} PE 自 {item['pe_first_date']} 起（{months_text}，"
                    f"晚于收盘价起点 {item['close_first_date']}），仅展示覆盖/起点，不补值"
                ),
            })
    return issues


def dataset_definition(key: str) -> dict[str, Any]:
    return DATASETS.get(
        key,
        {"title": key, "category": "其他", "provider": "", "frequency": "", "unit": "", "max_age": None, "critical": False, "fields": []},
    )


def _field_coverage(key: str, definition: dict[str, Any], latest_all: dict[str, dict[str, dict[str, tuple[str, Any]]]]) -> dict[str, Any]:
    """已定义字段在最新观测中的覆盖情况；用于显式暴露 pb_median 这类缺失字段。"""
    expected = [str(f) for f in definition.get("fields", [])]
    if not expected:
        return {"expected": 0, "present": [], "missing": [], "ratio": None}
    refs = latest_all.get(key, {})
    present: list[str] = []
    for field in expected:
        check = "dy1" if field == "dy" and key == "cs_dividend" else field
        if any(
            values.get(check) is not None and values[check][1] is not None
            for values in refs.values()
        ):
            present.append(field)
    missing = [f for f in expected if f not in present]
    return {
        "expected": len(expected),
        "present": present,
        "missing": missing,
        "ratio": round(len(present) / len(expected), 4),
    }


def _freshness_status(rows: int, issues: list[dict[str, Any]], age: int | None, max_age: int | None) -> str:
    stale_codes = {"stale", "stale_ref", "stale_field"}
    if rows == 0:
        return "empty"
    if any(i.get("code") in stale_codes for i in issues) or (age is not None and max_age is not None and age > max_age):
        return "stale"
    if issues:
        return "warning"
    return "ok"


def _parse_date(value: Any) -> datetime | None:
    text = str(value or "").strip()
    if not text:
        return None
    try:
        return datetime.strptime(text[:10], "%Y-%m-%d")
    except (TypeError, ValueError):
        pass
    # quotes.updated_at 等紧凑时间戳：YYYYMMDD[HHMMSS]
    if len(text) >= 8 and text[:8].isdigit():
        try:
            return datetime.strptime(text[:8], "%Y%m%d")
        except ValueError:
            return None
    try:
        parsed = pd.to_datetime(text, errors="coerce")
        return None if pd.isna(parsed) else parsed.to_pydatetime()
    except Exception:  # noqa: BLE001
        return None


def _decision_policy(policy: dict[str, Any] | None = None) -> dict[str, Any]:
    if isinstance(policy, dict):
        return policy
    try:
        from compass.domain.decision.policy import load_decision_policy

        return load_decision_policy()
    except Exception:  # noqa: BLE001 - policy 不可读时退化为空规则
        return {}


def cached_data_quality(
    store: Store,
    config: Config | dict | None = None,
    *,
    policy: dict[str, Any] | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """带缓存的质量评估：版本键含数据库状态、程序版本、配置指纹、策略指纹与自然日。

    质量结论依赖“今天”（新鲜度与当前未完成月），因此跨天必须失效；
    传入 now 或显式 policy 的调用保持无缓存语义，便于测试固定时钟与自定义策略。
    """
    if now is not None:
        return assess_data_quality(store, config, now=now, policy=policy)
    cfg = config.raw if isinstance(config, Config) else (config or {})
    try:
        config_key = policy_fingerprint(cfg)
    except Exception:  # noqa: BLE001 - 配置不可计算指纹时按原始内容兜底
        config_key = repr(cfg)
    if isinstance(policy, dict):
        try:
            from compass.domain.decision.policy import decision_policy_fingerprint

            policy_key = decision_policy_fingerprint(policy)
        except Exception:  # noqa: BLE001
            policy_key = repr(policy)
    else:
        policy_obj = _decision_policy(None)
        if policy_obj:
            try:
                from compass.domain.decision.policy import decision_policy_fingerprint

                policy_key = decision_policy_fingerprint(policy_obj)
            except Exception:  # noqa: BLE001
                policy_key = "unavailable"
        else:
            policy_key = "unavailable"
    from compass.services import frame_cache

    def build() -> dict[str, Any]:
        return assess_data_quality(store, cfg, policy=policy)

    return frame_cache.cached_frame(
        ("data_quality", "v1"),
        store,
        build,
        extra=(config_key, policy_key, date.today().isoformat()),
    )


def _load_input_frame(
    store: Store,
    dataset: str,
    ref: str,
    field: str,
    cache: dict[tuple[str, str, str], pd.DataFrame],
) -> pd.DataFrame:
    key = (dataset, ref or "", field)
    if key in cache:
        return cache[key]
    try:
        frame = store.market.load_series(
            dataset,
            ref=ref,
            fields=[field],
            with_release=True,
        )
    except Exception:  # noqa: BLE001 - 可选输入缺失按空帧处理
        frame = pd.DataFrame()
    if frame is None or frame.empty:
        result = pd.DataFrame(columns=["date", "value", "available_date"])
    else:
        result = frame.copy()
        result["date"] = pd.to_datetime(result["date"], errors="coerce")
        if "available_date" in result.columns:
            result["available_date"] = pd.to_datetime(result["available_date"], errors="coerce")
        else:
            result["available_date"] = result["date"]
        result["available_date"] = result["available_date"].fillna(result["date"])
        result["value"] = pd.to_numeric(result["value"], errors="coerce")
        result = result.dropna(subset=["date", "value"]).sort_values(["date", "available_date"])
    cache[key] = result
    return result


def _input_metrics(frame: pd.DataFrame, current: datetime) -> dict[str, Any]:
    """按今天截断后的最新值、可用日龄、月份数与历史行数。"""
    cutoff = pd.Timestamp(current).normalize()
    if frame is None or frame.empty:
        return {
            "rows": 0, "months": 0, "latest_value": None,
            "latest_date": None, "latest_available": None, "age_days": None,
            "latest_raw_date": None, "is_current_period": False, "future_date": False,
        }
    dates = pd.to_datetime(frame["date"], errors="coerce")
    available = pd.to_datetime(frame["available_date"], errors="coerce").fillna(dates)
    raw_latest = dates.max()
    valid = frame[(dates <= cutoff) & (available <= cutoff)]
    if valid.empty:
        return {
            "rows": 0, "months": 0, "latest_value": None,
            "latest_date": None, "latest_available": None, "age_days": None,
            "latest_raw_date": None if pd.isna(raw_latest) else raw_latest, "is_current_period": False,
            "future_date": bool(pd.notna(raw_latest) and raw_latest > cutoff),
        }
    valid_dates = pd.to_datetime(valid["date"])
    valid_available = pd.to_datetime(valid["available_date"]).fillna(valid_dates)
    latest_date = valid_dates.max()
    latest_available = valid_available.max()
    age = (cutoff - latest_available.normalize()).days
    return {
        "rows": int(len(valid)),
        "months": int(valid_dates.dt.to_period("M").nunique()),
        "latest_value": float(pd.to_numeric(valid["value"], errors="coerce").iloc[-1]),
        "latest_date": latest_date,
        "latest_available": latest_available,
        "age_days": int(age),
        "latest_raw_date": None if pd.isna(raw_latest) else raw_latest,
        "is_current_period": bool(
            pd.notna(raw_latest) and raw_latest.to_period("M") >= cutoff.to_period("M")
        ),
        "future_date": bool(pd.notna(raw_latest) and raw_latest > cutoff),
    }


def _assess_decision_inputs(
    store: Store,
    config: dict[str, Any],
    policy: dict[str, Any],
    current: datetime,
    *,
    coverage_all: dict[str, dict[str, dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """按决策实际输入评估可决策性；与分析层旧门禁（critical 数据集）分离。

    - 阻断级（blockers）：ERP 的 PE/10Y 缺失/超龄/历史不足、趋势或风险状态
      核心指数缺失/超龄/历史不足、赔率六项全部不可用、显式正权重时 gold 缺失、
      有持仓时核心 ETF 缺价。
    - 警告级（warnings）：pb_median 缺失、fund_issuance 历史不足/未完成月、
      单项赔率缺失/超龄/历史不足、gold 权重 0 时缺失、价格/净值缺失（无持仓）、
      风险状态波动率历史不足等；警告不阻断决策但必须可见。
    """
    cache: dict[tuple[str, str, str], pd.DataFrame] = {}
    blockers: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    today_str = current.date().isoformat()

    def record(
        severity: str,
        code: str,
        input_key: str,
        dataset: str,
        ref: str,
        field: str,
        date: Any,
        message: str,
    ) -> None:
        date_text = None if date is None else str(date)[:10]
        item = {
            "code": code,
            "severity": severity,
            "input": input_key,
            "dataset": dataset,
            "ref": ref,
            "field": field,
            "date": date_text,
            # 兼容旧前端问题表（读取 last_date）。
            "last_date": date_text,
            "message": message,
        }
        (blockers if severity == "error" else warnings).append(item)

    def frame_for(dataset: str, ref: str, field: str) -> pd.DataFrame:
        return _load_input_frame(store, dataset, ref, field, cache)

    def daily_to_complete_monthly(frame: pd.DataFrame) -> pd.DataFrame:
        """逐日明细 -> 仅完整自然月的月频序列（排除当前未完成月）。"""
        if frame is None or frame.empty:
            return pd.DataFrame(columns=["date", "value", "available_date"])
        work = frame.copy()
        work["period"] = pd.to_datetime(work["date"], errors="coerce").dt.to_period("M")
        work = work[work["period"] < pd.Timestamp(current).to_period("M")]
        if work.empty:
            return pd.DataFrame(columns=["date", "value", "available_date"])
        grouped = work.groupby("period", as_index=False).agg(
            value=("value", "sum"),
            available_date=("available_date", "max"),
        )
        grouped["date"] = grouped["period"].dt.to_timestamp("M")
        return grouped[["date", "value", "available_date"]]

    # 1) 赔率六项（policy.odds.indicators）
    odds_cfg = policy.get("odds") or {}
    min_months = int(odds_cfg.get("min_months", 36))
    specs = list(odds_cfg.get("indicators") or [])
    odds_usable = 0
    for spec in specs:
        key = str(spec.get("key") or "")
        dataset = str(spec.get("dataset") or "")
        ref = str(spec.get("ref") or "")
        field = str(spec.get("field") or "value")
        frame = frame_for(dataset, ref, field)
        used_dataset, used_field = dataset, field
        if spec.get("fallback_dataset"):
            fallback_dataset = str(spec["fallback_dataset"])
            fallback_ref = str(spec.get("fallback_ref") or "")
            fallback_field = str(spec.get("fallback_field") or field)
            fallback = daily_to_complete_monthly(
                frame_for(fallback_dataset, fallback_ref, fallback_field)
            )
            if not fallback.empty and (
                frame.empty
                or fallback["date"].dt.to_period("M").nunique()
                > frame["date"].dt.to_period("M").nunique()
            ):
                used_dataset, used_field = fallback_dataset, fallback_field
                frame = fallback
        metrics = _input_metrics(frame, current)
        max_age = spec.get("max_age_days")
        transform = str(spec.get("transform") or "")
        required_months = min_months + (12 if transform == "yoy12" else 0)
        if key == "pb_median" and (metrics["rows"] == 0 or metrics["latest_value"] is None):
            record(
                "warning", "missing_indicator", key, used_dataset, ref, used_field, None,
                "pb_median 缺失：赔率分按 6 项权重保守计算（缺失项不插补、不按可得权重归一化）",
            )
            continue
        if metrics["rows"] == 0 or metrics["latest_value"] is None:
            record(
                "warning", "missing_indicator", key, used_dataset, ref, used_field, None,
                f"{key} 缺失：无可用观测（赔率分按 6 项权重保守计算）",
            )
            continue
        if key == "fund_issuance" and metrics["is_current_period"]:
            record(
                "warning", "partial_month", key, used_dataset, ref, used_field,
                metrics["latest_raw_date"],
                f"fund_issuance 最新月 {pd.Timestamp(metrics['latest_raw_date']).date()} "
                f"为未完成月/未来日期（今天 {today_str}），应排除在正式序列外",
            )
        if metrics["age_days"] is not None and max_age is not None and metrics["age_days"] > int(max_age):
            record(
                "warning", "stale_indicator", key, used_dataset, ref, used_field,
                metrics["latest_available"],
                f"{key} 最新可用日 {pd.Timestamp(metrics['latest_available']).date()} "
                f"已 {metrics['age_days']} 天未更新（阈值 {int(max_age)} 天）",
            )
            continue
        history_ok = metrics["months"] >= required_months
        short_fund = key == "fund_issuance" and metrics["months"] < 60
        if not history_ok or short_fund:
            need = required_months
            note = "（接口仅保留近三年，历史较短）" if key == "fund_issuance" else ""
            record(
                "warning", "insufficient_history", key, used_dataset, ref, used_field,
                metrics["latest_available"],
                f"{key} 历史不足：仅 {metrics['months']} 个月（建议/需要至少 {max(need, 60 if short_fund else need)} 个月）{note}",
            )
            if history_ok:
                odds_usable += 1
            continue
        odds_usable += 1
    if specs and odds_usable == 0:
        record(
            "error", "odds_unavailable", "odds", "lg_valuation", "", "", None,
            "赔率六项指标均不可用（缺失/超龄/历史不足），无法计算赔率分",
        )

    # 2) ERP：沪深300 PE 与 10Y 国债
    erp_cfg = policy.get("erp") or {}
    erp_min_months = int(erp_cfg.get("min_months", 36))
    pe_max_age = int(erp_cfg.get("pe_max_age_days", 60))
    y10_max_age = int(erp_cfg.get("y10_max_age_days", 15))
    pe_dataset = str(erp_cfg.get("pe_dataset") or "cs_index_long")
    pe_ref = str(erp_cfg.get("pe_ref") or "000300")
    pe_field = str(erp_cfg.get("pe_field") or "pe")
    pe_frame = frame_for(pe_dataset, pe_ref, pe_field)
    pe_metrics = _input_metrics(pe_frame, current)
    pe_ok = bool(
        pe_metrics["rows"] > 0
        and pe_metrics["latest_value"] is not None
        and pe_metrics["latest_value"] > 0
        and (pe_metrics["age_days"] is None or pe_metrics["age_days"] <= pe_max_age)
    )
    pe_history_ok = pe_metrics["months"] >= erp_min_months
    if not pe_ok:
        reason = (
            f"已 {pe_metrics['age_days']} 天未更新（阈值 {pe_max_age} 天）"
            if pe_metrics["rows"] > 0 and pe_metrics["age_days"] is not None and pe_metrics["age_days"] > pe_max_age
            else "无有效正值"
        )
        fallback_ok = False
        fb_frame = pd.DataFrame()
        if erp_cfg.get("pe_fallback_dataset"):
            fb_dataset = str(erp_cfg["pe_fallback_dataset"])
            fb_ref = str(erp_cfg.get("pe_fallback_ref") or pe_ref)
            fb_field = str(erp_cfg.get("pe_fallback_field") or "static_pe")
            fb_frame = frame_for(fb_dataset, fb_ref, fb_field)
            fb_metrics = _input_metrics(fb_frame, current)
            fallback_ok = bool(
                fb_metrics["rows"] > 0
                and fb_metrics["latest_value"] is not None
                and fb_metrics["latest_value"] > 0
                and (fb_metrics["age_days"] is None or fb_metrics["age_days"] <= pe_max_age)
                and fb_metrics["months"] >= erp_min_months
            )
            if fallback_ok:
                pe_metrics = fb_metrics
                pe_history_ok = True
                record(
                    "warning", "erp_pe_fallback", "erp.pe", fb_dataset, fb_ref, fb_field,
                    fb_metrics["latest_available"],
                    f"沪深300 主 PE 不可用（{reason}），暂由乐咕静态 PE 兜底",
                )
        if not pe_ok and not fallback_ok:
            record(
                "error", "erp_pe_unavailable", "erp.pe", pe_dataset, pe_ref, pe_field,
                pe_metrics["latest_available"],
                f"ERP 的沪深300 PE 不可用：{reason}",
            )
    if pe_metrics["rows"] > 0 and not pe_history_ok:
        record(
            "error", "erp_history_insufficient", "erp.pe", pe_dataset, pe_ref, pe_field,
            pe_metrics["latest_available"],
            f"ERP 的 PE 历史不足：仅 {pe_metrics['months']} 个月（至少 {erp_min_months} 个月）",
        )

    y10_dataset = str(erp_cfg.get("y10_dataset") or "treasury_long")
    y10_ref = str(erp_cfg.get("y10_ref") or "")
    y10_field = str(erp_cfg.get("y10_field") or "cn10y")
    y10_metrics = _input_metrics(frame_for(y10_dataset, y10_ref, y10_field), current)
    if y10_metrics["rows"] == 0 or y10_metrics["latest_value"] is None:
        record(
            "error", "erp_y10_unavailable", "erp.y10", y10_dataset, y10_ref, y10_field,
            None, f"ERP 的 10Y 国债缺失（{y10_dataset}/{y10_field}）",
        )
    elif y10_metrics["age_days"] is not None and y10_metrics["age_days"] > y10_max_age:
        record(
            "error", "erp_y10_stale", "erp.y10", y10_dataset, y10_ref, y10_field,
            y10_metrics["latest_available"],
            f"ERP 的 10Y 国债已 {y10_metrics['age_days']} 天未更新（阈值 {y10_max_age} 天）",
        )
    elif y10_metrics["months"] < erp_min_months:
        record(
            "error", "erp_history_insufficient", "erp.y10", y10_dataset, y10_ref, y10_field,
            y10_metrics["latest_available"],
            f"ERP 的 10Y 国债历史不足：仅 {y10_metrics['months']} 个月（至少 {erp_min_months} 个月）",
        )

    # 3) 趋势 / 4) 风险状态：同一核心指数收盘价来源
    def index_metrics(cfg: dict[str, Any]) -> tuple[str, str, str, dict[str, Any]]:
        source = str(cfg.get("source") or "cs_index_long")
        field = str(cfg.get("field") or "close")
        primary_ref = str(cfg.get("ref") or "000985")
        frame = frame_for(source, primary_ref, field)
        metrics = _input_metrics(frame, current)
        if metrics["rows"] == 0 and cfg.get("fallback_ref"):
            fallback_ref = str(cfg["fallback_ref"])
            frame = frame_for(source, fallback_ref, field)
            metrics = _input_metrics(frame, current)
            return source, fallback_ref, field, metrics
        return source, primary_ref, field, metrics

    trend_cfg = policy.get("trend") or {}
    trend_source, trend_ref, trend_field, trend_metrics = index_metrics(trend_cfg)
    trend_max_age = int(trend_cfg.get("max_age_days", 10))
    windows = []
    for comp in trend_cfg.get("components") or []:
        for key in ("window", "slow", "fast"):
            if comp.get(key):
                windows.append(int(comp[key]))
    trend_need = max(windows) if windows else 200
    if trend_metrics["rows"] == 0:
        record(
            "error", "trend_unavailable", "trend", trend_source, trend_ref, trend_field,
            None, f"趋势输入缺失：{trend_source}/{trend_ref} 无收盘价",
        )
    elif trend_metrics["age_days"] is not None and trend_metrics["age_days"] > trend_max_age:
        record(
            "error", "trend_stale", "trend", trend_source, trend_ref, trend_field,
            trend_metrics["latest_available"],
            f"趋势输入已 {trend_metrics['age_days']} 天未更新（阈值 {trend_max_age} 天）",
        )
    elif trend_metrics["rows"] < trend_need:
        record(
            "error", "trend_history_insufficient", "trend", trend_source, trend_ref, trend_field,
            trend_metrics["latest_available"],
            f"趋势输入历史不足：{trend_metrics['rows']} 个交易日（至少 {trend_need} 个）",
        )

    risk_cfg = policy.get("risk_state") or {}
    risk_source, risk_ref, risk_field, risk_metrics = index_metrics(risk_cfg)
    risk_max_age = int(risk_cfg.get("max_age_days", 10))
    dd_min = int(risk_cfg.get("drawdown_min_periods", 60))
    vol_min = int(risk_cfg.get("vol_min_periods", 252))
    if risk_metrics["rows"] == 0:
        record(
            "error", "risk_state_unavailable", "risk_state", risk_source, risk_ref, risk_field,
            None, f"风险状态输入缺失：{risk_source}/{risk_ref} 无收盘价",
        )
    elif risk_metrics["age_days"] is not None and risk_metrics["age_days"] > risk_max_age:
        record(
            "error", "risk_state_stale", "risk_state", risk_source, risk_ref, risk_field,
            risk_metrics["latest_available"],
            f"风险状态输入已 {risk_metrics['age_days']} 天未更新（阈值 {risk_max_age} 天）",
        )
    elif risk_metrics["rows"] < dd_min:
        record(
            "error", "risk_state_history_insufficient", "risk_state", risk_source, risk_ref, risk_field,
            risk_metrics["latest_available"],
            f"风险状态回撤历史不足：{risk_metrics['rows']} 个交易日（至少 {dd_min} 个）",
        )
    elif risk_metrics["rows"] < vol_min:
        record(
            "warning", "risk_state_history_partial", "risk_state", risk_source, risk_ref, risk_field,
            risk_metrics["latest_available"],
            f"风险状态波动率历史不足：{risk_metrics['rows']} 个交易日（至少 {vol_min} 个），当前仅回撤分可用",
        )

    # 5) gold：决策门禁只看 decision policy 的 gold_commodity（config 黄金桶由 analysis 门禁负责）
    from compass.domain.decision.allocation import (
        gold_commodity_target_weight as policy_gold_weight,
    )

    gold_weight = policy_gold_weight(policy)
    gold_metrics = _input_metrics(frame_for("gold", "", "close"), current)
    if gold_metrics["rows"] == 0:
        if gold_weight > 0:
            record(
                "error", "gold_missing", "gold", "gold", "", "close", None,
                "gold 缺失，禁止回测/建议：决策 policy gold_commodity 目标权重 > 0"
                "（不允许用其他品种冒充上金所；commodity 豆粕为独立桶）",
            )
        else:
            record(
                "warning", "gold_missing_weight_zero", "gold", "gold", "", "close", None,
                "gold 缺失，但决策 policy gold_commodity 目标权重为 0：不阻断决策"
                "（commodity 豆粕为独立桶；config 黄金桶由 analysis 门禁单独检查）",
            )
    elif gold_metrics["age_days"] is not None and gold_metrics["age_days"] > 45:
        severity = "error" if gold_weight > 0 else "warning"
        record(
            severity, "gold_stale", "gold", "gold", "", "close", gold_metrics["latest_available"],
            f"gold 已 {gold_metrics['age_days']} 天未更新（阈值 45 天，policy gold_commodity 权重 {gold_weight:g}）",
        )

    # 6) 价格/净值：核心 ETF 报价或历史价格数据集
    prices_cfg = policy.get("prices") or {}
    price_max_age = int(prices_cfg.get("max_age_days", 5))
    history_datasets = [str(item) for item in prices_cfg.get("history_datasets") or []]
    core_codes = {
        str(etf.get("code") or "")
        for bucket_id in ("a_share_broad", "overseas_broad", "gold_commodity")
        for etf in ((policy.get("core") or {}).get(bucket_id) or {}).get("etfs") or []
        if etf.get("enabled", True) and etf.get("code")
    }
    fresh_codes: set[str] = set()
    quote_count = 0
    try:
        quotes = store.portfolio.quotes()
    except Exception:  # noqa: BLE001
        quotes = {}
    for key, quote in quotes.items():
        if quote.price is None or quote.price <= 0:
            continue
        quote_day = _parse_date(quote.updated_at)
        if quote_day is None:
            continue
        quote_date = quote_day.date()
        if quote_date > current.date():
            continue
        age = (current.date() - quote_date).days
        if age <= price_max_age:
            code = str(quote.code or key)
            fresh_codes.add(code)
            quote_count += 1
    coverage = coverage_all if coverage_all is not None else store.market.coverage_map()
    for dataset in history_datasets:
        for ref, row in (coverage.get(dataset) or {}).items():
            if not row.get("last_date"):
                continue
            last = _parse_date(row["last_date"])
            if last is None or last.date() > current.date():
                continue
            if (current.date() - last.date()).days <= price_max_age:
                match = re.search(r"(\d{6})", str(ref))
                if match:
                    fresh_codes.add(match.group(1))
    missing_prices = sorted(code for code in core_codes if code not in fresh_codes)
    try:
        has_transactions = bool(store.portfolio.transactions())
    except Exception:  # noqa: BLE001
        has_transactions = False
    if not fresh_codes and quote_count == 0:
        record(
            "warning", "prices_missing", "prices", "quotes", "", "", None,
            f"价格/净值缺失：quotes 与 {history_datasets or ['history']} 均无近 {price_max_age} 天数据",
        )
    elif missing_prices:
        severity = "error" if has_transactions else "warning"
        record(
            severity, "price_missing_codes", "prices", "quotes", "", "", None,
            f"核心 ETF 缺少近 {price_max_age} 天价格/净值：{', '.join(missing_prices)}",
        )

    return {
        "decision_ready": not blockers,
        "blockers": blockers,
        "warnings": warnings,
    }


def assess_data_quality(
    store: Store,
    config: Config | dict | None = None,
    *,
    now: datetime | None = None,
    policy: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """按数据集和标的给出可定位问题；now 可用于固定时钟测试。

    返回两套 READY 语义（不可混用）：

    - ``analysis_ready``：旧 analysis 门禁口径（critical 数据集无 error），
      ``run_update`` 以它决定是否重算分析产物。
    - ``decision_ready``：新决策输入门禁口径，按决策层实际输入（赔率 6 项、
      ERP 的 PE/10Y、趋势、风险状态、价格/净值、gold 权重）判定；缺失/超龄/
      历史不足分别列为 ``blockers``/``warnings``。它不阻断 analysis 重算，
      前端/调用方若展示决策建议应以它为准。
    """
    current = now or datetime.now()
    cfg = config.raw if isinstance(config, Config) else (config or {})
    policy_obj = _decision_policy(policy)
    core_refs = {
        str(m.get("ref", "")).split(":", 1)[1]
        for b in cfg.get("buckets", []) for m in b.get("members", [])
        if m.get("active", True) and str(m.get("ref", "")).startswith("cs:")
    }
    active_sw = {
        str(m.get("ref", "")).split(":", 1)[1]
        for b in cfg.get("buckets", []) for m in b.get("members", [])
        if m.get("active", True) and str(m.get("ref", "")).startswith("sw:")
    }
    nt_codes = {
        str(etf.get("code", ""))
        for etf in ((cfg.get("flows") or {}).get("national_team") or {}).get("etfs") or []
        if etf.get("code")
    }
    datasets = store.market.list_datasets()
    latest_logs = store.market.latest_fetch_status()
    # 全库一次读取覆盖与最新值：逐数据集/逐标的查询会在每次首屏产生数百次
    # 全表扫描，而 series_meta 已维护每个系列的最后日期，可直接按主键点查。
    coverage_all = store.market.coverage_map()
    latest_all = store.market.latest_field_map()
    items: list[dict[str, Any]] = []
    issue_rows: list[dict[str, Any]] = []

    for info in datasets:
        definition = dataset_definition(info.key)
        last = _parse_date(info.last_date)
        age = (current - last).days if last else None
        max_age = definition["max_age"]
        issues: list[dict[str, Any]] = []
        if info.rows == 0:
            code = "empty"
            issues.append({"code": code, "severity": "error" if definition["critical"] else "warning", "message": "没有观测数据", "ref": "", "last_date": None})
        elif age is not None and max_age is not None and age > max_age:
            code = "stale"
            severity = "error" if definition["critical"] else "warning"
            issue = {"code": code, "severity": severity, "message": f"最后日期 {info.last_date}，已 {age} 天未更新（阈值 {max_age} 天）", "ref": "", "last_date": info.last_date}
            issues.append(issue)
        if last is not None and last.date() > current.date():
            # 未来日期会让 age_days 变成负数并掩盖陈旧；单列告警/错误。
            severity = "error" if definition["critical"] else "warning"
            issues.append({
                "code": "future_date",
                "severity": severity,
                "ref": "",
                "last_date": info.last_date,
                "message": (
                    f"最后日期 {info.last_date} 晚于今天 {current.date()}，"
                    "疑似未来日期或未完成月被打成期末标签"
                ),
            })
        elif (
            info.key == "fund_issuance"
            and last is not None
            and last.date().year == current.date().year
            and last.date().month == current.date().month
        ):
            issues.append({
                "code": "partial_month",
                "severity": "warning",
                "ref": "",
                "last_date": info.last_date,
                "message": (
                    f"最新月 {info.last_date} 为当前未完成月（今天 {current.date()}），"
                    "应显式标 is_partial 并排除在正式序列外"
                ),
            })

        log = latest_logs.get(info.key)
        if log and log.get("status") == "failed":
            issue = {
                "code": "latest_fetch_failed", "severity": "warning", "ref": log.get("ref", ""),
                "last_date": info.last_date, "message": f"最近抓取失败：{log.get('message') or '未知错误'}（{log.get('at')}）",
            }
            issues.append(issue)

        # 对当前决策必需的指数/行业逐标的检查，避免全局最大日期掩盖单标的停滞。
        required_refs: set[str] = set()
        if info.key in ("cs_index", "cs_dividend"):
            required_refs = core_refs
        elif info.key == "sw_monthly":
            # 质量检查覆盖库内全部申万行业，而不只配置启用的子集；缺失行业由
            # _sw_monthly_audit 单独列出（兼容只有非行业合成 ref 的测试夹具）。
            present_industries = {
                str(ref) for ref in (coverage_all.get(info.key) or {}) if re.fullmatch(r"\d{6}", str(ref))
            }
            required_refs = set(active_sw) | present_industries
        elif info.key in ("nt_shares", "nt_prices") and nt_codes:
            # 配置池里的 ETF 完全无数据时不能被“全池最大日期”掩盖。
            required_refs = nt_codes
        if required_refs:
            coverage = coverage_all.get(info.key, {})
            for ref in sorted(required_refs):
                row = coverage.get(ref)
                if not row or not row.get("last_date"):
                    issue = {"code": "missing_required_ref", "severity": "error" if definition["critical"] else "warning", "ref": ref, "last_date": None, "message": f"必需标的 {ref} 完全没有数据"}
                    issues.append(issue)
                    continue
                ref_last = _parse_date(row["last_date"])
                ref_age = (current - ref_last).days if ref_last else None
                if ref_age is not None and max_age is not None and ref_age > max_age:
                    issue = {"code": "stale_ref", "severity": "error" if definition["critical"] else "warning", "ref": ref, "last_date": row["last_date"], "message": f"标的 {ref} 最后日期 {row['last_date']}，已 {ref_age} 天未更新"}
                    issues.append(issue)

        # 日期新鲜不等于字段完整：逐字段检查最新观测，避免只有 close 时
        # 仍把缺少 PE、利率或股息率的数据判为可决策。
        required_fields = [str(f) for f in definition.get("fields", [])]
        if required_fields and info.rows:
            refs_to_check: list[str] = [""]
            if info.key in {"cs_index", "cs_dividend", "legulegu_pe"}:
                refs_to_check = sorted(required_refs if info.key != "legulegu_pe" else {"000300"})
            elif info.key == "sw_monthly":
                refs_to_check = sorted(required_refs)
            if refs_to_check == [""] and info.refs > 0:
                refs_to_check = sorted(coverage_all.get(info.key, {}))
            for check_ref in refs_to_check:
                latest_values = latest_all.get(info.key, {}).get(check_ref, {})
                for field in required_fields:
                    if field == "dy" and info.key == "cs_dividend":
                        field = "dy1"
                    value = latest_values.get(field)
                    severity = "error" if definition["critical"] else "warning"
                    issue = None
                    if value is None or value[1] is None:
                        issue = {
                            "code": "missing_required_field", "severity": severity,
                            "ref": check_ref, "field": field, "last_date": info.last_date,
                            "message": f"{check_ref or '合计'} 的 {field} 缺少最新有效值",
                        }
                    else:
                        field_date = _parse_date(value[0])
                        field_age = (current - field_date).days if field_date else None
                        if field_age is not None and max_age is not None and field_age > max_age:
                            issue = {
                                "code": "stale_field", "severity": severity,
                                "ref": check_ref, "field": field, "last_date": value[0],
                                "message": f"{check_ref or '合计'} 的 {field} 最后有效日期 {value[0]}，已 {field_age} 天未更新",
                            }
                        numeric = float(value[1])
                        invalid = (field in {"pe", "pb", "static_pe"} and numeric <= 0) or (field in {"close", "shares", "cn10y"} and numeric < 0)
                        if invalid:
                            issue = {
                                "code": "invalid_field_value", "severity": severity,
                                "ref": check_ref, "field": field, "last_date": value[0],
                                "message": f"{check_ref or '合计'} 的 {field}={numeric} 不在允许范围",
                            }
                    if issue:
                        issues.append(issue)

        pe_coverage: list[dict[str, Any]] | None = None
        if info.key == "sw_monthly" and info.rows:
            issues.extend(_sw_monthly_audit(store))
        if info.key in ("cs_index", "cs_index_long") and info.rows:
            pe_long = store.market.load_series(info.key, fields=["pe"])
            pe_coverage = _cs_pe_coverage(store, info.key, pe_long=pe_long)
            issues.extend(
                _cs_index_audit(
                    store, info.key, pe_long=pe_long, pe_coverage=pe_coverage
                )
            )

        for issue in issues:
            issue_rows.append({"dataset": info.key, **issue})
        errors = [i for i in issues if i["severity"] == "error"]
        warnings = [i for i in issues if i["severity"] == "warning"]
        status = "error" if errors else ("warning" if warnings else "ok")
        item_payload = {
            **info.__dict__,
            "title": info.title if info.title != info.key else definition["title"],
            "category": definition.get("category", "其他"),
            "provider": info.provider or definition["provider"],
            "frequency": info.frequency or definition["frequency"],
            "unit": definition["unit"],
            "critical": definition["critical"],
            "status": status,
            "freshness_status": _freshness_status(info.rows, issues, age, max_age),
            "affects_decision_ready": bool(errors),
            "in_database": True,
            "age_days": age,
            "max_age_days": max_age,
            "field_coverage": _field_coverage(info.key, definition, latest_all),
            "issues": issues,
            "last_fetch": log,
        }
        if info.key in ("cs_index", "cs_index_long"):
            item_payload["pe_coverage"] = (
                pe_coverage if pe_coverage is not None else _cs_pe_coverage(store, info.key)
            )
        items.append(item_payload)

    # nt_holders 是独立表，不在 observations 目录中；不单独检查会让一个
    # 343 天未更新的定期报告数据集伪装成“0 问题”。空表与抓取失败也必须可见。
    holder_summary = store.market.nt_holders_summary()
    definition = DATASETS["nt_holders"]
    last = _parse_date(holder_summary["last_period"])
    age = (current - last).days if last else None
    issues = []
    if holder_summary["rows"] == 0:
        issues.append({"code": "empty", "severity": "warning", "ref": "", "last_date": None, "message": "没有定期报告持仓数据"})
    elif age is not None and definition["max_age"] is not None and age > definition["max_age"]:
        issues.append({
            "code": "stale", "severity": "warning", "ref": "",
            "last_date": holder_summary["last_period"],
            "message": f"最新报告期 {holder_summary['last_period']}，已 {age} 天（阈值 {definition['max_age']} 天）",
        })
    holder_log = latest_logs.get("nt_holders")
    if holder_log and holder_log.get("status") == "failed":
        issues.append({
            "code": "latest_fetch_failed", "severity": "warning", "ref": holder_log.get("ref", ""),
            "last_date": holder_summary["last_period"],
            "message": f"最近抓取失败：{holder_log.get('message') or '未知错误'}（{holder_log.get('at')}）",
        })
    for issue in issues:
        issue_rows.append({"dataset": "nt_holders", **issue})
    items.append({
        "key": "nt_holders", "title": definition["title"], "category": definition.get("category", "其他"), "kind": "input",
        "provider": definition["provider"], "source": "", "endpoint": "",
        "frequency": definition["frequency"], "notes": "", "updated_at": None,
        "rows": holder_summary["rows"], "refs": holder_summary["refs"],
        "fields": 2, "first_date": holder_summary["first_period"],
        "last_date": holder_summary["last_period"], "unit": definition["unit"],
        "critical": definition["critical"], "status": "warning" if issues else "ok",
        "freshness_status": _freshness_status(holder_summary["rows"], issues, age, definition["max_age"]),
        "affects_decision_ready": False,
        "in_database": True,
        "age_days": age, "max_age_days": definition["max_age"],
        "field_coverage": {
            "expected": 2,
            "present": ["shares", "pct"] if holder_summary["rows"] else [],
            "missing": [] if holder_summary["rows"] else ["shares", "pct"],
            "ratio": 1.0 if holder_summary["rows"] else 0.0,
        },
        "issues": issues, "last_fetch": holder_log,
    })

    known = {item["key"] for item in items}
    # 当前资金面配置实际使用的数据集，即便从未入库也必须出现在清单里；
    # 否则首次抓取全部失败时没有任何数据集承载失败日志。
    config_datasets = {"nt_shares", "nt_prices"} if nt_codes else set()
    for key, definition in DATASETS.items():
        if key in known:
            continue
        severity = "error" if definition["critical"] else "warning"
        issues = [{
            "code": "missing_dataset", "severity": severity, "ref": "", "last_date": None,
            "message": f"{'核心' if definition['critical'] else '可选'}数据集 {key} 尚未入库（0 行）",
        }]
        log = latest_logs.get(key)
        if log and log.get("status") == "failed":
            issues.append({
                "code": "latest_fetch_failed", "severity": "warning", "ref": log.get("ref", ""),
                "last_date": None, "message": f"最近抓取失败：{log.get('message') or '未知错误'}（{log.get('at')}）",
            })
        # 未入库的可选数据集也出现在目录中（明确标出缺失），但只有阻断级或
        # 当前资金面配置实际使用的数据集才进入全局问题清单，避免警告被淹没。
        if definition["critical"] or key in config_datasets:
            for issue in issues:
                issue_rows.append({"dataset": key, **issue})
        items.append({
            "key": key, "title": definition["title"], "category": definition.get("category", "其他"),
            "kind": "input", "provider": definition["provider"],
            "source": "", "endpoint": "", "frequency": definition["frequency"], "notes": "", "updated_at": None,
            "rows": 0, "refs": 0, "fields": 0, "first_date": None, "last_date": None,
            "unit": definition["unit"], "critical": definition["critical"],
            "status": "error" if severity == "error" else "warning",
            "freshness_status": "empty",
            "affects_decision_ready": bool(definition["critical"]),
            "in_database": False,
            "age_days": None,
            "max_age_days": definition["max_age"],
            "field_coverage": _field_coverage(key, definition, latest_all),
            "issues": issues,
            "last_fetch": log,
        })

    # 按类别稳定排序，方便 Web 数据集目录分组展示。
    category_rank = {name: idx for idx, name in enumerate(CATEGORY_ORDER)}
    items.sort(key=lambda d: (category_rank.get(str(d.get("category") or "其他"), len(CATEGORY_ORDER)), str(d.get("key"))))

    # config 黄金桶只服务旧 analysis/回测门禁：base > 0 且 gold 缺失必须阻断 analysis。
    from compass.engine.panels import config_gold_target_weight

    config_gold_weight = config_gold_target_weight(cfg)
    if config_gold_weight > 0:
        gold_item = next((it for it in items if it.get("key") == "gold"), None)
        gold_present = bool(
            gold_item is not None
            and gold_item.get("in_database")
            and int(gold_item.get("rows") or 0) > 0
        )
        if not gold_present:
            config_issue = {
                "dataset": "gold",
                "code": "gold_missing_config",
                "severity": "error",
                "ref": "",
                "last_date": None,
                "message": (
                    f"config 黄金桶目标权重为 {config_gold_weight:g} > 0，但 gold 数据缺失"
                    "（旧 analysis/回测门禁禁止运行；commodity 豆粕为独立桶）"
                ),
            }
            issue_rows.append(config_issue)
            if gold_item is not None:
                item_issue = {k: v for k, v in config_issue.items() if k != "dataset"}
                gold_item.setdefault("issues", []).append(item_issue)
                gold_item["status"] = "error"

    dataset_issues = [
        {**issue, "consumer": issue.get("consumer", "dataset")} for issue in issue_rows
    ]
    dataset_blocking = [i for i in dataset_issues if i["severity"] == "error"]
    # analysis_ready 只用非 decision issues 计算，run_update 不受决策门禁影响。
    analysis_ready = not dataset_blocking
    decision = _assess_decision_inputs(store, cfg, policy_obj, current, coverage_all=coverage_all)
    blockers = [{**item, "consumer": "decision"} for item in decision["blockers"]]
    warnings = [{**item, "consumer": "decision"} for item in decision["warnings"]]
    decision_issues = blockers + warnings
    # 同一底层问题（如 pb_median 缺失）dataset/decision 都可能报一次：
    # 顶层 issues 去重，优先保留 decision 条目并把 dataset 说明合并进 message。
    def _decision_match(issue: dict[str, Any]) -> dict[str, Any] | None:
        ds = str(issue.get("dataset") or "")
        code = str(issue.get("code") or "")
        field = str(issue.get("field") or "")
        ref = str(issue.get("ref") or "")
        for dec in decision_issues:
            if str(dec.get("dataset") or "") != ds:
                continue
            if str(dec.get("ref") or "") != ref:
                continue
            dec_code = str(dec.get("code") or "")
            dec_field = str(dec.get("field") or "")
            if code == dec_code:
                return dec
            if field and field == dec_field:
                return dec
            if (
                code in ("stale", "stale_ref", "stale_field")
                and (dec_code in ("stale", "stale_indicator") or dec_code.endswith("_stale"))
                and not (field and dec_field and field != dec_field)
            ):
                return dec
            if code == "future_date" and dec_code == "partial_month":
                return dec
            if code == "missing_dataset" and dec_code in ("gold_missing", "gold_missing_weight_zero"):
                return dec
        return None

    kept_dataset_issues: list[dict[str, Any]] = []
    for issue in dataset_issues:
        matched = _decision_match(issue)
        if matched is None:
            kept_dataset_issues.append(issue)
            continue
        extra = str(issue.get("message") or "")
        if extra and extra not in str(matched.get("message") or ""):
            matched["message"] = f"{matched.get('message')}；{extra}"
    # 兼容旧前端：决策阻断/警告同样进入顶层 issues 与 blocking_issue_count（去重后）。
    all_issues = kept_dataset_issues + decision_issues
    blocking = [i for i in all_issues if i["severity"] == "error"]
    blocker_datasets = {str(i.get("dataset") or "") for i in blockers}
    for item in items:
        item["affects_decision_ready"] = bool(item.get("key") in blocker_datasets)
    # status 保持旧 analysis 语义，避免旧消费者把 decision blocker 当成 analysis 失败；
    # 决策门禁状态显式看 decision_status/decision_ready。
    analysis_status = (
        "error" if dataset_blocking else ("warning" if dataset_issues else "ok")
    )
    return {
        "checked_at": current.isoformat(timespec="seconds"),
        "analysis_ready": analysis_ready,
        "decision_ready": decision["decision_ready"],
        "blockers": blockers,
        "warnings": warnings,
        "decision_issues": decision_issues,
        "readiness_note": {
            "analysis_ready": "旧 analysis 门禁（非 decision 数据集无 error），run_update 用它阻断分析",
            "decision_ready": "新决策输入门禁（赔率/ERP/趋势/风险状态/价格净值/gold），不阻断 analysis 重算",
            "status": "status 保持旧 analysis 语义；decision 门禁请读 decision_status/decision_ready",
            "consumer": "issue.consumer=dataset/decision 用于区分两套门禁；顶层 issues 已按底层问题去重",
        },
        "status": analysis_status,
        "analysis_status": analysis_status,
        "decision_status": (
            "error" if blockers else ("warning" if warnings else "ok")
        ),
        "blocking_issue_count": len(blocking),
        "decision_blocker_count": len(blockers),
        "decision_warning_count": len(warnings),
        "issue_count": len(all_issues),
        "issues": all_issues,
        "datasets": items,
        "definitions": DATASETS,
    }


def data_snapshot(store: Store, keys: list[str] | None = None) -> dict[str, Any]:
    """写入 artifact 的轻量数据血缘。"""
    result = {}
    for info in store.market.list_datasets():
        if keys and info.key not in keys:
            continue
        result[info.key] = {
            "last_date": info.last_date,
            "rows": info.rows,
            "updated_at": info.updated_at,
        }
    return result
