"""数据集目录、新鲜度、覆盖和抓取健康度。"""
from __future__ import annotations

from datetime import datetime
from typing import Any

from compass.config import Config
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
    "gold": {"title": "黄金长历史", "category": "赔率与另类资产", "provider": "历史归档", "frequency": "daily", "unit": "元/克或约定口径", "max_age": 45, "critical": False, "fields": ["close"]},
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
    try:
        return datetime.strptime(str(value)[:10], "%Y-%m-%d")
    except (TypeError, ValueError):
        return None


def assess_data_quality(store: Store, config: Config | dict | None = None, *, now: datetime | None = None) -> dict[str, Any]:
    """按数据集和标的给出可定位问题；now 可用于固定时钟测试。"""
    current = now or datetime.now()
    cfg = config.raw if isinstance(config, Config) else (config or {})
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
            required_refs = active_sw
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
                refs_to_check = sorted(active_sw)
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

        for issue in issues:
            issue_rows.append({"dataset": info.key, **issue})
        errors = [i for i in issues if i["severity"] == "error"]
        warnings = [i for i in issues if i["severity"] == "warning"]
        status = "error" if errors else ("warning" if warnings else "ok")
        items.append({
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
        })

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

    blocking = [i for i in issue_rows if i["severity"] == "error"]
    return {
        "checked_at": current.isoformat(timespec="seconds"),
        "decision_ready": not blocking,
        "status": "error" if blocking else ("warning" if issue_rows else "ok"),
        "blocking_issue_count": len(blocking),
        "issue_count": len(issue_rows),
        "issues": issue_rows,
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
