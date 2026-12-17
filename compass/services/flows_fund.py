"""主动权益基金的仓位与行业配置视图：从 flows.py 拆出，保持接口不变。"""
from __future__ import annotations

from datetime import date
from typing import Any

import pandas as pd

from compass.config import Config
from compass.domain.pit import fund_report_available_date
from compass.services.frame_cache import cached_frame
from compass.storage.repositories import Store

# 主动权益基金类型 -> 展示名。配置只看东财类型，随前端展示才需要中文短标签。
FUND_TYPE_LABELS = {
    "混合型-偏股": "偏股混合",
    "混合型-灵活": "灵活配置",
    "股票型": "普通股票",
}
FUND_POSITION_RANGE_PERIODS = {"1y": 4, "3y": 12, "5y": 20, "all": None}

# 申万一级行业（2021 版）代码到名称；固定枚举，避免依赖接口返回而出现空白列。
SW_INDUSTRY_NAMES = {
    "801010": "农林牧渔", "801030": "基础化工", "801040": "钢铁", "801050": "有色金属",
    "801080": "电子", "801110": "家用电器", "801120": "食品饮料", "801130": "纺织服饰",
    "801140": "轻工制造", "801150": "医药生物", "801160": "公用事业", "801170": "交通运输",
    "801180": "房地产", "801200": "商贸零售", "801210": "社会服务", "801230": "综合",
    "801710": "建筑材料", "801720": "建筑装饰", "801730": "电力设备", "801740": "国防军工",
    "801750": "计算机", "801760": "传媒", "801770": "通信", "801780": "银行",
    "801790": "非银金融", "801880": "汽车", "801890": "机械设备", "801950": "煤炭",
    "801960": "石油石化", "801970": "环保", "801980": "美容护理", "HK": "港股",
    "UNMAPPED": "未映射",
}
FUND_INDUSTRY_NOTE = (
    "半年报/年报披露全部持仓，季报只披露前十大重仓股——两种口径分开计算，不能相互替代："
    "全量口径约占净值 100%，前十大口径只覆盖 50-65% 且系统性偏向重仓的成长行业。"
    "行业占比 = Σ(基金该行业占净值比 × 基金净资产) / Σ有持仓数据基金的净资产；"
    "行业金额按同期净资产推导。申万一级分类不含港股细分，港股单列为“港股”。"
    "2024 年及以前为长历史滚动样本（每期按当期净资产取头部 1000 只），只为把趋势拉长到"
    "一轮以上牛熊；每期份额随规模排名变化，覆盖规模见各期覆盖率，金额不宜跨期直接相减。"
    "报告期不等于可用日：年报最迟次年 3/31、半年报 8/31、季报季度结束后 15 个工作日内披露，"
    "截止前只有部分基金上报，因此“最新一期”与历史分位只用已到披露截止日的期数。"
)
FUND_POSITION_NOTE = (
    "季报口径：股票占净比 = 股票市值 / 基金净资产，按各基金净资产加权得到行业整体仓位；"
    "同一基金 A/C 等份额只计一次，净资产为基金合并口径；不含指数型/ETF 联接（持有 ETF 计入基金投资会失真）、"
    "债券型、QDII、FOF。季报披露滞后约 1 个月，最新一期不代表当前实时仓位；"
    "可投港股的基金其股票占净比包含港股，不等于纯 A 股仓位；净资产加权会偏向头部大基金。"
)


def _available_on(period: Any) -> pd.Timestamp:
    """报告期 -> 数据完整可用日（法定披露截止日）。"""
    return fund_report_available_date(period)


def _disclosed_periods(frame: pd.DataFrame, as_of: pd.Timestamp) -> list[Any]:
    """已到披露截止日的报告期：只有这些期数可以当作“完整样本”进入结论。"""
    return [p for p in sorted(frame["date"].unique()) if _available_on(p) <= as_of]


def _pending_periods(frame: pd.DataFrame, as_of: pd.Timestamp) -> list[dict[str, Any]]:
    """尚未到披露截止日的报告期：只报告进度，不参与最新一期、环比与历史分位。

    披露截止前入库的样本只包含“早披露”的基金，规模与风格都不随机，
    拿它算行业占比等于把少数机构的偏好当成全行业结论。
    """
    rows: list[dict[str, Any]] = []
    for period in sorted(frame["date"].unique()):
        available = _available_on(period)
        if available <= as_of:
            continue
        rows.append(
            {
                "period": str(pd.Timestamp(period).date()),
                "available_date": str(available.date()),
                "fund_count": int(frame.loc[frame["date"] == period, "ref"].nunique()),
            }
        )
    return rows


def _fund_wide(store: Store) -> pd.DataFrame:
    """基金仓位宽表（ref/date/type/stock_pct/nav_yi/stock_value）；按库内容缓存。"""

    def build() -> pd.DataFrame:
        catalog = store.market.load_fund_catalog()
        long = store.market.load_series("fund_positions")
        if catalog.empty or long.empty:
            return pd.DataFrame()
        wide = long.pivot(index=["ref", "date"], columns="field", values="value").reset_index()
        # 字段必须固定齐全：某字段整体缺失时，下游列索引不能直接 KeyError。
        wide = wide.reindex(columns=["ref", "date", "stock_pct", "bond_pct", "cash_pct", "nav_yi"])
        wide["ref"] = wide["ref"].astype(str)
        meta = catalog.drop_duplicates("code").set_index("code")
        # 类型缺失的代码保留在宽表中（用于统计“已入库产品数”），聚合时再按配置类型过滤。
        wide["type"] = wide["ref"].map(meta["type"]).fillna("")
        # 个别基金在转型/合并后会披露非季末的临时报告期（如 2025-11-05）。这类
        # 单只样本若进入聚合，会把“只有一只基金的日期”画成行业仓位，必须剔除。
        month_day = wide["date"].dt.strftime("%m-%d")
        wide = wide[month_day.isin({"03-31", "06-30", "09-30", "12-31"})].copy()
        # 降级：仓位页被限流时，用同期半年报全量持仓的行业占比之和反推股票仓位，
        # 并用 proxy 标记来源，避免把“推算值”当成“披露值”。
        from compass.sources.fund_industry import EXTRA_SLOTS, SW_INDUSTRIES

        holdings = _holdings_wide(store, "fund_holdings_full")
        if not holdings.empty:
            cols = SW_INDUSTRIES + EXTRA_SLOTS
            proxy = holdings.reindex(columns=["ref", "date", *cols])
            proxy["proxy_stock"] = proxy[cols].sum(axis=1, min_count=1)
            wide = wide.merge(proxy[["ref", "date", "proxy_stock"]], on=["ref", "date"], how="left")
            fill = wide["stock_pct"].isna() & wide["proxy_stock"].notna()
            wide.loc[fill, "stock_pct"] = wide.loc[fill, "proxy_stock"].clip(upper=150.0)
            wide["proxy"] = fill
        else:
            wide["proxy"] = False
        wide["stock_value"] = wide["stock_pct"] / 100.0 * wide["nav_yi"]
        return wide

    return cached_frame(("fund_position_wide",), store, build)


def _fund_agg(frame: pd.DataFrame) -> dict[str, Any]:
    """净资产加权仓位；净资产缺失或非正的基金不能进分母，单列等权均值作对照。"""
    valid = frame.dropna(subset=["stock_pct"])
    # 股票占净比落在 [-20, 150] 之外说明口径异常（衍生品、错位或脏数据），
    # 直接加权会把极端值放大成“行业结论”，必须剔除并计数。
    anomaly = valid[(valid["stock_pct"] < -20) | (valid["stock_pct"] > 150)]
    if len(anomaly):
        valid = valid.drop(anomaly.index)
    weighted = valid.dropna(subset=["stock_pct", "nav_yi"])
    weighted = weighted[weighted["nav_yi"] > 0]
    nav = float(weighted["nav_yi"].sum()) if len(weighted) else 0.0
    value = float(weighted["stock_value"].sum()) if len(weighted) else 0.0
    return {
        "stock_pct": round(value / nav * 100, 2) if nav > 0 else None,
        "simple_pct": round(float(valid["stock_pct"].mean()), 2) if len(valid) else None,
        "nav_yi": round(nav, 2) if nav > 0 else None,
        "fund_count": int(len(valid)),
        "weighted_count": int(len(weighted)),
        "anomaly_count": int(len(anomaly)),
    }


def fund_position_view(
    store: Store, config: Config, *, trend_range: str = "3y", as_of: Any = None
) -> dict[str, Any]:
    """主动权益基金季度仓位：按报告期聚合净资产加权股票仓位与类型明细。

    as_of 是“判断时点”，不是报告期：只把已到法定披露截止日的季度当作完整样本，
    否则会拿只有部分基金上报的季报去和完整季度比环比、比历史分位。
    """
    today = pd.Timestamp(as_of if as_of is not None else date.today()).normalize()
    cfg = config.flows.get("fund_position") or {}
    types = [str(t) for t in (cfg.get("types") or [])]
    labels = [(t, FUND_TYPE_LABELS.get(t, t)) for t in types]
    catalog = store.market.load_fund_catalog()
    view: dict[str, Any] = {
        "as_of": None,
        "stored_periods": 0,
        "stored_funds": 0,
        "catalog_count": int(len(catalog)),
        "types": [{"type": t, "label": label} for t, label in labels],
        "latest": {},
        "trend": [],
        "trend_range": trend_range,
        "pending_periods": [],
        "note": FUND_POSITION_NOTE,
        "empty_reason": "no_data",
    }
    wide = _fund_wide(store)
    if wide.empty:
        return view
    # 已入库产品数：包含尚未抓到、或类型已不在配置中的代码，用于展示抓取进度。
    view["stored_funds"] = int(wide["ref"].nunique())
    scope = wide[wide["type"].isin(types)] if types else wide
    if scope.empty:
        return view
    periods = _disclosed_periods(scope, today)
    view["pending_periods"] = _pending_periods(scope, today)
    if not periods:
        view["empty_reason"] = "pending_disclosure"
        return view

    rows: list[dict[str, Any]] = []
    for day in periods:
        sub = scope[scope["date"] == day]
        row: dict[str, Any] = {"period": str(pd.Timestamp(day).date()), **_fund_agg(sub), "series": {}, "counts": {}}
        for t, label in labels:
            part = _fund_agg(sub[sub["type"] == t])
            row["series"][label] = part["stock_pct"]
            row["counts"][label] = part["fund_count"]
        rows.append(row)

    latest = rows[-1]
    prev = rows[-2] if len(rows) > 1 else None
    prev_sub = scope[scope["date"] == periods[-2]] if prev else None
    latest_sub = scope[scope["date"] == periods[-1]]
    by_type: list[dict[str, Any]] = []
    for t, label in labels:
        current = _fund_agg(latest_sub[latest_sub["type"] == t])
        previous = _fund_agg(prev_sub[prev_sub["type"] == t]) if prev_sub is not None else None
        delta = None
        if previous and current["stock_pct"] is not None and previous["stock_pct"] is not None:
            delta = round(current["stock_pct"] - previous["stock_pct"], 2)
        by_type.append({"type": t, "label": label, **current, "delta_pp": delta})

    history = [r["stock_pct"] for r in rows if r["stock_pct"] is not None]
    pct_rank = (
        round(sum(1 for value in history if value <= latest["stock_pct"]) / len(history) * 100, 1)
        if history and latest["stock_pct"] is not None
        else None
    )
    delta_pp = None
    if prev is not None and latest["stock_pct"] is not None and prev["stock_pct"] is not None:
        delta_pp = round(latest["stock_pct"] - prev["stock_pct"], 2)
    latest_proxy = 0
    if "proxy" in latest_sub.columns:
        latest_proxy = int(latest_sub["proxy"].fillna(False).sum())
    limit = FUND_POSITION_RANGE_PERIODS.get(str(trend_range).lower())
    views = rows[-limit:] if limit else rows
    view.update(
        {
            "as_of": latest["period"],
            "stored_periods": len(rows),
            "stored_start": rows[0]["period"],
            "latest": {
                "period": latest["period"],
                "prev_period": prev["period"] if prev else None,
                "available_date": str(_available_on(latest["period"]).date()),
                "age_days": int((today - pd.Timestamp(latest["period"])).days),
                "stock_pct": latest["stock_pct"],
                "simple_pct": latest["simple_pct"],
                "nav_yi": latest["nav_yi"],
                "fund_count": latest["fund_count"],
                "weighted_count": latest["weighted_count"],
                "delta_pp": delta_pp,
                "pct_rank": pct_rank,
                "coverage_pct": (
                    round(latest["fund_count"] / len(catalog) * 100, 1) if len(catalog) else None
                ),
                "anomaly_count": int(latest.get("anomaly_count") or 0),
                "proxy_count": latest_proxy,
                "by_type": by_type,
            },
            "trend": views,
            "empty_reason": None,
        }
    )
    return view


def _holdings_wide(store: Store, dataset: str) -> pd.DataFrame:
    """基金 × 报告期 × 行业占净值比宽表；按库内容缓存。"""

    def build() -> pd.DataFrame:
        from compass.sources.fund_industry import FIELDS as INDUSTRY_FIELDS

        catalog = store.market.load_fund_catalog()
        long = store.market.load_series(dataset)
        if long.empty:
            return pd.DataFrame()
        wide = long.pivot(index=["ref", "date"], columns="field", values="value").reset_index()
        wide = wide.reindex(columns=["ref", "date", *INDUSTRY_FIELDS])
        wide["ref"] = wide["ref"].astype(str)
        meta = catalog.drop_duplicates("code").set_index("code")
        wide["type"] = wide["ref"].map(meta["type"]).fillna("")
        return wide

    return cached_frame((f"fund_holdings_{dataset}",), store, build)


def _industry_history(store: Store) -> pd.DataFrame:
    """聚合层（行业×报告期，永久保留）：用于历史分位与长期趋势。"""

    def build() -> pd.DataFrame:
        from compass.sources.fund_industry import AGG_DATASET

        long = store.market.load_series(AGG_DATASET)
        if long.empty:
            return pd.DataFrame()
        wide = long.pivot(index=["ref", "date"], columns="field", values="value").reset_index()
        parts = wide["ref"].astype(str).str.split("|", expand=True)
        if parts.shape[1] < 2:
            # 聚合层的 ref 约定是“行业代码|口径”；格式不符说明数据来源异常，
            # 宁可返回空表，也不要把行业代码当口径去聚合。
            return pd.DataFrame()
        wide[["code", "scope"]] = parts
        return wide

    return cached_frame(("fund_industry_history",), store, build)


def _benchmark_weights(store: Store) -> tuple[str | None, dict[str, float]]:
    """最新一期申万一级行业基准权重（%），来自中证全指成分权重聚合。

    港股不在 A 股基准内，因此不会出现在这个字典里；调用方据此区分
    “无基准”和“基准为 0”，避免把港股算成无限超配。
    """
    frame = store.market.load_wide("sw_benchmark", "weight_pct")
    frame = frame.dropna(how="all") if not frame.empty else frame
    if frame.empty:
        return None, {}
    last = frame.iloc[-1]
    date = str(pd.Timestamp(frame.index[-1]).date())
    return date, {str(k): float(v) for k, v in last.items() if pd.notna(v)}


def _nav_at(nav: pd.DataFrame, period: Any) -> pd.Series:
    if nav.empty:
        return pd.Series(dtype=float)
    sub = nav[nav["date"] == period]
    return sub.set_index("ref")["nav_yi"].dropna() if not sub.empty else pd.Series(dtype=float)


def _industry_rows(
    frame: pd.DataFrame, nav: pd.Series, period: Any, types: list[str], refs: set[str] | None = None
) -> dict[str, Any]:
    """某一报告期的行业占比与金额：资产加权，缺失行业按 0 持仓处理。

    refs 给定时只统计这些基金——环比必须用两期共同样本，否则“本期 4000 只、上期 500 只”
    的差异会被误读成机构大幅加仓。
    """
    cur = frame[frame["date"] == period]
    if types:
        cur = cur[cur["type"].isin(types)]
    if refs is not None:
        cur = cur[cur["ref"].isin(refs)]
    out: dict[str, Any] = {"period": str(pd.Timestamp(period).date()), "rows": [], "nav_yi": 0.0, "fund_count": 0}
    if cur.empty:
        return out
    cur = cur.set_index("ref")
    cols = [c for c in SW_INDUSTRY_NAMES if c in cur.columns]
    raw = cur[cols]
    present = raw.notna()
    weights = raw.fillna(0.0)
    # 单只基金行业占比之和超过 110% 说明持仓行重复或错位（如把市值当占比），
    # 这类样本进入加权会凭空放大行业配置，按异常剔除并计数。
    totals = weights.sum(axis=1)
    anomaly = totals > 110
    if anomaly.any():
        present.loc[anomaly, :] = False
        weights.loc[anomaly, :] = 0.0
        cur = cur.loc[~anomaly]
    navs = nav.reindex(weights.index)
    values = (weights / 100.0).mul(navs, axis=0)
    total_nav = float(navs[present.any(axis=1)].sum())
    sums = values.sum(min_count=1)
    counts = present.sum()
    rows = []
    for code in cols:
        if pd.isna(sums.get(code)):
            continue
        pct = float(sums[code]) / total_nav * 100 if total_nav > 0 else None
        if pct is None or pct < 0.05:
            continue
        rows.append(
            {
                "code": code,
                "name": SW_INDUSTRY_NAMES[code],
                "weight_pct": round(pct, 2),
                "value_yi": round(float(sums[code]), 2),
                "fund_count": int(counts.get(code, 0)),
            }
        )
    rows.sort(key=lambda r: r["weight_pct"], reverse=True)
    # 归一占比 = 该行业占“已覆盖股票持仓”的比重。前十大口径只覆盖约一半净值，
    # 直接看占净值比会把“少记了一半”读成“机构低配”，归一后才能与全量口径比结构。
    covered = sum(float(r["weight_pct"]) for r in rows)
    for row in rows:
        row["normalized_pct"] = round(float(row["weight_pct"]) / covered * 100, 2) if covered > 0 else None
    out.update(
        {
            "rows": rows,
            "nav_yi": round(total_nav, 2),
            "fund_count": int(len(cur)),
            "anomaly_count": int(anomaly.sum()),
            # 有持仓但缺同期净资产的基金：金额与占比分母都会漏掉它，必须暴露数量。
            "missing_nav": int(navs[present.any(axis=1)].isna().sum()),
        }
    )
    return out


def _nav_lookup(store: Store) -> pd.DataFrame:
    """基金净资产（ref/date/nav_yi）：季报披露值优先，缺失期用规模变动历史补齐。

    长历史期（2014-2021）在仓位表里没有净资产，只有规模变动页提供的历史净资产；
    没有它，老期数既排不出当期头部，也无法做资产加权。
    """

    def build() -> pd.DataFrame:
        from compass.sources import fund_nav

        return fund_nav.nav_frame(store)

    return cached_frame(("fund_nav_lookup",), store, build)


def _industry_trend(
    store: Store, nav: pd.DataFrame, types: list[str], as_of: pd.Timestamp
) -> list[dict[str, Any]]:
    """跨期行业占比序列：样本期与全量期都逐期做资产加权，全量优先。

    同一期若同时存在全量口径与样本口径，取全量：样本只用于没有全量历史的期数，
    否则同一期要么被画两个点，要么样本反过来覆盖了覆盖更全的全量数据。
    未到披露截止日的期数直接跳过：加权本身就要遍历全部基金，算了也只是为了避免
    把“部分披露”画成机构结论。
    """
    from compass.sources.fund_industry import FULL_DATASET, SAMPLE_DATASET

    full = _holdings_wide(store, FULL_DATASET)
    sample = _holdings_wide(store, SAMPLE_DATASET)
    full_dates = set(full["date"].unique()) if not full.empty else set()
    # 每期全市场净资产：用来算“当期头部样本覆盖了多少规模”，否则只看只数无法
    # 判断某一期的结论是不是由少数基金撑起来的。
    market_nav = (
        {pd.Timestamp(k): float(v) for k, v in nav.groupby("date")["nav_yi"].sum().items()}
        if not nav.empty
        else {}
    )
    rows: list[dict[str, Any]] = []
    covered_dates: set[Any] = set()
    for frame, scope in ((full, "full"), (sample, "sample")):
        if frame.empty:
            continue
        for period in sorted(frame["date"].unique()):
            if scope == "sample" and period in full_dates:
                continue
            if _available_on(period) > as_of:
                continue
            agg = _industry_rows(frame, _nav_at(nav, period), period, types)
            if not agg["rows"]:
                continue
            total = market_nav.get(pd.Timestamp(period))
            agg["_ts"] = period
            agg["scope"] = scope
            agg["coverage_pct"] = (
                round(float(agg["nav_yi"]) / total * 100, 1) if total and agg["nav_yi"] else None
            )
            rows.append(agg)
            covered_dates.add(period)

    # 长历史明细样本已冷归档（主库不再保存 fund_holdings_sample 明细），
    # 但按行业×报告期聚合的 fund_industry_agg 永久保留；当明细样本缺失时，
    # 用聚合层 sample 口径补全 2014-2024 的各行业配置趋势，不读取冷归档文件。
    if not any(r["scope"] == "sample" for r in rows):
        history = _industry_history(store)
        if not history.empty:
            agg_sample = history[history["scope"] == "sample"].copy()
            if not agg_sample.empty:
                for period in sorted(agg_sample["date"].unique()):
                    ts = pd.Timestamp(period)
                    if ts in full_dates or ts in covered_dates:
                        continue
                    if _available_on(ts) > as_of:
                        continue
                    sub = agg_sample[agg_sample["date"] == ts]
                    if sub.empty:
                        continue
                    weight_sum = float(pd.to_numeric(sub["weight_pct"], errors="coerce").dropna().sum())
                    nav_values = pd.to_numeric(sub["nav_yi"], errors="coerce").dropna()
                    total_nav = float(nav_values.iloc[0]) if len(nav_values) else 0.0
                    agg_rows: list[dict[str, Any]] = []
                    for _, item in sub.iterrows():
                        code = str(item["code"])
                        weight = pd.to_numeric(item.get("weight_pct"), errors="coerce")
                        if pd.isna(weight):
                            continue
                        agg_rows.append(
                            {
                                "code": code,
                                "name": SW_INDUSTRY_NAMES.get(code, code),
                                "weight_pct": round(float(weight), 2),
                                "value_yi": round(float(pd.to_numeric(item.get("value_yi"), errors="coerce") or 0.0), 2),
                                "fund_count": int(pd.to_numeric(item.get("fund_count"), errors="coerce") or 0),
                                "normalized_pct": (
                                    round(float(weight) / weight_sum * 100, 2) if weight_sum > 0 else None
                                ),
                            }
                        )
                    if not agg_rows:
                        continue
                    agg_rows.sort(key=lambda r: r["weight_pct"], reverse=True)
                    total_market = market_nav.get(ts)
                    rows.append(
                        {
                            "period": str(ts.date()),
                            "rows": agg_rows,
                            "nav_yi": round(total_nav, 2),
                            # 聚合层只存各行业持仓基金数，不存当期限样本总只数；
                            # 保留 None，前端显示为“—”，不编造样本基金数。
                            "fund_count": None,
                            "anomaly_count": 0,
                            "missing_nav": 0,
                            "_ts": ts,
                            "scope": "sample",
                            "coverage_pct": (
                                round(total_nav / total_market * 100, 1)
                                if total_market and total_nav
                                else None
                            ),
                        }
                    )
    rows.sort(key=lambda r: r["_ts"])
    return rows


def fund_industry_view(store: Store, config: Config, *, as_of: Any = None) -> dict[str, Any]:
    """主动权益行业配置：半年报全量为主口径，季报前十大单列对照。

    as_of 是“判断时点”：只用已到法定披露截止日的报告期计算最新一期、环比与历史分位，
    未截止的期数放进 pending_periods 说明进度，不进入结论（否则等于只统计早披露的基金）。
    """
    today = pd.Timestamp(as_of if as_of is not None else date.today()).normalize()
    fp_cfg = config.flows.get("fund_position") or {}
    types = [str(t) for t in (fp_cfg.get("types") or [])]
    view: dict[str, Any] = {
        "as_of": None,
        "stored_periods": 0,
        "fund_count": 0,
        "latest": {},
        "top10": {},
        "trend": [],
        "industries": [],
        "history_scope": {},
        "pending_periods": [],
        "note": FUND_INDUSTRY_NOTE,
        "empty_reason": "no_data",
    }
    full = _holdings_wide(store, "fund_holdings_full")
    if full.empty:
        return view
    nav = _nav_lookup(store)
    periods = _disclosed_periods(full, today)
    top10_frame = _holdings_wide(store, "fund_holdings_top10")
    # 未截止的期数可能只出现在前十大口径里（季报），必须两个数据集一起看，
    # 否则切到“季报前十大”时最新一期会静默停在上一季而不给任何解释。
    pending_frame = pd.concat(
        [f[["ref", "date"]] for f in (full, top10_frame) if not f.empty], ignore_index=True
    )
    view["pending_periods"] = _pending_periods(pending_frame, today)
    if not periods:
        view["empty_reason"] = "pending_disclosure"
        return view
    trend_rows = _industry_trend(store, nav, types, today)
    # 最新一期与环比只在全量口径上算：样本期是 500 只固定样本，与全市场的水平
    # 差异来自样本构成，混在一起相减会把“样本切换”读成机构大幅加仓。
    full_rows = [r for r in trend_rows if r["scope"] == "full"]
    # 复制：latest 会被补齐 available_date 等展示字段并弹掉内部 _ts，
    # 这些字段不该污染趋势序列（同一份 dict 还被 trend 引用）。
    latest = dict(full_rows[-1]) if full_rows else None
    prev = dict(full_rows[-2]) if len(full_rows) > 1 else None
    sample_rows = [r for r in trend_rows if r["scope"] == "sample"]
    pair_count = 0
    pair_ready = False
    pair_note = None
    if latest is not None and prev is not None:
        # 环比只在两期共同样本上计算：回溯尚未补齐时，两期样本可能相差数倍，
        # 直接用全样本相减会把“样本扩容”读成“机构大幅加仓”。
        common = set(full.loc[full["date"] == latest["_ts"], "ref"]) & set(
            full.loc[full["date"] == prev["_ts"], "ref"]
        )
        pair_count = len(common)
        largest = max(int(latest["fund_count"]), int(prev["fund_count"]), 1)
        prev_map: dict[str, float] = {}
        cur_map: dict[str, float] = {}
        if pair_count >= 100 and pair_count / largest >= 0.8:
            cur_paired = _industry_rows(full, _nav_at(nav, latest["_ts"]), latest["_ts"], types, common)
            prev_paired = _industry_rows(full, _nav_at(nav, prev["_ts"]), prev["_ts"], types, common)
            prev_map = {r["code"]: r["weight_pct"] for r in prev_paired["rows"]}
            cur_map = {r["code"]: r["weight_pct"] for r in cur_paired["rows"]}
            pair_ready = True
        else:
            pair_note = (
                f"上期仅 {prev['fund_count']} 只、本期 {latest['fund_count']} 只，"
                "样本不足以计算可比环比；回溯补齐后自动显示"
            )
        for row in latest["rows"]:
            a, b = prev_map.get(row["code"]), cur_map.get(row["code"])
            row["delta_pp"] = round(b - a, 2) if a is not None and b is not None else None
    if latest is not None:
        latest.pop("_ts", None)
        latest["available_date"] = str(_available_on(latest["period"]).date())
        # 持仓截至日距今多少天：这是判断“这条结论有多旧”的唯一可核对数字。
        latest["age_days"] = int((today - pd.Timestamp(latest["period"])).days)
    if latest is not None and prev is None:
        pair_note = (
            "目前只有一期全量持仓：数据源对较早报告期只返回前十大，"
            "无法与全量口径直接对比；下一个半年报披露后会自动积累"
        )

    # 历史分位来自永久聚合层：即使明细被裁剪，分位也不会随窗口漂移。
    history = _industry_history(store)
    ranks: dict[str, float] = {}
    history_periods = 0
    if not history.empty:
        # 聚合层同样按可用日裁剪：未到披露截止日的期数是部分披露，
        # 把它算进分位等于给历史序列塞进一个“样本更小”的点。
        history = history[history["date"].map(lambda d: _available_on(d) <= today)]
    if not history.empty:
        # 同一期若同时有全量与样本，以全量为准：样本只补没有全量历史的老期数。
        combined = history[history["scope"].isin(("full", "sample"))].copy()
        combined["_rank"] = combined["scope"].map({"full": 0, "sample": 1})
        combined = combined.sort_values("_rank", kind="stable").drop_duplicates(
            ["code", "date"], keep="first"
        )
        history_periods = int(combined["date"].nunique())
        limit_ts = pd.Timestamp(latest["period"]) if latest is not None else None
        if history_periods >= 4 and limit_ts is not None:
            for code, part in combined.groupby("code"):
                series = part.set_index("date")["weight_pct"].dropna().sort_index()
                # 只比到最新一期为止：聚合层可能比明细多一期（尚未写入明细的期数），
                # 用全序列的末值会把“未来”混进今天的判断。
                series = series[series.index <= limit_ts]
                if len(series) < 4:
                    continue
                value = series.iloc[-1]
                ranks[str(code)] = round(float((series <= value).mean() * 100), 1)
    if latest is not None:
        for row in latest["rows"]:
            # 只有一期数据时不会进入环比分支，字段仍要存在，避免前端读取时缺键。
            row.setdefault("delta_pp", None)
            row["pct_rank"] = ranks.get(row["code"])

    # 拥挤度需要基准：配置占比 ÷ 中证全指的行业市值权重。没有基准时只看
    # 绝对占比无法判断“30% 算不算高”，因此基准缺失就留空而不是默认 0。
    bench_date, bench = _benchmark_weights(store)
    bench_rows = 0
    a_share_total = None
    if latest is not None and bench:
        covered = [r for r in latest["rows"] if bench.get(r["code"], 0) > 0]
        a_share_total = round(sum(float(r["weight_pct"]) for r in covered), 2)
        for row in covered:
            base = bench[row["code"]]
            row["benchmark_pct"] = round(base, 2)
            # 两个分母不同：基金占比以净值为分母（还含债券/现金/港股），基准以
            # A 股市值为分母。先归一到 A 股口径再比较，超配差才能加总为 0。
            normalized = float(row["weight_pct"]) / a_share_total * 100 if a_share_total else None
            row["normalized_pct"] = round(normalized, 2) if normalized is not None else None
            row["over_pp"] = round(normalized - base, 2) if normalized is not None else None
            row["crowding"] = round(normalized / base, 2) if normalized is not None and base > 0 else None
            bench_rows += 1

    top10 = {}
    top10_periods = _disclosed_periods(top10_frame, today) if not top10_frame.empty else []
    if top10_periods:
        latest_top = top10_periods[-1]
        agg = _industry_rows(top10_frame, _nav_at(nav, latest_top), latest_top, types)
        if agg["rows"]:
            top10 = {
                "period": agg["period"],
                "available_date": str(_available_on(latest_top).date()),
                "age_days": int((today - pd.Timestamp(latest_top)).days),
                "rows": [{**r, "delta_pp": None} for r in agg["rows"]],
                "nav_yi": agg["nav_yi"],
                "fund_count": agg["fund_count"],
            }
            # 季报只该在“还没有更新的半年报/年报”时当参考：一旦全量期更晚，
            # 这张表就是被取代的旧快照，继续并列展示会和新结论打架。
            superseded_by = latest["period"] if latest is not None and str(pd.Timestamp(latest_top).date()) <= latest["period"] else None
            top10["superseded"] = superseded_by is not None
            top10["superseded_by"] = superseded_by
    trend = [
        {
            "period": row["period"],
            "available_date": str(_available_on(row["_ts"]).date()),
            "scope": row["scope"],
            "nav_yi": row["nav_yi"],
            "fund_count": row["fund_count"],
            "coverage_pct": row.get("coverage_pct"),
            "series": {r["code"]: r["weight_pct"] for r in row["rows"]},
            # 金额不能由聚合占比乘总净值反推（各行业由不同基金加总），必须逐期单独给出。
            "values": {r["code"]: r["value_yi"] for r in row["rows"]},
        }
        for row in trend_rows[-40:]
    ]
    # 样本口径必须显式披露：每期按当期规模取头部 N 只，覆盖多少规模，
    # 否则看折线的人会把“样本切换”当成机构配置水平跳变。
    sample_meta: dict[str, Any] = {}
    if sample_rows:
        latest_sample = sample_rows[-1]
        sample_meta = {
            "mode": "rolling",
            "periods": len(sample_rows),
            "start": sample_rows[0]["period"],
            "end": latest_sample["period"],
            "fund_count": int(latest_sample["fund_count"]) if latest_sample.get("fund_count") else None,
            "coverage_pct": latest_sample.get("coverage_pct"),
            "nav_yi": latest_sample["nav_yi"],
            "note": (
                "样本期按当期净资产取头部基金（每期重新排名），每期都是当年的头部机构，"
                "消除“用今天的排名回溯历史”的存续偏差；份额随期变化，"
                "跨期比较看占比与覆盖率，不要用金额直接相减。"
            ),
        }
    industries = []
    if latest:
        for row in latest["rows"]:
            industries.append({"code": row["code"], "name": row["name"], "weight_pct": row["weight_pct"]})
    view.update(
        {
            "as_of": latest["period"] if latest else None,
            "stored_periods": len(periods),
            "stored_sample_periods": len(sample_rows),
            "fund_count": latest["fund_count"] if latest else 0,
            "pair_count": pair_count,
            "pair_ready": pair_ready,
            "pair_note": pair_note,
            "history_periods": history_periods,
            "history_scope": sample_meta,
            "latest": latest or {},
            "top10": top10,
            "trend": trend,
            "industries": industries,
            "benchmark": (
                {
                    "as_of": bench_date,
                    "covered_industries": bench_rows,
                    "a_share_total_pct": a_share_total,
                    "source": "中证全指（000985）成分权重按申万一级聚合",
                    "note": (
                        "超配与拥挤度先按 A 股口径归一（基金还持有债券、现金与港股），"
                        "再与中证全指市值权重比较；港股不在 A 股基准内，不参与比较。"
                    ),
                }
                if bench
                else {}
            ),
            "empty_reason": None,
        }
    )
    return view
