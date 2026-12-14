"""申万一级行业基准权重：中证全指成分股权重按行业聚合。

主动权益基金只配 A 股（港股单列），所以用中证全指的市值权重做基准：
“机构配置占比 ÷ 基准权重”才是拥挤度，只看绝对占比无法判断 30% 算不算高。
中证官网每月末更新成分权重，20 天内不重复抓取。
"""
from __future__ import annotations

import pandas as pd

from compass.logging import log
from compass.storage.repositories import Store

DATASET = "sw_benchmark"
FIELD = "weight_pct"
INDEX_CODE = "000985"  # 中证全指：覆盖全 A，自由流通市值加权
MIN_COVERAGE_PCT = 60.0


def refresh(store: Store, *, force: bool = False, max_age_days: int = 20) -> dict:
    """抓取中证全指成分权重，按申万一级行业聚合后落库。"""
    out: dict = {"counts": {}, "failed": {}}
    mapping = store.market.load_stock_industry()
    if mapping.empty:
        out["failed"]["map"] = "缺少股票行业映射，无法聚合基准权重"
        return out
    latest = store.market.latest_date(DATASET)
    if not force and latest and (pd.Timestamp.now().normalize() - pd.Timestamp(latest)).days < max_age_days:
        out["counts"]["skipped"] = 1
        return out

    import akshare as ak

    try:
        raw = ak.index_stock_cons_weight_csindex(symbol=INDEX_CODE)
    except Exception as exc:  # noqa: BLE001
        out["failed"]["fetch"] = f"{type(exc).__name__}: {str(exc)[:160]}"
        return out
    if raw is None or raw.empty:
        out["failed"]["fetch"] = "中证全指成分权重返回空"
        return out

    frame = pd.DataFrame(
        {
            "stock": raw["成分券代码"].astype(str).str.zfill(6),
            "weight": pd.to_numeric(raw["权重"], errors="coerce"),
            "date": pd.to_datetime(raw["日期"]).dt.to_period("M").dt.to_timestamp("M"),
        }
    ).dropna(subset=["weight"])
    ind = mapping.set_index("stock")
    frame["industry"] = frame["stock"].map(ind["industry"])
    frame["industry_name"] = frame["stock"].map(ind["industry_name"])
    covered = frame["industry"].notna()
    total_weight = float(frame["weight"].sum()) or 1e-9
    coverage = float(frame.loc[covered, "weight"].sum()) / total_weight * 100
    out["counts"].update(
        {"stocks": int(len(frame)), "mapped": int(covered.sum()), "coverage_pct": round(coverage, 1)}
    )
    # 映射覆盖不足时行业权重会系统性偏低，宁可报错也不写入不可信基准。
    if coverage < MIN_COVERAGE_PCT:
        out["failed"]["coverage"] = f"行业映射仅覆盖 {coverage:.1f}% 的成分权重"
        return out

    frame = frame[covered]
    grouped = frame.groupby(["date", "industry"], as_index=False).agg(
        weight=("weight", "sum"), name=("industry_name", "last")
    )
    # 归一化只消除未映射股票造成的缺口，保持行业之间的相对比例。
    grouped["weight_pct"] = grouped["weight"] / grouped.groupby("date")["weight"].transform("sum") * 100
    rows = 0
    for _, sub in grouped.groupby("industry"):
        rows += store.market.upsert_series(
            DATASET,
            str(sub["industry"].iloc[-1]),
            sub[["date", "weight_pct"]],
            [FIELD],
            name=str(sub["name"].iloc[-1]),
        )
    if rows:
        store.market.register_dataset(
            DATASET, "申万一级行业基准权重（中证全指）", "derived", provider="中证指数", frequency="monthly"
        )
    out["counts"]["rows"] = rows
    log(
        f"[行业基准] {grouped['date'].max().date()}，{int(grouped['industry'].nunique())} 个行业，"
        f"映射覆盖 {coverage:.1f}% 权重"
    )
    return out
