"""中国季度 GDP：名义同比、TTM 水平与发布日。

综合赔率体系里 v1（宏观估值偏离度）与 v2（巴菲特指标）都以「名义 GDP」为锚：
- 名义同比：单季现价 GDP 的同比增速（不是不变价增速）；
- TTM 水平：最近四个单季现价 GDP 之和，用于总市值/GDP。

时点规则：统计局季度数据在季后约 15-20 天发布，接口不提供发布日，因此按
「季度末 + 20 个自然日」保守估计写入 observations.release_date。这是可复核的
固定规则，比按所属期回填安全；拿到官方发布日历后可整体替换该字段。
"""
from __future__ import annotations

import re

import pandas as pd

from compass.logging import log
from compass.storage.repositories import Store

DATASET = "macro_cn"
RELEASE_LAG_DAYS = 20
_QUARTER_END = {1: (3, 31), 2: (6, 30), 3: (9, 30), 4: (12, 31)}
_PATTERN = re.compile(r"(\d{4})年第1(?:-(\d))?季度")


def parse_gdp(raw: pd.DataFrame) -> pd.DataFrame:
    """把「YYYY年第1-N季度」累计表展开成单季，再算名义同比与 TTM。

    输入列：季度 / 国内生产总值-绝对值（亿元，年内累计）/ 国内生产总值-同比增长（%）。
    输出列：date / gdp_level / gdp_yoy_nominal / gdp_yoy_real_cum / gdp_ttm / release_date。
    """
    if raw is None or raw.empty:
        raise RuntimeError("[GDP] 接口返回空")
    rows: list[dict[str, object]] = []
    for _, item in raw.iterrows():
        match = _PATTERN.search(str(item.get("季度", "")))
        if not match:
            continue
        year = int(match.group(1))
        quarter = int(match.group(2) or 1)
        level = pd.to_numeric(item.get("国内生产总值-绝对值"), errors="coerce")
        real = pd.to_numeric(item.get("国内生产总值-同比增长"), errors="coerce")
        if pd.isna(level):
            continue
        month, day = _QUARTER_END[quarter]
        rows.append(
            {
                "date": pd.Timestamp(year=year, month=month, day=day),
                "year": year,
                "quarter": quarter,
                "cum_level": float(level),
                "gdp_yoy_real_cum": None if pd.isna(real) else float(real),
            }
        )
    if not rows:
        raise RuntimeError("[GDP] 未解析出任何季度")

    frame = pd.DataFrame(rows).sort_values("date").reset_index(drop=True)
    # 累计值差分得到单季现价 GDP；同一年的 Q1 累计即单季。
    single: list[float] = []
    for i, row in frame.iterrows():
        if row["quarter"] == 1:
            single.append(row["cum_level"])
            continue
        prev = frame.loc[i - 1]
        if prev["year"] != row["year"]:
            single.append(float("nan"))
        else:
            single.append(row["cum_level"] - prev["cum_level"])
    frame["gdp_level"] = single
    frame["gdp_ttm"] = frame["gdp_level"].rolling(4, min_periods=4).sum()
    frame["gdp_yoy_nominal"] = (frame["gdp_level"] / frame["gdp_level"].shift(4) - 1.0) * 100.0
    # 发布日：季度末 + 20 天（保守）；最新一季同样适用，不因抓取时点提前。
    frame["release_date"] = frame["date"] + pd.Timedelta(days=RELEASE_LAG_DAYS)
    return frame[
        ["date", "gdp_level", "gdp_yoy_nominal", "gdp_yoy_real_cum", "gdp_ttm", "release_date"]
    ]


def refresh(store: Store) -> int:
    """抓取并入库季度 GDP；失败抛出，由编排层记 failed。"""
    import akshare as ak

    try:
        raw = ak.macro_china_gdp()
        out = parse_gdp(raw)
        store.market.register_dataset(
            DATASET,
            "中国季度 GDP",
            "input",
            provider="国家统计局（经东方财富）",
            frequency="quarterly",
            notes=f"名义同比由单季现价差分计算；release_date=季度末+{RELEASE_LAG_DAYS}天（保守规则）",
        )
        count = store.market.upsert_series(
            DATASET,
            "",
            out,
            ["gdp_level", "gdp_yoy_nominal", "gdp_yoy_real_cum", "gdp_ttm"],
            name="中国GDP",
            meta={"release_lag_days": RELEASE_LAG_DAYS, "nominal": True},
        )
        log(f"[GDP] 入库 {count} 行，最新 {out['date'].max().date()}")
        return count
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"[GDP] 抓取失败：{type(exc).__name__} {str(exc)[:120]}") from exc
