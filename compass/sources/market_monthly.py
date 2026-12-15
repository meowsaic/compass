"""沪深股市月度市值与成交额（交易所月报汇总）。

综合赔率体系里有两个输入依赖它：
- v2 巴菲特指标：全A总市值 / 名义GDP；
- s3 换手率：月成交额 / 月市价总值（研报用自由流通市值，本仓库只有市价总值，
  口径差异在 SPEC 里显式标注，不做静默替换）。

来源 akshare `macro_china_stock_market_cap`：沪、深两市月度「市价总值」与
「成交金额」，2008-01 起，单位亿元。月报滞后约 1 个月，按「月末 + 35 天」
写入 release_date 做时点对齐。
"""
from __future__ import annotations

import re

import pandas as pd

from compass.logging import log
from compass.storage.repositories import Store

DATASET = "market_monthly"
RELEASE_LAG_DAYS = 35
_PATTERN = re.compile(r"(\d{4})年(\d{1,2})月份")


def parse_market_monthly(raw: pd.DataFrame) -> pd.DataFrame:
    """把「YYYY年M月份」两市月报合并成全A月度序列（亿元）。"""
    if raw is None or raw.empty:
        raise RuntimeError("[股市月报] 接口返回空")
    rows: list[dict[str, object]] = []
    for _, item in raw.iterrows():
        match = _PATTERN.search(str(item.get("数据日期", "")))
        if not match:
            continue
        year, month = int(match.group(1)), int(match.group(2))
        if not 1 <= month <= 12:
            continue
        sh_mcap = pd.to_numeric(item.get("市价总值-上海"), errors="coerce")
        sz_mcap = pd.to_numeric(item.get("市价总值-深圳"), errors="coerce")
        sh_amt = pd.to_numeric(item.get("成交金额-上海"), errors="coerce")
        sz_amt = pd.to_numeric(item.get("成交金额-深圳"), errors="coerce")
        sh_share = pd.to_numeric(item.get("发行总股本-上海"), errors="coerce")
        sz_share = pd.to_numeric(item.get("发行总股本-深圳"), errors="coerce")
        rows.append(
            {
                "date": pd.Timestamp(year=year, month=month, day=1) + pd.offsets.MonthEnd(0),
                "total_mcap": sh_mcap + sz_mcap,
                "amount": sh_amt + sz_amt,
                "issued_share": sh_share + sz_share,
            }
        )
    frame = pd.DataFrame(rows).dropna(subset=["date", "total_mcap"]).sort_values("date")
    if frame.empty:
        raise RuntimeError("[股市月报] 未解析出任何月份")
    # 当月未结束时接口只回指数高低点、市值为空，dropna 已剔除；这里保留完整月份。
    frame["turnover_mcap"] = (frame["amount"] / frame["total_mcap"]).replace([float("inf")], float("nan"))
    frame["release_date"] = frame["date"] + pd.Timedelta(days=RELEASE_LAG_DAYS)
    return frame[["date", "total_mcap", "amount", "issued_share", "turnover_mcap", "release_date"]]


def refresh(store: Store) -> int:
    import akshare as ak

    try:
        raw = ak.macro_china_stock_market_cap()
        out = parse_market_monthly(raw)
        store.market.register_dataset(
            DATASET,
            "沪深股市月度市值与成交额",
            "input",
            provider="沪深交易所（经东方财富）",
            frequency="monthly",
            notes=f"沪+深合计，单位亿元；release_date=月末+{RELEASE_LAG_DAYS}天；不含北交所",
        )
        count = store.market.upsert_series(
            DATASET,
            "",
            out,
            ["total_mcap", "amount", "issued_share", "turnover_mcap"],
            name="沪深股市月报",
            meta={"coverage": "2008-01 起", "excludes": "北交所"},
        )
        log(f"[股市月报] 入库 {count} 行，最新 {out['date'].max().date()}")
        return count
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"[股市月报] 抓取失败：{type(exc).__name__} {str(exc)[:120]}") from exc
