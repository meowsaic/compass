"""广发宏观「综合赔率」指标：14 项细分指标的复刻骨架（严格口径）。

对应文献：广发证券宏观《广发宏观综合赔率指标的构建：宏观量化择时系列》
（陈礼清，郭磊宏观茶座，2026-12-14；下文「原文」均指该文，页码为 PDF 页）。

设计原则（与文献口径对齐，宁可留空也不冒名）：

1. 主口径 = 原文明确写出、且本仓库存在同一序列的指标，`caliber="exact"`；
2. 原文未指明标的（如「股票年化波动率」「债券年化波动率」），只能用显式假设的序列，
   `caliber="assumption"`，并在产物中逐条标注假设内容；
3. 仓库没有对应序列的指标一律返回整段 NaN，`caliber="missing"`，并给出缺失原因，
   **不允许用代理指标填进复刻结果**（代理版本在 `odds_proxy.py`，单独产物、单独标注）。

合成规则严格按原文：五维各 20%，维度内细分指标等权；维度内任一细分指标缺失，
该维度当期记为 NaN；任一维度缺失，合成读数当期记为 NaN。覆盖率另行报告，
不对缺失维度做归一化——归一化会把「只有一维数据」包装成「完整读数」。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

from compass.engine.panels import Panels
from compass.paths import ROOT
from compass.storage.repositories import Store

OUT_DIR = ROOT / "文档" / "研究"

MIN_MONTHS = 36  # 扩展窗口（Z 值与经验分布函数）的最少样本
DETREND_WINDOW = 84  # 原文：滚动 7 年剔趋势
VOL_WINDOW = 36  # 原文：3Y 年化波动率
HORIZONS = (6, 12, 24)
DIM_WEIGHT = 0.20  # 原文：五维各 20%
GAP_MIN_MONTHS = 3  # 缺失区间短于 3 个月不单列

DIM_ORDER = ("valuation", "equity_bond", "sentiment", "leverage", "risk")
DIM_LABEL = {
    "valuation": "估值（宏观+市场）",
    "equity_bond": "股债比价",
    "sentiment": "交易结构情绪（负向）",
    "leverage": "杠杆程度",
    "risk": "风险比价",
}


@dataclass(frozen=True)
class Indicator:
    """一项细分指标的规格。页码与原文表述一一对应，便于逐条复核。"""

    key: str
    dim: str
    name: str
    formula: str
    direction: int  # +1 越高赔率越高；-1 越高赔率越低
    frequency: str
    source: str
    release_lag: str
    page: str
    caliber: str  # exact（原文口径且仓库同口径） / missing（无同口径数据）
    repo_source: str
    reason: str = ""


SPEC: tuple[Indicator, ...] = (
    Indicator(
        key="v1_macro_pe_deviation",
        dim="valuation",
        name="宏观估值偏离度",
        formula="万得全A P/E-TTM − 名义GDP同比（百分点）",
        direction=-1,
        frequency="月",
        source="原文：WIND",
        release_lag="PE 日频 T+0；GDP 季后约 15-20 天出初值、年度核算后修订",
        page="p.1 摘要第四、p.5",
        caliber="missing",
        repo_source="无万得全A PE、无名义GDP",
        reason="缺万得全A P/E-TTM 与名义GDP同比两条序列，且GDP 缺发布日无法做时点对齐",
    ),
    Indicator(
        key="v2_buffett",
        dim="valuation",
        name="巴菲特指标",
        formula="全A总市值 / 名义GDP，先扩展窗口剔趋势（残差=原值−累计均值）再取分位",
        direction=-1,
        frequency="月",
        source="原文：WIND",
        release_lag="总市值 T+1；GDP 同 v1",
        page="p.1 摘要第四、p.5",
        caliber="missing",
        repo_source="无全A总市值、无名义GDP",
        reason="缺全A总市值与名义GDP；交易所月报口径还含限售市值，需先定口径",
    ),
    Indicator(
        key="v3_pb_median",
        dim="valuation",
        name="全A PB 中位数",
        formula="全市场个股 PB 的横截面中位数",
        direction=-1,
        frequency="日→月",
        source="原文：WIND；需全市场个股 PB 横截面",
        release_lag="T+1（收盘后快照）",
        page="p.1 摘要第四、p.5-6",
        caliber="missing",
        repo_source="无",
        reason="缺全市场个股 PB 横截面；横截面历史无法回补，只能从现在逐日积累",
    ),
    Indicator(
        key="v4_broken_net",
        dim="valuation",
        name="全A 破净率",
        formula="PB<1 的个股数 / 全部A股数",
        direction=1,
        frequency="日→月",
        source="原文：WIND；需全市场个股 PB 横截面",
        release_lag="T+1",
        page="p.1 摘要第四、p.6",
        caliber="missing",
        repo_source="无",
        reason="同 v3：横截面历史无法回补",
    ),
    Indicator(
        key="b1_erp_spread",
        dim="equity_bond",
        name="ERP 股债利差",
        formula="1/万得全A P/E-TTM − 10Y国债，滚动84月剔趋势后取分位",
        direction=1,
        frequency="月",
        source="原文：WIND（全A PE）＋中债10Y",
        release_lag="PE T+0；10Y T+0",
        page="p.1 摘要第五、p.6-7",
        caliber="missing",
        repo_source="有 10Y（treasury_long），无万得全A PE",
        reason="10Y 已入库，但分母必须是万得全A 滚动 PE；用沪深300 替代会改变口径，只能走实验分支",
    ),
    Indicator(
        key="b2_dy_spread",
        dim="equity_bond",
        name="股息率股债利差",
        formula="全A近12个月股息率 − 10Y国债，滚动84月剔趋势后取分位",
        direction=1,
        frequency="月",
        source="原文：WIND",
        release_lag="T+1",
        page="p.1 摘要第五、p.6-7",
        caliber="missing",
        repo_source="cs_dividend 仅覆盖 8 只中证指数且只有近月数据",
        reason="缺全A 股息率历史；cs_dividend 起点为 2026-11，不够 84 个月剔趋势窗口",
    ),
    Indicator(
        key="s1_breadth",
        dim="sentiment",
        name="市场宽度（条件触发）",
        formula=(
            "指数距52周高点≤−10% 且宽度分位≥0.85→1.0；"
            "距高点≥−5% 且宽度分位≤0.15→0.0；其余 0.5"
        ),
        direction=-1,
        frequency="日→月",
        source="原文：WIND；需全市场涨跌家数与全A指数",
        release_lag="T+1",
        page="p.2 摘要第六、p.8",
        caliber="missing",
        repo_source="无涨跌家数、无全A指数日线",
        reason="缺全市场涨跌家数（横截面，不可回补）与全A指数日线",
    ),
    Indicator(
        key="s2_concentration",
        dim="sentiment",
        name="成交集中度",
        formula="成交额向前排个股/板块的集中度（如头部成交额占比）",
        direction=-1,
        frequency="日→月",
        source="原文：WIND；需个股成交额横截面",
        release_lag="T+1",
        page="p.2 摘要第六、p.7-8",
        caliber="missing",
        repo_source="无",
        reason="缺个股成交额横截面（不可回补）；原文未给出具体集中度公式，需先定口径",
    ),
    Indicator(
        key="s3_turnover",
        dim="sentiment",
        name="换手率",
        formula="全A成交额 / 自由流通市值",
        direction=-1,
        frequency="日→月",
        source="原文：WIND；交易所月报可回溯历史",
        release_lag="日频 T+1；月报滞后约 1 个月",
        page="p.2 摘要第六、p.7-8",
        caliber="missing",
        repo_source="无（cs_index 只落 close/pe，无成交额）",
        reason="缺成交额与自由流通市值；交易所统计月报可补历史，但需新增数据源与口径对齐",
    ),
    Indicator(
        key="s4_fund_issuance",
        dim="sentiment",
        name="基金发行量",
        formula="新成立基金发行份额（月度）",
        direction=-1,
        frequency="月",
        source="原文：WIND；中基协/东财可部分替代",
        release_lag="1-2 个月",
        page="p.2 摘要第六、p.7-8",
        caliber="missing",
        repo_source="无",
        reason="缺新成立基金发行份额；需中基协或东财新基金数据，且要处理发行失败/延期",
    ),
    Indicator(
        key="l1_margin_yoy",
        dim="leverage",
        name="两融余额同比",
        formula="两融余额（沪深京合计）同比增速",
        direction=-1,
        frequency="日→月",
        source="原文：WIND；本仓库：东方财富两融日频",
        release_lag="T+1",
        page="p.2 摘要第七、p.9-10",
        caliber="exact",
        repo_source="margin.margin_balance（2012-09 起）",
        reason="2012-09 之前无数据；2010/2014/2023 口径扩容处同比会跳变",
    ),
    Indicator(
        key="l2_guarantee_ratio",
        dim="leverage",
        name="两融维持担保比例",
        formula="两融平均维持担保比例（%）",
        direction=-1,
        frequency="日→月",
        source="原文：WIND；本仓库：东方财富两融日频",
        release_lag="T+1",
        page="p.2 摘要第七、p.9-10",
        caliber="exact",
        repo_source="margin.avg_guarantee_ratio（2012-09 起）",
        reason="2012-09 之前无数据",
    ),
    Indicator(
        key="r1_vol_spread",
        dim="risk",
        name="股债年度波动差",
        formula="股票年化波动率 − 债券年化波动率",
        direction=1,
        frequency="月（由日频收益滚动）",
        source="原文：WIND（原文未指明债券标的）",
        release_lag="T+0",
        page="p.2 摘要第八、p.10",
        caliber="missing",
        repo_source="有股票端（中证指数日线），无债券指数",
        reason="缺债券指数/债券总财富指数，无法计算「债券年化波动率」；债券端不得用国债收益率变动冒名",
    ),
    Indicator(
        key="r2_equity_vol_3y",
        dim="risk",
        name="股票年化波动率（3Y）",
        formula="股票指数月度收益的 36 个月滚动年化标准差",
        direction=-1,
        frequency="月",
        source="原文：WIND（未指明指数，假设为沪深300）",
        release_lag="T+0",
        page="p.2 摘要第八、p.10",
        caliber="missing",
        repo_source="无全A指数日线",
        reason="原文未指明股票标的但通篇以万得全A 为权益口径；用沪深300 会改变口径，只能在 odds_proxy 实验分支使用",
    ),
)

SPEC_BY_KEY = {item.key: item for item in SPEC}
CALIBER_LABEL = {"exact": "原文口径", "missing": "缺数据"}


# ---------------------------------------------------------------------------
# 输入容器：把「数据是否可得」与「怎么算」分开
# ---------------------------------------------------------------------------


@dataclass
class RawInputs:
    """复刻所需的原始序列；缺失项保持 None，绝不在这里做任何填充或替代。"""

    calendar: pd.DatetimeIndex
    series: dict[str, pd.Series | None] = field(default_factory=dict)
    reasons: dict[str, str] = field(default_factory=dict)

    def get(self, key: str) -> pd.Series | None:
        value = self.series.get(key)
        if value is None or len(value.dropna()) == 0:
            return None
        return value


def _monthly_index(panels: Panels) -> pd.DatetimeIndex:
    idx = pd.DatetimeIndex(pd.to_datetime(list(panels.all_dates)))
    return idx.sort_values().unique()


def _monthly_series(raw: pd.Series) -> pd.Series:
    s = pd.to_numeric(raw, errors="coerce").dropna()
    if s.empty:
        return s
    s = s.copy()
    s.index = pd.to_datetime(s.index)
    out = s.resample("ME").last()
    out.index = out.index.to_period("M").to_timestamp("M")
    return out


def _monthly_last(frame: pd.DataFrame, column: str) -> pd.Series:
    if frame is None or frame.empty or column not in frame.columns:
        return pd.Series(dtype=float)
    s = pd.to_numeric(frame[column], errors="coerce")
    s.index = pd.to_datetime(frame["date"] if "date" in frame.columns else frame.index)
    return _monthly_series(s)


def load_inputs(store: Store, panels: Panels) -> RawInputs:
    """按数据集逐个探测；缺失即记原因，不做跨源临时替代。"""
    calendar = _monthly_index(panels)
    inputs = RawInputs(calendar=calendar)

    treasury = panels.treasury.copy() if panels.treasury is not None else pd.DataFrame()
    if not treasury.empty and "cn10y" in treasury.columns:
        treasury["date"] = pd.to_datetime(treasury["date"])
        inputs.series["cn10y"] = _monthly_last(treasury, "cn10y")
    else:
        inputs.reasons["cn10y"] = "panels.treasury 缺 cn10y"

    margin = store.market.load_frame("margin", "")
    if margin.empty:
        inputs.reasons["margin_balance"] = "margin 数据集为空"
        inputs.reasons["guarantee_ratio"] = "margin 数据集为空"
    else:
        margin = margin.reset_index()
        margin["date"] = pd.to_datetime(margin["date"])
        inputs.series["margin_balance"] = _monthly_last(margin, "margin_balance")
        inputs.series["guarantee_ratio"] = _monthly_last(margin, "avg_guarantee_ratio")

    if "cs:000300" in getattr(panels.ret, "columns", []):
        # 沪深300 只在代理实验分支使用；严格复刻要求全A 口径，故这里只登记「有股票数据但口径不符」
        inputs.reasons["equity_ret_all_a"] = "仅有中证指数（沪深300 等）日线，无全A指数日线；口径不符不能进复刻"
    else:
        inputs.reasons["equity_ret_all_a"] = "无股票指数日线"

    # 以下序列本仓库没有落库，显式登记为缺失（新增数据源后才可能出现在这里）
    for key, reason in (
        ("pe_all_a", "无万得全A P/E-TTM；cs_index 只覆盖 8 只中证指数"),
        ("gdp_yoy", "无名义GDP同比序列（需国家统计局季度GDP）"),
        ("gdp_release", "无GDP发布日字段，无法做 point-in-time 对齐"),
        ("total_mcap", "无全A总市值序列"),
        ("pb_median", "无全市场个股PB横截面"),
        ("broken_net", "无全市场个股PB横截面"),
        ("dy_all_a", "无全A股息率历史（cs_dividend 仅 8 只指数、2026-11 起）"),
        ("breadth_pct", "无全市场涨跌家数"),
        ("index_drawdown", "无全A指数日线（无法算距52周高点）"),
        ("concentration", "无个股成交额横截面"),
        ("turnover", "无全A成交额与自由流通市值"),
        ("fund_issuance", "无新成立基金发行份额"),
        ("bond_ret", "无债券指数/债券总财富指数"),
    ):
        inputs.reasons[key] = reason
    return inputs


# ---------------------------------------------------------------------------
# 标准化与打分：原文 p.4-5（扩展窗口 Z 值 → 经验分布函数 → [0,1]）
# ---------------------------------------------------------------------------


def _expanding_z(s: pd.Series, min_periods: int = 2) -> pd.Series:
    """扩展窗口 Z 值。

    min_periods 取 2：样本长度门槛统一放在后面的经验分布函数里，
    否则「Z 值等 36 个月、ECDF 再等 36 个月」，起点会被拖到第 6 年。
    """
    mean = s.expanding(min_periods=min_periods).mean()
    std = s.expanding(min_periods=min_periods).std(ddof=1)
    return (s - mean) / std.where(std > 0)


def _expanding_ecdf(s: pd.Series, min_periods: int = MIN_MONTHS) -> pd.Series:
    """历史经验分布函数映射到 [0,1]；只用当期及以前的值。"""
    arr = pd.to_numeric(s, errors="coerce").to_numpy(dtype="float64")
    out = np.full(len(arr), np.nan)
    seen = 0
    for i, value in enumerate(arr):
        if np.isnan(value):
            continue
        seen += 1
        if seen >= min_periods:
            hist = arr[: i + 1]
            hist = hist[~np.isnan(hist)]
            out[i] = float((hist <= value).mean())
    return pd.Series(out, index=s.index)


def _score(s: pd.Series, direction: int) -> pd.Series:
    rank = _expanding_ecdf(_expanding_z(s))
    return rank if direction > 0 else 1.0 - rank


def _rolling_detrend(s: pd.Series, window: int = DETREND_WINDOW) -> pd.Series:
    """原文 p.6-7：滚动 7 年剔趋势（残差 = 原始值 − 过去 84 个月滚动均值）。"""
    return s - s.rolling(window, min_periods=window).mean()


def _expanding_detrend(s: pd.Series, min_periods: int = MIN_MONTHS) -> pd.Series:
    """原文 p.5：扩展窗口剔趋势（残差 = 原始值 − 截至当月累计均值）。"""
    return s - s.expanding(min_periods=min_periods).mean()


def _annualized_vol(monthly_ret: pd.Series, window: int = VOL_WINDOW) -> pd.Series:
    return monthly_ret.rolling(window, min_periods=window).std(ddof=1) * np.sqrt(12.0) * 100.0


def _pit_align(values: pd.Series, release: pd.Series, calendar: pd.DatetimeIndex) -> pd.Series:
    """按「发布日」把低频值对齐到月历：t 月只用 release_date ≤ t 的最后一条。"""
    if values is None or release is None or len(values.dropna()) == 0:
        return pd.Series(np.nan, index=calendar)
    pairs = pd.DataFrame({"value": values, "release": pd.to_datetime(release)}).dropna()
    if pairs.empty:
        return pd.Series(np.nan, index=calendar)
    pairs = pairs.sort_values("release")
    out = pd.Series(np.nan, index=calendar, dtype=float)
    releases = pairs["release"].to_numpy()
    vals = pairs["value"].to_numpy(dtype="float64")
    for t in calendar:
        pos = np.searchsorted(releases, np.datetime64(t.to_datetime64()), side="right") - 1
        if pos >= 0:
            out.loc[t] = vals[pos]
    return out


def _nan(calendar: pd.DatetimeIndex) -> pd.Series:
    return pd.Series(np.nan, index=calendar, dtype=float)


def _breadth_signal(drawdown: pd.Series, breadth: pd.Series, calendar: pd.DatetimeIndex) -> pd.Series:
    """原文 p.8：方向×广度的条件触发，其余记 0.5。"""
    pct = _expanding_ecdf(_expanding_z(breadth.reindex(calendar)))
    dd = drawdown.reindex(calendar)
    out = pd.Series(np.nan, index=calendar, dtype=float)
    valid = dd.notna() & pct.notna()
    out[valid] = 0.5
    out[valid & (dd <= -0.10) & (pct >= 0.85)] = 1.0
    out[valid & (dd >= -0.05) & (pct <= 0.15)] = 0.0
    return out


# ---------------------------------------------------------------------------
# 14 项细分指标
# ---------------------------------------------------------------------------


def compute_indicators(inputs: RawInputs) -> dict[str, pd.Series]:
    """返回 key → 月度得分序列；不可算的指标返回整段 NaN（不是 0、不是 0.5）。"""
    cal = inputs.calendar

    def series(name: str) -> pd.Series | None:
        s = inputs.get(name)
        return None if s is None else s.reindex(cal)

    def pair(a: str, b: str) -> pd.Series | None:
        x, y = series(a), series(b)
        if x is None or y is None:
            return None
        return pd.concat([x.rename("x"), y.rename("y")], axis=1).dropna()

    out: dict[str, pd.Series] = {}

    # 维度一：估值（p.5-6）
    pe, gdp = series("pe_all_a"), series("gdp_yoy")
    out["v1_macro_pe_deviation"] = (
        _nan(cal) if pe is None or gdp is None else _score(pe - gdp, -1).reindex(cal)
    )
    mcap, gdp2 = series("total_mcap"), series("gdp_yoy")
    if mcap is None or gdp2 is None:
        out["v2_buffett"] = _nan(cal)
    else:
        ratio = (mcap / gdp2).replace([np.inf, -np.inf], np.nan)
        out["v2_buffett"] = _score(_expanding_detrend(ratio), -1).reindex(cal)
    pb = series("pb_median")
    out["v3_pb_median"] = _nan(cal) if pb is None else _score(pb, -1).reindex(cal)
    broken = series("broken_net")
    out["v4_broken_net"] = _nan(cal) if broken is None else _score(broken, 1).reindex(cal)

    # 维度二：股债比价（p.6-7），两条腿都必须滚动 84 月剔趋势
    y10 = series("cn10y")
    if pe is None or y10 is None:
        out["b1_erp_spread"] = _nan(cal)
    else:
        erp = 100.0 / pe.where(pe > 0) - y10
        out["b1_erp_spread"] = _score(_rolling_detrend(erp), 1).reindex(cal)
    dy = series("dy_all_a")
    if dy is None or y10 is None:
        out["b2_dy_spread"] = _nan(cal)
    else:
        out["b2_dy_spread"] = _score(_rolling_detrend(dy - y10), 1).reindex(cal)

    # 维度三：交易结构情绪（p.7-8），四条腿都是负向
    breadth, drawdown = series("breadth_pct"), series("index_drawdown")
    out["s1_breadth"] = (
        _nan(cal) if breadth is None or drawdown is None else _breadth_signal(drawdown, breadth, cal)
    )
    for key, input_key in (("s2_concentration", "concentration"), ("s3_turnover", "turnover"),
                           ("s4_fund_issuance", "fund_issuance")):
        s = series(input_key)
        out[key] = _nan(cal) if s is None else _score(s, -1).reindex(cal)

    # 维度四：杠杆（p.9-10）
    balance = series("margin_balance")
    if balance is None:
        out["l1_margin_yoy"] = _nan(cal)
    else:
        out["l1_margin_yoy"] = _score(balance.pct_change(12) * 100.0, -1).reindex(cal)
    guarantee = series("guarantee_ratio")
    out["l2_guarantee_ratio"] = _nan(cal) if guarantee is None else _score(guarantee, -1).reindex(cal)

    # 维度五：风险比价（p.10）——股票端必须是全A 口径，债券端必须是债券指数
    equity_ret = inputs.get("equity_ret_all_a")
    bond_ret = inputs.get("bond_ret")
    equity_vol = _annualized_vol(equity_ret) if equity_ret is not None else None
    bond_vol = _annualized_vol(bond_ret) if bond_ret is not None else None
    if equity_vol is None or bond_vol is None:
        out["r1_vol_spread"] = _nan(cal)
    else:
        spread = (equity_vol - bond_vol.reindex(equity_vol.index)).dropna()
        out["r1_vol_spread"] = _score(spread, 1).reindex(cal)
    out["r2_equity_vol_3y"] = _nan(cal) if equity_vol is None else _score(equity_vol, -1).reindex(cal)

    return {key: out[key].astype(float) for key in SPEC_BY_KEY}


def build_composite(scores: dict[str, pd.Series], cal: pd.DatetimeIndex) -> dict[str, Any]:
    """严格合成：维度内等权、五维各 20%；任何一层缺失都不做归一化。"""
    dim_scores: dict[str, pd.Series] = {}
    dim_status: dict[str, dict[str, Any]] = {}
    for dim in DIM_ORDER:
        keys = [item.key for item in SPEC if item.dim == dim]
        legs = {k: scores[k].reindex(cal) for k in keys}
        frame = pd.concat(legs, axis=1)
        # 维度内必须全部到场：缺一条就当维度缺失，而不是把剩下几条重新等权
        dim_scores[dim] = frame.mean(axis=1, skipna=False)
        dim_valid = dim_scores[dim].notna()
        dim_status[dim] = {
            "legs": keys,
            "available_legs": [k for k in keys if scores[k].notna().any()],
            "complete": bool(all(scores[k].reindex(cal).notna().all() for k in keys)) if keys else False,
            "months": int(dim_valid.sum()),
            "ratio": float(dim_valid.sum() / len(cal)) if len(cal) else 0.0,
            "first": str(dim_valid.idxmax().date()) if dim_valid.any() else None,
            "last": str(cal[dim_valid.to_numpy().nonzero()[0][-1]].date()) if dim_valid.any() else None,
        }

    dim_frame = pd.concat(dim_scores, axis=1)
    composite = (dim_frame * DIM_WEIGHT).sum(axis=1, skipna=False)
    coverage = dim_frame.notna().mul(DIM_WEIGHT).sum(axis=1)
    return {"dimensions": dim_scores, "composite": composite, "coverage": coverage, "dim_status": dim_status}


# ---------------------------------------------------------------------------
# 覆盖率、缺失区间与两套阈值基线
# ---------------------------------------------------------------------------


def _gaps(valid: pd.Series) -> list[dict[str, Any]]:
    """把连续缺失月合并成区间；短于 GAP_MIN_MONTHS 的不单列。"""
    out: list[dict[str, Any]] = []
    start = None
    prev = None
    for date, ok in valid.items():
        if not ok and start is None:
            start = date
        elif ok and start is not None:
            length = len(pd.date_range(start, prev, freq="ME"))
            if length >= GAP_MIN_MONTHS:
                out.append({"start": str(start.date()), "end": str(prev.date()), "months": length})
            start = None
        prev = date
    if start is not None and prev is not None:
        length = len(pd.date_range(start, prev, freq="ME"))
        if length >= GAP_MIN_MONTHS:
            out.append({"start": str(start.date()), "end": str(prev.date()), "months": length})
    return out


def coverage_table(scores: dict[str, pd.Series], cal: pd.DatetimeIndex) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for item in SPEC:
        s = scores[item.key].reindex(cal)
        valid = s.notna()
        total = int(len(cal))
        first = str(valid.idxmax().date()) if valid.any() else None
        last = str(cal[valid.to_numpy().nonzero()[0][-1]].date()) if valid.any() else None
        rows.append(
            {
                "key": item.key,
                "dim": item.dim,
                "name": item.name,
                "caliber": item.caliber,
                "page": item.page,
                "valid_months": int(valid.sum()),
                "total_months": total,
                "coverage": float(valid.sum() / total) if total else 0.0,
                "first": first,
                "last": last,
                "gaps": _gaps(valid),
                "reason": item.reason,
            }
        )
    return rows


def _forward_return(ret: pd.Series, horizon: int) -> pd.Series:
    idx = list(ret.index)
    values: dict[pd.Timestamp, float] = {}
    for i in range(len(idx)):
        if i + horizon < len(idx):
            window = ret.iloc[i + 1 : i + 1 + horizon]
            if window.notna().all():
                values[idx[i]] = float(np.prod(1.0 + window.to_numpy()) - 1.0)
    return pd.Series(values)


def _zone_stats(zone: pd.Series, ret: pd.Series, horizon: int) -> dict[str, Any]:
    fwd = _forward_return(ret, horizon)
    joined = pd.concat([zone.rename("zone"), fwd.rename("fwd")], axis=1, sort=False).dropna()
    if joined.empty:
        return {"count": 0}
    high = joined[joined["zone"] >= 0.75]["fwd"]
    low = joined[joined["zone"] <= 0.25]["fwd"]
    return {
        "count": int(len(joined)),
        "all_mean": float(joined["fwd"].mean()),
        "bottom_count": int(len(high)),
        "bottom_mean": float(high.mean()) if len(high) else None,
        "bottom_positive": float((high > 0).mean()) if len(high) else None,
        "top_count": int(len(low)),
        "top_mean": float(low.mean()) if len(low) else None,
        "top_positive": float((low > 0).mean()) if len(low) else None,
    }


def threshold_baselines(composite: pd.Series, ret: pd.Series) -> dict[str, Any]:
    """两套阈值：全样本 P25/P75（原文做法，含前视）与扩展窗口分位（实时可用）。"""
    valid = composite.dropna()
    result: dict[str, Any] = {
        "months": int(len(valid)),
        "first": str(valid.index.min().date()) if len(valid) else None,
        "last": str(valid.index.max().date()) if len(valid) else None,
        "in_sample": {"p25": None, "p75": None},
        "walk_forward": {},
        "zones": {},
    }
    if len(valid) < MIN_MONTHS:
        result["note"] = f"有效月份 {len(valid)} < {MIN_MONTHS}，两套阈值基线均不计算"
        return result

    p25, p75 = float(valid.quantile(0.25)), float(valid.quantile(0.75))
    result["in_sample"] = {"p25": p25, "p75": p75}
    zone_is = pd.Series(np.nan, index=valid.index)
    zone_is[valid >= p75] = 0.75
    zone_is[valid <= p25] = 0.25

    rank = _expanding_ecdf(valid)
    result["walk_forward"] = {
        "latest_rank": float(rank.dropna().iloc[-1]) if len(rank.dropna()) else None,
    }
    for horizon in HORIZONS:
        result["zones"][f"{horizon}m"] = {
            "in_sample_thresholds": _zone_stats(zone_is, ret, horizon),
            "walk_forward_rank": _zone_stats(rank, ret, horizon),
        }
    return result


# ---------------------------------------------------------------------------
# 入口
# ---------------------------------------------------------------------------


def run_odds_research(config: dict[str, Any], panels: Panels, store: Store) -> dict[str, Any]:
    inputs = load_inputs(store, panels)
    scores = compute_indicators(inputs)
    cal = inputs.calendar
    built = build_composite(scores, cal)
    rows = coverage_table(scores, cal)

    ret = panels.ret["cs:000300"].dropna() if "cs:000300" in getattr(panels.ret, "columns", []) else pd.Series(dtype=float)
    baselines = threshold_baselines(built["composite"], ret)

    exact = [r for r in rows if r["caliber"] == "exact" and r["valid_months"] > 0]
    missing = [r for r in rows if r["caliber"] == "missing" or r["valid_months"] == 0]
    composite_valid = built["composite"].dropna()
    coverage_latest = float(built["coverage"].dropna().iloc[-1]) if len(built["coverage"].dropna()) else 0.0

    payload = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "data_as_of": str(panels.all_dates.max().date()),
        "config_version": str(config.get("meta", {}).get("version", "")),
        "caliber": "strict-replication",
        "note": (
            "严格口径复刻：缺数据的指标返回 NaN，不用代理填充；代理版本见 odds_proxy.py。"
            "合成读数只在五维全部到场时才有值，覆盖率不参与归一化。"
        ),
        "spec": [item.__dict__ for item in SPEC],
        "coverage": {
            "indicators_total": len(SPEC),
            "exact": len(exact),
            "missing": len(missing),
            "exact_keys": [r["key"] for r in exact],
            "missing_keys": [r["key"] for r in missing],
            "composite_latest": coverage_latest,
            "rows": rows,
        },
        "evaluation_window": {
            "composite_months": int(len(composite_valid)),
            "truncated_start": str(composite_valid.index.min().date()) if len(composite_valid) else None,
            "truncated_end": str(composite_valid.index.max().date()) if len(composite_valid) else None,
            "panel_start": str(cal.min().date()) if len(cal) else None,
            "panel_end": str(cal.max().date()) if len(cal) else None,
        },
        "dimensions": built["dim_status"],
        "baselines": baselines,
        "input_reasons": inputs.reasons,
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "odds_research.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (OUT_DIR / "odds_research.md").write_text(_render(payload), encoding="utf-8")
    return payload


def _pct(x: Any, digits: int = 2) -> str:
    return "—" if x is None else f"{float(x) * 100:.{digits}f}%"


def _render(payload: dict[str, Any]) -> str:
    cov = payload["coverage"]
    win = payload["evaluation_window"]
    lines = [
        "# 综合赔率指标：严格口径复刻",
        "",
        f"- 生成时间：{payload['generated_at']}；数据截止：{payload['data_as_of']}",
        f"- 细分指标：{cov['indicators_total']} 项；原文口径 {cov['exact']}、缺数据 {cov['missing']}",
        f"- 合成读数覆盖率（最新）：{cov['composite_latest']:.0%}",
        f"- 评估窗口（按真实可得数据截断）：{win['truncated_start'] or '—'} ~ {win['truncated_end'] or '—'}"
        f"（{win['composite_months']} 个月）；面板区间 {win['panel_start'] or '—'} ~ {win['panel_end'] or '—'}",
        "- 口径说明：缺数据的指标返回 NaN，不做代理填充、不做维度归一化；代理版本在 `odds_proxy.py`，单独产物。",
        "",
        "## 1. 14 项细分指标规格与覆盖",
        "",
        "| # | 细分指标 | 维度 | 方向 | 频率 | 原文页 | 口径 | 有效月 | 覆盖率 | 首末有效 | 缺失区间 |",
        "|---|---|---|---|---|---|---|---:|---:|---|---|",
    ]
    for i, row in enumerate(cov["rows"], 1):
        direction = "+" if SPEC_BY_KEY[row["key"]].direction > 0 else "−"
        span = f"{row['first'] or '—'} ~ {row['last'] or '—'}"
        gaps = "；".join(f"{g['start']}~{g['end']}({g['months']}月)" for g in row["gaps"]) or "—"
        lines.append(
            f"| {i} | {row['name']} | {row['dim']} | {direction} | {SPEC_BY_KEY[row['key']].frequency} | "
            f"{row['page']} | {CALIBER_LABEL[row['caliber']]} | {row['valid_months']}/{row['total_months']} | "
            f"{row['coverage']:.0%} | {span} | {gaps} |"
        )

    lines += ["", "## 2. 缺失原因", ""]
    for row in cov["rows"]:
        if row["caliber"] != "exact" or row["valid_months"] == 0:
            lines.append(f"- **{row['name']}**（{CALIBER_LABEL[row['caliber']]}）：{row['reason'] or '—'}")

    lines += ["", "## 3. 维度状态", ""]
    lines += ["| 维度 | 可得腿 | 有效月 | 覆盖 | 首末有效 | 全区间完整 |", "|---|---|---:|---:|---|---|"]
    for dim, status in payload["dimensions"].items():
        got = len(status["available_legs"])
        legs = len(status["legs"])
        span = f"{status['first'] or '—'} ~ {status['last'] or '—'}"
        lines.append(
            f"| {DIM_LABEL.get(dim, dim)} | {got}/{legs} | {status['months']} | {status['ratio']:.0%} | "
            f"{span} | {'是' if status['complete'] else '否'} |"
        )

    lines += ["", "## 4. 阈值基线", ""]
    b = payload["baselines"]
    if b.get("months", 0) < MIN_MONTHS:
        lines.append(f"- {b.get('note', '有效样本不足，未计算')}。")
    else:
        lines += [
            f"- 有效月份 {b['months']}（{b['first']} ~ {b['last']}）",
            f"- 全样本 P25/P75：{b['in_sample']['p25']:.4f} / {b['in_sample']['p75']:.4f}（原文做法，含前视偏差）",
            f"- 走步分位最新读数：{'—' if b['walk_forward']['latest_rank'] is None else f"{b['walk_forward']['latest_rank']:.0%}"}",
            "",
            "| 持有期 | 阈值口径 | 底部区样本 | 底部区均值 | 底部区胜率 | 顶部区样本 | 顶部区均值 | 顶部区胜率 | 全样本均值 |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for horizon, block in b["zones"].items():
            for mode, title in (("in_sample_thresholds", "全样本 P25/P75"), ("walk_forward_rank", "走步分位")):
                stats = block[mode]
                lines.append(
                    "| "
                    + " | ".join(
                        [
                            horizon,
                            title,
                            str(stats.get("bottom_count", 0)),
                            _pct(stats.get("bottom_mean")),
                            _pct(stats.get("bottom_positive"), 0),
                            str(stats.get("top_count", 0)),
                            _pct(stats.get("top_mean")),
                            _pct(stats.get("top_positive"), 0),
                            _pct(stats.get("all_mean")),
                        ]
                    )
                    + " |"
                )
        lines += [
            "",
            "- 重叠样本提示：12/24 个月持有期的相邻观测高度重叠，上表均值不能当独立样本做显著性判断。",
        ]

    lines += ["", "## 5. 使用方式", ""]
    lines += [
        "1. 覆盖率 < 100% 时，合成读数**不存在**（不是「偏低」），不得用部分维度推断结论；",
        "2. 补齐数据后重跑本命令，先看覆盖率变化，再看读数变化；",
        "3. 任何进入正式配置的改动都必须另行评审并更新配置版本。",
        "",
    ]
    return "\n".join(lines) + "\n"
