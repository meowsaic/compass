"""广发宏观「综合赔率」指标：14 项细分指标的复刻骨架。

对应文献：广发证券宏观《广发宏观综合赔率指标的构建：宏观量化择时系列》
（陈礼清，郭磊宏观茶座，2026-12-14；下文「原文」均指该文，页码为 PDF 页）。

两条口径，边界写死在代码里：

- `point_in_time`（默认，唯一可评估口径）：任何阈值、标准化、权重、对齐都只用
  决策日及之前可得的数据。有发布日的按发布日（`_pit_align`），没有发布日的按
  保守滞后（`LAG_DAYS`）推迟可用日，再 asof 到月末；禁止把未来数据回填到历史。
- `article_replication`（仅作基线对照）：原文用全样本 P25/P75 分区。**含前视偏差，
  不可用于评估、选参或对外结论**；只有显式传 `mode="article_replication"` 才会计算，
  产物标题与字段都带警告。

数据缺失的指标一律返回整段 NaN 并给出原因，不用代理冒名；代理版本在 `odds_proxy.py`。
"""

from __future__ import annotations

import bisect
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

MODE_PIT = "point_in_time"
MODE_ARTICLE = "article_replication"
MODES = (MODE_PIT, MODE_ARTICLE)

HORIZONS = (6, 12, 24)
DIM_WEIGHT = 0.20  # 原文：五维各 20%（固定，不参与拟合）
GAP_MIN_MONTHS = 3  # 缺失区间短于 3 个月不单列

# 实现参数：允许调整，但只影响「算得准不准」，不影响「哪个月算底部」
PARAMS: dict[str, int] = {
    "min_months": 36,  # 扩展窗口最少样本
    "detrend_window": 84,  # 原文：滚动 7 年剔趋势
    "vol_window": 36,  # 原文：3Y 年化波动率
}
# 敏感性网格：只记录读数稳定性，不喂收益，避免为命中率调参
PARAM_GRID: dict[str, list[int]] = {
    "min_months": [24, 36, 48],
    "detrend_window": [60, 84, 120],
}

# 频率换算：原文窗口以月为单位（36 月=3 年、84 月=7 年），周频按 52/12 周/月、
# 日频按 21 交易日/月等价换算；年化因子、同比期数、前瞻持有期同步切换。
FREQ_MONTHLY = "monthly"
FREQ_WEEKLY = "weekly"
FREQ_DAILY = "daily"
FREQ_SCALE = {FREQ_MONTHLY: 1.0, FREQ_WEEKLY: 52.0 / 12.0, FREQ_DAILY: 21.0}
FREQ_ANNUALIZE = {FREQ_MONTHLY: 12, FREQ_WEEKLY: 52, FREQ_DAILY: 252}
FREQ_YOY = {FREQ_MONTHLY: 12, FREQ_WEEKLY: 52, FREQ_DAILY: 252}
FREQS = (FREQ_MONTHLY, FREQ_WEEKLY, FREQ_DAILY)
# 前瞻持有期：6/12/24 个月在周/日频下换算为对应期数
FREQ_HORIZONS: dict[str, dict[str, int]] = {
    FREQ_MONTHLY: {"6m": 6, "12m": 12, "24m": 24},
    FREQ_WEEKLY: {"6m": 26, "12m": 52, "24m": 104},
    FREQ_DAILY: {"6m": 126, "12m": 252, "24m": 504},
}
PARAM_LABEL = {
    "min_months": "最小样本(月)",
    "detrend_window": "剔趋势窗口(月)",
    "vol_window": "波动窗口(月)",
}

# 没有发布日字段时的保守滞后（自然日）。取值原则：取公开披露规则的上限，宁晚不早。
LAG_DAYS: dict[str, int] = {
    "cn10y": 0,  # 收盘即有
    "margin_balance": 1,  # 交易所两融 T+1
    "guarantee_ratio": 1,
    "total_mcap": 0,  # 已按 market_monthly.release_date 对齐，不再叠加滞后
    "pb_median": 0,  # 乐咕月末值，收盘后更新
    "broken_net": 1,
    "dy_all_a": 1,
    "breadth_pct": 1,
    "index_drawdown": 0,  # 收盘价即可算
    "concentration": 1,
    "turnover": 0,  # 已按 market_monthly.release_date 对齐
    "fund_issuance": 1,  # 成立日当晚可观测
    "equity_ret_all_a": 0,
    "bond_ret": 1,
    # 新增输入：全A指数、乐咕估值、GDP（GDP 走 release_date，不靠滞后）
    "pe_all_a": 0,
    "pe_all_a_index": 0,
    "amount_all_a": 0,
    "gdp_yoy": 0,
    "gdp_ttm": 0,
}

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
        caliber="proxy",
        repo_source="乐咕全A PE-TTM 中位数（2005-）＋ 国家统计局名义 GDP 同比（2006-）",
        reason="PE 取全A中位数而非万得全A整体法（整体法 2011-06 才可回补，样本不足）；名义GDP由单季现价差分计算，发布日按季后20天保守规则",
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
        caliber="proxy",
        repo_source="沪深两市月度市价总值（2008-）＋ 名义 GDP TTM",
        reason="总市值为沪深合计、不含北交所，且是含限售的市价总值；月报滞后约1个月，按 release_date 对齐",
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
        caliber="exact",
        repo_source="乐咕全A个股 PB 中位数（2005-，日频/月末）",
        reason="与原文同为全A个股 PB 横截面中位数；数据源非 WIND，但口径同义",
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
        caliber="exact",
        repo_source="乐咕全A破净率（2005-，日频）",
        reason="PB<1 个股数/全部A股数，与原文同义；只取 2005 以来日频聚合值",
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
        caliber="proxy",
        repo_source="乐咕全A PE-TTM 中位数（2005-）＋ 10Y 国债",
        reason="PE 为中位数口径、非万得全A整体法，ERP 水平不可与原文比较；滚动 84 月剔趋势后只比时序位置",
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
        caliber="exact",
        repo_source="乐咕全A股息率（2005-，日频）＋ 10Y 国债",
        reason="全A近12个月股息率口径与原文一致；日频取月末值，滚动 84 月剔趋势",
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
        caliber="exact",
        repo_source="全市场快照（实时）＋ 逐股日K历史回补（近 N 年，存续股票）",
        reason="历史段按当前存续股票回补，存在幸存者偏差；实时快照为全市场口径，二者不混用",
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
        caliber="proxy",
        repo_source="全市场快照（实时）＋ 逐股日K历史回补（成交额为量×收盘价近似）",
        reason="原文未给集中度公式，本仓库固定为「成交额前5%个股占比」；历史段回补有幸存者偏差",
    ),
    Indicator(
        key="s3_turnover",
        dim="sentiment",
        name="换手率",
        formula="全A成交额 / 流通（或市价）市值；月频=月成交额/月市值，日频=21日滚动成交额/流通市值",
        direction=-1,
        frequency="日→月",
        source="原文：WIND；交易所月报与全市场快照可部分替代",
        release_lag="月报滞后约1个月；日频快照 T+1",
        page="p.2 摘要第六、p.7-8",
        caliber="proxy",
        repo_source="月频：沪深股市月报（月成交额/市价总值）；日频：全市场快照 21 日滚动成交额/流通市值",
        reason="分母非自由流通市值，换手率水平偏低；月频与日频量纲已对齐（均为月度换手率）",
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
        caliber="proxy",
        repo_source="东财 F10 逐只成立日期/规模（全历史回补，按基金全称去重）+ 东财新成立基金（近三年增量）",
        reason="权益类=股票型+混合型；历史由 F10 逐只回补，同一基金 A/C 多份额按全称去重为基金口径",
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
        caliber="proxy",
        repo_source="中证全指（000985）＋ 中债-新综合指数",
        reason="股票端为中证全指、非万得全A；债券端为中债-新综合财富指数（原文未指明债券标的）",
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
        caliber="proxy",
        repo_source="中证全指（000985）日收益",
        reason="原文未指明指数；中证全指是现有可回补的全A口径，与万得全A仍有差异，只在时序分位上使用",
    ),
)

SPEC_BY_KEY = {item.key: item for item in SPEC}
# 口径分级：
# - exact：指标定义与原文一致（数据源可以不同，但口径同义，如全A个股 PB 中位数）；
# - proxy：定义或口径有实质差异（PE 中位数 vs 整体法、市价总值 vs 自由流通市值、
#   指数替代等），读数**不可与原文数值直接比较**，只用于时序位置判断；
# - missing：无可用数据。
CALIBER_LABEL = {"exact": "同口径", "proxy": "口径近似", "missing": "缺数据"}


# ---------------------------------------------------------------------------
# 前视风险审计：逐项登记「风险 / 修复 / 残留」
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LookAheadRisk:
    scope: str  # 指标 key，或 "*" 表示全局
    risk: str
    mitigation: str
    residual: str  # 已消除 / 依赖保守滞后 / 仍不可用


AUDIT: tuple[LookAheadRisk, ...] = (
    LookAheadRisk(
        "*",
        "全样本分位/标准化：用整段历史算均值、标准差、分位",
        "细分指标一律扩展窗口：`_expanding_z` + `_expanding_ecdf`，t 时只用 ≤t 的观测；"
        "分区阈值默认走 `pit_thresholds`（扩展分位）",
        "已消除",
    ),
    LookAheadRisk(
        "*",
        "winsorization / 去极值：若用全样本分位截尾会带入未来信息",
        "本实现不做 winsorization；极端值只通过经验分布函数的秩位置体现",
        "已消除",
    ),
    LookAheadRisk(
        "*",
        "全样本权重拟合",
        "五维权重固定 20%、维度内等权，不拟合；参数敏感性只调窗口，不调权重",
        "已消除",
    ),
    LookAheadRisk(
        "*",
        "分区阈值用全样本 P25/P75（原文做法）",
        "默认不计算；仅 `mode=article_replication` 时生成，字段带 "
        "`lookahead_warning`，且不参与任何评估结论（默认路径已消除）",
        "已消除",
    ),
    LookAheadRisk(
        "*",
        "再平衡时点：信号与收益窗口重叠",
        "信号取 t 时可得值，前瞻收益取 t→t+h；重叠样本另行标注，并给出块自举 p 值",
        "已消除（块自举已实现；仍属描述性统计）",
    ),
    LookAheadRisk(
        "v1_macro_pe_deviation",
        "GDP 属修订数据：初值、核实值、最终值不同",
        "GDP 按 release_date（季度末+20天保守规则）对齐；PE 取乐咕全A中位数，月末 PIT",
        "依赖保守滞后（发布日按季度末+20天规则，非官方日历）",
    ),
    LookAheadRisk(
        "v2_buffett",
        "GDP 修订 + 总市值口径（含限售）随披露变化",
        "GDP 同 v1；总市值按 market_monthly.release_date（月末+35天）对齐",
        "依赖保守滞后（月报月末+35天）；总市值含限售",
    ),
    LookAheadRisk(
        "v3_pb_median",
        "横截面指标若只取当前快照回填，会引入幸存者偏差",
        "使用乐咕按历史逐日统计的全A中位数（非今日快照回填），不自行重建截面",
        "已消除（数据源为历史统计值）",
    ),
    LookAheadRisk(
        "v4_broken_net",
        "同上（PB 横截面）",
        "同上：使用乐咕历史破净率统计，不用今日快照回填",
        "已消除（数据源为历史统计值）",
    ),
    LookAheadRisk(
        "b1_erp_spread",
        "84 个月滚动均值若用居中窗口会看未来",
        "`_rolling_detrend` 用尾部窗口（`rolling` 默认右对齐），t 时只用 t-83…t",
        "已消除（窗口内需满 84 个月，前 7 年不可用）",
    ),
    LookAheadRisk(
        "b2_dy_spread",
        "同上 + 股息率按年度披露、有滞后",
        "滚动尾部窗口 + 保守滞后 1 天；全A股息率口径已确认",
        "已消除（口径近似已登记）",
    ),
    LookAheadRisk(
        "s1_breadth",
        "52 周高点若含未来数据、或宽度分位用全样本",
        "52 周高点只用 t 及以前收盘；宽度分位走扩展窗口；宽度用全市场快照聚合，历史段用逐股日K回补",
        "已消除（历史回补为当前存续股票口径，存在幸存者偏差）",
    ),
    LookAheadRisk(
        "s2_concentration",
        "横截面成交额只有当前快照",
        "实时快照优先；历史段用逐股日K聚合回补（成交额前 5% 占比）",
        "已消除（历史回补为当前存续股票口径，存在幸存者偏差）",
    ),
    LookAheadRisk(
        "s3_turnover",
        "月报滞后 1 个月，若按所属月入库会提前使用",
        "按 release_date（月末+35天）对齐，不用所属月",
        "已消除（按 release_date 对齐；口径为市价总值）",
    ),
    LookAheadRisk(
        "s4_fund_issuance",
        "幸存者偏差：只用今天存续的基金回看会高估历史发行",
        "F10 逐只取成立日期/规模并按基金全称去重，保留全历史；日常增量仍走成立日接口",
        "已消除（F10 仅能覆盖仍在库基金，历史早期可能漏掉已清盘基金）",
    ),
    LookAheadRisk(
        "l1_margin_yoy",
        "两融 T+1 披露；口径扩容处同比跳变",
        "按 1 天保守滞后；口径断点（2010/2014/2023）单独登记，不跨断点解读同比",
        "依赖保守滞后",
    ),
    LookAheadRisk(
        "l2_guarantee_ratio",
        "两融 T+1 披露",
        "按 1 天保守滞后",
        "依赖保守滞后",
    ),
    LookAheadRisk(
        "r1_vol_spread",
        "滚动波动率若用居中窗口会看未来",
        "尾部 36 个月窗口；债券端用中债-新综合指数收益（不用收益率变动冒名）",
        "已消除（尾部窗口；指数口径近似已登记）",
    ),
    LookAheadRisk(
        "r2_equity_vol_3y",
        "同上 + 指数口径（全A vs 沪深300）",
        "尾部窗口；股票端固定中证全指（全A口径）",
        "已消除（口径近似已登记）",
    ),
)


# ---------------------------------------------------------------------------
# 输入容器：把「数据是否可得」与「怎么算」分开
# ---------------------------------------------------------------------------


@dataclass
class RawInputs:
    """复刻所需的原始序列；缺失项保持 None，绝不在这里做任何填充或替代。"""

    calendar: pd.DatetimeIndex
    series: dict[str, pd.Series | None] = field(default_factory=dict)
    reasons: dict[str, str] = field(default_factory=dict)
    pit: dict[str, str] = field(default_factory=dict)  # 每项的时点处理说明

    def get(self, key: str) -> pd.Series | None:
        value = self.series.get(key)
        if value is None or len(value.dropna()) == 0:
            return None
        return value


def _monthly_index(panels: Panels) -> pd.DatetimeIndex:
    idx = pd.DatetimeIndex(pd.to_datetime(list(panels.all_dates)))
    return idx.sort_values().unique()


def _daily_index(store: Store, panels: Panels) -> pd.DatetimeIndex:
    """日频日历：中证全指（000985）的交易日；缺失时回退面板月历。"""
    equity = store.market.load_frame("cs_index_long", ref="000985")
    if equity is not None and not equity.empty:
        return pd.DatetimeIndex(pd.to_datetime(equity.index)).sort_values().unique()
    return _monthly_index(panels)


def _weekly_index(store: Store, panels: Panels) -> pd.DatetimeIndex:
    """周频日历：每个自然周最后一个交易日（W-FRI）；缺失时回退日频日历。"""
    daily = pd.DatetimeIndex(_daily_index(store, panels)).sort_values().unique()
    if len(daily) == 0:
        return daily
    s = pd.Series(daily, index=daily)
    last = s.groupby(s.index.to_period("W-FRI")).max().sort_values()
    return pd.DatetimeIndex(last.to_numpy()).unique()


def _bucket_align(
    raw: pd.Series | None,
    calendar: pd.DatetimeIndex,
    *,
    lag_days: int = 0,
    agg: str = "last",
) -> pd.Series:
    """把原始观测按「可用日」落到目标日历的区间里（PIT 对齐）。

    - 观测日 + lag_days 得到可用日；可用日落在 (上一个日历日, 当日历日] 内即计入；
    - `last` 取区间内最后一个观测，`mean` 取均值，`sum` 求和；
    - 日历日开始前没有观测返回 NaN，不做前向填充到更早日期。
    """
    out = pd.Series(np.nan, index=calendar, dtype=float)
    if raw is None or len(raw) == 0 or len(calendar) == 0:
        return out
    s = pd.to_numeric(raw, errors="coerce").dropna()
    if s.empty:
        return out
    s = s.copy()
    s.index = pd.to_datetime(s.index)
    s = s.sort_index()
    avail = s.index + pd.Timedelta(days=int(lag_days))
    pos = calendar.searchsorted(avail, side="left")
    mask = pos < len(calendar)
    if not mask.any():
        return out
    pos = pos[mask]
    vals = s.to_numpy(dtype=float)[mask]
    if agg == "sum":
        grouped = pd.Series(vals).groupby(pos).sum()
        out.iloc[grouped.index.to_numpy()] = grouped.to_numpy()
    elif agg == "mean":
        grouped = pd.Series(vals).groupby(pos).mean()
        out.iloc[grouped.index.to_numpy()] = grouped.to_numpy()
    else:
        out.iloc[pos] = vals
    return out


def _compound_bucket(
    raw_ret: pd.Series | None,
    calendar: pd.DatetimeIndex,
    *,
    lag_days: int = 0,
) -> pd.Series:
    """把高频收益按可用日复利到目标日历区间（如日收益→周收益/月收益）。"""
    out = pd.Series(np.nan, index=calendar, dtype=float)
    if raw_ret is None or len(raw_ret) == 0 or len(calendar) == 0:
        return out
    s = pd.to_numeric(raw_ret, errors="coerce").dropna()
    if s.empty:
        return out
    s = s.copy()
    s.index = pd.to_datetime(s.index)
    s = s.sort_index()
    avail = s.index + pd.Timedelta(days=int(lag_days))
    pos = calendar.searchsorted(avail, side="left")
    mask = pos < len(calendar)
    if not mask.any():
        return out
    pos = pos[mask]
    vals = (1.0 + s.to_numpy(dtype=float)[mask])
    grouped = pd.Series(vals).groupby(pos).prod() - 1.0
    out.iloc[grouped.index.to_numpy()] = grouped.to_numpy()
    return out


def _flow_rolling(
    raw: pd.Series | None,
    calendar: pd.DatetimeIndex,
    *,
    lag_days: int,
    window: int,
    release_dates: pd.Series | None = None,
) -> pd.Series:
    """日频流量（基金发行）按可用日归集后做滚动求和，抑制单日脉冲。

    数据覆盖开始前保持 NaN；覆盖期内无成立的日期按 0 计。
    """
    out = pd.Series(np.nan, index=calendar, dtype=float)
    if raw is None or len(raw) == 0 or len(calendar) == 0:
        return out
    s = pd.to_numeric(raw, errors="coerce").dropna()
    if s.empty:
        return out
    s = s.copy()
    s.index = pd.to_datetime(s.index)
    s = s.sort_index()
    if release_dates is not None:
        rel = pd.to_datetime(release_dates, errors="coerce")
        rel = rel.reindex(s.index)
        avail = rel.fillna(s.index + pd.Timedelta(days=int(lag_days)))
    else:
        avail = s.index + pd.Timedelta(days=int(lag_days))
    # 早于日历起点的历史流量不并入第一个日历点，避免把多年流量堆到首期
    keep_start = pd.DatetimeIndex(avail) >= calendar[0]
    if not keep_start.any():
        return out
    s = s[keep_start]
    avail = pd.DatetimeIndex(avail)[keep_start]
    pos = calendar.searchsorted(pd.DatetimeIndex(avail), side="left")
    mask = pos < len(calendar)
    if not mask.any():
        return out
    pos = pos[mask]
    vals = s.to_numpy(dtype=float)[mask]
    grouped = pd.Series(vals).groupby(pos).sum()
    base = pd.Series(0.0, index=calendar, dtype=float)
    base.iloc[: int(pos.min())] = np.nan
    base.iloc[grouped.index.to_numpy()] = grouped.to_numpy()
    return base.rolling(window, min_periods=window).sum()


def _daily_series(frame: pd.DataFrame, column: str) -> pd.Series:
    """取日频原序列（date → value），不做任何聚合。"""
    if frame is None or frame.empty or column not in frame.columns:
        return pd.Series(dtype=float)
    index = pd.to_datetime(frame["date"] if "date" in frame.columns else frame.index)
    values = pd.to_numeric(frame[column], errors="coerce")
    return pd.Series(values.to_numpy(), index=pd.DatetimeIndex(index)).dropna().sort_index()


def _frame_series(frame: pd.DataFrame | None, column: str) -> pd.Series:
    """从 load_frame 的索引/列结构里取原始序列（date → value）。"""
    if frame is None or frame.empty or column not in frame.columns:
        return pd.Series(dtype=float)
    work = frame.reset_index()
    date_col = "date" if "date" in work.columns else work.columns[0]
    values = pd.to_numeric(work[column], errors="coerce")
    index = pd.to_datetime(work[date_col], errors="coerce")
    out = pd.Series(values.to_numpy(), index=pd.DatetimeIndex(index)).dropna().sort_index()
    return out[~out.index.duplicated(keep="last")]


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


def _monthly_sum(frame: pd.DataFrame, column: str) -> pd.Series:
    """日频流量（成交额）按自然月求和；只累加非空观测。"""
    if frame is None or frame.empty or column not in frame.columns:
        return pd.Series(dtype=float)
    work = pd.DataFrame(
        {
            "_date": pd.to_datetime(frame["date"] if "date" in frame.columns else frame.index),
            "_v": pd.to_numeric(frame[column], errors="coerce"),
        }
    ).dropna(subset=["_date", "_v"])
    if work.empty:
        return pd.Series(dtype=float)
    out = work.groupby(pd.Grouper(key="_date", freq="ME"))["_v"].sum()
    out.index = out.index.to_period("M").to_timestamp("M")
    return out


def _monthly_compound(raw: pd.Series) -> pd.Series:
    """日频收益率按自然月复利；缺失日不参与，整月无观测则 NaN。"""
    s = pd.to_numeric(raw, errors="coerce").dropna()
    if s.empty:
        return s
    s = s.copy()
    s.index = pd.to_datetime(s.index)
    out = (1.0 + s).resample("ME").prod(min_count=1) - 1.0
    out.index = out.index.to_period("M").to_timestamp("M")
    return out


def _apply_lag(s: pd.Series, days: int) -> pd.Series:
    """把观测的「可用日」整体推迟：值重新打上可用日索引。"""
    if s is None or s.empty or days <= 0:
        return s
    out = s.copy()
    out.index = pd.to_datetime(out.index) + pd.Timedelta(days=int(days))
    return out.sort_index()


def _asof_to_calendar(s: pd.Series | None, calendar: pd.DatetimeIndex) -> pd.Series | None:
    """按可用日 asof 到月末：t 月只取可用日 ≤ t 的值；无值则 NaN。"""
    if s is None or s.empty:
        return None
    return s.sort_index().reindex(calendar, method="ffill")


def _pit_series(s: pd.Series | None, calendar: pd.DatetimeIndex, key: str) -> pd.Series | None:
    """统一入口：先按保守滞后推迟可用日，再 asof 到月末。"""
    if s is None or s.empty:
        return None
    return _asof_to_calendar(_apply_lag(s, LAG_DAYS.get(key, 1)), calendar)


def load_inputs(
    store: Store,
    panels: Panels,
    data_dir: str | None = None,
    *,
    freq: str = FREQ_MONTHLY,
) -> RawInputs:
    """按数据集逐个探测；缺失即记原因，不做跨源临时替代。

    月频走原文口径的月末对齐；周频/日频走「可用日分桶」：日频源按滞后落到
    周/日区间，低频源（GDP/月报/PE 中位数）按发布日 asof，基金发行按成立日
    明细做滚动 1 个月求和（周频 4 周、日频 21 交易日），避免月频滞后。
    """
    if freq not in FREQS:
        raise ValueError(f"未知频率 {freq!r}，只允许 {FREQS}")
    if freq != FREQ_MONTHLY:
        return _load_high_freq_inputs(store, panels, freq, data_dir=data_dir)
    return _load_monthly_inputs(store, panels, data_dir=data_dir)


def _load_high_freq_inputs(
    store: Store,
    panels: Panels,
    freq: str,
    *,
    data_dir: str | None = None,
) -> RawInputs:
    """周频/日频输入：全部按「t 时可得」落到目标日历。"""
    daily = freq == FREQ_DAILY
    calendar = _daily_index(store, panels) if daily else _weekly_index(store, panels)
    inputs = RawInputs(calendar=calendar)
    unit = "交易日" if daily else "周"
    flow_window = 21 if daily else 4

    def set_level(key: str, raw: pd.Series | None, *, lag: int | None = None, agg: str = "last") -> None:
        if raw is None or len(raw) == 0:
            return
        lag_days = LAG_DAYS.get(key, 1) if lag is None else lag
        aligned = _bucket_align(raw, calendar, lag_days=lag_days, agg=agg).ffill()
        if aligned.notna().any():
            inputs.series[key] = aligned
            inputs.reasons.pop(key, None)

    # 10Y 国债
    treasury = panels.treasury.copy() if panels.treasury is not None else pd.DataFrame()
    if not treasury.empty and "cn10y" in treasury.columns:
        treasury["date"] = pd.to_datetime(treasury["date"])
        raw = pd.Series(
            pd.to_numeric(treasury["cn10y"], errors="coerce").to_numpy(),
            index=pd.DatetimeIndex(treasury["date"]),
        ).dropna()
        set_level("cn10y", raw, lag=0)
        inputs.pit["cn10y"] = f"T+0，按可用日对齐到{unit}"
    else:
        inputs.reasons["cn10y"] = "panels.treasury 缺 cn10y"

    # 两融（日频，2012-09 起；更早仅融资融券余额回补）
    margin = store.market.load_frame("margin", "")
    if not margin.empty:
        set_level("margin_balance", _frame_series(margin, "margin_balance"), lag=1)
        set_level("guarantee_ratio", _frame_series(margin, "avg_guarantee_ratio"), lag=1)
        inputs.pit["margin_balance"] = f"交易所 T+1，按可用日对齐到{unit}"
        inputs.pit["guarantee_ratio"] = f"交易所 T+1，按可用日对齐到{unit}"
    else:
        inputs.reasons["margin_balance"] = "margin 数据集为空"
        inputs.reasons["guarantee_ratio"] = "margin 数据集为空"

    # 全A 指数（中证全指 000985）
    equity = store.market.load_frame("cs_index_long", ref="000985")
    if equity.empty:
        for key in ("equity_ret_all_a", "index_drawdown"):
            inputs.reasons[key] = "cs_index_long/000985 为空"
    else:
        close = _frame_series(equity, "close")
        if len(close) > 0:
            drawdown = close / close.rolling(252, min_periods=252).max() - 1.0
            set_level("index_drawdown", drawdown, lag=0)
            rets = close.pct_change()
            if daily:
                aligned_ret = _bucket_align(rets, calendar, lag_days=0, agg="last")
            else:
                aligned_ret = _compound_bucket(rets, calendar, lag_days=0)
            inputs.series["equity_ret_all_a"] = aligned_ret
            inputs.pit["equity_ret_all_a"] = "日收益" if daily else "日收益按周复利"
            inputs.pit["index_drawdown"] = "收盘价滚动252日高点，T+0"
            inputs.reasons.pop("equity_ret_all_a", None)
            inputs.reasons.pop("index_drawdown", None)
        amount = _frame_series(equity, "amount")
        if len(amount) > 0:
            inputs.series["amount_all_a"] = _bucket_align(
                amount, calendar, lag_days=0, agg="last" if daily else "sum"
            )
            inputs.pit["amount_all_a"] = "日成交额" if daily else "日成交额按周求和"
        pe_index = _frame_series(equity, "pe")
        if len(pe_index) > 0:
            set_level("pe_all_a_index", pe_index, lag=0)

    # 乐咕全A估值：PE/PB 中位数为月频，按可用日 asof；破净率/股息率为日频
    lg = store.market.load_frame("lg_valuation", ref="all_a")
    if lg.empty:
        for key in ("pb_median", "broken_net", "dy_all_a", "pe_all_a"):
            inputs.reasons[key] = "lg_valuation/all_a 为空"
    else:
        set_level("pe_all_a", _frame_series(lg, "pe_ttm_median"), lag=0)
        set_level("pb_median", _frame_series(lg, "pb_median"), lag=0)
        broken = _frame_series(lg, "broken_net_ratio") * 100.0
        set_level("broken_net", broken, lag=1)
        set_level("dy_all_a", _frame_series(lg, "dy"), lag=1)
        for key in ("pe_all_a", "pb_median", "broken_net", "dy_all_a"):
            if key in inputs.series:
                inputs.reasons.pop(key, None)
                inputs.pit[key] = (
                    "月频值按发布日 asof 到" + unit if key in ("pe_all_a", "pb_median")
                    else f"日频值 T+1 对齐到{unit}"
                )

    # 季度 GDP：发布日 PIT
    gdp_long = store.market.load_series("macro_cn", with_release=True)
    if gdp_long.empty:
        inputs.reasons["gdp_yoy"] = "macro_cn 为空"
        inputs.reasons["gdp_ttm"] = "macro_cn 为空"
    else:
        for field, key in (("gdp_yoy_nominal", "gdp_yoy"), ("gdp_ttm", "gdp_ttm")):
            sub = gdp_long[gdp_long["field"] == field]
            if sub.empty:
                continue
            inputs.series[key] = _pit_align(
                sub.set_index("date")["value"], sub.set_index("date")["available_date"], calendar
            )
            inputs.pit[key] = "按 release_date 对齐"
            inputs.reasons.pop(key, None)

    # 月度股市总市值（发布日 PIT），用于巴菲特指标与日频换手率分母
    monthly = store.market.load_series("market_monthly", with_release=True)
    monthly_turnover = None
    if monthly.empty:
        inputs.reasons["total_mcap"] = "market_monthly 为空"
        inputs.reasons["turnover"] = "market_monthly 为空"
    else:
        for field, key in (("total_mcap", "total_mcap"), ("turnover_mcap", "turnover")):
            sub = monthly[monthly["field"] == field]
            if sub.empty:
                continue
            aligned = _pit_align(
                sub.set_index("date")["value"], sub.set_index("date")["available_date"], calendar
            )
            if key == "turnover":
                monthly_turnover = aligned
            else:
                inputs.series[key] = aligned
                inputs.reasons.pop(key, None)
            inputs.pit[key] = "按 release_date 对齐（月末+35天）"

    # 中债-新综合指数日收益
    bond = store.market.load_frame("bond_index")
    if bond.empty:
        inputs.reasons["bond_ret"] = "bond_index 为空"
    else:
        close = _frame_series(bond, "close")
        if len(close) > 0:
            rets = close.pct_change()
            if daily:
                inputs.series["bond_ret"] = _bucket_align(
                    rets, calendar, lag_days=LAG_DAYS["bond_ret"], agg="last"
                )
            else:
                inputs.series["bond_ret"] = _compound_bucket(
                    rets, calendar, lag_days=LAG_DAYS["bond_ret"]
                )
            inputs.pit["bond_ret"] = "日收益 T+1" if daily else "日收益 T+1 按周复利"
            inputs.reasons.pop("bond_ret", None)

    # 基金发行：优先用成立日明细（全历史）做滚动 1 个月求和；没有则退回月度接口值
    fund_daily = store.market.load_frame("fund_issuance_daily", "")
    if not fund_daily.empty:
        raw_shares = _frame_series(fund_daily, "shares_equity")
        if len(raw_shares) > 0:
            inputs.series["fund_issuance"] = _flow_rolling(
                raw_shares, calendar, lag_days=1, window=flow_window
            )
            inputs.pit["fund_issuance"] = (
                f"成立日口径（T+1），{'21 交易日' if daily else '4 周'}滚动求和"
            )
            inputs.reasons.pop("fund_issuance", None)
    else:
        fund = store.market.load_frame("fund_issuance", "")
        if not fund.empty:
            col = "shares_equity" if "shares_equity" in fund.columns else None
            if col:
                set_level("fund_issuance", _frame_series(fund, col), lag=1)
                inputs.pit["fund_issuance"] = "月度接口值按可用日 asof（接口仅保留近三年）"
        else:
            inputs.reasons["fund_issuance"] = "fund_issuance 为空"

    # 全市场快照 + 历史回补：宽度/集中度/成交额
    live = store.market.load_frame("market_snapshot", "")
    history = store.market.load_frame("market_snapshot_history", "")

    def combined_field(column: str) -> pd.Series:
        live_s = _frame_series(live, column) if not live.empty else pd.Series(dtype=float)
        hist_s = _frame_series(history, column) if not history.empty else pd.Series(dtype=float)
        if len(live_s) == 0:
            return hist_s
        if len(hist_s) == 0:
            return live_s
        return live_s.combine_first(hist_s)

    if len(live) == 0 and len(history) == 0:
        inputs.reasons["breadth_pct"] = "market_snapshot 与历史回补均为空"
        inputs.reasons["concentration"] = "market_snapshot 与历史回补均为空"
    else:
        breadth = combined_field("breadth_pct")
        conc = combined_field("concentration")
        amount_total = combined_field("amount_total")
        if len(breadth) > 0:
            set_level("breadth_pct", breadth, lag=LAG_DAYS["breadth_pct"], agg="last" if daily else "mean")
            inputs.pit["breadth_pct"] = (
                "实时快照优先；历史段为逐股回补（存续股票口径）" + ("，周频取周内均值" if not daily else "")
            )
        if len(conc) > 0:
            set_level("concentration", conc, lag=LAG_DAYS["concentration"], agg="last" if daily else "mean")
            inputs.pit["concentration"] = (
                "成交额前5%占比；实时快照优先，历史段逐股回补" + ("，周频取周内均值" if not daily else "")
            )
        if len(amount_total) > 0:
            amount_aligned = _bucket_align(
                amount_total,
                calendar,
                lag_days=1,
                agg="last" if daily else "sum",
            ).ffill()
            inputs.series["amount_all_a"] = amount_aligned
            inputs.series["amount_total"] = amount_aligned
            inputs.pit["amount_total"] = "日成交额" if daily else "日成交额按周求和"
            # 换手率：日/周成交额 ÷ 按发布日对齐的月报总市值（分母月度、分子高频）
            if "total_mcap" in inputs.series and amount_aligned.notna().any():
                ratio = amount_aligned / inputs.series["total_mcap"].replace(0.0, np.nan)
                if ratio.notna().any():
                    inputs.series["turnover"] = ratio.ffill()
                    inputs.pit["turnover"] = "高频成交额 ÷ 月报总市值（发布日对齐，分母月度）"
                    inputs.reasons.pop("turnover", None)
            if "turnover" not in inputs.series and monthly_turnover is not None:
                inputs.series["turnover"] = monthly_turnover.ffill()
                inputs.reasons.pop("turnover", None)

    if "turnover" not in inputs.series and monthly_turnover is not None:
        inputs.series["turnover"] = monthly_turnover.ffill()
        inputs.reasons.pop("turnover", None)

    # 仍未取到的输入显式登记
    fallback = {
        "pe_all_a": "无可得全A PE",
        "gdp_yoy": "无可得名义GDP同比",
        "gdp_ttm": "无可得名义GDP TTM",
        "total_mcap": "无可得全A总市值",
        "pb_median": "无可得全A PB 中位数",
        "broken_net": "无可得全A 破净率",
        "dy_all_a": "无可得全A 股息率",
        "breadth_pct": "无全市场涨跌家数",
        "index_drawdown": "无全A指数日线",
        "concentration": "无个股成交额横截面",
        "turnover": "无全A成交额与市值",
        "fund_issuance": "无新成立基金发行份额",
        "bond_ret": "无债券指数",
        "equity_ret_all_a": "无全A指数日线",
    }
    for key, reason in fallback.items():
        if inputs.get(key) is None:
            inputs.reasons.setdefault(key, reason)
    if data_dir:
        # CSV 补数按月度模板设计，日频/周频不混用，避免把月度序列错当高频输入
        inputs.reasons["_data_dir"] = "日频/周频模式不应用月度 CSV 补数"
    return inputs


def _load_monthly_inputs(
    store: Store,
    panels: Panels,
    data_dir: str | None = None,
) -> RawInputs:
    """月频输入（原文口径）：按月聚合、按发布日/保守滞后 asof 到月末。

    数据来源与口径（对应 SPEC.repo_source）：
    - `cs_index_long/000985`：中证全指日线（close/amount/pe）→ 回撤、波动、可选整体法 PE；
    - `lg_valuation`：乐咕全A PB 中位数、破净率、股息率、PE 中位数；
    - `macro_cn`：季度名义 GDP（release_date 时点对齐）；
    - `market_monthly`：沪深月报总市值/成交额（release_date 时点对齐）；
    - `bond_index`：中债-新综合指数；
    - `fund_issuance` / `fund_issuance_daily`：新成立基金发行份额；
    - `market_snapshot` / `market_snapshot_history`：全市场宽度/集中度/成交额。
    """
    daily = False
    calendar = _monthly_index(panels)
    inputs = RawInputs(calendar=calendar)

    def prep(frame: pd.DataFrame, column: str, key: str) -> pd.Series | None:
        """按月聚合（默认）或按日直投，再按可用日 asof 到目标日历。"""
        raw = _daily_series(frame, column) if daily else _monthly_last(frame, column)
        return _pit_series(raw, calendar, key)

    def combine(primary: pd.Series | None, fallback: pd.Series | None) -> pd.Series | None:
        """日频优先、低频兜底：同一指标不同源的衔接，只在主源缺失处用兜底值。"""
        if primary is None or primary.dropna().empty:
            return fallback
        if fallback is None or fallback.dropna().empty:
            return primary
        return primary.combine_first(fallback)

    treasury = panels.treasury.copy() if panels.treasury is not None else pd.DataFrame()
    if not treasury.empty and "cn10y" in treasury.columns:
        treasury["date"] = pd.to_datetime(treasury["date"])
        inputs.series["cn10y"] = prep(treasury, "cn10y", "cn10y")
        inputs.pit["cn10y"] = "T+0，当日可得" if daily else "T+0，月末可得"
    else:
        inputs.reasons["cn10y"] = "panels.treasury 缺 cn10y"

    margin = store.market.load_frame("margin", "")
    if margin.empty:
        inputs.reasons["margin_balance"] = "margin 数据集为空"
        inputs.reasons["guarantee_ratio"] = "margin 数据集为空"
    else:
        margin = margin.reset_index()
        margin["date"] = pd.to_datetime(margin["date"])
        inputs.series["margin_balance"] = prep(margin, "margin_balance", "margin_balance")
        inputs.series["guarantee_ratio"] = prep(margin, "avg_guarantee_ratio", "guarantee_ratio")
        inputs.pit["margin_balance"] = "交易所 T+1，按 1 天保守滞后"
        inputs.pit["guarantee_ratio"] = "交易所 T+1，按 1 天保守滞后"

    # 全A 指数（中证全指 000985）：回撤、月收益、成交额、整体法 PE
    equity = store.market.load_frame("cs_index_long", ref="000985")
    if equity.empty:
        for key in ("equity_ret_all_a", "index_drawdown", "amount_all_a", "pe_all_a_index"):
            inputs.reasons[key] = "cs_index_long/000985 为空：先刷新中证全指长历史"
    else:
        equity = equity.reset_index()
        equity["date"] = pd.to_datetime(equity["date"])
        equity = equity.sort_values("date")
        close = pd.to_numeric(equity["close"], errors="coerce")
        price = pd.Series(close.to_numpy(), index=pd.DatetimeIndex(equity["date"])).dropna()
        if len(price) > 0:
            drawdown = price / price.rolling(252, min_periods=252).max() - 1.0
            inputs.series["index_drawdown"] = _pit_series(
                drawdown if daily else _monthly_series(drawdown), calendar, "index_drawdown"
            )
            rets = price.pct_change()
            inputs.series["equity_ret_all_a"] = _pit_series(
                rets if daily else _monthly_compound(rets), calendar, "equity_ret_all_a"
            )
            inputs.pit["index_drawdown"] = "收盘价滚动252日高点，T+0"
            inputs.pit["equity_ret_all_a"] = "日收益" if daily else "日收益月度复利"
        if "amount" in equity.columns:
            inputs.series["amount_all_a"] = _pit_series(
                _daily_series(equity, "amount") if daily else _monthly_sum(equity, "amount"),
                calendar,
                "amount_all_a",
            )
            inputs.pit["amount_all_a"] = "日成交额" if daily else "日成交额月度求和"
        pe_raw = _daily_series(equity, "pe") if daily else _monthly_last(equity, "pe")
        if not pe_raw.dropna().empty:
            inputs.series["pe_all_a_index"] = _pit_series(pe_raw, calendar, "pe_all_a_index")
            inputs.pit["pe_all_a_index"] = "中证全指整体法 PE-TTM，2011-06 起"

    # 乐咕全A估值四件套（PB 中位数与 PE 中位数是月频，日频模式下按可用日 asof）
    lg = store.market.load_frame("lg_valuation", ref="all_a")
    if lg.empty:
        for key in ("pb_median", "broken_net", "dy_all_a", "pe_all_a"):
            inputs.reasons[key] = "lg_valuation/all_a 为空：先刷新乐咕全A估值"
    else:
        lg = lg.reset_index()
        lg["date"] = pd.to_datetime(lg["date"])
        if "pb_median" in lg.columns:
            inputs.series["pb_median"] = prep(lg, "pb_median", "pb_median")
            inputs.pit["pb_median"] = "全A PB 中位数（乐咕月频），月末值"
        if "broken_net_ratio" in lg.columns:
            broken_raw = (
                _daily_series(lg, "broken_net_ratio") if daily else _monthly_last(lg, "broken_net_ratio")
            )
            inputs.series["broken_net"] = _pit_series(broken_raw * 100.0, calendar, "broken_net")
            inputs.pit["broken_net"] = "全A 破净率（%），T+1"
        if "dy" in lg.columns:
            inputs.series["dy_all_a"] = prep(lg, "dy", "dy_all_a")
            inputs.pit["dy_all_a"] = "全A 股息率，T+1"
        if "pe_ttm_median" in lg.columns:
            inputs.series["pe_all_a"] = prep(lg, "pe_ttm_median", "pe_all_a")
            inputs.pit["pe_all_a"] = "全A PE-TTM 中位数（乐咕月频，非整体法）"

    # 季度 GDP：必须按 release_date 对齐，禁止按所属期回填
    gdp_long = store.market.load_series("macro_cn", with_release=True)
    if gdp_long.empty:
        inputs.reasons["gdp_yoy"] = "macro_cn 为空：先刷新季度 GDP"
        inputs.reasons["gdp_ttm"] = "macro_cn 为空"
    else:
        for field, key in (("gdp_yoy_nominal", "gdp_yoy"), ("gdp_ttm", "gdp_ttm")):
            sub = gdp_long[gdp_long["field"] == field]
            if sub.empty:
                continue
            values = sub.set_index("date")["value"]
            release = sub.set_index("date")["available_date"]
            inputs.series[key] = _pit_align(values, release, calendar)
            inputs.pit[key] = "按 release_date 对齐（季度末+20天保守规则）"

    # 沪深股市月报：总市值与换手率，按发布日对齐（月报滞后约1个月）
    monthly = store.market.load_series("market_monthly", with_release=True)
    if monthly.empty:
        inputs.reasons["total_mcap"] = "market_monthly 为空：先刷新股市月报"
        inputs.reasons["turnover"] = "market_monthly 为空"
    else:
        for field, key in (("total_mcap", "total_mcap"), ("turnover_mcap", "turnover")):
            sub = monthly[monthly["field"] == field]
            if sub.empty:
                continue
            values = sub.set_index("date")["value"]
            release = sub.set_index("date")["available_date"]
            inputs.series[key] = _pit_align(values, release, calendar)
            inputs.pit[key] = "按 release_date 对齐（月末+35天）"

    # 中债-新综合指数：日收益 → 月度复利
    bond = store.market.load_frame("bond_index")
    if bond.empty:
        inputs.reasons["bond_ret"] = "bond_index 为空：先刷新中债指数"
    else:
        bond = bond.reset_index()
        bond["date"] = pd.to_datetime(bond["date"])
        bond = bond.sort_values("date")
        close = pd.to_numeric(bond["close"], errors="coerce")
        price = pd.Series(close.to_numpy(), index=pd.DatetimeIndex(bond["date"])).dropna()
        if len(price) > 0:
            rets = price.pct_change()
            inputs.series["bond_ret"] = _pit_series(
                rets if daily else _monthly_compound(rets), calendar, "bond_ret"
            )
            inputs.pit["bond_ret"] = "日收益" if daily else "日收益月度复利"

    # 新成立基金：优先用成立日明细按月汇总（全历史）；没有则退回月度接口值
    fund_daily = store.market.load_frame("fund_issuance_daily", "")
    fund = store.market.load_frame("fund_issuance")
    if not fund_daily.empty and "shares_equity" in fund_daily.columns:
        raw_fund = _frame_series(fund_daily, "shares_equity")
        if len(raw_fund) > 0:
            months = pd.period_range(
                raw_fund.index.min().to_period("M"), raw_fund.index.max().to_period("M"), freq="M"
            ).to_timestamp("M")
            monthly_fund = (
                raw_fund.groupby(raw_fund.index.to_period("M").to_timestamp("M"))
                .sum()
                .reindex(months, fill_value=0.0)
            )
            aligned_fund = _bucket_align(monthly_fund, calendar, lag_days=1, agg="last").ffill()
            if aligned_fund.notna().any():
                inputs.series["fund_issuance"] = aligned_fund
                inputs.pit["fund_issuance"] = "成立日明细按月汇总（T+1 可用，全历史）"
                inputs.reasons.pop("fund_issuance", None)
    if "fund_issuance" not in inputs.series:
        if fund.empty:
            inputs.reasons["fund_issuance"] = "fund_issuance 为空：先刷新新发基金"
        else:
            column = "shares_equity" if "shares_equity" in fund.columns else "shares_all"
            inputs.series["fund_issuance"] = prep(fund, column, "fund_issuance")
            inputs.pit["fund_issuance"] = f"{column}，按成立日归月，T+1"

    # 全市场快照：宽度/集中度（部署日起逐日积累）；日频模式下再补充日频估值与市值
    snap = store.market.load_frame("market_snapshot")
    if snap.empty:
        inputs.reasons["breadth_pct"] = "market_snapshot 为空：横截面只能从部署日起积累"
        inputs.reasons["concentration"] = "market_snapshot 为空：横截面只能从部署日起积累"
    else:
        snap = snap.reset_index()
        snap["date"] = pd.to_datetime(snap["date"])
        inputs.series["breadth_pct"] = prep(snap, "breadth_pct", "breadth_pct")
        inputs.pit["breadth_pct"] = "上涨家数占比，T+1"
        inputs.series["concentration"] = prep(snap, "concentration", "concentration")
        inputs.pit["concentration"] = "成交额前5%占比，T+1"
        if daily:
            # 日频优先用逐股聚合，缺日（部署前/抓取失败）回落到低频源
            snap_mcap = _pit_series(_daily_series(snap, "total_mcap"), calendar, "total_mcap")
            inputs.series["total_mcap"] = combine(snap_mcap, inputs.series.get("total_mcap"))
            inputs.pit["total_mcap"] = "日频：逐股总市值合计；历史段用沪深月报（release_date 对齐）"
            amount = _daily_series(snap, "amount_total")
            float_mv = _daily_series(snap, "float_mcap")
            if not amount.empty and not float_mv.empty:
                # 量纲必须与月报历史段一致：月报是「月成交额/月市价总值」，
                # 日频用 21 个交易日滚动成交额合计 / 当日流通市值，避免日/月换手率差 20 倍。
                turnover_daily = (
                    amount.rolling(21, min_periods=15).sum() / float_mv.replace(0.0, np.nan)
                ).replace([np.inf, -np.inf], np.nan)
                snap_turnover = _pit_series(turnover_daily, calendar, "turnover")
                inputs.series["turnover"] = combine(snap_turnover, inputs.series.get("turnover"))
                inputs.pit["turnover"] = (
                    "日频：21 日滚动成交额/流通市值；历史段用沪深月报（月成交额/市价总值）"
                )
            snap_pe = _pit_series(_daily_series(snap, "pe_ttm_median"), calendar, "pe_all_a")
            inputs.series["pe_all_a"] = combine(snap_pe, inputs.series.get("pe_all_a"))
            inputs.pit["pe_all_a"] = "日频：全市场 PE 中位数；历史段用乐咕月频"
            snap_pb = _pit_series(_daily_series(snap, "pb_median"), calendar, "pb_median")
            inputs.series["pb_median"] = combine(snap_pb, inputs.series.get("pb_median"))
            inputs.pit["pb_median"] = "日频：全市场 PB 中位数；历史段用乐咕月频"

    # 历史回补（当前存续股票口径）：只在实时快照缺失的日子补位，绝不覆盖实时值
    history = store.market.load_frame("market_snapshot_history")
    if not history.empty:
        history = history.reset_index()
        history["date"] = pd.to_datetime(history["date"])
        back_breadth = prep(history, "breadth_pct", "breadth_pct")
        inputs.series["breadth_pct"] = combine(inputs.series.get("breadth_pct"), back_breadth)
        back_concentration = prep(history, "concentration", "concentration")
        inputs.series["concentration"] = combine(
            inputs.series.get("concentration"), back_concentration
        )
        for key in ("breadth_pct", "concentration"):
            if inputs.get(key) is not None:
                inputs.reasons.pop(key, None)
        inputs.pit["breadth_pct"] = "实时快照优先；历史段用逐股回补（存续股票口径，有幸存者偏差）"
        inputs.pit["concentration"] = "实时快照优先；历史段用逐股回补（成交额为量×收盘价近似）"

    # 仍未取到的输入：显式登记原因（不写默认值，不用代理填充）
    fallback = {
        "pe_all_a": "无可得全A PE；lg_valuation 未入库",
        "gdp_yoy": "无可得名义GDP同比；macro_cn 未入库",
        "gdp_ttm": "无可得名义GDP TTM；macro_cn 未入库",
        "total_mcap": "无可得全A总市值；market_monthly 未入库",
        "pb_median": "无可得全A PB 中位数",
        "broken_net": "无可得全A 破净率",
        "dy_all_a": "无可得全A 股息率",
        "breadth_pct": "无全市场涨跌家数",
        "index_drawdown": "无全A指数日线",
        "concentration": "无个股成交额横截面",
        "turnover": "无全A成交额与市值",
        "fund_issuance": "无新成立基金发行份额",
        "bond_ret": "无债券指数",
        "equity_ret_all_a": "无全A指数日线",
    }
    for key, reason in fallback.items():
        if inputs.get(key) is None:
            inputs.reasons.setdefault(key, reason)

    if data_dir:
        # 延迟导入：避免 odds_data（依赖本模块）与 odds 形成循环
        from compass.research.odds_data import import_dir, merge_inputs

        inputs = merge_inputs(inputs, import_dir(data_dir))
    return inputs


# ---------------------------------------------------------------------------
# 标准化与打分：原文 p.4-5（扩展窗口 Z 值 → 经验分布函数 → [0,1]）
# ---------------------------------------------------------------------------


def _expanding_z(s: pd.Series, min_periods: int = 2) -> pd.Series:
    """扩展窗口 Z 值（只用 ≤t 的观测）。"""
    mean = s.expanding(min_periods=min_periods).mean()
    std = s.expanding(min_periods=min_periods).std(ddof=1)
    return (s - mean) / std.where(std > 0)


def _expanding_ecdf(s: pd.Series, min_periods: int = 36) -> pd.Series:
    """历史经验分布函数映射到 [0,1]；只用当期及以前的值。

    用有序列表 + 二分插入实现 O(n log n)：日频样本约 5000 个观测，原来逐点重算
    `(hist <= value).mean()` 是 O(n²)，会让日频模式慢到不可用。分位定义不变：
    统计「≤ 当期值」的占比（含自身）。
    """
    values = pd.to_numeric(s, errors="coerce").to_numpy(dtype="float64")
    out = np.full(len(values), np.nan)
    seen: list[float] = []
    for i, value in enumerate(values):
        if np.isnan(value):
            continue
        below = bisect.bisect_right(seen, float(value))
        bisect.insort(seen, float(value))
        if len(seen) >= min_periods:
            out[i] = (below + 1) / len(seen)
    return pd.Series(out, index=s.index)


def _score(s: pd.Series, direction: int, min_periods: int = 36) -> pd.Series:
    rank = _expanding_ecdf(_expanding_z(s), min_periods)
    return rank if direction > 0 else 1.0 - rank


def _rolling_detrend(s: pd.Series, window: int = 84) -> pd.Series:
    """原文 p.6-7：滚动 7 年剔趋势（残差 = 原始值 − 过去 84 个月滚动均值）。

    `rolling` 默认右对齐，t 时只用 t-window+1…t，不含未来。
    """
    return s - s.rolling(window, min_periods=window).mean()


def _expanding_detrend(s: pd.Series, min_periods: int = 36) -> pd.Series:
    """原文 p.5：扩展窗口剔趋势（残差 = 原始值 − 截至当月累计均值）。"""
    return s - s.expanding(min_periods=min_periods).mean()


def _annualized_vol(returns: pd.Series, window: int = 36, annualize: int = 12) -> pd.Series:
    """滚动年化波动率；annualize 按数据频率取 12（月）或 252（日）。"""
    return returns.rolling(window, min_periods=window).std(ddof=1) * np.sqrt(float(annualize)) * 100.0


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


def _breadth_signal(
    drawdown: pd.Series, breadth: pd.Series, calendar: pd.DatetimeIndex, min_months: int = 36
) -> pd.Series:
    """原文 p.8：方向×广度的条件触发，其余记 0.5。"""
    pct = _expanding_ecdf(_expanding_z(breadth.reindex(calendar)), min_months)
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


def compute_indicators(
    inputs: RawInputs,
    params: dict[str, int] | None = None,
    *,
    freq: str = "monthly",
) -> dict[str, pd.Series]:
    """返回 key → 得分序列；不可算的指标返回整段 NaN（不是 0、不是 0.5）。

    `freq="daily"` 时，窗口参数按 21 个交易日/月换算（与原文的 3 年/7 年等价），
    年化因子改为 252，同比改为 252 个交易日；分位与 Z 值仍是扩展窗口，不引入未来。
    """
    if freq not in FREQ_SCALE:
        raise ValueError(f"未知频率 {freq!r}，只允许 {tuple(FREQ_SCALE)}")
    p = {**PARAMS, **(params or {})}
    scale = FREQ_SCALE[freq]
    min_periods = int(round(p["min_months"] * scale))
    detrend_window = int(round(p["detrend_window"] * scale))
    vol_window = int(round(p["vol_window"] * scale))
    annualize = FREQ_ANNUALIZE[freq]
    yoy_periods = FREQ_YOY[freq]
    cal = inputs.calendar

    def series(name: str) -> pd.Series | None:
        s = inputs.get(name)
        return None if s is None else s.reindex(cal)

    out: dict[str, pd.Series] = {}

    # 维度一：估值（p.5-6）
    pe, gdp = series("pe_all_a"), series("gdp_yoy")
    out["v1_macro_pe_deviation"] = (
        _nan(cal) if pe is None or gdp is None else _score(pe - gdp, -1, min_periods).reindex(cal)
    )
    mcap, gdp_ttm = series("total_mcap"), series("gdp_ttm")
    if mcap is None or gdp_ttm is None:
        out["v2_buffett"] = _nan(cal)
    else:
        # 分母必须是名义 GDP 的「水平」（TTM 现价，亿元），不是同比增速；
        # 两者同为亿元，比值为倍数，再按原文做扩展窗口剔趋势。
        ratio = (mcap / gdp_ttm.where(gdp_ttm > 0)).replace([np.inf, -np.inf], np.nan)
        out["v2_buffett"] = _score(
            _expanding_detrend(ratio, min_periods), -1, min_periods
        ).reindex(cal)
    pb = series("pb_median")
    out["v3_pb_median"] = _nan(cal) if pb is None else _score(pb, -1, min_periods).reindex(cal)
    broken = series("broken_net")
    out["v4_broken_net"] = _nan(cal) if broken is None else _score(broken, 1, min_periods).reindex(cal)

    # 维度二：股债比价（p.6-7），两条腿都必须滚动剔趋势
    y10 = series("cn10y")
    if pe is None or y10 is None:
        out["b1_erp_spread"] = _nan(cal)
    else:
        erp = 100.0 / pe.where(pe > 0) - y10
        out["b1_erp_spread"] = _score(
            _rolling_detrend(erp, detrend_window), 1, min_periods
        ).reindex(cal)
    dy = series("dy_all_a")
    if dy is None or y10 is None:
        out["b2_dy_spread"] = _nan(cal)
    else:
        out["b2_dy_spread"] = _score(
            _rolling_detrend(dy - y10, detrend_window), 1, min_periods
        ).reindex(cal)

    # 维度三：交易结构情绪（p.7-8），四条腿都是负向
    breadth, drawdown = series("breadth_pct"), series("index_drawdown")
    out["s1_breadth"] = (
        _nan(cal)
        if breadth is None or drawdown is None
        else _breadth_signal(drawdown, breadth, cal, min_periods)
    )
    for key, input_key in (
        ("s2_concentration", "concentration"),
        ("s3_turnover", "turnover"),
        ("s4_fund_issuance", "fund_issuance"),
    ):
        s = series(input_key)
        out[key] = _nan(cal) if s is None else _score(s, -1, min_periods).reindex(cal)

    # 维度四：杠杆（p.9-10）
    balance = series("margin_balance")
    if balance is None:
        out["l1_margin_yoy"] = _nan(cal)
    else:
        # fill_method=None：缺失期必须保持 NaN，不能被 pandas 2.x 的默认前填补齐
        # （仓库允许 pandas>=2.3，默认行为在 3.0 才改为不前填）。
        out["l1_margin_yoy"] = _score(
            balance.pct_change(yoy_periods, fill_method=None) * 100.0, -1, min_periods
        ).reindex(cal)
    guarantee = series("guarantee_ratio")
    out["l2_guarantee_ratio"] = (
        _nan(cal) if guarantee is None else _score(guarantee, -1, min_periods).reindex(cal)
    )

    # 维度五：风险比价（p.10）——股票端必须是全A 口径，债券端必须是债券指数
    equity_ret = inputs.get("equity_ret_all_a")
    bond_ret = inputs.get("bond_ret")
    equity_vol = (
        _annualized_vol(equity_ret, vol_window, annualize) if equity_ret is not None else None
    )
    bond_vol = (
        _annualized_vol(bond_ret, vol_window, annualize) if bond_ret is not None else None
    )
    if equity_vol is None or bond_vol is None:
        out["r1_vol_spread"] = _nan(cal)
    else:
        spread = (equity_vol - bond_vol.reindex(equity_vol.index)).dropna()
        out["r1_vol_spread"] = _score(spread, 1, min_periods).reindex(cal)
    out["r2_equity_vol_3y"] = (
        _nan(cal) if equity_vol is None else _score(equity_vol, -1, min_periods).reindex(cal)
    )

    return {key: out[key].astype(float) for key in SPEC_BY_KEY}


def build_composite(
    scores: dict[str, pd.Series],
    cal: pd.DatetimeIndex,
    *,
    allow_partial: bool = False,
) -> dict[str, Any]:
    """严格合成：维度内等权、五维各 20%；任何一层缺失都不做归一化。

    allow_partial=True 时额外返回 `partial`：数据未齐备期间的参考合成
    （维度内按可得腿等权、维度间按有效维度等权）。它**不是原文口径**，
    只在 strict 不可算时用于工程参考，禁止与原文数值比较或进入结论。
    """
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
    result: dict[str, Any] = {
        "dimensions": dim_scores,
        "composite": composite,
        "coverage": coverage,
        "dim_status": dim_status,
    }
    if allow_partial:
        result["partial"] = _build_partial(scores, cal)
    return result


def _build_partial(
    scores: dict[str, pd.Series], cal: pd.DatetimeIndex, min_legs: int = 2
) -> dict[str, Any]:
    """数据未齐备期间的参考合成（非原文口径）。

    - 维度内：可得腿逐月等权（当月非空腿）；
    - 维度间：有效维度（至少 min_legs 条腿）等权；
    - 输出必须同时给出 `legs_used` 与 `dimensions_used`，否则读数会被误当成原文复刻。
    """
    dim_partial: dict[str, pd.Series] = {}
    legs_used: dict[str, list[str]] = {}
    for dim in DIM_ORDER:
        keys = [item.key for item in SPEC if item.dim == dim]
        legs = [k for k in keys if scores[k].reindex(cal).notna().any()]
        legs_used[dim] = legs
        if len(legs) < min_legs:
            dim_partial[dim] = pd.Series(np.nan, index=cal, dtype=float)
            continue
        frame = pd.concat({k: scores[k].reindex(cal) for k in legs}, axis=1)
        dim_partial[dim] = frame.mean(axis=1, skipna=True)
    frame = pd.concat(dim_partial, axis=1)
    dimensions_used = frame.notna().sum(axis=1)
    composite = frame.mean(axis=1, skipna=True).where(dimensions_used > 0)
    return {
        "caliber": "partial_reference",
        "note": "非原文口径：维度内按可得腿等权、维度间按有效维度等权；仅作参考，禁止与原文数值比较",
        "dimensions": dim_partial,
        "composite": composite,
        "dimensions_used": dimensions_used,
        "legs_used": legs_used,
        "min_legs": min_legs,
    }


# ---------------------------------------------------------------------------
# 覆盖率、缺失区间
# ---------------------------------------------------------------------------


def _gaps(valid: pd.Series, min_periods: int = GAP_MIN_MONTHS) -> list[dict[str, Any]]:
    """把连续缺失期合并成区间；短于 min_periods 的不单列。

    按「观测数」计数而不是日历跨度：日频下 63 个交易日与月频下 3 个月等价，
    由调用方按频率传入 min_periods。
    """
    out: list[dict[str, Any]] = []
    start = None
    prev = None
    count = 0
    for date, ok in valid.items():
        if not ok:
            if start is None:
                start = date
            count += 1
        elif start is not None:
            if count >= min_periods:
                out.append({"start": str(start.date()), "end": str(prev.date()), "periods": count})
            start = None
            count = 0
        prev = date
    if start is not None and prev is not None and count >= min_periods:
        out.append({"start": str(start.date()), "end": str(prev.date()), "periods": count})
    return out


def coverage_table(
    scores: dict[str, pd.Series], cal: pd.DatetimeIndex, *, gap_min: int = GAP_MIN_MONTHS
) -> list[dict[str, Any]]:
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
                "status": "可用" if int(valid.sum()) > 0 else "缺失",
                "page": item.page,
                "valid_months": int(valid.sum()),
                "total_months": total,
                "coverage": float(valid.sum() / total) if total else 0.0,
                "first": first,
                "last": last,
                "gaps": _gaps(valid, gap_min),
                "reason": item.reason,
            }
        )
    return rows


# ---------------------------------------------------------------------------
# 两套阈值：默认时点可用；原文全样本仅作标注基线
# ---------------------------------------------------------------------------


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


def _index_price(store: Store) -> pd.Series | None:
    """中证全指（000985）日收盘价；没有则返回 None（测试/旧库回退面板收益）。"""
    frame = store.market.load_frame("cs_index_long", ref="000985")
    if frame is None or frame.empty or "close" not in frame.columns:
        return None
    s = _frame_series(frame, "close")
    if len(s) == 0:
        return None
    return s


def _price_from_panels(panels: Panels, calendar: pd.DatetimeIndex) -> pd.Series | None:
    """回退：用面板里的沪深300月收益合成价格序列（仅无 000985 时使用）。"""
    ret = getattr(panels, "ret", None)
    if ret is None or "cs:000300" not in getattr(ret, "columns", []):
        return None
    r = pd.to_numeric(ret["cs:000300"], errors="coerce").reindex(calendar)
    if r.notna().sum() == 0:
        return None
    return (1.0 + r.fillna(0.0)).cumprod()


def _series_stats(values: pd.Series) -> dict[str, Any]:
    if len(values) == 0:
        return {"count": 0}
    arr = values.to_numpy(dtype=float)
    return {
        "count": int(len(arr)),
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "positive": float((arr > 0).mean()),
        "min": float(np.min(arr)),
        "p10": float(np.quantile(arr, 0.10)),
        "p90": float(np.quantile(arr, 0.90)),
        "max": float(np.max(arr)),
    }


def _zone_return_stats(zone: pd.Series, fwd: pd.Series) -> dict[str, Any]:
    joined = pd.concat([zone.rename("zone"), fwd.rename("fwd")], axis=1, sort=False).dropna()
    if joined.empty:
        return {"count": 0}
    bottom = joined[joined["zone"] >= 0.75]["fwd"]
    top = joined[joined["zone"] <= 0.25]["fwd"]
    all_stats = _series_stats(joined["fwd"])
    bottom_stats = _series_stats(bottom)
    top_stats = _series_stats(top)
    return {
        "count": all_stats.get("count", 0),
        "all_mean": all_stats.get("mean"),
        "all_median": all_stats.get("median"),
        "all_positive": all_stats.get("positive"),
        "bottom_count": bottom_stats.get("count", 0),
        "bottom_mean": bottom_stats.get("mean"),
        "bottom_median": bottom_stats.get("median"),
        "bottom_positive": bottom_stats.get("positive"),
        "bottom_min": bottom_stats.get("min"),
        "bottom_p10": bottom_stats.get("p10"),
        "bottom_max": bottom_stats.get("max"),
        "top_count": top_stats.get("count", 0),
        "top_mean": top_stats.get("mean"),
        "top_median": top_stats.get("median"),
        "top_positive": top_stats.get("positive"),
        "top_min": top_stats.get("min"),
        "top_max": top_stats.get("max"),
    }


def _path_risk(price: pd.Series, dates: pd.DatetimeIndex, horizon: int) -> dict[str, Any]:
    """信号后 h 期内的路径风险：底部区最大回撤、顶部区最大上行。"""
    if price is None or len(price) == 0 or len(dates) == 0:
        return {"count": 0}
    arr = price.to_numpy(dtype=float)
    positions = {d: i for i, d in enumerate(price.index)}
    drawdowns: list[float] = []
    runups: list[float] = []
    for day in dates:
        i = positions.get(pd.Timestamp(day))
        if i is None or i + horizon >= len(arr):
            continue
        seg = arr[i + 1 : i + horizon + 1]
        if len(seg) < horizon or np.isnan(seg).any() or not (arr[i] > 0):
            continue
        drawdowns.append(float(np.min(seg) / arr[i] - 1.0))
        runups.append(float(np.max(seg) / arr[i] - 1.0))
    if not drawdowns:
        return {"count": 0}
    return {
        "count": len(drawdowns),
        "drawdown_median": float(np.median(drawdowns)),
        "drawdown_p10": float(np.quantile(drawdowns, 0.10)),
        "drawdown_worst": float(np.min(drawdowns)),
        "runup_median": float(np.median(runups)),
        "runup_worst": float(np.max(runups)),
    }


def _signal_episodes(zone: pd.Series, price: pd.Series | None, horizon: int) -> list[dict[str, Any]]:
    """连续信号带清单（全带记账，不做事件挑选）。"""
    episodes: list[dict[str, Any]] = []
    current: float | None = None
    start = None
    prev = None
    for day, value in zone.dropna().items():
        if current is None or value != current:
            if current in (0.75, 0.25) and start is not None and prev is not None:
                episodes.append(_episode_row(current, start, prev, price, horizon))
            current = float(value) if value in (0.75, 0.25) else None
            start = day if current is not None else None
        prev = day
    if current in (0.75, 0.25) and start is not None and prev is not None:
        episodes.append(_episode_row(current, start, prev, price, horizon))
    return episodes


def _episode_row(
    kind: float, start: Any, end: Any, price: pd.Series | None, horizon: int
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "kind": "bottom" if kind >= 0.75 else "top",
        "start": str(pd.Timestamp(start).date()),
        "end": str(pd.Timestamp(end).date()),
        "periods": None,
    }
    if price is not None and len(price) > 0:
        pos = price.index.get_loc(pd.Timestamp(start))
        if pos + horizon < len(price):
            p0, p1 = price.iloc[pos], price.iloc[pos + horizon]
            if p0 > 0 and not np.isnan(p1):
                row["forward_return"] = float(p1 / p0 - 1.0)
    return row


def _block_bootstrap(
    zone: pd.Series,
    fwd: pd.Series,
    block: int,
    *,
    reps: int = 300,
    seed: int = 42,
) -> dict[str, Any]:
    """循环块自举：检验底部区前瞻收益均值是否显著高于全样本（重叠样本稳健）。"""
    joined = pd.concat([zone.rename("zone"), fwd.rename("fwd")], axis=1, sort=False).dropna()
    mask = (joined["zone"] >= 0.75).to_numpy()
    values = joined["fwd"].to_numpy(dtype=float)
    n = len(values)
    if n < max(block * 2, 30) or mask.sum() < 5:
        return {"count": int(n), "bottom_count": int(mask.sum()), "note": "样本不足，不做自举"}
    observed = float(values[mask].mean() - values.mean())
    rng = np.random.default_rng(seed)
    block = max(1, int(block))
    n_blocks = int(np.ceil(n / block))
    excesses = 0
    null_diffs: list[float] = []
    for _ in range(reps):
        starts = rng.integers(0, n, size=n_blocks)
        idx = (starts[:, None] + np.arange(block)[None, :]) % n
        sample = values[idx.ravel()[:n]]
        diff = float(sample[mask].mean() - sample.mean())
        null_diffs.append(diff)
        if diff >= observed:
            excesses += 1
    return {
        "count": int(n),
        "bottom_count": int(mask.sum()),
        "observed_excess": observed,
        "null_mean": float(np.mean(null_diffs)),
        "p_value_one_sided": float((excesses + 1) / (reps + 1)),
        "reps": int(reps),
        "block": block,
    }


def evaluate_composite(
    composite: pd.Series,
    price: pd.Series | None,
    *,
    horizons: dict[str, int],
    min_periods: int,
    period_unit: str = "期",
) -> dict[str, Any]:
    """时点可用口径的完整评估：全带收益分布、路径风险、信号区间、子样本/自举。"""
    valid = composite.dropna()
    result: dict[str, Any] = {
        "caliber": MODE_PIT,
        "kind": "full_evaluation",
        "periods": int(len(valid)),
        "first": str(valid.index.min().date()) if len(valid) else None,
        "last": str(valid.index.max().date()) if len(valid) else None,
        "period_unit": period_unit,
        "zones": {},
    }
    if len(valid) < min_periods:
        result["note"] = f"有效{period_unit} {len(valid)} < {min_periods}，时点可用口径不计算分区统计"
        return result

    q25 = valid.expanding(min_periods=min_periods).quantile(0.25)
    q75 = valid.expanding(min_periods=min_periods).quantile(0.75)
    zone = pd.Series(np.nan, index=valid.index, dtype=float)
    zone[valid >= q75] = 0.75
    zone[valid <= q25] = 0.25
    zone[zone.isna()] = 0.5
    zone[q25.isna() | q75.isna()] = np.nan
    rank = _expanding_ecdf(valid, min_periods)
    result.update(
        {
            "latest": float(valid.iloc[-1]),
            "latest_zone": float(zone.dropna().iloc[-1]) if len(zone.dropna()) else None,
            "latest_rank": float(rank.dropna().iloc[-1]) if len(rank.dropna()) else None,
            "latest_q25": float(q25.dropna().iloc[-1]) if len(q25.dropna()) else None,
            "latest_q75": float(q75.dropna().iloc[-1]) if len(q75.dropna()) else None,
            "zone_counts": {
                "bottom": int((zone == 0.75).sum()),
                "top": int((zone == 0.25).sum()),
                "neutral": int((zone == 0.5).sum()),
                "valid": int(zone.notna().sum()),
            },
        }
    )

    p = None
    if price is not None and len(price) > 0:
        p = pd.to_numeric(price, errors="coerce")
        p = p[~p.index.duplicated(keep="last")].sort_index()
        p = p.reindex(p.index.union(valid.index)).ffill().reindex(valid.index)
    for label, horizon in horizons.items():
        if p is not None:
            fwd = p.shift(-horizon) / p - 1.0
        else:
            fwd = pd.Series(dtype=float, index=valid.index)
        stats = _zone_return_stats(zone.reindex(valid.index), fwd.reindex(valid.index))
        bottom_dates = zone.index[zone == 0.75]
        top_dates = zone.index[zone == 0.25]
        stats["bottom_path"] = _path_risk(p, bottom_dates, horizon) if p is not None else {"count": 0}
        stats["top_path"] = _path_risk(p, top_dates, horizon) if p is not None else {"count": 0}
        result["zones"][label] = stats

    mid_label = "12m" if "12m" in horizons else next(iter(horizons))
    mid_h = horizons[mid_label]
    episodes = _signal_episodes(zone, p, mid_h)
    for episode in episodes:
        # 用打卡区间长度回填 periods（日频/周频/月频的期数由 zone 序列直接数）
        kind = 0.75 if episode["kind"] == "bottom" else 0.25
        seg = zone.loc[pd.Timestamp(episode["start"]) : pd.Timestamp(episode["end"])]
        episode["periods"] = int((seg == kind).sum())
    result["episodes"] = episodes

    # 子样本：按时间 60/40 切分（仅作为稳定性参考，不参与选参）
    cut_pos = max(1, int(len(valid) * 0.6))
    split_date = valid.index[min(cut_pos, len(valid) - 1)]
    for label, sub in (("first_60pct", zone[zone.index < split_date]), ("last_40pct", zone[zone.index >= split_date])):
        if p is not None:
            fwd = (p.shift(-mid_h) / p - 1.0).reindex(sub.index)
        else:
            fwd = pd.Series(dtype=float, index=sub.index)
        stats = _zone_return_stats(sub, fwd)
        result.setdefault("subsamples", {})[label] = {
            "start": str(sub.index.min().date()) if len(sub) else None,
            "end": str(sub.index.max().date()) if len(sub) else None,
            **stats,
        }

    if p is not None:
        fwd_mid = (p.shift(-mid_h) / p - 1.0).reindex(valid.index)
        result["bootstrap"] = {
            "horizon": mid_label,
            **_block_bootstrap(zone, fwd_mid, mid_h),
        }

    # 伪样本外：前 60% 拟合阈值后冻结，后 40% 只做应用（阈值不随测试期更新）
    cut_idx = max(1, int(len(valid) * 0.6))
    if len(valid) > cut_idx + 5:
        train, test = valid.iloc[:cut_idx], valid.iloc[cut_idx:]
        q_low, q_high = float(train.quantile(0.25)), float(train.quantile(0.75))
        frozen_zone = pd.Series(0.5, index=test.index, dtype=float)
        frozen_zone[test >= q_high] = 0.75
        frozen_zone[test <= q_low] = 0.25
        frozen_fwd = (
            (p.shift(-mid_h) / p - 1.0).reindex(test.index) if p is not None else pd.Series(dtype=float)
        )
        result["holdout"] = {
            "cutoff": str(test.index.min().date()),
            "train_periods": int(len(train)),
            "test_periods": int(len(test)),
            "q25": q_low,
            "q75": q_high,
            "zone_counts": {
                "bottom": int((frozen_zone == 0.75).sum()),
                "top": int((frozen_zone == 0.25).sum()),
                "neutral": int((frozen_zone == 0.5).sum()),
            },
            "horizon": mid_label,
            "stats": _zone_return_stats(frozen_zone, frozen_fwd),
        }
    return result


def extended_sensitivity(
    inputs: RawInputs,
    grid: dict[str, list[int]] | None = None,
    *,
    freq: str = FREQ_MONTHLY,
) -> list[dict[str, Any]]:
    """扩展参数敏感性：最小样本 × 剔趋势窗口 × 波动窗口（只看读数稳定性）。"""
    grid = grid or {
        "min_months": PARAM_GRID["min_months"],
        "detrend_window": PARAM_GRID["detrend_window"],
        "vol_window": [24, 36, 60],
    }
    scale = FREQ_SCALE[freq]
    rows: list[dict[str, Any]] = []
    for min_months in grid["min_months"]:
        for detrend_window in grid["detrend_window"]:
            for vol_window in grid["vol_window"]:
                params = {
                    "min_months": min_months,
                    "detrend_window": detrend_window,
                    "vol_window": vol_window,
                }
                scores = compute_indicators(inputs, params, freq=freq)
                built = build_composite(scores, inputs.calendar)
                comp = built["composite"].dropna()
                min_periods = int(round(min_months * scale))
                latest_rank = None
                if len(comp) >= min_periods:
                    rank = _expanding_ecdf(comp, min_periods)
                    latest_rank = float(rank.dropna().iloc[-1]) if len(rank.dropna()) else None
                rows.append(
                    {
                        "min_months": min_months,
                        "detrend_window": detrend_window,
                        "vol_window": vol_window,
                        "composite_periods": int(len(comp)),
                        "latest_score": float(comp.iloc[-1]) if len(comp) else None,
                        "latest_rank": latest_rank,
                        "coverage_latest": float(built["coverage"].dropna().iloc[-1])
                        if len(built["coverage"].dropna())
                        else 0.0,
                    }
                )
    return rows


def leave_one_dim_out(
    scores: dict[str, pd.Series], cal: pd.DatetimeIndex, *, freq: str = FREQ_MONTHLY
) -> list[dict[str, Any]]:
    """逐维剔除检验：去掉某一维后剩余四维等权，看最新读数与历史位置变化。"""
    scale = FREQ_SCALE[freq]
    min_periods = int(round(PARAMS["min_months"] * scale))
    dim_scores = {}
    for dim in DIM_ORDER:
        keys = [item.key for item in SPEC if item.dim == dim]
        dim_scores[dim] = pd.concat({k: scores[k].reindex(cal) for k in keys}, axis=1).mean(
            axis=1, skipna=False
        )
    frame = pd.concat(dim_scores, axis=1)
    rows: list[dict[str, Any]] = []
    for dropped in DIM_ORDER:
        kept = [d for d in DIM_ORDER if d != dropped]
        comp = frame[kept].mean(axis=1, skipna=False).dropna()
        rank_value = None
        if len(comp) >= min_periods:
            rank = _expanding_ecdf(comp, min_periods)
            rank_value = float(rank.dropna().iloc[-1]) if len(rank.dropna()) else None
        rows.append(
            {
                "dropped": dropped,
                "label": DIM_LABEL.get(dropped, dropped),
                "periods": int(len(comp)),
                "latest_score": float(comp.iloc[-1]) if len(comp) else None,
                "latest_rank": rank_value,
            }
        )
    return rows


def threshold_sensitivity(
    composite: pd.Series, *, min_periods: int, pairs: tuple[tuple[float, float], ...] = ((0.25, 0.75), (0.2, 0.8), (0.3, 0.7))
) -> list[dict[str, Any]]:
    """分区阈值敏感性：只报告分区占比与最新分区，不喂收益。"""
    valid = composite.dropna()
    rows: list[dict[str, Any]] = []
    if len(valid) < min_periods:
        return rows
    for low_q, high_q in pairs:
        q_low = valid.expanding(min_periods=min_periods).quantile(low_q)
        q_high = valid.expanding(min_periods=min_periods).quantile(high_q)
        zone = pd.Series(np.nan, index=valid.index, dtype=float)
        zone[valid >= q_high] = 0.75
        zone[valid <= q_low] = 0.25
        zone[zone.isna()] = 0.5
        zone[q_low.isna() | q_high.isna()] = np.nan
        rows.append(
            {
                "top_q": low_q,
                "bottom_q": high_q,
                "bottom_share": float((zone == 0.75).sum() / max(1, zone.notna().sum())),
                "top_share": float((zone == 0.25).sum() / max(1, zone.notna().sum())),
                "latest_zone": float(zone.dropna().iloc[-1]) if len(zone.dropna()) else None,
                "latest_q_low": float(q_low.dropna().iloc[-1]) if len(q_low.dropna()) else None,
                "latest_q_high": float(q_high.dropna().iloc[-1]) if len(q_high.dropna()) else None,
            }
        )
    return rows


def pit_thresholds(composite: pd.Series, ret: pd.Series, min_months: int = 36) -> dict[str, Any]:
    """**默认口径**：扩展窗口分位，t 时只用 ≤t 的合成读数决定分区。

    - 分位阈值：`expanding().quantile()`，不使用全样本 P25/P75；
    - 分区：≥当期的 75% 分位 → 0.75（底部区）；≤当期 25% 分位 → 0.25（顶部区）；其余 0.5；
    - 前瞻收益用 t+1…t+h，与信号不重叠。
    """
    valid = composite.dropna()
    result: dict[str, Any] = {
        "caliber": MODE_PIT,
        "months": int(len(valid)),
        "first": str(valid.index.min().date()) if len(valid) else None,
        "last": str(valid.index.max().date()) if len(valid) else None,
        "zones": {},
    }
    if len(valid) < min_months:
        result["note"] = f"有效月份 {len(valid)} < {min_months}，时点可用口径不计算分区统计"
        return result

    q25 = valid.expanding(min_periods=min_months).quantile(0.25)
    q75 = valid.expanding(min_periods=min_months).quantile(0.75)
    zone = pd.Series(np.nan, index=valid.index)
    zone[valid >= q75] = 0.75
    zone[valid <= q25] = 0.25
    zone[zone.isna()] = 0.5  # 中间带
    zone[q25.isna() | q75.isna()] = np.nan

    rank = _expanding_ecdf(valid, min_months)
    result.update(
        {
            "latest_zone": float(zone.dropna().iloc[-1]) if len(zone.dropna()) else None,
            "latest_rank": float(rank.dropna().iloc[-1]) if len(rank.dropna()) else None,
            "latest_q25": float(q25.dropna().iloc[-1]) if len(q25.dropna()) else None,
            "latest_q75": float(q75.dropna().iloc[-1]) if len(q75.dropna()) else None,
            "zone_counts": {
                "bottom": int((zone == 0.75).sum()),
                "top": int((zone == 0.25).sum()),
                "neutral": int((zone == 0.5).sum()),
            },
        }
    )
    for horizon in HORIZONS:
        result["zones"][f"{horizon}m"] = _zone_stats(zone, ret, horizon)
    return result


def percentile_snapshot(composite: pd.Series, min_periods: int, *, unit: str = "期") -> dict[str, Any]:
    """只给扩展分位与分区，不计算前瞻收益。

    日频读数与月频收益面板频率不匹配，硬做 zones 会把不同持有期混在一起；
    因此日频模式只回答「当前在历史什么位置」，评估仍由月频入口负责。
    """
    valid = composite.dropna()
    result: dict[str, Any] = {
        "caliber": MODE_PIT,
        "kind": "percentile_only",
        "periods": int(len(valid)),
        "first": str(valid.index.min().date()) if len(valid) else None,
        "last": str(valid.index.max().date()) if len(valid) else None,
        "zones": {},
    }
    if len(valid) < min_periods:
        result["note"] = f"有效{unit} {len(valid)} < {min_periods}，不计算分位"
        return result
    q25 = valid.expanding(min_periods=min_periods).quantile(0.25)
    q75 = valid.expanding(min_periods=min_periods).quantile(0.75)
    rank = _expanding_ecdf(valid, min_periods)
    zone = pd.Series(np.nan, index=valid.index)
    zone[valid >= q75] = 0.75
    zone[valid <= q25] = 0.25
    zone[zone.isna()] = 0.5
    zone[q25.isna() | q75.isna()] = np.nan
    result.update(
        {
            "latest": float(valid.iloc[-1]),
            "latest_rank": float(rank.dropna().iloc[-1]) if len(rank.dropna()) else None,
            "latest_q25": float(q25.dropna().iloc[-1]) if len(q25.dropna()) else None,
            "latest_q75": float(q75.dropna().iloc[-1]) if len(q75.dropna()) else None,
            "latest_zone": float(zone.dropna().iloc[-1]) if len(zone.dropna()) else None,
            "zone_counts": {
                "bottom": int((zone == 0.75).sum()),
                "top": int((zone == 0.25).sum()),
                "neutral": int((zone == 0.5).sum()),
            },
            "note": "日频只给扩展分位与分区；前瞻收益评估仍用月频（收益面板为月频）",
        }
    )
    return result


def article_replication_baseline(composite: pd.Series, ret: pd.Series, min_months: int = 36) -> dict[str, Any]:
    """**仅作对照**：原文用全样本 P25/P75 分区。

    WARNING：全样本分位含前视偏差，不可用于评估、选参或对外结论。
    """
    valid = composite.dropna()
    result: dict[str, Any] = {
        "caliber": MODE_ARTICLE,
        "lookahead_warning": "全样本 P25/P75 含前视偏差，不可用于评估或选参；只作原文对照",
        "months": int(len(valid)),
        "zones": {},
    }
    if len(valid) < min_months:
        result["note"] = f"有效月份 {len(valid)} < {min_months}，原文口径基线不计算"
        return result
    p25, p75 = float(valid.quantile(0.25)), float(valid.quantile(0.75))
    zone = pd.Series(np.nan, index=valid.index)
    zone[valid >= p75] = 0.75
    zone[valid <= p25] = 0.25
    result.update({"p25": p25, "p75": p75})
    for horizon in HORIZONS:
        result["zones"][f"{horizon}m"] = _zone_stats(zone, ret, horizon)
    return result


def sensitivity_table(
    inputs: RawInputs,
    grid: dict[str, list[int]] | None = None,
    *,
    freq: str = FREQ_MONTHLY,
) -> list[dict[str, Any]]:
    """实现参数敏感性：只报告读数稳定性（覆盖率/首末有效/最新读数），不喂收益。"""
    grid = grid or PARAM_GRID
    rows: list[dict[str, Any]] = []
    for min_months in grid["min_months"]:
        for detrend_window in grid["detrend_window"]:
            params = {"min_months": min_months, "detrend_window": detrend_window}
            scores = compute_indicators(inputs, params, freq=freq)
            built = build_composite(scores, inputs.calendar)
            comp = built["composite"].dropna()
            rows.append(
                {
                    "min_months": min_months,
                    "detrend_window": detrend_window,
                    "composite_periods": int(len(comp)),
                    "latest_score": float(comp.iloc[-1]) if len(comp) else None,
                    "coverage_latest": float(built["coverage"].dropna().iloc[-1])
                    if len(built["coverage"].dropna())
                    else 0.0,
                }
            )
    return rows


# ---------------------------------------------------------------------------
# 入口
# ---------------------------------------------------------------------------


def _partial_summary(
    partial: dict[str, Any], cal: pd.DatetimeIndex, *, period_unit: str = "月"
) -> dict[str, Any]:
    """参考合成摘要：只给读数与覆盖，不做收益评估（避免被当成原文复刻）。"""
    comp = partial["composite"].dropna()
    latest_dims = None
    if len(comp):
        latest_dims = int(partial["dimensions_used"].loc[comp.index[-1]])
    counts = partial["dimensions_used"]
    distribution = {int(k): int(v) for k, v in counts.value_counts().sort_index().items() if k > 0}
    # 维度数变化会让「维度间等权」的读数不可跨期比较，必须显式列出断点。
    breaks: list[dict[str, Any]] = []
    prev = None
    for month, count in counts.items():
        if count <= 0:
            continue
        if prev is not None and count != prev:
            breaks.append({"date": str(month.date()), "from": prev, "to": int(count)})
        prev = int(count)
    return {
        "caliber": "partial_reference",
        "note": partial["note"],
        "periods": int(len(comp)),
        "period_unit": period_unit,
        "first": str(comp.index.min().date()) if len(comp) else None,
        "last": str(comp.index.max().date()) if len(comp) else None,
        "latest": float(comp.iloc[-1]) if len(comp) else None,
        "latest_dimensions_used": latest_dims,
        "min_legs": int(partial["min_legs"]),
        "legs_used": partial["legs_used"],
        "dimension_count_distribution": distribution,
        "dimension_count_breaks": breaks,
    }


def _latest_readings(
    scores: dict[str, pd.Series], built: dict[str, Any], cal: pd.DatetimeIndex
) -> dict[str, Any]:
    """每项指标/维度/合成的最新有效读数。

    不同输入的发布节奏不同（月报滞后约 1 个月、GDP 季后 20 天），所以逐项给出
    读数日期，不强行对齐到同一个月；strict 与 partial 分开列，禁止混读。
    """
    indicators: dict[str, dict[str, Any]] = {}
    for item in SPEC:
        valid = scores[item.key].dropna()
        indicators[item.key] = {
            "name": item.name,
            "dim": item.dim,
            "score": float(valid.iloc[-1]) if len(valid) else None,
            "date": str(valid.index[-1].date()) if len(valid) else None,
        }

    def _last(series: pd.Series | None) -> tuple[float | None, str | None]:
        if series is None:
            return None, None
        valid = series.dropna()
        if valid.empty:
            return None, None
        return float(valid.iloc[-1]), str(valid.index[-1].date())

    dims_strict = {dim: _last(built["dimensions"][dim])[0] for dim in built["dimensions"]}
    partial = built.get("partial") or {}
    dims_partial = {dim: _last(partial.get("dimensions", {}).get(dim))[0] for dim in DIM_ORDER}
    comp_strict, comp_strict_date = _last(built["composite"])
    comp_partial, comp_partial_date = _last(partial.get("composite"))
    return {
        "as_of": str(cal.max().date()) if len(cal) else None,
        "indicators": indicators,
        "dimensions_strict": dims_strict,
        "dimensions_partial": dims_partial,
        "composite_strict": comp_strict,
        "composite_strict_date": comp_strict_date,
        "composite_partial": comp_partial,
        "composite_partial_date": comp_partial_date,
    }


def run_odds_research(
    config: dict[str, Any],
    panels: Panels,
    store: Store,
    *,
    mode: str = MODE_PIT,
    params: dict[str, int] | None = None,
    data_dir: str | None = None,
    freq: str = FREQ_MONTHLY,
) -> dict[str, Any]:
    """默认 `mode=point_in_time`：只算时点可用口径。

    `freq="weekly"/"daily"` 用周/交易日历重算同一套指标：窗口按月×52/12 或 ×21
    换算，日频源按可用日分桶、低频源按发布日 asof；所有频率都用中证全指（000985）
    价格做前瞻收益，并输出全带分布、路径风险、信号区间、子样本与块自举检验。
    `mode=article_replication` 仅月频、需显式指定，且只追加带警告的对照基线。
    """
    if mode not in MODES:
        raise ValueError(f"未知口径 {mode!r}，只允许 {MODES}")
    if freq not in FREQS:
        raise ValueError(f"未知频率 {freq!r}，只允许 {FREQS}")
    if freq != FREQ_MONTHLY and mode == MODE_ARTICLE:
        raise ValueError("周频/日频只做 PIT 口径：article_replication 依赖月频收益面板，不适用")
    p = {**PARAMS, **(params or {})}
    scale = FREQ_SCALE[freq]
    min_periods = int(round(p["min_months"] * scale))
    inputs = load_inputs(store, panels, data_dir=data_dir, freq=freq)
    scores = compute_indicators(inputs, p, freq=freq)
    cal = inputs.calendar
    built = build_composite(scores, cal, allow_partial=True)
    rows = coverage_table(scores, cal, gap_min=int(round(GAP_MIN_MONTHS * scale)))

    ret = (
        panels.ret["cs:000300"].dropna()
        if "cs:000300" in getattr(panels.ret, "columns", [])
        else pd.Series(dtype=float)
    )
    price = _index_price(store)
    price_source = "中证全指 000985 日收盘"
    if price is None:
        price = _price_from_panels(panels, cal)
        price_source = "面板沪深300月收益合成（000985 缺失）"
    horizons = FREQ_HORIZONS[freq]
    period_unit = {FREQ_MONTHLY: "月", FREQ_WEEKLY: "周", FREQ_DAILY: "交易日"}[freq]
    baseline = evaluate_composite(
        built["composite"], price, horizons=horizons, min_periods=min_periods, period_unit=period_unit
    )

    # 运行期可算 vs 声明口径：CSV 补数后指标可算，但「同口径」仍只指定义一致的数据源
    usable = [r for r in rows if r["valid_months"] > 0]
    missing = [r for r in rows if r["valid_months"] == 0]
    declared_exact = [r for r in rows if r["caliber"] == "exact" and r["valid_months"] > 0]
    declared_proxy = [r for r in rows if r["caliber"] == "proxy" and r["valid_months"] > 0]
    composite_valid = built["composite"].dropna()
    coverage_latest = float(built["coverage"].dropna().iloc[-1]) if len(built["coverage"].dropna()) else 0.0
    partial = built.get("partial")
    partial_summary = _partial_summary(partial, cal, period_unit=period_unit) if partial else None
    if partial_summary:
        # 参考读数也给一份扩展分位：strict 未齐备时，这是唯一能看到「当前在历史什么位置」的入口。
        partial_summary["percentile"] = percentile_snapshot(
            partial["composite"], min_periods, unit=period_unit
        )
    latest = _latest_readings(scores, built, cal)

    payload: dict[str, Any] = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "data_as_of": str(cal.max().date()) if len(cal) else None,
        "frequency": freq,
        "min_periods": min_periods,
        "horizons": horizons,
        "price_source": price_source,
        "config_version": str(config.get("meta", {}).get("version", "")),
        "caliber_mode": mode,
        "evaluable": mode == MODE_PIT,
        "note": (
            "默认口径为 point_in_time：阈值/标准化/权重只用决策日及之前可得的数据；"
            "缺数据的指标返回 NaN，不用代理填充；代理版本见 odds_proxy.py。"
        ),
        "params": p,
        "data_dir": str(data_dir) if data_dir else None,
        "spec": [item.__dict__ for item in SPEC],
        "audit": [item.__dict__ for item in AUDIT],
        "pit_rules": {"lag_days": LAG_DAYS, "aligned": inputs.pit},
        "coverage": {
            "indicators_total": len(SPEC),
            "usable": len(usable),
            "missing": len(missing),
            "usable_keys": [r["key"] for r in usable],
            "missing_keys": [r["key"] for r in missing],
            "declared_exact_usable": len(declared_exact),
            "declared_proxy_usable": len(declared_proxy),
            "composite_latest": coverage_latest,
            "rows": rows,
        },
        "evaluation_window": {
            "composite_periods": int(len(composite_valid)),
            "period_unit": period_unit,
            "truncated_start": str(composite_valid.index.min().date()) if len(composite_valid) else None,
            "truncated_end": str(composite_valid.index.max().date()) if len(composite_valid) else None,
            "panel_start": str(cal.min().date()) if len(cal) else None,
            "panel_end": str(cal.max().date()) if len(cal) else None,
        },
        "dimensions": built["dim_status"],
        "thresholds": {"point_in_time": baseline},
        "latest_readings": latest,
        "partial_reference": partial_summary,
        "sensitivity": sensitivity_table(inputs, freq=freq),
        "sensitivity_extended": extended_sensitivity(inputs, freq=freq),
        "leave_one_dim_out": leave_one_dim_out(scores, cal, freq=freq),
        "threshold_sensitivity": threshold_sensitivity(built["composite"], min_periods=min_periods),
        "input_reasons": inputs.reasons,
    }
    if mode == MODE_ARTICLE:
        payload["thresholds"]["article_replication"] = article_replication_baseline(
            built["composite"], ret, p["min_months"]
        )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    suffix = "" if freq == FREQ_MONTHLY else f"_{freq}"
    (OUT_DIR / f"odds_research{suffix}.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (OUT_DIR / f"odds_research{suffix}.md").write_text(_render(payload), encoding="utf-8")
    return payload


def _pct(x: Any, digits: int = 2) -> str:
    return "—" if x is None else f"{float(x) * 100:.{digits}f}%"


def _num(x: Any, digits: int = 3) -> str:
    return "—" if x is None else f"{float(x):.{digits}f}"


def _render(payload: dict[str, Any]) -> str:
    cov = payload["coverage"]
    win = payload["evaluation_window"]
    pit = payload["thresholds"]["point_in_time"]
    freq = payload.get("frequency", FREQ_MONTHLY)
    daily = freq == FREQ_DAILY
    weekly = freq == FREQ_WEEKLY
    period_short = "日" if daily else ("周" if weekly else "月")
    unit = win.get("period_unit", "月")
    if daily:
        title = "# 综合赔率指标：日频读数与全带评估（point-in-time）"
    elif weekly:
        title = "# 综合赔率指标：周频读数与全带评估（point-in-time）"
    else:
        title = "# 综合赔率指标：时点可用版本（point-in-time）"
    scale = FREQ_SCALE.get(freq, 1)
    scale_note = (
        "日频按 21 交易日/月换算，年化因子 252"
        if daily
        else ("周频按 52/12 周/月换算，年化因子 52" if weekly else "月频按原文口径")
    )
    lines = [
        title,
        "",
        f"- 生成时间：{payload['generated_at']}；数据截止：{payload['data_as_of']}",
        f"- 频率：`{freq}`；窗口换算：{json.dumps(payload['params'], ensure_ascii=False)} 月 × {scale:.2f}"
        f" → 最小样本 {payload['min_periods']} {unit}（{scale_note}）",
        f"- 口径模式：`{payload['caliber_mode']}`（阈值/标准化/权重只用 ≤决策时点 的数据）",
        f"- 前瞻收益价格序列：{payload.get('price_source', '—')}；持有期：{payload.get('horizons', {})}",
        f"- 细分指标：{cov['indicators_total']} 项；可算 {cov['usable']}"
        f"（同口径 {cov['declared_exact_usable']}、口径近似 {cov['declared_proxy_usable']}）、缺失 {cov['missing']}",
        f"- 合成读数覆盖率（最新）：{cov['composite_latest']:.0%}",
        f"- 评估窗口（按真实可得数据截断）：{win['truncated_start'] or '—'} ~ {win['truncated_end'] or '—'}"
        f"（{win['composite_periods']} {unit}）；日历区间 {win['panel_start'] or '—'} ~ {win['panel_end'] or '—'}",
        "- 口径说明：缺数据的指标返回 NaN，不做代理填充、不做维度归一化；代理版本在 `odds_proxy.py`，单独产物。",
    ]
    if daily or weekly:
        lines.append(
            "- 高频限制：GDP（季）、全A PE/PB 中位数（月）、月报总市值（发布滞后约 1 个月）"
            "按发布日 asof；基金发行按成立日明细滚动 1 个月求和；宽度/集中度/成交额为逐股日 K 回补"
            "（存续股票口径，存在幸存者偏差）。"
        )
    lines += [
        "",
        "## 0. 最新读数（逐项给出读数日期；不同输入发布节奏不同）",
        "",
    ]
    latest = payload.get("latest_readings") or {}
    if not latest:
        lines.append("- 无读数。")
    else:
        lines += [
            "| 维度 | strict 最新 | partial 最新（非原文口径） |",
            "|---|---:|---:|",
        ]
        for dim in DIM_ORDER:
            strict_value = latest["dimensions_strict"].get(dim)
            partial_value = latest["dimensions_partial"].get(dim)
            lines.append(
                f"| {DIM_LABEL.get(dim, dim)} | {_num(strict_value)} | {_num(partial_value)} |"
            )
        lines += [
            "",
            f"- strict 综合读数：{_num(latest['composite_strict'])}"
            f"（{latest['composite_strict_date'] or '—'}）；五维未齐备时为空，属预期而非异常。",
            f"- partial 参考读数：{_num(latest['composite_partial'])}"
            f"（{latest['composite_partial_date'] or '—'}），非原文口径，不得与原文数值比较。",
            "",
            "| 指标 | 维度 | 最新得分 | 读数日期 |",
            "|---|---|---:|---|",
        ]
        for item in latest["indicators"].values():
            lines.append(
                f"| {item['name']} | {item['dim']} | {_num(item['score'])} | {item['date'] or '—'} |"
            )
    lines += [
        "",
        "## 1. 14 项细分指标规格与覆盖",
        "",
        f"| # | 细分指标 | 维度 | 方向 | 频率 | 原文页 | 口径 | 有效{period_short} | 覆盖率 | 首末有效 | 缺失区间 |",
        "|---|---|---|---|---|---|---|---:|---:|---|---|",
    ]
    for i, row in enumerate(cov["rows"], 1):
        direction = "+" if SPEC_BY_KEY[row["key"]].direction > 0 else "−"
        span = f"{row['first'] or '—'} ~ {row['last'] or '—'}"
        gaps = (
            "；".join(f"{g['start']}~{g['end']}({g['periods']}{period_short})" for g in row["gaps"])
            or "—"
        )
        lines.append(
            f"| {i} | {row['name']} | {row['dim']} | {direction} | {SPEC_BY_KEY[row['key']].frequency} | "
            f"{row['page']} | {CALIBER_LABEL[row['caliber']]} | {row['valid_months']}/{row['total_months']} | "
            f"{row['coverage']:.0%} | {span} | {gaps} |"
        )

    lines += ["", "## 2. 口径说明与缺失原因（口径近似 ≠ 原文复刻，读数不可与原文数值比较）", ""]
    for row in cov["rows"]:
        if row["caliber"] != "exact":
            lines.append(f"- **{row['name']}**（{CALIBER_LABEL[row['caliber']]}）：{row['reason'] or '—'}")

    lines += ["", "## 3. 维度状态", ""]
    lines += [
        f"| 维度 | 可得腿 | 有效{period_short} | 覆盖 | 首末有效 | 全区间完整 |",
        "|---|---|---:|---:|---|---|",
    ]
    for dim, status in payload["dimensions"].items():
        got = len(status["available_legs"])
        legs = len(status["legs"])
        span = f"{status['first'] or '—'} ~ {status['last'] or '—'}"
        lines.append(
            f"| {DIM_LABEL.get(dim, dim)} | {got}/{legs} | {status['months']} | {status['ratio']:.0%} | "
            f"{span} | {'是' if status['complete'] else '否'} |"
        )

    lines += ["", "## 4. 前视风险审计", ""]
    lines += ["| 范围 | 风险 | 修复 | 残留 |", "|---|---|---|---|"]
    for item in payload["audit"]:
        scope = "全局" if item["scope"] == "*" else SPEC_BY_KEY[item["scope"]].name
        lines.append(f"| {scope} | {item['risk']} | {item['mitigation']} | {item['residual']} |")

    lines += ["", "## 5. 时点可用分区与全带评估", ""]
    rank_txt = "—" if pit.get("latest_rank") is None else f"{pit['latest_rank']:.0%}"
    zone_txt = "—" if pit.get("latest_zone") is None else f"{pit['latest_zone']:.2f}"
    q_txt = (
        "—"
        if pit.get("latest_q25") is None or pit.get("latest_q75") is None
        else f"{pit['latest_q25']:.4f} / {pit['latest_q75']:.4f}"
    )
    if pit.get("note"):
        lines.append(f"- {pit['note']}。")
        if (part := payload.get("partial_reference")) is not None:
            pct = part.get("percentile") or {}
            if pct.get("latest_rank") is not None:
                lines.append(
                    f"- strict 未齐备期间的参考分位（非原文口径）：{pct['latest_rank']:.0%}，"
                    f"当期分区 {pct['latest_zone']:.2f}（详见第 7 节）"
                )
    elif "zones" in pit:
        periods = pit.get("periods", pit.get("months", 0))
        lines += [
            f"- 有效{unit} {periods}（{pit['first']} ~ {pit['last']}）",
            f"- 最新读数：{_num(pit.get('latest'))}；扩展分位：{rank_txt}；当期分区：{zone_txt}",
            f"- 当期扩展阈值 Q25/Q75：{q_txt}",
            f"- 分区计数：{pit['zone_counts']}",
            "",
            "### 5.1 全带收益分布（前瞻持有期，时点可用分区）",
            "",
            "| 持有期 | 区间 | 样本 | 均值 | 中位数 | 胜率 | 最差 | 最好 |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
        for horizon, stats in pit["zones"].items():
            for label, prefix in (("底部区", "bottom"), ("顶部区", "top"), ("全样本", "all")):
                count = stats.get(f"{prefix}_count", stats.get("count", 0) if prefix == "all" else 0)
                mean = stats.get(f"{prefix}_mean", stats.get("all_mean") if prefix == "all" else None)
                median = stats.get(
                    f"{prefix}_median", stats.get("all_median") if prefix == "all" else None
                )
                positive = stats.get(
                    f"{prefix}_positive", stats.get("all_positive") if prefix == "all" else None
                )
                worst = stats.get(f"{prefix}_min")
                best = stats.get(f"{prefix}_max")
                lines.append(
                    f"| {horizon} | {label} | {count} | {_pct(mean)} | {_pct(median)} | "
                    f"{_pct(positive, 0)} | {_pct(worst)} | {_pct(best)} |"
                )
        lines += ["", "### 5.2 路径风险（信号后 h 期内）", ""]
        lines += [
            "| 持有期 | 底部区样本 | 底部区最大回撤中位数 | 底部区最差回撤 | 顶部区最大上行中位数 | 顶部区最大上行 |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for horizon, stats in pit["zones"].items():
            bp = stats.get("bottom_path") or {}
            tp = stats.get("top_path") or {}
            lines.append(
                f"| {horizon} | {bp.get('count', 0)} | {_pct(bp.get('drawdown_median'))} | "
                f"{_pct(bp.get('drawdown_worst'))} | {_pct(tp.get('runup_median'))} | "
                f"{_pct(tp.get('runup_worst'))} |"
            )
        episodes = pit.get("episodes") or []
        lines += ["", "### 5.3 信号区间清单（全带记账，不做事件挑选）", ""]
        if episodes:
            lines += [
                "| 类型 | 起始 | 结束 | 持续期数 | 起点 12m 前瞻 |",
                "|---|---|---|---:|---:|",
            ]
            for ep in episodes:
                lines.append(
                    f"| {'底部区' if ep['kind'] == 'bottom' else '顶部区'} | {ep['start']} | {ep['end']} | "
                    f"{ep['periods']} | {_pct(ep.get('forward_return'))} |"
                )
        else:
            lines.append("- 无连续信号带。")
        subs = pit.get("subsamples") or {}
        if subs:
            lines += ["", "### 5.4 子样本稳定性（60/40 时间切分）", ""]
            lines += [
                "| 子样本 | 区间 | 底部样本 | 底部均值(12m) | 顶部样本 | 顶部均值(12m) | 全样本均值(12m) |",
                "|---|---|---:|---:|---:|---:|---:|",
            ]
            for label, stats in subs.items():
                name = "前 60%" if label == "first_60pct" else "后 40%"
                lines.append(
                    f"| {name} | {stats.get('start') or '—'} ~ {stats.get('end') or '—'} | "
                    f"{stats.get('bottom_count', 0)} | {_pct(stats.get('bottom_mean'))} | "
                    f"{stats.get('top_count', 0)} | {_pct(stats.get('top_mean'))} | "
                    f"{_pct(stats.get('all_mean'))} |"
                )
        boot = pit.get("bootstrap") or {}
        if boot.get("p_value_one_sided") is not None:
            lines += [
                "",
                f"- 块自举（{boot.get('horizon')}，块长 {boot.get('block')}，{boot.get('reps')} 次）："
                f"底部区超额收益 {_pct(boot.get('observed_excess'))}，单侧 p = "
                f"{boot.get('p_value_one_sided'):.3f}（仅作参考：信号本身经过探索，p 值偏乐观）。",
            ]
        hold = pit.get("holdout") or {}
        if hold.get("stats"):
            hs = hold["stats"]
            lines += [
                f"- 冻结阈值伪样本外（前 {hold['train_periods']} 期拟合 Q25/Q75 = "
                f"{hold['q25']:.3f}/{hold['q75']:.3f}，自 {hold['cutoff']} 起 {hold['test_periods']} 期不更新）："
                f"底部区 {hs.get('bottom_count', 0)} 期、均值 {_pct(hs.get('bottom_mean'))}；"
                f"顶部区 {hs.get('top_count', 0)} 期、均值 {_pct(hs.get('top_mean'))}；"
                f"全样本均值 {_pct(hs.get('all_mean'))}。",
            ]
        lines.append("")
        lines.append("- 重叠样本提示：持有期相邻观测高度重叠，均值/胜率只能作为描述性统计，不能按独立样本解读。")

    if "article_replication" in payload["thresholds"]:
        art = payload["thresholds"]["article_replication"]
        lines += [
            "",
            "## 附录：原文口径基线（仅对照，含前视偏差）",
            "",
            "> 警告：本节使用全样本 P25/P75 分区，**含前视偏差，不可用于评估、选参或对外结论**。",
            "",
        ]
        if art.get("note"):
            lines.append(f"- {art['note']}。")
        else:
            lines += [
                f"- 全样本 P25/P75：{art['p25']:.4f} / {art['p75']:.4f}（{art['months']} 个月）",
                "",
                "| 持有期 | 底部区样本 | 底部区均值 | 顶部区样本 | 顶部区均值 | 全样本均值 |",
                "|---|---:|---:|---:|---:|---:|",
            ]
            for horizon, stats in art["zones"].items():
                lines.append(
                    f"| {horizon} | {stats.get('bottom_count', 0)} | {_pct(stats.get('bottom_mean'))} | "
                    f"{stats.get('top_count', 0)} | {_pct(stats.get('top_mean'))} | {_pct(stats.get('all_mean'))} |"
                )

    lines += ["", "## 6. 实现参数敏感性（只看读数稳定性，不看收益）", ""]
    rows = payload.get("sensitivity") or []
    if not rows:
        lines.append("- 无数据，未计算。")
    else:
        lines += [
            f"| 最小样本 | 剔趋势窗口 | 合成有效{unit} | 最新读数 | 最新覆盖率 |",
            "|---:|---:|---:|---:|---:|",
        ]
        for row in rows:
            score_txt = "—" if row["latest_score"] is None else f"{row['latest_score']:.3f}"
            lines.append(
                f"| {row['min_months']} | {row['detrend_window']} | {row['composite_periods']} | "
                f"{score_txt} | {row['coverage_latest']:.0%} |"
            )
        lines.append("")
        lines.append("- 参数调整只允许改窗口与最小样本；五维权重、P25/P75 规则不在可调范围。")

    ext = payload.get("sensitivity_extended") or []
    if ext:
        lines += ["", "### 6.1 扩展敏感性（最小样本 × 剔趋势窗口 × 波动窗口）", ""]
        lines += [
            f"| 最小样本 | 剔趋势 | 波动窗口 | 合成有效{unit} | 最新读数 | 最新分位 | 最新覆盖率 |",
            "|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for row in ext:
            lines.append(
                f"| {row['min_months']} | {row['detrend_window']} | {row['vol_window']} | "
                f"{row['composite_periods']} | {_num(row['latest_score'])} | "
                f"{_pct(row['latest_rank'], 0)} | {row['coverage_latest']:.0%} |"
            )
    lodo = payload.get("leave_one_dim_out") or []
    if lodo:
        lines += ["", "### 6.2 逐维剔除（剩余四维等权）", ""]
        lines += [
            f"| 剔除维度 | 有效{unit} | 最新读数 | 最新分位 |",
            "|---|---:|---:|---:|",
        ]
        for row in lodo:
            lines.append(
                f"| {row['label']} | {row['periods']} | {_num(row['latest_score'])} | "
                f"{_pct(row['latest_rank'], 0)} |"
            )
    tsen = payload.get("threshold_sensitivity") or []
    if tsen:
        lines += ["", "### 6.3 分区阈值敏感性（只报占比/最新分区）", ""]
        lines += [
            "| 顶部阈值 | 底部阈值 | 顶部区占比 | 底部区占比 | 最新分区 | 当期 Q低/Q高 |",
            "|---:|---:|---:|---:|---:|---|",
        ]
        for row in tsen:
            lines.append(
                f"| {row['top_q']:.0%} | {row['bottom_q']:.0%} | {row['top_share']:.0%} | "
                f"{row['bottom_share']:.0%} | {_num(row['latest_zone'], 2)} | "
                f"{_num(row['latest_q_low'])} / {_num(row['latest_q_high'])} |"
            )

    lines += ["", "## 7. 参考读数（数据未齐备期间，非原文口径）", ""]
    partial = payload.get("partial_reference")
    if not partial or partial["periods"] == 0:
        lines.append("- 无参考读数（可得腿不足两腿/维）。")
    else:
        legs_txt = "；".join(
            f"{DIM_LABEL.get(dim, dim)} {len(keys)}/{sum(1 for i in SPEC if i.dim == dim)}腿"
            for dim, keys in partial["legs_used"].items()
        )
        lines += [
            f"- 说明：{partial['note']}",
            f"- 有效{partial.get('period_unit', unit)} {partial['periods']}"
            f"（{partial['first']} ~ {partial['last']}）；"
            f"最新读数 {partial['latest']:.3f}；最新使用维度 {partial['latest_dimensions_used']}/5",
            f"- 维度内可得腿：{legs_txt}",
            f"- 有效维度数分布：{partial['dimension_count_distribution']}"
            "（维度数变化会让维度间等权读数不可跨期比较）",
        ]
        if partial["dimension_count_breaks"]:
            points = "；".join(
                f"{item['date']} {item['from']}→{item['to']} 维" for item in partial["dimension_count_breaks"]
            )
            lines.append(f"- 维度数变化点：{points}")
        pct = partial.get("percentile") or {}
        if pct.get("latest_rank") is not None:
            lines.append(
                f"- 参考读数的扩展分位：{pct['latest_rank']:.0%}；当期分区 {pct['latest_zone']:.2f}"
                f"（阈值 Q25/Q75 = {pct['latest_q25']:.4f} / {pct['latest_q75']:.4f}，"
                f"有效 {pct['periods']} {partial.get('period_unit', unit)}）"
            )
        lines.append(
            "- 该读数只用于观察数据积累进度与量级，**不得进入任何结论、也不得与原文 0.65/P25/P75 比较**。"
        )

    lines += ["", "## 8. 使用方式", ""]
    lines += [
        "1. 覆盖率 < 100% 时，strict 合成读数**不存在**（不是「偏低」），不得用部分维度推断结论；",
        "2. 只引用第 5 节（时点可用口径）；第 6 节只用于稳定性核对，不得据此挑参数；",
        "3. 第 7 节仅为数据缺失期间的工程参考，不得进入结论或与原文数值比较；",
        "4. 补齐数据后重跑本命令，先看覆盖率变化，再看读数变化；",
        "5. 任何进入正式配置的改动都必须另行评审并更新配置版本。",
        "",
    ]
    return "\n".join(line for line in lines if line is not None) + "\n"
