"""单一数据集注册表：质量门禁、存储类型、分析输入与分类的权威定义。

`required_fields` 是质量门禁字段（缺失/超龄会生成 warning/blocker）；
`fields` 是完整字段清单（含可选/辅助字段），只用于登记与覆盖率说明，
不会自动升级为门禁检查。
"""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, Literal

StorageKind = Literal["observations", "table", "external"]

_CATEGORY_ORDER = ("核心估值", "市场与宏观", "资金面与 ETF", "基金持仓研究", "赔率与另类资产", "其他")


@dataclass(frozen=True)
class DatasetSpec:
    key: str
    title: str
    category: str
    provider: str
    frequency: str
    unit: str
    max_age_days: int | None
    critical: bool
    required_fields: tuple[str, ...] = ()
    fields: tuple[str, ...] = ()
    storage_kind: StorageKind = "observations"
    analysis_input: bool = False
    allow_missing: bool = False
    # 新增注册的采集内部/辅助数据集不改变既有 /api/data definitions 契约，
    # 仍通过注册表与数据集目录暴露；完整字段见 fields。
    expose_in_api_definitions: bool = True

    def __post_init__(self) -> None:
        if self.storage_kind not in ("observations", "table", "external"):
            raise ValueError(f"未知 storage_kind：{self.storage_kind}")
        if self.category not in _CATEGORY_ORDER:
            raise ValueError(f"未知数据集分类：{self.category}")
        missing = [field for field in self.required_fields if field not in self.fields]
        if missing:
            raise ValueError(f"{self.key} 的 required_fields 必须包含在 fields 中：{missing}")
        if self.fields and not set(self.required_fields) <= set(self.fields):
            raise ValueError(f"{self.key} 的 required_fields 不是 fields 的子集")
        if self.analysis_input and self.storage_kind != "observations":
            raise ValueError(f"{self.key} 为分析输入，必须存放在 observations")


_SPEC_LIST: tuple[DatasetSpec, ...] = (
    DatasetSpec(
        "sw_monthly", "申万一级行业月度估值", "核心估值", "申万宏源", "monthly", "点 / 倍 / %",
        max_age_days=50, critical=True,
        required_fields=("close", "pe", "pb", "dy"),
        fields=("close", "pe", "pb", "dy"),
        storage_kind="observations", analysis_input=True,
    ),
    DatasetSpec(
        "sw_weekly", "申万一级行业周度估值", "核心估值", "申万宏源", "weekly", "点 / 倍 / %",
        max_age_days=20, critical=False,
        required_fields=("close", "dy"), fields=("close", "dy"),
        storage_kind="observations", allow_missing=True,
    ),
    DatasetSpec(
        "sw_daily", "申万一级行业日度估值", "核心估值", "申万宏源", "daily", "点 / 倍 / %",
        max_age_days=12, critical=False,
        required_fields=("close", "pe", "pb", "dy"),
        fields=("close", "pe", "pb", "dy"),
        storage_kind="observations", analysis_input=True,
    ),
    DatasetSpec(
        "cs_index", "中证指数日度行情与 PE", "核心估值", "中证指数", "daily", "点 / 倍",
        max_age_days=10, critical=True,
        required_fields=("close", "pe"), fields=("close", "pe", "amount"),
        storage_kind="observations", analysis_input=True,
    ),
    DatasetSpec(
        "cs_dividend", "中证指数股息率", "核心估值", "中证指数", "daily", "%",
        max_age_days=15, critical=False,
        required_fields=("dy1", "dy2"), fields=("dy1", "dy2", "pe1", "pe2"),
        storage_kind="observations", analysis_input=True,
    ),
    DatasetSpec(
        "erp_history", "ERP 历史（日频）", "核心估值", "本地派生", "daily", "%",
        max_age_days=20, critical=False,
        required_fields=("erp",), fields=("erp",),
        storage_kind="observations", allow_missing=True,
    ),
    DatasetSpec(
        "sw_benchmark", "申万一级行业基准权重（中证全指）", "核心估值", "中证指数", "monthly", "%",
        max_age_days=45, critical=False,
        required_fields=("weight_pct",), fields=("weight_pct",),
        storage_kind="observations", allow_missing=True,
    ),
    DatasetSpec(
        "treasury", "10 年期国债收益率", "核心估值", "东方财富", "daily", "%",
        max_age_days=10, critical=True,
        required_fields=("cn10y",), fields=("cn10y", "cn2y"),
        storage_kind="observations", analysis_input=True,
    ),
    DatasetSpec(
        "legulegu_pe", "沪深300静态 PE（仅长历史补缺）", "核心估值", "乐咕乐股", "daily", "倍",
        max_age_days=15, critical=False,
        required_fields=("static_pe",), fields=("static_pe", "rolling_pe"),
        storage_kind="observations", analysis_input=True,
    ),
    DatasetSpec(
        "margin", "融资融券（沪深京合计）", "资金面与 ETF", "东方财富", "daily", "亿元 / % / 人",
        max_age_days=10, critical=False,
        required_fields=("margin_balance", "balance_ratio", "trade_amt_ratio"),
        fields=(
            "margin_balance", "balance_ratio", "trade_amt_ratio",
            "avg_guarantee_ratio", "fin_balance", "fin_buy_amt", "investor_num",
            "loan_balance", "loan_sell_amt", "margin_liab_investor_num",
            "margin_trade_amt", "operate_dept_num", "org_investor_num",
            "personal_investor_num", "sci_change_rate", "sci_close",
            "security_org_num", "total_guarantee",
        ),
        storage_kind="observations",
    ),
    DatasetSpec(
        "nt_shares", "ETF 交易所份额", "资金面与 ETF", "沪深交易所", "daily", "份",
        max_age_days=10, critical=False,
        required_fields=("shares",), fields=("shares",),
        storage_kind="observations",
    ),
    DatasetSpec(
        "nt_prices", "ETF 收盘价", "资金面与 ETF", "新浪财经", "daily", "元",
        max_age_days=10, critical=False,
        required_fields=("close",), fields=("close",),
        storage_kind="observations",
    ),
    DatasetSpec(
        "nt_holders", "ETF 前十大持有人定期报告", "资金面与 ETF", "基金定期报告", "半年 / 年度", "份 / %",
        max_age_days=220, critical=False,
        required_fields=("shares", "pct"), fields=("shares", "pct"),
        storage_kind="table", allow_missing=True,
    ),
    DatasetSpec(
        "nt_holder_reports", "ETF 定期报告持有人可用日与汇总", "资金面与 ETF",
        "基金定期报告 / 东方财富公告", "半年 / 年度", "只 / 份 / %",
        max_age_days=None, critical=False,
        required_fields=(),
        fields=("nt_holder_count", "nt_pct", "nt_shares", "publish_date", "top10_count"),
        storage_kind="observations",
    ),
    DatasetSpec(
        "etf_universe_shares", "全市场同指数 ETF 份额", "资金面与 ETF", "沪深交易所", "daily", "份",
        max_age_days=10, critical=False,
        required_fields=("shares",), fields=("shares",),
        storage_kind="observations",
    ),
    DatasetSpec(
        "etf_universe_prices", "全市场同指数 ETF 最新价", "资金面与 ETF", "新浪财经", "daily", "元",
        max_age_days=10, critical=False,
        required_fields=("close",), fields=("close",),
        storage_kind="observations",
    ),
    DatasetSpec(
        "etf_profile", "ETF 基金概况快照（成立日/规模/费率）", "资金面与 ETF", "天天基金 F10",
        "snapshot", "亿元 / % / YYYYMMDD",
        max_age_days=None, critical=False,
        required_fields=(),
        fields=(
            "aum_yi", "custody_fee_pct", "fee_total_pct", "fund_shares_yi",
            "inception_date", "inception_scale_yi", "mgmt_fee_pct",
        ),
        storage_kind="observations",
    ),
    DatasetSpec(
        "etf_nav", "宽基 ETF 日频净值", "资金面与 ETF", "东方财富", "daily", "元",
        max_age_days=10, critical=False,
        required_fields=("nav", "acc_nav"), fields=("nav", "acc_nav"),
        storage_kind="observations",
    ),
    DatasetSpec(
        "cs_index_long", "中证指数长历史", "市场与宏观", "历史归档 / 中证指数", "daily", "点 / 倍",
        max_age_days=45, critical=False,
        required_fields=("close", "pe"), fields=("close", "pe", "amount"),
        storage_kind="observations",
    ),
    # 综合赔率输入：只检查新鲜度（不阻断决策），字段缺失由 research odds 的覆盖率报告暴露。
    DatasetSpec(
        "lg_valuation", "全A估值（乐咕）", "赔率与另类资产", "乐咕乐股", "daily/monthly", "倍 / 比例 / %",
        max_age_days=15, critical=False,
        required_fields=("pb_median", "broken_net_ratio", "dy", "pe_ttm_median"),
        fields=(
            "pb_median", "broken_net_ratio", "dy", "pe_ttm_median",
            "broken_net_count", "congestion", "pb_ew", "pe_ttm_avg", "stock_count",
        ),
        storage_kind="observations",
    ),
    DatasetSpec(
        "macro_cn", "中国季度 GDP", "市场与宏观", "国家统计局", "quarterly", "% / 亿元",
        max_age_days=130, critical=False,
        required_fields=("gdp_yoy_nominal", "gdp_ttm"),
        fields=("gdp_yoy_nominal", "gdp_ttm", "gdp_level", "gdp_yoy_real_cum"),
        storage_kind="observations",
    ),
    DatasetSpec(
        "market_monthly", "沪深股市月度市值与成交额", "市场与宏观", "沪深交易所", "monthly", "亿元",
        max_age_days=50, critical=False,
        required_fields=("total_mcap", "amount", "turnover_mcap"),
        fields=("total_mcap", "amount", "turnover_mcap", "issued_share"),
        storage_kind="observations",
    ),
    DatasetSpec(
        "bond_index", "中债-新综合指数", "市场与宏观", "中国债券信息网", "daily", "点",
        max_age_days=15, critical=False,
        required_fields=("close",), fields=("close",),
        storage_kind="observations",
    ),
    DatasetSpec(
        "fund_issuance", "新成立基金发行份额", "市场与宏观", "东方财富", "monthly", "亿份",
        max_age_days=45, critical=False,
        required_fields=("shares_equity",),
        fields=("shares_equity", "count_equity", "shares_all"),
        storage_kind="observations",
    ),
    DatasetSpec(
        "market_snapshot", "全市场个股快照聚合", "市场与宏观", "腾讯行情", "daily", "家 / 倍 / 比例",
        max_age_days=10, critical=False,
        required_fields=("breadth_pct", "concentration"),
        fields=(
            "breadth_pct", "concentration", "amount_total", "broken_net_ratio",
            "down_count", "flat_count", "float_mcap", "pb_median",
            "pe_ttm_median", "total_mcap", "turnover_median", "up_count",
        ),
        storage_kind="observations",
    ),
    DatasetSpec(
        "market_snapshot_history", "全市场横截面聚合（历史回补）", "市场与宏观", "腾讯行情",
        "daily", "家 / 亿元 / 比例",
        max_age_days=None, critical=False,
        required_fields=("breadth_pct", "concentration"),
        fields=(
            "breadth_pct", "concentration", "amount_total", "change_median",
            "down_count", "flat_count", "up_count",
        ),
        storage_kind="observations",
    ),
    DatasetSpec(
        "treasury_long", "国债长历史（2Y/10Y）", "市场与宏观", "历史归档 / 东方财富", "daily", "%",
        max_age_days=45, critical=False,
        required_fields=("cn2y", "cn10y"), fields=("cn2y", "cn10y"),
        storage_kind="observations",
    ),
    DatasetSpec(
        "spx", "标普500长历史", "赔率与另类资产", "历史归档", "daily", "点",
        max_age_days=45, critical=False,
        required_fields=("close",), fields=("close",),
        storage_kind="observations",
    ),
    DatasetSpec(
        "gold", "黄金长历史", "赔率与另类资产",
        "上海黄金交易所 / 新浪财经（沪金主力连续 AU0）", "daily", "元/克",
        max_age_days=45, critical=False,
        required_fields=("close",), fields=("close",),
        storage_kind="observations",
    ),
    DatasetSpec(
        "soybean", "豆粕长历史", "赔率与另类资产", "历史归档", "daily", "点",
        max_age_days=45, critical=False,
        required_fields=("close",), fields=("close",),
        storage_kind="observations",
    ),
    # 资金面数据不参与正式决策，但必须可见；只检查新鲜度，不把行业字段当必填。
    DatasetSpec(
        "fund_positions", "主动权益基金股票仓位", "基金持仓研究", "天天基金", "quarterly", "%",
        max_age_days=120, critical=False,
        required_fields=(), fields=(),
        storage_kind="observations", allow_missing=True,
    ),
    DatasetSpec(
        "fund_holdings_top10", "主动权益基金前十大重仓", "基金持仓研究", "天天基金", "quarterly", "%",
        max_age_days=120, critical=False,
        required_fields=(), fields=(),
        storage_kind="observations", allow_missing=True,
    ),
    DatasetSpec(
        "fund_holdings_full", "主动权益基金全量持仓", "基金持仓研究", "天天基金", "semi-annual", "%",
        max_age_days=220, critical=False,
        required_fields=(), fields=(),
        storage_kind="observations", allow_missing=True,
    ),
    DatasetSpec(
        "fund_holdings_sample", "头部基金长历史样本持仓（2014-2024 冻结）", "基金持仓研究",
        "天天基金", "semi-annual", "%",
        max_age_days=None, critical=False,
        required_fields=(), fields=(),
        storage_kind="observations", allow_missing=True,
    ),
    DatasetSpec(
        "fund_industry_agg", "主动权益基金行业配置聚合", "基金持仓研究", "本地派生", "semi-annual", "%",
        max_age_days=220, critical=False,
        required_fields=(), fields=(),
        storage_kind="observations", allow_missing=True,
    ),
    DatasetSpec(
        "fund_nav", "基金规模/净值", "基金持仓研究", "天天基金", "quarterly", "亿元",
        max_age_days=120, critical=False,
        required_fields=(), fields=(),
        storage_kind="observations", allow_missing=True,
    ),
    # 2026-12 r3 漂移补齐：这三个数据集已存在于 observations，但此前未注册。
    # 元数据与既有目录回退值保持一致，避免改变 /api/data 的展示与顺序。
    DatasetSpec(
        "etf_universe_checkpoint", "ETF全市场抓取进度", "其他", "本地", "", "",
        max_age_days=None, critical=False,
        required_fields=(), fields=("done",),
        storage_kind="observations", allow_missing=True,
        expose_in_api_definitions=False,
    ),
    DatasetSpec(
        "fund_issuance_daily", "新成立基金发行份额（成立日）", "其他",
        "东方财富 F10 基本概况（逐只）", "daily", "",
        max_age_days=None, critical=False,
        required_fields=(), fields=("shares_equity", "count_equity"),
        storage_kind="observations", allow_missing=True,
        expose_in_api_definitions=False,
    ),
    DatasetSpec(
        "ndx", "纳斯达克100", "其他", "新浪财经", "", "",
        max_age_days=None, critical=False,
        required_fields=(), fields=("close",),
        storage_kind="observations", allow_missing=True,
        expose_in_api_definitions=False,
    ),
)

DATASET_SPECS: dict[str, DatasetSpec] = {spec.key: spec for spec in _SPEC_LIST}
SPECS = DATASET_SPECS


def _spec_as_dict(spec: DatasetSpec) -> dict[str, Any]:
    return {
        "title": spec.title,
        "category": spec.category,
        "provider": spec.provider,
        "frequency": spec.frequency,
        "unit": spec.unit,
        # 兼容旧调用方对 max_age 的读取；新代码使用 max_age_days。
        "max_age": spec.max_age_days,
        "max_age_days": spec.max_age_days,
        "critical": spec.critical,
        "fields": list(spec.fields),
        "required_fields": list(spec.required_fields),
        "storage_kind": spec.storage_kind,
        "analysis_input": spec.analysis_input,
        "allow_missing": spec.allow_missing,
    }


DATASETS: dict[str, dict[str, Any]] = {
    spec.key: _spec_as_dict(spec) for spec in DATASET_SPECS.values()
}


def api_dataset_definitions() -> dict[str, dict[str, Any]]:
    """既有 /api/data definitions 契约：fields 仅保留门禁必填字段。"""
    result: dict[str, dict[str, Any]] = {}
    for spec in DATASET_SPECS.values():
        if not spec.expose_in_api_definitions:
            continue
        result[spec.key] = {
            "title": spec.title,
            "category": spec.category,
            "provider": spec.provider,
            "frequency": spec.frequency,
            "unit": spec.unit,
            "max_age": spec.max_age_days,
            "critical": spec.critical,
            "fields": list(spec.required_fields),
        }
    return result


ANALYSIS_INPUTS: tuple[str, ...] = tuple(
    spec.key for spec in DATASET_SPECS.values() if spec.analysis_input
)

# 类别顺序由注册表出现过的类别派生，始终保留“其他”兜底分组。
CATEGORY_ORDER: list[str] = [
    name
    for name in _CATEGORY_ORDER
    if name == "其他" or any(spec.category == name for spec in DATASET_SPECS.values())
]


def dataset_definition(key: str) -> dict[str, Any]:
    """兼容旧调用方：返回注册表条目；未注册数据集显式标记。"""
    spec = DATASET_SPECS.get(key)
    if spec is not None:
        return DATASETS[key]
    return {
        "title": key,
        "category": "其他",
        "provider": "",
        "frequency": "",
        "unit": "",
        "max_age": None,
        "max_age_days": None,
        "critical": False,
        "fields": [],
        "required_fields": [],
        "storage_kind": "external",
        "analysis_input": False,
        "allow_missing": False,
    }


def validate_observation_datasets(keys: Iterable[str]) -> None:
    """契约门禁：observations 中出现的每个数据集都必须以 observations 类型注册。"""
    unknown = sorted(
        {
            str(key)
            for key in keys
            if str(key) not in DATASET_SPECS
            or DATASET_SPECS[str(key)].storage_kind != "observations"
        }
    )
    if unknown:
        raise ValueError(f"存在未注册的 observations 数据集：{', '.join(unknown)}")
