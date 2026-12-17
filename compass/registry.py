"""单一数据集注册表：质量门禁、存储类型与字段清单的权威定义。

v7 清理后仅保留核心决策、建议层、资金面/基金研究与离线赔率研究实际使用的
数据集。主动基金 2014–2024 长历史明细已冷归档到 `归档/数据冷库/`，其聚合结果
仍留在主库 `fund_industry_agg`。
"""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, Literal

StorageKind = Literal["observations", "table", "external"]

_CATEGORY_ORDER = ("核心估值", "市场与宏观", "资金面与 ETF", "基金持仓研究", "赔率与另类资产")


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
    allow_missing: bool = False
    expose_in_api_definitions: bool = True

    def __post_init__(self) -> None:
        if self.storage_kind not in ("observations", "table", "external"):
            raise ValueError(f"未知 storage_kind：{self.storage_kind}")
        if self.category not in _CATEGORY_ORDER:
            raise ValueError(f"未知数据集分类：{self.category}")
        missing = [field for field in self.required_fields if field not in self.fields]
        if missing:
            raise ValueError(f"{self.key} 的 required_fields 必须包含在 fields 中：{missing}")


_SPEC_LIST: tuple[DatasetSpec, ...] = (
    # ---------------- 核心估值与决策输入 ----------------
    DatasetSpec(
        "sw_monthly", "申万一级行业月度估值", "核心估值", "申万宏源", "monthly", "点 / 倍 / %",
        max_age_days=50, critical=True,
        required_fields=("close", "pe", "pb", "dy"), fields=("close", "pe", "pb", "dy"),
    ),
    DatasetSpec(
        "sw_daily", "申万一级行业日度估值", "核心估值", "申万宏源", "daily", "点 / 倍 / %",
        max_age_days=12, critical=False,
        required_fields=("close", "pe", "pb", "dy"), fields=("close", "pe", "pb", "dy"),
        allow_missing=True,
    ),
    DatasetSpec(
        "cs_index", "中证指数长历史（行情与 PE）", "核心估值", "中证指数 / 历史归档", "daily", "点 / 倍",
        max_age_days=16, critical=True,
        required_fields=("close", "pe"), fields=("close", "pe", "amount"),
    ),
    DatasetSpec(
        "treasury", "国债收益率（2Y/10Y）", "核心估值", "东方财富 / 历史归档", "daily", "%",
        max_age_days=10, critical=True,
        required_fields=("cn10y",), fields=("cn2y", "cn10y"),
    ),
    DatasetSpec(
        "legulegu_pe", "沪深300静态 PE（长历史补缺）", "核心估值", "乐咕乐股", "daily", "倍",
        max_age_days=15, critical=False,
        required_fields=("static_pe",), fields=("static_pe", "rolling_pe"),
    ),
    DatasetSpec(
        "sw_benchmark", "申万一级行业基准权重（中证全指）", "核心估值", "中证指数", "monthly", "%",
        max_age_days=45, critical=False,
        required_fields=("weight_pct",), fields=("weight_pct",), allow_missing=True,
    ),
    # ---------------- 市场与宏观 ----------------
    DatasetSpec(
        "market_monthly", "沪深股市月度市值与成交额", "市场与宏观", "沪深交易所", "monthly", "亿元",
        max_age_days=50, critical=False,
        required_fields=("total_mcap", "amount", "turnover_mcap"),
        fields=("total_mcap", "amount", "turnover_mcap", "issued_share"),
    ),
    DatasetSpec(
        "fund_issuance", "新成立基金发行份额", "市场与宏观", "东方财富", "monthly", "亿份",
        max_age_days=45, critical=False,
        required_fields=("shares_equity",), fields=("shares_equity", "count_equity", "shares_all"),
    ),
    DatasetSpec(
        "fund_issuance_daily", "新成立基金发行份额（成立日）", "市场与宏观",
        "东方财富 F10 基本概况（逐只）", "daily", "亿份",
        max_age_days=None, critical=False,
        required_fields=("shares_equity",), fields=("shares_equity", "count_equity"),
        allow_missing=True, expose_in_api_definitions=False,
    ),
    DatasetSpec(
        "macro_cn", "中国季度 GDP", "市场与宏观", "国家统计局", "quarterly", "% / 亿元",
        max_age_days=130, critical=False,
        required_fields=("gdp_yoy_nominal", "gdp_ttm"),
        fields=("gdp_yoy_nominal", "gdp_ttm", "gdp_level", "gdp_yoy_real_cum"),
        allow_missing=True,
    ),
    DatasetSpec(
        "bond_index", "中债-新综合指数", "市场与宏观", "中国债券信息网", "daily", "点",
        max_age_days=15, critical=False,
        required_fields=("close",), fields=("close",), allow_missing=True,
    ),
    # ---------------- 资金面与 ETF ----------------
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
    ),
    DatasetSpec(
        "nt_shares", "ETF 交易所份额", "资金面与 ETF", "沪深交易所", "daily", "份",
        max_age_days=10, critical=False,
        required_fields=("shares",), fields=("shares",),
    ),
    DatasetSpec(
        "nt_prices", "ETF 收盘价", "资金面与 ETF", "新浪财经", "daily", "元",
        max_age_days=10, critical=False,
        required_fields=("close",), fields=("close",),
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
    ),
    DatasetSpec(
        "etf_universe_shares", "全市场同指数 ETF 份额", "资金面与 ETF", "沪深交易所", "daily", "份",
        max_age_days=10, critical=False,
        required_fields=("shares",), fields=("shares",),
    ),
    DatasetSpec(
        "etf_universe_prices", "全市场同指数 ETF 最新价", "资金面与 ETF", "新浪财经", "daily", "元",
        max_age_days=10, critical=False,
        required_fields=("close",), fields=("close",),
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
    ),
    DatasetSpec(
        "etf_nav", "宽基 ETF 日频净值", "资金面与 ETF", "东方财富", "daily", "元",
        max_age_days=10, critical=False,
        required_fields=("nav", "acc_nav"), fields=("nav", "acc_nav"),
    ),
    DatasetSpec(
        "etf_universe_checkpoint", "ETF 全市场抓取进度", "资金面与 ETF", "本地", "", "",
        max_age_days=None, critical=False,
        required_fields=(), fields=("done",), allow_missing=True, expose_in_api_definitions=False,
    ),
    # ---------------- 基金持仓研究 ----------------
    DatasetSpec(
        "fund_positions", "主动权益基金股票仓位", "基金持仓研究", "天天基金", "quarterly", "%",
        max_age_days=120, critical=False,
        required_fields=(), fields=(), allow_missing=True,
    ),
    DatasetSpec(
        "fund_holdings_top10", "主动权益基金前十大重仓", "基金持仓研究", "天天基金", "quarterly", "%",
        max_age_days=120, critical=False,
        required_fields=(), fields=(), allow_missing=True,
    ),
    DatasetSpec(
        "fund_holdings_full", "主动权益基金全量持仓", "基金持仓研究", "天天基金", "semi-annual", "%",
        max_age_days=220, critical=False,
        required_fields=(), fields=(), allow_missing=True,
    ),
    DatasetSpec(
        "fund_industry_agg", "主动权益基金行业配置聚合", "基金持仓研究", "本地派生", "semi-annual", "%",
        max_age_days=220, critical=False,
        required_fields=(), fields=(), allow_missing=True,
    ),
    DatasetSpec(
        "fund_nav", "基金规模/净值", "基金持仓研究", "天天基金", "quarterly", "亿元",
        max_age_days=120, critical=False,
        required_fields=(), fields=(), allow_missing=True,
    ),
    # ---------------- 赔率与另类资产（离线研究/可选核心） ----------------
    DatasetSpec(
        "lg_valuation", "全A估值（乐咕）", "赔率与另类资产", "乐咕乐股", "daily/monthly", "倍 / 比例 / %",
        max_age_days=15, critical=False,
        required_fields=("pb_median", "broken_net_ratio", "dy", "pe_ttm_median"),
        fields=(
            "pb_median", "broken_net_ratio", "dy", "pe_ttm_median",
            "broken_net_count", "congestion", "pb_ew", "pe_ttm_avg", "stock_count",
        ),
    ),
    DatasetSpec(
        "market_snapshot", "全市场个股快照聚合", "赔率与另类资产", "腾讯行情", "daily", "家 / 倍 / 比例",
        max_age_days=10, critical=False,
        required_fields=("breadth_pct", "concentration"),
        fields=(
            "breadth_pct", "concentration", "amount_total", "broken_net_ratio",
            "down_count", "flat_count", "float_mcap", "pb_median",
            "pe_ttm_median", "total_mcap", "turnover_median", "up_count",
        ),
        allow_missing=True,
    ),
    DatasetSpec(
        "market_snapshot_history", "全市场横截面聚合（历史回补）", "赔率与另类资产", "腾讯行情",
        "daily", "家 / 亿元 / 比例",
        max_age_days=None, critical=False,
        required_fields=("breadth_pct", "concentration"),
        fields=(
            "breadth_pct", "concentration", "amount_total", "change_median",
            "down_count", "flat_count", "up_count",
        ),
        allow_missing=True,
    ),
    DatasetSpec(
        "spx", "标普500长历史", "赔率与另类资产", "历史归档", "daily", "点",
        max_age_days=45, critical=False,
        required_fields=("close",), fields=("close",), allow_missing=True,
    ),
    DatasetSpec(
        "ndx", "纳斯达克100", "赔率与另类资产", "新浪财经", "daily", "点",
        max_age_days=45, critical=False,
        required_fields=("close",), fields=("close",), allow_missing=True,
    ),
    DatasetSpec(
        "gold", "黄金长历史", "赔率与另类资产",
        "上海黄金交易所 / 新浪财经（沪金主力连续 AU0）", "daily", "元/克",
        max_age_days=45, critical=False,
        required_fields=("close",), fields=("close",), allow_missing=True,
    ),
)

DATASET_SPECS: dict[str, DatasetSpec] = {spec.key: spec for spec in _SPEC_LIST}
SPECS = DATASET_SPECS

# 冷归档数据集：不进入主库质量门禁，仅作文档/说明。
COLD_ARCHIVE_SPECS: dict[str, dict[str, Any]] = {
    "fund_holdings_sample": {
        "title": "主动权益基金长历史样本持仓（2014–2024 冻结）",
        "path": "归档/数据冷库/fund_holdings_sample_2014_2024.db",
        "rows": 326118,
        "note": "长历史明细冷归档；主库保留 fund_industry_agg 聚合结果，页面与研究默认不再读取明细。",
    }
}


def _spec_as_dict(spec: DatasetSpec) -> dict[str, Any]:
    return {
        "title": spec.title,
        "category": spec.category,
        "provider": spec.provider,
        "frequency": spec.frequency,
        "unit": spec.unit,
        "max_age": spec.max_age_days,
        "max_age_days": spec.max_age_days,
        "critical": spec.critical,
        "fields": list(spec.fields),
        "required_fields": list(spec.required_fields),
        "storage_kind": spec.storage_kind,
        "allow_missing": spec.allow_missing,
    }


DATASETS: dict[str, dict[str, Any]] = {spec.key: _spec_as_dict(spec) for spec in DATASET_SPECS.values()}


def api_dataset_definitions() -> dict[str, dict[str, Any]]:
    """数据集目录契约：fields 仅保留门禁必填字段。"""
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


CATEGORY_ORDER: list[str] = [
    name for name in _CATEGORY_ORDER if any(spec.category == name for spec in DATASET_SPECS.values())
]


def dataset_definition(key: str) -> dict[str, Any]:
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
        "allow_missing": False,
    }


def validate_observation_datasets(keys: Iterable[str]) -> None:
    """契约门禁：observations 中出现的每个数据集都必须以 observations 类型注册。"""
    unknown = sorted(
        {
            str(key)
            for key in keys
            if str(key) not in DATASET_SPECS or DATASET_SPECS[str(key)].storage_kind != "observations"
        }
    )
    if unknown:
        raise ValueError(f"存在未注册的 observations 数据集：{', '.join(unknown)}")
