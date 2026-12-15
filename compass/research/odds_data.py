"""综合赔率复刻的本地数据包：模板、CSV 导入校验、DB 覆盖率检查。

定位：让用户在本机用「已有库 + 手工补数」跑通复刻，不联网、不改正式配置、不改 schema。

三条边界：
1. 只读 DB（`sqlite3` 直连 `observations`），不建库、不迁移、不写库；
2. 模板只写表头与单位说明，不填任何假数据；
3. 导入的 CSV 只用于研究口径：缺失值保留 NaN（绝不填 0），
   GDP 缺发布日则按「不可用」处理（禁止按所属期回填）。
"""

from __future__ import annotations

import csv
import json
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from compass.research.odds import (
    LAG_DAYS,
    SPEC,
    RawInputs,
    _monthly_series,
    _pit_align,
    _pit_series,
)

TEMPLATE_DIR = Path("数据模板") / "综合赔率"

# 每项细分指标依赖的输入序列；用于判断「补齐哪些 CSV 后指标可算」
INDICATOR_INPUTS: dict[str, tuple[str, ...]] = {
    "v1_macro_pe_deviation": ("pe_all_a", "gdp_yoy"),
    "v2_buffett": ("total_mcap", "gdp_yoy"),
    "v3_pb_median": ("pb_median",),
    "v4_broken_net": ("broken_net",),
    "b1_erp_spread": ("pe_all_a", "cn10y"),
    "b2_dy_spread": ("dy_all_a", "cn10y"),
    "s1_breadth": ("breadth_pct", "index_drawdown"),
    "s2_concentration": ("concentration",),
    "s3_turnover": ("turnover",),
    "s4_fund_issuance": ("fund_issuance",),
    "l1_margin_yoy": ("margin_balance",),
    "l2_guarantee_ratio": ("guarantee_ratio",),
    "r1_vol_spread": ("equity_ret_all_a", "bond_ret"),
    "r2_equity_vol_3y": ("equity_ret_all_a",),
}


class OddsDataError(ValueError):
    """CSV 结构性问题（缺列、日期不可解析等），必须修好再导入。"""


@dataclass(frozen=True)
class SeriesSpec:
    key: str
    title: str
    klass: str  # A：库内已有；B：需新数据源；C：横截面只能从现在积累
    dataset: str
    field: str
    frequency: str
    unit: str
    feeds: tuple[str, ...]
    agg: str = "last"  # last：取月末最后观测；compound：月度复利（收益类）
    extra_columns: tuple[str, ...] = ()
    note: str = ""


SERIES: tuple[SeriesSpec, ...] = (
    SeriesSpec(
        key="cn10y",
        title="10 年期国债收益率",
        klass="A",
        dataset="treasury_long",
        field="cn10y",
        frequency="日",
        unit="%",
        feeds=("b1_erp_spread", "b2_dy_spread"),
        note="已入库；T+0",
    ),
    SeriesSpec(
        key="margin_balance",
        title="两融余额（沪深京合计）",
        klass="A",
        dataset="margin",
        field="margin_balance",
        frequency="日",
        unit="亿元",
        feeds=("l1_margin_yoy",),
        note="已入库；2012-09 起",
    ),
    SeriesSpec(
        key="guarantee_ratio",
        title="两融平均维持担保比例",
        klass="A",
        dataset="margin",
        field="avg_guarantee_ratio",
        frequency="日",
        unit="%",
        feeds=("l2_guarantee_ratio",),
        note="已入库；2012-09 起",
    ),
    SeriesSpec(
        key="pe_all_a",
        title="万得全A P/E-TTM（或中证全指 000985 同口径）",
        klass="B",
        dataset="wind",
        field="pe_ttm",
        frequency="日",
        unit="倍",
        feeds=("v1_macro_pe_deviation", "b1_erp_spread"),
        note="原文为万得全A；用沪深300 属代理，不能写进本模板",
    ),
    SeriesSpec(
        key="gdp_yoy",
        title="名义 GDP 当季同比",
        klass="B",
        dataset="nbs",
        field="gdp_yoy",
        frequency="季",
        unit="%",
        feeds=("v1_macro_pe_deviation", "v2_buffett"),
        extra_columns=("release_date",),
        note="必须带 release_date（初值发布日）；缺失则整项按不可用处理",
    ),
    SeriesSpec(
        key="total_mcap",
        title="全A 总市值",
        klass="B",
        dataset="exchange",
        field="total_mcap",
        frequency="日",
        unit="亿元",
        feeds=("v2_buffett",),
        note="交易所月报口径含限售市值，需与 GDP 同为现价",
    ),
    SeriesSpec(
        key="pb_median",
        title="全A 个股 PB 中位数",
        klass="C",
        dataset="snapshot",
        field="pb_median",
        frequency="日",
        unit="倍",
        feeds=("v3_pb_median",),
        note="需全市场个股 PB 横截面；历史不可回补，只能逐日积累",
    ),
    SeriesSpec(
        key="broken_net",
        title="全A 破净率",
        klass="C",
        dataset="snapshot",
        field="broken_net",
        frequency="日",
        unit="%",
        feeds=("v4_broken_net",),
        note="PB<1 个股数 / 全部A股数；不可回补",
    ),
    SeriesSpec(
        key="dy_all_a",
        title="全A 近 12 个月股息率",
        klass="B",
        dataset="csindex",
        field="dy",
        frequency="日",
        unit="%",
        feeds=("b2_dy_spread",),
        note="可用中证全指股息率；口径需与 10Y 一致",
    ),
    SeriesSpec(
        key="breadth_pct",
        title="市场宽度（上涨家数占比的分位原值）",
        klass="C",
        dataset="snapshot",
        field="breadth",
        frequency="日",
        unit="比例（0-1）",
        feeds=("s1_breadth",),
        note="需全市场涨跌家数；不可回补",
    ),
    SeriesSpec(
        key="index_drawdown",
        title="全A 指数距 52 周高点的回撤",
        klass="B",
        dataset="wind",
        field="drawdown",
        frequency="日",
        unit="比例（负值=回撤）",
        feeds=("s1_breadth",),
        note="由全A 指数日线自算：close / 滚动252日最高 − 1；指数历史可回补",
    ),
    SeriesSpec(
        key="concentration",
        title="成交集中度（头部成交额占比）",
        klass="C",
        dataset="snapshot",
        field="concentration",
        frequency="日",
        unit="比例（0-1）",
        feeds=("s2_concentration",),
        note="原文未给公式，需先定口径；不可回补",
    ),
    SeriesSpec(
        key="turnover",
        title="全A 换手率",
        klass="B",
        dataset="exchange",
        field="turnover",
        frequency="日",
        unit="%",
        feeds=("s3_turnover",),
        note="成交额/自由流通市值；交易所月报可回溯",
    ),
    SeriesSpec(
        key="fund_issuance",
        title="新成立基金发行份额",
        klass="B",
        dataset="amac",
        field="fund_issuance",
        frequency="月",
        unit="亿份",
        feeds=("s4_fund_issuance",),
        note="按当期成立统计并保留已清盘，避免幸存者偏差",
    ),
    SeriesSpec(
        key="equity_ret_all_a",
        title="全A 指数日收益率",
        klass="B",
        dataset="wind",
        field="ret",
        frequency="日",
        unit="小数（0.01=1%）",
        feeds=("r1_vol_spread", "r2_equity_vol_3y"),
        agg="compound",
        note="用全A 指数；沪深300 属代理",
    ),
    SeriesSpec(
        key="bond_ret",
        title="债券指数日收益率",
        klass="B",
        dataset="chinabond",
        field="ret",
        frequency="日",
        unit="小数（0.01=1%）",
        feeds=("r1_vol_spread",),
        agg="compound",
        note="中债总财富/中证全债；不得用国债收益率变动顶替",
    ),
)

SERIES_BY_KEY = {item.key: item for item in SERIES}


def template_keys() -> tuple[str, ...]:
    """只给 B/C 类出模板：A 类已在库里，不需要手工填。"""
    return tuple(item.key for item in SERIES if item.klass in ("B", "C"))


def _template_text(spec: SeriesSpec) -> str:
    columns = ["date", "value", *spec.extra_columns]
    lines = [
        f"# 序列：{spec.key}（{spec.title}）",
        f"# 频率：{spec.frequency}；单位：{spec.unit}",
        f"# 来源类别：{spec.klass}（B=需新数据源，C=横截面只能从现在积累）",
        f"# 用途：{'、'.join(spec.feeds)}",
        f"# 说明：{spec.note}",
        "# 填写规则：只填 date 与 value；缺失留空（导入后保持 NaN，禁止填 0）",
    ]
    if spec.extra_columns:
        lines.append("# release_date 为数据发布日（YYYY-MM-DD），缺发布日的行会被判为不可用")
    lines.append(",".join(columns))
    return "\n".join(lines) + "\n"


def write_templates(out_dir: str | Path, keys: tuple[str, ...] | None = None) -> list[Path]:
    """生成空 CSV 模板（仅表头 + 单位说明），不写任何数据行。"""
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)
    wanted = keys or template_keys()
    written: list[Path] = []
    for key in wanted:
        spec = SERIES_BY_KEY[key]
        path = target / f"{key}.csv"
        path.write_text(_template_text(spec), encoding="utf-8")
        written.append(path)
    index = target / "_序列规格.csv"
    rows = ["key,title,klass,dataset,field,frequency,unit,feeds,note"]
    for spec in SERIES:
        if spec.key not in wanted:
            continue
        rows.append(
            ",".join(
                [
                    spec.key,
                    spec.title,
                    spec.klass,
                    spec.dataset,
                    spec.field,
                    spec.frequency,
                    spec.unit,
                    "|".join(spec.feeds),
                    spec.note,
                ]
            )
        )
    index.write_text("\n".join(rows) + "\n", encoding="utf-8")
    written.append(index)
    return written


@dataclass
class ImportResult:
    series: dict[str, pd.Series] = field(default_factory=dict)
    extra: dict[str, pd.Series] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    files: list[str] = field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        return {
            "series": {k: int(v.notna().sum()) for k, v in self.series.items()},
            "warnings": self.warnings,
            "files": self.files,
        }


def _read_rows(path: Path) -> tuple[list[str], list[tuple[int, list[str]]]]:
    """读 CSV：跳过 # 注释与空行，返回 (表头, [(行号, 单元格)])。"""
    header: list[str] | None = None
    rows: list[tuple[int, list[str]]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        for lineno, raw in enumerate(csv.reader(handle), start=1):
            if not raw or not any(cell.strip() for cell in raw):
                continue
            if raw[0].lstrip().startswith("#"):
                continue
            cells = [cell.strip() for cell in raw]
            if header is None:
                header = [cell.lower() for cell in cells]
                continue
            rows.append((lineno, cells))
    if header is None:
        raise OddsDataError(f"{path.name}：缺少表头（至少需要 date,value）")
    return header, rows


def load_csv(path: str | Path, spec: SeriesSpec) -> tuple[pd.Series, pd.Series | None, list[str]]:
    """读取单个序列 CSV，返回 (值序列, 发布日序列或 None, 警告)。"""
    p = Path(path)
    header, rows = _read_rows(p)
    missing = [name for name in ("date", "value", *spec.extra_columns) if name not in header]
    if missing:
        raise OddsDataError(f"{p.name}：缺少必需列 {missing}（实际表头 {header}）")
    if not rows:
        return pd.Series(dtype=float), None, [f"{p.name}：只有表头，没有数据行（保持缺失）"]

    idx_date = header.index("date")
    idx_value = header.index("value")
    idx_release = header.index("release_date") if "release_date" in header else None

    dates: list[pd.Timestamp] = []
    values: list[float] = []
    releases: list[pd.Timestamp | None] = []
    warnings: list[str] = []
    bad_dates = 0
    for lineno, cells in rows:
        raw_date = cells[idx_date] if idx_date < len(cells) else ""
        if not raw_date:
            bad_dates += 1
            continue
        parsed = pd.to_datetime(raw_date, errors="coerce")
        if pd.isna(parsed):
            raise OddsDataError(f"{p.name} 第 {lineno} 行：日期无法解析 {raw_date!r}")
        raw_value = cells[idx_value] if idx_value < len(cells) else ""
        if raw_value == "":
            value = float("nan")  # 空值保留为 NaN，绝不填 0
        else:
            value = pd.to_numeric(raw_value, errors="coerce")
            if pd.isna(value):
                warnings.append(f"{p.name} 第 {lineno} 行：value 非数值 {raw_value!r}，按缺失处理")
                value = float("nan")
        dates.append(pd.Timestamp(parsed))
        values.append(float(value))
        if idx_release is None:
            releases.append(None)
        else:
            raw_release = cells[idx_release] if idx_release < len(cells) else ""
            if raw_release == "":
                releases.append(None)
            else:
                rel = pd.to_datetime(raw_release, errors="coerce")
                if pd.isna(rel):
                    warnings.append(f"{p.name} 第 {lineno} 行：release_date 无法解析 {raw_release!r}，按缺失处理")
                    releases.append(None)
                else:
                    releases.append(pd.Timestamp(rel))

    if bad_dates:
        warnings.append(f"{p.name}：{bad_dates} 行缺日期，已跳过")

    frame = pd.DataFrame({"value": values}, index=pd.DatetimeIndex(dates)).sort_index()
    dup = int(frame.index.duplicated().sum())
    if dup:
        warnings.append(f"{p.name}：{dup} 个重复日期，保留最后一条")
        frame = frame[~frame.index.duplicated(keep="last")]
    values_series = frame["value"].astype(float)

    release_series = None
    if idx_release is not None:
        rel_frame = pd.Series(
            [r if r is not None else pd.NaT for r in releases], index=pd.DatetimeIndex(dates)
        ).sort_index()
        rel_frame = rel_frame[~rel_frame.index.duplicated(keep="last")]
        release_series = rel_frame
        if rel_frame.notna().sum() == 0:
            warnings.append(f"{p.name}：release_date 全部为空，GDP 将按不可用处理")
    return values_series, release_series, warnings


def _to_monthly(spec: SeriesSpec, s: pd.Series) -> pd.Series:
    s = pd.to_numeric(s, errors="coerce").dropna()
    if s.empty:
        return s
    if spec.agg == "compound":
        monthly = (1.0 + s).resample("ME").prod() - 1.0
    else:
        monthly = _monthly_series(s)
    monthly.index = monthly.index.to_period("M").to_timestamp("M")
    return monthly


def import_dir(
    in_dir: str | Path,
    keys: tuple[str, ...] | None = None,
    *,
    strict: bool = True,
) -> ImportResult:
    """读取目录下已填好的 CSV；结构性错误抛 OddsDataError。"""
    source = Path(in_dir)
    if not source.exists():
        raise OddsDataError(f"输入目录不存在：{source}")
    wanted = keys or template_keys()
    result = ImportResult()
    for key in wanted:
        spec = SERIES_BY_KEY[key]
        path = source / f"{key}.csv"
        if not path.exists():
            continue
        values, release, warnings = load_csv(path, spec)
        result.warnings.extend(warnings)
        result.files.append(path.name)
        monthly = _to_monthly(spec, values)
        if monthly.empty:
            continue
        result.series[key] = monthly
        if spec.extra_columns and release is not None:
            rel = release.dropna()
            if not rel.empty:
                # 把发布日折叠成「每个报告期一个发布日」，供 _pit_align 使用
                result.extra["gdp_release"] = rel.groupby(rel.index).max()
    if strict and not result.series:
        raise OddsDataError(f"{source} 下没有任何可导入的序列（应包含 {wanted[0]}.csv 等）")
    return result


def merge_inputs(base: RawInputs, imported: ImportResult) -> RawInputs:
    """把 CSV 数据按 point-in-time 规则合并进 RawInputs（缺失保留 NaN）。"""
    cal = base.calendar
    out = RawInputs(calendar=cal, series=dict(base.series), reasons=dict(base.reasons), pit=dict(base.pit))
    data = dict(imported.series)

    # GDP 特殊：没有发布日就不许用（禁止按所属期回填）
    if "gdp_yoy" in data:
        release = imported.extra.get("gdp_release")
        if release is None or release.dropna().empty:
            out.reasons["gdp_yoy"] = "CSV 有值但缺 release_date，按不可用处理（禁止按所属期回填）"
            out.reasons["gdp_release"] = "CSV 缺 release_date"
            data.pop("gdp_yoy")
        else:
            out.series["gdp_yoy"] = _pit_align(data.pop("gdp_yoy"), release, cal)
            out.pit["gdp_yoy"] = "CSV 提供，按 release_date 对齐"
            out.reasons.pop("gdp_yoy", None)
            out.reasons.pop("gdp_release", None)

    for key, s in data.items():
        aligned = _pit_series(s, cal, key)
        if aligned is None:
            out.reasons[key] = "CSV 无有效数值"
            continue
        out.series[key] = aligned
        lag = LAG_DAYS.get(key, 1)
        out.pit[key] = f"CSV 提供，保守滞后 {lag} 天"
        out.reasons.pop(key, None)
    return out


def check_db_coverage(db_path: str | Path, baseline: str = "2005-01-01") -> dict[str, Any]:
    """只读检查 observations 里 A 类序列的首末日期与覆盖率。"""
    path = Path(db_path)
    if not path.exists():
        return {"db": str(path), "exists": False, "rows": [], "error": f"数据库不存在：{path}"}
    rows: list[dict[str, Any]] = []
    try:
        conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    except sqlite3.Error as exc:  # pragma: no cover - 权限/损坏
        return {"db": str(path), "exists": True, "rows": [], "error": f"无法打开数据库：{exc}"}
    try:
        base = pd.Timestamp(baseline)
        for spec in SERIES:
            if spec.klass != "A":
                continue
            row = {
                "key": spec.key,
                "dataset": spec.dataset,
                "field": spec.field,
                "frequency": spec.frequency,
                "unit": spec.unit,
                "rows": 0,
                "months": 0,
                "first": None,
                "last": None,
                "coverage_span": 0.0,
                "coverage_since_baseline": 0.0,
            }
            try:
                cur = conn.execute(
                    "SELECT COUNT(*), MIN(date), MAX(date) FROM observations WHERE dataset=? AND field=?",
                    (spec.dataset, spec.field),
                )
                count, first, last = cur.fetchone()
                months = conn.execute(
                    "SELECT COUNT(DISTINCT substr(date,1,7)) FROM observations WHERE dataset=? AND field=?",
                    (spec.dataset, spec.field),
                ).fetchone()[0]
            except sqlite3.Error as exc:
                row["error"] = f"查询失败：{exc}"
                rows.append(row)
                continue
            row["rows"] = int(count or 0)
            row["months"] = int(months or 0)
            if first and last:
                row["first"] = str(first)[:10]
                row["last"] = str(last)[:10]
                span = len(pd.date_range(pd.Timestamp(first).to_period("M").to_timestamp("M"),
                                         pd.Timestamp(last).to_period("M").to_timestamp("M"), freq="ME"))
                since = len(pd.date_range(base.to_period("M").to_timestamp("M"),
                                          pd.Timestamp(last).to_period("M").to_timestamp("M"), freq="ME"))
                row["coverage_span"] = round(row["months"] / span, 4) if span else 0.0
                row["coverage_since_baseline"] = round(row["months"] / since, 4) if since else 0.0
            rows.append(row)
    finally:
        conn.close()
    return {"db": str(path), "exists": True, "baseline": baseline, "rows": rows}


def indicator_availability(available_inputs: set[str]) -> list[dict[str, Any]]:
    """按输入序列是否可得，判断 14 项指标哪些能算。"""
    out: list[dict[str, Any]] = []
    for item in SPEC:
        need = INDICATOR_INPUTS.get(item.key, ())
        missing = [key for key in need if key not in available_inputs]
        out.append(
            {
                "key": item.key,
                "name": item.name,
                "requires": list(need),
                "missing": missing,
                "computable": not missing,
            }
        )
    return out


def _write_report(out_dir: Path, payload: dict[str, Any]) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "odds_data.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    lines = [
        "# 综合赔率数据就绪度",
        "",
        f"- 生成时间：{payload['generated_at']}",
        f"- 数据库：{payload['db']}（{'存在' if payload['db_exists'] else '不存在'}）",
        "",
        "## 1. A 类序列（库内已抓取）",
        "",
        "| 序列 | dataset.field | 行数 | 月数 | 首个 | 末个 | 区间内覆盖率 | 2005 起覆盖率 |",
        "|---|---|---:|---:|---|---|---:|---:|",
    ]
    for row in payload["coverage"]["rows"]:
        lines.append(
            f"| {row['key']} | {row['dataset']}.{row['field']} | {row['rows']} | {row['months']} | "
            f"{row['first'] or '—'} | {row['last'] or '—'} | "
            f"{row['coverage_span']:.0%} | {row['coverage_since_baseline']:.0%} |"
        )
    if payload["coverage"].get("error"):
        lines += ["", f"> {payload['coverage']['error']}"]
    lines += ["", "## 2. 指标可用性（按当前可得输入）", "", "| 指标 | 依赖 | 缺失 | 可算 |", "|---|---|---|---|"]
    for row in payload["indicators"]:
        lines.append(
            f"| {row['name']} | {', '.join(row['requires']) or '—'} | "
            f"{', '.join(row['missing']) or '—'} | {'是' if row['computable'] else '否'} |"
        )
    lines += ["", "## 3. 缺失清单", ""]
    if payload["missing_series"]:
        for key in payload["missing_series"]:
            spec = SERIES_BY_KEY[key]
            lines.append(f"- {key}（{spec.title}）：{spec.note}")
    else:
        lines.append("- 无（所有序列都有数据）")
    if payload.get("import"):
        lines += ["", "## 4. CSV 导入结果", "", f"- 文件：{', '.join(payload['import']['files']) or '—'}"]
        for key, n in payload["import"]["series"].items():
            lines.append(f"- {key}: {n} 个有效观测")
        for warn in payload["import"]["warnings"]:
            lines.append(f"- 警告：{warn}")
    (out_dir / "odds_data.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return [out_dir / "odds_data.md", out_dir / "odds_data.json"]


def run_odds_data(
    *,
    db_path: str | Path | None = None,
    template_dir: str | Path | None = None,
    input_dir: str | Path | None = None,
    out_dir: str | Path | None = None,
    check: bool = False,
) -> dict[str, Any]:
    """CLI 入口：模板 / 导入 / 覆盖率，三者可按需组合。"""
    payload: dict[str, Any] = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "db": str(db_path or ""),
        "db_exists": False,
        "templates": [],
        "coverage": {"rows": []},
        "indicators": [],
        "missing_series": [],
    }

    if template_dir:
        payload["templates"] = [str(p) for p in write_templates(template_dir)]

    imported: ImportResult | None = None
    if input_dir:
        imported = import_dir(input_dir)
        payload["import"] = imported.summary()

    available: set[str] = set()
    if db_path:
        coverage = check_db_coverage(db_path)
        payload["coverage"] = coverage
        payload["db_exists"] = bool(coverage.get("exists"))
        for row in coverage.get("rows", []):
            if row.get("rows"):
                available.add(row["key"])
    if check and not db_path:
        payload["coverage"]["error"] = "未提供 --db，跳过数据库检查"
    if imported is not None:
        available |= {k for k, s in imported.series.items() if s.notna().any()}
        if "gdp_yoy" in imported.series and "gdp_release" in imported.extra:
            available.add("gdp_yoy")
        else:
            available.discard("gdp_yoy")

    payload["indicators"] = indicator_availability(available)
    payload["missing_series"] = [
        key
        for key in template_keys()
        if key not in available and key != "gdp_release"
    ]

    if out_dir:
        payload["outputs"] = [str(p) for p in _write_report(Path(out_dir), payload)]
    return payload
