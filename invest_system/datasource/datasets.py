# -*- coding: utf-8 -*-
"""数据资产清单：登记来源、口径、时间范围与校验信息。

每个缓存文件都应有明确来源，回测前可以一眼确认：
- 这份数据从哪里来、用什么接口抓的；
- 覆盖哪段时间、多少行、最后更新到什么时候；
- 是原始输入、派生数据，还是本次运行生成的输出。

用法：
    python -X utf8 invest_system/datasets.py      # 刷新 data/manifest.json 与 数据集说明.md
    python -X utf8 invest_system/run.py data      # 同上（CLI 入口）
"""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

BASE = Path(__file__).resolve().parent
if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))

from core.paths import DATA, ROOT  # noqa: E402

MANIFEST = DATA / "manifest.json"
DOC_OUT = ROOT / "数据集说明.md"

DATE_CANDIDATES = ("date", "日期", "trade_date", "发布日期")

# 先匹配具体文件，再匹配通配目录；同目录下未登记的代码会自动归入通配条目。
REGISTRY: list[dict[str, Any]] = [
    {
        "pattern": "sw_monthly.csv",
        "key": "sw_monthly",
        "kind": "input",
        "provider": "申万宏源研究",
        "source": "申万一级行业指数月度估值（AKShare index_analysis_monthly_sw）",
        "endpoint": "akshare.index_analysis_monthly_sw(symbol='一级行业', date=YYYYMMDD)",
        "frequency": "monthly",
        "used_by": "datasource.sources.build_raw / datasource.panels.build_panels",
        "notes": "2006-10 起；2011-04、2018-12、2019-03、2020-01、2022-03、2022-08 六个月份缺失，长回测使用 filled 版本。",
    },
    {
        "pattern": "sw_monthly_filled.csv",
        "key": "sw_monthly_filled",
        "kind": "derived",
        "provider": "申万宏源研究（本地派生）",
        "source": "由 sw_monthly.csv 补齐缺失月份（并清除重复行）后的完整月度面板",
        "endpoint": "本地派生；python invest_system/run.py data --rebuild",
        "frequency": "monthly",
        "used_by": "research.long_window / research.theme_erp / research.satellite / timing_research",
        "notes": "2006-10 起完整月份；缺失月份由相邻月份线性插值补齐，可用 --rebuild 完全重建。",
    },
    {
        "pattern": "sw_daily.csv",
        "key": "sw_daily",
        "kind": "input",
        "provider": "申万宏源研究",
        "source": "申万一级行业最新日度估值快照（AKShare index_analysis_daily_sw）",
        "endpoint": "akshare.index_analysis_daily_sw(symbol='一级行业', start_date=..., end_date=...)",
        "frequency": "daily snapshot",
        "used_by": "datasource.sources.build_raw / model.valuation.build_industry_metrics",
        "notes": "只保留最近约 25 天的快照，用于仪表盘当前估值，不用于长回测。",
    },
    {
        "pattern": "csindex_long/000300_pe_lg.csv",
        "key": "csindex_long/000300_pe_lg",
        "kind": "input",
        "provider": "乐咕乐股",
        "source": "沪深300 静态/滚动市盈率月度序列（AKShare stock_index_pe_lg）",
        "endpoint": "akshare.stock_index_pe_lg(symbol='沪深300')",
        "frequency": "monthly",
        "used_by": "research.stress / research.long_window（补齐 2011-06 前的 ERP）",
        "notes": "2005-04 起；2011-06 之后改用中证指数 PE，重叠期相关系数约 0.944。",
    },
    {
        "pattern": "csindex_long/*.csv",
        "key_prefix": "csindex_long",
        "kind": "input",
        "provider": "中证指数有限公司",
        "source": "中证指数官网长历史行情与市盈率（index-perf，startDate=20050101）",
        "endpoint": "https://www.csindex.com.cn/csindex-home/perf/index-perf?indexCode={code}",
        "frequency": "daily",
        "used_by": "datasource.panels.build_panels / research.long_window",
        "notes": "2005-01 起；PE 字段从 2011-06 才有，之前由乐咕 PE 补齐。",
    },
    {
        "pattern": "csindex/*.csv",
        "key_prefix": "csindex",
        "kind": "input",
        "provider": "中证指数有限公司",
        "source": "中证指数官网行情与市盈率（index-perf，startDate=20140101）",
        "endpoint": "https://www.csindex.com.cn/csindex-home/perf/index-perf?indexCode={code}",
        "frequency": "daily",
        "used_by": "datasource.sources.build_raw / model.valuation.build_index_metrics",
        "notes": "2014-01 起；用于仪表盘当前估值分位。",
    },
    {
        "pattern": "csindex_dy/*.csv",
        "key_prefix": "csindex_dy",
        "kind": "input",
        "provider": "中证指数有限公司",
        "source": "中证指数估值 XLS（PE1/PE2、股息率1/2，AKShare index_value_csindex）",
        "endpoint": "akshare.index_value_csindex(symbol='{code}')",
        "frequency": "daily（接口仅返回最近约 20 个交易日）",
        "used_by": "datasource.sources.fetch_csindex_dy / 股息率分位",
        "notes": "仅覆盖最近 20 个交易日，用于最新股息率分位，不用于长回测。",
    },
    {
        "pattern": "treasury_long.csv",
        "key": "treasury_long",
        "kind": "input",
        "provider": "东方财富",
        "source": "中美国债收益率长历史（AKShare bond_zh_us_yield_em）",
        "endpoint": "akshare.bond_zh_us_yield_em(start_date='20050101')",
        "frequency": "daily",
        "used_by": "datasource.panels.build_panels / research.long_window",
        "notes": "2005-01 起；cn2y 用于构造短债/货币防御收益，cn10y 用于 ERP。",
    },
    {
        "pattern": "treasury.csv",
        "key": "treasury",
        "kind": "input",
        "provider": "东方财富",
        "source": "中国 10 年期国债收益率（AKShare bond_zh_us_yield_em，2024 起）",
        "endpoint": "akshare.bond_zh_us_yield_em(start_date='20240101')",
        "frequency": "daily",
        "used_by": "datasource.sources.fetch_treasury / 仪表盘当前 ERP",
        "notes": "短历史缓存，用于日常更新；长回测使用 treasury_long.csv。",
    },
    {
        "pattern": "spx.csv",
        "key": "spx",
        "kind": "input",
        "provider": "新浪财经",
        "source": "标普500 日线（AKShare index_us_daily_sina，.INX）",
        "endpoint": "akshare.index_us_daily_sina(symbol='.INX')",
        "frequency": "daily",
        "used_by": "datasource.panels.build_panels（海外 5%）",
        "notes": "2004-01 起；2014 年前纳指无数据时，海外仓全部用标普500 代理。",
    },
    {
        "pattern": "ndx.csv",
        "key": "ndx",
        "kind": "input",
        "provider": "新浪财经",
        "source": "纳斯达克100 日线（AKShare index_us_daily_sina，.NDX）",
        "endpoint": "akshare.index_us_daily_sina(symbol='.NDX')",
        "frequency": "daily",
        "used_by": "datasource.panels.build_panels（海外 5%）",
        "notes": "2014-02 起；与标普500 各 50% 合成海外收益。",
    },
    {
        "pattern": "gold.csv",
        "key": "gold",
        "kind": "input",
        "provider": "上海黄金交易所",
        "source": "上海金现货收盘价（AKShare spot_hist_sge）",
        "endpoint": "akshare.spot_hist_sge()",
        "frequency": "daily",
        "used_by": "engine.backtest 对照 / research.stress",
        "notes": "2016-12 起；当前 v3.2 不配置黄金，只用于对照和压力测试。",
    },
    {
        "pattern": "soybean.csv",
        "key": "soybean",
        "kind": "input",
        "provider": "大连商品交易所 / 新浪",
        "source": "豆粕主力连续日线（AKShare futures_main_sina，M0）",
        "endpoint": "akshare.futures_main_sina(symbol='M0')",
        "frequency": "daily",
        "used_by": "engine.backtest 对照 / research.stress",
        "notes": "2005-01 起；主力连续含展期损益，当前 v3.2 不配置商品。",
    },
    {
        "pattern": "etf_quotes.json",
        "key": "etf_quotes",
        "kind": "input",
        "provider": "腾讯行情",
        "source": "ETF 最新价、涨跌幅、规模、PE/PB 快照",
        "endpoint": "https://qt.gtimg.cn/q=sh510300,sz159915,...",
        "frequency": "realtime snapshot",
        "used_by": "datasource.sources.fetch_etf_quotes / 仪表盘",
        "notes": "单次快照，覆盖 instruments 中登记的全部 ETF；不是历史序列。",
    },
    {
        "pattern": "raw_summary.json",
        "key": "raw_summary",
        "kind": "output",
        "provider": "本系统",
        "source": "datasource.sources.build_raw 生成的数据更新摘要",
        "endpoint": "本地生成",
        "frequency": "per update",
        "used_by": "人工检查",
        "notes": "记录本次抓取的行数、最新日期与 ETF 数量。",
    },
    {
        "pattern": "analysis.json",
        "key": "analysis",
        "kind": "output",
        "provider": "本系统",
        "source": "model.pipeline.build_analysis 生成的当期估值/仓位结论",
        "endpoint": "本地生成",
        "frequency": "per update",
        "used_by": "render.dashboard.generate / run.py check",
        "notes": "仪表盘与终端结论的缓存。",
    },
    {
        "pattern": "backtest_results.json",
        "key": "backtest_results",
        "kind": "output",
        "provider": "本系统",
        "source": "engine.backtest 的主回测结果",
        "endpoint": "本地生成",
        "frequency": "per backtest",
        "used_by": "归档/旧报告/回测报告.html",
        "notes": "2011-2026 主基线及对照臂。",
    },
    {
        "pattern": "stress_2007_results.json",
        "key": "stress_2007_results",
        "kind": "output",
        "provider": "本系统",
        "source": "research.stress 的压力测试结果",
        "endpoint": "本地生成",
        "frequency": "per backtest",
        "used_by": "归档/旧报告/长周期压力测试.html",
        "notes": "2007-2026 含 2008 崩盘的压力测试。",
    },
    {
        "pattern": "theme_erp_results.json",
        "key": "theme_erp_results",
        "kind": "output",
        "provider": "本系统",
        "source": "research.theme_erp 的行业主题 ETF 策略结果",
        "endpoint": "本地生成",
        "frequency": "per backtest",
        "used_by": "仪表盘策略研究页签",
        "notes": "候选策略，不改变主基线。",
    },
    {
        "pattern": "satellite_rules_results.json",
        "key": "satellite_rules_results",
        "kind": "output",
        "provider": "本系统",
        "source": "research.satellite 的核心+卫星对照结果",
        "endpoint": "本地生成",
        "frequency": "per backtest",
        "used_by": "仪表盘策略研究页签",
        "notes": "候选策略，不改变主基线。",
    },
    {
        "pattern": "diagnostics_results.json",
        "key": "diagnostics_results",
        "kind": "output",
        "provider": "本系统",
        "source": "research.diagnostics 的归因/敏感性/压力/成本结果",
        "endpoint": "本地生成",
        "frequency": "per validation",
        "used_by": "仪表盘验证与尽调页签",
        "notes": "机构化尽调摘要。",
    },
    {
        "pattern": "timing_research_results.json",
        "key": "timing_research_results",
        "kind": "output",
        "provider": "本系统",
        "source": "research.timing 的择时叠加研究结果",
        "endpoint": "本地生成",
        "frequency": "per research",
        "used_by": "仪表盘策略研究页签 / 文档/择时研究报告.md",
        "notes": "31 个择时/降仓方案，仅用于研究。",
    },
    {
        "pattern": "cost_comparison_results.json",
        "key": "cost_comparison_results",
        "kind": "output",
        "provider": "本系统",
        "source": "research.cost 的成本对照结果",
        "endpoint": "本地生成",
        "frequency": "per research",
        "used_by": "仪表盘策略研究页签",
        "notes": "按资产类别计费与单边成本。",
    },
    {
        "pattern": "long_backtest_results.json",
        "key": "long_backtest_results",
        "kind": "output",
        "provider": "本系统",
        "source": "research.long_window 的最长历史回测结果",
        "endpoint": "本地生成",
        "frequency": "per backtest",
        "used_by": "归档/旧报告/长周期回测_2006-2026.html",
        "notes": "2006-12 起，覆盖 2008 崩盘与 2026 最新数据。",
    },
    {
        "pattern": "manifest.json",
        "key": "manifest",
        "kind": "output",
        "provider": "本系统",
        "source": "datasource.datasets.snapshot 生成的数据资产清单",
        "endpoint": "本地生成",
        "frequency": "per update",
        "used_by": "数据集说明.md",
        "notes": "本文件。",
    },
]

KIND_LABEL = {"input": "原始输入", "derived": "派生数据", "output": "生成输出", "other": "未登记"}
KIND_ORDER = {"input": 0, "derived": 1, "output": 2, "other": 3}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _pick_date_col(columns: list[str]) -> str | None:
    for c in DATE_CANDIDATES:
        if c in columns:
            return c
    return None


def _inspect(path: Path) -> dict[str, Any]:
    info: dict[str, Any] = {
        "bytes": path.stat().st_size,
        "sha256": _sha256(path),
        "modified_at": datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%d %H:%M"),
        "rows": None,
        "columns": [],
        "date_col": None,
        "start": None,
        "end": None,
    }
    suffix = path.suffix.lower()
    if suffix == ".csv":
        try:
            df = pd.read_csv(path, encoding="utf-8-sig")
        except Exception:
            return info
        info["rows"] = int(len(df))
        info["columns"] = [str(c) for c in df.columns]
        dc = _pick_date_col(info["columns"])
        if dc:
            d = pd.to_datetime(df[dc], errors="coerce")
            if d.notna().any():
                info["date_col"] = dc
                info["start"] = str(d.min().date())
                info["end"] = str(d.max().date())
    elif suffix == ".json":
        try:
            obj = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return info
        if isinstance(obj, list):
            info["rows"] = len(obj)
        elif isinstance(obj, dict):
            # JSON 对象没有“行数”语义，记录字段数，避免 manifest 把它误读成数据行
            info["fields"] = len(obj)
            info["columns"] = list(obj.keys())[:20]
    return info


def _match(file: Path) -> dict[str, Any] | None:
    rel = file.relative_to(DATA).as_posix()
    for item in REGISTRY:
        pattern = item["pattern"]
        if "*" not in pattern:
            if rel == pattern:
                return item
        else:
            if file.match(pattern):
                return item
    return None


def _entry(file: Path) -> dict[str, Any]:
    rel = file.relative_to(DATA).as_posix()
    spec = _match(file)
    info = _inspect(file)
    key = _key_for(rel, spec)
    out = {
        "key": key,
        "file": rel,
        "kind": spec.get("kind", "other") if spec else "other",
        "provider": spec.get("provider", "未登记") if spec else "未登记",
        "source": spec.get("source", "未登记") if spec else "未登记",
        "endpoint": spec.get("endpoint", "") if spec else "",
        "frequency": spec.get("frequency", "") if spec else "",
        "used_by": spec.get("used_by", "") if spec else "",
        "notes": spec.get("notes", "") if spec else "",
        **info,
    }
    return out


def _key_for(rel: str, spec: dict[str, Any] | None) -> str:
    if spec and spec.get("key"):
        return str(spec["key"])
    if spec and spec.get("key_prefix"):
        return f"{spec['key_prefix']}/{Path(rel).stem}"
    return rel


def snapshot(verbose: bool = True) -> dict[str, Any]:
    """扫描 data/，生成机器可读 manifest 与人类可读说明。"""
    files = sorted(p for p in DATA.rglob("*") if p.is_file() and not p.name.startswith("."))
    datasets = [_entry(p) for p in files]
    datasets.sort(key=lambda x: (KIND_ORDER.get(x["kind"], 9), x["file"]))

    inputs = [d for d in datasets if d["kind"] in ("input", "derived")]
    starts = [d["start"] for d in inputs if d.get("start")]
    ends = [d["end"] for d in inputs if d.get("end")]

    manifest = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "root": str(ROOT),
        "data_dir": str(DATA),
        "summary": {
            "files": len(datasets),
            "inputs": sum(1 for d in datasets if d["kind"] == "input"),
            "derived": sum(1 for d in datasets if d["kind"] == "derived"),
            "outputs": sum(1 for d in datasets if d["kind"] == "output"),
            "other": sum(1 for d in datasets if d["kind"] == "other"),
            "coverage_start": min(starts) if starts else None,
            "coverage_end": max(ends) if ends else None,
        },
        "datasets": datasets,
    }
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    DOC_OUT.write_text(_markdown(manifest), encoding="utf-8")

    if verbose:
        s = manifest["summary"]
        print(
            f"数据清单已更新：{MANIFEST}\n"
            f"  文件 {s['files']} 个（输入 {s['inputs']} / 派生 {s['derived']} / 输出 {s['outputs']}）\n"
            f"  输入覆盖：{s['coverage_start']} → {s['coverage_end']}\n"
            f"  说明文档：{DOC_OUT}"
        )
    return manifest


SW_MONTHLY = DATA / "sw_monthly.csv"
SW_FILLED = DATA / "sw_monthly_filled.csv"


def build_filled_sw(sw: pd.DataFrame) -> pd.DataFrame:
    """从原始申万月度数据生成完整面板。

    规则（可复现，不依赖一次性手工补齐）：
    1. 日期统一为自然月末；
    2. 同一 (date, code) 去重，保留最后一条；
    3. 对 close / pe / pb / dy 按行业做线性插值，只填中间缺口；
    4. 输出 2006-10 起的完整月份，缺失月份的值由此推导。
    """
    need = ["date", "code", "name", "close", "pe", "pb", "dy"]
    missing = [c for c in need if c not in sw.columns]
    if missing:
        raise ValueError(f"sw_monthly 缺少列：{missing}")
    df = sw.copy()
    df["date"] = pd.to_datetime(df["date"]).dt.to_period("M").dt.to_timestamp("M")
    df["code"] = df["code"].astype(str)
    df = df.drop_duplicates(["date", "code"], keep="last").sort_values(["date", "code"])
    full = pd.date_range(df["date"].min(), df["date"].max(), freq="ME")
    code_order = sorted(df["code"].unique())
    name_map = df.sort_values("date").groupby("code")["name"].last().to_dict()

    wide = {}
    for col in ("close", "pe", "pb", "dy"):
        w = df.pivot_table(index="date", columns="code", values=col, aggfunc="last")
        w = w.reindex(index=full, columns=code_order)
        wide[col] = w.interpolate(method="linear", limit_area="inside")

    out = wide["close"].stack().rename("close").reset_index()
    out.columns = ["date", "code", "close"]
    for col in ("pe", "pb", "dy"):
        s = wide[col].stack().rename(col).reset_index()
        s.columns = ["date", "code", col]
        out = out.merge(s, on=["date", "code"], how="left")
    out["name"] = out["code"].map(name_map)
    out = out[["date", "code", "name", "close", "pe", "pb", "dy"]]
    return out.sort_values(["date", "code"]).reset_index(drop=True)


def rebuild_filled(verbose: bool = True) -> Path:
    """用 sw_monthly.csv 重建 sw_monthly_filled.csv。"""
    raw = pd.read_csv(SW_MONTHLY, encoding="utf-8-sig")
    filled = build_filled_sw(raw)
    filled.to_csv(SW_FILLED, index=False, encoding="utf-8-sig")
    if verbose:
        months = filled["date"].nunique()
        print(
            f"已重建 {SW_FILLED}：{len(filled)} 行 / {months} 个月，"
            f"{filled['date'].min().date()} → {filled['date'].max().date()}"
        )
    return SW_FILLED


def _markdown(manifest: dict[str, Any]) -> str:
    s = manifest["summary"]
    lines = [
        "# 数据资产清单",
        "",
        f"> 自动生成于 {manifest['generated_at']}。机器可读版本：`invest_system/data/manifest.json`。",
        f"> 输入/派生数据 {s['inputs'] + s['derived']} 个，整体覆盖 **{s['coverage_start']} → {s['coverage_end']}**。",
        "",
        "## 原始输入与派生数据",
        "",
        "| 数据集 | 文件 | 类型 | 来源 | 频率 | 时间范围 | 行数 | 说明 |",
        "|---|---|---|---|---|---|---:|---|",
    ]
    for d in manifest["datasets"]:
        if d["kind"] not in ("input", "derived"):
            continue
        span = f"{d['start']} → {d['end']}" if d.get("start") else "—"
        lines.append(
            f"| {d['key']} | `{d['file']}` | {KIND_LABEL.get(d['kind'], d['kind'])} | "
            f"{d['provider']}：{d['source']} | {d['frequency']} | {span} | "
            f"{d['rows'] if d['rows'] is not None else '—'} | {d['notes']} |"
        )

    lines += [
        "",
        "## 生成输出",
        "",
        "| 数据集 | 文件 | 生成时间 | 大小 | 说明 |",
        "|---|---|---|---:|---|",
    ]
    for d in manifest["datasets"]:
        if d["kind"] != "output":
            continue
        size = f"{d['bytes'] / 1024:.1f} KB" if d.get("bytes") else "—"
        lines.append(
            f"| {d['key']} | `{d['file']}` | {d['modified_at']} | {size} | {d['notes'] or d['source']} |"
        )

    other = [d for d in manifest["datasets"] if d["kind"] == "other"]
    if other:
        lines += ["", "## 未登记文件", "", "| 文件 | 大小 | 修改时间 |", "|---|---:|---|"]
        for d in other:
            lines.append(f"| `{d['file']}` | {d['bytes'] / 1024:.1f} KB | {d['modified_at']} |")

    lines += [
        "",
        "## 使用约定",
        "",
        "1. 原始输入只读；需要更新时由 `datasource/sources.py` / `datasource/panels.py` 的抓取函数覆盖写入，并保留同一路径。",
        "2. 派生数据（`sw_monthly_filled.csv`）由 `sw_monthly.csv` 线性插值补齐生成，可用 `run.py data --rebuild` 完全重建。",
        "3. 每次 `python -X utf8 invest_system/run.py update` 或运行回测脚本后，清单会自动刷新。",
        "4. `sha256` 用于确认文件是否变化；`modified_at` 是本地缓存写入时间，不等于数据截止日。",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    snapshot()
