"""更新编排：抓取 -> 校验 -> 分析 -> 产物。"""
from __future__ import annotations

from typing import Any

import pandas as pd

from compass import __version__
from compass.config import Config, policy_fingerprint
from compass.domain.analysis import build_analysis
from compass.engine.panels import (
    MAX_PE_INPUT_STALE_DAYS,
    MAX_RATE_INPUT_STALE_DAYS,
    assert_input_fresh,
    blend_pe_erp,
    sw_frame,
)
from compass.services.data_quality import assess_data_quality, data_snapshot
from compass.services.erp_diag import erp_diagnostics
from compass.storage.repositories import Store

# 分析产物实际依赖的输入数据集；指纹只覆盖这些表，避免把资金面等非决策数据混入。
ANALYSIS_INPUTS = ("sw_monthly", "sw_daily", "cs_index", "cs_dividend", "treasury", "legulegu_pe")


def build_raw(store: Store, config: Config) -> dict[str, Any]:
    """只读 DB，组装分析所需帧。"""
    sw_monthly = sw_frame(store, "sw_monthly")
    sw_daily = sw_frame(store, "sw_daily")
    if sw_monthly.empty:
        raise RuntimeError("数据库缺少 sw_monthly，请先运行：python -m compass update")

    lg = store.market.load_frame("legulegu_pe", ref="000300")
    if not lg.empty:
        lg = lg.reset_index()
        lg["date"] = pd.to_datetime(lg["date"]).dt.to_period("M").dt.to_timestamp("M")
        lg = lg.sort_values("date").drop_duplicates("date")

    cs_hist: dict[str, pd.DataFrame] = {}
    cs_dy: dict[str, pd.DataFrame] = {}
    for code in config.cs_codes:
        frame = store.market.load_frame("cs_index", ref=code)
        if not frame.empty:
            frame = frame.reset_index()
            frame["name"] = store.market.series_names("cs_index").get(code, code)
            cs_hist[code] = frame
        dy = store.market.load_frame("cs_dividend", ref=code)
        if not dy.empty:
            cs_dy[code] = dy.reset_index()

    if "000300" in cs_hist and not lg.empty:
        cs_hist["000300"] = blend_pe_erp(cs_hist["000300"], lg)

    tr = store.market.load_frame("treasury", ref="")
    if tr.empty:
        raise RuntimeError("数据库缺少 treasury，无法计算 ERP")
    tr = tr.reset_index().sort_values("date").dropna(subset=["cn10y"])
    if tr.empty:
        raise RuntimeError("数据库 treasury 没有有效的 10Y 国债收益率")
    tr_date = str(pd.Timestamp(tr.iloc[-1]["date"]).date())
    # 实时决策日按今天算，与回测共用同一套输入时效校验：宁可不产出结论，
    # 也不能用停滞的利率/PE 静默算出一个看似正常的 ERP。
    decision_day = pd.Timestamp.now().normalize()
    assert_input_fresh("10Y 国债收益率", tr_date, decision_day, MAX_RATE_INPUT_STALE_DAYS)
    cs300 = cs_hist.get("000300")
    if cs300 is not None and not cs300.empty:
        pe_col = "pe_erp" if "pe_erp" in cs300.columns else "pe"
        if pe_col not in cs300.columns:
            raise ValueError(
                "沪深300 历史缺少 PE 列（cs_index/cs_index_long 只有价格），无法计算 ERP；"
                "请先运行 python -m compass data refresh-long 补齐 PE 后再更新"
            )
        valid_pe = cs300.dropna(subset=[pe_col])
        if valid_pe.empty:
            # 中证 PE 缺失时不得回退乐咕静态 PE，也不能跳过时效校验：
            # 没有有效 PE 就等于没有 ERP，宁可不产出结论。
            raise ValueError(
                "沪深300 PE 全部缺失（pe_erp/pe 均无有效值），无法计算 ERP；"
                "请检查 cs_index / cs_index_long 抓取或 data repair-* 后再更新"
            )
        pe_date = str(pd.Timestamp(valid_pe["date"].max()).date())
        assert_input_fresh("沪深300 PE", pe_date, decision_day, MAX_PE_INPUT_STALE_DAYS)
    treasury = {"value": float(tr.iloc[-1]["cn10y"]), "date": tr_date}

    quotes = {k: q.to_dict() for k, q in store.portfolio.quotes().items()}
    return {
        "sw_monthly": sw_monthly,
        "sw_monthly_field_names": store.market.series_field_names("sw_monthly"),
        "sw_daily": sw_daily,
        "cs_hist": cs_hist,
        "cs_dy": cs_dy,
        "treasury": treasury,
        "etf_quotes": quotes,
    }


def erp_history(store: Store) -> pd.DataFrame:
    """ERP 长历史：沪深300 盈利收益率 − 10Y 国债，按各期最可信的 PE 源。

    中证 PE 从 2011-06 起有日频滚动 PE，直接用当日值；更早只有乐咕静态 PE
    的月末观测，前填后按月保留一个点。输出保留真实观测频率（早期月频、
    后期日频），不把月频前填成日频，避免图上出现“2005 年也有日频数据”的错觉。
    长历史与当日数据按日期合并，保证尾部不因归档滞后而停更。
    """
    cs_parts = []
    for dataset in ("cs_index_long", "cs_index"):
        frame = store.market.load_frame(dataset, ref="000300")
        if frame.empty:
            continue
        item = frame.reset_index()
        item["date"] = pd.to_datetime(item["date"])
        if "name" not in item.columns:
            item["name"] = "沪深300"
        cs_parts.append(item[["date", "close", "pe", "name"]])
    if not cs_parts:
        return pd.DataFrame()
    cs = pd.concat(cs_parts, ignore_index=True).drop_duplicates("date", keep="last").sort_values("date")

    lg = store.market.load_frame("legulegu_pe", ref="000300")
    if not lg.empty:
        lg = lg.reset_index()
        lg["date"] = pd.to_datetime(lg["date"])
        # 乐咕只有月末观测（当月为日频增量），按月末标签对齐，避免把月中更新
        # 提前当成当月月末值。
        lg["date"] = lg["date"].dt.to_period("M").dt.to_timestamp("M")
        lg = lg.sort_values("date").drop_duplicates("date")
        cs = blend_pe_erp(cs, lg)
        pe_col = "pe_erp"
    else:
        pe_col = "pe"

    tr_parts = []
    for dataset in ("treasury_long", "treasury"):
        frame = store.market.load_frame(dataset, ref="")
        if frame.empty or "cn10y" not in frame.columns:
            continue
        item = frame.reset_index()[["date", "cn10y"]]
        item["date"] = pd.to_datetime(item["date"])
        tr_parts.append(item)
    if not tr_parts:
        return pd.DataFrame()
    tr = pd.concat(tr_parts, ignore_index=True).drop_duplicates("date", keep="last").sort_values("date")

    series = pd.DataFrame(
        {
            "pe": cs.set_index("date")[pe_col],
            "y10": tr.set_index("date")["cn10y"],
        }
    ).sort_index().ffill().dropna()
    if series.empty:
        return pd.DataFrame()
    first_cs = pd.to_datetime(cs.loc[cs["pe"].notna(), "date"]).min()
    if pd.isna(first_cs):
        early = series.groupby(series.index.to_period("M")).tail(1)
        series = early
    else:
        # 中证 PE 起点所在月整月归入日频段，避免同一月既留一个“月频代表点”
        # 又保留日频点；该月内中证 PE 未发布的日子由乐咕月末值前填。
        cut = pd.Timestamp(first_cs).normalize().replace(day=1)
        early = series[series.index < cut]
        if not early.empty:
            early = early.groupby(early.index.to_period("M")).tail(1)
        series = pd.concat([early, series[series.index >= cut]]).sort_index()
    out = series.reset_index().rename(columns={series.index.name or "index": "date"})
    out["erp"] = 100.0 / out["pe"] - out["y10"]
    return out[["date", "erp"]].dropna()


def run_update(
    store: Store,
    config: Config,
    *,
    fetch: bool = True,
    force: bool = False,
    backfill: bool = False,
    log=print,
) -> dict[str, Any]:
    """默认先刷新核心数据，再做本地分析；fetch=False 时只重算。

    ``backfill=True`` 强制重跑赔率历史横截面回补；默认只在历史缺失时执行一次。
    """
    refresh = None
    if fetch:
        from compass.services.refresh import refresh_all

        refresh = refresh_all(store, config, force=force, backfill=backfill, log=log)
    raw = build_raw(store, config)
    quality = assess_data_quality(store, config)
    # run_update 只负责分析产物：使用旧 analysis 门禁（analysis_ready），
    # 决策输入门禁（decision_ready）的 warnings/blockers 不阻断分析重算。
    analysis_ready = bool(quality.get("analysis_ready", quality.get("decision_ready", True)))
    blocking = [issue for issue in quality.get("issues", []) if issue["severity"] == "error"]
    if not analysis_ready:
        # 数据被阻断时不写分析产物：否则前端会继续展示上一轮“看起来正常”的结论，
        # 而数据链路的失败只留在日志里。
        detail = "；".join(
            f"{issue.get('dataset') or '-'}/{issue.get('ref') or '-'} {issue['code']}: {issue['message']}"
            for issue in (blocking or quality.get("blockers") or [])[:6]
        ) or "analysis_ready=false"
        log(f"[分析] 数据质量阻断，未写入分析产物：{detail}")
        raise RuntimeError(f"数据质量阻断，分析未更新：{detail}")
    analysis = build_analysis(raw, config.raw)
    analysis["data_fingerprint"] = store.data_fingerprint(ANALYSIS_INPUTS)
    analysis["data_as_of"] = str((analysis.get("as_of") or {}).get("sw") or "")
    analysis["data_quality"] = {
        "checked_at": quality["checked_at"],
        "analysis_ready": quality.get("analysis_ready", quality["decision_ready"]),
        "decision_ready": quality["decision_ready"],
        "blockers": quality.get("blockers", []),
        "warnings": quality.get("warnings", []),
        "decision_issues": quality.get("decision_issues", []),
        "status": quality["status"],
        "decision_status": quality.get("decision_status"),
        "issue_count": quality["issue_count"],
        "blocking_issue_count": quality["blocking_issue_count"],
        "decision_blocker_count": quality.get("decision_blocker_count", len(quality.get("blockers", []))),
        "decision_warning_count": quality.get("decision_warning_count", len(quality.get("warnings", []))),
        "issues": quality["issues"],
    }
    analysis["data_snapshot"] = data_snapshot(store)
    analysis["erp_diagnostics"] = erp_diagnostics(store)
    analysis["refresh"] = {
        "status": refresh.status if refresh else "skipped",
        "sources": refresh.steps if refresh else {},
        "run_id": refresh.run_id if refresh else "",
    }
    store.artifacts.put(
        "analysis",
        analysis,
        config_version=config.version,
        data_as_of=str((analysis.get("as_of") or {}).get("sw") or ""),
        config_hash=policy_fingerprint(config.raw),
        engine_version=__version__,
    )
    history = erp_history(store)
    if not history.empty:
        store.market.register_dataset(
            "erp_history", "ERP 历史（日频）", "derived", provider="本地派生", frequency="daily"
        )
        store.market.replace_series("erp_history", "", history, ["erp"], name="ERP")
    log(f"分析已更新：ERP {analysis.get('erp')}% / 权益 {analysis.get('equity_target')}")
    return analysis
