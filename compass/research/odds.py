"""广发宏观“综合赔率”指标的降级复现（研究工具，不改正式配置）。

对应文献：广发证券宏观《广发宏观综合赔率指标的构建：宏观量化择时系列》
（陈礼清，2026-12-12；下文“原文”均指该文，引用其摘要第 X 条/正文小节）。

原文是 5 维 × 20% 等权打分：估值、股债比价、交易结构情绪（负向）、杠杆、风险比价；
维度内细分指标在扩展窗口下做标准化，再用历史经验分布函数映射到 [0,1]，维度内等权。
本模块只实现“本仓库现有数据能支撑”的部分，并显式列出无法复现的细分指标：

- 估值：只保留沪深300 PE-TTM 分位（原文用万得全A 的 4 个指标，其中名义GDP、总市值、
  全A PB 中位数、破净率在本仓库都没有数据源）；
- 股债比价：只保留 ERP 单腿（原文是 ERP 与股息率利差两条腿的均值；全A 股息率历史缺失）；
- 交易结构情绪：完全无法复现（缺成交额、换手率、成交集中度、基金发行量、涨跌家数）；
- 杠杆：两融余额同比 + 平均维持担保比例，可完整复现（起点受两融数据 2012-09 限制）；
- 风险比价：股票 3Y 年化波动率 + 股债波动差，用 2Y 国债总收益代理债券波动（代理口径）。

因此本模块输出的合成读数**不是**原文指数，不能与原文的 P25=0.446 / P75=0.647 直接比较。
阈值同时给出“全样本分位”（原文做法，含前视偏差）与“扩展窗口分位”（实时可用）两套，
用于判断信号是否只在事后成立。
"""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

from compass.engine.panels import Panels
from compass.paths import ROOT
from compass.storage.repositories import Store

OUT_DIR = ROOT / "文档" / "研究"

MIN_MONTHS = 36  # 扩展窗口统计的最少样本；不足时该月留空而不是用不完整样本硬算
DETREND_WINDOW = 84  # 原文“滚动 7 年剔趋势”
VOL_WINDOW = 36  # 3Y 年化波动率
HORIZONS = (6, 12, 24)

# 原文细分指标 vs 本仓库可得性。kind=proxy 表示口径已偏离原文，需在读数旁标注。
SUB_INDICATORS: dict[str, list[dict[str, str]]] = {
    "valuation": [
        {"name": "pe_300_pct", "label": "沪深300 PE-TTM 分位（负向）", "kind": "proxy",
         "note": "原文为万得全A；本仓库无万得全A 全收益 PE"},
        {"name": "macro_pe_deviation", "label": "宏观估值偏离度：PE − 名义GDP同比", "kind": "missing",
         "note": "缺名义GDP 同比序列（需国家统计局/万得）"},
        {"name": "buffett", "label": "巴菲特指标：总市值/名义GDP", "kind": "missing",
         "note": "缺全A 总市值与名义GDP"},
        {"name": "pb_median", "label": "全A PB 中位数", "kind": "missing",
         "note": "缺全市场个股 PB 横截面"},
        {"name": "broken_net", "label": "全A 破净率", "kind": "missing",
         "note": "缺全市场个股 PB 横截面"},
    ],
    "equity_bond": [
        {"name": "erp_detrend", "label": "ERP 股债利差（滚动84月剔趋势）", "kind": "proxy",
         "note": "原文分母为万得全A 滚动 PE，本仓库为沪深300"},
        {"name": "dy_spread", "label": "股息率股债利差", "kind": "missing",
         "note": "cs_dividend 只有近月数据；全A 股息率历史缺失"},
    ],
    "sentiment": [
        {"name": "breadth", "label": "市场宽度（条件触发）", "kind": "missing",
         "note": "缺全市场涨跌家数"},
        {"name": "concentration", "label": "成交集中度", "kind": "missing",
         "note": "缺个股成交额横截面"},
        {"name": "turnover", "label": "换手率", "kind": "missing",
         "note": "缺指数成交额与自由流通市值"},
        {"name": "fund_issuance", "label": "基金发行量", "kind": "missing",
         "note": "缺新成立基金发行份额"},
    ],
    "leverage": [
        {"name": "margin_yoy", "label": "两融余额同比（负向）", "kind": "direct",
         "note": "沪深京合计，2012-09 起"},
        {"name": "guarantee", "label": "两融平均维持担保比例（负向）", "kind": "direct",
         "note": "东方财富口径，2012-09 起"},
    ],
    "risk": [
        {"name": "vol_3y", "label": "股票 3Y 年化波动率（负向）", "kind": "proxy",
         "note": "原文为万得全A，本仓库为沪深300 月度收益"},
        {"name": "vol_spread", "label": "股债年度波动差", "kind": "proxy",
         "note": "债券波动用 2Y 国债总收益代理（久期 1）"},
    ],
}

DIM_WEIGHT = 0.20  # 原文五维各 20%


def _monthly(s: pd.Series) -> pd.Series:
    s = pd.to_numeric(s, errors="coerce").dropna()
    if s.empty:
        return s
    s = s.copy()
    s.index = pd.to_datetime(s.index)
    out = s.resample("ME").last()
    out.index = out.index.to_period("M").to_timestamp("M")
    return out


def _expanding_z(s: pd.Series, min_periods: int = 2) -> pd.Series:
    """原文：扩展窗口下计算标准分（Z 值）。

    min_periods 取 2 而不是 MIN_MONTHS：样本长度门槛放在后面的经验分布函数里，
    否则“Z 值先等 36 个月、ECDF 再等 36 个月”，实际起点会被拖到第 6 年。
    """
    mean = s.expanding(min_periods=min_periods).mean()
    std = s.expanding(min_periods=min_periods).std(ddof=1)
    return (s - mean) / std.where(std > 0)


def _expanding_ecdf(s: pd.Series, min_periods: int = MIN_MONTHS) -> pd.Series:
    """原文：经历史经验分布函数映射至 [0,1]。只用当期及以前的值，无前视。"""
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


def _score(s: pd.Series, positive: bool = True) -> pd.Series:
    """细分指标 → [0,1] 赔率得分；positive=False 表示指标越高赔率越低。"""
    rank = _expanding_ecdf(_expanding_z(s))
    return rank if positive else 1.0 - rank


def _rolling_detrend(s: pd.Series, window: int = DETREND_WINDOW) -> pd.Series:
    """原文：滚动 7 年剔趋势（残差 = 原始值 − 过去 84 个月滚动均值）。"""
    return s - s.rolling(window, min_periods=window).mean()


def _expanding_detrend(s: pd.Series, min_periods: int = MIN_MONTHS) -> pd.Series:
    """原文：扩展窗口剔趋势（残差 = 原始值 − 截至当月累计均值）。"""
    return s - s.expanding(min_periods=min_periods).mean()


def _annualized_vol(monthly_ret: pd.Series, window: int = VOL_WINDOW) -> pd.Series:
    return monthly_ret.rolling(window, min_periods=window).std(ddof=1) * np.sqrt(12.0) * 100.0


def _bond_return_proxy(treasury: pd.DataFrame) -> pd.Series:
    """2Y 国债总收益代理：票息 − 久期×Δy（久期取 1，与 panels.def_ret 同口径）。"""
    y2 = pd.to_numeric(treasury["cn2y"], errors="coerce")
    y2.index = pd.to_datetime(treasury["date"])
    y2 = y2.dropna().sort_index()
    monthly = y2.resample("ME").last()
    monthly.index = monthly.index.to_period("M").to_timestamp("M")
    return monthly / 100.0 / 12.0 - 1.0 * (monthly.diff() / 100.0)


def build_scores(store: Store, panels: Panels) -> dict[str, Any]:
    """按原文口径计算可复现维度；缺数据的维度返回空，不做零填充。"""
    cs300 = panels.cs.get("000300")
    if cs300 is None or cs300.empty:
        raise RuntimeError("[赔率] 缺少沪深300 历史，无法计算估值与股债比价维度")
    cs300 = cs300.copy()
    cs300["date"] = pd.to_datetime(cs300["date"])
    cs300 = cs300.set_index("date").sort_index()
    pe_col = "pe_erp" if "pe_erp" in cs300.columns else "pe"
    pe = _monthly(cs300[pe_col])

    treasury = panels.treasury.copy()
    treasury["date"] = pd.to_datetime(treasury["date"])
    y10 = pd.to_numeric(treasury["cn10y"], errors="coerce")
    y10.index = treasury["date"]
    y10_m = _monthly(y10)

    erp = 100.0 / pe - y10_m  # 单位：百分点
    equity_bond = _score(_rolling_detrend(erp), positive=True)

    # 估值：原文四指标里只有 PE 分位可算，且方向为负（PE 越高赔率越低）
    valuation = _score(pe.where(pe > 0), positive=False)

    dims: dict[str, dict[str, Any]] = {}
    dims["valuation"] = {"score": valuation, "coverage": 1 / 5,
                         "detail": "仅 PE-TTM 分位（代理）"}
    dims["equity_bond"] = {"score": equity_bond, "coverage": 1 / 2,
                           "detail": "仅 ERP 单腿（代理）"}

    margin = store.market.load_frame("margin", "")
    if margin.empty:
        dims["leverage"] = {"score": pd.Series(dtype=float), "coverage": 0.0, "detail": "两融数据为空"}
    else:
        balance = _monthly(pd.to_numeric(margin["margin_balance"], errors="coerce"))
        yoy = balance.pct_change(12) * 100.0
        guarantee = _monthly(pd.to_numeric(margin["avg_guarantee_ratio"], errors="coerce"))
        s_yoy = _score(yoy, positive=False)
        s_guar = _score(guarantee, positive=False)
        dims["leverage"] = {
            "score": pd.concat([s_yoy, s_guar], axis=1).mean(axis=1, skipna=False),
            "coverage": 1.0,
            "detail": "两融余额同比 + 平均维持担保比例",
        }

    equity_vol = _annualized_vol(panels.ret["cs:000300"].dropna()) if "cs:000300" in panels.ret else pd.Series(dtype=float)
    bond_vol = _annualized_vol(_bond_return_proxy(treasury).dropna())
    spread = (equity_vol - bond_vol).dropna()
    s_vol = _score(equity_vol, positive=False)
    s_spread = _score(spread, positive=True)
    dims["risk"] = {
        "score": pd.concat([s_vol, s_spread], axis=1).mean(axis=1, skipna=False),
        "coverage": 1.0,
        "detail": "3Y 年化波动率 + 股债波动差（债券波动为代理）",
    }
    dims["sentiment"] = {"score": pd.Series(dtype=float), "coverage": 0.0, "detail": "交易结构四项均无数据"}

    frames = {k: v["score"] for k, v in dims.items() if len(v["score"])}
    # 统一到回测面板的月份索引：两融等日频源的尾部可能比面板更长，
    # 直接取并集会让最后几个月只靠单维度合成，读数与覆盖度都被高估。
    universe = pd.DatetimeIndex(panels.all_dates)
    if len(universe):
        frames = {k: v.reindex(universe) for k, v in frames.items()}
    composite_raw = pd.concat(frames, axis=1)
    weights = pd.Series({k: DIM_WEIGHT for k in frames})
    # 只对当期可用的维度归一化；coverage 表示“原文 5 维里实际到场几维”
    weighted = composite_raw.mul(weights, axis=1).sum(axis=1, skipna=True)
    available = composite_raw.notna().mul(weights, axis=1).sum(axis=1)
    composite = weighted / available.where(available > 0)

    return {
        "dimensions": {k: {"score": v["score"], "coverage": v["coverage"], "detail": v["detail"]}
                       for k, v in dims.items()},
        "composite": composite,
        # 覆盖度分母固定为原文五维的权重合计（100%），缺一维就要显式掉到 80%
        "coverage": available / (DIM_WEIGHT * len(SUB_INDICATORS)),
        "inputs": {"pe": pe, "erp": erp, "y10": y10_m},
    }


def _forward_return(ret: pd.Series, horizon: int) -> pd.Series:
    idx = list(ret.index)
    values: dict[pd.Timestamp, float] = {}
    for i in range(len(idx)):
        if i + horizon < len(idx):
            window = ret.iloc[i + 1 : i + 1 + horizon]
            if window.notna().all():
                values[idx[i]] = float(np.prod(1.0 + window.to_numpy()) - 1.0)
    return pd.Series(values)


def _zone_stats(signal: pd.Series, ret: pd.Series, horizon: int) -> dict[str, Any]:
    fwd = _forward_return(ret, horizon)
    joined = pd.concat([signal.rename("sig"), fwd.rename("fwd")], axis=1).dropna()
    if joined.empty:
        return {"count": 0}
    high = joined[joined["sig"] >= 0.75]["fwd"]
    low = joined[joined["sig"] <= 0.25]["fwd"]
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


def _thresholds(composite: pd.Series) -> dict[str, Any]:
    """原文用全样本 P25/P75；这里另给扩展窗口分位，检验信号是否只在事后成立。"""
    valid = composite.dropna()
    in_sample = {
        "p25": float(valid.quantile(0.25)) if len(valid) else None,
        "p75": float(valid.quantile(0.75)) if len(valid) else None,
        "months": int(len(valid)),
    }
    # 扩展窗口分位即“当期读数在截至当期的历史中的位置”，天然不含未来信息
    expanding_rank = _expanding_ecdf(valid, min_periods=MIN_MONTHS)
    return {"in_sample": in_sample, "walk_forward_rank": expanding_rank}


def run_odds_research(config: dict[str, Any], panels: Panels, store: Store) -> dict[str, Any]:
    scores = build_scores(store, panels)
    composite = scores["composite"]
    ret = panels.ret["cs:000300"].dropna() if "cs:000300" in panels.ret else pd.Series(dtype=float)
    thresholds = _thresholds(composite)
    rank = thresholds["walk_forward_rank"]

    # 样本内阈值分区（原文做法）与扩展窗口分区（实时可用）各算一套前瞻收益
    in_sample = thresholds["in_sample"]
    zone_in_sample = pd.Series(np.nan, index=composite.index)
    if in_sample["p75"] is not None:
        zone_in_sample[composite >= in_sample["p75"]] = 0.75
        zone_in_sample[composite <= in_sample["p25"]] = 0.25

    zones = {}
    for horizon in HORIZONS:
        zones[f"{horizon}m"] = {
            "in_sample_thresholds": _zone_stats(zone_in_sample, ret, horizon),
            "walk_forward_rank": _zone_stats(rank, ret, horizon),
        }

    latest = composite.dropna()
    latest_date = str(latest.index.max().date()) if len(latest) else None
    dim_latest = {
        k: (float(v["score"].dropna().iloc[-1]) if len(v["score"].dropna()) else None)
        for k, v in scores["dimensions"].items()
    }
    coverage_latest = float(scores["coverage"].dropna().iloc[-1]) if len(scores["coverage"].dropna()) else 0.0
    missing_dims = [k for k, v in scores["dimensions"].items() if v["score"].empty]

    payload = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "data_as_of": str(panels.all_dates.max().date()),
        "config_version": str(config.get("meta", {}).get("version", "")),
        "note": (
            "研究工具；只读数据库与内存配置，不修改 config.json、不进入正式交易逻辑。"
            "合成读数是原文五维体系的降级版（缺交易结构，估值与股债比价为代理口径），"
            "不可与原文 P25=0.446 / P75=0.647 直接比较。"
        ),
        "coverage_latest": coverage_latest,
        "missing_dimensions": missing_dims,
        "dimension_weights": {"note": "原文五维各 20%；缺维度按实际到场维度归一化"},
        "sub_indicators": SUB_INDICATORS,
        "dimensions_latest": dim_latest,
        "thresholds": {
            "in_sample": in_sample,
            "latest_score": float(latest.iloc[-1]) if len(latest) else None,
            "latest_rank": float(rank.dropna().iloc[-1]) if len(rank.dropna()) else None,
            "latest_date": latest_date,
        },
        "zones": zones,
        "composite_tail": {str(k.date()): float(v) for k, v in latest.tail(12).items()},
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
    missing = "、".join(payload.get("missing_dimensions") or []) or "无"
    lines = [
        "# 综合赔率指标：可复现子集试跑",
        "",
        f"- 生成时间：{payload['generated_at']}；数据截止：{payload['data_as_of']}",
        f"- 覆盖度：原文 5 维中可复现 {payload['coverage_latest']:.0%}；缺维度：{missing}",
        "- 说明：本产物是文献的**降级复现**，不是原文指数；读数不可与原文 P25/P75 直接比较。",
        "- 本工具只读数据库与内存配置，不修改 `config.json`、不进入正式交易逻辑。",
        "",
        "## 1. 细分指标可得性",
        "",
        "| 维度 | 细分指标 | 状态 | 说明 |",
        "|---|---|---|---|",
    ]
    label = {"direct": "原文口径", "proxy": "代理口径", "missing": "缺数据"}
    for dim, items in payload["sub_indicators"].items():
        for item in items:
            lines.append(f"| {dim} | {item['label']} | {label.get(item['kind'], item['kind'])} | {item['note']} |")

    lines += ["", "## 2. 最新读数", ""]
    for dim, value in payload["dimensions_latest"].items():
        lines.append(f"- {dim}：{'—' if value is None else f'{value:.2f}'}")
    t = payload["thresholds"]
    score = t["latest_score"]
    rank = t["latest_rank"]
    p25 = t["in_sample"]["p25"]
    p75 = t["in_sample"]["p75"]
    lines += [
        f"- 合成读数（可用维度归一化）：{'—' if score is None else f'{score:.3f}'}"
        f"（{t['latest_date'] or '—'}）",
        f"- 当期历史分位（扩展窗口）：{'—' if rank is None else f'{rank:.0%}'}",
        f"- 全样本 P25/P75：{'—' if p25 is None else f'{p25:.3f}'} / {'—' if p75 is None else f'{p75:.3f}'}"
        f"（{t['in_sample']['months']} 个月）",
        "",
        "## 3. 分区前瞻收益（沪深300，含股息近似）",
        "",
        "| 持有期 | 阈值口径 | 底部区样本 | 底部区均值 | 底部区胜率 | 顶部区样本 | 顶部区均值 | 顶部区胜率 | 全样本均值 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for horizon, block in payload["zones"].items():
        for mode, title in (("in_sample_thresholds", "全样本 P25/P75"), ("walk_forward_rank", "扩展窗口分位")):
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

    lines += ["", "## 4. 使用方式", ""]
    lines += [
        "1. 先看覆盖度：覆盖率 < 100% 时，合成读数只代表“可复现子集”，不能冒充原文指数；",
        "2. 再比较两种阈值口径：全样本 P25/P75 是原文做法，含前视偏差；扩展窗口分位才是实时可用结果；",
        "3. 若扩展窗口口径下底部区相对全样本没有优势，说明该体系在本仓库数据上不成立，不得据此调参；",
        "4. 任何进入正式配置的改动都必须另行评审并更新配置版本。",
        "",
    ]
    return "\n".join(lines) + "\n"
