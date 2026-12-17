"""估值分位、评分与确定性。"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from compass.domain.format import band_lookup, clamp, pct_rank, safe_float

IMP_PROXY_PREFIX = "Imp_"


def _imp_proxy_refs(raw: dict, hist: pd.DataFrame) -> set[str]:
    """识别任一字段带 Imp_ 前缀的申万序列（series_names 的 MAX(name) 会掩盖它）。"""
    refs: set[str] = set()
    field_names = raw.get("sw_monthly_field_names") or {}
    if isinstance(field_names, dict):
        for code, fields in field_names.items():
            if isinstance(fields, dict):
                names = [
                    str(value.get("name") or "") if isinstance(value, dict) else str(value or "")
                    for value in fields.values()
                ]
            elif isinstance(fields, (list, tuple, set)):
                names = [str(value or "") for value in fields]
            else:
                names = [str(fields or "")]
            if any(name.startswith(IMP_PROXY_PREFIX) for name in names):
                refs.add(str(code))
    for code in raw.get("sw_monthly_imp_refs") or []:
        refs.add(str(code))
    return refs


def build_industry_metrics(raw: dict) -> list[dict]:
    hist = raw["sw_monthly"].copy()
    daily = raw["sw_daily"].copy()
    if hist.empty:
        return []
    hist["date"] = pd.to_datetime(hist["date"])
    # 申万历史里 801950 在 2014-2016 以“Imp_国防军工”名义出现（且 4 个字段的
    # series_meta name 混有“煤炭”与“Imp_国防军工”，MAX(name) 会得到“煤炭”）；
    # 这里按“任一字段带 Imp_ 前缀”识别代理序列，并同时剔除行级 Imp_ 名称行。
    imp_refs = _imp_proxy_refs(raw, hist)
    if imp_refs and "code" in hist.columns:
        hist = hist[~hist["code"].astype(str).isin(imp_refs)].copy()
    if "name" in hist.columns:
        hist = hist[~hist["name"].astype(str).str.startswith(IMP_PROXY_PREFIX)].copy()
    if hist.empty:
        return []
    if not daily.empty:
        daily["date"] = pd.to_datetime(daily["date"])
        if "name" in daily.columns:
            daily = daily[~daily["name"].astype(str).str.startswith(IMP_PROXY_PREFIX)].copy()
    latest_date = hist["date"].max()
    if not daily.empty:
        latest_date = max(latest_date, daily["date"].max())

    rows = []
    for code, g in hist.groupby("code"):
        g = g.sort_values("date")
        latest = g.iloc[-1].copy()
        if not daily.empty:
            d = daily[daily["code"].astype(str) == str(code)]
            if not d.empty:
                d = d.sort_values("date")
                if d.iloc[-1]["date"] >= latest["date"]:
                    latest = d.iloc[-1].copy()
        cutoff = latest["date"] - pd.DateOffset(years=10)
        g10 = g[g["date"] >= cutoff]
        if len(g10) < 12:
            g10 = g
        pe = safe_float(latest.get("pe"))
        pb = safe_float(latest.get("pb"))
        dy = safe_float(latest.get("dy"))
        pe_pct = pct_rank(g10["pe"], pe) if pe is not None and pe > 0 else None
        pb_pct = pct_rank(g10["pb"], pb) if pb is not None and pb > 0 else None
        dy_pct = pct_rank(g10["dy"], dy) if dy is not None and dy > 0 else None
        # 用有效观测月份数折算年限：避免“日期跨度够 10 年、但中间缺 5 年”被误判为长样本。
        months10 = int(g10["date"].dt.to_period("M").nunique()) if len(g10) else 0
        hy = months10 / 12.0

        # 行业级“确定性”原始指标：ROE 代理、隐含盈利增速/波动、股息稳定性
        # 财务代理只用月度序列，5 年窗口锚定最后一个完整月度，避免日度快照把窗口切掉一个月。
        monthly_latest = g["date"].max()
        g5 = g[g["date"] >= monthly_latest - pd.DateOffset(years=5)]
        if len(g5) < 12:
            g5 = g10
        tmp = g5[["date", "close", "pe", "pb", "dy"]].copy()
        for c in ["close", "pe", "pb", "dy"]:
            tmp[c] = pd.to_numeric(tmp[c], errors="coerce")
        tmp = tmp.replace([float("inf"), float("-inf")], pd.NA)
        tmp["roe"] = tmp["pb"] / tmp["pe"]
        tmp["earnings"] = tmp["close"] / tmp["pe"]
        tmp = tmp.replace([float("inf"), float("-inf")], pd.NA)
        roe_s = tmp["roe"].dropna()
        earn_s = tmp["earnings"].dropna()
        dy_s = tmp["dy"].dropna()
        roe_avg = float(roe_s.mean()) if len(roe_s) >= 6 else None
        roe_std = float(roe_s.std()) if len(roe_s) >= 6 else None
        growth = None
        vol = None
        if len(earn_s) >= 6:
            e = earn_s[earn_s > 0]
            if len(e) >= 6:
                years = (tmp.loc[e.index[-1], "date"] - tmp.loc[e.index[0], "date"]).days / 365.25
                if years >= 1:
                    growth = (e.iloc[-1] / e.iloc[0]) ** (1 / years) - 1
                vol = float(e.apply(math.log).diff().std() * math.sqrt(12))
        dy_avg = float(dy_s.mean()) if len(dy_s) >= 6 else None
        dy_std = float(dy_s.std()) if len(dy_s) >= 6 else None
        dy_stability = (dy_avg / (dy_std + 1e-6)) if (dy_avg is not None and dy_std is not None) else None
        certainty_years = (tmp["date"].max() - tmp["date"].min()).days / 365.25 if len(tmp) > 1 else 0

        # 周期行业择时：3 年价格分位 + 3 年涨幅，用于“底部加仓、冲高兑现”
        g36 = g[g["date"] >= latest["date"] - pd.DateOffset(years=3)]
        px_pct_36 = pct_rank(g36["close"], safe_float(latest.get("close")))
        ret_36m = None
        if len(g36) >= 12:
            first = safe_float(g36["close"].iloc[0])
            last = safe_float(latest.get("close"))
            if first and first > 0 and last is not None:
                ret_36m = last / first - 1

        rows.append(
            {
                "source": "sw",
                "ref": f"sw:{code}",
                "code": str(code),
                "name": str(latest.get("name", code)),
                "date": latest["date"].strftime("%Y-%m-%d"),
                "close": safe_float(latest.get("close")),
                "pe": pe,
                "pb": pb,
                "dy": dy,
                "pe_pct": pe_pct,
                "pb_pct": pb_pct,
                "dy_pct": dy_pct,
                "history_years": round(hy, 1),
                "roe_avg": roe_avg,
                "roe_std": roe_std,
                "earnings_growth": growth,
                "earnings_vol": vol,
                "dy_avg": dy_avg,
                "dy_stability": dy_stability,
                "certainty_years": round(certainty_years, 1),
                "px_pct_36": px_pct_36,
                "ret_36m": ret_36m,
                "n": int(len(g10)),
            }
        )
    return rows


def build_index_metrics(raw: dict) -> list[dict]:
    out = []
    for code, hist in raw.get("cs_hist", {}).items():
        dy_hist = raw.get("cs_dy", {}).get(code, pd.DataFrame())
        h = hist.copy()
        if not h.empty:
            h["date"] = pd.to_datetime(h["date"])
            h = h.sort_values("date")
        d = dy_hist.copy()
        if not d.empty:
            d["date"] = pd.to_datetime(d["date"])
            d = d.sort_values("date")

        latest_date = None
        if not h.empty:
            latest_date = h["date"].max()
        if not d.empty:
            latest_date = max(latest_date, d["date"].max()) if latest_date is not None else d["date"].max()

        if latest_date is None:
            continue
        cutoff = latest_date - pd.DateOffset(years=10)

        pe = None
        pe_pct = None
        close = None
        name = code
        if not h.empty:
            h10 = h[h["date"] >= cutoff]
            if len(h10) < 12:
                h10 = h
            last = h.iloc[-1]
            pe = safe_float(last.get("pe"))
            close = safe_float(last.get("close"))
            name = str(last.get("name", code))
            pe_pct = pct_rank(h10["pe"], pe) if pe is not None and pe > 0 else None
        else:
            h10 = pd.DataFrame()

        dy = None
        dy_pct = None
        dy_hist_days = 0
        if not d.empty:
            d10 = d[d["date"] >= cutoff]
            if len(d10) < 12:
                d10 = d
            lastd = d.iloc[-1]
            dy = safe_float(lastd.get("dy1"))
            # 中证官网股息率文件只保留最近约 20 个交易日，不能当作十年历史分位；
            # 宽基/指数改用“股息率 - 10Y国债”的绝对利差评分（见 score_asset）。
            dy_pct = None
            dy_hist_days = int(len(d10))
            if pe is None:
                pe = safe_float(lastd.get("pe2"))
                pe_pct = pct_rank(d10["pe2"], pe) if pe is not None and pe > 0 else None

        hy = 0
        base_hist = h10 if not h10.empty else d
        if not base_hist.empty and len(base_hist) > 1:
            hy = (base_hist["date"].max() - base_hist["date"].min()).days / 365.25

        out.append(
            {
                "source": "cs",
                "ref": f"cs:{code}",
                "code": code,
                "name": name,
                "date": latest_date.strftime("%Y-%m-%d"),
                "close": close,
                "pe": pe,
                "pb": None,
                "dy": dy,
                "pe_pct": pe_pct,
                "pb_pct": None,
                "dy_pct": dy_pct,
                "dy_hist_days": dy_hist_days,
                "history_years": round(hy, 1),
                "n": int(len(base_hist)),
            }
        )
    return out


def score_asset(a: dict, treasury: float, config: dict, cyclical: bool = False) -> dict:
    kind = "index" if a["source"] == "cs" else "industry"
    pe = a.get("pe")
    dy = a.get("dy")
    pe_pct = a.get("pe_pct")
    pb_pct = a.get("pb_pct")
    dy_pct = a.get("dy_pct")

    comps: list[tuple[float, float]] = []
    if kind == "index":
        if pe_pct is not None:
            comps.append((0.70, 100 - pe_pct))
        if dy is not None:
            # 股息率相对 10Y 国债的绝对利差：0% 利差=0 分，3% 利差=100 分
            spread = dy - treasury
            comps.append((0.30, clamp(spread / 3.0 * 100, 0, 100)))
    elif cyclical:
        if pe_pct is not None:
            comps.append((0.15, 100 - pe_pct))
        if pb_pct is not None:
            comps.append((0.55, 100 - pb_pct))
        if dy_pct is not None:
            comps.append((0.30, dy_pct))
    else:
        if pe_pct is not None:
            comps.append((0.40, 100 - pe_pct))
        if pb_pct is not None:
            comps.append((0.30, 100 - pb_pct))
        if dy_pct is not None:
            comps.append((0.30, dy_pct))

    if comps:
        score = sum(w * s for w, s in comps) / sum(w for w, _ in comps)
    else:
        score = 50.0

    flags: list[str] = []

    # 绝对估值与安全垫
    if pe is None or pe <= 0:
        score = min(score, 35)
        flags.append("PE为负或缺失，盈利质量需核实")
    else:
        if pe > 60:
            score = min(score, 40)
            flags.append("绝对PE>60，估值高")
        elif pe > 40:
            score = min(score, 55)
            flags.append("绝对PE>40，偏贵")

    if dy is not None:
        if dy < 0.5:
            score = min(score, 45)
            flags.append("股息率<0.5%，几乎没有安全垫")
        elif dy < 1.0:
            score = min(score, 55)
            flags.append("股息率<1%，安全垫薄")
        if kind == "index" and dy < treasury:
            score = min(score, 50)
            flags.append(f"股息率{dy:.2f}%低于10Y国债{treasury:.2f}%，安全垫不足")

    if kind == "index" and pe is not None and pe > 0:
        erp = (1.0 / pe) * 100 - treasury
        if erp < 2.0:
            score = min(score, 45)
            flags.append(f"股权风险溢价仅{erp:.1f}%，性价比不足")

    # 历史长度不足时向中性收缩
    hy = a.get("history_years") or 0
    if hy < 8:
        factor = max(0.5, hy / 10)
        score = 50 + (score - 50) * factor
        flags.append(f"历史样本仅{hy:.1f}年，分位置信度有限")

    # 周期股专属判断
    if cyclical and pe_pct is not None and pb_pct is not None:
        if pe_pct < 20 and pb_pct > 60:
            score = min(score, 45)
            flags.append("低PE陷阱：盈利可能处于周期高点")
        elif pe_pct < 10 and pb_pct > 30:
            flags.append("PE极低部分来自盈利高点，关注商品价格回落")
        if pe_pct > 70 and pb_pct < 20:
            score = max(score, 60)
            flags.append("盈利低谷、PB低位，左侧关注")

    score = round(clamp(score, 0, 100), 1)
    temp, action = band_lookup(score, config["rules"]["score_bands"])[1:3]
    confidence = "高" if hy >= 8 else ("中" if hy >= 5 else "低")

    out = dict(a)
    out.update(
        {
            "kind": kind,
            "cyclical": bool(cyclical),
            "valuation_score": score,
            "score": score,
            "temperature": temp,
            "action": action,
            "confidence": confidence,
            "flags": flags,
        }
    )
    return out


def attach_certainty(assets: dict[str, dict], config: dict) -> dict[str, dict]:
    """给每个资产补充行业级确定性评分，并把 score 改为“估值×确定性”的机会分。"""
    sw_assets = [a for a in assets.values() if a["source"] == "sw"]
    metric_names = ["roe_avg", "earnings_growth", "earnings_vol", "dy_stability"]
    series = {
        m: np.array(
            [a.get(m) if a.get(m) is not None else np.nan for a in sw_assets],
            dtype="float64",
        )
        for m in metric_names
    }
    qual_map = {}
    for b in config["buckets"]:
        for mem in b.get("members", []):
            qual_map[mem["ref"]] = int(mem.get("certainty_qual", 3))

    thresholds = config["rules"].get("certainty_thresholds", {"high": 65, "medium": 50})
    caps = config["rules"].get("certainty_caps", {"high": 0.15, "medium": 0.08, "low": 0.04})

    for a in assets.values():
        if a["source"] == "cs":
            quant = None
            qual1 = 3
            if a.get("bucket") == "ai_watch":
                cert = 40.0
                certainty_flags = ["科技行业不确定性高"]
            else:
                cert = 60.0
                certainty_flags = ["宽基按分散化给中性确定性"]
        else:
            comps: list[tuple[float, float]] = []
            for name, weight, reverse in [
                ("roe_avg", 0.30, False),
                ("earnings_growth", 0.30, False),
                ("earnings_vol", 0.25, True),
                ("dy_stability", 0.15, False),
            ]:
                v = a.get(name)
                if v is None:
                    continue
                p = pct_rank(series[name], v)
                if p is None:
                    continue
                comps.append((weight, 100 - p if reverse else p))
            quant = (
                sum(w * s for w, s in comps) / sum(w for w, _ in comps)
                if comps
                else None
            )
            qual1 = qual_map.get(a["ref"], 3)
            qual = (qual1 - 1) / 4 * 100
            # 正式口径使用量化确定性；量化指标不足时才回退到人工质量评级。
            cert = quant if quant is not None else qual
            years = a.get("certainty_years") or a.get("history_years") or 0
            certainty_flags = []
            if years < 5:
                factor = max(0.5, years / 5)
                cert = 50 + (cert - 50) * factor
                certainty_flags.append(f"确定性样本仅{years:.1f}年")
            if a.get("earnings_vol") is not None and a["earnings_vol"] > 0.5:
                certainty_flags.append("盈利波动大")
            if a.get("roe_avg") is not None and a["roe_avg"] < 0.05:
                certainty_flags.append("ROE偏低")
            # antao 式质量门槛：盈利波动、ROE、5 年增速同时看，差到一定程度直接降档
            quality_flags = []
            if a.get("earnings_vol") is not None and a["earnings_vol"] > 0.50:
                quality_flags.append("盈利波动>50%")
            if a.get("roe_avg") is not None and a["roe_avg"] < 0.04:
                quality_flags.append("ROE<4%")
            if a.get("earnings_growth") is not None and a["earnings_growth"] < -0.15:
                quality_flags.append("5年盈利增速<-15%")
            if quality_flags:
                cert = min(cert, 45)
                certainty_flags.append("质量门槛：" + "、".join(quality_flags))

        cert = round(clamp(cert, 0, 100), 1)
        tier = "high" if cert >= thresholds["high"] else ("medium" if cert >= thresholds["medium"] else "low")
        cap = float(caps.get(tier, 0.08))
        valuation = float(a.get("valuation_score", a.get("score", 50)))
        # 机会分只用于展示：估值与确定性各占一半，不再提供隐藏调仓开关。
        opportunity = round(0.5 * cert + 0.5 * valuation, 1)
        temp, action = band_lookup(opportunity, config["rules"]["score_bands"])[1:3]
        a.update(
            {
                "valuation_score": round(valuation, 1),
                "certainty_score": cert,
                "certainty_quant": round(quant, 1) if quant is not None else None,
                "certainty_qual": qual1,
                "certainty_tier": tier,
                "certainty_cap": cap,
                "certainty_flags": certainty_flags,
                "opportunity_score": opportunity,
                "score": opportunity,
                "temperature": temp,
                "action": action,
            }
        )
    return assets


