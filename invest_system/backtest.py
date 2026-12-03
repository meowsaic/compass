# -*- coding: utf-8 -*-
"""投资框架长周期回测 + 样本外验证

- 数据：申万一级行业月度（2006-2026）、中证宽基（2005-2026）、国债收益率（2005-2026）、
  S&P500（2004-）、纳斯达克100（2014-）、上海金（2016-）。
- 方法：每个季度末，用当时可得的数据重算估值、确定性、机会分和仓位，持有下一季度。
- 验证：设计期 2011-2018 / 验证期 2019-2026，只看验证期结论，不按全样本最优调参。
- 口径：价格指数 + 股息近似总收益；净费后扣除 ETF 持有费，交易成本单边 0.1%。
- 局限：指数/价格代理，不含跟踪误差、QDII 溢价、税费和申赎费；结果仅作框架检验。
"""
from __future__ import annotations

import copy
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))

from common import ARCHIVE_REPORTS, DATA, http_get, load_config, now_str, read_csv, write_csv, write_json  # noqa: E402
import fetch  # noqa: E402
import model  # noqa: E402
from validate import validate_treasury_long  # noqa: E402

OUTPUT_HTML = ARCHIVE_REPORTS / "回测报告.html"
RESULT_JSON = DATA / "backtest_results.json"
LONG_DIR = DATA / "csindex_long"
LONG_DIR.mkdir(parents=True, exist_ok=True)

CS_CODES = ["000300", "000905", "000852", "930955", "H30269"]
DY_CONST = {"000300": 2.5, "000905": 1.5, "000852": 1.2, "930955": 4.5, "H30269": 4.5}
BUCKET_RET = {"overseas": "overseas", "gold": "gold", "commodity": "soybean", "defensive": "defensive"}

START = "2011-03-31"
DESIGN_END = pd.Timestamp("2018-12-31")
VALID_START = pd.Timestamp("2019-01-01")

# 预先确定的最终版本：简版（固定桶权，估值只调总仓位）。
# 理由：复杂评分层相对简版的增量只有约 0.3pp 年化、0.8pp 回撤，
# 但需要每季度计算桶级/成员级乘数，执行成本和出错概率明显更高。
FINAL_VARIANT = "static_weights"

# 年化持有费：A股 ETF 0.5%、QDII 0.8%、黄金 ETF 0.5%、短债/货币 0.2%
FEE_RATES = {"overseas": 0.008, "spx": 0.008, "gold": 0.005, "defensive": 0.002}


def _log(msg: str) -> None:
    print(msg, flush=True)


def fee_rate(key: str) -> float:
    if key.startswith("sw:") or key.startswith("cs:"):
        return 0.005
    return FEE_RATES.get(key, 0.005)


# ---------------------------------------------------------------------------
# 数据
# ---------------------------------------------------------------------------
def fetch_cs_long(code: str) -> pd.DataFrame:
    cache = LONG_DIR / f"{code}.csv"
    if cache.exists():
        df = read_csv(cache)
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        return df
    url = "https://www.csindex.com.cn/csindex-home/perf/index-perf"
    params = {"indexCode": code, "startDate": "20050101", "endDate": "20991231"}
    r = http_get(url, params=params, timeout=60, retries=3)
    r.encoding = r.apparent_encoding or "utf-8"
    rows = (r.json() or {}).get("data") or []
    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame()
    df["date"] = pd.to_datetime(df["tradeDate"].astype(str), format="%Y%m%d", errors="coerce")
    df["close"] = pd.to_numeric(df.get("close"), errors="coerce")
    df["pe"] = pd.to_numeric(df.get("peg"), errors="coerce")
    df["name"] = df.get("indexNameCn", code)
    out = df[["date", "close", "pe", "name"]].dropna(subset=["date"]).sort_values("date")
    write_csv(out, cache)
    _log(f"[中证长史] {code} {len(out)} 行，{out['date'].min().date()} → {out['date'].max().date()}")
    return out


def fetch_treasury_long() -> pd.DataFrame:
    cache = DATA / "treasury_long.csv"
    if cache.exists():
        df = read_csv(cache)
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        return df
    import akshare as ak

    df = ak.bond_zh_us_yield_em(start_date="20050101")
    df = df.rename(columns={"日期": "date", "中国国债收益率2年": "cn2y", "中国国债收益率10年": "cn10y"})
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    for c in ["cn2y", "cn10y"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    out = df[["date", "cn2y", "cn10y"]].dropna(subset=["date"]).sort_values("date")
    write_csv(out, cache)
    _log(f"[国债长史] {len(out)} 行，{out['date'].min().date()} → {out['date'].max().date()}")
    return out


def fetch_gold() -> pd.DataFrame:
    cache = DATA / "gold.csv"
    if cache.exists():
        df = read_csv(cache)
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        return df
    import akshare as ak

    df = ak.spot_hist_sge()
    df = df.rename(columns={"date": "date", "close": "close"})
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    out = df[["date", "close"]].dropna().sort_values("date")
    write_csv(out, cache)
    _log(f"[黄金] {len(out)} 行，{out['date'].min().date()} → {out['date'].max().date()}")
    return out


def fetch_us_index(symbol: str, name: str) -> pd.DataFrame:
    cache = DATA / f"{name}.csv"
    if cache.exists():
        df = read_csv(cache)
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        return df
    import akshare as ak

    df = ak.index_us_daily_sina(symbol=symbol)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    out = df[["date", "close"]].dropna().sort_values("date")
    write_csv(out, cache)
    _log(f"[美股] {name} {len(out)} 行，{out['date'].min().date()} → {out['date'].max().date()}")
    return out


def to_monthly(df: pd.DataFrame, value: str = "close") -> pd.Series:
    x = df[["date", value]].dropna().copy()
    x["date"] = pd.to_datetime(x["date"])
    x = x.set_index("date").sort_index()
    s = x[value].resample("ME").last()
    s.index = s.index.to_period("M").to_timestamp("M")
    return s


def _patch_pe_with_lg(cs: dict[str, pd.DataFrame]) -> tuple[dict[str, pd.DataFrame], str]:
    """用乐咕静态 PE 补齐 000300 在 2011-06 之前的缺失段。

    中证官网 PE 从 2011-06 才有；主回测若直接用空值会退化成默认 ERP。
    这里只补“中证 PE 起点之前”的区间，之后仍用中证口径，并在结果里注明。
    """
    cache = LONG_DIR / "000300_pe_lg.csv"
    if not cache.exists() or "000300" not in cs:
        return cs, "csindex"
    pe = read_csv(cache)
    if pe.empty:
        return cs, "csindex"
    pe["date"] = pd.to_datetime(pe["date"]).dt.to_period("M").dt.to_timestamp("M")
    col = "static_pe" if "static_pe" in pe.columns else "rolling_pe"
    m = pe[["date", col]].rename(columns={col: "pe_lg"}).dropna().sort_values("date")
    out = {k: v.copy() for k, v in cs.items()}
    x = out["000300"].copy()
    x["date"] = pd.to_datetime(x["date"])
    x = x.sort_values("date")
    x = pd.merge_asof(x, m, on="date", direction="backward")
    first_cs = x.loc[x["pe"].notna(), "date"].min()
    mask = (x["date"] < first_cs) & x["pe"].isna() & x["pe_lg"].notna()
    x.loc[mask, "pe"] = x.loc[mask, "pe_lg"]
    out["000300"] = x[["date", "close", "pe", "name"]].copy()
    return out, "legulegu_static_pe_until_2011-06 + csindex_pe"


def build_panels(
    sw_monthly: pd.DataFrame | None = None,
    sw_file: Path | None = None,
    patch_pe: bool = True,
) -> dict[str, Any]:
    """构建回测面板。

    sw_monthly / sw_file 显式指定申万月度数据源，供回测与研究脚本复用；
    不再通过 monkeypatch fetch.fetch_sw_monthly 传递上下文。
    """
    if sw_monthly is None and sw_file is not None:
        sw_monthly = read_csv(sw_file)
    sw = sw_monthly if sw_monthly is not None else fetch.fetch_sw_monthly(years=20)
    sw = sw.copy()
    sw["date"] = pd.to_datetime(sw["date"]).dt.to_period("M").dt.to_timestamp("M")
    sw = sw.sort_values(["date", "code"])
    cs = {code: fetch_cs_long(code) for code in CS_CODES}
    pe_source = "csindex"
    if patch_pe:
        cs, pe_source = _patch_pe_with_lg(cs)
    treasury = fetch_treasury_long()
    validate_treasury_long(treasury)
    gold = fetch_gold()
    spx = fetch_us_index(".INX", "spx")
    ndx = fetch_us_index(".NDX", "ndx")

    sw_close = sw.pivot_table(index="date", columns="code", values="close").sort_index()
    sw_close.index = sw_close.index.to_period("M").to_timestamp("M")
    sw_dy = sw.pivot_table(index="date", columns="code", values="dy").sort_index()
    sw_dy.index = sw_dy.index.to_period("M").to_timestamp("M")
    sw_ret = sw_close.pct_change() + sw_dy.shift(1) / 100.0 / 12.0

    cs_ret = {}
    for code, df in cs.items():
        s = to_monthly(df, "close")
        cs_ret[code] = s.pct_change() + DY_CONST[code] / 100.0 / 12.0

    tr = treasury.copy()
    tr["date"] = pd.to_datetime(tr["date"])
    tr = tr.set_index("date").sort_index().resample("ME").last()
    tr.index = tr.index.to_period("M").to_timestamp("M")
    y2 = tr["cn2y"]
    short_ret = y2 / 100.0 / 12.0 - 1.0 * (y2.diff() / 100.0)
    money_ret = y2 / 100.0 / 12.0
    def_ret = 0.6 * short_ret + 0.4 * money_ret

    spx_ret = to_monthly(spx, "close").pct_change()
    ndx_ret = to_monthly(ndx, "close").pct_change()
    ov = pd.DataFrame({"spx": spx_ret, "ndx": ndx_ret}).sort_index().ffill()
    ov_ret = 0.5 * ov["spx"] + 0.5 * ov["ndx"]
    ov_ret = ov_ret.where(ov["ndx"].notna(), ov["spx"])

    gold_ret = to_monthly(gold, "close").pct_change()
    soy_ret = to_monthly(fetch.fetch_soybean(), "close").pct_change()

    all_dates = sw_close.index
    ret = pd.DataFrame(index=all_dates)
    for code in sw_ret.columns:
        ret[f"sw:{code}"] = sw_ret[code]
    for code in cs_ret:
        ret[f"cs:{code}"] = cs_ret[code]
    ret["overseas"] = ov_ret
    ret["spx"] = spx_ret
    ret["defensive"] = def_ret
    ret["gold"] = gold_ret
    ret["soybean"] = soy_ret
    ret = ret.reindex(all_dates)
    # 黄金 2016 年前没有数据，用货币收益代替；其他缺口用 0
    ret["gold"] = ret["gold"].fillna(money_ret.reindex(all_dates))
    ret = ret.fillna(0.0)

    return {
        "sw": sw,
        "sw_close": sw_close,
        "sw_first": sw.groupby("code")["date"].min(),
        "cs": cs,
        "cs_ret": cs_ret,
        "cs_first": {code: df["date"].min() for code, df in cs.items() if not df.empty},
        "treasury": treasury,
        "ret": ret,
        "money_ret": money_ret,
        "def_ret": def_ret,
        "all_dates": all_dates,
        "pe_source": pe_source,
    }


# ---------------------------------------------------------------------------
# 每期重建组合
# ---------------------------------------------------------------------------
def available_refs(sw_slice: pd.DataFrame, cs_slice: dict[str, pd.DataFrame]) -> set[str]:
    refs = {f"sw:{c}" for c in sw_slice["code"].astype(str).unique()}
    for code, df in cs_slice.items():
        if not df.empty:
            refs.add(f"cs:{code}")
    return refs


def filter_config(config: dict, refs: set[str]) -> dict:
    cfg = copy.deepcopy(config)
    for b in cfg["buckets"]:
        b["members"] = [m for m in b.get("members", []) if m["ref"] in refs]
    cfg["instruments"] = [
        i for i in cfg["instruments"]
        if (not i.get("ref")) or i["ref"] in refs
    ]
    return cfg


def weights_at(
    config: dict,
    panels: dict,
    t: pd.Timestamp,
    cache: dict | None = None,
    wcache: dict | None = None,
    tag: str | None = None,
) -> dict[str, float]:
    # 同一配置、同一调仓日的目标权重完全相同；毛收益/年度/涨跌带/频率对照直接复用
    if wcache is not None and tag is not None and (tag, t) in wcache:
        return dict(wcache[(tag, t)])
    as_of = t.strftime("%Y-%m-%d")
    tr = panels["treasury"]
    tr_slice = tr[tr["date"] <= t].dropna(subset=["cn10y"])
    if tr_slice.empty:
        raise ValueError(f"{as_of} 缺少 10Y 国债收益率，无法计算 ERP")
    y10 = float(tr_slice.iloc[-1]["cn10y"])
    tr_date = str(pd.to_datetime(tr_slice.iloc[-1]["date"]).date())

    # ERP 缺数据时显式报错：不静默退化成默认值
    cs300 = panels["cs"].get("000300")
    if cs300 is None or not len(cs300):
        raise ValueError(f"{as_of} 缺少沪深300 PE 历史，无法计算 ERP")
    # 中证官网 PE 只在部分交易日有值；取 t 之前最后一个有效 PE，避免
    # 取到 NaN 后又静默退回默认值（这是旧实现的主要误导来源）。
    sub = cs300[cs300["date"] <= t].dropna(subset=["pe"])
    if sub.empty:
        raise ValueError(f"{as_of} 之前没有有效的沪深300 PE，无法计算 ERP")
    pe300 = pd.to_numeric(sub.iloc[-1]["pe"], errors="coerce")
    erp_val = model.erp_value(pe300, y10)

    # 滚动波动率（风险平价变体用）：只用 t 及之前的数据，无未来函数
    ret_hist = panels["ret"].loc[panels["ret"].index <= t]
    ret_vol: dict[str, float] = {}
    if len(ret_hist) >= 24:
        rv = ret_hist.tail(36).std(ddof=1) * math.sqrt(12)
        ret_vol = {str(k): float(v) for k, v in rv.items() if pd.notna(v) and float(v) > 0}

    # 指标已缓存时，不需要再切全量历史；只解析当日可用标的
    if cache is not None and as_of in cache:
        refs = {f"sw:{c}" for c, d in panels["sw_first"].items() if d <= t}
        refs |= {f"cs:{c}" for c, d in panels["cs_first"].items() if d <= t}
        raw = {
            "sw_monthly": None,
            "sw_daily": None,
            "cs_hist": {},
            "cs_dy": {},
            "treasury": {"value": y10, "date": tr_date},
            "erp": erp_val,
            "etf_quotes": {},
            "ret_vol": ret_vol,
        }
    else:
        sw = panels["sw"]
        sw_slice = sw[sw["date"] <= t]
        if sw_slice.empty:
            return {"defensive": 1.0}
        cs_slice = {code: df[df["date"] <= t] for code, df in panels["cs"].items()}
        latest_sw_date = sw_slice["date"].max()
        raw = {
            "sw_monthly": sw_slice,
            "sw_daily": sw_slice[sw_slice["date"] == latest_sw_date],
            "cs_hist": cs_slice,
            "cs_dy": {
                code: pd.DataFrame({"date": [t], "dy1": [DY_CONST[code]]})
                for code in cs_slice
            },
            "treasury": {"value": y10, "date": tr_date},
            "erp": erp_val,
            "etf_quotes": {},
            "ret_vol": ret_vol,
        }
        refs = available_refs(sw_slice, cs_slice)

    cfg_key = ("cfg", id(config), tuple(sorted(refs))) if cache is not None else None
    cached = cache.get(cfg_key) if cfg_key is not None else None
    # 同时保存原对象引用，既防止 id 被回收复用，也用 is 校验身份
    if cached is not None and cached[0] is config:
        cfg = cached[1]
    else:
        cfg = filter_config(config, refs)
        if cfg_key is not None:
            cache[cfg_key] = (config, cfg)
    analysis = model.build_analysis(raw, cfg, write=False, cache=cache, as_of=as_of)

    # 汇总到可计算收益的键：sw:代码 / cs:代码 / overseas / gold / defensive
    weights: dict[str, float] = {}
    for ins in analysis["instruments"]:
        w = float(ins.get("target_weight", 0))
        if w <= 0:
            continue
        key = ins.get("ref") or ins.get("bucket")
        if key in BUCKET_RET:
            key = BUCKET_RET[key]
        weights[key] = weights.get(key, 0.0) + w
    weights = {k: v for k, v in weights.items() if k in panels["ret"].columns}
    s = sum(weights.values())
    result = {"defensive": 1.0} if s <= 0 else {k: v / s for k, v in weights.items()}
    if wcache is not None and tag is not None:
        wcache[(tag, t)] = dict(result)
    return result


# ---------------------------------------------------------------------------
# 回测
# ---------------------------------------------------------------------------
def _relax_bucket_mins(cfg: dict) -> None:
    """海外占比提高后，A 股战术仓变小，同步下调各桶的绝对下限，避免约束冲突。"""
    mins = {"broad": 0.08, "resources": 0.05, "dividend": 0.03, "value": 0.04}
    for b in cfg["buckets"]:
        if b["id"] in mins:
            b["min"] = mins[b["id"]]


def _set_overseas(cfg: dict, pct: float) -> None:
    b = next(x for x in cfg["buckets"] if x["id"] == "overseas")
    b["base"], b["min"], b["max"] = pct, max(0.05, pct - 0.05), pct + 0.05


DIV_MEMBERS = {
    "sw:801780": {"ref": "sw:801780", "name": "银行", "kind": "industry", "cyclical": False, "certainty_qual": 2},
    "cs:H30269": {"ref": "cs:H30269", "name": "红利低波50", "kind": "index", "certainty_qual": 3},
    "cs:930955": {"ref": "cs:930955", "name": "红利低波100", "kind": "index", "certainty_qual": 3},
}


def _set_dividend(cfg: dict, weights: dict[str, float]) -> None:
    """替换红利桶成员；930955 需要补一只对应 ETF 才能映射到组合。"""
    b = next(x for x in cfg["buckets"] if x["id"] == "dividend")
    b["members"] = [dict(DIV_MEMBERS[ref], weight=w) for ref, w in weights.items() if w > 0]
    for ins in cfg["instruments"]:
        if ins["bucket"] == "dividend":
            ins["active"] = ins.get("ref") in weights
    if weights.get("cs:930955") and not any(i.get("ref") == "cs:930955" for i in cfg["instruments"]):
        cfg["instruments"].append(
            {
                "bucket": "dividend",
                "name": "红利低波100ETF景顺",
                "code": "515100",
                "market": "sh",
                "weight": weights["cs:930955"],
                "otc": "场外搜：中证红利低波动100指数基金 / ETF联接A",
                "ref": "cs:930955",
            }
        )


NINE_SETS = {
    "nine_a": {
        "broad": {"cs:000300": 0.6, "cs:000905": 0.4},
        "resources": {"sw:801050": 1.0},
        "dividend": {"cs:930955": 0.6, "sw:801780": 0.4},
        "value": {"sw:801150": 1.0},
    },
    "nine_b": {
        "broad": {"cs:000300": 1.0},
        "resources": {"sw:801050": 0.6, "sw:801160": 0.4},
        "dividend": {"cs:930955": 0.6, "sw:801780": 0.4},
        "value": {"sw:801150": 1.0},
    },
    "nine_c": {
        "broad": {"cs:000300": 1.0},
        "resources": {"sw:801050": 1.0},
        "dividend": {"cs:930955": 0.6, "sw:801780": 0.4},
        "value": {"sw:801150": 0.6, "sw:801120": 0.4},
    },
}


def _set_active_members(cfg: dict, mapping: dict[str, dict[str, float]]) -> None:
    """按桶替换 active 成员并同步 instruments；用于 7 只/9 只等持仓数量对照。"""
    spec: dict[str, dict] = {}
    for b in cfg["buckets"]:
        for m in b.get("members", []):
            spec[m["ref"]] = {k: v for k, v in m.items() if k not in ("weight", "active")}
    for bid, weights in mapping.items():
        b = next((x for x in cfg["buckets"] if x["id"] == bid), None)
        if b is None:
            continue
        b["members"] = [
            dict(
                spec.get(ref, {"ref": ref, "name": ref, "kind": "index", "certainty_qual": 3}),
                weight=w,
                active=True,
            )
            for ref, w in weights.items()
            if w > 0
        ]
        for ins in cfg["instruments"]:
            if ins["bucket"] == bid:
                ins["active"] = ins.get("ref") in weights


def overlay_config(base: dict, variant: str) -> dict:
    """在基准配置上叠加策略变体，用于样本外/敏感性比较。"""
    cfg = copy.deepcopy(base)
    rules = cfg["rules"]
    # 配置文件默认简版；评分类变体在这里显式打开倾斜
    rules["weighting"] = "scored"
    if variant in ("base", "static_weights"):
        rules["weighting"] = "simple"
    elif variant == "full20":
        # 历史对照：把候选池全部激活，回到 20 只完整持仓
        rules["weighting"] = "simple"
        for b in cfg["buckets"]:
            for m in b.get("members", []):
                m["active"] = True
        for ins in cfg["instruments"]:
            if ins["bucket"] != "ai_watch":
                ins["active"] = True
    elif variant == "full20_scored":
        # 旧复杂版：激活全部候选，桶级和成员级都按机会分倾斜
        rules["certainty_qual_weight"] = 0.0
        for b in cfg["buckets"]:
            for m in b.get("members", []):
                m["active"] = True
        for ins in cfg["instruments"]:
            if ins["bucket"] != "ai_watch":
                ins["active"] = True
    elif variant in ("div_core", "div_core_eq80"):
        # 红利核心化：红利 22%、宽基 15%、行业卫星 18%
        rules["weighting"] = "simple"
        for b in cfg["buckets"]:
            if b["id"] == "broad":
                b["base"], b["min"], b["max"] = 0.15, 0.10, 0.20
            elif b["id"] == "resources":
                b["base"] = 0.10
            elif b["id"] == "dividend":
                b["base"], b["min"], b["max"] = 0.22, 0.10, 0.30
            elif b["id"] == "value":
                b["base"] = 0.08
            elif b["id"] == "defensive":
                b["base"] = 0.35
        if variant == "div_core_eq80":
            rules["equity_target_bands"] = [[75, 0.78], [60, 0.72], [45, 0.62], [30, 0.52], [0, 0.42]]
            rules["max_equity"] = 0.80
            rules["defensive_min"] = 0.15
    elif variant == "eq80":
        # 放宽非固收上限：权益最高 75% + 黄金 5% = 80%
        rules["weighting"] = "simple"
        rules["equity_target_bands"] = [[75, 0.78], [60, 0.72], [45, 0.62], [30, 0.52], [0, 0.42]]
        rules["max_equity"] = 0.80
        rules["defensive_min"] = 0.15
    elif variant in NINE_SETS:
        rules["weighting"] = "simple"
        _set_active_members(cfg, NINE_SETS[variant])
    elif variant == "qual_40":
        rules["certainty_qual_weight"] = 0.4
    elif variant == "quant_only":
        rules["certainty_qual_weight"] = 0.0
    elif variant == "pure_valuation":
        rules["opportunity_certainty_weight"] = 0.0
    elif variant == "cert_02":
        rules["certainty_qual_weight"] = 0.2
    elif variant == "simple_valuation":
        # 单因子方案：桶级按估值倾斜，桶内固定，不做确定性叠加
        rules["certainty_qual_weight"] = 0.0
        rules["opportunity_certainty_weight"] = 0.0
        rules["member_multiplier_bands"] = [[0, 1.0]]
    elif variant == "no_member_tilt":
        rules["member_multiplier_bands"] = [[0, 1.0]]
    elif variant in ("cyclical_trim", "cyclical_swing"):
        rules["certainty_qual_weight"] = 0.0
        b = next(x for x in cfg["buckets"] if x["id"] == "resources")
        b["min"] = 0.05
        b["member_multiplier_bands"] = [[75, 1.4], [60, 1.15], [45, 1.0], [30, 0.2], [0, 0.0]]
        if variant == "cyclical_trim":
            b["multiplier_bands"] = [[75, 1.3], [60, 1.1], [45, 1.0], [30, 0.5], [0, 0.3]]
        else:
            b["max"] = 0.28
            b["multiplier_bands"] = [[75, 2.0], [60, 1.4], [45, 1.0], [30, 0.5], [0, 0.3]]
    elif variant in ("cyclical_px", "cyclical_px_strong"):
        rules["certainty_qual_weight"] = 0.0
        b = next(x for x in cfg["buckets"] if x["id"] == "resources")
        b["min"] = 0.05
        if variant == "cyclical_px":
            rules["cyclical_take_profit"] = {
                "high_pct": 80, "high_mult": 0.5,
                "low_pct": 20, "low_mult": 1.2, "low_score": 45,
            }
        else:
            rules["cyclical_take_profit"] = {
                "high_pct": 75, "high_mult": 0.4,
                "low_pct": 25, "low_mult": 1.3, "low_score": 45,
            }
    elif variant in (
        "div_930955", "div_100_h", "div_100_930", "div_mix3",
        "div_core_h", "div_core_930", "old_div",
    ):
        rules["weighting"] = "simple"
        rules["certainty_qual_weight"] = 0.0
        if variant == "old_div":
            db = next(x for x in cfg["buckets"] if x["id"] == "dividend")
            db["base"], db["min"], db["max"] = 0.08, 0.04, 0.12
            rb = next(x for x in cfg["buckets"] if x["id"] == "resources")
            rb["base"] = 0.20
            vb = next(x for x in cfg["buckets"] if x["id"] == "value")
            vb["base"] = 0.16
            _set_dividend(cfg, {"sw:801780": 0.5, "cs:H30269": 0.5})
        elif variant == "div_930955":
            _set_dividend(cfg, {"sw:801780": 0.5, "cs:930955": 0.5})
        elif variant == "div_100_h":
            _set_dividend(cfg, {"cs:H30269": 1.0})
        elif variant == "div_100_930":
            _set_dividend(cfg, {"cs:930955": 1.0})
        elif variant == "div_mix3":
            _set_dividend(cfg, {"sw:801780": 0.4, "cs:H30269": 0.3, "cs:930955": 0.3})
        else:
            if variant == "div_core_h":
                _set_dividend(cfg, {"cs:H30269": 1.0})
            else:
                _set_dividend(cfg, {"cs:930955": 1.0})
    elif variant in ("overseas_15", "overseas_20", "overseas_25"):
        pct = int(variant.split("_")[1]) / 100.0
        _set_overseas(cfg, pct)
        _relax_bucket_mins(cfg)
    elif variant == "quant_overseas_20":
        rules["certainty_qual_weight"] = 0.0
        _set_overseas(cfg, 0.20)
        _relax_bucket_mins(cfg)
    elif variant in ("core_overseas20", "core_overseas25"):
        pct = 0.20 if variant.endswith("20") else 0.25
        rules["certainty_qual_weight"] = 0.0
        _set_overseas(cfg, pct)
        core = {
            "broad": (0.20, 0.08, 0.18),
            "resources": (0.16, 0.05, 0.22),
            "dividend": (0.08, 0.03, 0.12),
            "value": (0.12, 0.04, 0.18),
        }
        for b in cfg["buckets"]:
            if b["id"] in core:
                b["base"], b["min"], b["max"] = core[b["id"]]
    elif variant == "gold_10":
        rules["gold_weight"] = 0.10
    elif variant == "erp09_div26":
        # 低风险取向：ERP 权益上限 ×0.9（70%→63%），红利核心 26%（宽基让出 4pp）
        rules["weighting"] = "simple"
        rules["erp_bands"] = [
            [th, min(0.78, max(0.35, w * 0.9))] for th, w in rules["erp_bands"]
        ]
        for b in cfg["buckets"]:
            if b["id"] == "dividend":
                b["base"] = 0.26
            elif b["id"] == "broad":
                b["base"] = 0.11
    elif variant in ("rp1", "rp05"):
        # 风险平价：ERP 定权益总仓位不变，境内四桶按滚动波动率倒数分配资本
        rules["weighting"] = "simple"
        rules["risk_parity"] = 1.0 if variant == "rp1" else 0.5
    elif variant == "nogoldsoy":
        # 去掉黄金与豆粕，10pp 全部转入权益（权益上限 73%，防御 27%）
        rules["weighting"] = "simple"
        rules["gold_weight"] = 0.0
        rules["max_equity"] = 0.80
        rules["erp_bands"] = [
            [th, min(0.78, w + 0.10)] for th, w in rules["erp_bands"]
        ]
        for b in cfg["buckets"]:
            if b["id"] == "commodity":
                b["base"], b["min"], b["max"] = 0.0, 0.0, 0.0
        for ins in cfg["instruments"]:
            if ins["bucket"] in ("gold", "commodity"):
                ins["active"] = False
    else:
        raise ValueError(f"未知变体：{variant}")
    return cfg


VARIANT_LABELS = {
    "base": "当前配置",
    "qual_40": "旧版(定性40%)",
    "quant_only": "复杂-估值×确定性",
    "pure_valuation": "纯估值",
    "cert_02": "定性权重0.2",
    "static_weights": "简版-季度",
    "full20": "20只完整版（旧）",
    "nine_a": "9只-宽基+红利",
    "nine_b": "9只-资源+红利",
    "nine_c": "9只-红利+价值",
    "full20_scored": "20只+机会分倾斜",
    "div_core": "红利核心化",
    "div_core_eq80": "红利核心+80%",
    "eq80": "80%非固收",
    "simple_equity": "简版-季度",
    "simple_valuation": "中档-纯估值",
    "no_member_tilt": "桶内不倾斜",
    "cyclical_trim": "周期低吸高抛",
    "cyclical_swing": "周期摆动",
    "cyclical_px": "周期价格止盈",
    "cyclical_px_strong": "周期强止盈",
    "div_930955": "银行50+低波100",
    "div_100_h": "纯低波50",
    "div_100_930": "纯低波100",
    "div_mix3": "银行40+双低波",
    "div_core_h": "红利核心(低波50)",
    "div_core_930": "红利核心(低波100)",
    "old_div": "旧红利(银行50+低波50)",
    "overseas_15": "海外15%",
    "overseas_20": "海外20%",
    "overseas_25": "海外25%",
    "quant_overseas_20": "纯量化+海外20%",
    "core_overseas20": "宽基核心+海外20%",
    "core_overseas25": "宽基核心+海外25%",
    "gold_10": "黄金10%",
    "erp09_div26": "ERP×0.9+红利26%",
    "rp1": "风险平价1/σ",
    "rp05": "风险平价1/√σ",
    "nogoldsoy": "无金豆-纯权益",
}


def run_weights(
    config: dict,
    panels: dict,
    start: str = START,
    fee: bool = True,
    rebalance_months: tuple[int, ...] = (3, 6, 9, 12),
    cache: dict | None = None,
    wcache: dict | None = None,
    tag: str | None = None,
    vol_control: tuple[float, float] | None = None,
    vol_log: list | None = None,
):
    """按季度调仓运行一个权重序列，返回月度收益、目标权重记录和换手。

    vol_control=(阈值, 削减幅度)：组合过去 24 个月实现波动超过阈值时，
    按比例削减风险资产并转入防御，形成组合层面的目标波动控制。
    """
    dates = panels["all_dates"]
    q_dates = [
        d for d in dates
        if d >= pd.Timestamp(start) and d.month in rebalance_months
    ]
    ret = panels["ret"]
    strat_ret: list[float] = []
    strat_dates: list[pd.Timestamp] = []
    weight_log: list[dict] = []
    turnover_log: list[tuple] = []

    current_w: dict[str, float] = {"defensive": 1.0}
    for qi, t in enumerate(q_dates):
        target = weights_at(config, panels, t, cache=cache, wcache=wcache, tag=tag)
        # 目标波动控制：用此前已实现的组合波动判断，不含当期与未来数据
        if vol_control is not None and len(strat_ret) >= 24:
            window = int(vol_control[2]) if len(vol_control) > 2 else 24
            if len(strat_ret) >= window:
                vol_t = float(pd.Series(strat_ret[-window:]).std(ddof=1) * math.sqrt(12))
                if vol_t > vol_control[0]:
                    risk = {k: v for k, v in target.items() if k != "defensive"}
                    rs = sum(risk.values())
                    keep = max(0.20, rs - vol_control[1])
                    if rs > 0 and keep < rs:
                        mult = keep / rs
                        target = {k: v * mult for k, v in risk.items()}
                        target["defensive"] = 1.0 - keep
                        if vol_log is not None:
                            vol_log.append(
                                {"date": t.strftime("%Y-%m-%d"), "vol": vol_t, "risk_before": rs, "risk_after": keep}
                            )
        turnover = sum(abs(target.get(k, 0) - current_w.get(k, 0)) for k in set(target) | set(current_w))
        turnover_log.append((t, turnover))
        weight_log.append({"date": t.strftime("%Y-%m-%d"), "weights": target.copy()})
        current_w = target
        next_q = q_dates[qi + 1] if qi + 1 < len(q_dates) else dates.max() + pd.offsets.MonthEnd(1)
        months = [d for d in dates if d > t and d <= next_q]
        for mi, m in enumerate(months):
            r = 0.0
            for k, w in current_w.items():
                if k in ret.columns:
                    r += w * float(ret.loc[m, k])
            if fee:
                r -= sum(w * fee_rate(k) / 12.0 for k, w in current_w.items() if k in ret.columns)
            if mi == 0:
                r -= 0.001 * turnover
            strat_ret.append(r)
            strat_dates.append(m)
            denom = 1 + r
            if denom != 0:
                current_w = {
                    k: w * (1 + float(ret.loc[m, k])) / denom
                    for k, w in current_w.items() if k in ret.columns
                }

    s = pd.Series(strat_ret, index=pd.to_datetime(strat_dates)).sort_index()
    return s, weight_log, turnover_log


def run_vol_monthly(
    config: dict,
    panels: dict,
    start: str = START,
    vol_threshold: float = 0.15,
    cut: float = 0.10,
    window: int = 12,
    hysteresis: float = 0.02,
    dd_gate: float | None = None,
    cache: dict | None = None,
    wcache: dict | None = None,
    tag: str | None = None,
) -> tuple[pd.Series, list[dict], list[tuple]]:
    """月末监控版波动控制：每月末检查实现波动，超阈值立即在次月降仓。

    与季度版的区别：不必等季末，触发当月即调（回测为月频，等同“次日”）。
    滞回带 hysteresis 用于避免阈值附近反复进出。
    dd_gate 给定时，还要求组合回撤低于该阈值（如 -0.05）才降仓，
    用于排除牛市急涨引起的波动误报。
    """
    dates = panels["all_dates"]
    first_q = next(d for d in dates if d >= pd.Timestamp(start) and d.month in (3, 6, 9, 12))
    months = [d for d in dates if d >= first_q]
    ret = panels["ret"]
    strat_ret: list[float] = []
    strat_dates: list[pd.Timestamp] = []
    current_w: dict[str, float] = {"defensive": 1.0}
    base_target: dict[str, float] = {"defensive": 1.0}
    active = False
    nav = peak = 1.0
    events: list[dict] = []
    turnover_log: list[tuple] = []

    for i, t in enumerate(months):
        is_q = t.month in (3, 6, 9, 12)
        if is_q:
            base_target = weights_at(config, panels, t, cache=cache, wcache=wcache, tag=tag)
        rebalance = is_q
        dd = nav / peak - 1
        if len(strat_ret) >= max(window, 6):
            vol_t = float(pd.Series(strat_ret[-window:]).std(ddof=1) * math.sqrt(12))
            gate_ok = dd_gate is None or dd < dd_gate
            if not active and vol_t > vol_threshold and gate_ok:
                active = True
                rebalance = True
                events.append({"date": str(t.date()), "state": "降仓", "vol": vol_t, "dd": dd})
            elif active and vol_t < vol_threshold - hysteresis:
                if dd_gate is None or dd > dd_gate + 0.02:
                    active = False
                    rebalance = True
                    events.append({"date": str(t.date()), "state": "恢复", "vol": vol_t, "dd": dd})

        target = dict(base_target)
        if active:
            risk = {k: v for k, v in target.items() if k != "defensive"}
            rs = sum(risk.values())
            keep = max(0.20, rs - cut)
            if rs > 0 and keep < rs:
                mult = keep / rs
                target = {k: v * mult for k, v in risk.items()}
                target["defensive"] = 1.0 - keep

        cost = 0.0
        if rebalance:
            turnover = sum(
                abs(target.get(k, 0) - current_w.get(k, 0)) for k in set(target) | set(current_w)
            )
            turnover_log.append((t, turnover))
            cost = 0.001 * turnover
            current_w = target

        if i + 1 < len(months):
            m = months[i + 1]
            r = 0.0
            for k, w in current_w.items():
                if k in ret.columns:
                    r += w * float(ret.loc[m, k])
            r -= sum(w * fee_rate(k) / 12.0 for k, w in current_w.items() if k in ret.columns)
            r -= cost
            strat_ret.append(r)
            strat_dates.append(m)
            nav *= 1 + r
            peak = max(peak, nav)
            denom = 1 + r
            if denom != 0:
                current_w = {
                    k: w * (1 + float(ret.loc[m, k])) / denom
                    for k, w in current_w.items() if k in ret.columns
                }

    s = pd.Series(strat_ret, index=pd.to_datetime(strat_dates)).sort_index()
    return s, events, turnover_log


def run_static(
    weights: dict[str, float],
    panels: dict,
    fee: bool = True,
    rebalance_months: tuple[int, ...] = (3, 6, 9, 12),
    start: str = START,
) -> pd.Series:
    """固定权重组合：只在指定月份调回目标，其余时间随行情漂移。"""
    dates = panels["all_dates"]
    q_dates = [d for d in dates if d >= pd.Timestamp(start) and d.month in rebalance_months]
    ret = panels["ret"]
    vals: list[float] = []
    idx: list[pd.Timestamp] = []
    w = weights.copy()
    for qi, t in enumerate(q_dates):
        next_q = q_dates[qi + 1] if qi + 1 < len(q_dates) else dates.max() + pd.offsets.MonthEnd(1)
        months = [d for d in dates if d > t and d <= next_q]
        new_w = weights.copy()
        turnover = sum(abs(new_w.get(k, 0) - w.get(k, 0)) for k in set(new_w) | set(w))
        w = new_w
        for mi, m in enumerate(months):
            r = sum(wk * float(ret.loc[m, k]) for k, wk in w.items() if k in ret.columns)
            if fee:
                r -= sum(wk * fee_rate(k) / 12.0 for k, wk in w.items() if k in ret.columns)
            if mi == 0:
                r -= 0.001 * turnover
            vals.append(r)
            idx.append(m)
            denom = 1 + r
            if denom != 0:
                w = {k: wk * (1 + float(ret.loc[m, k])) / denom for k, wk in w.items() if k in ret.columns}
    return pd.Series(vals, index=pd.to_datetime(idx)).sort_index()


def fixed_weights(config: dict) -> tuple[dict[str, float], dict[str, str]]:
    """把配置的桶基准权重 × 桶内权重摊成固定资产权重，附带资产→桶映射。"""
    bucket_base = {b["id"]: float(b["base"]) for b in config["buckets"]}
    weights: dict[str, float] = {}
    key_bucket: dict[str, str] = {}
    for ins in config["instruments"]:
        bid = ins["bucket"]
        base = bucket_base.get(bid, 0.0)
        if base <= 0:
            continue
        key = ins.get("ref") or bid
        if key in BUCKET_RET:
            key = BUCKET_RET[key]
        weights[key] = weights.get(key, 0.0) + base * float(ins["weight"])
        key_bucket[key] = bid
    s = sum(weights.values())
    if s <= 0:
        return {"defensive": 1.0}, {"defensive": "defensive"}
    return {k: v / s for k, v in weights.items()}, key_bucket


def _bucket_drift(
    current: dict[str, float],
    target: dict[str, float],
    key_bucket: dict[str, str],
) -> float:
    """按大类汇总当前权重与目标权重的最大偏离。"""
    agg: dict[str, float] = {}
    for k in set(current) | set(target):
        b = key_bucket.get(k, k)
        agg[b] = agg.get(b, 0.0) + current.get(k, 0.0) - target.get(k, 0.0)
    return max((abs(v) for v in agg.values()), default=0.0)


def run_band(
    weights: dict[str, float],
    key_bucket: dict[str, str],
    panels: dict,
    band: float = 0.05,
    fee: bool = True,
    start: str = START,
):
    """涨跌幅触发：每月末检查，任一大类偏离目标达到 band 才整体调回。"""
    dates = panels["all_dates"]
    ret = panels["ret"]
    months = [d for d in dates if d > pd.Timestamp(start)]
    w = dict(weights)
    vals: list[float] = []
    idx: list[pd.Timestamp] = []
    ops: list[tuple[pd.Timestamp, float]] = []
    for m in months:
        r = sum(wk * float(ret.loc[m, k]) for k, wk in w.items() if k in ret.columns)
        if fee:
            r -= sum(wk * fee_rate(k) / 12.0 for k, wk in w.items() if k in ret.columns)
        vals.append(r)
        idx.append(m)
        denom = 1 + r
        if denom != 0:
            w = {
                k: wk * (1 + float(ret.loc[m, k])) / denom
                for k, wk in w.items() if k in ret.columns
            }
        if _bucket_drift(w, weights, key_bucket) >= band:
            turnover = sum(abs(weights.get(k, 0) - w.get(k, 0)) for k in set(weights) | set(w))
            vals[-1] -= 0.001 * turnover
            ops.append((m, turnover))
            w = dict(weights)
    s = pd.Series(vals, index=pd.to_datetime(idx)).sort_index()
    return s, ops


def config_key_bucket(config: dict) -> dict[str, str]:
    kb: dict[str, str] = {}
    for b in config["buckets"]:
        kb[b["id"]] = b["id"]
        for m in b.get("members", []):
            kb[m["ref"]] = b["id"]
    return kb


def run_target_band(
    config: dict,
    panels: dict,
    band: float = 0.05,
    fee: bool = True,
    cache: dict | None = None,
    wcache: dict | None = None,
    tag: str | None = None,
    start: str = START,
):
    """季度更新目标、偏离达标才动手：把“估值决定仓位”和“涨跌带省操作”合在一起。"""
    dates = panels["all_dates"]
    ret = panels["ret"]
    months = [d for d in dates if d > pd.Timestamp(start)]
    target = weights_at(config, panels, pd.Timestamp(start), cache=cache, wcache=wcache, tag=tag)
    current = dict(target)
    kb = config_key_bucket(config)
    vals: list[float] = []
    idx: list[pd.Timestamp] = []
    ops: list[tuple[pd.Timestamp, float]] = []
    for m in months:
        r = sum(w * float(ret.loc[m, k]) for k, w in current.items() if k in ret.columns)
        if fee:
            r -= sum(w * fee_rate(k) / 12.0 for k, w in current.items() if k in ret.columns)
        vals.append(r)
        idx.append(m)
        denom = 1 + r
        if denom != 0:
            current = {
                k: w * (1 + float(ret.loc[m, k])) / denom
                for k, w in current.items() if k in ret.columns
            }
        if m.month in (3, 6, 9, 12):
            target = weights_at(config, panels, m, cache=cache, wcache=wcache, tag=tag)
        if _bucket_drift(current, target, kb) >= band:
            turnover = sum(abs(target.get(k, 0) - current.get(k, 0)) for k in set(target) | set(current))
            vals[-1] -= 0.001 * turnover
            ops.append((m, turnover))
            current = dict(target)
    s = pd.Series(vals, index=pd.to_datetime(idx)).sort_index()
    return s, ops


def run_trigger(
    config: dict,
    panels: dict,
    single_gain: float | None = None,
    portfolio_gain: float | None = None,
    fee: bool = True,
    cache: dict | None = None,
    wcache: dict | None = None,
    tag: str | None = None,
    start: str = START,
):
    """季度调仓 + 条件触发（低频）：
    - single_gain：单一持仓自上次调仓涨幅达到阈值，减回目标，差额转入防御；
    - portfolio_gain：组合自上次调仓涨幅达到阈值，整体调回目标。
    """
    dates = panels["all_dates"]
    ret = panels["ret"]
    months = [d for d in dates if d > pd.Timestamp(start)]
    target = weights_at(config, panels, pd.Timestamp(start), cache=cache, wcache=wcache, tag=tag)
    current = dict(target)
    nav = {k: 1.0 for k in current}
    port_nav = 1.0
    vals: list[float] = []
    idx: list[pd.Timestamp] = []
    ops: list[tuple[pd.Timestamp, float, str]] = []
    for m in months:
        r = sum(w * float(ret.loc[m, k]) for k, w in current.items() if k in ret.columns)
        if fee:
            r -= sum(w * fee_rate(k) / 12.0 for k, w in current.items() if k in ret.columns)
        vals.append(r)
        idx.append(m)
        denom = 1 + r
        if denom != 0:
            current = {
                k: w * (1 + float(ret.loc[m, k])) / denom
                for k, w in current.items() if k in ret.columns
            }
        for k in list(nav):
            if k in ret.columns:
                nav[k] *= 1 + float(ret.loc[m, k])
        port_nav *= 1 + r

        turnover = 0.0
        reason = ""
        if m.month in (3, 6, 9, 12):
            target = weights_at(config, panels, m, cache=cache, wcache=wcache, tag=tag)
            turnover = sum(abs(target.get(k, 0) - current.get(k, 0)) for k in set(target) | set(current))
            current = dict(target)
            nav = {k: 1.0 for k in current}
            port_nav = 1.0
            reason = "quarter"
        elif portfolio_gain is not None and port_nav - 1 >= portfolio_gain:
            turnover = sum(abs(target.get(k, 0) - current.get(k, 0)) for k in set(target) | set(current))
            current = dict(target)
            nav = {k: 1.0 for k in current}
            port_nav = 1.0
            reason = "portfolio"
        elif single_gain is not None:
            for k in list(current):
                if k == "defensive" or k not in target:
                    continue
                if nav.get(k, 1.0) - 1 >= single_gain and current[k] > target.get(k, 0):
                    excess = current[k] - target.get(k, 0)
                    current[k] = target.get(k, 0)
                    current["defensive"] = current.get("defensive", 0.0) + excess
                    nav[k] = 1.0
                    turnover += excess
                    reason = "single"
        if turnover > 0:
            if fee:
                vals[-1] -= 0.001 * turnover
            ops.append((m, turnover, reason))
    s = pd.Series(vals, index=pd.to_datetime(idx)).sort_index()
    return s, ops


def run_asset_rules(
    config: dict,
    panels: dict,
    asset_band: float | None = None,
    dd_add: float | None = None,
    gain_trim: float | None = None,
    dd_window: int = 12,
    fee: bool = True,
    cache: dict | None = None,
    wcache: dict | None = None,
    tag: str | None = None,
    start: str = START,
):
    """季度调仓 + 单资产条件：
    - asset_band：单资产权重偏离目标达到阈值，调回目标；
    - dd_add：单资产从 N 个月高点回撤达到阈值且低于目标，用防御仓补回目标；
    - gain_trim：单资产自上次调仓涨幅达到阈值且高于目标，减回目标。
    """
    dates = panels["all_dates"]
    ret = panels["ret"]
    months = [d for d in dates if d > pd.Timestamp(start)]
    target = weights_at(config, panels, pd.Timestamp(start), cache=cache, wcache=wcache, tag=tag)
    current = dict(target)
    nav = {k: 1.0 for k in current}
    armed = {k: True for k in current}
    keys = [k for k in current if k in ret.columns]
    px = (1 + ret[keys]).cumprod()
    roll = px.rolling(dd_window, min_periods=6).max()
    vals: list[float] = []
    idx: list[pd.Timestamp] = []
    ops: list[tuple[pd.Timestamp, float, str]] = []
    for m in months:
        r = sum(w * float(ret.loc[m, k]) for k, w in current.items() if k in ret.columns)
        if fee:
            r -= sum(w * fee_rate(k) / 12.0 for k, w in current.items() if k in ret.columns)
        vals.append(r)
        idx.append(m)
        denom = 1 + r
        if denom != 0:
            current = {
                k: w * (1 + float(ret.loc[m, k])) / denom
                for k, w in current.items() if k in ret.columns
            }
        for k in list(nav):
            if k in ret.columns:
                nav[k] *= 1 + float(ret.loc[m, k])

        turnover = 0.0
        reason = ""
        if m.month in (3, 6, 9, 12):
            target = weights_at(config, panels, m, cache=cache, wcache=wcache, tag=tag)
            turnover = sum(abs(target.get(k, 0) - current.get(k, 0)) for k in set(target) | set(current))
            current = dict(target)
            nav = {k: 1.0 for k in current}
            armed = {k: True for k in current}
            reason = "quarter"
        else:
            if asset_band is not None:
                for k in list(current):
                    if k == "defensive" or k not in target:
                        continue
                    diff = current[k] - target.get(k, 0)
                    if abs(diff) >= asset_band:
                        current[k] = target.get(k, 0)
                        current["defensive"] = current.get("defensive", 0.0) + diff
                        turnover += abs(diff)
                        reason = "band"
            if gain_trim is not None:
                for k in list(current):
                    if k == "defensive" or k not in target:
                        continue
                    if nav.get(k, 1.0) - 1 >= gain_trim and current[k] > target.get(k, 0):
                        excess = current[k] - target.get(k, 0)
                        current[k] = target.get(k, 0)
                        current["defensive"] = current.get("defensive", 0.0) + excess
                        nav[k] = 1.0
                        turnover += excess
                        reason = "trim"
            if dd_add is not None:
                for k in list(current):
                    if k == "defensive" or k not in px.columns:
                        continue
                    rm = roll.loc[m, k]
                    dd = (px.loc[m, k] / rm - 1) if pd.notna(rm) and rm > 0 else 0.0
                    if dd <= -dd_add and armed.get(k, True) and current[k] < target.get(k, 0) - 0.005:
                        room = max(0.0, current.get("defensive", 0.0) - 0.30)
                        add = min(target.get(k, 0) - current[k], room)
                        if add > 1e-6:
                            current[k] += add
                            current["defensive"] -= add
                            turnover += 2 * add
                            armed[k] = False
                            reason = "dd"
                    elif dd > -0.05:
                        armed[k] = True
        if turnover > 0:
            if fee:
                vals[-1] -= 0.001 * turnover
            ops.append((m, turnover, reason))
    s = pd.Series(vals, index=pd.to_datetime(idx)).sort_index()
    return s, ops


ERP_BANDS_60 = [(5.0, 0.60), (4.0, 0.55), (3.0, 0.50), (2.0, 0.45), (0.0, 0.35)]
ERP_BANDS_80 = [(5.0, 0.75), (4.0, 0.70), (3.0, 0.60), (2.0, 0.50), (0.0, 0.40)]


def erp_panel(panels: dict) -> pd.Series:
    """沪深300 股权风险溢价：1/PE - 10Y 国债（%）。"""
    cs = panels["cs"]["000300"].copy()
    cs["date"] = pd.to_datetime(cs["date"])
    pe = cs.set_index("date")["pe"].resample("ME").last()
    tr = panels["treasury"].copy()
    tr["date"] = pd.to_datetime(tr["date"])
    y10 = tr.set_index("date")["cn10y"].resample("ME").last()
    df = pd.DataFrame({"pe": pe, "y10": y10}).ffill()
    return model.erp_series(df["pe"], df["y10"])


def erp_target(
    t: pd.Timestamp,
    erp: pd.Series,
    bands: list,
    ratios: dict[str, float],
    overseas: float = 0.05,
    gold: float = 0.05,
) -> dict[str, float]:
    hist = erp[erp.index <= t]
    if hist.empty:
        raise ValueError(f"{t.date()} 缺少 ERP 数据")
    e = float(hist.iloc[-1])
    eq = bands[-1][1]
    for th, w in bands:
        if e >= th:
            eq = w
            break
    tactical = max(0.0, eq - overseas)
    total = sum(ratios.values()) or 1.0
    w = {k: tactical * v / total for k, v in ratios.items() if v > 0}
    w["overseas"] = overseas
    w["gold"] = gold
    w["defensive"] = max(0.0, 1.0 - eq - gold)
    return w


def run_dynamic_target(
    target_func,
    panels: dict,
    rebalance_months: tuple[int, ...] = (3, 6, 9, 12),
    fee: bool = True,
    start: str = START,
) -> pd.Series:
    """按给定目标函数做季度调仓，用于 ERP 等外部信号。"""
    dates = panels["all_dates"]
    ret = panels["ret"]
    q_dates = [d for d in dates if d >= pd.Timestamp(start) and d.month in rebalance_months]
    current: dict[str, float] = {"defensive": 1.0}
    vals: list[float] = []
    idx: list[pd.Timestamp] = []
    for qi, t in enumerate(q_dates):
        target = target_func(t)
        turnover = sum(abs(target.get(k, 0) - current.get(k, 0)) for k in set(target) | set(current))
        current = dict(target)
        next_q = q_dates[qi + 1] if qi + 1 < len(q_dates) else dates.max() + pd.offsets.MonthEnd(1)
        months = [d for d in dates if d > t and d <= next_q]
        for mi, m in enumerate(months):
            r = sum(w * float(ret.loc[m, k]) for k, w in current.items() if k in ret.columns)
            if fee:
                r -= sum(w * fee_rate(k) / 12.0 for k, w in current.items() if k in ret.columns)
            if mi == 0:
                r -= 0.001 * turnover
            vals.append(r)
            idx.append(m)
            denom = 1 + r
            if denom != 0:
                current = {
                    k: w * (1 + float(ret.loc[m, k])) / denom
                    for k, w in current.items() if k in ret.columns
                }
    return pd.Series(vals, index=pd.to_datetime(idx)).sort_index()


def run_backtest(config: dict, panels: dict) -> dict[str, Any]:
    # 所有变体共享同一份“按日期缓存”的估值指标，避免每季度、每个变体重复重算
    metric_cache: dict = {}
    weight_cache: dict = {}
    # 只保留三档复杂度 + 红利桶构造对照，避免报告被大量变体淹没
    variants = [
        "static_weights", "full20", "simple_valuation", "quant_only",
        "div_mix3", "old_div", "div_100_h", "div_100_930", "div_930955",
    ]
    out = {}
    weight_log = {}
    turnover_log = {}
    for v in variants:
        cfg = overlay_config(config, v)
        s, w, to = run_weights(
            cfg, panels, fee=True, cache=metric_cache, wcache=weight_cache, tag=v
        )
        out[VARIANT_LABELS[v]] = s
        weight_log[v] = w
        turnover_log[v] = to
        _log(f"  {VARIANT_LABELS[v]}：年化 {metrics(s)['cagr']*100:.2f}%")

    # 简版的调仓方式对照：季度 / 年度 / 涨跌带
    simple_cfg = overlay_config(config, "static_weights")
    annual, annual_w, annual_to = run_weights(
        simple_cfg,
        panels,
        fee=True,
        rebalance_months=(6,),
        cache=metric_cache,
        wcache=weight_cache,
        tag="static_weights",
    )
    out["简版-年度"] = annual
    band_ops: dict[str, list[tuple[pd.Timestamp, float]]] = {}
    for label, band in [("简版-±5%带", 0.05), ("简版-±8%带", 0.08)]:
        s, ops = run_target_band(
            simple_cfg, panels, band, cache=metric_cache, wcache=weight_cache, tag="static_weights"
        )
        out[label] = s
        band_ops[label] = ops
        _log(f"  {label}：年化 {metrics(s)['cagr']*100:.2f}%")

    years = max((panels["all_dates"].max() - pd.Timestamp(START)).days / 365.25, 1.0)
    simple_ops = {
        "简版-季度": (4.0, 4.0),
        "简版-年度": (1.0, 1.0),
        "简版-±5%带": (len(band_ops.get("简版-±5%带", [])) / years, 4.0),
        "简版-±8%带": (len(band_ops.get("简版-±8%带", [])) / years, 4.0),
    }

    gross_choice, _, _ = run_weights(
        overlay_config(config, FINAL_VARIANT),
        panels,
        fee=False,
        cache=metric_cache,
        wcache=weight_cache,
        tag=FINAL_VARIANT,
    )

    benchmarks = {
        "60/35/5": run_static({"cs:000300": 0.60, "defensive": 0.35, "gold": 0.05}, panels),
        "沪深300": run_static({"cs:000300": 1.0}, panels),
        "全球60/40": run_static(
            {"cs:000300": 0.30, "overseas": 0.30, "defensive": 0.35, "gold": 0.05}, panels
        ),
        "低波50指数": run_static({"cs:H30269": 1.0}, panels),
        "低波100指数": run_static({"cs:930955": 1.0}, panels),
        "银行指数": run_static({"sw:801780": 1.0}, panels),
    }
    out.update(benchmarks)

    # 调仓频率对照：季度 / 半年度 / 年度（都从 2011-06 首次调仓，收益从 2011-07 起）
    freq = {}
    for label, months in [("季度", (3, 6, 9, 12)), ("半年度", (6, 12)), ("年度", (6,))]:
        s, w, to = run_weights(
            overlay_config(config, FINAL_VARIANT),
            panels,
            start="2011-06-30",
            fee=True,
            rebalance_months=months,
            cache=metric_cache,
            wcache=weight_cache,
            tag=FINAL_VARIANT,
        )
        freq[label] = {"returns": s, "turnover": to, "weights": w}

    # 条件触发对照：季度之外，单品种涨幅/偏离/回撤达到阈值才动手
    trigger_cfg = overlay_config(config, FINAL_VARIANT)
    triggers = {}
    for label, sg in [("单品涨20%止盈", 0.20), ("单品涨30%止盈", 0.30)]:
        s, ops = run_trigger(
            trigger_cfg,
            panels,
            single_gain=sg,
            cache=metric_cache,
            wcache=weight_cache,
            tag=FINAL_VARIANT,
        )
        triggers[label] = {"returns": s, "ops": ops}
        _log(f"  {label}：年化 {metrics(s)['cagr']*100:.2f}%")
    for label, kwargs in [
        ("单资产偏离2pp", {"asset_band": 0.02}),
        ("回撤20%加仓", {"dd_add": 0.20}),
        ("偏离5pp+回撤20%", {"asset_band": 0.05, "dd_add": 0.20}),
    ]:
        s, ops = run_asset_rules(
            trigger_cfg,
            panels,
            cache=metric_cache,
            wcache=weight_cache,
            tag=FINAL_VARIANT,
            **kwargs,
        )
        triggers[label] = {"returns": s, "ops": ops}
        _log(f"  {label}：年化 {metrics(s)['cagr']*100:.2f}%")

    df = pd.DataFrame(out).sort_index()
    return {
        "returns": df,
        "gross_choice": gross_choice,
        "weights": weight_log,
        "turnover": turnover_log,
        "variants": variants,
        "freq": freq,
        "simple_ops": simple_ops,
        "triggers": triggers,
    }


def metrics(ret: pd.Series) -> dict[str, float]:
    ret = ret.dropna()
    # 回撤必须从初始净值 1.0 起算；否则区间首月的亏损会被漏掉
    vals = np.concatenate(([1.0], (1 + ret).to_numpy(dtype=float)))
    nav = np.cumprod(vals)
    n = len(ret)
    years = max(n / 12.0, 1e-9)
    cagr = nav[-1] ** (1 / years) - 1 if nav[-1] > 0 else -1
    vol = ret.std() * math.sqrt(12)
    sharpe = (ret.mean() * 12 - 0.02) / vol if vol > 0 else 0
    dd = nav / np.maximum.accumulate(nav) - 1
    maxdd = float(dd.min()) if len(dd) else 0
    calmar = cagr / abs(maxdd) if maxdd < 0 else 0
    return {
        "total_return": float(nav[-1] - 1),
        "cagr": float(cagr),
        "vol": float(vol),
        "sharpe": float(sharpe),
        "max_drawdown": float(maxdd),
        "calmar": float(calmar),
        "months": int(n),
    }


def slice_period(ret: pd.Series, start, end) -> pd.Series:
    return ret.loc[(ret.index >= pd.Timestamp(start)) & (ret.index <= pd.Timestamp(end))]


def period_metrics(df: pd.DataFrame, start, end) -> dict[str, dict]:
    return {c: metrics(slice_period(df[c], start, end)) for c in df.columns}


def yearly_returns(ret: pd.Series) -> pd.Series:
    return (1 + ret).resample("YE").prod() - 1


def alpha_beta(y: pd.Series, x: pd.Series) -> dict[str, float]:
    """月度超额回归：y = alpha + beta*x + eps，返回年化 alpha 与 t 值。"""
    d = pd.DataFrame({"y": y, "x": x}).dropna()
    if len(d) < 24:
        return {"alpha_annual": 0.0, "alpha_t": 0.0, "beta": 0.0, "n": len(d)}
    xv = d["x"].to_numpy(dtype=float)
    yv = d["y"].to_numpy(dtype=float)
    xbar, ybar = xv.mean(), yv.mean()
    sxx = float(((xv - xbar) ** 2).sum())
    beta = float(((xv - xbar) * (yv - ybar)).sum() / sxx) if sxx > 0 else 0.0
    alpha_m = ybar - beta * xbar
    resid = yv - (alpha_m + beta * xv)
    n = len(d)
    s2 = float((resid**2).sum() / max(n - 2, 1))
    se = math.sqrt(s2 * (1 / n + xbar**2 / sxx)) if sxx > 0 else float("inf")
    t = alpha_m / se if se > 0 else 0.0
    return {
        "alpha_annual": float((1 + alpha_m) ** 12 - 1),
        "alpha_t": float(t),
        "beta": beta,
        "n": n,
    }


def excess_stats(strat: pd.Series, bench: pd.Series) -> dict[str, float]:
    d = pd.DataFrame({"s": strat, "b": bench}).dropna()
    ex = d["s"] - d["b"]
    n = len(ex)
    if n < 12:
        return {"excess_annual": 0.0, "excess_t": 0.0, "win_rate": 0.0}
    ann = (1 + ex.mean()) ** 12 - 1
    t = ex.mean() / (ex.std(ddof=1) / math.sqrt(n)) * math.sqrt(12) if ex.std(ddof=1) > 0 else 0.0
    return {
        "excess_annual": float(ann),
        "excess_t": float(t),
        "win_rate": float((ex > 0).mean()),
    }


# ---------------------------------------------------------------------------
# 报告
# ---------------------------------------------------------------------------
def svg_lines(series: dict[str, pd.Series], height=380, width=960) -> str:
    if not series:
        return ""
    df = pd.DataFrame(series).dropna(how="all").ffill()
    palette = ["#0f766e", "#b45309", "#2563eb", "#9ca3af", "#7c3aed", "#15803d"]
    colors = {name: palette[i % len(palette)] for i, name in enumerate(df.columns)}
    all_vals = []
    for name in df.columns:
        vals = df[name].dropna().values
        if len(vals):
            all_vals.extend(vals.tolist())
    if not all_vals:
        return ""
    lo, hi = min(all_vals), max(all_vals)
    pad = (hi - lo) * 0.08 or 0.1
    lo, hi = lo - pad, hi + pad
    left, right, top, bottom = 56, 18, 24, 48
    w, h = width - left - right, height - top - bottom
    n = len(df)
    def x(i): return left + (i / max(n - 1, 1)) * w
    def y(v): return top + (1 - (v - lo) / (hi - lo)) * h
    parts = [f'<svg viewBox="0 0 {width} {height}" class="chart">']
    for k in range(5):
        yy = top + k / 4 * h
        val = hi - k / 4 * (hi - lo)
        parts.append(f'<line x1="{left}" y1="{yy:.1f}" x2="{left+w}" y2="{yy:.1f}" class="grid"/>')
        parts.append(f'<text x="{left-8}" y="{yy+4:.1f}" class="axis" text-anchor="end">{val:.2f}</text>')
    for i, (name, s) in enumerate(series.items()):
        vals = s.reindex(df.index).values
        pts = " ".join(f"{x(j):.1f},{y(float(v)):.1f}" for j, v in enumerate(vals) if pd.notna(v))
        parts.append(f'<polyline points="{pts}" fill="none" stroke="{colors.get(name,"#333")}" stroke-width="2.2"/>')
        lx = left + 10 + i * 155
        parts.append(f'<line x1="{lx}" y1="{height-20}" x2="{lx+18}" y2="{height-20}" stroke="{colors.get(name,"#333")}" stroke-width="2.2"/>')
        parts.append(f'<text x="{lx+24}" y="{height-16}" class="legend">{name}</text>')
    parts.append(f'<text x="{left}" y="{top-8}" class="axis-title">净值（起点=1）</text>')
    parts.append("</svg>")
    return "".join(parts)


def svg_drawdown(series: pd.Series, label: str = "最终选择", height=220, width=960) -> str:
    vals = np.concatenate(([1.0], (1 + series).to_numpy(dtype=float)))
    nav = np.cumprod(vals)
    dd = nav / np.maximum.accumulate(nav) - 1
    if len(dd) == 0:
        return ""
    lo, hi = float(dd.min()), 0.0
    left, right, top, bottom = 56, 18, 20, 34
    w, h = width - left - right, height - top - bottom
    n = len(dd)
    points = " ".join(
        f"{left + (i/max(n-1,1))*w:.1f},{top + (1-(float(v)-lo)/(hi-lo or 1))*h:.1f}"
        for i, v in enumerate(dd)
    )
    area = f"{left},{top} " + points + f" {left+w},{top}"
    return (
        f'<svg viewBox="0 0 {width} {height}" class="chart">'
        f'<polygon points="{area}" fill="#fee2e2"/>'
        f'<polyline points="{points}" fill="none" stroke="#b91c1c" stroke-width="2"/>'
        f'<text x="{left}" y="{top-6}" class="axis-title">回撤（{label}） 最低 {lo*100:.1f}%</text>'
        f'</svg>'
    )


CSS = r"""
:root{--bg:#f3efe6;--panel:#fffdf9;--ink:#171512;--muted:#726c62;--line:#ddd4c6;--amber:#b45309;--teal:#0f766e;--green:#15803d;--red:#b91c1c}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font-family:"Microsoft YaHei","PingFang SC",system-ui,sans-serif;line-height:1.65;font-size:15px}
.hero{background:radial-gradient(1000px 420px at 20% 0%,#2f5d50,transparent 60%),#141a17;color:#f7f2e7;padding:42px 24px 30px}
.hero-inner{max-width:1180px;margin:0 auto}
.eyebrow{font-size:10px;letter-spacing:.2em;color:#d6b98c}
h1{font-size:clamp(30px,4vw,48px);margin:6px 0 8px;letter-spacing:-.02em}
.lede{color:#e7ddcc;max-width:800px;margin:0;font-size:14px}
.wrap{max-width:1180px;margin:0 auto;padding:24px 24px 64px}
.kpis{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:18px 0}
.kpi{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:16px}
.kpi span{display:block;font-size:11px;color:var(--muted)}
.kpi b{display:block;font-size:26px;line-height:1.2;margin-top:4px}
.kpi em{display:block;font-style:normal;font-size:11px;color:var(--muted);margin-top:4px}
.panel{background:var(--panel);border:1px solid var(--line);border-radius:14px;padding:18px 20px;margin:14px 0}
.panel h2{font-size:16px;margin:0 0 12px}
.panel h3{font-size:13px;margin:16px 0 8px;color:#4b453d}
.chart{width:100%;height:auto;display:block}
.grid{stroke:#e5ddcf;stroke-width:1}
.axis{fill:#8f8577;font-size:10px}
.axis-title{fill:#6b6357;font-size:11px}
.legend{fill:#3d3933;font-size:11px}
table{width:100%;border-collapse:collapse;font-size:12px}
th,td{padding:8px 10px;border-bottom:1px solid #eee7da;text-align:right}
th:first-child,td:first-child{text-align:left}
th{color:#6b6357;font-size:11px;background:#f7f2e8}
tr.hl td{background:#ecfdf5;font-weight:700}
.note{font-size:11px;color:var(--muted)}
.callout{border-left:4px solid var(--amber);background:#fffbeb;padding:14px 18px;border-radius:10px;font-size:13px;margin:14px 0}
.callout.green{border-left-color:var(--green);background:#f0fdf4}
.badge{display:inline-block;font-size:10px;padding:1px 7px;border-radius:99px;background:#e7f5f0;color:#0f766e;margin-left:6px}
@media(max-width:800px){.kpis{grid-template-columns:repeat(2,1fr)}}
"""


def fmt_pct(x, d=1):
    return f"{x*100:.{d}f}%"


def _cell(v, kind="pct", d=1):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "—"
    if kind == "pct":
        return fmt_pct(v, d)
    return f"{v:.{d}f}"


def metrics_table(ms: dict[str, dict], hl: str | None = None, names: list[str] | None = None) -> str:
    rows = []
    for name in (names or list(ms)):
        if name not in ms:
            continue
        m = ms[name]
        cls = ' class="hl"' if name == hl else ""
        rows.append(
            f"<tr{cls}><td>{name}</td><td>{fmt_pct(m['cagr'])}</td><td>{fmt_pct(m['vol'])}</td>"
            f"<td>{m['sharpe']:.2f}</td><td>{fmt_pct(m['max_drawdown'])}</td>"
            f"<td>{m['calmar']:.2f}</td></tr>"
        )
    return (
        "<table><thead><tr><th>组合</th><th>年化</th><th>波动</th><th>Sharpe</th><th>最大回撤</th><th>Calmar</th></tr></thead><tbody>"
        + "".join(rows) + "</tbody></table>"
    )


def core_table(full: dict, ops: dict, hl: str) -> str:
    """核心对比：收益、风险和每年真正需要动手的次数放在同一张表。"""
    names = [
        "简版-季度", "20只完整版（旧）", "简版-年度", "简版-±5%带", "简版-±8%带",
        "中档-纯估值", "复杂-估值×确定性", "60/35/5", "沪深300",
    ]
    rows = []
    for name in names:
        if name not in full:
            continue
        m = full[name]
        cls = ' class="hl"' if name == hl else ""
        times = ops.get(name, (4.0, 4.0))[0] if name in ops else 4.0
        freq = f"{times:.1f} 次" if times < 3 else f"{times:.0f} 次"
        rows.append(
            f"<tr{cls}><td>{name}</td><td>{freq}</td><td>{fmt_pct(m['cagr'])}</td>"
            f"<td>{fmt_pct(m['max_drawdown'])}</td><td>{m['sharpe']:.2f}</td><td>{m['calmar']:.2f}</td></tr>"
        )
    return (
        "<table><thead><tr><th>方案</th><th>每年动手</th><th>年化</th><th>最大回撤</th><th>Sharpe</th><th>Calmar</th></tr></thead><tbody>"
        + "".join(rows) + "</tbody></table>"
    )


def walkforward_table(full: dict, design: dict, valid: dict, hl: str, names: list[str] | None = None) -> str:
    rows = []
    for name in (names or list(full)):
        if name not in full:
            continue
        cls = ' class="hl"' if name == hl else ""
        d, v = design[name], valid[name]
        rows.append(
            f"<tr{cls}><td>{name}</td>"
            f"<td>{fmt_pct(d['cagr'])}</td><td>{fmt_pct(d['max_drawdown'])}</td><td>{d['sharpe']:.2f}</td>"
            f"<td>{fmt_pct(v['cagr'])}</td><td>{fmt_pct(v['max_drawdown'])}</td><td>{v['sharpe']:.2f}</td>"
            f"<td>{v['calmar']:.2f}</td></tr>"
        )
    return (
        "<table><thead><tr><th rowspan='2'>组合</th><th colspan='3'>设计期 2011-2018</th>"
        "<th colspan='4'>验证期 2019-2026</th></tr>"
        "<tr><th>年化</th><th>回撤</th><th>Sharpe</th><th>年化</th><th>回撤</th><th>Sharpe</th><th>Calmar</th></tr></thead><tbody>"
        + "".join(rows) + "</tbody></table>"
    )


def div_compare_table(full: dict, valid: dict, hl: str) -> str:
    names = [
        "银行40+双低波",
        "旧红利(银行50+低波50)",
        "银行50+低波100",
        "纯低波50",
        "纯低波100",
    ]
    rows = []
    for name in names:
        if name not in full or name not in valid:
            continue
        f, v = full[name], valid[name]
        cls = ' class="hl"' if name == hl else ""
        rows.append(
            f"<tr{cls}><td>{name}</td>"
            f"<td>{fmt_pct(f['cagr'])}</td><td>{fmt_pct(f['max_drawdown'])}</td><td>{f['sharpe']:.2f}</td>"
            f"<td>{fmt_pct(v['cagr'])}</td><td>{fmt_pct(v['max_drawdown'])}</td><td>{v['sharpe']:.2f}</td></tr>"
        )
    return (
        "<table><thead><tr><th rowspan='2'>红利桶构造</th><th colspan='3'>全样本 2011-2026</th>"
        "<th colspan='3'>验证期 2019-2026</th></tr>"
        "<tr><th>年化</th><th>回撤</th><th>Sharpe</th><th>年化</th><th>回撤</th><th>Sharpe</th></tr></thead><tbody>"
        + "".join(rows) + "</tbody></table>"
    )


def freq_table(freq: dict) -> str:
    rows = []
    per_year = {"季度": 4, "半年度": 2, "年度": 1}
    for label, item in freq.items():
        m = metrics(item["returns"])
        to = item.get("turnover") or []
        avg_to = float(np.mean([x[1] for x in to])) if to else 0.0
        ann_to = avg_to * per_year.get(label, 4)
        rows.append(
            f"<tr><td>{label}</td><td>{fmt_pct(m['cagr'])}</td><td>{fmt_pct(m['max_drawdown'])}</td>"
            f"<td>{m['sharpe']:.2f}</td><td>{m['calmar']:.2f}</td><td>{fmt_pct(ann_to)}</td></tr>"
        )
    return (
        "<table><thead><tr><th>调仓频率</th><th>年化</th><th>最大回撤</th><th>Sharpe</th><th>Calmar</th><th>年化单边换手</th></tr></thead><tbody>"
        + "".join(rows) + "</tbody></table>"
    )


def trigger_table(triggers: dict) -> str:
    rows = []
    for label, item in triggers.items():
        s = item["returns"]
        ops = item.get("ops") or []
        singles = [x for x in ops if len(x) > 2 and x[2] != "quarter"]
        m = metrics(s)
        v = metrics(slice_period(s, VALID_START, s.index.max()))
        years = max((s.index.max() - s.index.min()).days / 365.25, 1.0)
        rows.append(
            f"<tr><td>{label}</td><td>{len(singles)}</td><td>{len(singles)/years:.2f}</td>"
            f"<td>{fmt_pct(m['cagr'])}</td><td>{fmt_pct(m['max_drawdown'])}</td>"
            f"<td>{m['calmar']:.2f}</td><td>{v['calmar']:.2f}</td></tr>"
        )
    return (
        "<table><thead><tr><th>方案</th><th>15年额外触发</th><th>年均</th><th>年化</th>"
        "<th>最大回撤</th><th>Calmar</th><th>验证期 Calmar</th></tr></thead><tbody>"
        + "".join(rows) + "</tbody></table>"
    )


def generate_report(result: dict, panels: dict, config: dict, stats: dict) -> Path:
    df = result["returns"]
    full = stats["full"]
    design = stats["design"]
    valid = stats["valid"]
    years = ((1 + df).resample("YE").prod() - 1)
    years.index = years.index.year
    nav = (1 + df).cumprod()
    weight_log = result["weights"].get("static_weights", [])
    latest_w = weight_log[-1]["weights"] if weight_log else {}
    start = df.index.min().strftime("%Y-%m-%d")
    end = df.index.max().strftime("%Y-%m-%d")
    simple_ops = result.get("simple_ops", {})

    bench = full["60/35/5"]
    csi = full["沪深300"]

    choice = VARIANT_LABELS.get(stats["choice"], stats["choice"])
    choice_label = choice
    ch_full = full[choice_label]
    ch_valid = valid[choice_label]
    ch_alpha = stats["alpha"][choice]
    ch_excess = stats["excess"][choice]
    gross = metrics(result["gross_choice"])
    fee_drag = gross["cagr"] - ch_full["cagr"]
    complex_m = full["复杂-估值×确定性"]
    band8_m = full["简版-±8%带"]
    simple_m = full["简版-季度"]
    old20_m = full["20只完整版（旧）"]

    conclusion = (
        f"{start} 至 {end}，简化后的 {choice_label} 净费后年化 {fmt_pct(ch_full['cagr'])}，最大回撤 {fmt_pct(ch_full['max_drawdown'])}，"
        f"Sharpe {ch_full['sharpe']:.2f}；同期 60/35/5 静态组合年化 {fmt_pct(bench['cagr'])}、最大回撤 {fmt_pct(bench['max_drawdown'])}，"
        f"沪深300 年化 {fmt_pct(csi['cagr'])}、最大回撤 {fmt_pct(csi['max_drawdown'])}。"
        f"扣除 ETF 持有费后，年化比毛收益少约 {fmt_pct(fee_drag, 2)}。"
    )

    decision = (
        f"结论是：之前的框架确实过度设计了。复杂版（估值×确定性、桶级和成员级双重倾斜）全样本 {fmt_pct(complex_m['cagr'])}、"
        f"回撤 {fmt_pct(complex_m['max_drawdown'])}，简版 {fmt_pct(simple_m['cagr'])}、回撤 {fmt_pct(simple_m['max_drawdown'])}，"
        f"年化只差 {(simple_m['cagr']-complex_m['cagr'])*100:.2f} 个百分点，回撤差 {(simple_m['max_drawdown']-complex_m['max_drawdown'])*100:.2f} 个百分点。"
        "为这点增量维护一整套评分和倾斜规则不划算，因此改为 <b>简版</b>："
        "估值只决定权益总仓位（0%-63%，硬上限 70%），四个权益桶按固定基准比例分配，桶内权重固定，季度复盘时调回。"
        f"验证期简版年化 {fmt_pct(ch_valid['cagr'])}、回撤 {fmt_pct(ch_valid['max_drawdown'])}、Calmar {ch_valid['calmar']:.2f}，"
        f"复杂版为 {fmt_pct(valid['复杂-估值×确定性']['cagr'])}、回撤 {fmt_pct(valid['复杂-估值×确定性']['max_drawdown'])}、Calmar {valid['复杂-估值×确定性']['calmar']:.2f}，"
        "差距在噪音范围内。"
    )

    snooping_note = (
        "全球60/40 与海外、黄金在 2011-2026 回测中收益很高，但这是美元资产和黄金的强势期，属于典型的数据窥视，"
        "因此不据此上调海外和黄金比例。海外维持 5%；当前组合不配置黄金/豆粕，黄金仅保留在对照与压力测试中。"
        "红利低波核心的依据是指数编制规则（股息率/波动率加权、行业上限、定期调仓）带来的内生再平衡，"
        "设计期和验证期都改善了回撤与 Sharpe，而不是因为近两年红利行情好；如果未来红利因子拥挤，这个核心也会跑输。"
        "周期行业保留固定配置，不启用机械价格止盈——该规则设计期有效、验证期失效，属于样本内拟合。"
    )

    kpis = f"""
    <div class="kpis">
      <div class="kpi"><span>简版 净费后年化</span><b>{fmt_pct(ch_full['cagr'])}</b><em>毛收益 {fmt_pct(gross['cagr'])} · 费后拖累 {fmt_pct(fee_drag, 2)}</em></div>
      <div class="kpi"><span>最大回撤</span><b>{fmt_pct(ch_full['max_drawdown'])}</b><em>Calmar {ch_full['calmar']:.2f}</em></div>
      <div class="kpi"><span>年化波动</span><b>{fmt_pct(ch_full['vol'])}</b><em>Sharpe {ch_full['sharpe']:.2f}</em></div>
      <div class="kpi"><span>相对 60/35/5 超额</span><b>{fmt_pct(ch_excess['excess_annual'])}</b><em>t = {ch_excess['excess_t']:.2f}</em></div>
    </div>
    """

    chart_series = {
        "简版（采用）": nav["简版-季度"],
        "简版-±8%带": nav["简版-±8%带"],
        "复杂版": nav["复杂-估值×确定性"],
        "60/35/5": nav["60/35/5"],
        "沪深300": nav["沪深300"],
    }
    yrows = []
    for idx, row in years.iterrows():
        yrows.append(
            f"<tr><td>{idx}</td>"
            + "".join(f"<td>{fmt_pct(row.get(c, 0))}</td>" for c in [choice_label, "60/35/5", "沪深300"])
            + "</tr>"
        )
    yearly_table = (
        f"<table><thead><tr><th>年份</th><th>{choice_label}</th><th>60/35/5</th><th>沪深300</th></tr></thead><tbody>"
        + "".join(yrows) + "</tbody></table>"
    )

    avg_w = {}
    for item in weight_log:
        for k, v in item["weights"].items():
            avg_w[k] = avg_w.get(k, 0) + v
    if weight_log:
        avg_w = {k: v / len(weight_log) for k, v in avg_w.items()}
    wrows = "".join(
        f"<tr><td>{k}</td><td>{fmt_pct(v)}</td><td>{fmt_pct(latest_w.get(k, 0))}</td></tr>"
        for k, v in sorted(avg_w.items(), key=lambda x: -x[1])
    )
    weight_table = (
        "<table><thead><tr><th>资产键</th><th>平均权重</th><th>最新目标权重</th></tr></thead><tbody>"
        + wrows + "</tbody></table>"
    )

    to = result["turnover"].get("static_weights", [])
    avg_turnover = float(np.mean([x[1] for x in to])) if to else 0.0
    ann_turnover = avg_turnover * 4

    alpha_rows = []
    for name in [choice_label, "简版-年度", "简版-±8%带", "中档-纯估值", "复杂-估值×确定性"]:
        if name not in stats["alpha"]:
            continue
        a = stats["alpha"][name]
        e = stats["excess"][name]
        alpha_rows.append(
            f"<tr><td>{name}</td><td>{fmt_pct(e['excess_annual'])}</td><td>{e['excess_t']:.2f}</td>"
            f"<td>{fmt_pct(a['alpha_annual'])}</td><td>{a['alpha_t']:.2f}</td><td>{a['beta']:.2f}</td>"
            f"<td>{fmt_pct(e['win_rate'])}</td></tr>"
        )
    alpha_table = (
        "<table><thead><tr><th>组合 vs 60/35/5</th><th>年化超额</th><th>超额 t</th><th>年化 alpha</th><th>alpha t</th><th>beta</th><th>月度胜率</th></tr></thead><tbody>"
        + "".join(alpha_rows) + "</tbody></table>"
    )

    div_table = div_compare_table(full, valid, choice_label)
    freq_html = freq_table(result.get("freq", {}))
    trigger_html = trigger_table(result.get("triggers", {}))
    core_names = [
        "简版-季度", "20只完整版（旧）", "简版-年度", "简版-±5%带", "简版-±8%带",
        "中档-纯估值", "复杂-估值×确定性", "60/35/5", "沪深300",
    ]
    core_html = core_table(full, simple_ops, choice_label)
    wf_html = walkforward_table(full, design, valid, choice_label, core_names)
    full_metrics_html = metrics_table(full, choice_label, core_names)
    old_div_m = full.get("旧红利(银行50+低波50)", {})
    old_txt = (
        f"旧配置（银行50%+低波50 50%，红利桶8%）全样本 {fmt_pct(old_div_m['cagr'])}、回撤 {fmt_pct(old_div_m['max_drawdown'])}；"
        if old_div_m else ""
    )
    raw_rows = []
    for name in ["低波50指数", "低波100指数", "银行指数"]:
        if name not in full:
            continue
        f, v = full[name], valid[name]
        raw_rows.append(
            f"<tr><td>{name}</td><td>{fmt_pct(f['cagr'])}</td><td>{fmt_pct(f['max_drawdown'])}</td><td>{f['sharpe']:.2f}</td>"
            f"<td>{fmt_pct(v['cagr'])}</td><td>{fmt_pct(v['max_drawdown'])}</td><td>{v['sharpe']:.2f}</td></tr>"
        )
    raw_table = (
        "<table><thead><tr><th rowspan='2'>指数</th><th colspan='3'>全样本</th><th colspan='3'>验证期</th></tr>"
        "<tr><th>年化</th><th>回撤</th><th>Sharpe</th><th>年化</th><th>回撤</th><th>Sharpe</th></tr></thead><tbody>"
        + "".join(raw_rows) + "</tbody></table>"
    )

    html_doc = f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>投资框架回测与样本外验证 · {start} ~ {end}</title>
<style>{CSS}</style></head><body>
<header class="hero"><div class="hero-inner">
<div class="eyebrow">BACKTEST · WALK-FORWARD · NET OF FEES · ANTAO-INSPIRED</div>
<h1>投资框架回测与样本外验证</h1>
<p class="lede">先问“需要多复杂”，再问“收益多少”。同一套资产、同一口径下比较四类操作方案：季度固定权重、年度固定权重、涨跌带触发、以及按估值倾斜的复杂版。设计期 2011-2018 用于观察，验证期 2019-2026 用于检验；全部结果扣除 ETF 持有费和交易成本。</p>
</div></header>
<main class="wrap">
<div class="callout">{conclusion}</div>
<div class="callout green"><b>最终选择：{choice_label}</b>。{decision}</div>
<div class="callout"><b>数据窥视检查：</b>{snooping_note}</div>
{kpis}
<div class="panel"><h2>净值曲线（净费后）</h2>{svg_lines(chart_series)}</div>
<div class="panel"><h2>框架回撤</h2>{svg_drawdown(df[choice_label], choice_label)}</div>

<div class="panel"><h2>复杂度测试：需要那么多层吗</h2>
<p class="note">“每年动手”指真正下单调仓的次数。简版和复杂版都是每季度用当时数据算一次目标，但简版只改权益总仓位这一个数字；涨跌带方案则是季度更新目标、偏离达标才动手。中档=桶级按估值倾斜、桶内固定；复杂版=估值×确定性，桶级和成员级双重倾斜。</p>
{core_html}
<p class="note">关键结论：复杂层相对简版的增量只有约 0.3 个百分点年化和 0.8 个百分点回撤，验证期两者几乎重合；若完全不看估值、始终维持 60% 权益（60/35/5），回撤扩大到 24%。所以保留“估值调总仓位”这一条，其余全部固定，是性价比最高的简化。±8% 带每年只需动手约 0.5 次，年化略高，但回撤扩大到约 15%、Calmar 低于季度版，适合不想每季度下单、且能接受更大回撤的人。标的方面，20 只完整版年化 {fmt_pct(old20_m['cagr'])}、回撤 {fmt_pct(old20_m['max_drawdown'])}；当前 7 只组合年化 {fmt_pct(simple_m['cagr'])}、回撤 {fmt_pct(simple_m['max_drawdown'])}。当前组合同时换了 ERP 信号、提高红利低波、去掉黄金/豆粕，不能把差异只归因于标的数量；但至少说明，精简标的没有拖累收益。</p>
</div>

<div class="panel"><h2>样本外验证：设计期 vs 验证期</h2>
<p class="note">设计期（2011-2018）只用于观察规则是否合理；验证期（2019-2026）不参与任何参数选择。简版-季度是最终采用的方案；其余作为复杂度对照。</p>
{wf_html}
<h3>全样本指标（净费后）</h3>
{full_metrics_html}
</div>

<div class="panel"><h2>红利低波指数：编制规则里的“自动高抛低吸”</h2>
<p class="note"><b>中证红利低波动100（930955）：</b>100 只流动性好、连续分红、股息率高且波动低的股票；按股息率/过去一年波动率加权；每季度调仓；中证二级行业权重不超过 20%。</p>
<p class="note"><b>中证红利低波动（H30269）：</b>先取三年平均股息率前 75 只，再按一年波动率选前 50 只；股息率加权；年度调仓；单票权重不超过 15%。</p>
<p class="note"><b>标普中国A股大盘红利低波50：</b>大盘股中取 12 个月股息率前 100，每个 GICS 板块最多 20 只，再剔除波动率最高的 50 只；股息率加权；每年 1 月、7 月调仓。公开长历史不足，本次只做规则对照，长回测用 H30269/930955 两个中证指数。</p>
<p class="note"><b>内生机制：</b>股息率加权会在股价下跌、股息率上升时自动加仓，在股价上涨、股息率下降时自动减仓；定期调仓强制执行；低波筛选降低回撤；行业上限防止单一行业过度集中。它不是预测，而是用规则把“涨多了卖、跌多了买”制度化。</p>
<div class="callout green"><b>对我们的启示：</b>红利桶不应只是“银行 + 单一低波指数”的卫星仓位，而应以低波红利指数为核心。最终把红利桶从 8% 提高到 16%，内部改为银行 40% + 低波50 30% + 低波100 30%；银行保留收益，但不再占一半。{old_txt}新结构全样本 {fmt_pct(ch_full['cagr'])}、回撤 {fmt_pct(ch_full['max_drawdown'])}；验证期 {fmt_pct(ch_valid['cagr'])}、回撤 {fmt_pct(ch_valid['max_drawdown'])}。两个指数混用，是为了分散编制规则和调仓节奏，而不是押注某一只指数。</div>
{div_table}
<h3>纯指数对照（价格 + 股息近似，净费后）</h3>
{raw_table}
<p class="note">纯指数波动远高于组合，不能直接满仓持有；它们的价值是作为红利桶的“规则化核心”，由总仓位和防御仓控制整体风险。</p>
</div>

<div class="panel"><h2>调仓频率：季度 vs 年度</h2>
{freq_html}
<p class="note">同一套简版规则下，季度调仓的回撤更小、换手更高；年度调仓省事，但回撤明显扩大。若想少动手，优先用复杂度表里的“±8% 带”，而不是直接改成年度——它保留了季度观察，只在偏离足够大时才交易。</p>
</div>

<div class="panel"><h2>条件触发：季度之外还要不要动手</h2>
{trigger_html}
<p class="note">规则是“季度调仓 + 条件触发”。测试了三类：单品种涨幅止盈、单资产权重偏离带、单资产回撤加仓。额外触发每年约 0.1-1.6 次，年化差异都在 0.15 个百分点以内，回撤没有一致改善；回撤加仓甚至因为加仓后继续下跌而略微扩大回撤。季度调仓已经重置累计涨幅，条件触发没有稳健优势，保留纯季度即可。</p>
</div>

<div class="panel"><h2>超额与 alpha（相对 60/35/5，全样本）</h2>
{alpha_table}
<p class="note">60/35/5 与组合的权益总仓位接近，是最公平的对照；沪深300 只用来衡量机会成本。alpha 为月度回归截距年化，t 值为普通 OLS t 值，仅作参考。</p>
</div>

<div class="panel"><h2>年度收益</h2>{yearly_table}</div>
<div class="panel"><h2>平均权重与最新目标权重</h2>
<p class="note">最新权重为回测最后调仓日 {weight_log[-1]['date'] if weight_log else '—'} 的目标权重，不是当前实盘配置。季度平均单边换手约 {fmt_pct(avg_turnover)}，年化约 {fmt_pct(ann_turnover)}。</p>
{weight_table}</div>

<div class="panel"><h2>方法与费用口径</h2>
<p class="note">数据：申万一级行业月度（2006-2026）、中证沪深300/中证500/中证1000/红利低波50/红利低波100（2005-2026）、中国国债收益率（2005-2026）、S&amp;P500（2004-）、纳斯达克100（2014-）、上海金（2016-）。</p>
<p class="note">收益口径：行业/宽基用价格指数 + 股息率/12 近似总收益；红利低波50 与红利低波100 均按 4.5%/年股息率近似，避免用不同假设抬高某一只指数；债券用 2 年期国债收益率构造短久期组合（短债久期 1 年、货币 0 久期）；黄金 2016 年前用货币收益替代；海外 2014 年前用 S&amp;P500 替代纳指。</p>
<p class="note">净费口径：A 股 ETF 持有费 0.5%/年、QDII 0.8%/年、黄金 ETF 0.5%/年、短债/货币 0.2%/年，按月扣除；交易成本按单边 0.1% × 换手率扣除。未计跟踪误差、QDII 溢价、红利税、赎回费和冲击成本。</p>
<p class="note">基准只保留两个主对照：60/35/5（60% 沪深300 + 35% 短债 + 5% 黄金，与组合权益总仓位最接近）和沪深300（机会成本）。全球60/40 只在数据窥视检查中提及，不放进主表——它 2011-2026 的高收益来自美股和黄金的强势期，不能当作未来预期。</p>
<p class="note">最终方案“简版-季度”：估值只决定权益总仓位（0%-63%，硬上限 70%），宽基/资源/红利/低估值四个权益桶按固定基准比例分配，桶内权重固定；每季度复盘一次，把权重调回目标。评分、机会分和确定性仍会计算，但只作估值温度参考，不再直接改变权重；海外 5% 为战略分散，当前不配置黄金/豆粕。单只行业 ETF 不超过 15%，宽基与红利低波单只不超过 30%。</p>
<p class="note">主要局限：申万行业分类在 2021 年调整，煤炭/石油等 2021 年前无独立序列；早期估值分位样本不足 10 年；行业 ETF 多数在回测后期才上市，指数收益不等于可交易 ETF 收益；回测结果不代表未来。</p>
</div>
</main>
<footer style="text-align:center;padding:20px 24px 34px;color:#8f8577;font-size:11px">
  <a href="../../投资仪表盘.html" style="color:inherit">返回仪表盘</a>
</footer>
</body></html>"""
    OUTPUT_HTML.write_text(html_doc, encoding="utf-8")
    return OUTPUT_HTML


def main() -> None:
    config = load_config()
    _log("=" * 64)
    _log("准备长周期数据")
    panels = build_panels()
    _log(f"数据区间：{panels['all_dates'].min().date()} → {panels['all_dates'].max().date()}")
    _log("开始回测（净费后 + 样本外验证）")
    result = run_backtest(config, panels)
    df = result["returns"]

    full = period_metrics(df, START, df.index.max())
    design = period_metrics(df, START, DESIGN_END)
    valid = period_metrics(df, VALID_START, df.index.max())
    alpha = {c: alpha_beta(df[c], df["60/35/5"]) for c in df.columns}
    excess = {c: excess_stats(df[c], df["60/35/5"]) for c in df.columns}

    # 选择规则：设计期排序只作参考；最终版本由两期稳定性 + 操作成本预先确定。
    candidates = [
        "简版-季度", "简版-年度", "简版-±5%带", "简版-±8%带",
        "中档-纯估值", "复杂-估值×确定性",
        "银行50+低波100", "纯低波50", "纯低波100", "银行40+双低波",
        "旧红利(银行50+低波50)",
    ]
    ranked = sorted(
        candidates,
        key=lambda c: (design[c]["calmar"] * 0.5 + design[c]["sharpe"] * 0.5),
        reverse=True,
    )
    choice_key = FINAL_VARIANT
    choice = VARIANT_LABELS[choice_key]

    freq_stats = {}
    for label, item in result.get("freq", {}).items():
        m = metrics(item["returns"])
        to = item.get("turnover") or []
        avg_to = float(np.mean([x[1] for x in to])) if to else 0.0
        freq_stats[label] = {
            **m,
            "avg_turnover": avg_to,
            "annual_turnover": avg_to * {"季度": 4, "半年度": 2, "年度": 1}.get(label, 4),
        }

    stats = {
        "full": full,
        "design": design,
        "valid": valid,
        "alpha": alpha,
        "excess": excess,
        "choice": choice_key,
        "ranked": ranked,
    }

    trigger_stats = {}
    for label, item in result.get("triggers", {}).items():
        s = item["returns"]
        m = metrics(s)
        v = metrics(slice_period(s, VALID_START, s.index.max()))
        years = max((s.index.max() - s.index.min()).days / 365.25, 1.0)
        singles = [x for x in item["ops"] if len(x) > 2 and x[2] != "quarter"]
        trigger_stats[label] = {
            **m,
            "validation_calmar": v["calmar"],
            "count": len(singles),
            "per_year": len(singles) / years,
        }

    config_refs = {
        str(m.get("ref"))
        for b in config.get("buckets", [])
        for m in b.get("members", [])
        if m.get("ref")
    }
    available_refs_set = {f"sw:{c}" for c in panels["sw"]["code"].astype(str).unique()}
    available_refs_set |= {f"cs:{c}" for c, d in panels["cs"].items() if d is not None and len(d)}
    missing_refs = sorted(config_refs - available_refs_set)

    write_json(
        RESULT_JSON,
        {
            "schema_version": model.SCHEMA_VERSION,
            "config_version": str(config.get("meta", {}).get("version", "unknown")),
            "generated_at": now_str(),
            "data_as_of": str(panels["all_dates"].max().date()),
            "params": {
                "start": START,
                "final_variant": FINAL_VARIANT,
                "fees": FEE_RATES,
                "cs_codes": CS_CODES,
                "cs_dividend_yield": "DY_CONST 固定股息率近似（回测）；仪表盘用中证官网最新股息率分位",
            },
            "data_coverage": {
                "missing_refs": missing_refs,
                "sw_months": int(panels["sw"]["date"].nunique()),
                "sw_start": str(panels["sw"]["date"].min().date()),
                "sw_end": str(panels["sw"]["date"].max().date()),
            },
            "start": df.index.min().strftime("%Y-%m-%d"),
            "end": df.index.max().strftime("%Y-%m-%d"),
            "design_period": [str(pd.Timestamp(START).date()), str(DESIGN_END.date())],
            "validation_period": [str(VALID_START.date()), df.index.max().strftime("%Y-%m-%d")],
            "full_metrics": full,
            "design_metrics": design,
            "validation_metrics": valid,
            "alpha_beta": alpha,
            "excess": excess,
            "choice": choice,
            "choice_key": choice_key,
            "ranked": ranked,
            "frequency": freq_stats,
            "triggers": trigger_stats,
            "simple_ops": result.get("simple_ops", {}),
            "fees": {"equity": 0.005, "overseas": 0.008, "gold": 0.005, "defensive": 0.002},
            "yearly": {str(k.year): float(v) for k, v in yearly_returns(df[choice]).items()},
            "latest_weights": result["weights"][choice_key][-1]["weights"] if result["weights"][choice_key] else {},
            "quarters": [x["date"] for x in result["weights"][choice_key]],
        },
    )
    path = generate_report(result, panels, config, stats)

    _log("\n全样本（净费后）：")
    for name in df.columns:
        m = full[name]
        _log(f"  {name}: 年化 {m['cagr']*100:.2f}% | 回撤 {m['max_drawdown']*100:.2f}% | Sharpe {m['sharpe']:.2f} | Calmar {m['calmar']:.2f}")
    _log("\n验证期 2019-2026（净费后）：")
    for name in candidates:
        m = valid[name]
        _log(f"  {name}: 年化 {m['cagr']*100:.2f}% | 回撤 {m['max_drawdown']*100:.2f}% | Sharpe {m['sharpe']:.2f} | Calmar {m['calmar']:.2f}")
    _log(f"\n设计期综合排序（仅参考）：{', '.join(ranked)}")
    _log(f"最终选择：{choice}（估值只调总仓位，桶权重和桶内权重固定）")
    _log("\n调仓频率（2011-07 起）：")
    for label, m in freq_stats.items():
        _log(f"  {label}: 年化 {m['cagr']*100:.2f}% | 回撤 {m['max_drawdown']*100:.2f}% | Sharpe {m['sharpe']:.2f} | 年化换手 {m['annual_turnover']*100:.1f}%")
    _log(f"\n回测报告：{path}")


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    main()
