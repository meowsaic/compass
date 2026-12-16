"""月度回测面板：从 SQLite 读取、拼接、派生与可用性过滤。"""
from __future__ import annotations

import copy
import hashlib

import pandas as pd

from compass.domain.types import Panels
from compass.domain.universes import cs_codes_from_config
from compass.logging import log
from compass.storage.repositories import Store

DY_CONST = {"000300": 2.5, "000905": 1.5, "000852": 1.2, "930955": 4.5, "H30269": 4.5}
BUCKET_RET = {"overseas": "overseas", "gold": "gold", "commodity": "soybean", "defensive": "defensive"}

# 决策输入时效上限：沪深300 PE 为月频口径，允许月末与最后交易日的最多一个月错位；
# 10Y 国债为日频，正常应落在调仓日所在交易日，超过两周说明数据已停滞。
MAX_PE_INPUT_STALE_DAYS = 31
MAX_RATE_INPUT_STALE_DAYS = 15


def sw_frame(store: Store, dataset: str = "sw_monthly") -> pd.DataFrame:
    long = store.market.load_series(dataset)
    if long.empty:
        return pd.DataFrame()
    wide = long.pivot_table(index=["date", "ref"], columns="field", values="value", aggfunc="last").reset_index()
    wide = wide.rename(columns={"ref": "code"})
    names = store.market.series_names(dataset)
    wide["name"] = wide["code"].astype(str).map(names).fillna(wide["code"].astype(str))
    return wide


def _cs_frame(store: Store, dataset: str, code: str) -> pd.DataFrame:
    df = store.market.load_frame(dataset, ref=code)
    if df.empty:
        return pd.DataFrame()
    out = df.reset_index()
    out["name"] = store.market.series_names(dataset).get(code, code)
    return out


def _lg_frame(store: Store) -> pd.DataFrame:
    df = store.market.load_frame("legulegu_pe", ref="000300")
    if df.empty:
        return pd.DataFrame()
    out = df.reset_index()
    # 乐咕是月度序列；统一到月末标签，避免月中把当月值提前用于上一个月末。
    out["date"] = pd.to_datetime(out["date"]).dt.to_period("M").dt.to_timestamp("M")
    return out.sort_values("date").drop_duplicates("date")


def to_monthly(df: pd.DataFrame, value: str = "close") -> pd.Series:
    x = df[["date", value]].dropna().copy()
    x["date"] = pd.to_datetime(x["date"])
    s = x.set_index("date").sort_index()[value].resample("ME").last()
    s.index = s.index.to_period("M").to_timestamp("M")
    return s


def _patch_pe_with_lg(cs: dict[str, pd.DataFrame], lg: pd.DataFrame) -> tuple[dict[str, pd.DataFrame], str]:
    """用乐咕静态 PE 补齐 000300 在 2011-06 之前的缺失段。"""
    if lg.empty or "000300" not in cs:
        return cs, "csindex"
    m = lg[["date", "static_pe"]].rename(columns={"static_pe": "pe_lg"}).dropna().sort_values("date")
    out = {k: v.copy() for k, v in cs.items()}
    x = out["000300"].copy()
    x["date"] = pd.to_datetime(x["date"])
    if "pe" not in x.columns:
        x["pe"] = float("nan")
    x = x.sort_values("date")
    x = pd.merge_asof(x, m, on="date", direction="backward")
    first_cs = x.loc[x["pe"].notna(), "date"].min()
    mask = (x["date"] < first_cs) & x["pe"].isna() & x["pe_lg"].notna()
    x.loc[mask, "pe"] = x.loc[mask, "pe_lg"]
    cols = ["date", "close", "pe", "name"]
    if "pe_erp" in x.columns:
        cols = ["date", "close", "pe", "pe_erp", "name"]
    out["000300"] = x[cols].copy()
    return out, "legulegu_static_pe_until_2011-06 + csindex_pe"


def blend_pe_erp(cs: pd.DataFrame, lg: pd.DataFrame) -> pd.DataFrame:
    """在 000300 日度表上增加 pe_erp（ERP 专用），不改动 pe（估值分位用）。

    ERP 取“当下最可信的观测”，而不是把两个源各半混合：
    - 中证 PE 从 2011-06 起有日频滚动 PE（近 12 个月盈利），当日值即可用；
    - 之前只有乐咕静态 PE（上年年报盈利），且只有月末观测，前填到交易日。
    混合会把“上年年报”的滞后口径掺进当日滚动口径，再用月末台阶覆盖日频信息，
    等于主动丢弃已知信息；实测两源重叠期 ERP 中位仅差 0.16pp、2011-06 接缝
    跳变 0.06pp，平滑收益为零而引入的滞后最大 1.5pp。

    乐咕只用于补中证首个有效 PE 之前的历史；中证序列开始（首个有效正值 PE）
    之后只认中证 PE，缺口保持 NaN，让时效检查能发现停更，不得用乐咕回填。
    """
    out = cs.copy()
    out["date"] = pd.to_datetime(out["date"])
    out = out.sort_values("date")
    # 老库可能因为历史缺陷只有 close 而没有 pe 列：按“无有效 PE”处理，
    # 由下游明确报错，而不是在这里 KeyError。
    out["pe"] = pd.to_numeric(out["pe"], errors="coerce") if "pe" in out.columns else float("nan")

    if lg is None or lg.empty or not {"date", "static_pe"} <= set(lg.columns):
        out["pe_lg"] = float("nan")
    else:
        m = lg[["date", "static_pe"]].rename(columns={"static_pe": "pe_lg"})
        m["date"] = pd.to_datetime(m["date"])
        m["pe_lg"] = pd.to_numeric(m["pe_lg"], errors="coerce")
        m = m.dropna(subset=["pe_lg"]).sort_values("date")
        if m.empty:
            out["pe_lg"] = float("nan")
        else:
            out = pd.merge_asof(out, m, on="date", direction="backward")

    cs_pe = out["pe"].where(out["pe"] > 0)
    lg_pe = out["pe_lg"].where(out["pe_lg"] > 0)
    first_cs = out.loc[cs_pe.notna(), "date"].min()
    if pd.isna(first_cs):
        # 中证 PE 完全缺失：用乐咕静态 PE 覆盖整段等于伪造日频滚动 PE，
        # 留给下游按“缺少有效 PE”明确报错。
        out["pe_erp"] = pd.Series(float("nan"), index=out.index)
    else:
        # 边界取中证首个有效正值 PE 的日期：之前用乐咕补历史，当天及之后
        # 只用中证 PE；断档保持 NaN，交给 erp_inputs_at/时效检查暴露停更。
        out["pe_erp"] = cs_pe.where(out["date"] >= first_cs, lg_pe)
    out = out.drop(columns=["pe_lg"])
    if "name" not in out.columns:
        out["name"] = "沪深300"
    return out[["date", "close", "pe", "pe_erp", "name"]]


def config_gold_target_weight(config: dict | None) -> float:
    """config.json 的黄金桶 base 权重：只服务旧 analysis/回测。

    只认桶 id == gold；commodity（豆粕）是独立桶，不计入黄金。
    """
    if not isinstance(config, dict):
        return 0.0
    for bucket in config.get("buckets") or []:
        bucket_id = str(bucket.get("id") or bucket.get("key") or bucket.get("bucket") or "")
        if bucket_id != "gold":
            continue
        raw = bucket.get("base")
        if raw is None:
            raw = bucket.get("target_weight", 0.0)
        try:
            return max(0.0, float(raw))
        except (TypeError, ValueError):
            return 0.0
    return 0.0


def gold_commodity_target_weight(
    config: dict | None = None, policy: dict | None = None
) -> float:
    """决策 policy 的 gold_commodity 目标权重（只服务新决策）。

    与 allocate_core_weights 共用 enabled / target_weight 优先于 default_weight /
    max_weight 上限口径。config.json gold 桶由 ``config_gold_target_weight`` 单独
    判断，不在这里取大；commodity（豆粕）与 gold 分开。
    """
    from compass.domain.decision.allocation import (
        gold_commodity_target_weight as policy_gold_weight,
    )

    if isinstance(policy, dict):
        return policy_gold_weight(policy)
    if isinstance(config, dict) and "buckets" not in config and (
        "core" in config or "core_equity" in config
    ):
        return policy_gold_weight(config)
    if policy is None and isinstance(config, dict):
        # 兼容旧的单参调用：传 policy 时在上一分支处理；这里仅返回 policy 默认值。
        try:
            from compass.domain.decision.policy import load_decision_policy

            return policy_gold_weight(load_decision_policy())
        except Exception:  # noqa: BLE001
            return 0.0
    return policy_gold_weight(policy or {})


def build_panels(
    store: Store,
    config: dict | None = None,
    sw_monthly: pd.DataFrame | None = None,
    patch_pe: bool = True,
    policy: dict | None = None,
) -> Panels:
    """构建回测面板；sw_monthly 可显式传入（测试/研究），policy 可传入决策 policy。"""
    warnings: list[str] = []
    sw = sw_monthly if sw_monthly is not None else sw_frame(store)
    if sw is None or sw.empty:
        raise RuntimeError("[面板] 申万月度数据为空，无法构建回测面板")
    sw = sw.copy()
    sw["date"] = pd.to_datetime(sw["date"]).dt.to_period("M").dt.to_timestamp("M")
    sw["code"] = sw["code"].astype(str)
    sw = sw.sort_values(["date", "code"])
    _validate_monthly_continuity(sw["date"])

    cs = {code: _cs_frame(store, "cs_index_long", code) for code in cs_codes_from_config(config)}
    cs = {k: v for k, v in cs.items() if not v.empty}
    lg = _lg_frame(store)
    pe_source = "csindex"
    if "000300" in cs:
        # 先用原始中证 PE 判定“中证开始”并生成 pe_erp，再做 pe 的乐咕历史补丁，
        # 避免补丁把边界提前到乐咕首个观测日。
        cs["000300"] = blend_pe_erp(cs["000300"], lg)
    if patch_pe:
        cs, pe_source = _patch_pe_with_lg(cs, lg)
    if "000300" in cs:
        pe_source = "csindex rolling PE (daily); legulegu static PE before 2011-06"

    treasury = store.market.load_frame("treasury_long", ref="").reset_index()
    if treasury.empty:
        raise RuntimeError("[面板] 国债长历史为空")
    _validate_treasury_long(treasury)
    gold = store.market.load_frame("gold", ref="").reset_index()
    spx = store.market.load_frame("spx", ref="").reset_index()

    sw_close = sw.pivot_table(index="date", columns="code", values="close").sort_index()
    sw_close.index = sw_close.index.to_period("M").to_timestamp("M")
    sw_dy = sw.pivot_table(index="date", columns="code", values="dy").sort_index()
    sw_dy.index = sw_dy.index.to_period("M").to_timestamp("M")
    # 即使某月所有行业 dy 都缺失，也必须保留完整月末索引；否则 shift(1)
    # 会把后续月份错位，并让当前月本应使用的上月股息变成 NaN。
    sw_dy = sw_dy.reindex(sw_close.index)
    # 不用 ffill 把缺失月份伪造成“价格不变、收益 0”。意外断档会在实际持有月份
    # 由 run_weights 严格报错；未上市/未使用资产的 NaN 可以保留。
    sw_ret = sw_close.pct_change(fill_method=None) + sw_dy.shift(1) / 100.0 / 12.0

    cs_ret = {}
    for code, df in cs.items():
        s = to_monthly(df, "close")
        cs_ret[code] = s.pct_change(fill_method=None) + DY_CONST.get(code, 0.0) / 100.0 / 12.0

    tr = treasury.copy()
    tr["date"] = pd.to_datetime(tr["date"])
    tr = tr.set_index("date").sort_index().resample("ME").last()
    tr.index = tr.index.to_period("M").to_timestamp("M")
    y2 = tr["cn2y"]
    short_ret = y2 / 100.0 / 12.0 - 1.0 * (y2.diff() / 100.0)
    money_ret = y2 / 100.0 / 12.0
    def_ret = 0.6 * short_ret + 0.4 * money_ret

    # 显式 fill_method=None：pandas 默认 pad 会把内部缺失月伪装成 0 收益。
    spx_ret = to_monthly(spx, "close").pct_change(fill_method=None)
    ov_ret = spx_ret
    gold_missing = (
        gold.empty
        or "close" not in gold.columns
        or pd.to_numeric(gold["close"], errors="coerce").dropna().empty
    )
    if gold_missing:
        gold_weight = config_gold_target_weight(config)
        if gold_weight > 0:
            raise ValueError(
                "gold 缺失，禁止回测/建议：config 黄金桶目标权重 > 0，"
                "但 gold 长历史为 0 行；请补齐上金所/黄金数据，或把 config 黄金桶 base 设为 0。"
                "禁止用其他品种冒充上金所数据。"
            )
        warning = (
            "gold 缺失，config 黄金桶目标权重为 0：返回全 NaN 的 gold 收益列，"
            "不参与回测/建议（禁止用其他品种冒充上金所）"
        )
        warnings.append(warning)
        log(f"[面板] WARNING: {warning}")
        gold_ret = pd.Series(float("nan"), index=sw_close.index, dtype=float)
    else:
        gold_ret = to_monthly(gold, "close").pct_change(fill_method=None)
    soy = store.market.load_frame("soybean", ref="").reset_index()
    soy_ret = to_monthly(soy, "close").pct_change(fill_method=None) if not soy.empty else None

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
    if soy_ret is not None:
        ret["soybean"] = soy_ret
    ret = ret.reindex(all_dates)
    # 保留 NaN：它代表不可用，而不是 0 收益。只有实际正权重持有该资产时才阻断。
    # 现金/货币收益不能自动替代缺失的黄金或其他风险资产。

    return Panels(
        sw=sw,
        sw_first=sw.groupby("code")["date"].min(),
        cs=cs,
        cs_ret=cs_ret,
        cs_first={code: df["date"].min() for code, df in cs.items() if not df.empty},
        treasury=treasury,
        ret=ret,
        all_dates=all_dates,
        pe_source=pe_source,
        warnings=warnings,
    )


def _validate_monthly_continuity(dates: pd.Series | pd.DatetimeIndex) -> None:
    idx = pd.DatetimeIndex(pd.to_datetime(pd.Series(dates).unique())).sort_values()
    if len(idx) < 2:
        return
    expected = pd.period_range(idx[0].to_period("M"), idx[-1].to_period("M"), freq="M")
    missing = sorted(set(expected) - set(idx.to_period("M")))
    if missing:
        raise ValueError(f"申万月度数据缺月：{[str(m) for m in missing[:6]]}")


def _validate_treasury_long(df: pd.DataFrame) -> None:
    if df.empty or not {"date", "cn10y"} <= set(df.columns):
        raise ValueError("国债长历史缺少 date/cn10y")
    d = pd.to_datetime(df["date"], errors="coerce")
    if d.notna().sum() < 1000:
        raise ValueError("国债长历史有效行数过少")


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
    cfg["instruments"] = [i for i in cfg["instruments"] if (not i.get("ref")) or i["ref"] in refs]
    return cfg


def erp_inputs_at(panels: Panels, t: pd.Timestamp) -> tuple[float, float, str, str]:
    """返回 (PE, 10Y, 10Y 日期, PE 日期)。日期用于时效校验，避免停滞输入静默参与决策。"""
    tr = panels.treasury
    trs = tr[tr["date"] <= t].dropna(subset=["cn10y"])
    if trs.empty:
        raise ValueError(f"{pd.Timestamp(t).date()} 缺少 10Y 国债收益率，无法计算 ERP")
    y10 = float(trs.iloc[-1]["cn10y"])
    tr_date = str(pd.to_datetime(trs.iloc[-1]["date"]).date())

    cs300 = panels.cs.get("000300")
    if cs300 is None or not len(cs300):
        raise ValueError(f"{pd.Timestamp(t).date()} 缺少沪深300 PE 历史，无法计算 ERP")
    col = "pe_erp" if "pe_erp" in cs300.columns else "pe"
    sub = cs300[cs300["date"] <= t].dropna(subset=[col])
    if sub.empty:
        raise ValueError(f"{pd.Timestamp(t).date()} 之前没有有效的沪深300 PE，无法计算 ERP")
    pe = float(pd.to_numeric(sub.iloc[-1][col], errors="coerce"))
    pe_date = str(pd.to_datetime(sub.iloc[-1]["date"]).date())
    return pe, y10, tr_date, pe_date


def assert_input_fresh(label: str, input_date: str, t: pd.Timestamp, max_days: int) -> None:
    """调仓日 t 使用的输入必须足够新；否则报错，不静默使用陈旧数据。"""
    gap = (pd.Timestamp(t).normalize() - pd.Timestamp(input_date).normalize()).days
    if gap > max_days:
        raise ValueError(
            f"{label}最新值为 {input_date}，距调仓日 {pd.Timestamp(t).date()} 已 {gap} 天"
            f"（上限 {max_days} 天）；拒绝用停滞输入计算 ERP 与目标权重"
        )


def panels_fingerprint(panels: Panels) -> str:
    """对回测实际使用的面板做稳定哈希；用于区分数据修订与代码变更。"""
    digest = hashlib.sha256()

    def add(name: str, frame: pd.DataFrame | None) -> None:
        digest.update(name.encode("utf-8"))
        if frame is None or frame.empty:
            return
        clean = frame.sort_index().reset_index(drop=True)
        digest.update(pd.util.hash_pandas_object(clean, index=True).values.tobytes())

    add("ret", panels.ret)
    add("sw", panels.sw.sort_values(["date", "code"]) if not panels.sw.empty else panels.sw)
    for code, frame in sorted(panels.cs.items()):
        add(f"cs:{code}", frame.sort_values("date") if not frame.empty else frame)
    if panels.treasury is not None and not panels.treasury.empty:
        add("treasury", panels.treasury.sort_values("date"))
    return digest.hexdigest()



