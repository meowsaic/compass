"""中证指数历史与股息率。"""
from __future__ import annotations

from collections.abc import Iterable

import pandas as pd

from compass.logging import log
from compass.sources.http import http_get
from compass.storage.repositories import Store

# 中证长历史的基期行（2005-01-01）即使与下一交易日数值相同也必须保留。
CS_LONG_BASE_DATE = "2005-01-01"
# PE 单日相对变化超过该倍数即视为水平跳变，只告警不改历史值。
CS_PE_JUMP_RATIO = 1.8


def _same_value(left: pd.Series, right: pd.Series, *, tol: float = 1e-9) -> pd.Series:
    both_nan = left.isna() & right.isna()
    close = left.notna() & right.notna() & ((left - right).abs() <= tol)
    return both_nan | close


def pseudo_row_reasons(
    df: pd.DataFrame,
    *,
    protect_dates: Iterable[str] = (),
) -> pd.Series:
    """识别中证日线中的非交易日伪行，返回与输入同索引的原因序列（正常为空串）。

    确定性规则（可重复执行）：
    - zero_amount_carry_forward：amount==0 且 close/pe 与前一行持平（假日补行）；
    - duplicate_next_observation：close/pe/amount 与下一行完全一致（期初伪行）。
    protect_dates 内的日期永不判为伪行（如 cs_index_long 的 2005-01-01 基期行）。
    """
    if df is None or df.empty:
        return pd.Series([], dtype=object, index=getattr(df, "index", None))
    work = df.reset_index(drop=True)
    dt = pd.to_datetime(work["date"], errors="coerce")
    order = dt.sort_values(kind="mergesort").index
    ordered = work.iloc[order].reset_index(drop=True)
    dates = pd.to_datetime(ordered["date"], errors="coerce")
    close = pd.to_numeric(ordered["close"], errors="coerce") if "close" in ordered else pd.Series(float("nan"), index=ordered.index)
    has_pe = "pe" in ordered.columns
    pe = pd.to_numeric(ordered["pe"], errors="coerce") if has_pe else pd.Series(float("nan"), index=ordered.index)
    has_amount = "amount" in ordered.columns
    amount = pd.to_numeric(ordered["amount"], errors="coerce") if has_amount else pd.Series(float("nan"), index=ordered.index)

    prev_close = close.shift(1)
    next_close = close.shift(-1)
    prev_pe = pe.shift(1)
    next_pe = pe.shift(-1)
    next_amount = amount.shift(-1)

    close_flat = close.notna() & prev_close.notna() & (
        (close - prev_close).abs() <= (prev_close.abs() * 0.001).clip(lower=0.01)
    )
    pe_flat = _same_value(pe, prev_pe, tol=0.01)
    carry_forward = (
        has_amount
        & amount.notna()
        & (amount == 0)
        & close_flat
        & pe_flat
    )
    dup_next = next_close.notna() & _same_value(close, next_close)
    if has_pe:
        dup_next &= _same_value(pe, next_pe)
    if has_amount:
        dup_next &= _same_value(amount, next_amount, tol=1e-6)

    protected = dates.dt.strftime("%Y-%m-%d").isin({str(d)[:10] for d in protect_dates})
    reasons_ordered = pd.Series("", index=ordered.index, dtype=object)
    reasons_ordered.loc[carry_forward & ~protected] = "zero_amount_carry_forward"
    reasons_ordered.loc[dup_next & ~protected & (reasons_ordered == "")] = "duplicate_next_observation"

    reasons_by_position = pd.Series("", index=range(len(work)), dtype=object)
    reasons_by_position.iloc[order.to_numpy()] = reasons_ordered.to_numpy()
    return pd.Series(reasons_by_position.to_numpy(), index=df.index)


def pseudo_row_mask(df: pd.DataFrame, *, protect_dates: Iterable[str] = ()) -> pd.Series:
    return pseudo_row_reasons(df, protect_dates=protect_dates).ne("")


def drop_pseudo_rows(df: pd.DataFrame, *, protect_dates: Iterable[str] = ()) -> pd.DataFrame:
    if df is None or df.empty:
        return df
    mask = pseudo_row_mask(df, protect_dates=protect_dates)
    if not bool(mask.any()):
        return df
    return df.loc[~mask].copy()

# 中证 index-perf 接口的滚动市盈率字段名是 peg（历史约定，不是 PEG 指标）。
REQUIRED_FIELDS = ("tradeDate", "close")
# 中证官网对短时间连续请求会返回 403（同轮稍后可能恢复），按主机留出间隔
# 并配合 http_get 的 403 退避重试，避免把整批指数误判为源失效。
CSINDEX_HOST_INTERVAL = 2.0
CSINDEX_HEADERS = {
    "Accept": "application/json, text/plain, */*",
    "Referer": "https://www.csindex.com.cn/",
}
# 仅当 cs_index_long 的最新日期足够新时才复用它生成 cs_index，避免为同一批指数
# 重复请求两次官网接口触发 403 限流。
CSINDEX_REUSE_MAX_AGE_DAYS = 10
# 只有直接进入 ERP 的沪深300 必须带 PE；其余指数（红利低波、科创等）接口
# 可能根本不返回 peg，强制校验会让它们永久停在 failed，也会连带整源失败。
PE_REQUIRED_CODES = frozenset({"000300"})


def _extract_pe(df: pd.DataFrame, code: str, *, label: str) -> pd.Series | None:
    """取出 PE 序列；缺 peg 或整列为空时，只对需要 PE 的代码报错。

    返回 None 表示该指数 PE 不可用，调用方应只写入收盘价，而不是写一列空 PE。
    """
    if "peg" in df.columns:
        pe = pd.to_numeric(df["peg"], errors="coerce")
        if pe.notna().any():
            return pe
    if code in PE_REQUIRED_CODES:
        raise RuntimeError(
            f"{label} {code} 返回缺少字段 ['peg']（实际字段 {sorted(map(str, df.columns))}），"
            "拒绝写入全空 PE；请检查接口字段是否改名"
        )
    return None


def _reuse_long_history(store: Store, code: str, start: str) -> pd.DataFrame | None:
    """cs_index_long 已覆盖近期数据时直接切片复用，不再重复请求官网。"""
    frame = store.market.load_frame("cs_index_long", ref=code, start=start[:4] + "-" + start[4:6] + "-" + start[6:])
    if frame.empty or "close" not in frame.columns:
        return None
    latest = pd.Timestamp(frame.index.max())
    if latest < pd.Timestamp.now().normalize() - pd.Timedelta(days=CSINDEX_REUSE_MAX_AGE_DAYS):
        return None
    reset = frame.reset_index()
    out = reset[["date", "close"]].copy()
    out["date"] = pd.to_datetime(out["date"], errors="coerce")
    # 必须从 reset_index 后的同索引对象取值；直接用原 frame（日期索引）赋值会因
    # 索引不对齐整列变成 NaN。
    out["pe"] = pd.to_numeric(reset["pe"], errors="coerce") if "pe" in reset.columns else float("nan")
    out["amount"] = (
        pd.to_numeric(reset["amount"], errors="coerce") if "amount" in reset.columns else float("nan")
    )
    return drop_pseudo_rows(out.dropna(subset=["date"]).sort_values("date"))


def refresh_history(store: Store, code: str, *, start: str = "20140101") -> int:
    reused = _reuse_long_history(store, code, start)
    if reused is not None and not reused.empty:
        pe_available = bool(reused["pe"].notna().any())
        store.market.register_dataset("cs_index", "中证指数历史", "input", provider="中证指数", frequency="daily")
        return store.market.upsert_series(
            "cs_index", code, reused, ["close", "pe", "amount"], name=code,
            meta={"pe_available": pe_available},
        )
    url = "https://www.csindex.com.cn/csindex-home/perf/index-perf"
    params = {"indexCode": code, "startDate": start, "endDate": "20991231"}
    r = http_get(
        url, params=params, timeout=60, retries=4,
        headers=CSINDEX_HEADERS, host_interval=CSINDEX_HOST_INTERVAL,
    )
    r.encoding = r.apparent_encoding or "utf-8"
    rows = (r.json() or {}).get("data") or []
    if not rows:
        raise RuntimeError(f"[中证] {code} 无数据")
    df = pd.DataFrame(rows)
    missing = [name for name in REQUIRED_FIELDS if name not in df.columns]
    if missing:
        # 缺日期/收盘价时整列会是 NaN，静默写 0 行会让时效检查看不到缺口。
        raise RuntimeError(
            f"[中证] {code} 返回缺少字段 {missing}（实际字段 {sorted(map(str, df.columns))}），"
            "拒绝写入空序列；请检查接口字段是否改名"
        )
    df["date"] = pd.to_datetime(df["tradeDate"].astype(str), format="%Y%m%d", errors="coerce")
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    # tradingValue 是成交金额（亿元）；换手率、量能类指标需要它，且历史可回补。
    df["amount"] = pd.to_numeric(df.get("tradingValue"), errors="coerce")
    pe = _extract_pe(df, code, label="[中证]")
    df["pe"] = pe if pe is not None else float("nan")
    df = df[["date", "close", "pe", "amount"]].dropna(subset=["date"]).sort_values("date")
    pseudo = pseudo_row_mask(df)
    if bool(pseudo.any()):
        log(f"[中证] {code} 过滤 {int(pseudo.sum())} 行非交易日伪行")
        df = df.loc[~pseudo].copy()
    if pe is None:
        log(f"[中证] {code} 未返回可用 PE（peg），仅写入收盘价；该指数估值分位不可用")
    store.market.register_dataset("cs_index", "中证指数历史", "input", provider="中证指数", frequency="daily")
    return store.market.upsert_series(
        "cs_index", code, df, ["close", "pe", "amount"], name=code,
        meta={"pe_available": pe is not None},
    )


def refresh_dividend(store: Store, code: str) -> int:
    import akshare as ak

    df = ak.index_value_csindex(symbol=code)
    if df is None or df.empty:
        raise RuntimeError(f"[中证股息] {code} 返回空")
    df = df.rename(
        columns={"日期": "date", "市盈率1": "pe1", "市盈率2": "pe2", "股息率1": "dy1", "股息率2": "dy2"}
    )
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    for c in ("pe1", "pe2", "dy1", "dy2"):
        df[c] = pd.to_numeric(df.get(c), errors="coerce")
    df = df[["date", "pe1", "pe2", "dy1", "dy2"]].dropna(subset=["date"]).sort_values("date")
    store.market.register_dataset("cs_dividend", "中证指数股息率", "input", provider="中证指数", frequency="daily")
    return store.market.upsert_series("cs_dividend", code, df, ["pe1", "pe2", "dy1", "dy2"])
