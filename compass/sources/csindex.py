"""中证指数历史与股息率。"""
from __future__ import annotations

import pandas as pd

from compass.logging import log
from compass.sources.http import http_get
from compass.storage.repositories import Store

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
    return out.dropna(subset=["date"]).sort_values("date")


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
