"""乐咕沪深300 静态/滚动 PE。"""
from __future__ import annotations

import pandas as pd

from compass.logging import log
from compass.storage.repositories import Store


def load_lg_pe(refresh: bool = False, store: Store | None = None) -> pd.DataFrame:
    s = store or Store()
    df = s.market.load_frame("legulegu_pe", ref="000300")
    if not refresh and not df.empty:
        return df.reset_index()
    try:
        import akshare as ak

        raw = ak.stock_index_pe_lg(symbol="沪深300")
        out = raw.rename(
            columns={"日期": "date", "静态市盈率": "static_pe", "滚动市盈率": "rolling_pe"}
        )[["date", "static_pe", "rolling_pe"]].copy()
        out["date"] = pd.to_datetime(out["date"])
        s.market.register_dataset("legulegu_pe", "沪深300 PE（乐咕）", "input", provider="乐咕乐股", frequency="monthly")
        s.market.upsert_series("legulegu_pe", "000300", out, ["static_pe", "rolling_pe"], name="沪深300")
        log(f"[乐咕] 沪深300 PE {len(out)} 行")
        return out
    except Exception as exc:  # noqa: BLE001
        if df.empty:
            raise RuntimeError(f"[乐咕] 抓取失败且无缓存：{exc}") from exc
        log(f"[乐咕] 刷新失败，使用缓存：{type(exc).__name__} {str(exc)[:80]}")
        return df.reset_index()
