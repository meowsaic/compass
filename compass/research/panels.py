"""离线赔率研究所需的最小面板：月频日历、中证收益与国债序列。

仅服务 `research/odds.py` 的离线研究；不参与核心决策与核心回测。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from compass.domain.types import StoreReader


@dataclass
class Panels:
    all_dates: pd.DatetimeIndex
    cs: dict[str, pd.DataFrame] = field(default_factory=dict)
    ret: pd.DataFrame = field(default_factory=pd.DataFrame)
    def_ret: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))
    treasury: pd.DataFrame = field(default_factory=lambda: pd.DataFrame())
    warnings: list[str] = field(default_factory=list)


def build_panels(store: StoreReader, config: dict[str, Any] | None = None) -> Panels:
    """由本地库构造赔率研究面板：月频日历取申万月度日期，收益与国债取本地长历史。"""
    warnings: list[str] = []
    sw = store.market.load_series("sw_monthly", fields=["close"])
    if sw is not None and not sw.empty:
        all_dates = pd.DatetimeIndex(pd.to_datetime(sw["date"], errors="coerce").dropna().unique()).sort_values()
    else:
        all_dates = pd.DatetimeIndex([])

    cs: dict[str, pd.DataFrame] = {}
    try:
        cs_close = store.market.load_wide("cs_index", "close")
    except Exception:  # noqa: BLE001
        cs_close = pd.DataFrame()
    if cs_close is not None and not cs_close.empty:
        cs_close.index = pd.to_datetime(cs_close.index)
        monthly_close = cs_close.sort_index().resample("ME").last()
        monthly_close.index = monthly_close.index.to_period("M").to_timestamp("M")
        monthly_ret = monthly_close.pct_change(fill_method=None)
        ret = pd.DataFrame(index=all_dates if len(all_dates) else monthly_close.index)
        for code in monthly_ret.columns:
            ret[f"cs:{code}"] = monthly_ret[code].reindex(ret.index)
        for code in cs_close.columns:
            try:
                frame = store.market.load_frame("cs_index", ref=str(code))
            except Exception:  # noqa: BLE001
                frame = pd.DataFrame()
            if frame is None or frame.empty:
                continue
            frame = frame.reset_index()
            if "date" not in frame.columns:
                frame = frame.rename(columns={frame.columns[0]: "date"})
            frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
            cs[str(code)] = frame
    else:
        ret = pd.DataFrame(index=all_dates)
        warnings.append("cs_index 为空，赔率研究缺少中证收益")

    if not len(all_dates):
        all_dates = pd.DatetimeIndex(ret.index)

    try:
        treasury = store.market.load_frame("treasury", ref="")
        treasury = treasury.reset_index() if treasury is not None and not treasury.empty else pd.DataFrame()
    except Exception:  # noqa: BLE001
        treasury = pd.DataFrame()
    if not treasury.empty and "date" in treasury.columns:
        treasury["date"] = pd.to_datetime(treasury["date"], errors="coerce")
    else:
        warnings.append("treasury 为空，赔率研究缺少国债收益率")

    def_ret = pd.Series(dtype=float)
    if not treasury.empty and {"date", "cn2y"} <= set(treasury.columns):
        tr = treasury.copy()
        tr["date"] = pd.to_datetime(tr["date"], errors="coerce")
        tr = tr.dropna(subset=["date"]).set_index("date").sort_index().resample("ME").last()
        tr.index = tr.index.to_period("M").to_timestamp("M")
        y2 = pd.to_numeric(tr["cn2y"], errors="coerce")
        short_ret = y2 / 100.0 / 12.0 - (y2.diff() / 100.0)
        money_ret = y2 / 100.0 / 12.0
        def_ret = (0.6 * short_ret + 0.4 * money_ret).reindex(all_dates)
    if len(all_dates) and len(ret):
        ret = ret.reindex(all_dates)
        if len(def_ret):
            ret["defensive"] = def_ret

    return Panels(all_dates=all_dates, cs=cs, ret=ret, def_ret=def_ret, treasury=treasury, warnings=warnings)
