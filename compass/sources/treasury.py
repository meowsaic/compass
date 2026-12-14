"""中国 10 年期国债收益率。"""
from __future__ import annotations

import pandas as pd

from compass.logging import log
from compass.storage.repositories import Store


def refresh(store: Store) -> int:
    import akshare as ak

    try:
        # 同一接口本身支持长历史；只取最近两年会让数据目录误以为 10Y 只有 2024 起。
        df = ak.bond_zh_us_yield_em(start_date="20050101")
        df = df.rename(
            columns={
                "日期": "date",
                "中国国债收益率2年": "cn2y",
                "中国国债收益率10年": "cn10y",
            }
        )
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        for col in ("cn2y", "cn10y"):
            df[col] = pd.to_numeric(df[col], errors="coerce")
        out = df[["date", "cn2y", "cn10y"]].dropna(subset=["date"]).sort_values("date")
        if out.empty or out["cn10y"].notna().sum() == 0:
            raise RuntimeError("接口返回空")
        store.market.register_dataset("treasury", "10Y 国债收益率", "input", provider="东方财富", frequency="daily")
        count = store.market.upsert_series("treasury", "", out, ["cn2y", "cn10y"], name="国债收益率")
        # 同步维护长历史，避免日更与回测/ERP 使用的长历史在尾部脱节。
        store.market.register_dataset(
            "treasury_long", "国债长历史（2Y/10Y）", "input", provider="东方财富", frequency="daily"
        )
        count += store.market.upsert_series("treasury_long", "", out, ["cn2y", "cn10y"], name="国债长历史")
        return count
    except Exception as exc:  # noqa: BLE001
        # 绝不能吞掉异常返回 0：编排层会把“没抛异常”记成成功，陈旧利率就无从报警。
        log(f"[国债] 更新失败：{type(exc).__name__} {str(exc)[:80]}")
        raise RuntimeError(f"[国债] 更新失败：{type(exc).__name__} {str(exc)[:120]}") from exc
