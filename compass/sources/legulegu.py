"""乐咕沪深300 静态/滚动 PE。"""
from __future__ import annotations

import pandas as pd

from compass.logging import log
from compass.storage.repositories import Store


def load_lg_pe(refresh: bool = False, store: Store | None = None, *, raise_on_failure: bool = False) -> pd.DataFrame:
    """读取/刷新乐咕沪深 300 PE。

    raise_on_failure=True 时，刷新失败即使有缓存也抛错，让编排层把数据源记为失败，
    而不是因为“返回了缓存”被记成成功、要等 max_age 过期才报警。
    """
    s = store or Store()
    df = s.market.load_frame("legulegu_pe", ref="000300")
    if not refresh and not df.empty:
        return df.reset_index()
    try:
        import akshare as ak

        raw = ak.stock_index_pe_lg(symbol="沪深300")
        if raw is None or raw.empty:
            raise RuntimeError("接口返回空")
        out = raw.rename(
            columns={"日期": "date", "静态市盈率": "static_pe", "滚动市盈率": "rolling_pe"}
        )[["date", "static_pe", "rolling_pe"]].copy()
        out["date"] = pd.to_datetime(out["date"], errors="coerce")
        out = out.dropna(subset=["date"]).sort_values("date")
        if out.empty:
            raise RuntimeError("接口返回空")
        s.market.register_dataset("legulegu_pe", "沪深300 PE（乐咕）", "input", provider="乐咕乐股", frequency="monthly")
        s.market.upsert_series("legulegu_pe", "000300", out, ["static_pe", "rolling_pe"], name="沪深300")
        log(f"[乐咕] 沪深300 PE {len(out)} 行")
        return out
    except Exception as exc:  # noqa: BLE001
        if raise_on_failure:
            raise RuntimeError(f"[乐咕] 抓取失败：{type(exc).__name__} {str(exc)[:120]}") from exc
        if df.empty:
            raise RuntimeError(f"[乐咕] 抓取失败且无缓存：{exc}") from exc
        log(f"[乐咕] 刷新失败，使用缓存：{type(exc).__name__} {str(exc)[:80]}")
        return df.reset_index()


# ---------------------------------------------------------------------------
# 全 A 估值四件套（PB 中位数 / 破净率 / 股息率 / PE 中位数）
# ---------------------------------------------------------------------------
#
# 这四项是综合赔率体系里「全市场横截面」的现成历史序列：乐咕按全A个股逐日
# 统计并保留 2005 年以来数据，避免自建截面「只能从现在积累」的空窗。只落原值，
# 不落乐咕自带的 quantile 列（那是全样本分位，含前视偏差，研究层必须自算）。

LG_VALUATION_DATASET = "lg_valuation"
LG_VALUATION_REF = "all_a"
# 乐咕页面偶发返回不含 _csrf 的拦截页（DataParsingError）或短暂 403；
# 同一请求短退避重试即可恢复，不能把一次抖动当成该字段永久缺失。
LG_PB_ATTEMPTS = 4
LG_PB_PAUSE = 1.0


def _all_a_pb() -> pd.DataFrame:
    import time

    import akshare as ak

    raw = None
    last: Exception | None = None
    for i in range(LG_PB_ATTEMPTS):
        try:
            raw = ak.stock_a_all_pb()
            if raw is not None and not raw.empty:
                break
            last = RuntimeError("接口返回空")
        except Exception as exc:  # noqa: BLE001
            last = exc
        if i < LG_PB_ATTEMPTS - 1:
            log(f"[乐咕全A PB] 第 {i + 1} 次失败（{type(last).__name__}），重试")
            time.sleep(LG_PB_PAUSE * (i + 1))
    if raw is None or raw.empty:
        raise RuntimeError(
            f"[乐咕全A PB] 连续 {LG_PB_ATTEMPTS} 次抓取失败：{type(last).__name__} {str(last)[:160]}"
        ) from last
    out = raw.rename(columns={"date": "date", "middlePB": "pb_median", "equalWeightAveragePB": "pb_ew"})
    out["date"] = pd.to_datetime(out["date"], errors="coerce")
    out = out[["date", "pb_median", "pb_ew"]].dropna(subset=["date"])
    if out.empty:
        raise RuntimeError("[乐咕全A PB] 接口返回空")
    return out.sort_values("date")


def _all_a_broken_net() -> pd.DataFrame:
    import akshare as ak

    raw = ak.stock_a_below_net_asset_statistics()
    out = raw.rename(
        columns={
            "date": "date",
            "below_net_asset": "broken_net_count",
            "total_company": "stock_count",
            "below_net_asset_ratio": "broken_net_ratio",
        }
    )
    out["date"] = pd.to_datetime(out["date"], errors="coerce")
    out = out[["date", "broken_net_count", "stock_count", "broken_net_ratio"]].dropna(subset=["date"])
    return out.sort_values("date")


def _all_a_dividend() -> pd.DataFrame:
    import akshare as ak

    raw = ak.stock_a_gxl_lg()
    out = raw.rename(columns={"日期": "date", "股息率": "dy"})
    out["date"] = pd.to_datetime(out["date"], errors="coerce")
    out = out[["date", "dy"]].dropna(subset=["date"])
    return out.sort_values("date")


def _all_a_pe() -> pd.DataFrame:
    import akshare as ak

    raw = ak.stock_a_ttm_lyr()
    out = raw.rename(
        columns={"date": "date", "middlePETTM": "pe_ttm_median", "averagePETTM": "pe_ttm_avg"}
    )
    out["date"] = pd.to_datetime(out["date"], errors="coerce")
    out = out[["date", "pe_ttm_median", "pe_ttm_avg"]].dropna(subset=["date"])
    return out.sort_values("date")


def _lg_congestion() -> pd.DataFrame:
    import akshare as ak

    raw = ak.stock_a_congestion_lg()
    out = raw.rename(columns={"date": "date", "congestion": "congestion"})
    out["date"] = pd.to_datetime(out["date"], errors="coerce")
    out = out[["date", "congestion"]].dropna(subset=["date"])
    return out.sort_values("date")


def refresh_all_a_valuation(store: Store) -> dict[str, object]:
    """抓取全A估值四件套与乐咕拥挤度。

    四个接口互相独立：任一失败只记入 failed，其余照常入库；全部失败时抛出，
    由编排层记 failed，避免「一次失败被当成成功」。
    """
    store.market.register_dataset(
        LG_VALUATION_DATASET,
        "全A估值（乐咕）",
        "input",
        provider="乐咕乐股",
        frequency="daily/monthly",
        notes="PB中位数月频；破净率/股息率/PE中位数日频；拥挤度为外部合成参考，不参与复刻",
    )
    specs = (
        ("pb", _all_a_pb, ["pb_median", "pb_ew"]),
        ("broken_net", _all_a_broken_net, ["broken_net_count", "stock_count", "broken_net_ratio"]),
        ("dividend", _all_a_dividend, ["dy"]),
        ("pe", _all_a_pe, ["pe_ttm_median", "pe_ttm_avg"]),
        ("congestion", _lg_congestion, ["congestion"]),
    )
    failed: dict[str, str] = {}
    counts: dict[str, int] = {}
    for name, fn, fields in specs:
        try:
            df = fn()
            if df.empty:
                raise RuntimeError("接口返回空")
            counts[name] = int(store.market.upsert_series(
                LG_VALUATION_DATASET, LG_VALUATION_REF, df, fields, name="全A", meta={"field_group": name}
            ))
        except Exception as exc:  # noqa: BLE001
            failed[name] = f"{type(exc).__name__} {str(exc)[:120]}"
    if len(failed) == len(specs):
        raise RuntimeError(f"[乐咕全A] 全部接口失败：{failed}")
    log(f"[乐咕全A] 入库 {counts}；失败 {list(failed) or '无'}")
    return {"counts": counts, "failed": failed}
