"""全市场个股行情快照 → 交易结构情绪与日频估值所需的横截面聚合。

数据源按可靠性排序，逐级降级（不因单一源限流导致整日缺数）：
1. 腾讯行情（`qt.gtimg.cn` 批量）：全市场 5000+ 只，一次 100 只，字段含
   涨跌幅/成交额/换手率/PE/PB/总市值/流通市值 → 宽度、集中度、PB/PE 中位数、
   破净率、全A 市值都能一次算全；
2. 东方财富全市场快照：字段最全但 push2 域名容易被限流，作为备源；
3. 乐咕市场活跃度：单请求、稳定，只能补宽度（涨跌家数），其余字段留空。

聚合口径（原文未给公式，这里固定并写进 SPEC）：
- breadth_pct：上涨家数 /（上涨 + 下跌），停牌与平盘不计入分母；
- concentration：成交额排名前 5% 的个股成交额合计 / 全市场成交额；
- pb_median / pe_ttm_median：仅取对应指标 > 0 的个股（剔除亏损与负净资产）；
- broken_net_ratio：0<PB<1 的个股数 / PB>0 的个股数；
- turnover_median：换手率中位数；
- total_mcap / float_mcap：全市场总市值 / 流通市值合计（亿元）。
"""
from __future__ import annotations

import time

import pandas as pd

from compass.logging import log
from compass.paths import UA
from compass.sources.http import parse_tencent_quotes, session, tls_verify
from compass.storage.repositories import Store

DATASET = "market_snapshot"
TOP_SHARE = 0.05
BATCH_SIZE = 100
BATCH_GAP = 0.08
MIN_COVERAGE = 0.80  # 腾讯覆盖率低于此值视为部分失败，转入备源补齐


def _market_code(code: str) -> str:
    if code.startswith("6"):
        return f"sh{code}"
    if code.startswith(("0", "3")):
        return f"sz{code}"
    if code.startswith(("4", "8", "9")):
        return f"bj{code}"
    return f"sz{code}"


def _column(frame: pd.DataFrame, *names: str) -> pd.Series:
    for name in names:
        if name in frame.columns:
            return frame[name]
    raise RuntimeError(f"[快照] 接口缺少列 {names}（实际 {list(frame.columns)[:20]}）")


def _optional_column(frame: pd.DataFrame, *names: str) -> pd.Series:
    """可选列：接口字段改名或缺失时返回全 NaN（只影响该派生指标，不整批失败）。"""
    for name in names:
        if name in frame.columns:
            return frame[name]
    log(f"[快照] 缺少可选列 {names}，对应指标记为空")
    return pd.Series([float("nan")] * len(frame), index=frame.index)


def _aggregate(change: pd.Series, amount: pd.Series, pb: pd.Series, pe: pd.Series,
               turnover: pd.Series, total_mv: pd.Series, float_mv: pd.Series) -> dict[str, float]:
    change = pd.to_numeric(change, errors="coerce")
    amount = pd.to_numeric(amount, errors="coerce")
    up = int((change > 0).sum())
    down = int((change < 0).sum())
    flat = int((change == 0).sum())
    valid_breadth = up + down
    if valid_breadth == 0:
        raise RuntimeError("[快照] 涨跌家数全为 0，接口可能未返回有效行情")

    positive_pb = pb[pb > 0]
    positive_pe = pe[pe > 0]
    broken = int(((pb > 0) & (pb < 1)).sum())

    amount_valid = amount.dropna()
    amount_valid = amount_valid[amount_valid > 0].sort_values(ascending=False)
    concentration = float("nan")
    if not amount_valid.empty:
        top_n = max(1, int(len(amount_valid) * TOP_SHARE))
        concentration = float(amount_valid.iloc[:top_n].sum() / amount_valid.sum())

    return {
        "up_count": float(up),
        "down_count": float(down),
        "flat_count": float(flat),
        "breadth_pct": up / valid_breadth,
        "amount_total": float(amount_valid.sum()) if not amount_valid.empty else float("nan"),
        "concentration": concentration,
        "pb_median": float(positive_pb.median()) if len(positive_pb) else float("nan"),
        "pe_ttm_median": float(positive_pe.median()) if len(positive_pe) else float("nan"),
        "broken_net_ratio": broken / len(positive_pb) if len(positive_pb) else float("nan"),
        "turnover_median": float(turnover.median()) if turnover.notna().any() else float("nan"),
        "total_mcap": float(total_mv.sum()) if total_mv.notna().any() else float("nan"),
        "float_mcap": float(float_mv.sum()) if float_mv.notna().any() else float("nan"),
    }


def aggregate_snapshot(raw: pd.DataFrame) -> dict[str, float]:
    """东方财富全市场快照 → 聚合指标。"""
    if raw is None or raw.empty:
        raise RuntimeError("[快照] 接口返回空")
    return _aggregate(
        _column(raw, "涨跌幅"),
        pd.to_numeric(_column(raw, "成交额"), errors="coerce") / 1e8,
        pd.to_numeric(_column(raw, "市净率"), errors="coerce"),
        pd.to_numeric(_optional_column(raw, "市盈率-动态", "市盈率"), errors="coerce"),
        pd.to_numeric(_column(raw, "换手率"), errors="coerce"),
        pd.to_numeric(_optional_column(raw, "总市值"), errors="coerce") / 1e8,
        pd.to_numeric(_optional_column(raw, "流通市值"), errors="coerce") / 1e8,
    )


def aggregate_universe(frame: pd.DataFrame) -> dict[str, float]:
    """腾讯批量行情（统一列名）→ 聚合指标。"""
    if frame is None or frame.empty:
        raise RuntimeError("[快照] 腾讯行情为空")
    return _aggregate(
        frame["change_pct"],
        frame["amount"],
        frame["pb"],
        frame["pe_ttm"],
        frame["turnover"],
        frame["total_mv"],
        frame["float_mv"],
    )


def fetch_tencent_universe(codes: list[str]) -> tuple[pd.DataFrame, dict[str, str]]:
    """腾讯批量行情：一次 100 只，复用连接，单批失败只记批次。"""
    if not codes:
        return pd.DataFrame(), {"codes": "全市场代码表为空"}
    rows: list[dict[str, object]] = []
    failed: dict[str, str] = {}
    sess = session()
    for start in range(0, len(codes), BATCH_SIZE):
        chunk = codes[start : start + BATCH_SIZE]
        keys = [_market_code(code) for code in chunk]
        url = "https://qt.gtimg.cn/q=" + ",".join(keys)
        last: Exception | None = None
        for attempt in range(3):
            try:
                resp = sess.get(url, headers={"User-Agent": UA}, timeout=20, verify=tls_verify(url))
                resp.encoding = "gbk"
                quotes = parse_tencent_quotes(resp.text)
                if not quotes:
                    raise RuntimeError("返回为空")
                for key, quote in quotes.items():
                    amount_wan = quote.get("amount_wan")
                    rows.append(
                        {
                            "code": quote.get("code", key),
                            "change_pct": quote.get("change_pct"),
                            "amount": None if amount_wan is None else float(amount_wan) / 1e4,
                            "turnover": quote.get("turnover_pct"),
                            "pe_ttm": quote.get("pe_ttm"),
                            "pb": quote.get("pb"),
                            "total_mv": quote.get("total_mv_yi"),
                            "float_mv": quote.get("float_mv_yi"),
                        }
                    )
                last = None
                break
            except Exception as exc:  # noqa: BLE001
                last = exc
                time.sleep(0.6 * (attempt + 1))
        if last is not None:
            failed[f"batch{start // BATCH_SIZE}"] = f"{type(last).__name__} {str(last)[:80]}"
        time.sleep(BATCH_GAP)
    return pd.DataFrame(rows), failed


def fetch_legu_breadth() -> dict[str, float]:
    """乐咕市场活跃度：只取涨跌家数与宽度（单请求、稳定）。"""
    import akshare as ak

    raw = ak.stock_market_activity_legu()
    if raw is None or raw.empty:
        raise RuntimeError("[乐咕] 活跃度返回空")
    values = dict(zip(raw["item"].astype(str), raw["value"].astype(str), strict=False))
    up = float(values.get("上涨", "nan"))
    down = float(values.get("下跌", "nan"))
    flat = float(values.get("平盘", "nan"))
    if not (up + down > 0):
        raise RuntimeError("[乐咕] 涨跌家数无效")
    return {
        "up_count": up,
        "down_count": down,
        "flat_count": flat,
        "breadth_pct": up / (up + down),
    }


def _write(store: Store, day: pd.Timestamp, metrics: dict[str, float], source: str) -> int:
    frame = pd.DataFrame({"date": [day], **{k: [v] for k, v in metrics.items()}})
    store.market.register_dataset(
        DATASET,
        "全市场个股快照聚合",
        "input",
        provider=source,
        frequency="daily",
        notes="宽度/集中度/PB与PE中位数/破净率/换手/全A市值；横截面不可回补，逐日积累",
    )
    return store.market.upsert_series(
        DATASET,
        "",
        frame,
        list(metrics),
        name="全市场快照",
        meta={"top_share": TOP_SHARE, "provider": source},
    )


def refresh(store: Store, *, today: pd.Timestamp | None = None) -> dict[str, object]:
    """抓取当日快照并落库；按 腾讯 → 东财 → 乐咕宽度 降级。"""
    import akshare as ak

    day = pd.Timestamp(today) if today is not None else pd.Timestamp.today().normalize()
    if day.weekday() >= 5:
        log(f"[快照] {day.date()} 是非交易日，跳过")
        return {"counts": {"rows": 0}, "failed": {}}

    codes = [str(item) for item in store.market.load_stock_industry().get("stock", [])]
    failures: dict[str, str] = {}

    # 1) 腾讯批量（主源）
    if codes:
        universe, batch_failed = fetch_tencent_universe(codes)
        failures.update(batch_failed)
        coverage = len(universe) / len(codes)
        if coverage >= MIN_COVERAGE:
            metrics = aggregate_universe(universe)
            count = _write(store, day, metrics, "腾讯行情")
            log(
                f"[快照] 腾讯 {day.date()}：覆盖 {coverage:.1%}，上涨 {int(metrics['up_count'])} / "
                f"下跌 {int(metrics['down_count'])}，PB中位数 {metrics['pb_median']:.2f}"
            )
            # 单批失败但整体覆盖达标：数据可用，记为成功，失败批次只做计数。
            return {
                "counts": {"rows": count, "coverage": round(coverage, 4), "batch_failures": len(failures)},
                "failed": {},
            }
        failures["tencent_coverage"] = f"覆盖率 {coverage:.1%} < {MIN_COVERAGE:.0%}"
    else:
        failures["codes"] = "stock_industry 为空，无法批量抓取"

    # 2) 东方财富全量（备源）
    try:
        metrics = aggregate_snapshot(ak.stock_zh_a_spot_em())
        count = _write(store, day, metrics, "东方财富")
        log(f"[快照] 东财备源 {day.date()} 入库成功")
        return {
            "counts": {"rows": count, "fallback": "eastmoney", "tencent_failures": len(failures)},
            "failed": {},
        }
    except Exception as exc:  # noqa: BLE001
        failures["eastmoney"] = f"{type(exc).__name__} {str(exc)[:100]}"

    # 3) 乐咕宽度（只补宽度，其他字段留空）
    try:
        metrics = fetch_legu_breadth()
        count = _write(store, day, metrics, "乐咕乐股")
        log(f"[快照] 乐咕仅宽度 {day.date()}：上涨 {int(metrics['up_count'])} / 下跌 {int(metrics['down_count'])}")
        return {
            "counts": {"rows": count, "fallback": "legulegu", "partial": True, "failures": len(failures)},
            "failed": {},
        }
    except Exception as exc:  # noqa: BLE001
        failures["legulegu"] = f"{type(exc).__name__} {str(exc)[:100]}"
        raise RuntimeError(f"[快照] 三个来源均失败：{failures}") from exc
