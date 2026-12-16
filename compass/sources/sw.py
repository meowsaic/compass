"""申万一级行业月度/日度估值。"""
from __future__ import annotations

import time

import pandas as pd

from compass.logging import log
from compass.storage.repositories import Store

SW_COLUMNS = ["date", "code", "name", "close", "pe", "pb", "dy"]
# 申万一级行业共 31 个；月报/日度补月报低于该下限说明接口分页或字段异常。
# 取 29 而不是 31：允许个别行业当月确无估值，但截断响应（历史实测只回 10~16 个）
# 必须被判为失败，不能把残缺月份当成“该月只有这些行业”写入。
MIN_INDUSTRIES = 29
# 申万行业分类历史上有过调整：2014-03 起由 16 个一级行业扩为 28 个左右，
# 2021-12 起为 31 个。早期月份按当时的真实行业数校验，否则合法历史会被判残缺。
MONTHLY_START = "2006-10-01"
AKSHARE_ATTEMPTS = 2
AKSHARE_PAUSE = 0.8


def _min_industries(day: str | pd.Timestamp) -> int:
    ts = pd.Timestamp(day)
    if ts < pd.Timestamp("2014-03-01"):
        return 15
    if ts < pd.Timestamp("2021-12-01"):
        return 27
    return MIN_INDUSTRIES


def _retry_call(fn, *, attempts: int = AKSHARE_ATTEMPTS, pause: float = AKSHARE_PAUSE):
    """akshare 偶发超时/连接重置：只在网络类异常时短退避重试。

    KeyError/TypeError/ValueError 属于解析或“该期无数据”的信号，重试不会变好。
    """
    last: Exception | None = None
    for i in range(attempts):
        try:
            return fn()
        except (KeyError, TypeError, ValueError):
            raise
        except Exception as exc:  # noqa: BLE001
            last = exc
            if i < attempts - 1:
                time.sleep(pause * (i + 1))
    assert last is not None
    raise last


def _normalize(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy().rename(
        columns={
            "指数代码": "code",
            "指数名称": "name",
            "市盈率": "pe",
            "市净率": "pb",
            "股息率": "dy",
            "收盘指数": "close",
            "发布日期": "date",
        }
    )
    out["date"] = pd.to_datetime(out["date"], errors="coerce")
    out["code"] = out["code"].astype(str)
    return out[SW_COLUMNS]


def fetch_daily(start: str, end: str) -> pd.DataFrame:
    import akshare as ak

    df = ak.index_analysis_daily_sw(symbol="一级行业", start_date=start, end_date=end)
    if df is None or df.empty:
        raise RuntimeError(f"[申万日度] {start}~{end} 返回空")
    return _normalize(df)


def _month_from_daily(ds: str) -> pd.DataFrame:
    """用月内最后有效日度值构造该月快照。

    上游月报在个别月份会返回完整行业列表但整列 ``dy`` 为空（2013-06、2015-05、
    2019-01 等），而官方日度接口同日有值；逐字段取月内最后一个有效值，
    避免交易日月末当天某字段为空时把整月该字段留空。
    """
    month_start = pd.Timestamp(ds).to_period("M").start_time
    month_end = pd.Timestamp(ds) + pd.offsets.MonthEnd(0)
    start = (month_start - pd.Timedelta(days=10)).strftime("%Y%m%d")
    end = (month_end + pd.Timedelta(days=7)).strftime("%Y%m%d")
    daily = fetch_daily(start, end)
    daily = daily[(daily["date"] >= month_start) & (daily["date"] <= pd.Timestamp(ds))]
    if daily.empty:
        raise RuntimeError(f"[申万日度补月报] {ds} 日度接口返回空")
    snapshot = daily.sort_values(["code", "date"]).groupby("code", as_index=False).tail(1).copy()
    snapshot["date"] = ds
    # tail(1) 只保证该行业最后一行存在，不保证每个字段都非空；逐字段回看月内最后有效值。
    ordered = daily.sort_values(["code", "date"])
    for field in ("close", "pe", "pb", "dy"):
        if field not in snapshot.columns:
            continue
        last_valid = (
            ordered.dropna(subset=[field])
            .groupby("code", as_index=False)
            .tail(1)
            .set_index("code")[field]
        )
        missing_codes = snapshot["code"][snapshot[field].isna()]
        if not missing_codes.empty:
            snapshot.loc[snapshot["code"].isin(missing_codes), field] = (
                snapshot.loc[snapshot["code"].isin(missing_codes), "code"].map(last_valid)
            )
    if snapshot["code"].nunique() < _min_industries(ds):
        raise RuntimeError(f"[申万日度补月报] {ds} 仅 {snapshot['code'].nunique()} 个行业")
    return snapshot[SW_COLUMNS]


def _fill_missing_from_daily(frame: pd.DataFrame, ds: str) -> pd.DataFrame:
    """月报部分字段整列为空时，用官方日度月内最后有效值补齐缺失单元格。"""
    missing_fields = [f for f in ("close", "pe", "pb", "dy") if f not in frame.columns or frame[f].isna().any()]
    if not missing_fields:
        return frame
    daily = _month_from_daily(ds)
    out = frame.copy()
    out["code"] = out["code"].astype(str)
    daily = daily.copy()
    daily["code"] = daily["code"].astype(str)
    merge_fields = [f for f in missing_fields if f in daily.columns]
    fill = daily[["code", *merge_fields]].rename(columns={f: f"__daily_{f}" for f in merge_fields})
    out = out.merge(fill, on="code", how="left")
    for field in merge_fields:
        fallback = out[f"__daily_{field}"]
        if field in out.columns:
            out[field] = out[field].where(out[field].notna(), fallback)
        else:
            out[field] = fallback
    return out.drop(columns=[c for c in out.columns if c.startswith("__daily_")])[SW_COLUMNS]


def refresh_monthly(store: Store, *, force: bool = False, months: int = 6) -> int:
    """增量刷新最近 N 个月；月报失败时用日度月末值，仍失败则整源报错。"""
    import akshare as ak

    latest = store.market.latest_date("sw_monthly")
    dates_df = _retry_call(lambda: ak.index_analysis_week_month_sw(symbol="month"))
    all_dates = pd.to_datetime(dates_df["date"]).sort_values()
    if all_dates.empty:
        raise RuntimeError("[申万月度] 报告期日历为空，无法判断需要补哪些月份")
    calendar = [d.normalize() for d in all_dates if d >= pd.Timestamp(MONTHLY_START)]
    # 官方日历偶发同一月份出现多个日期（含月初的错误日期），按月份取最接近月末的
    # 那个，避免同一个月写入两份行情导致面板 pivot 时被平均。
    by_month: dict[pd.Period, pd.Timestamp] = {}
    for d in calendar:
        period = d.to_period("M")
        if period not in by_month or d > by_month[period]:
            by_month[period] = d
    if force:
        use_dates = sorted(by_month.values())[-max(months, 12):]
    else:
        existing_months = {
            pd.Timestamp(x).to_period("M") for x in store.market.available_dates("sw_monthly")
        }
        # 库内缺失的历史月份（首次建库或早期缺口）必须补抓，否则长周期回测
        # 面板起点晚于 2006-12，validation 会直接失败；同时刷新最近 N 个月。
        # 日历本身缺月份时（如 2018-12）用月末日期走日度月末值兜底。
        expected = pd.period_range(
            pd.Period(MONTHLY_START[:7], freq="M"), max(by_month), freq="M"
        )
        missing = [
            by_month.get(period, period.end_time.normalize())
            for period in expected
            if period not in existing_months
        ]
        if latest:
            cutoff = (pd.Timestamp(latest) - pd.offsets.MonthBegin(months)).to_period("M")
            recent = [d for period, d in by_month.items() if period >= cutoff]
        else:
            recent = list(by_month.values())
        use_dates = sorted({d for d in missing + recent})
    total = 0
    failed: list[str] = []
    for d in use_dates:
        ds = d.strftime("%Y-%m-%d")
        min_count = _min_industries(ds)
        try:
            df = ak.index_analysis_monthly_sw(symbol="一级行业", date=d.strftime("%Y%m%d"))
            if df is None or df.empty:
                raise RuntimeError("月报接口返回空")
            # 月报接口自带「发布日期」列，会被 _normalize 重命名为 date；
            # 先去掉再写入报告期，避免出现重名列导致 to_datetime 报错。
            base = df.drop(columns=[c for c in ("发布日期", "date") if c in df.columns])
            frame = _normalize(base.assign(date=ds))
            if frame["code"].nunique() < min_count:
                raise RuntimeError(f"仅 {frame['code'].nunique()} 个行业")
            frame = _fill_missing_from_daily(frame, ds)
        except Exception as exc:  # noqa: BLE001
            try:
                frame = _month_from_daily(ds)
                log(f"[申万] {ds} 月报不可用，用日度月末值补齐")
            except Exception as daily_exc:  # noqa: BLE001
                log(f"[申万] {ds} 失败：{type(exc).__name__} / {type(daily_exc).__name__}")
                failed.append(ds)
                continue
        for code, sub in frame.groupby("code"):
            total += store.market.upsert_series(
                "sw_monthly", str(code), sub, ["close", "pe", "pb", "dy"], name=str(sub["name"].iloc[-1])
            )
        time.sleep(0.05)
    if total:
        store.market.register_dataset("sw_monthly", "申万一级行业月度估值", "input", provider="申万宏源", frequency="monthly")
    if failed:
        # 逐月 continue 不能变成“整源成功”：否则刷新报告或许可链只看 total>0。
        raise RuntimeError(
            f"[申万月度] {len(failed)}/{len(use_dates)} 个月无可用数据（月报与日度补月报均失败）："
            f"{', '.join(failed[:6])}{' 等' if len(failed) > 6 else ''}；已写入 {total} 行"
        )
    if use_dates and total == 0:
        raise RuntimeError(f"[申万月度] {len(use_dates)} 个待补月份均未返回可用数据")
    return total


def refresh_weekly(store: Store, *, start: str = "2006-10-01", force: bool = False) -> int:
    """申万一级行业周报：周频收盘与估值，用于周频净值曲线。

    日期序列由官方接口给出；节假日周可能没有报告，直接跳过。增量运行时
    逐周比对本地已有日期，失败周不会因为后续周成功而永久缺失。
    """
    import akshare as ak

    dates_df = _retry_call(lambda: ak.index_analysis_week_month_sw(symbol="week"))
    all_dates = pd.to_datetime(dates_df["date"]).sort_values()
    existing = store.market.load_wide("sw_weekly", "close")
    # 早期年份（申万旧分类）本来就只有 16 个行业有估值，这是历史真值而非缺失，
    # 所以仍按“该周已有任意数据”判断，不能要求行业数达到当前口径。
    have = set(pd.DatetimeIndex(existing.index)) if not existing.empty else set()
    use_dates = [
        d for d in all_dates
        if d >= pd.Timestamp(start) and (force or d not in have)
    ]
    total = 0
    written = 0
    absent_weeks = 0
    request_errors: list[str] = []
    parse_regressions: list[str] = []
    for i, d in enumerate(use_dates, 1):
        frame = None
        payload_seen = False
        week_absent = False
        probe_errors = 0
        # 日历接口给出的“周日期”与数据接口的发布日期偶尔差一天（如 2009-11-05
        # 实际发布在 11-06），且部分早期周只返回十几个行业。先在邻近日期里找一份
        # 完整数据，找不到就跳过——不要把数据源缺字段当成程序异常反复报错。
        for offset in (0, 1, -1, 2, -2):
            probe = d + pd.Timedelta(days=offset)
            try:
                candidate = _retry_call(
                    lambda p=probe: ak.index_analysis_weekly_sw(
                        symbol="一级行业", date=p.strftime("%Y%m%d")
                    )
                )
            except KeyError:
                # akshare 对无报告的周（如 2009-12-31 年末周）返回缺“发布日期”的表并抛
                # KeyError，这是“该周无报告”，不是网络错误，不能算请求失败。
                week_absent = True
                continue
            except Exception:  # noqa: BLE001
                probe_errors += 1
                continue
            if candidate is None or candidate.empty:
                continue
            payload_seen = True
            if "发布日期" not in candidate.columns:
                continue
            normalized = _normalize(candidate)
            if normalized["code"].nunique() < 5:
                continue
            frame = normalized
            break
        if frame is None:
            if payload_seen:
                # 有返回但年份/字段结构不可用：这是解析回归，不是“节假日无报告”。
                parse_regressions.append(str(d.date()))
            elif probe_errors:
                request_errors.append(str(d.date()))
            elif week_absent:
                absent_weeks += 1
            log(f"[申万周度] {d.date()} 附近无完整数据，跳过")
            time.sleep(0.02)
            continue
        try:
            # 统一归到日历周日期，避免同一周因为发布日期差一天被反复当成缺失。
            frame["date"] = pd.Timestamp(d)
            for code, sub in frame.groupby("code"):
                total += store.market.upsert_series(
                    "sw_weekly", str(code), sub, ["close", "pe", "pb", "dy"], name=str(sub["name"].iloc[-1])
                )
            written += 1
        except Exception as exc:  # noqa: BLE001
            request_errors.append(str(d.date()))
            log(f"[申万周度] {d.date()} 写入失败：{type(exc).__name__} {str(exc)[:80]}")
        if i % 50 == 0:
            log(f"[申万周度] 进度 {i}/{len(use_dates)}")
        time.sleep(0.02)
    if total:
        store.market.register_dataset(
            "sw_weekly", "申万一级行业周度估值", "input", provider="申万宏源", frequency="weekly"
        )
    if request_errors or parse_regressions:
        # 逐周 continue 不能变成“整源成功”：失败周数必须让质量清单立即看到。
        raise RuntimeError(
            f"[申万周度] 请求失败 {len(request_errors)} 周、解析异常 {len(parse_regressions)} 周，"
            f"已写入 {written}/{len(use_dates)} 周"
        )
    if use_dates and total == 0 and absent_weeks < len(use_dates):
        raise RuntimeError(f"[申万周度] {len(use_dates)} 个待补周均未返回可用数据")
    if total:
        log(f"[申万周度] 新增 {total} 行，{written} 个周报，最新 {all_dates.max().date()}")
    return total


def refresh_daily(store: Store, *, days: int = 25) -> int:
    today = pd.Timestamp.today()
    start = (today - pd.Timedelta(days=days)).strftime("%Y%m%d")
    end = today.strftime("%Y%m%d")
    df = fetch_daily(start, end)
    store.market.register_dataset("sw_daily", "申万一级行业日度估值", "input", provider="申万宏源", frequency="daily")
    total = 0
    for code, sub in df.groupby("code"):
        total += store.market.upsert_series(
            "sw_daily", str(code), sub, ["close", "pe", "pb", "dy"], name=str(sub["name"].iloc[-1])
        )
    log(f"[申万日度] {df['date'].max().date()}，{len(df)} 行")
    return total
