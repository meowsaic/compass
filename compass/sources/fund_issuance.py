"""新成立基金月度发行份额：交易结构情绪维度的「量」端。

研报用基金发行量刻画增量资金的亢奋程度。数据源 `fund_new_found_em` 只保留
近三年成立记录（接口特性），因此该序列的历史长度显著短于其他输入，SPEC 里
显式标注起点，不用其他口径补齐。

口径：按「成立日期」归属月份，汇总募集份额（亿份）；同时给出权益类
（股票型 + 混合型）子口径。保留已清盘基金不影响历史月度汇总。
"""
from __future__ import annotations

import pickle
import re
from pathlib import Path

import pandas as pd

from compass.logging import log
from compass.paths import DATA
from compass.sources.http import http_get, page_headers, parallel_map
from compass.storage.repositories import Store

DATASET = "fund_issuance"
DAILY_DATASET = "fund_issuance_daily"
F10_URL = "https://fundf10.eastmoney.com/jbgk_{code}.html"
F10_CACHE = DATA / "cache" / "fund_f10_equity.pkl"


def _equity_mask(types: pd.Series) -> pd.Series:
    text = types.fillna("").astype(str)
    return text.str.contains("股票", na=False) | text.str.contains("混合", na=False)


def _resolve_today(today: object = None) -> pd.Timestamp:
    ts = pd.Timestamp.now() if today is None else pd.Timestamp(today)
    return ts.normalize()


def _release_on_or_before(release: pd.Timestamp, today: pd.Timestamp) -> pd.Timestamp:
    """可用日不得晚于今天（否则 age_days 为负会掩盖陈旧输入）。"""
    return min(pd.Timestamp(release).normalize(), today)


def _cleanup_incomplete_months(store: Store, dataset: str, current: pd.Timestamp) -> int:
    """清理当前未完成月及未来月份标签（period >= current_period）。"""
    current_period = current.to_period("M")
    stale: list[str] = []
    for day in store.market.available_dates(dataset):
        parsed = pd.to_datetime(day, errors="coerce")
        if pd.isna(parsed):
            continue
        if pd.Timestamp(parsed).to_period("M") >= current_period:
            stale.append(str(day))
    if not stale:
        return 0
    removed = store.market.delete_periods(dataset, stale)
    log(f"[基金发行] 清理 {dataset} 未完成月/未来月旧标签 {len(stale)} 个（{removed} 行）")
    return removed


def _cleanup_daily_future(store: Store, dataset: str, current: pd.Timestamp) -> int:
    """清理成立日明细中当天及未来行（成立次日才可用，避免 release_date 不晚于 date）。"""
    stale = [
        str(day)
        for day in store.market.available_dates(dataset)
        if pd.notna(pd.to_datetime(day, errors="coerce"))
        and pd.Timestamp(pd.to_datetime(day)).normalize() >= current
    ]
    if not stale:
        return 0
    removed = store.market.delete_periods(dataset, stale)
    log(f"[基金发行] 清理 {dataset} 当天/未来成立日行 {len(stale)} 个日期（{removed} 行）")
    return removed


def _cleanup_local_stale(store: Store, current: pd.Timestamp) -> None:
    """抓取前/失败时也必须清理本地未完成月、未来月与日度未来行。"""
    _cleanup_incomplete_months(store, DATASET, current)
    _cleanup_daily_future(store, DAILY_DATASET, current)


def parse_fund_issuance(
    raw: pd.DataFrame, *, today: object = None
) -> pd.DataFrame:
    """按成立日期汇总月度发行份额。

    完整月使用月末标签；当前尚未结束的月份显式标 ``is_partial=True``，且
    **不** 打月末标签（``date`` 取该月内最后一个实际成立日），由刷新层排除在
    正式序列之外。``release_date`` 取该月数据全部可得后的日期（完整月为月末
    次日），并保证不晚于今天。
    """
    current = _resolve_today(today)
    if raw is None or raw.empty:
        raise RuntimeError("[基金发行] 接口返回空")
    out = raw.rename(
        columns={"成立日期": "date", "募集份额": "shares", "基金类型": "fund_type"}
    ).copy()
    out["date"] = pd.to_datetime(out["date"], errors="coerce")
    out["shares"] = pd.to_numeric(out["shares"], errors="coerce")
    out = out.dropna(subset=["date", "shares"])
    # 成立次日可用：今天及未来成立记录不能当天入库（否则 release_date 只能等于 date）。
    future = out["date"] >= current
    if future.any():
        log(f"[基金发行] 忽略今天及未来成立日期 {int(future.sum())} 条（今天 {current.date()}）")
        out = out[~future]
    if out.empty:
        raise RuntimeError("[基金发行] 无有效成立记录")
    out["is_equity"] = _equity_mask(out["fund_type"])
    out["month"] = out["date"].dt.to_period("M")
    current_period = current.to_period("M")
    grouped = out.groupby("month").apply(
        lambda g: pd.Series(
            {
                "shares_all": float(g["shares"].sum()),
                "shares_equity": float(g.loc[g["is_equity"], "shares"].sum()),
                "count_equity": int(g["is_equity"].sum()),
                "last_actual_date": g["date"].max(),
            }
        ),
        include_groups=False,
    )
    grouped = grouped.reset_index()
    grouped["is_partial"] = grouped["month"] >= current_period
    # 完整月才生成月末标签；未完成月用最后一个实际成立日，避免把部分月当完整月。
    month_end = grouped["month"].dt.to_timestamp("M")
    grouped["date"] = month_end.where(~grouped["is_partial"], grouped["last_actual_date"])
    # 成立即发行完成；完整月汇总到月末次日才全部可得，未完成月按今天可得。
    grouped["release_date"] = (month_end + pd.Timedelta(days=1)).where(
        ~grouped["is_partial"], current
    )
    grouped["release_date"] = grouped["release_date"].map(
        lambda ts: _release_on_or_before(ts, current)
    )
    grouped = grouped.rename(columns={"month": "month_period"})
    return grouped[
        ["date", "shares_all", "shares_equity", "count_equity", "release_date", "is_partial"]
    ].sort_values("date")


def parse_fund_issuance_daily(
    raw: pd.DataFrame, *, today: object = None
) -> pd.DataFrame:
    """近三年接口的成立日明细（按简称去重 A/C 份额后的基金口径）。

    只用于增量续写 `fund_issuance_daily`（已有 F10 全历史时只追加最新日期之后）。
    """
    current = _resolve_today(today)
    if raw is None or raw.empty:
        return pd.DataFrame(columns=["date", "shares_equity", "count_equity", "release_date"])
    out = raw.rename(
        columns={"成立日期": "date", "募集份额": "shares", "基金简称": "name", "基金类型": "fund_type"}
    ).copy()
    out["date"] = pd.to_datetime(out["date"], errors="coerce")
    out["shares"] = pd.to_numeric(out["shares"], errors="coerce")
    out = out.dropna(subset=["date", "shares"])
    out = out[out["date"] < current]
    out = out[_equity_mask(out["fund_type"])]
    if out.empty:
        return pd.DataFrame(columns=["date", "shares_equity", "count_equity", "release_date"])
    out["base"] = out["name"].map(_base_fund_name) if "name" in out.columns else out.index.astype(str)
    out = out.sort_values(["date", "base"]).drop_duplicates(["base", "date"], keep="first")
    grouped = out.groupby("date").agg(shares_equity=("shares", "sum"), count_equity=("shares", "size"))
    grouped = grouped.reset_index().sort_values("date")
    grouped["release_date"] = grouped["date"].map(
        lambda ts: _release_on_or_before(ts + pd.Timedelta(days=1), current)
    )
    return grouped


def _append_daily_recent(store: Store, raw: pd.DataFrame) -> int:
    """F10 全历史已在库时，用近三年接口续写最新日期之后的成立日明细。"""
    existing = store.market.load_frame(DAILY_DATASET, "")
    if existing is None or existing.empty:
        return 0
    latest = pd.Timestamp(existing.index.max())
    daily = parse_fund_issuance_daily(raw)
    daily = daily[daily["date"] > latest]
    if daily.empty:
        return 0
    return store.market.upsert_series(
        DAILY_DATASET, "", daily, ["shares_equity", "count_equity"], name="新发基金（成立日）"
    )


def refresh(store: Store) -> int:
    current = _resolve_today()
    try:
        # 本地清理在 try 内、akshare import 之前：清理异常也被统一包装，且第三方不可用时仍先清理。
        _cleanup_local_stale(store, current)
        import akshare as ak

        raw = ak.fund_new_found_em()
        out = parse_fund_issuance(raw, today=current)
        partial = out[out["is_partial"]]
        complete = out[~out["is_partial"]]
        if not partial.empty:
            log(
                "[基金发行] 未完成月已标记 is_partial 并排除在正式序列外："
                + "、".join(str(ts.date()) for ts in partial["date"])
            )
        store.market.register_dataset(
            DATASET,
            "新成立基金发行份额",
            "input",
            provider="东方财富",
            frequency="monthly",
            notes="按成立日期汇总募集份额（亿份）；仅完整月入库（月末标签），未完成月不进入正式序列；接口仅保留近三年，历史起点以实际为准",
        )
        count = store.market.upsert_series(
            DATASET,
            "",
            complete,
            ["shares_all", "shares_equity", "count_equity"],
            name="新发基金",
            meta={"coverage": "近三年", "source_limit": True, "complete_months_only": True},
        )
        if complete.empty:
            log("[基金发行] 当前没有完整月份可入库")
        else:
            log(f"[基金发行] 入库 {count} 行，最新完整月 {complete['date'].max().date()}")
        appended = _append_daily_recent(store, raw)
        if appended:
            log(f"[基金发行] 成立日明细续写 {appended} 行")
        return count
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"[基金发行] 抓取失败：{type(exc).__name__} {str(exc)[:120]}") from exc


# ---------------------------------------------------------------------------
# 全历史回补：东方财富 F10 基本概况逐个基金取「成立日期 / 成立规模」
# ---------------------------------------------------------------------------
#
# `fund_new_found_em` 只保留近三年，且是份额类别口径（A/C 各自一行）；
# F10 基本概况页给出基金层面的「成立日期/规模」：同一基金的 A/C、前端/后端
# 多代码返回同一成立规模，按「基金全称 + 成立日期」去重后才是基金口径。
# 逐只抓取约 1.3 万只权益类基金代码，带断点续跑；只在显式调用时执行，
# 不进入日常增量刷新（日常仍走 fund_issuance 月度接口）。


def _base_fund_name(text: str) -> str:
    """把 A/C/E/T/后端等份额类别后缀归一，用于减少重复请求。

    仅在末尾字母前不是英文字母时剥离（避免把 ETF/LOF/QDII 末尾字母误删）。
    """
    name = str(text)
    name = re.sub(
        r"[（(](前端|后端|主代码|A|B|C|D|E|F|H|I|O|R|T|Y|人民币|美元)[)）]$", "", name
    )
    name = re.sub(r"(?<![A-Za-z])[A-Z]$", "", name)
    return name.strip()


def parse_f10_basic(html: str) -> dict[str, object] | None:
    """解析天天基金 F10 基本概况页的基金全称、成立日期与成立规模（亿份）。"""
    if not html:
        return None
    plain = re.sub(r"<[^>]+>", " ", html)
    plain = re.sub(r"\s+", " ", plain)
    name_match = re.search(r"基金全称\s*(.*?)\s*基金简称", plain)
    date_match = re.search(
        r"成立日期/规模\s*(\d{4})年(\d{1,2})月(\d{1,2})日\s*/\s*([\d,\.]+)\s*亿份",
        plain,
    )
    if date_match is None:
        return None
    year, month, day, shares = date_match.groups()
    return {
        "full_name": name_match.group(1).strip() if name_match else None,
        "date": pd.Timestamp(int(year), int(month), int(day)),
        "shares": float(shares.replace(",", "")),
    }


def _fetch_f10_one(code: str) -> dict[str, object]:
    url = F10_URL.format(code=code)
    resp = http_get(url, headers=page_headers(), timeout=20, retries=2)
    parsed = parse_f10_basic(resp.text)
    if parsed is None:
        raise RuntimeError("页面缺少成立日期/规模")
    parsed["code"] = code
    return parsed


def equity_fund_universe() -> list[str]:
    """返回权益类（股票型 + 混合型）基金的待抓取代表代码（按简称去重）。"""
    import akshare as ak

    names = ak.fund_name_em()
    if names is None or names.empty:
        raise RuntimeError("[基金历史] fund_name_em 返回空")
    names = names.copy()
    names["code"] = names["基金代码"].astype(str).str.zfill(6)
    names["is_equity"] = _equity_mask(names["基金类型"])
    names["base"] = names["基金简称"].map(_base_fund_name)
    equities = names[names["is_equity"]].sort_values("code")
    return list(equities.drop_duplicates("base")["code"])


def _load_f10_cache(path: Path) -> dict[str, dict[str, object] | None]:
    if not path.exists():
        return {}
    try:
        with path.open("rb") as handle:
            data = pickle.load(handle)
        return data if isinstance(data, dict) else {}
    except Exception:  # noqa: BLE001
        log(f"[基金历史] 断点缓存损坏，忽略重跑：{path.name}")
        return {}


def _save_f10_cache(path: Path, cache: dict[str, dict[str, object] | None]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as handle:
        pickle.dump(cache, handle)
    temp.replace(path)


def scrape_f10_equity(
    *,
    cache_path: Path | str | None = None,
    workers: int = 6,
    rate: float = 10.0,
    limit: int | None = None,
    max_passes: int = 3,
) -> pd.DataFrame:
    """逐只抓取权益基金 F10 成立日期/规模，返回去重后的基金级记录。"""
    path = Path(cache_path) if cache_path else F10_CACHE
    cache = _load_f10_cache(path)
    codes = equity_fund_universe()
    if limit:
        codes = codes[:limit]
    pending = [code for code in codes if code not in cache]
    log(f"[基金历史] 权益基金代码 {len(codes)} 个，待抓 {len(pending)}，缓存 {len(cache)}")
    for pass_no in range(max_passes):
        if not pending:
            break
        pass_rate = max(2.0, rate * (0.5**pass_no))
        pass_workers = max(1, workers - pass_no)
        errors: dict[str, str] = {}
        for offset in range(0, len(pending), 500):
            batch = pending[offset : offset + 500]
            results, batch_errors = parallel_map(
                batch, _fetch_f10_one, workers=pass_workers, rate=pass_rate
            )
            errors.update(batch_errors)
            for item in results:
                cache[str(item["code"])] = item
            # 网络/解析失败的暂时不写缓存，进入下一轮重试
            for code in batch:
                if code in errors:
                    cache.pop(code, None)
            _save_f10_cache(path, cache)
            log(f"[基金历史] 第 {pass_no + 1} 轮进度 {min(offset + 500, len(pending))}/{len(pending)}，"
                f"累计成功 {len(cache)}，本轮失败 {len(errors)}")
        pending = [code for code in codes if code not in cache]
        if pending:
            log(f"[基金历史] 第 {pass_no + 1} 轮结束，剩余 {len(pending)} 个重试")
    if not cache:
        raise RuntimeError("[基金历史] 未取得任何基金成立记录")
    records = [item for code, item in cache.items() if item and item.get("date") is not None]
    frame = pd.DataFrame(records)
    frame["date"] = pd.to_datetime(frame["date"])
    frame["shares"] = pd.to_numeric(frame["shares"], errors="coerce")
    frame = frame.dropna(subset=["date", "shares"])
    frame = frame[frame["shares"] > 0]
    # 同一基金 A/C、前后端多代码共享同一全称与成立规模：按全称去重，避免重复计发行量
    frame["full_name"] = frame["full_name"].fillna(frame["code"])
    frame = frame.sort_values(["date", "code"]).drop_duplicates("full_name", keep="first")
    log(f"[基金历史] 去重后基金 {len(frame)} 只，成立日期 {frame['date'].min().date()} ~ {frame['date'].max().date()}")
    return frame.reset_index(drop=True)


def aggregate_daily_issuance(frame: pd.DataFrame, *, today: object = None) -> pd.DataFrame:
    """基金级成立记录 → 按成立日的权益类发行份额（亿份）与只数。"""
    current = _resolve_today(today)
    work = frame.copy()
    work["date"] = pd.to_datetime(work["date"])
    work["shares"] = pd.to_numeric(work["shares"], errors="coerce")
    work = work.dropna(subset=["date", "shares"])
    work = work[work["date"] < current]
    grouped = work.groupby("date").agg(
        shares_equity=("shares", "sum"), count_equity=("shares", "size")
    )
    grouped = grouped.reset_index().sort_values("date")
    grouped["release_date"] = grouped["date"].map(
        lambda ts: _release_on_or_before(ts + pd.Timedelta(days=1), current)
    )
    return grouped


def backfill_daily_history(
    store: Store,
    *,
    cache_path: Path | str | None = None,
    workers: int = 6,
    rate: float = 10.0,
    limit: int | None = None,
) -> dict[str, object]:
    """抓取并写入 `fund_issuance_daily`（成立日口径，含 release_date）。"""
    current = _resolve_today()
    # 旧库可能残留当天/未来成立日行；在抓取前清理，即使 akshare 不可用也能完成。
    _cleanup_daily_future(store, DAILY_DATASET, current)
    funds = scrape_f10_equity(cache_path=cache_path, workers=workers, rate=rate, limit=limit)
    daily = aggregate_daily_issuance(funds)
    if daily.empty:
        raise RuntimeError("[基金历史] 聚合后为空")
    store.market.register_dataset(
        DAILY_DATASET,
        "新成立基金发行份额（成立日）",
        "input",
        provider="东方财富 F10 基本概况（逐只）",
        frequency="daily",
        notes=(
            "权益类（股票型+混合型）基金按成立日汇总成立规模（亿份）；"
            "同一基金 A/C 多份额按全称去重为基金口径；成立次日可用"
        ),
    )
    count = store.market.upsert_series(
        DAILY_DATASET,
        "",
        daily,
        ["shares_equity", "count_equity"],
        name="新发基金（成立日）",
        meta={"coverage": "全历史（逐只 F10）", "dedupe": "full_name"},
    )
    log(
        f"[基金历史] 入库 {count} 行，"
        f"{daily['date'].min().date()} ~ {daily['date'].max().date()}"
    )
    return {
        "funds": int(len(funds)),
        "rows": int(count),
        "first": str(daily["date"].min().date()),
        "last": str(daily["date"].max().date()),
    }
