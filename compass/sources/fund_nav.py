"""基金净资产规模历史：一次请求覆盖成立以来全部报告期。

行业配置要用“行业金额 ÷ 基金净资产”做资产加权，而仓位页（zcpz）只保留最近
20 个季度：2014 起的长历史拿不到净资产，就只能退化成等权，跨期口径会前后不一致。
规模变动接口（FundArchivesDatas type=gmbd）一次返回成立以来每个报告期的期末净资产，
每只基金一条请求即覆盖全部历史——这是长历史回溯能够负担的成本前提。
"""
from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

import pandas as pd
import requests

from compass.domain.types import ConfigView
from compass.logging import log
from compass.sources.http import log_tls_failure, page_headers, tls_verify
from compass.sources.http import session as _session
from compass.sources.http import throttle as _throttle
from compass.storage.repositories import Store

SCALE_URL = "https://fundf10.eastmoney.com/FundArchivesDatas.aspx"
DATASET = "fund_nav"
FIELDS = ["nav_yi"]
DEFAULT_RATE = 2.5
QUARTER_ENDS = {"03-31", "06-30", "09-30", "12-31"}
_TR = re.compile(r"<tr[^>]*>(.*?)</tr>", re.S)
_TD = re.compile(r"<td[^>]*>(.*?)</td>", re.S)
_TAG = re.compile(r"<[^>]+>")
_DATE = re.compile(r"(\d{4}-\d{2}-\d{2})")


def _cfg(config: ConfigView) -> dict[str, Any]:
    return ((config.flows.get("fund_industry")) or {})


def parse_scale(text: str) -> pd.DataFrame:
    """从规模变动表格解析“报告期 -> 期末净资产（亿元）”。

    只保留标准季末：成立日等临时行（如 2001-12-18）不是报告期，混进来会让
    半年报对齐错位，也会把成立初期的规模当成某个季度的净资产。
    """
    rows: list[dict[str, Any]] = []
    for tr in _TR.findall(text or ""):
        cells = [_TAG.sub("", c).strip() for c in _TD.findall(tr)]
        if len(cells) < 5:
            continue
        match = _DATE.search(cells[0])
        if not match or match.group(1)[5:] not in QUARTER_ENDS:
            continue
        try:
            nav = float(cells[4].replace(",", "").strip())
        except ValueError:
            continue
        if nav <= 0:
            continue
        rows.append({"date": pd.Timestamp(match.group(1)), "nav_yi": nav})
    if not rows:
        return pd.DataFrame(columns=["date", "nav_yi"])
    frame = pd.DataFrame(rows).drop_duplicates("date").sort_values("date")
    return frame.reset_index(drop=True)


def fetch_scale(code: str, rate: float = DEFAULT_RATE) -> pd.DataFrame:
    _throttle(rate)
    try:
        response = _session().get(
            SCALE_URL,
            params={"type": "gmbd", "code": code, "rt": "0.1"},
            headers=page_headers(ajax=True),
            timeout=20,
            verify=tls_verify(SCALE_URL),
        )
    except requests.RequestException as exc:
        if isinstance(exc, requests.exceptions.SSLError):
            log_tls_failure(SCALE_URL, exc)
        raise
    if response.status_code != 200:
        raise RuntimeError(f"HTTP {response.status_code}")
    response.encoding = response.apparent_encoding or "utf-8"
    return parse_scale(response.text)


def latest_quarter(today: pd.Timestamp | None = None) -> str:
    """最近一个已经披露完的季末日期；未披露的季度不能当“缺失”去反复重抓。"""
    today = pd.Timestamp.today() if today is None else today
    year, month = int(today.year), int(today.month)
    ends = [("12-31", 12), ("09-30", 9), ("06-30", 6), ("03-31", 3)]
    for day, edge in ends:
        if month > edge:
            return f"{year}-{day}"
    return f"{year - 1}-12-31"


def nav_frame(store: Store) -> pd.DataFrame:
    """基金净资产（ref/date/nav_yi）：季报披露值优先，缺失期用规模变动历史补齐。

    长历史（2014-2021）在仓位表里没有净资产，只有规模变动页给的历史值；
    没有它，历史各期既排不出当期头部，也无法做资产加权。
    """
    parts: list[pd.DataFrame] = []
    # rank 决定同一天同一只基金以谁为准：0 = 季报披露值，1 = 规模变动历史。
    for rank, dataset in enumerate(("fund_positions", DATASET)):
        long = store.market.load_series(dataset, fields=["nav_yi"])
        if long.empty:
            continue
        part = long[["ref", "date", "value"]].rename(columns={"value": "nav_yi"})
        part["ref"] = part["ref"].astype(str)
        part["_rank"] = rank
        parts.append(part)
    if not parts:
        return pd.DataFrame(columns=["ref", "date", "nav_yi"])
    merged = pd.concat(parts, ignore_index=True).sort_values("_rank", kind="stable")
    merged = merged.drop_duplicates(["ref", "date"], keep="first")
    return merged[["ref", "date", "nav_yi"]].reset_index(drop=True)


def ensure(
    store: Store, config: ConfigView, codes: list[str], *, force: bool = False, max_fetch: int | None = None
) -> dict[str, Any]:
    """补齐给定基金的净资产历史；每只基金只需成功一次（一次请求给全部报告期）。"""
    out: dict[str, Any] = {"counts": {}, "failed": {}}
    cfg = _cfg(config)
    rate = float(cfg.get("rate_limit", DEFAULT_RATE))
    target = latest_quarter()
    store.market.register_dataset(
        DATASET, "基金净资产规模历史", "input", provider="天天基金", frequency="quarterly",
        notes="每行=基金×报告期×期末净资产（亿元）；规模变动页一次返回成立以来全部报告期，用于长历史资产加权",
    )
    pending: list[str] = []
    for code in codes:
        if force or (store.market.latest_date(DATASET, code) or "") < target:
            pending.append(code)
    batch = pending if max_fetch is None else pending[: max(1, int(max_fetch))]
    out["counts"].update({"pending": len(pending), "target": len(batch), "params": target})
    if not batch:
        log(f"[净资产] 无待补（目标期 {target}）")
        return out

    written = 0
    failed: list[str] = []
    skipped = 0
    workers = int(cfg.get("workers", 8))
    log(f"[净资产] 待补 {len(batch)}/{len(pending)} 只，限速 {rate}/s")
    # 抓取并发、写库集中在主线程：SQLite 单写者，把事务散到线程里只会互相等锁。
    with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
        futures = {executor.submit(fetch_scale, code, rate): code for code in batch}
        for done, future in enumerate(as_completed(futures), 1):
            code = futures[future]
            try:
                frame = future.result()
            except Exception:  # noqa: BLE001
                failed.append(code)
                continue
            if frame.empty:
                store.market.log_fetch(DATASET, code, "skipped", "no-data")
                skipped += 1
                continue
            written += store.market.upsert_series(
                DATASET, code, frame, FIELDS, name="", meta={"units": "亿元"}
            )
            if done % 200 == 0:
                log(f"[净资产] 进度 {done}/{len(batch)}，失败 {len(failed)}")
    out["counts"].update(
        {"rows": written, "failed_count": len(failed), "failed_sample": failed[:10], "skipped": skipped}
    )
    if failed:
        out["failed"]["fetch"] = f"{len(failed)}/{len(batch)} 只净资产抓取失败"
    log(f"[净资产] 落库 {written} 行，失败 {len(failed)} 只")
    return out
