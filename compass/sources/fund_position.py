"""主动权益基金季度股票仓位：基金池按份额归并，F10 仓位页解析后落库。

口径说明（必须与前端一致，否则会误读数字）：
- 基金池取东财基金类型中的普通股票型、偏股混合、灵活配置；指数型被单列，
  因此不含指数基金/ETF 联接（后者股票占净比会把所持 ETF 计入基金投资而失真）。
- 同一基金 A/C/E 等份额的仓位页返回的是整只基金合并口径的同一组数字，
  必须按名称归并只取一次，否则同一份资产会被重复计入。
- 报告期为季报/半年报/年报的期末日，频率季度，披露滞后约 1 个月。
"""
from __future__ import annotations

import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

import pandas as pd
import requests
from urllib3.exceptions import InsecureRequestWarning

from compass.config import Config
from compass.logging import log
from compass.sources.http import http_get, page_headers
from compass.sources.http import session as _session
from compass.sources.http import throttle as _throttle
from compass.storage.repositories import Store

requests.packages.urllib3.disable_warnings(InsecureRequestWarning)

POSITION_URL = "https://fundf10.eastmoney.com/zcpz_{code}.html"
DATASET = "fund_positions"
FIELDS = ["stock_pct", "bond_pct", "cash_pct", "nav_yi"]
CHUNK = 200
FAIL_RATIO_LIMIT = 0.2
DEFAULT_RATE = 5.0

_TR_ROW = re.compile(r"<tr[^>]*>(.*?)</tr>", re.S)
_TD = re.compile(r"<td[^>]*>(.*?)</td>", re.S)
_TAG = re.compile(r"<[^>]+>")
_PERIOD = re.compile(r"\d{4}-\d{2}-\d{2}")
# 份额类别后缀：中文/右括号后紧跟 1-2 个字母（A/C/E/I 等）；ETF、LOF、QDII 等
# 三字母以上缩写不会被剥掉，避免把产品名本身当成份额标记。
_SHARE_SUFFIX = re.compile(r"(?<=[\u4e00-\u9fa5)）])[A-Z]{1,2}$")
_CLASS_PAREN = re.compile(r"[（(](?:后端|前端|美元现汇|美元现钞|美元|人民币)[)）]$")


def _cfg(config: Config) -> dict[str, Any]:
    return ((config.flows.get("fund_position")) or {})


def share_base(name: str) -> str:
    """份额归并键：去掉末尾份额类别与币种/收费方式后缀。"""
    s = str(name).strip()
    s = _CLASS_PAREN.sub("", s)
    s = _SHARE_SUFFIX.sub("", s)
    return s.strip()


def _num(text: str) -> float | None:
    s = str(text).replace("%", "").replace(",", "").strip()
    if s in ("", "-", "--", "---"):
        return None
    try:
        return float(s)
    except ValueError:
        return None


def parse_position_table(html: str) -> pd.DataFrame:
    """解析仓位页表格：报告期 / 股票占净比 / 债券占净比 / 现金占净比 / 净资产（亿元）。"""
    out: list[dict[str, Any]] = []
    for tr in _TR_ROW.findall(html or ""):
        cells = [_TAG.sub("", c).strip() for c in _TD.findall(tr)]
        if len(cells) < 5:
            continue
        period = cells[0][:10]
        if not _PERIOD.fullmatch(period):
            continue
        out.append(
            {
                "date": pd.Timestamp(period),
                "stock_pct": _num(cells[1]),
                "bond_pct": _num(cells[2]),
                "cash_pct": _num(cells[3]),
                "nav_yi": _num(cells[4]),
            }
        )
    return pd.DataFrame(out, columns=["date", *FIELDS])


def _fetch_one(code: str, history: int | None, *, rate: float = DEFAULT_RATE) -> pd.DataFrame:
    """抓一只基金的仓位页；页面缺表头说明被限流或异常，退避重试后才回退直连。"""
    url = POSITION_URL.format(code=code)
    text = ""
    for attempt in range(2):
        _throttle(rate)
        try:
            r = _session().get(url, headers=page_headers(), timeout=20, verify=False)
        except requests.RequestException:
            r = None
        if r is not None and r.status_code == 200:
            r.encoding = r.apparent_encoding or "utf-8"
            text = r.text
            if "报告期" in text:
                break
        if attempt == 0:
            time.sleep(1.2)
    frame = parse_position_table(text)
    if frame.empty and "报告期" not in text:
        r = http_get(url, timeout=20, retries=2, headers=page_headers())
        r.encoding = r.apparent_encoding or "utf-8"
        frame = parse_position_table(r.text)
    if frame.empty:
        return frame
    frame = frame.sort_values("date").drop_duplicates("date", keep="last")
    if history:
        frame = frame.tail(int(history))
    return frame.reset_index(drop=True)


def fund_pool(config: Config) -> pd.DataFrame:
    """当前主动权益基金池：按份额归并，返回 code/name/type/base 每个产品一行。"""
    import akshare as ak

    types = [str(t) for t in (_cfg(config).get("types") or [])]
    if not types:
        raise RuntimeError("[主动权益] 未配置基金类型，无法建立基金池")
    raw = ak.fund_name_em()
    if raw is None or raw.empty:
        raise RuntimeError("[主动权益] 基金列表抓取为空")
    pool = raw[raw["基金类型"].isin(types)].copy()
    if pool.empty:
        raise RuntimeError(f"[主动权益] 基金类型 {types} 未匹配到任何基金")
    pool["code"] = pool["基金代码"].astype(str).str.extract(r"(\d{6})", expand=False).fillna("")
    pool = pool[pool["code"] != ""]
    pool["name"] = pool["基金简称"].astype(str).str.strip()
    pool["type"] = pool["基金类型"].astype(str)
    pool["base"] = pool["name"].map(share_base)
    # 同一产品的份额代码可能多达 6 个，且仓位页数字完全相同；按代码升序保留一个
    # （通常是成立最早、历史最长的份额），其余份额只用于识别产品归属。
    pool = pool.sort_values("code").drop_duplicates("base", keep="first")
    return pool[["code", "name", "type", "base"]].reset_index(drop=True)


def _probe_latest(codes: list[str], *, rate: float = DEFAULT_RATE) -> str | None:
    """用大基金探测最新已披露报告期；全部失败返回 None（绝不猜测）。"""
    latest: str | None = None
    for code in codes:
        try:
            frame = _fetch_one(code, 1, rate=rate)
        except Exception:  # noqa: BLE001
            continue
        if frame.empty:
            continue
        value = str(pd.Timestamp(frame["date"].max()).date())
        if latest is None or value > latest:
            latest = value
    return latest


def refresh(store: Store, config: Config, *, force: bool = False, full: bool = False) -> dict[str, Any]:
    """目录 -> 待抓清单 -> 限速并发抓取 -> 分块落库；进度可中断恢复。

    单次默认只抓 max_fetch 只（东财对高频访问会返回 514 或空页，全量必须分批），
    full=True 时不限数量（CLI 初始化或 --force 时使用）。
    """
    out: dict[str, Any] = {"counts": {}, "failed": {}}
    try:
        pool = fund_pool(config)
        store.market.upsert_fund_catalog(pool.to_dict("records"))
    except Exception as exc:  # noqa: BLE001
        out["failed"]["catalog"] = f"{type(exc).__name__}: {str(exc)[:160]}"
        log(f"[主动权益] 基金池失败：{type(exc).__name__} {str(exc)[:100]}")
        return out
    out["counts"]["catalog"] = len(pool)

    rate = float(_cfg(config).get("rate_limit", DEFAULT_RATE))
    stored_latest = store.market.latest_date(DATASET)
    probe_codes = [str(c) for c in (_cfg(config).get("probe_codes") or [])]
    probed = _probe_latest(probe_codes, rate=rate) if probe_codes else None
    # 探测到比库内更新的报告期，才需要把“库内最新期仍早于新期”的基金重抓一遍；
    # 否则只补目录里完全没有记录的新基金，日常刷新成本接近探测本身的耗时。
    target = None
    if probed and (stored_latest is None or probed > stored_latest):
        target = probed
    todo = [str(c) for c in pool["code"]] if force else store.market.pending_codes(DATASET, target)
    # 已确认没有仓位页的基金（后端份额、B 类份额、新发未建仓）永久移出待抓，
    # 否则每轮刷新都会重复请求这 239 只，并把“聚合不完整”一直挂在健康度上。
    no_data = store.market.confirmed_skipped_refs(DATASET, "no-data", 2)
    if no_data:
        todo = [c for c in todo if c not in no_data]
    cap = None if full else max(1, int(_cfg(config).get("max_fetch", 600)))
    batch = todo if cap is None else todo[:cap]
    out["counts"].update(
        {
            "mode": "full" if target or force else "new",
            "stored_latest": stored_latest,
            "probed_latest": probed,
            "target_period": target,
            "pending": len(todo),
            "target": len(batch),
            "remaining": len(todo) - len(batch),
        }
    )
    if not batch:
        log(f"[主动权益] 无新增待抓（库内最新 {stored_latest or '—'}，探测 {probed or '—'}）")
        return out

    history = int(_cfg(config).get("history_periods", 20))
    workers = int(_cfg(config).get("workers", 8))
    name_of = dict(zip(pool["code"], pool["name"], strict=False))
    type_of = dict(zip(pool["code"], pool["type"], strict=False))
    store.market.register_dataset(
        DATASET, "主动权益基金季度仓位", "input", provider="天天基金", frequency="quarterly",
        notes="股票/债券/现金占净比与净资产；同一基金多份额按名称归并，净资产为基金合并口径",
    )

    pending: dict[str, pd.DataFrame] = {}
    failed: list[str] = []
    skipped: list[str] = []
    written = 0

    def flush() -> None:
        nonlocal written
        for code, frame in pending.items():
            written += store.market.upsert_series(
                DATASET, code, frame, FIELDS,
                name=name_of.get(code, ""),
                meta={"type": type_of.get(code, ""), "units": "stock/bond/cash=%, nav=亿元"},
            )
        pending.clear()

    log(f"[主动权益] 待抓 {len(batch)} 只（总待抓 {len(todo)}），并发 {workers}，限速 {rate}/s")
    with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
        futures = {executor.submit(_fetch_one, code, history, rate=rate): code for code in batch}
        for done, future in enumerate(as_completed(futures), 1):
            code = futures[future]
            try:
                frame = future.result()
            except Exception:  # noqa: BLE001
                failed.append(code)
            else:
                if frame.empty:
                    # 仓位页结构正常但没有表格：后端/B 类份额与新发基金本来就不披露，
                    # 与限流导致的空页不同（后者已在 _fetch_one 内重试两轮）。
                    store.market.log_fetch(DATASET, code, "skipped", "no-data")
                    skipped.append(code)
                else:
                    pending[code] = frame
            if len(pending) >= CHUNK:
                flush()
            if done % 300 == 0:
                log(f"[主动权益] 进度 {done}/{len(batch)}，失败 {len(failed)}")
    flush()

    latest = store.market.latest_date(DATASET)
    out["counts"].update(
        {
            "fetched": len(batch) - len(failed) - len(skipped),
            "rows": written,
            "failed_count": len(failed),
            "failed_sample": failed[:10],
            "skipped_count": len(skipped),
            "latest_period": latest,
        }
    )
    if batch and len(failed) / len(batch) > FAIL_RATIO_LIMIT:
        # 大面积失败意味着数字不再是全量口径，必须让上层标记为不完整。
        out["failed"]["fetch"] = f"{len(failed)}/{len(batch)} 只抓取失败，当前聚合不完整"
    # 仓位历史是判断“周期位置”的唯一依据（现在库内有 59 期、覆盖 2015 以来的完整周期），
    # 体积又很小，默认不清理；retain_periods>0 时才按最近若干期裁剪。
    removed = store.market.prune_series(DATASET, int(_cfg(config).get("retain_periods", 0)))
    if removed:
        log(f"[主动权益] 清理 {removed} 行超出保留期的历史")
    log(f"[主动权益] 落库 {written} 行，最新报告期 {latest or '—'}，失败 {len(failed)} 只")
    return out
