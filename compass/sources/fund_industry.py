"""主动权益基金的行业配置：半年报全量 + 季报前十大两种口径。

数据源：天天基金 F10 持仓接口 FundArchivesDatas.aspx?type=jjcc。一次请求传 year/month
会返回最近 3 个报告期；其中半年报/年报披露全部持仓（100+ 行），季报只披露前十大（10 行）。
这是法规披露口径差异，不是抓取缺陷，所以两种口径分数据集存放，绝不能混成一条“行业仓位”。

落库只存“每只基金每期每个行业的占净值比”，行业金额由视图端用同期净资产推导，
避免把派生值写入事实表。
"""
from __future__ import annotations

import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

import pandas as pd
import requests

from compass import __version__
from compass.domain.types import ConfigView
from compass.logging import log
from compass.sources import fund_nav
from compass.sources.http import log_tls_failure, page_headers, tls_verify
from compass.sources.http import session as _session
from compass.sources.http import throttle as _throttle
from compass.storage.repositories import Store

HOLDINGS_URL = "https://fundf10.eastmoney.com/FundArchivesDatas.aspx"
FULL_DATASET = "fund_holdings_full"
TOP_DATASET = "fund_holdings_top10"
# 长历史固定样本：全市场回溯需要 4000 只 × 11 年，请求量不现实；取头部 500 只
# 固定样本逐年抓半年报，换来跨期可比（样本不随时间漂移）。
SAMPLE_DATASET = "fund_holdings_sample"
SAMPLE_SCOPE = "sample"
# 聚合层永久保留：明细可以滚动裁剪，但“行业×报告期”的聚合结果必须永远可复现，
# 否则历史分位会随裁剪窗口漂移。
AGG_DATASET = "fund_industry_agg"
AGG_FIELDS = ["weight_pct", "value_yi", "fund_count", "nav_yi"]
# 申万一级行业（2021 版），固定枚举保证字段不随接口波动而变。
SW_INDUSTRIES = [
    "801010", "801030", "801040", "801050", "801080", "801110", "801120", "801130",
    "801140", "801150", "801160", "801170", "801180", "801200", "801210", "801230",
    "801710", "801720", "801730", "801740", "801750", "801760", "801770", "801780",
    "801790", "801880", "801890", "801950", "801960", "801970", "801980",
]
EXTRA_SLOTS = ["HK", "UNMAPPED"]
FIELDS = SW_INDUSTRIES + EXTRA_SLOTS
FULL_MIN_ROWS = 11  # 季报前十大最多 10 行，半年报超过 10 行只可能是全量
MIN_WEIGHT = 0.01
CHUNK = 200
FAIL_RATIO_LIMIT = 0.2
DEFAULT_RATE = 2.5
# 东财 F10 持仓接口在高频请求后会对尾部返回空页/514；单次请求先退避重试，
# 尾部失败批次再冷却降速重试（见 refresh）。
FETCH_ATTEMPTS = 2
RETRY_SLEEP = 1.2
RETRY_ROUND_MIN_BATCH = 10
RETRY_ROUND_MIN_FAILED = 5
RETRY_ROUNDS = 2
RETRY_COOLDOWN = 6.0

_SECTION = re.compile(r"(<h4[^>]*>.*?</h4>)", re.S)
_TR_ROW = re.compile(r"<tr[^>]*>(.*?)</tr>", re.S)
_TD = re.compile(r"<td[^>]*>(.*?)</td>", re.S)
_TAG = re.compile(r"<[^>]+>")
_PERIOD = re.compile(r"(\d{4}-\d{2}-\d{2})")


def _cfg(config: ConfigView) -> dict[str, Any]:
    return ((config.flows.get("fund_industry")) or {})


def _num(text: str) -> float | None:
    s = str(text).replace(",", "").replace("%", "").strip()
    if s in ("", "-", "--", "---"):
        return None
    try:
        return float(s)
    except ValueError:
        return None


def parse_holdings(html: str) -> list[dict[str, Any]]:
    """按 <h4> 分节解析持仓：每节 = 一个报告期，行数超过阈值视为全量口径。"""
    sections: list[dict[str, Any]] = []
    parts = _SECTION.split(html or "")
    for i in range(1, len(parts) - 1, 2):
        title = _TAG.sub(" ", parts[i])
        match = _PERIOD.search(title)
        if not match:
            continue
        body = parts[i + 1]
        rows: list[dict[str, Any]] = []
        for tr in _TR_ROW.findall(body):
            cells = [_TAG.sub("", c).strip() for c in _TD.findall(tr)]
            if len(cells) < 7:
                continue
            code = cells[1].strip()
            if not code.isdigit():
                continue
            # 列数随报告期变化（最新季报节多出“变动详情”等列），不能按固定下标取；
            # 占净值比是最后一个带百分号的单元格（其后只有持股数与市值）。
            pct = None
            for cell in reversed(cells[3:]):
                if cell.endswith("%"):
                    pct = _num(cell)
                    break
            if pct is None or pct < MIN_WEIGHT:
                continue
            rows.append({"code": code, "name": cells[2].strip(), "pct": pct})
        if not rows:
            continue
        # 口径必须同时看日期和行数：虽然半年报/年报应当披露全部持仓，但数据源对
        # 较早的报告期经常只返回前十大（实测 2025-06 多数基金只有 10 行）。
        # 只看日期会把前十大当全量，凭空造出“机构大幅加仓”的假象。
        month_day = match.group(1)[5:]
        is_half_year = month_day in ("06-30", "12-31")
        sections.append(
            {
                "period": match.group(1),
                "scope": "full" if is_half_year and len(rows) >= FULL_MIN_ROWS else "top10",
                "holdings": rows,
            }
        )
    return sections


def holdings_param(today: pd.Timestamp | None = None) -> list[tuple[int, int]]:
    """候选 year/month 参数：优先已披露完的最近半年报/年报。"""
    today = pd.Timestamp.today() if today is None else today
    year, month = int(today.year), int(today.month)
    if month >= 9:
        return [(year, 6), (year - 1, 12)]
    if month >= 4:
        return [(year - 1, 12), (year, 6)]
    return [(year - 1, 6), (year - 1, 12)]


def _fetch_sections(code: str, year: int, month: int, rate: float) -> list[dict[str, Any]] | None:
    """抓一只基金某锚点报告期的持仓分节。

    返回 `None` 表示接口明确返回空档案（content:""），属于“该基金无持仓档案”
    而非限流；空列表 [] 仍视为可能失败（解析回归/限流空页），由上层重试。
    """
    last: Exception | None = None
    for attempt in range(FETCH_ATTEMPTS):
        _throttle(rate)
        try:
            r = _session().get(
                HOLDINGS_URL,
                params={"type": "jjcc", "code": code, "topline": "1000", "year": year, "month": month, "rt": "0.1"},
                # 该接口不带 Referer 会返回空内容（不是 403），必须显式带头；AJAX 请求
                # 再补 X-Requested-With，否则部分批次会被判成非预期来源。
                headers=page_headers(ajax=True),
                timeout=20,
                verify=tls_verify(HOLDINGS_URL),
            )
        except requests.RequestException as exc:
            if isinstance(exc, requests.exceptions.SSLError):
                log_tls_failure(HOLDINGS_URL, exc)
            last = exc
        else:
            if r.status_code == 200:
                r.encoding = r.apparent_encoding or "utf-8"
                sections = parse_holdings(r.text)
                if not sections and re.search(r'content\s*:\s*""', r.text):
                    return None
                return sections
            last = RuntimeError(f"HTTP {r.status_code}")
        if attempt < FETCH_ATTEMPTS - 1:
            time.sleep(RETRY_SLEEP * (attempt + 1))
    assert last is not None
    raise last


def _probe_param(codes: list[str], rate: float) -> tuple[tuple[int, int] | None, str | None]:
    """用大基金探测哪组参数能返回全量口径，同时得到最新全量报告期。"""
    for year, month in holdings_param():
        for code in codes[:2]:
            try:
                sections = _fetch_sections(code, year, month, rate)
            except Exception:  # noqa: BLE001
                continue
            fulls = [s["period"] for s in (sections or []) if s["scope"] == "full"]
            if fulls:
                return (year, month), max(fulls)
    return None, None


def sync_industry_map(store: Store) -> dict[str, Any]:
    """申万一级行业成分股 -> 股票行业映射；单行业失败不影响其余行业。"""
    import akshare as ak

    out: dict[str, Any] = {"counts": {}, "failed": {}}
    try:
        info = ak.index_first_info_sw()
        names = dict(zip(info.iloc[:, 0].astype(str), info.iloc[:, 1].astype(str), strict=False))
    except Exception as exc:  # noqa: BLE001
        out["failed"]["industries"] = f"{type(exc).__name__}: {str(exc)[:120]}"
        return out
    rows: list[dict[str, str]] = []
    for code in SW_INDUSTRIES:
        members = None
        for attempt in range(3):
            try:
                members = ak.index_component_sw(symbol=code)
            except Exception:  # noqa: BLE001
                members = None
            if members is not None and not members.empty:
                break
            time.sleep(1.2 * (attempt + 1))
        if members is None or members.empty:
            out["failed"][code] = "成分股抓取失败"
            continue
        stock_col = next((c for c in members.columns if "代码" in str(c)), members.columns[0])
        name_col = next((c for c in members.columns if "名称" in str(c)), members.columns[1])
        for _, row in members.iterrows():
            stock = str(row[stock_col]).strip().zfill(6)
            if not stock.isdigit():
                continue
            rows.append(
                {"stock": stock, "name": str(row[name_col]).strip(), "industry": code,
                 "industry_name": names.get(code, code)}
            )
    out["counts"]["stock_rows"] = store.market.upsert_stock_industry(rows)
    out["counts"]["industries"] = len(SW_INDUSTRIES) - len(out["failed"])
    if out["counts"]["industries"] < 26:
        # 行业缺失会让持仓大面积落到“未映射”，口径不再可信，必须让上层看到。
        out["failed"]["coverage"] = f"仅 {out['counts']['industries']}/31 个申万一级行业映射成功"
    return out


def _industry_of(code: str, mapping: dict[str, str]) -> str:
    """A 股按申万一级归类；港股与非 A 股代码统一进 HK，未知 A 股进 UNMAPPED。"""
    if len(code) == 6 and code.isdigit():
        return mapping.get(code, "UNMAPPED")
    return "HK"


def _series(sections: list[dict[str, Any]], mapping: dict[str, str], top_periods: int) -> dict[str, pd.DataFrame]:
    """把持仓明细聚成行业占净值比宽表：{数据集: DataFrame(date + 33 个行业列)}。"""
    buckets: dict[str, dict[str, dict[str, float]]] = {FULL_DATASET: {}, TOP_DATASET: {}}
    for section in sections:
        weights: dict[str, float] = {}
        for item in section["holdings"]:
            industry = _industry_of(item["code"], mapping)
            weights[industry] = weights.get(industry, 0.0) + float(item["pct"])
        buckets[FULL_DATASET if section["scope"] == "full" else TOP_DATASET][section["period"]] = weights
    out: dict[str, pd.DataFrame] = {}
    for dataset, by_period in buckets.items():
        if not by_period:
            continue
        periods = sorted(by_period)
        if dataset == TOP_DATASET:
            # 季报前十大只是快照，保留最近两期即可，避免同一批数字长期堆积。
            periods = periods[-top_periods:]
        frame = pd.DataFrame(
            [{"date": pd.Timestamp(p), **by_period[p]} for p in periods]
        ).reindex(columns=["date", *FIELDS])
        out[dataset] = frame
    return out


def refresh(store: Store, config: ConfigView, *, force: bool = False, full: bool = False) -> dict[str, Any]:
    """行业映射 -> 待抓清单 -> 限速并发抓取 -> 逐基金聚合落库。"""
    out: dict[str, Any] = {"counts": {}, "failed": {}}
    cfg = _cfg(config)
    rate = float(cfg.get("rate_limit", DEFAULT_RATE))

    mapping_frame = store.market.load_stock_industry()
    map_updated = store.market.stock_industry_updated_at()
    stale_map = False
    if map_updated:
        try:
            stale_map = (pd.Timestamp.now() - pd.Timestamp(map_updated)).days > 180
        except ValueError:
            stale_map = True
    # 申万行业成分每半年调整一次；映射超过半年未更新会让新上市股票持续落入“未映射”。
    if force or mapping_frame.empty or stale_map or bool(cfg.get("refresh_map")):
        mapped = sync_industry_map(store)
        out["counts"].update({f"map_{k}": v for k, v in (mapped.get("counts") or {}).items()})
        map_failed = mapped.get("failed") or {}
        # 单行业失败只计数（akshare 偶发限流），只有整体覆盖不足才让上层看到失败。
        out["counts"]["map_failed_industries"] = len(
            [k for k in map_failed if k not in ("coverage", "industries")]
        )
        for key in ("coverage", "industries"):
            if key in map_failed:
                out["failed"]["map"] = str(map_failed[key])
        mapping_frame = store.market.load_stock_industry()
    if mapping_frame.empty:
        out["failed"]["map"] = "股票行业映射为空，无法归并行业"
        return out
    mapping = dict(
        zip(mapping_frame["stock"].astype(str), mapping_frame["industry"].astype(str), strict=False)
    )
    out["counts"]["map_stocks"] = len(mapping)

    try:
        pool = store.market.load_fund_catalog()
    except Exception as exc:  # noqa: BLE001
        out["failed"]["catalog"] = f"{type(exc).__name__}: {str(exc)[:120]}"
        return out
    if pool.empty:
        out["failed"]["catalog"] = "基金目录为空，请先刷新仓位数据"
        return out
    out["counts"]["catalog"] = len(pool)

    probe_codes = [str(c) for c in (cfg.get("probe_codes") or [])] or list(pool["code"].astype(str)[:2])
    param, probed = _probe_param(probe_codes, rate)
    if param is None:
        param = holdings_param()[0]
        out["failed"]["probe"] = "未能探测到含全量持仓的报告期，本次按首选参数抓取"
    stored_latest = store.market.latest_date(FULL_DATASET)
    new_period = bool(probed and (stored_latest is None or probed > stored_latest))
    # 没有新报告期时也要以“库内最新报告期”为目标补缺：只补完全没有记录的
    # 基金，会让上一期因限流/空页漏抓的基金永远停在旧报告期。
    target = probed if new_period else stored_latest
    target_day = str(target)[:10] if target else ""
    todo = [str(c) for c in pool["code"]] if force else store.market.pending_codes(FULL_DATASET, target)
    # 连续两次确认“无持仓档案 / 目标期只有前十大”的基金不再反复入队；
    # 新报告期或 force 时重新尝试。
    skip_confirmed = (
        set()
        if (force or new_period or not target_day)
        else store.market.confirmed_skipped_refs(FULL_DATASET, target_day, 1)
    )
    if skip_confirmed:
        todo = [c for c in todo if c not in skip_confirmed]
    cap = None if full else max(1, int(cfg.get("max_fetch", 600)))
    batch = todo if cap is None else todo[:cap]
    out["counts"].update(
        {
            "mode": "full" if new_period or force else "new",
            "param": f"{param[0]}-{param[1]:02d}",
            "stored_latest": stored_latest,
            "probed_latest": probed,
            "refill_target": target,
            "pending": len(todo),
            "target": len(batch),
            "remaining": len(todo) - len(batch),
        }
    )
    if not batch:
        log(f"[行业配置] 无新增待抓（库内最新 {stored_latest or '—'}，探测 {probed or '—'}）")
        return out

    workers = int(cfg.get("workers", 8))
    top_periods = int(cfg.get("top_periods", 2))
    name_of = dict(zip(pool["code"].astype(str), pool["name"].astype(str), strict=False))
    for dataset, title in ((FULL_DATASET, "主动权益基金行业配置（半年报全量）"),
                           (TOP_DATASET, "主动权益基金行业配置（季报前十大）")):
        store.market.register_dataset(
            dataset, title, "input", provider="天天基金", frequency="quarterly",
            notes="每行=基金×报告期×申万一级行业的占净值比；金额由同期净资产推导；" + (
                "半年报/年报披露全部持仓" if dataset == FULL_DATASET else "季报仅披露前十大重仓股"),
        )

    pending: dict[str, dict[str, pd.DataFrame]] = {}
    written = 0
    failed_before = store.market.latest_failed_refs(FULL_DATASET)
    ever_failed: set[str] = set()
    skipped_codes: list[tuple[str, str]] = []

    def flush() -> None:
        nonlocal written
        for code, frames in pending.items():
            for dataset, frame in frames.items():
                written += store.market.upsert_series(
                    dataset, code, frame, FIELDS, name=name_of.get(code, ""),
                    meta={"units": "%", "industry": "申万一级"},
                )
        pending.clear()

    def run_batch(codes: list[str], batch_workers: int, batch_rate: float) -> list[str]:
        local_failed: list[str] = []
        with ThreadPoolExecutor(max_workers=max(1, batch_workers)) as executor:
            futures = {
                executor.submit(_fetch_sections, code, param[0], param[1], batch_rate): code for code in codes
            }
            for done, future in enumerate(as_completed(futures), 1):
                code = futures[future]
                try:
                    sections = future.result()
                except Exception:  # noqa: BLE001
                    local_failed.append(code)
                else:
                    if sections is None:
                        # 接口明确返回空档案（后端份额/未披露）：记 skipped，不算失败。
                        skipped_codes.append((code, target_day or "no-data"))
                    elif not sections:
                        local_failed.append(code)
                    else:
                        frames = _series(sections, mapping, top_periods)
                        if not frames:
                            local_failed.append(code)
                        else:
                            pending[code] = frames
                            full = frames.get(FULL_DATASET)
                            has_target_full = True
                            if target_day:
                                has_target_full = (
                                    full is not None
                                    and not full.empty
                                    and any(str(day)[:10] == target_day for day in full["date"])
                                )
                            if not has_target_full:
                                # 目标期只有前十大/尚未成立：数据源没有该期全量，记 skipped，
                                # 否则会永远留在待抓队列里反复重抓。
                                skipped_codes.append((code, target_day or "no-data"))
                if len(pending) >= CHUNK:
                    flush()
                if done % 300 == 0:
                    log(f"[行业配置] 进度 {done}/{len(codes)}，失败 {len(local_failed)}")
        flush()
        return local_failed

    log(f"[行业配置] 待抓 {len(batch)} 只（总待抓 {len(todo)}），参数 {param}，限速 {rate}/s")
    failed = run_batch(batch, workers, rate)
    ever_failed.update(failed)
    # 尾部批量空页通常是东财限流；冷却后降速重试，避免失败基金被排到队尾长期补不齐。
    for round_no in range(1, RETRY_ROUNDS + 1):
        if not failed or len(batch) < RETRY_ROUND_MIN_BATCH:
            break
        if len(failed) < RETRY_ROUND_MIN_FAILED and len(failed) / len(batch) < 0.2:
            break
        pause = RETRY_COOLDOWN * round_no
        log(f"[行业配置] {len(failed)} 只空页/失败，冷却 {pause:.0f}s 后第 {round_no} 轮重试")
        time.sleep(pause)
        failed = run_batch(
            failed,
            max(1, workers // (round_no + 1)),
            max(0.5, rate / (round_no + 1)),
        )
        ever_failed.update(failed)

    failed_set = set(failed)
    # 空页/空解析可能是限流或页面结构回归，也可能是新基金尚未建仓；
    # 统一记为失败并留在待抓队列，不再永久跳过。明确无档案/无全量的记 skipped。
    for code in failed:
        store.market.log_fetch(FULL_DATASET, code, "failed", "empty-page")
    skipped_names = {code for code, _ in skipped_codes}
    for code, message in skipped_codes:
        store.market.log_fetch(FULL_DATASET, code, "skipped", message)
    for code in sorted((ever_failed | failed_before) - failed_set - skipped_names):
        if code in batch:
            store.market.log_fetch(FULL_DATASET, code, "ok", "recovered")

    out["counts"].update(
        {
            "fetched": len(batch) - len(failed) - len(skipped_names),
            "rows": written,
            "failed_count": len(failed),
            "skipped_count": len(skipped_names),
            "failed_sample": failed[:10],
            "latest_period": store.market.latest_date(FULL_DATASET),
        }
    )
    if batch and len(failed) / len(batch) > FAIL_RATIO_LIMIT:
        # 空页也算失败：整批空页时不能再以“都跳过了”为由报成功。
        out["failed"]["fetch"] = f"{len(failed)}/{len(batch)} 只抓取失败或空页，行业聚合不完整"
    # 聚合层是永久层：用缺了一批基金的明细重算，会把“少抓的基金”当成 0 持仓，
    # 永久污染历史分位。但只有“目标报告期内没有任何记录”的失败基金才构成缺口；
    # 失败基金若在该期已有记录（只是本轮重抓被限流/空页），不应阻断整轮聚合，
    # 否则补缺队列每轮都有滞后基金，聚合层会被永久饿死。
    target_day = str(target or "")[:10]
    covered = store.market.latest_dates(FULL_DATASET)

    def _missing_target(code: str) -> bool:
        latest = covered.get(code)
        if latest is None:
            # 完全没有明细记录的基金，凑不出聚合所需的样本。
            return True
        # 没有目标期时（库内与探测都没有报告期），有任意记录就不算缺口。
        return bool(target_day) and str(latest) < target_day

    blocking = sorted(c for c in failed if _missing_target(c))
    if blocking:
        out["counts"]["aggregate_skipped"] = len(blocking)
        log(
            f"[行业配置] {len(blocking)} 只失败基金在目标期 {target_day or '—'} 无记录，"
            "本轮跳过聚合层更新，避免污染历史分位"
        )
    else:
        if failed:
            out["counts"]["aggregate_refilled"] = len(failed)
            log(f"[行业配置] 失败的 {len(failed)} 只基金目标期已有记录，按现有明细重算聚合层")
        aggregated = _write_aggregates(store, config)
        if aggregated:
            log(f"[行业配置] 聚合层更新 {aggregated} 个行业期")
    # 全量口径保留 12 期（6 年）、前十大口径保留 8 期（4 年）：明细是体积主力，
    # 但也要覆盖一轮完整牛熊，否则历史分位会随窗口滚动而漂移。
    pruned = store.market.prune_series(FULL_DATASET, int(cfg.get("retain_periods", 12)))
    pruned += store.market.prune_series(TOP_DATASET, int(cfg.get("retain_top10", 8)))
    if pruned:
        log(f"[行业配置] 清理 {pruned} 行超出保留期的历史")
    log(f"[行业配置] 落库 {written} 行，失败 {len(failed)} 只")
    return out


def _shift_half_year(year: int, month: int) -> tuple[int, int]:
    month -= 6
    return (year - 1, 12) if month <= 0 else (year, month)


def _period_of(year: int, month: int) -> str:
    return f"{year}-06-30" if month == 6 else f"{year}-12-31"


def _write_aggregates(store: Store, config: ConfigView) -> int:
    """把明细重算成“行业×报告期×口径”聚合并覆盖写入，永久保留。

    明细可以滚动裁剪，但历史分位必须永远可复现，所以聚合结果单独落一张表：
    每只基金每期只贡献约 15 个行业，聚合后每期固定 33 行，体积可以忽略。
    """
    types = [str(t) for t in ((config.flows.get("fund_position") or {}).get("types") or [])]
    catalog = store.market.load_fund_catalog()
    nav_long = store.market.load_series("fund_positions")
    if catalog.empty or nav_long.empty:
        return 0
    type_of = dict(zip(catalog["code"].astype(str), catalog["type"].astype(str), strict=False))
    nav_wide = nav_long[nav_long["field"] == "nav_yi"][["ref", "date", "value"]].rename(
        columns={"value": "nav_disclosed"}
    )
    nav_wide["ref"] = nav_wide["ref"].astype(str)
    # 季报披露的净资产优先；2014-2021 的季报在库里没有记录，用规模变动页的历史
    # 净资产补齐——否则样本期只能等权，与最近几期的资产加权口径不可比。
    nav_history = store.market.load_series(fund_nav.DATASET, fields=["nav_yi"])
    if nav_history.empty:
        nav_history = pd.DataFrame(columns=["ref", "date", "nav_history"])
    else:
        nav_history = nav_history[["ref", "date", "value"]].rename(
            columns={"value": "nav_history"}
        )
        nav_history["ref"] = nav_history["ref"].astype(str)
    store.market.register_dataset(
        AGG_DATASET, "主动权益行业配置聚合（永久）", "derived", provider="本地派生", frequency="quarterly",
        notes="行业×报告期×口径的资产加权占比与金额；由明细聚合而来，不随明细裁剪而丢失",
    )
    written = 0
    for dataset, scope in ((FULL_DATASET, "full"), (TOP_DATASET, "top10"), (SAMPLE_DATASET, SAMPLE_SCOPE)):
        long = store.market.load_series(dataset)
        if long.empty:
            continue
        wide = long.pivot(index=["ref", "date"], columns="field", values="value").reset_index()
        wide = wide.reindex(columns=["ref", "date", *FIELDS])
        wide["ref"] = wide["ref"].astype(str)
        wide["type"] = wide["ref"].map(type_of).fillna("")
        if types:
            wide = wide[wide["type"].isin(types)]
        if wide.empty:
            continue
        wide = wide.merge(nav_wide, on=["ref", "date"], how="left")
        wide = wide.merge(nav_history, on=["ref", "date"], how="left")
        wide["nav_yi"] = wide["nav_disclosed"].fillna(wide["nav_history"])
        industries = [c for c in FIELDS if c in wide.columns]
        weights = wide[industries]
        values = weights.mul(wide["nav_yi"], axis=0) / 100.0
        sum_value = values.groupby(wide["date"]).sum(min_count=1)
        total_nav = wide.groupby("date")["nav_yi"].sum(min_count=1)
        counts = weights.notna().groupby(wide["date"]).sum()
        pct = sum_value.div(total_nav, axis=0) * 100.0
        for code in industries:
            rows = []
            for day in pct.index:
                weight = pct.at[day, code]
                if pd.isna(weight) or weight < 0.05:
                    continue
                rows.append(
                    {
                        "date": day,
                        "weight_pct": round(float(weight), 2),
                        "value_yi": round(float(sum_value.at[day, code]), 2),
                        "fund_count": int(counts.at[day, code]),
                        "nav_yi": round(float(total_nav.at[day]), 2),
                    }
                )
            if not rows:
                continue
            written += store.market.upsert_series(
                AGG_DATASET, f"{code}|{scope}", pd.DataFrame(rows), AGG_FIELDS,
                name=code,
                meta={
                    "units": "weight=%, value=亿元",
                    "scope": scope,
                    # 聚合值是可重算的派生层：带上来源与引擎版本，出问题时能判断
                    # 是哪份明细、哪版代码算出来的，并可用 repair-fund-agg 重算。
                    "source": dataset,
                    "engine_version": __version__,
                },
            )
    return written


def rebuild_aggregates(store: Store, config: ConfigView) -> dict[str, Any]:
    """按当前明细重算永久聚合层；可重复执行，用于修正历史上在残缺明细上算出的值。

    重算前先删除“当前明细仍存在的报告期”的旧聚合行：只 upsert 的话，行业内
    某些基金消失、或行业占比跌破写入阈值后，旧行会一直留在库里，历史分位与
    明细再也对不上。明细已被裁剪掉的老期数没有可重算的输入，保持原值不动。
    """
    if store.market.load_fund_catalog().empty or store.market.load_series("fund_positions").empty:
        # 缺少重算输入时不能先删后写，否则会把现有聚合层清空。
        existing = store.market.available_dates(AGG_DATASET)
        return {
            "rows": 0,
            "removed": 0,
            "periods": len(existing),
            "latest": existing[-1] if existing else None,
            "hint": "缺少基金目录或仓位明细，未做替换；请先补齐数据",
        }
    removed = 0
    for dataset, scope in (
        (FULL_DATASET, "full"),
        (TOP_DATASET, "top10"),
        (SAMPLE_DATASET, SAMPLE_SCOPE),
    ):
        periods = store.market.available_dates(dataset)
        if periods:
            removed += store.market.delete_periods(AGG_DATASET, periods, ref_suffix=f"|{scope}")
    rows = _write_aggregates(store, config)
    periods = store.market.available_dates(AGG_DATASET)
    return {
        "rows": rows,
        "removed": removed,
        "periods": len(periods),
        "latest": periods[-1] if periods else None,
        "hint": "聚合层已按当前明细重算；若最近一次抓取仍有失败，请先补齐明细再重跑",
    }


def _flush_backfill(pending: dict[str, pd.DataFrame], period: str, name_of: dict[str, str], store: Store
) -> int:
    """把一批回溯结果写库并清空；返回写入的观测数。"""
    written = 0
    for code, frame in pending.items():
        written += store.market.upsert_series(
            FULL_DATASET, code, frame, FIELDS, name=name_of.get(code, ""),
            meta={"units": "%", "industry": "申万一级", "backfill": period},
        )
    pending.clear()
    return written


def period_sample(panel: pd.DataFrame, period: str, size: int) -> list[str]:
    """某一报告期的头部样本：按当期净资产取前 size 只。

    存续偏差的根源是“用今天的排名回溯历史”：今天的头部基金在 2014 年大多还没
    成立，样本会退化成“后来长大的基金”。按当期真实排名选样，每期都是当年的头部，
    代价是样本成员随期变化，收益是每一期都能代表当期机构而不是未来的赢家。
    """
    if panel.empty or period not in panel.index:
        return []
    row = panel.loc[period].dropna().sort_values(ascending=False)
    return [str(c) for c in row.index[: max(1, int(size))]]


def _nav_panel(store: Store) -> pd.DataFrame:
    """净资产面板（date × ref），用于逐期排名；一次构建、多次切片。"""
    frame = fund_nav.nav_frame(store)
    if frame.empty:
        return pd.DataFrame()
    return frame.pivot_table(index="date", columns="ref", values="nav_yi", aggfunc="last").sort_index()


def _fetch_with_retry(code: str, year: int, month: int, rate: float, attempts: int = 3
) -> list[dict[str, Any]]:
    """历史抓取会撞上东财 514/空页风控：退避重试，避免把限流误判成“该期无全量”。"""
    last: Exception | None = None
    for i in range(max(1, attempts)):
        try:
            return _fetch_sections(code, year, month, rate)
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(1.5 * (i + 1))
    raise last if last is not None else RuntimeError("fetch failed")


def backfill_history(
    store: Store,
    config: ConfigView,
    *,
    size: int | None = None,
    start_year: int | None = None,
    end_year: int | None = None,
    max_fetch: int | None = None,
) -> dict[str, Any]:
    """回溯“每期头部基金”的半年报全量持仓，落 SAMPLE_DATASET。

    两个关键约束决定了实现方式：
    1) 接口只对锚点报告期返回全量：传 (year, 6) 时 06-30 是全量，同一响应里的
       12-31 被截断成前十大（实测 000001 2014 年只有 10 行）；传 (year, 12) 才反过来。
       所以每个半年报都要单独一次请求。
    2) 样本必须按“当期”排名而不是今天的排名，否则早期期数只剩后来长大的基金。
       这要求先给全目录补净资产历史（规模变动页一次请求覆盖成立以来），再用当期
       净资产排前 size 只——没有净资产就无法判断“当年谁大”。
    为什么单独落一个数据集：全量口径按 retain_periods 滚动裁剪，而长历史样本必须
    永久保留才能支撑历史分位，混存还会让“全量”名不副实。
    """
    out: dict[str, Any] = {"counts": {}, "failed": {}}
    cfg = _cfg(config)
    rate = float(cfg.get("rate_limit", DEFAULT_RATE))
    workers = int(cfg.get("workers", 8))
    mapping_frame = store.market.load_stock_industry()
    if mapping_frame.empty:
        out["failed"]["map"] = "股票行业映射为空，请先刷新一次行业配置"
        return out
    mapping = dict(
        zip(mapping_frame["stock"].astype(str), mapping_frame["industry"].astype(str), strict=False)
    )
    catalog = store.market.load_fund_catalog()
    if catalog.empty:
        out["failed"]["catalog"] = "基金目录为空，请先刷新主动权益仓位"
        return out
    name_of = dict(zip(catalog["code"].astype(str), catalog["name"].astype(str), strict=False))
    # 先补齐全目录的净资产历史：不只是为了加权，更是为了“当期排名”这个前提。
    nav_out = fund_nav.ensure(store, config, [str(c) for c in catalog["code"]])
    out["counts"]["nav"] = nav_out.get("counts", {})
    for key, detail in (nav_out.get("failed") or {}).items():
        out["failed"][f"nav.{key}"] = detail
    panel = _nav_panel(store)
    if panel.empty:
        out["failed"]["nav"] = "净资产历史为空，无法按当期规模选样"
        return out

    store.market.register_dataset(
        SAMPLE_DATASET, "主动权益基金行业配置（长历史滚动头部样本）", "input", provider="天天基金",
        frequency="semiannual",
        notes="每期按当期净资产取前 N 只，抓该期半年报全量持仓；份额随期变化，消除“用今天的排名回溯历史”的存续偏差",
    )
    start = int(start_year if start_year is not None else cfg.get("history_start", 2014))
    end = int(end_year if end_year is not None else cfg.get("history_end", 2024))
    size = int(size or cfg.get("history_sample", 1000))
    cap = max_fetch if max_fetch is not None else cfg.get("history_max_fetch")
    cap = int(cap) if cap else None

    for year in range(start, end + 1):
        for month in (6, 12):
            period = f"{year}-{month:02d}-{'30' if month == 6 else '31'}"
            codes = period_sample(panel, pd.Timestamp(period), size)
            if not codes:
                out["counts"][period] = {"sample": 0, "pending": 0, "target": 0}
                continue
            have = store.market.refs_with_data(SAMPLE_DATASET, f"{year}-{month:02d}-01", period)
            skipped_before = store.market.confirmed_skipped_refs(SAMPLE_DATASET, period, 2)
            pending = [c for c in codes if c not in have and c not in skipped_before]
            batch = pending if cap is None else pending[:cap]
            out["counts"][period] = {"sample": len(codes), "pending": len(pending), "target": len(batch)}
            if not batch:
                continue
            pending_frames: dict[str, pd.DataFrame] = {}
            failed: list[str] = []
            skipped = 0
            written = 0

            def flush(frames: dict[str, pd.DataFrame], backfill: str) -> None:
                nonlocal written
                for code, frame in frames.items():
                    written += store.market.upsert_series(
                        SAMPLE_DATASET, code, frame, FIELDS, name=name_of.get(code, ""),
                        meta={"units": "%", "industry": "申万一级", "scope": SAMPLE_SCOPE, "backfill": backfill},
                    )
                frames.clear()

            log(f"[行业配置] 长历史 {period}：{len(batch)}/{len(pending)} 只（当期头部 {len(codes)}），限速 {rate}/s")
            with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
                futures = {
                    executor.submit(_fetch_with_retry, code, year, month, rate): code for code in batch
                }
                for done, future in enumerate(as_completed(futures), 1):
                    code = futures[future]
                    try:
                        sections = future.result()
                    except Exception:  # noqa: BLE001
                        failed.append(code)
                    else:
                        sections = sections or []
                        kept = [s for s in sections if s["scope"] == "full" and str(s["period"]) == period]
                        frame = _series(kept, mapping, top_periods=1).get(FULL_DATASET)
                        if frame is None or frame.empty:
                            # 该期只有前十大（或基金尚未成立）：记跳过，避免每轮重抓同一批。
                            store.market.log_fetch(SAMPLE_DATASET, code, "skipped", period)
                            skipped += 1
                        else:
                            pending_frames[code] = frame
                    if len(pending_frames) >= CHUNK:
                        flush(pending_frames, period)
                    if done % 200 == 0:
                        log(f"[行业配置] 长历史 {period} 进度 {done}/{len(batch)}，失败 {len(failed)}")
            flush(pending_frames, period)
            out["counts"][period].update(
                {"fetched": len(batch) - len(failed) - skipped, "rows": written,
                 "failed": len(failed), "skipped": skipped}
            )
            if batch and len(failed) / len(batch) > FAIL_RATIO_LIMIT:
                out["failed"][period] = f"{len(failed)}/{len(batch)} 只长历史回溯失败"
            log(f"[行业配置] 长历史 {period} 完成：落库 {written} 行，失败 {len(failed)}，无全量 {skipped}")

    aggregated = _write_aggregates(store, config)
    if aggregated:
        log(f"[行业配置] 聚合层更新 {aggregated} 个行业期")
    return out


def backfill(store: Store, config: ConfigView, *, periods: int = 2, max_fetch: int = 600) -> dict[str, Any]:
    """按半年报回溯历史：每期只补“该期无记录”的基金，可多次调用逐步推进。

    每只基金回溯一期就多一次请求，成本是日常抓取的 periods 倍，因此单独成函数，
    不塞进 refresh——日常刷新必须保持廉价。
    """
    out: dict[str, Any] = {"counts": {}, "failed": {}}
    cfg = _cfg(config)
    rate = float(cfg.get("rate_limit", DEFAULT_RATE))
    mapping_frame = store.market.load_stock_industry()
    if mapping_frame.empty:
        out["failed"]["map"] = "股票行业映射为空，请先刷新一次行业配置"
        return out
    mapping = dict(
        zip(mapping_frame["stock"].astype(str), mapping_frame["industry"].astype(str), strict=False)
    )
    pool = store.market.load_fund_catalog()
    if pool.empty:
        out["failed"]["catalog"] = "基金目录为空"
        return out
    name_of = dict(zip(pool["code"].astype(str), pool["name"].astype(str), strict=False))
    probe_codes = [str(c) for c in (cfg.get("probe_codes") or [])] or list(pool["code"].astype(str)[:2])
    param, _ = _probe_param(probe_codes, rate)
    if param is None:
        out["failed"]["probe"] = "无法确定当前报告期参数"
        return out

    year, month = param
    targets: list[tuple[int, int]] = []
    for _ in range(max(1, periods)):
        year, month = _shift_half_year(year, month)
        targets.append((year, month))

    workers = int(cfg.get("workers", 8))
    for target_year, target_month in targets:
        period = _period_of(target_year, target_month)
        all_missing = store.market.fund_codes_missing_period(FULL_DATASET, period)
        skipped_before = store.market.confirmed_skipped_refs(FULL_DATASET, period, 2)
        # 已确认“该期只有前十大”的基金不再重试，否则每轮都会空转同一批。
        codes = [c for c in all_missing if c not in skipped_before]
        batch = codes[:max_fetch]
        out["counts"][period] = {
            "pending": len(codes), "target": len(batch), "skipped_before": len(skipped_before),
        }
        if not batch:
            continue
        pending: dict[str, pd.DataFrame] = {}
        failed: list[str] = []
        skipped: list[str] = []
        written = 0

        log(f"[行业配置] 回溯 {period}：{len(batch)}/{len(codes)} 只，限速 {rate}/s")
        with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
            futures = {
                executor.submit(_fetch_sections, code, target_year, target_month, rate): code
                for code in batch
            }
            for done, future in enumerate(as_completed(futures), 1):
                code = futures[future]
                try:
                    sections = future.result()
                except Exception:  # noqa: BLE001
                    failed.append(code)
                    continue
                sections = sections or []
                only = [s for s in sections if s["scope"] == "full" and s["period"] == period]
                frame = _series(only, mapping, top_periods=1).get(FULL_DATASET)
                if frame is None or frame.empty:
                    # 数据源对较早的半年报常只返回前十大：该期没有全量可写，
                    # 属于“跳过”，不能算抓取失败，否则每一轮都会重试同一批基金。
                    has_top_only = any(
                        s["period"] == period and s["scope"] == "top10" for s in sections
                    )
                    younger = bool(sections) and all(str(s["period"]) > str(period) for s in sections)
                    if has_top_only:
                        # 前十大口径的历史仍然有用：写入 top10 数据集，保留季频可比性。
                        tops = [s for s in sections if s["scope"] == "top10" and s["period"] == period]
                        top_frame = _series(tops, mapping, top_periods=1).get(TOP_DATASET)
                        if top_frame is not None and not top_frame.empty:
                            store.market.upsert_series(
                                TOP_DATASET, code, top_frame, FIELDS, name=name_of.get(code, ""),
                                meta={"units": "%", "industry": "申万一级", "backfill": period},
                            )
                        store.market.log_fetch(FULL_DATASET, code, "skipped", period)
                        skipped.append(code)
                    elif younger or not sections:
                        # younger：该期尚未成立；sections 为空：已清盘或页面无持仓。
                        # 两者都不该反复重试，标记后从待补清单里排除。
                        store.market.log_fetch(FULL_DATASET, code, "skipped", period)
                        skipped.append(code)
                    else:
                        failed.append(code)
                    continue
                pending[code] = frame
                if len(pending) >= CHUNK:
                    written += _flush_backfill(pending, period, name_of, store)
                if done % 300 == 0:
                    log(f"[行业配置] 回溯 {period} 进度 {done}/{len(batch)}，失败 {len(failed)}")
        written += _flush_backfill(pending, period, name_of, store)
        out["counts"][period].update(
            {"fetched": len(batch) - len(failed) - len(skipped), "rows": written,
             "failed": len(failed), "skipped": len(skipped)}
        )
        if batch and len(failed) / len(batch) > FAIL_RATIO_LIMIT:
            out["failed"][period] = f"{len(failed)}/{len(batch)} 只回溯失败"
        log(
            f"[行业配置] 回溯 {period} 完成：落库 {written} 行，"
            f"失败 {len(failed)} 只，未成立跳过 {len(skipped)} 只"
        )
    _write_aggregates(store, config)
    return out
