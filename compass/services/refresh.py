"""统一刷新编排：CLI、Web 与 update 共用同一份步骤清单、顺序与失败语义。

历史上这套循环有三份实现并已漂移：Web 多 `sw_benchmark`，CLI 多
force/backfill，`fetch_log` 记录方式也不同。这里把差异收敛为显式参数，
各数据源自身的抓取逻辑保持不变。
"""
from __future__ import annotations

import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from compass.config import Config
from compass.domain.universes import cs_codes_from_config
from compass.logging import log as default_log
from compass.sources import (
    bond_index,
    csindex,
    etf_universe,
    fund_industry,
    fund_issuance,
    fund_position,
    long_history,
    macro_cn,
    margin,
    market_history,
    market_monthly,
    market_snapshot,
    national_team,
    sw,
    sw_benchmark,
    treasury,
)
from compass.sources.legulegu import load_lg_pe, refresh_all_a_valuation
from compass.sources.quotes import refresh_etf_quotes, refresh_portfolio_quotes
from compass.storage.repositories import Store

LONG_ASSETS = ("gold", "spx", "ndx", "soybean")

# dataset 名与刷新步骤名不一致的别名（fetch_log 里记录的是落库数据集）。
DATASET_STEP_ALIASES = {
    "fund_positions": "fund_position",
    "fund_holdings_full": "fund_industry",
    "fund_holdings_top10": "fund_industry",
    "nt_prices": "national_team",
    "nt_shares": "national_team",
    "nt_holders": "national_team",
    "nt_holder_reports": "national_team",
    "etf_universe_prices": "etf_universe",
    "etf_universe_shares": "etf_universe",
    "etf_universe_checkpoint": "etf_universe",
    "etf_nav": "etf_universe",
    "etf_profile": "etf_universe",
}


@dataclass(frozen=True)
class RefreshStep:
    """一个刷新步骤：报告名、执行体、fetch_log 归属。

    `name` 是稳定标识（出现在结果与失败清单里）；`label` 只用于日志前缀；
    `logged=False` 表示该步骤不写 fetch_log（如一次性回补，避免污染日常健康度）。
    """

    name: str
    run: Callable[[], Any]
    dataset: str = ""
    ref: str = ""
    label: str = ""
    logged: bool = True


@dataclass
class RefreshResult:
    run_id: str
    steps: dict[str, str] = field(default_factory=dict)
    failures: dict[str, str] = field(default_factory=dict)
    counts: dict[str, Any] = field(default_factory=dict)

    @property
    def status(self) -> str:
        return "partial" if self.failures else "ok"


def _new_run_id() -> str:
    # 一次刷新一个 run_id，贯穿本轮所有 fetch_log 行，便于按批次回看失败。
    return uuid.uuid4().hex[:12]


def _text(value: Any) -> str:
    if isinstance(value, (list, tuple, set)):
        return ", ".join(str(item) for item in value)
    return str(value)


def _join_failures(failed: dict[str, Any]) -> str:
    return "；".join(f"{key}: {_text(value)}" for key, value in failed.items())


def _run_steps(store: Store, steps: list[RefreshStep], *, run_id: str, log) -> RefreshResult:
    """逐个执行步骤：单源失败隔离，每个步骤都写 fetch_log。

    失败语义统一为两种：抛异常，或返回 `{"failed": {...}}`。多数数据源在
    部分失败时只返回结果而不抛异常，只看异常会把“用了旧缓存/只抓到一半”
    记成 ok。
    """
    result = RefreshResult(run_id=run_id)
    for step in steps:
        dataset = step.dataset or step.name.partition("/")[0]
        ref = step.ref or (step.name.partition("/")[2] if "/" in step.name else "")
        try:
            output = step.run()
        except Exception as exc:  # noqa: BLE001
            detail = f"{type(exc).__name__} {str(exc)[:200]}"
            result.steps[step.name] = f"failed: {detail}"
            result.failures[step.name] = detail
            if step.logged:
                store.market.log_fetch(dataset, ref, "failed", detail, run_id=run_id)
            log(f"[{step.label or '刷新'}] {step.name} 失败：{detail}")
            continue

        failed = output.get("failed") if isinstance(output, dict) else None
        if failed:
            detail = _join_failures(failed)
            result.steps[step.name] = f"failed: {detail}"
            for key, message in failed.items():
                result.failures[f"{step.name}.{key}"] = _text(message)
            if step.logged:
                store.market.log_fetch(dataset, ref, "failed", detail, run_id=run_id)
            log(f"[{step.label or '刷新'}] {step.name} 失败：{detail}")
            continue

        result.steps[step.name] = "ok"
        if isinstance(output, dict) and isinstance(output.get("counts"), dict):
            result.counts[step.name] = output["counts"]
        if step.logged:
            store.market.log_fetch(dataset, ref, "ok", "", run_id=run_id)
    return result


def _odds_backfill(store: Store, force: bool) -> dict[str, object]:
    """赔率历史横截面回补：首次回补 4 年、之后只补缺日、显式 force 全量重跑。

    - 首次（`market_snapshot_history` 为空）：回补近 4 年（新浪 JSONP 上限），约 10 分钟；
    - 之后：只检查最近 10 个交易日是否有「既无实时快照、也无回补」的缺日，
      有缺日才重抓（逐股接口只能整段取回，但只写缺日，不重写历史）；
    - `force=True`（`update --backfill`）：忽略判断，按 4 年全量重跑。
      更长的历史请单独运行 `data backfill-snapshot --years 20`。
    """
    if not force and market_history.is_backfilled(store):
        missing = market_history.recent_missing_days(store)
        if not missing:
            return {"counts": {"skipped": "最近交易日无缺日"}, "failed": {}}
        return market_history.backfill(
            store, only_dates=[str(day.date()) for day in missing]
        )
    return market_history.backfill(store, years=4)


def core_steps(
    store: Store, config: Config, *, force: bool = False, backfill: bool = False
) -> list[RefreshStep]:
    """决策数据 + 资金面数据的日常刷新清单（不含行业基准权重）。"""
    steps: list[RefreshStep] = [
        RefreshStep("sw_monthly", lambda: sw.refresh_monthly(store, force=force)),
        RefreshStep("sw_weekly", lambda: sw.refresh_weekly(store)),
        RefreshStep("sw_daily", lambda: sw.refresh_daily(store)),
    ]
    # 长历史放前面：cs_index 会在其已覆盖近期数据时直接切片复用，
    # 避免同一批中证指数在一轮里重复请求官网接口触发 403 限流。
    # 代码列表从配置派生，避免新增中证标的被漏抓。
    for code in cs_codes_from_config(config.raw):
        steps.append(RefreshStep(f"cs_index_long/{code}", lambda c=code: long_history.refresh_cs_long(store, c)))
    # 综合赔率的权益主口径是全A（中证全指 000985），与配置里的持仓指数分开抓，
    # 避免新增标的改变面板/回测口径。
    for code in long_history.ODDS_INDEXES:
        steps.append(RefreshStep(f"cs_index_long/{code}", lambda c=code: long_history.refresh_cs_long(store, c)))
    for code in config.cs_codes:
        steps.append(RefreshStep(f"cs_index/{code}", lambda c=code: csindex.refresh_history(store, c)))
        steps.append(RefreshStep(f"cs_dividend/{code}", lambda c=code: csindex.refresh_dividend(store, c)))
    steps.append(RefreshStep("treasury", lambda: treasury.refresh(store)))
    # 刷新失败时即使有缓存也要记失败，否则“用了旧缓存”会被当成抓取成功。
    steps.append(
        RefreshStep(
            "legulegu_pe",
            lambda: load_lg_pe(refresh=True, store=store, raise_on_failure=True),
        )
    )
    steps.append(RefreshStep("lg_valuation", lambda: refresh_all_a_valuation(store), label="全A估值"))
    steps.append(RefreshStep("macro_cn", lambda: macro_cn.refresh(store), label="GDP"))
    steps.append(RefreshStep("market_monthly", lambda: market_monthly.refresh(store), label="股市月报"))
    steps.append(RefreshStep("bond_index", lambda: bond_index.refresh(store), label="中债指数"))
    steps.append(RefreshStep("fund_issuance", lambda: fund_issuance.refresh(store), label="基金发行"))
    steps.append(RefreshStep("market_snapshot", lambda: market_snapshot.refresh(store), label="全市场快照"))
    steps.append(
        RefreshStep(
            "market_snapshot_backfill",
            lambda: _odds_backfill(store, backfill),
            label="赔率历史",
            logged=False,
        )
    )
    for asset in LONG_ASSETS:
        steps.append(RefreshStep(asset, lambda d=asset: long_history.refresh_asset(store, d)))
    steps.append(
        RefreshStep("etf_real", lambda: long_history.refresh_etf_real(store), label="ETF真实")
    )
    steps.append(RefreshStep("etf_quotes", lambda: refresh_etf_quotes(store, config)))
    steps.append(RefreshStep("portfolio_quotes", lambda: refresh_portfolio_quotes(store)))
    steps.extend(flows_steps(store, config, force=force, include_sw_benchmark=False))
    return steps


def flows_steps(
    store: Store,
    config: Config,
    *,
    force: bool = False,
    include_sw_benchmark: bool = True,
) -> list[RefreshStep]:
    """资金面刷新清单；CLI 与 Web 共用同一份顺序。"""
    steps = [
        RefreshStep("margin", lambda: margin.fetch_margin(store, force=force), label="两融"),
        RefreshStep("national_team", lambda: national_team.refresh(store, config, force=force), label="国家队"),
        RefreshStep("etf_universe", lambda: etf_universe.refresh(store, config, force=force), label="全市场ETF"),
        RefreshStep(
            "fund_position",
            lambda: fund_position.refresh(store, config, force=force, full=force),
            label="主动权益",
        ),
        RefreshStep(
            "fund_industry",
            lambda: fund_industry.refresh(store, config, force=force, full=force),
            label="行业配置",
        ),
    ]
    if include_sw_benchmark:
        # 基准权重每月才变一次，源内部 20 天内直接跳过，不影响日常耗时。
        steps.append(RefreshStep("sw_benchmark", lambda: sw_benchmark.refresh(store, force=force), label="行业基准"))
    return steps


def backfill_steps(
    store: Store,
    config: Config,
    *,
    periods: int = 0,
    shares: bool = False,
    history: bool = False,
    history_sample: int | None = None,
) -> list[RefreshStep]:
    """一次性回补步骤：不写编排层汇总 fetch_log，避免污染日常数据源健康度。

    注意 ``fund_industry`` 回溯内部仍会按数据集写 ``skipped`` 等状态行；
    回补步骤自身的失败只出现在本次结果里，不落库。
    """
    steps: list[RefreshStep] = []
    if periods > 0:
        max_fetch = int((config.flows.get("fund_industry") or {}).get("max_fetch", 600))
        steps.append(
            RefreshStep(
                "fund_industry.backfill",
                lambda: fund_industry.backfill(store, config, periods=periods, max_fetch=max_fetch),
                label="行业配置",
                logged=False,
            )
        )
    if shares:
        def run_shares() -> dict[str, Any]:
            count, failures = national_team.fetch_shares(store, config, force=True)
            failed = {"fetch": f"{len(failures)} 个局部失败：" + ", ".join(failures[:8])} if failures else {}
            return {"counts": {"rows": count}, "failed": failed}

        steps.append(
            RefreshStep("national_team.shares_backfill", run_shares, label="国家队", logged=False)
        )
    if history:
        steps.append(
            RefreshStep(
                "fund_industry.history",
                lambda: fund_industry.backfill_history(store, config, size=history_sample),
                label="行业配置",
                logged=False,
            )
        )
    return steps


def refresh_all(
    store: Store,
    config: Config,
    *,
    force: bool = False,
    backfill: bool = False,
    log=default_log,
) -> RefreshResult:
    """日常刷新（update / CLI all）：决策数据 + 资金面，不含行业基准权重。

    ``force=True`` 会继续传给 ``fund_position`` / ``fund_industry`` 的 ``full``，
    让它们跳过每轮 ``max_fetch`` 限量、一次抓取全部待补基金；``update`` 路径
    （``run_update``）目前不传 ``force=True``，只有 ``flows --refresh --force`` 会触发。
    ``backfill=True`` 强制重跑赔率历史横截面回补（默认只在首次缺失时执行）。
    """
    return _run_steps(
        store,
        core_steps(store, config, force=force, backfill=backfill),
        run_id=_new_run_id(),
        log=log,
    )


def refresh_flows(
    store: Store,
    config: Config,
    *,
    force: bool = False,
    include_sw_benchmark: bool = True,
    include_refresh: bool = True,
    periods: int = 0,
    shares: bool = False,
    history: bool = False,
    history_sample: int | None = None,
    log=default_log,
) -> RefreshResult:
    """资金面刷新（CLI flows / Web /api/tasks/flows），差异全部走显式参数。"""
    steps: list[RefreshStep] = []
    if include_refresh:
        steps.extend(
            flows_steps(store, config, force=force, include_sw_benchmark=include_sw_benchmark)
        )
    steps.extend(
        backfill_steps(
            store,
            config,
            periods=periods,
            shares=shares,
            history=history,
            history_sample=history_sample,
        )
    )
    return _run_steps(store, steps, run_id=_new_run_id(), log=log)


def _retry_step_map(store: Store, config: Config) -> dict[str, RefreshStep]:
    """按名称索引全部日常刷新步骤（决策 + 资金面 + 行业基准）。"""
    merged: dict[str, RefreshStep] = {}
    for step in core_steps(store, config):
        merged[step.name] = step
    for step in flows_steps(store, config, include_sw_benchmark=True):
        merged[step.name] = step
    return merged


def _dynamic_ref_steps(store: Store) -> dict[str, RefreshStep]:
    """fetch_log 里出现的单标的失败（中证代码不在当前配置里时）动态构造步骤。"""
    return {
        "cs_index": lambda code: RefreshStep(
            f"cs_index/{code}", lambda c=code: csindex.refresh_history(store, c),
            dataset="cs_index", ref=code,
        ),
        "cs_dividend": lambda code: RefreshStep(
            f"cs_dividend/{code}", lambda c=code: csindex.refresh_dividend(store, c),
            dataset="cs_dividend", ref=code,
        ),
        "cs_index_long": lambda code: RefreshStep(
            f"cs_index_long/{code}", lambda c=code: long_history.refresh_cs_long(store, c),
            dataset="cs_index_long", ref=code,
        ),
    }


def retry_failed(
    store: Store,
    config: Config,
    *,
    dataset: str | None = None,
    dry_run: bool = False,
    log=default_log,
) -> dict[str, Any]:
    """按 fetch_log 最近失败清单与基金报告期缺口定向重抓，不重跑整轮 update。

    只执行确实失败的源/标的：基金仓位与持仓按 pending 队列补齐（失败标的优先），
    中证按失败代码逐个重抓，单标的失败不会被其他数据集的成功掩盖。
    ``dry_run=True`` 只返回将补的清单，不联网、不写库。
    """
    from collections import Counter

    entries = store.market.latest_failed_entries()
    if dataset:
        prefix = str(dataset)
        entries = [
            item for item in entries
            if str(item["dataset"]) == prefix or str(item["dataset"]).startswith(f"{prefix}/")
        ]
    steps_by_name = _retry_step_map(store, config)
    dynamic = _dynamic_ref_steps(store)
    selected: dict[str, RefreshStep] = {}
    unmatched: list[dict[str, Any]] = []
    stale_ids: set[int] = set()
    for idx, entry in enumerate(entries):
        ds = str(entry["dataset"])
        ref = str(entry.get("ref") or "")
        key = ""
        # 早期 fetch_log 把 ref 拼进 dataset（如 cs_index/000905）；该旧键永远
        # 停留在 failed，若拆分后的新键已有成功/跳过状态就视为陈旧记录忽略。
        if "/" in ds and not ref:
            head, _, tail = ds.partition("/")
            latest = store.market.fetch_status_for(head, tail)
            if latest and latest["status"] in ("ok", "skipped"):
                stale_ids.add(idx)
                continue
            ds, ref = head, tail
        if ds in DATASET_STEP_ALIASES and DATASET_STEP_ALIASES[ds] in steps_by_name:
            key = DATASET_STEP_ALIASES[ds]
        elif ref and f"{ds}/{ref}" in steps_by_name:
            key = f"{ds}/{ref}"
        elif ds in steps_by_name:
            key = ds
        elif ref and ds in dynamic:
            step = dynamic[ds](ref)
            steps_by_name[step.name] = step
            key = step.name
        if key:
            selected[key] = steps_by_name[key]
        else:
            unmatched.append({"dataset": ds, "ref": ref})

    # 报告期缺口：即使 fetch_log 无失败，基金仓位/持仓最新期覆盖不足也要补齐。
    gaps: list[dict[str, Any]] = []
    for gap_dataset, step_key in (("fund_positions", "fund_position"), ("fund_holdings_full", "fund_industry")):
        latest = store.market.latest_date(gap_dataset)
        if not latest:
            continue
        skipped = store.market.confirmed_skipped_refs(gap_dataset, str(latest)[:10], 1)
        missing = [c for c in store.market.pending_codes(gap_dataset, latest) if c not in skipped]
        if missing:
            gaps.append({"dataset": gap_dataset, "target": latest, "missing": len(missing)})
            if step_key in steps_by_name:
                selected[step_key] = steps_by_name[step_key]

    dataset_counts = Counter(
        str(item["dataset"]) for idx, item in enumerate(entries) if idx not in stale_ids
    )
    summary = {
        "entries": len(entries) - len(stale_ids),
        "by_dataset": dict(dataset_counts),
        "unmatched": unmatched[:10],
        "gaps": gaps,
        "steps": list(selected),
        "dry_run": bool(dry_run),
    }
    if dry_run or not selected:
        return summary
    result = _run_steps(
        store,
        list(selected.values()),
        run_id=_new_run_id(),
        log=log,
    )
    summary["run"] = {
        "status": result.status,
        "run_id": result.run_id,
        "steps": result.steps,
        "failures": result.failures,
        "counts": result.counts,
    }
    return summary
