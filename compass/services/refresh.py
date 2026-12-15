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
    csindex,
    etf_universe,
    fund_industry,
    fund_position,
    long_history,
    margin,
    national_team,
    sw,
    sw_benchmark,
    treasury,
)
from compass.sources.legulegu import load_lg_pe
from compass.sources.quotes import refresh_etf_quotes, refresh_portfolio_quotes
from compass.storage.repositories import Store

LONG_ASSETS = ("gold", "spx", "soybean")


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


def core_steps(store: Store, config: Config, *, force: bool = False) -> list[RefreshStep]:
    """决策数据 + 资金面数据的日常刷新清单（不含行业基准权重）。"""
    steps: list[RefreshStep] = [
        RefreshStep("sw_monthly", lambda: sw.refresh_monthly(store, force=force)),
        RefreshStep("sw_weekly", lambda: sw.refresh_weekly(store)),
        RefreshStep("sw_daily", lambda: sw.refresh_daily(store)),
    ]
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
    # 长历史是回测、周频净值与 ERP 历史的输入，必须与日常更新同频，
    # 否则尾部会一直落后到 max_age 才被发现。代码列表从配置派生，避免新增中证标的被漏抓。
    for code in cs_codes_from_config(config.raw):
        steps.append(RefreshStep(f"cs_index_long/{code}", lambda c=code: long_history.refresh_cs_long(store, c)))
    for asset in LONG_ASSETS:
        steps.append(RefreshStep(asset, lambda d=asset: long_history.refresh_asset(store, d)))
    steps.append(RefreshStep("etf_quotes", lambda: refresh_etf_quotes(store, config)))
    steps.append(RefreshStep("portfolio_quotes", lambda: refresh_portfolio_quotes(store, config)))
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


def refresh_all(store: Store, config: Config, *, force: bool = False, log=default_log) -> RefreshResult:
    """日常刷新（update / CLI all）：决策数据 + 资金面，不含行业基准权重。

    ``force=True`` 会继续传给 ``fund_position`` / ``fund_industry`` 的 ``full``，
    让它们跳过每轮 ``max_fetch`` 限量、一次抓取全部待补基金；``update`` 路径
    （``run_update``）目前不传 ``force=True``，只有 ``flows --refresh --force`` 会触发。
    """
    return _run_steps(store, core_steps(store, config, force=force), run_id=_new_run_id(), log=log)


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
