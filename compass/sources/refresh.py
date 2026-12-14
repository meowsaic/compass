"""核心数据刷新编排：单源失败隔离。"""
from __future__ import annotations

from compass.config import Config
from compass.engine.panels import cs_codes_from_config
from compass.logging import log
from compass.sources import (
    csindex,
    etf_universe,
    fund_industry,
    fund_position,
    long_history,
    margin,
    national_team,
    sw,
    treasury,
)
from compass.sources.legulegu import load_lg_pe
from compass.sources.quotes import refresh_etf_quotes, refresh_portfolio_quotes
from compass.storage.repositories import Store


def refresh_core(store: Store, config: Config, *, force: bool = False) -> dict[str, str]:
    report: dict[str, str] = {}

    def run(name: str, fn) -> None:
        dataset, _, ref = name.partition("/")
        try:
            fn()
            report[name] = "ok"
            store.market.log_fetch(dataset, ref, "ok")
        except Exception as exc:  # noqa: BLE001
            report[name] = f"failed: {type(exc).__name__} {str(exc)[:80]}"
            log(f"[刷新] {name} 失败：{type(exc).__name__} {str(exc)[:80]}")
            store.market.log_fetch(dataset, ref, "failed", str(exc)[:200])

    run("sw_monthly", lambda: sw.refresh_monthly(store, force=force))
    run("sw_weekly", lambda: sw.refresh_weekly(store))
    run("sw_daily", lambda: sw.refresh_daily(store))
    for code in config.cs_codes:
        run(f"cs_index/{code}", lambda c=code: csindex.refresh_history(store, c))
        run(f"cs_dividend/{code}", lambda c=code: csindex.refresh_dividend(store, c))
    run("treasury", lambda: treasury.refresh(store))
    # 刷新失败时即使有缓存也要记失败，否则“用了旧缓存”会被当成抓取成功。
    run("legulegu_pe", lambda: load_lg_pe(refresh=True, store=store, raise_on_failure=True))
    # 长历史是回测、周频净值与 ERP 历史的输入，必须与日常更新同频，
    # 否则尾部会一直落后到 max_age 才被发现。代码列表从配置派生，避免新增中证标的被漏抓。
    for code in cs_codes_from_config(config.raw):
        run(f"cs_index_long/{code}", lambda c=code: long_history.refresh_cs_long(store, c))
    for dataset in ("gold", "spx", "soybean"):
        run(dataset, lambda d=dataset: long_history.refresh_asset(store, d))
    run("etf_quotes", lambda: refresh_etf_quotes(store, config))
    run("portfolio_quotes", lambda: refresh_portfolio_quotes(store, config))
    run("margin", lambda: margin.fetch_margin(store, force=force))

    def refresh_national_team() -> None:
        result = national_team.refresh(store, config, force=force)
        failed = result.get("failed") or {}
        if failed:
            raise RuntimeError("国家队部分步骤失败：" + "；".join(f"{k}: {v}" for k, v in failed.items()))

    run("national_team", refresh_national_team)

    def refresh_universe() -> None:
        result = etf_universe.refresh(store, config, force=force)
        failed = result.get("failed") or {}
        if failed:
            raise RuntimeError("全市场ETF部分步骤失败：" + "；".join(f"{k}: {v}" for k, v in failed.items()))

    run("etf_universe", refresh_universe)

    def refresh_fund_position() -> None:
        result = fund_position.refresh(store, config, force=force)
        failed = result.get("failed") or {}
        if failed:
            raise RuntimeError("主动权益仓位部分步骤失败：" + "；".join(f"{k}: {v}" for k, v in failed.items()))

    # 季报数据：无新报告期时只补新基金，日常刷新成本约 1 秒，不会拖慢更新。
    run("fund_position", refresh_fund_position)

    def refresh_fund_industry() -> None:
        result = fund_industry.refresh(store, config, force=force)
        failed = result.get("failed") or {}
        if failed:
            raise RuntimeError("行业配置部分步骤失败：" + "；".join(f"{k}: {v}" for k, v in failed.items()))

    # 行业配置依赖基金目录与股票行业映射；无新报告期时同样只补新基金。
    run("fund_industry", refresh_fund_industry)
    return report
