"""命令行入口：update/check/backtest/portfolio/data/tui 等。"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path
from typing import Any

from compass import __version__
from compass.config import Config, ConfigError, load_config
from compass.domain.format import fmt_money, fmt_pct
from compass.logging import log
from compass.paths import DB
from compass.storage.repositories import Store


def _store(
    args: argparse.Namespace,
    *,
    initialize: bool = True,
    require_current: bool = True,
    keep_runs: int | None = None,
) -> Store:
    """写命令负责建库/迁移；只读命令使用只读连接，绝不建库或写库头。"""
    path = Path(getattr(args, "db", None) or DB)
    if initialize:
        store = Store(path, keep_runs=keep_runs) if keep_runs is not None else Store(path)
        store.init()
        return store
    from compass import SCHEMA_VERSION
    from compass.storage import db as db_module

    if not path.exists():
        raise SystemExit(f"数据库不存在：{path}；请先运行 python -m compass update 或 data migrate")
    version = db_module.database_version(path)
    if require_current and version < SCHEMA_VERSION:
        raise SystemExit(
            f"数据库版本 v{version} 低于当前 v{SCHEMA_VERSION}；请先运行 python -m compass data migrate"
        )
    return Store(path, readonly=True)


def _json_output(args: argparse.Namespace) -> bool:
    return bool(getattr(args, "json", False))


def _print_json(payload) -> None:
    print(json.dumps(payload, ensure_ascii=False, indent=2, default=str))


def _config(args: argparse.Namespace) -> Config:
    return load_config(getattr(args, "config", None))


def cmd_web(args: argparse.Namespace) -> None:
    import threading
    import webbrowser

    import uvicorn

    from compass.application import AppContext
    from compass.web import create_app

    context = AppContext.open(getattr(args, "db", None), getattr(args, "config", None))
    app = create_app(context)
    host = getattr(args, "host", "127.0.0.1")
    if host not in {"127.0.0.1", "localhost", "::1"}:
        raise ValueError("Web 仅允许绑定回环地址 127.0.0.1/localhost/::1")
    port = int(getattr(args, "port", 8765))
    url = f"http://{host}:{port}"
    if not getattr(args, "no_browser", False):
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    print(f"个人投资罗盘 v{__version__}：{url}（Ctrl+C 退出）")
    uvicorn.run(app, host=host, port=port, log_level="warning")


def cmd_update(args: argparse.Namespace) -> None:
    from compass.services.update import run_update

    config = _config(args)
    store = _store(args, keep_runs=config.artifact_runs_keep)
    if getattr(args, "refresh_quotes", False):
        from compass.sources.quotes import refresh_portfolio_quotes

        n = refresh_portfolio_quotes(store)
        log(f"[行情] 刷新 {n} 只")
    run_update(
        store,
        config,
        fetch=not getattr(args, "no_fetch", False),
        backfill=bool(getattr(args, "backfill", False)),
        log=log,
    )


def cmd_all(args: argparse.Namespace) -> None:
    cmd_update(args)
    cmd_backtest(args)
    cmd_validation(args)
    try:
        cmd_docs(args)
    except Exception as exc:  # noqa: BLE001
        raise SystemExit(f"[文档] 生成失败：{exc}") from exc
    from compass.services.docs_check import verify_docs

    if not verify_docs(_store(args), _config(args)):
        raise SystemExit("[文档] 校验未通过：请同步 使用说明.md 的关键数字后重跑")


def print_summary(a: dict) -> None:
    print("\n" + "=" * 70)
    print(
        f"整体机会温度：{a.get('overall_score', 0):.0f}"
        f"（估值 {a.get('overall_valuation', 0):.0f} · 确定性 {a.get('overall_certainty', 0):.0f}，"
        f"{a.get('overall_temperature', '—')}）"
    )
    print(
        f"权益总仓位目标：{float(a.get('equity_target', 0)) * 100:.0f}%  |  "
        f"防御：{float(a.get('defensive_target', 0)) * 100:.0f}%"
    )
    if float(a.get("gold_target", 0)) > 0:
        print(f"黄金：{float(a['gold_target']) * 100:.0f}%")
    print(f"10Y国债：{float(a.get('treasury', 0)):.2f}%  |  ERP：{a.get('erp')}%")
    print("-" * 70)
    print(f"{'桶':<10}{'基准':>8}{'建议':>8}{'机会分':>8}{'估值':>7}{'确定性':>8}  温度")
    for b in a.get("buckets", []):
        if float(b.get("target", 0)) <= 0:
            continue
        print(
            f"{b.get('name', ''):<10}{float(b.get('base', 0))*100:>7.0f}%"
            f"{float(b.get('target', 0))*100:>8.1f}%{b.get('score', 0):>8.0f}"
            f"{b.get('valuation_score', 0):>7.0f}{b.get('certainty_score', 0):>8.0f}  {b.get('temperature', '')}"
        )
    print("=" * 70)


def cmd_check(args: argparse.Namespace) -> None:
    store = _store(args, initialize=False)
    analysis = store.artifacts.get("analysis")
    if not analysis:
        raise SystemExit("没有分析产物，请先运行：python -m compass update")
    from compass.services.queries import Queries

    analysis = Queries(store, _config(args)).with_current_profile(analysis)
    if getattr(args, "json", False):
        print(json.dumps(analysis, ensure_ascii=False, indent=2))
    else:
        print_summary(analysis)
    if getattr(args, "verify_docs", False):
        from compass.services.docs_check import verify_docs

        if not verify_docs(store, _config(args)):
            raise SystemExit(1)


def cmd_decide(args: argparse.Namespace) -> None:
    """决策层 MVP：只读计算核心权益风险预算与赔率分快照。"""
    from compass.services.data_quality import assess_data_quality
    from compass.services.decision import build_decision_snapshot

    store = _store(args, initialize=False)
    config_load_error: str | None = None
    config_for_conflicts: dict[str, Any] | None = None
    try:
        config_raw = _config(args).raw
    except Exception as exc:  # noqa: BLE001 - 配置加载失败交由决策层 fail-closed 处理
        config_raw = {}
        config_load_error = str(exc)
        # validate_config 会先拦截重复代码等结构冲突；仍读取原始 JSON 供冲突检测映射
        try:
            from compass.paths import CONFIG as DEFAULT_CONFIG

            raw_path = Path(getattr(args, "config", None) or DEFAULT_CONFIG)
            parsed = json.loads(raw_path.read_text(encoding="utf-8"))
            if isinstance(parsed, dict):
                config_for_conflicts = parsed
        except Exception:  # noqa: BLE001
            config_for_conflicts = None
    try:
        data_quality = assess_data_quality(store, config_raw)
    except Exception as exc:  # noqa: BLE001 - 质量检查失败按阻断处理
        data_quality = {
            "decision_ready": False,
            "status": "error",
            "check_failed": True,
            "issue_count": 1,
            "blocking_issue_count": 1,
            "issues": [
                {
                    "code": "data_quality_check_failed",
                    "severity": "error",
                    "message": f"数据质量检查失败：{exc}",
                }
            ],
        }
    snapshot = build_decision_snapshot(
        store,
        as_of=getattr(args, "as_of", None),
        current_equity=getattr(args, "current_equity", None),
        policy=getattr(args, "policy", None),
        portfolio_nav=getattr(args, "portfolio_nav", None),
        config=config_raw,
        opening_cash=getattr(args, "opening_cash", None),
        data_quality=data_quality,
        allow_incomplete=bool(getattr(args, "allow_incomplete", False)),
        config_load_error=config_load_error,
        config_for_conflicts=config_for_conflicts,
    )
    if _json_output(args):
        _print_json(snapshot)
        return
    conf = snapshot.get("confidence") or {}
    guard = snapshot.get("guardrail") or {}
    print(f"决策快照 {snapshot['as_of']}（核心层配置与调仓建议单，不执行交易）")
    if snapshot.get("config_load_error"):
        print(
            f"配置加载失败（config_loaded={snapshot.get('config_loaded')}）："
            f"{snapshot.get('config_load_error')}"
        )
    if snapshot.get("decision_policy_error"):
        print(f"决策策略加载失败（已降级默认策略）：{snapshot.get('decision_policy_error')}")
    conflicts = snapshot.get("config_conflicts") or []
    if conflicts:
        blockers = [item for item in conflicts if item.get("severity") == "blocker"]
        warnings = [item for item in conflicts if item.get("severity") == "warning"]
        parts = []
        if blockers:
            parts.append(f"blocker {len(blockers)} 项")
        if warnings:
            parts.append(f"warning {len(warnings)} 项")
        print(f"配置冲突：{' / '.join(parts)}")
        for item in blockers:
            print(f"  · [{item.get('severity')}] {item.get('message')}")
    data_quality_info = snapshot.get("data_quality") or {}
    if data_quality_info:
        print(
            f"数据质量：decision_ready={data_quality_info.get('decision_ready')}"
            f"（阻断 {data_quality_info.get('blocking_issue_count', 0)} 项，"
            f"allow_incomplete={data_quality_info.get('allow_incomplete')}，"
            f"已因 allow-incomplete 放行={data_quality_info.get('allow_incomplete_applied')}）"
        )
    if snapshot.get("allow_incomplete_applied") and snapshot.get("allow_incomplete_reason"):
        print(f"数据质量放行：{snapshot.get('allow_incomplete_reason')}")
    risk_text = "缺失" if snapshot.get("risk_score") is None else f"{float(snapshot['risk_score']):.3f}"
    current_eq = snapshot.get("current_equity")
    print(
        f"核心权益目标：{snapshot['equity_target_pct']:.1f}%（本月执行目标 {float(snapshot.get('execution_target_pct') or 0):.1f}%"
        f"；当前仓位 {'—' if current_eq is None else f'{float(current_eq):.1%}'}）"
        f" | 风险分数 {risk_text}，覆盖率 {snapshot['signal_coverage']:.0%}，"
        f"置信度 {conf.get('tier', '—')}"
    )
    for key, label in (("odds", "赔率"), ("erp", "ERP"), ("trend", "趋势"), ("risk_state", "风险状态")):
        sig = (snapshot.get("signals") or {}).get(key) or {}
        score = "—" if sig.get("score") is None else f"{float(sig['score']):.3f}"
        age = "—" if sig.get("data_age_days") is None else f"{int(sig['data_age_days'])}天"
        print(f"  {label:<4} 分数 {score} | 覆盖 {float(sig.get('coverage') or 0):.0%} | 数据年龄 {age}")
    dd = snapshot.get("portfolio_drawdown")
    market_dd = snapshot.get("market_drawdown")
    cap_text = "—" if guard.get("cap") is None else f"{float(guard.get('cap')):.0%}"
    print(
        f"组合回撤：{'—' if dd is None else f'{float(dd):.1%}'}（来源 {snapshot.get('drawdown_source', '—')}）"
        f" | 市场指数回撤：{'—' if market_dd is None else f'{float(market_dd):.1%}'}（仅用于风险状态信号）"
    )
    print(
        f"护栏：{guard.get('name', '—')}（状态 {guard.get('status', '—')}，上限 {cap_text}，"
        f"执行 {guard.get('executed_action', '—')}，允许新增买入 {guard.get('new_buys_allowed')}）"
    )
    print(f"护栏控制：{guard.get('control_reason', '—')}")
    if snapshot.get("initial_buildup"):
        cap = snapshot.get("initial_buildup_cap")
        cap_text = "—" if cap is None else f"{float(cap):.0%}"
        if snapshot.get("initial_buildup_executed"):
            skip_text = (
                f"；部分买单跳过：{snapshot['orders_skipped_reason']}"
                if snapshot.get("orders_skipped_reason")
                else ""
            )
            print(
                f"首次建仓：是（临时权益总仓位上限 {cap_text}；规则允许且已生成买单{skip_text}；"
                f"{snapshot.get('initial_buildup_reason') or '—'}）"
            )
        else:
            print(
                f"首次建仓：规则允许但未生成订单（临时权益总仓位上限 {cap_text}；"
                f"原因：{snapshot.get('orders_skipped_reason') or '未满足下单条件'}；"
                f"{snapshot.get('initial_buildup_reason') or '—'}）"
            )
    cash_basis = snapshot.get("cash_basis") or {}
    cash_text = "—" if cash_basis.get("cash") is None else f"{float(cash_basis['cash']):.2f}"
    cash_note = f"，{cash_basis['reason']}" if cash_basis.get("reason") else ""
    print(
        f"现金基准：{cash_text}（来源 {cash_basis.get('source', '—')}，"
        f"账本最新可用日 {cash_basis.get('latest_ledger_date') or '—'}{cash_note}）"
    )
    print(f"再入场：{(snapshot.get('reentry') or {}).get('reason', '—')}")
    allocations = snapshot.get("core_allocations") or {}
    buckets = allocations.get("buckets") or {}
    if buckets:
        print(
            "核心配置："
            + " | ".join(
                f"{buckets[key].get('name', key)} {float(buckets[key].get('target_weight') or 0):.1%}"
                for key in ("a_share_broad", "overseas_broad", "gold_commodity", "defensive")
                if key in buckets
            )
        )
    orders = snapshot.get("orders") or []
    rebalance = snapshot.get("rebalance") or {}
    print(
        f"调仓单：{len(orders)} 笔（卖 {sum(1 for o in orders if o.get('side') == 'sell')} / "
        f"买 {sum(1 for o in orders if o.get('side') == 'buy')}），"
        f"执行日 {rebalance.get('trade_date', '—')}（{rebalance.get('settlement', '—')}，"
        f"来源 {rebalance.get('trade_date_source', '—')}），"
        f"现金 {float(rebalance.get('cash_before') or 0):.2f} → {float(rebalance.get('cash_after') or 0):.2f}"
    )
    if rebalance.get("blocked_reason"):
        print(f"买入阻断：{rebalance['blocked_reason']}")
    if rebalance.get("orders_blocked_reason"):
        print(f"订单阻断：{rebalance['orders_blocked_reason']}")
    for order in orders[:12]:
        print(
            f"  · {order['side']} {order['code']} {order['name']} {order['shares']} 份 @ {order['price']:.3f}"
            f"（金额 {order['notional']:.2f}，费用 {order['fee']:.2f}）"
        )
    for reason in snapshot.get("reasons") or []:
        print(f"  · {reason}")


def cmd_backtest(args: argparse.Namespace) -> dict[str, Any]:
    from compass.services.backtest import publish_backtest

    config = _config(args)
    return publish_backtest(_store(args, keep_runs=config.artifact_runs_keep), config)


def cmd_research(args: argparse.Namespace) -> None:
    what = getattr(args, "what", "bvc")
    # odds-data 只读库/读写 CSV，不建面板也不建库：必须在 _store()/build_panels() 之前分流
    if what == "odds-data":
        from compass.research.odds_data import run_odds_data

        payload = run_odds_data(
            db_path=getattr(args, "db", None) or DB,
            template_dir=getattr(args, "template_dir", None),
            input_dir=getattr(args, "input_dir", None),
            out_dir=getattr(args, "out_dir", None),
            check=bool(getattr(args, "check", False)),
        )
        if _json_output(args):
            _print_json(payload)
        else:
            if payload["templates"]:
                log(f"[数据] 已生成 {len(payload['templates'])} 个模板文件")
            cov = payload["coverage"]
            if cov.get("error"):
                log(f"[数据] {cov['error']}")
            elif cov.get("rows"):
                log("[数据] A 类序列覆盖率：")
                for row in cov["rows"]:
                    log(
                        f"  - {row['key']}: {row['rows']} 行，{row['months']} 个月，"
                        f"{row['first'] or '—'} ~ {row['last'] or '—'}，"
                        f"区间内 {row['coverage_span']:.0%} / 2005 起 {row['coverage_since_baseline']:.0%}"
                    )
            if payload.get("import"):
                log(f"[数据] 已导入 {len(payload['import']['files'])} 个 CSV")
                for warn in payload["import"]["warnings"]:
                    log(f"[数据] 警告：{warn}")
            ready = sum(1 for item in payload["indicators"] if item["computable"])
            log(f"[数据] 指标可用 {ready}/{len(payload['indicators'])}；缺失序列 {len(payload['missing_series'])} 项")
            if payload.get("outputs"):
                log(f"[数据] 已写入 {'、'.join(payload['outputs'])}")
        return

    from compass.engine.panels import build_panels

    store = _store(args)
    config = _config(args)
    panels = build_panels(store, config.raw)
    if what == "erp":
        from compass.research.erp import run_erp_research

        payload = run_erp_research(config, panels)
        log(f"[研究] 已写入 文档/研究/erp_research.md（{len(payload['variants'])} 个变体）")
    elif what == "buckets":
        from compass.research.buckets import run_bucket_research

        payload = run_bucket_research(config, panels)
        log(f"[研究] 已写入 文档/研究/bucket_research.md（{len(payload['variants'])} 个变体）")
    elif what == "odds":
        from compass.research.odds import MODE_ARTICLE, run_odds_research

        mode = str(getattr(args, "mode", None) or "point_in_time")
        data_dir = getattr(args, "data_dir", None)
        freq = str(getattr(args, "freq", None) or "monthly")
        payload = run_odds_research(
            config.raw, panels, store, mode=mode, data_dir=data_dir, freq=freq
        )
        cov = payload["coverage"]
        if mode == MODE_ARTICLE:
            log("[研究] 警告：article_replication 口径使用全样本 P25/P75，含前视偏差，仅作对照")
        log(
            f"[研究] 已写入 文档/研究/odds_research{'' if freq == 'monthly' else '_' + freq}.md"
            f"（口径 {mode}、频率 {freq}；可算 {cov['usable']}/{cov['indicators_total']} 项、"
            f"缺 {cov['missing']} 项，合成覆盖率 {cov['composite_latest']:.0%}）"
        )
    elif what == "odds-proxy":
        from compass.research.odds_proxy import run_odds_proxy_research

        payload = run_odds_proxy_research(config.raw, panels, store)
        log(
            "[研究] 已写入 文档/研究/odds_proxy_research.md"
            f"（代理实验分支，维度覆盖率 {payload['coverage_latest']:.0%}；非复刻结论）"
        )
    else:
        from compass.research.bvc import run_bvc_research

        payload = run_bvc_research(config, panels)
        log(f"[研究] 已写入 文档/研究/bvc_research.md（{len(payload['variants'])} 个变体）")


def cmd_flows(args: argparse.Namespace) -> None:
    from compass.services.flows import fund_industry_view, fund_position_view, margin_view, national_team_view

    refresh_requested = bool(getattr(args, "refresh", False))
    backfill_shares = bool(getattr(args, "backfill_shares", False))
    backfill_history = bool(getattr(args, "backfill_history", False))
    store = _store(args, initialize=refresh_requested or backfill_shares or backfill_history)
    config = _config(args)
    output_log = (lambda message: print(message, file=sys.stderr, flush=True)) if _json_output(args) else log
    refresh_failures: dict[str, str] = {}
    refresh_run_id = ""
    if refresh_requested or backfill_shares or backfill_history:
        # CLI 与 Web 共用同一份刷新编排，force/backfill/sw_benchmark 只是显式参数。
        from compass.services.refresh import refresh_flows

        result = refresh_flows(
            store,
            config,
            force=bool(getattr(args, "force", False)),
            include_sw_benchmark=not bool(getattr(args, "no_sw_benchmark", False)),
            include_refresh=refresh_requested,
            # 回溯半年期只在显式 --refresh 时执行，与历史行为一致；
            # 份额/长历史回补各自独立，不能被日常刷新顺带触发。
            periods=int(getattr(args, "backfill", 0) or 0) if refresh_requested else 0,
            shares=backfill_shares,
            history=backfill_history,
            history_sample=int(getattr(args, "history_sample", 0) or 0) or None,
            log=output_log,
        )
        refresh_failures = result.failures
        refresh_run_id = result.run_id
    mv = margin_view(store)
    nv = national_team_view(store, config)
    fv = fund_position_view(store, config)
    iv = fund_industry_view(store, config)
    if _json_output(args):
        payload: dict[str, Any] = {
            "margin": mv, "national_team": nv, "fund_position": fv, "fund_industry": iv,
        }
        if refresh_failures:
            payload["refresh_failed"] = refresh_failures
        if refresh_run_id:
            payload["refresh_run_id"] = refresh_run_id
        _print_json(payload)
        return
    if mv:
        latest = mv["latest"]

        def show(value: Any, digits: int = 0) -> str:
            return "—" if value is None else f"{float(value):.{digits}f}"

        pct_all = (mv.get("pct_all") or {}).get("balance_ratio")
        print(
            f"[两融] {mv['as_of']}：余额 {show(latest.get('margin_balance'))} 亿元"
            f"（占流通市值 {show(latest.get('balance_ratio'), 2)}%，历史分位 {show(pct_all)}%），"
            f"交易额占比 {show(latest.get('trade_amt_ratio'), 2)}%，维持担保比例 {show(latest.get('avg_guarantee_ratio'))}%，"
            f"参与交易投资者 {show(latest.get('investor_num'))} 人"
        )
    else:
        print("[两融] 暂无数据")
    if nv:
        broad = nv.get("broad") or {}
        net_20d = broad.get("net_20d_yi")
        net_text = "未知（部分价格缺失）" if net_20d is None else f"{net_20d:.1f} 亿元"
        shares = broad.get("shares_yi")
        if not broad:
            shares_text = "缺失（无宽基样本）"
        elif shares is None:
            shares_text = f"缺失（{broad.get('stale_count') or 0} 只份额陈旧）"
        else:
            shares_text = f"{shares:.0f} 亿份"
        stale_note = f"、{broad['stale_count']} 只份额陈旧" if broad.get("stale_count") else ""
        holder_total = nv.get("holders_total") or {}
        period_note = f"（含较早报告期，最早 {holder_total.get('oldest_period')}）" if holder_total.get("mixed_periods") else ""
        missing_codes = nv.get("missing_codes") or []
        missing_note = f"；配置无数据 {len(missing_codes)} 只（{', '.join(missing_codes[:5])}）" if missing_codes else ""
        shares_asof = nv["as_of"].get("shares") or "—"
        print(
            f"[国家队] 份额流代理（非确认持仓）截至 {shares_asof}：宽基合计 {shares_text}，"
            f"近 20 日净申购 {net_text}{stale_note}；"
            f"定期报告确认持仓 {len(nv['holders'])} 只（最新报告期 {nv['as_of']['holders'] or '—'}{period_note}）{missing_note}"
        )
    else:
        print("[国家队] 暂无数据")
    if fv and fv.get("latest"):
        latest_pos = fv["latest"]
        delta = latest_pos.get("delta_pp")
        delta_text = "—" if delta is None else f"{delta:+.2f}pp"
        type_text = "、".join(
            f"{row['label']} {row['stock_pct']:.1f}%" for row in latest_pos.get("by_type") or []
            if row.get("stock_pct") is not None
        )
        print(
            f"[主动权益] {latest_pos['period']}：净资产加权股票仓位 {latest_pos['stock_pct']:.2f}%"
            f"（环比 {delta_text}，历史分位 {latest_pos.get('pct_rank') or '—'}%，"
            f"{latest_pos['fund_count']}/{fv['catalog_count']} 只）；{type_text}"
        )
    else:
        print("[主动权益] 暂无仓位数据")
    if iv and iv.get("latest", {}).get("rows"):
        latest_ind = iv["latest"]
        top = "、".join(
            f"{r['name']} {r['weight_pct']:.1f}%" + ("" if r.get("delta_pp") is None else f"({r['delta_pp']:+.1f}pp)")
            for r in latest_ind["rows"][:6]
        )
        print(f"[行业配置] {latest_ind['period']} 全量口径（{latest_ind['fund_count']} 只）：{top}")
        if iv.get("top10", {}).get("rows"):
            top10 = iv["top10"]
            top10_text = "、".join(f"{r['name']} {r['weight_pct']:.1f}%" for r in top10["rows"][:4])
            print(f"　　　　　 {top10['period']} 前十大口径：{top10_text}")
    else:
        print("[行业配置] 暂无行业配置数据")
    if refresh_failures:
        detail = "；".join(f"{k}: {v}" for k, v in refresh_failures.items())
        print(f"[刷新] 部分失败：{detail}")


def _print_view(view: dict) -> None:
    t = view["totals"]
    print("\n" + "=" * 78)
    print(
        f"实盘总资产 {fmt_money(t['total_assets'])} | 持仓 {fmt_money(t['market_value'])}"
        f" | 现金 {fmt_money(t['cash'])} | 权益仓位 {fmt_pct(t['equity_ratio'], 0)}"
    )
    print(
        f"累计浮盈 {fmt_money(t['pnl'])}（{fmt_pct(t['pnl_pct'])}）"
        f" | 已实现 {fmt_money(t['realized_pnl'])} | 累计费用 {fmt_money(t['fees'])}"
    )
    if not view["positions"]:
        print("当前没有持仓记录。")
    else:
        print("-" * 78)
        print(f"{'标的':<18}{'代码':<8}{'份额':>10}{'成本价':>9}{'现价':>9}{'市值':>11}{'权重':>8}{'盈亏':>11}")
        for p in sorted(view["positions"], key=lambda x: x["value"], reverse=True):
            print(
                f"{p['name'][:16]:<18}{p['code']:<8}{p['shares']:>10.2f}{p['avg_cost']:>9.3f}"
                f"{p['price']:>9.3f}{fmt_money(p['value']):>11}{fmt_pct(p['weight']):>8}{fmt_money(p['pnl']):>11}"
            )
    if view["buckets"]:
        print("-" * 78)
        print(f"{'桶位':<18}{'目标':>8}{'当前':>8}{'偏离':>9}{'动作':>6}{'金额':>11}")
        for b in view["buckets"]:
            print(
                f"{b['name'][:16]:<18}{fmt_pct(b['target']):>8}{fmt_pct(b['current_weight']):>8}"
                f"{fmt_pct(b['deviation']):>9}{b['action']:>6}{fmt_money(b['amount']):>11}"
            )
    if view["advice"]:
        print("-" * 78)
        for line in view["advice"]:
            print(f"  · {line}")
    print("=" * 78)


def cmd_portfolio(args: argparse.Namespace) -> None:
    from compass.services.portfolio import PortfolioService

    action = args.portfolio_cmd
    store = _store(args, initialize=action != "list")
    config = _config(args)
    svc = PortfolioService(store, config)
    from compass.services.queries import Queries

    base_analysis = store.artifacts.get("analysis") or {}
    analysis = Queries(store, config).with_current_profile(base_analysis) if base_analysis else {}

    if action in ("add", "sell"):
        if not args.code or args.shares is None or args.price is None:
            raise SystemExit("用法：portfolio add|sell --code 510300 --shares 10000 --price 4.100 [--fee 5] [--date 2026-12-01]")
        tx = svc.add(
            side="buy" if action == "add" else "sell",
            code=args.code, shares=args.shares, price=args.price, fee=args.fee or 0.0,
            date=args.date, name=args.name or "", market=args.market, bucket=args.bucket or "",
            note=args.note or "",
        )
        print(f"已录入{'买入' if action == 'add' else '卖出'}：{tx['code']} {tx['shares']:g} 份 @ {tx['price']:.3f}")
        return
    if action == "remove":
        if not args.ref:
            raise SystemExit("用法：portfolio remove --id 序号或ID")
        removed = svc.remove(args.ref)
        print(f"已删除：{removed['date']} {removed['side']} {removed['code']} {removed['shares']:g} 份")
        return
    if action == "cash":
        if args.amount is None:
            raise SystemExit("用法：portfolio cash --amount 50000")
        print(f"现金余额已设为 {fmt_money(svc.set_cash(args.amount))}")
        return
    if action == "refresh":
        n = svc.refresh_quotes()
        print(f"持仓行情已刷新 {n} 只")
    _print_view(svc.view(analysis))


def cmd_data(args: argparse.Namespace) -> None:
    from compass.storage import db as db_module
    from compass.storage import export as export_mod

    action = args.data_cmd
    if action == "vacuum":
        result = db_module.vacuum(Path(getattr(args, "db", None) or DB))
        before = result["before_bytes"] / 1024 / 1024
        after = result["after_bytes"] / 1024 / 1024
        print(f"VACUUM 完成：{before:.1f}MB → {after:.1f}MB（回收 {before - after:.1f}MB）")
        return
    if action == "verify":
        result = db_module.verify_database(Path(getattr(args, "db", None) or DB))
        if _json_output(args):
            _print_json(result)
        else:
            print("数据库校验：", "通过" if result["ok"] else "发现问题")
            print(json.dumps(result["checks"], ensure_ascii=False))
        if not result["ok"]:
            raise SystemExit(1)
        return
    if action == "migrate":
        # 直接调用 init_db：先经 _store(initialize=True) 会把迁移与备份做掉，
        # 再调用时只能得到 None 并误报“无需迁移”。
        from compass import SCHEMA_VERSION
        from compass.storage.db import init_db

        backup_path = init_db(
            Path(getattr(args, "db", None) or DB),
            repair=bool(getattr(args, "repair_schema", False)),
        )
        print(f"数据库已是 v{SCHEMA_VERSION}；迁移前备份：{backup_path or '无需迁移'}")
        return
    if action == "retry-failed":
        from compass.services.refresh import retry_failed

        dry_run = bool(getattr(args, "dry_run", False))
        store = _store(args, initialize=not dry_run, require_current=True)
        result = retry_failed(
            store,
            _config(args),
            dataset=getattr(args, "dataset", None),
            dry_run=dry_run,
            log=log,
        )
        if _json_output(args):
            _print_json(result)
            return
        steps = "、".join(result.get("steps") or []) or "无"
        print(f"失败记录 {result['entries']} 条；待补步骤：{steps}")
        for gap in result.get("gaps") or []:
            print(f"- 缺口 {gap['dataset']} 最新期 {gap['target']} 缺 {gap['missing']} 只")
        if result.get("unmatched"):
            print(f"- 未匹配到刷新步骤的失败记录 {len(result['unmatched'])} 类（示例：{result['unmatched'][:3]}）")
        run = result.get("run")
        if run:
            print(f"补齐结果：{run['status']}（run_id={run['run_id']}）")
            for name, status in run["steps"].items():
                print(f"- {name}: {status}")
            if run["failures"]:
                detail = "; ".join(f"{k}: {v}" for k, v in list(run["failures"].items())[:6])
                print(f"仍失败 {len(run['failures'])} 项：{detail}")
        elif result.get("dry_run"):
            print("dry-run：未执行任何联网请求")
        return
    # 查看/质量不迁移且要求当前结构；备份/导出允许旧库，方便迁移前留档。
    readonly_any_version = action in ("backup", "export")
    store = _store(
        args,
        initialize=action not in ("status", "backup", "export", "quality"),
        require_current=not readonly_any_version,
    )
    if action == "backfill-snapshot":
        from compass.sources.market_history import backfill

        result = backfill(
            store,
            years=int(getattr(args, "years", 1) or 1),
            workers=int(getattr(args, "workers", 6) or 6),
            limit=getattr(args, "limit", None),
        )
        if _json_output(args):
            _print_json(result)
        else:
            print(
                f"回补完成：{result['rows']} 行（{result['first']} ~ {result['last']}），"
                f"股票 {result['codes']} 只，失败 {result['failed']} 只"
            )
        return
    if action == "backfill-fund-history":
        from compass.sources import fund_issuance

        result = fund_issuance.backfill_daily_history(
            store,
            workers=int(getattr(args, "workers", 6) or 6),
            rate=float(getattr(args, "rate", 10.0) or 10.0),
        )
        if _json_output(args):
            _print_json(result)
        else:
            print(
                f"基金历史回补完成：{result['rows']} 个成立日，"
                f"{result['first']} ~ {result['last']}，基金 {result['funds']} 只"
            )
        return
    if action == "backfill-margin-history":
        from compass.sources import margin

        count = margin.backfill_pre_2012(store)
        if _json_output(args):
            _print_json({"rows": count})
        else:
            print(f"两融 2010-03 ~ 2012-09 回补完成：{count} 行")
        return
    if action == "prune-runs":
        keep = args.keep if getattr(args, "keep", None) is not None else _config(args).artifact_runs_keep
        result = store.artifacts.prune_runs(keep, dry_run=bool(getattr(args, "dry_run", False)))
        if _json_output(args):
            _print_json(result)
        else:
            verb = "将删除" if result["dry_run"] else "已删除"
            print(f"{verb} {result['deleted']} 条历史产物（每个名称保留最近 {result['keep']} 条，当前 latest 不受影响）")
            for name, item in result["names"].items():
                print(f"- {name}: {item['before']} → {item['after']}")
        return
    if action == "prune-fetch-log":
        result = store.market.prune_fetch_log(
            args.keep,
            dataset=getattr(args, "dataset", None),
            dry_run=bool(getattr(args, "dry_run", False)),
        )
        if _json_output(args):
            _print_json(result)
        else:
            verb = "将删除" if result["dry_run"] else "已删除"
            scope = f"数据集 {result['dataset']}" if result["dataset"] else "全部数据集"
            print(
                f"{verb} {result['deleted']} 条 fetch_log 历史"
                f"（{scope}，每个 dataset+ref 保留最近 {result['keep']} 条）"
            )
            for name, item in result["datasets"].items():
                print(f"- {name}: {item['before']} → {item['after']}")
        return
    if action == "status":
        if _json_output(args):
            _print_json({"datasets": [d.__dict__ for d in store.market.list_datasets()]})
            return
        for d in store.market.list_datasets():
            print(
                f"{d.key:<20} {d.kind:<8} rows={d.rows:<8} refs={d.refs:<4} "
                f"{d.first_date or '—'} → {d.last_date or '—'}  {d.updated_at or '—'}"
            )
        return
    if action == "quality":
        from compass.services.data_quality import assess_data_quality
        result = assess_data_quality(store, _config(args))
        if _json_output(args):
            _print_json(result)
        else:
            print(
                f"分析数据可用(analysis_ready)：{result.get('analysis_ready')}；"
                f"决策输入可用(decision_ready)：{result.get('decision_ready')}；"
                f"问题 {result['issue_count']}（总阻断 {result['blocking_issue_count']}），"
                f"决策阻断 {result.get('decision_blocker_count', len(result.get('blockers', [])))}，"
                f"决策警告 {result.get('decision_warning_count', len(result.get('warnings', [])))}"
            )
            for issue in result["issues"]:
                scope = "决策" if issue.get("consumer") == "decision" else "数据"
                print(
                    f"- [{issue['severity']}/{scope}] {issue['dataset']}/{issue.get('ref') or '-'} "
                    f"{issue['code']}: {issue['message']}"
                )
        return
    if action == "repair-sw":
        from compass.services.data_repair import (
            repair_sw_from_daily,
            repair_sw_imp_proxy,
            sw_missing_months,
        )
        config = _config(args)
        config_codes = {m["ref"].split(":", 1)[1] for b in config.buckets for m in b.get("members", []) if str(m.get("ref", "")).startswith("sw:")}
        # 审计覆盖库内全部申万行业（31 个），而不是只修配置启用的子集。
        present_codes = set(store.market.latest_dates("sw_monthly"))
        codes = sorted(config_codes | present_codes)
        cleaned = None
        if getattr(args, "clean_imp", False):
            cleaned = repair_sw_imp_proxy(store, log=log)
            if not getattr(args, "fill", False):
                result = {"clean_imp": cleaned}
                _print_json(result) if _json_output(args) else print(json.dumps(result, ensure_ascii=False, indent=2))
                return
        issues = sw_missing_months(store, codes)
        if getattr(args, "fill", False):
            written = repair_sw_from_daily(store, issues, log=log)
            remaining = sw_missing_months(store, codes)
            result = {"before": len(issues), "written_rows": written, "remaining": remaining}
        else:
            result = {"issues": issues, "hint": "加 --fill 从申万官方日度月内最后有效值补入缺失字段，不覆盖已有值"}
        if cleaned is not None:
            result["clean_imp"] = cleaned
        _print_json(result) if _json_output(args) else print(json.dumps(result, ensure_ascii=False, indent=2))
        return
    if action == "clean-csindex":
        from compass.services.data_repair import clean_csindex_pseudo_rows

        result = clean_csindex_pseudo_rows(
            store,
            dry_run=bool(getattr(args, "dry_run", False)),
            log=log,
        )
        if _json_output(args):
            _print_json(result)
        else:
            for name, info in result["datasets"].items():
                verb = "将删除" if result["dry_run"] else "已删除"
                print(
                    f"{name}: {verb} {info['deleted_rows']} 行观测"
                    f"（{info['candidate_dates']} 个标的-日期，"
                    f"{info['first_date'] or '—'} ~ {info['last_date'] or '—'}）"
                )
        return
    if action == "repair-meta":
        result = db_module.rebuild_series_meta(store.path)
        _print_json(result) if _json_output(args) else print(json.dumps(result, ensure_ascii=False, indent=2))
        return
    if action == "repair-fund-agg":
        from compass.sources.fund_industry import rebuild_aggregates

        result = rebuild_aggregates(store, _config(args))
        _print_json(result) if _json_output(args) else print(json.dumps(result, ensure_ascii=False, indent=2))
        return
    if action == "backup":
        path = export_mod.backup(store, Path(args.dest) if args.dest else None)
        print(f"备份已生成：{path}")
        return
    if action == "export":
        paths = export_mod.export_csv(store, dataset=args.dataset) if args.format == "csv" else export_mod.export_json(store, name=args.dataset)
        print(f"已导出 {len(paths)} 个文件到 data/exports/")
        return
    if action == "refresh-long":
        from compass.sources.long_history import refresh_long

        print(refresh_long(store, _config(args)))
        return
    raise SystemExit(f"未知 data 子命令：{action}")


def cmd_snapshot(args: argparse.Namespace) -> None:
    """导出供静态 Web 读取的只读数据；不写数据库、不联网。"""
    from compass.services.snapshot import export_snapshot

    result = export_snapshot(
        Path(args.output),
        db_path=getattr(args, "db", None),
        config_path=getattr(args, "config", None),
    )
    _print_json(result)


def cmd_validation(args: argparse.Namespace) -> None:
    """长周期 + 压力测试；结果直接写入 artifacts。"""
    from compass.research import long_window, stress

    config = _config(args)
    store = _store(args, keep_runs=config.artifact_runs_keep)
    for name, module in (("long_backtest", long_window), ("stress_2007", stress)):
        payload = module.main(store, config.raw)
        store.artifacts.put(
            name,
            payload,
            config_version=str(payload.get("config_version", config.version)),
            data_as_of=payload.get("data_as_of"),
            config_hash=str(payload.get("config_hash") or ""),
            engine_version=str(payload.get("engine_version") or ""),
        )


def cmd_baseline_compare(args: argparse.Namespace) -> None:
    from compass.services.baseline_compare import main as compare

    old = Path(args.old)
    if not old.is_file():
        raise ValueError(
            f"找不到冻结基线文件：{old}；请用 --old 指定 v5 的 backtest.json"
            "（同目录的 policy-config.json 可选，用于间接校验策略指纹）"
        )
    result = compare(_store(args), _config(args), old, Path(args.out))
    print(json.dumps({k: v for k, v in result.items() if k != "changed_months"}, ensure_ascii=False, indent=2, default=str))


def cmd_docs(args: argparse.Namespace) -> None:
    from compass.services.reports import generate_docs

    paths = generate_docs(_store(args), _config(args))
    for p in paths:
        print(f"已生成：{p}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="compass", description=f"个人投资罗盘 v{__version__}")
    parser.add_argument("--db", default=None, help="SQLite 路径")
    parser.add_argument("--config", default=None, help="config.json 路径")
    sub = parser.add_subparsers(dest="cmd")

    p = sub.add_parser("web", help="启动本地 Web 工作台")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--no-browser", action="store_true")
    p.set_defaults(func=cmd_web)

    p = sub.add_parser("update", help="刷新数据、重算分析并写入产物")
    p.add_argument("--refresh-quotes", action="store_true")
    p.add_argument("--no-fetch", action="store_true", help="只本地重算，不联网")
    p.add_argument(
        "--backfill",
        action="store_true",
        help="强制重跑赔率历史横截面回补（默认仅在历史缺失时自动执行一次）",
    )
    p.set_defaults(func=cmd_update)

    p = sub.add_parser("all", help="update + backtest + validation")
    p.add_argument("--refresh-quotes", action="store_true")
    p.add_argument("--no-fetch", action="store_true", help="只本地重算，不联网")
    p.add_argument(
        "--backfill",
        action="store_true",
        help="强制重跑赔率历史横截面回补（默认仅在历史缺失时自动执行一次）",
    )
    p.set_defaults(func=cmd_all)

    p = sub.add_parser("check", help="终端查看当前结论")
    p.add_argument("--json", action="store_true")
    p.add_argument("--verify-docs", action="store_true")
    p.set_defaults(func=cmd_check)

    p = sub.add_parser("decide", help="决策层 MVP：核心权益风险预算与赔率分快照（只读）")
    p.add_argument("--json", action="store_true", help="输出 DecisionSnapshot JSON")
    p.add_argument("--as-of", default=None, help="决策日 YYYY-MM-DD（默认取库内核心行情最新日期）")
    p.add_argument("--current-equity", type=float, default=None, help="当前核心权益仓位 0–1（用于再入场/滞回约束）")
    p.add_argument("--policy", default=None, help="决策参数 JSON 路径（默认仓库根 decision_policy.json）")
    p.add_argument(
        "--portfolio-nav",
        default=None,
        help="flow-adjusted 组合净值文件（CSV/JSON：date + nav/value），20% 护栏唯一来源",
    )
    p.add_argument(
        "--opening-cash",
        type=float,
        default=None,
        help="期初现金（交易流水之前）；历史 as_of 未提供时阻断买入，仅允许风险递减卖出",
    )
    p.add_argument(
        "--allow-incomplete",
        action="store_true",
        help="数据质量 decision_ready=false 时仍允许生成订单（默认阻断全部订单）",
    )
    p.set_defaults(func=cmd_decide)

    p = sub.add_parser("backtest", help="运行主回测")
    p.set_defaults(func=cmd_backtest)

    p = sub.add_parser("flows", help="查看/刷新两融与国家队")
    p.add_argument("--refresh", action="store_true", help="在线刷新资金面（默认含申万行业基准权重）")
    p.add_argument("--force", action="store_true", help="忽略增量，全量重抓")
    p.add_argument("--no-sw-benchmark", action="store_true", help="资金面刷新时不更新申万行业基准权重")
    p.add_argument("--backfill", type=int, default=0, help="行业配置回溯的半年期数（如 2）")
    p.add_argument("--backfill-shares", action="store_true", help="按配置起点全量回补 ETF 份额历史（新增配置代码后使用）")
    p.add_argument("--backfill-history", action="store_true", help="长历史：按年回溯固定样本的半年报全量持仓")
    p.add_argument("--history-sample", type=int, default=0, help="长历史样本只数（默认取配置）")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_flows)

    p = sub.add_parser("portfolio", help="实盘持仓")
    psub = p.add_subparsers(dest="portfolio_cmd", required=True)
    for name in ("add", "sell"):
        q = psub.add_parser(name)
        q.add_argument("--code")
        q.add_argument("--market", choices=["sh", "sz", "bj"])
        q.add_argument("--name", default="")
        q.add_argument("--shares", type=float)
        q.add_argument("--price", type=float)
        q.add_argument("--fee", type=float, default=0.0)
        q.add_argument("--date")
        q.add_argument("--bucket", default="")
        q.add_argument("--note", default="")
        q.set_defaults(func=cmd_portfolio)
    q = psub.add_parser("remove")
    q.add_argument("--id", dest="ref")
    q.set_defaults(func=cmd_portfolio)
    q = psub.add_parser("cash")
    q.add_argument("--amount", type=float)
    q.set_defaults(func=cmd_portfolio)
    q = psub.add_parser("list")
    q.set_defaults(func=cmd_portfolio)
    q = psub.add_parser("refresh")
    q.set_defaults(func=cmd_portfolio)

    p = sub.add_parser("data", help="数据状态/备份/导出")
    dsub = p.add_subparsers(dest="data_cmd", required=True)
    q = dsub.add_parser("status")
    q.add_argument("--json", action="store_true")
    q.set_defaults(func=cmd_data)
    q = dsub.add_parser("verify")
    q.add_argument("--json", action="store_true")
    q.set_defaults(func=cmd_data)
    q = dsub.add_parser("migrate", help="初始化/迁移数据库并自动备份")
    q.add_argument(
        "--repair-schema",
        action="store_true",
        help="结构漂移时显式补建缺失表/索引（先自动备份；默认仍阻断）",
    )
    q.set_defaults(func=cmd_data)
    q = dsub.add_parser("quality", help="检查数据新鲜度与缺失")
    q.add_argument("--json", action="store_true")
    q.set_defaults(func=cmd_data)
    q = dsub.add_parser(
        "backfill-snapshot",
        help="回补全市场历史宽度/集中度（逐股日K聚合，只落聚合值）",
    )
    q.add_argument(
        "--years",
        type=int,
        default=1,
        help="回补年数（默认 1；≤4 走新浪 JSONP，>4 走新浪全历史/东财/腾讯轮换，20 年约 15 分钟）",
    )
    q.add_argument("--workers", type=int, default=6, help="并发请求数（默认 6）")
    q.add_argument("--limit", type=int, default=None, help="只处理前 N 只股票（调试/抽样用）")
    q.add_argument("--json", action="store_true")
    q.set_defaults(func=cmd_data)
    q = dsub.add_parser(
        "backfill-fund-history",
        help="回补权益类基金成立日/成立规模全历史（逐只 F10，带断点续跑，约 15-25 分钟）",
    )
    q.add_argument("--workers", type=int, default=6)
    q.add_argument("--rate", type=float, default=10.0, help="每秒请求数上限")
    q.add_argument("--json", action="store_true")
    q.set_defaults(func=cmd_data)
    q = dsub.add_parser(
        "backfill-margin-history",
        help="用交易所公开汇总回补 2010-03 ~ 2012-09 的两融余额",
    )
    q.add_argument("--json", action="store_true")
    q.set_defaults(func=cmd_data)
    q = dsub.add_parser("repair-sw", help="审计/补全申万历史缺失估值字段")
    q.add_argument("--fill", action="store_true")
    q.add_argument(
        "--clean-imp",
        action="store_true",
        help="清理 801950 在 2014-02~2016-12 的 Imp_ 国防军工代理行并修正 series_meta",
    )
    q.add_argument("--json", action="store_true")
    q.set_defaults(func=cmd_data)
    q = dsub.add_parser(
        "clean-csindex",
        help="按确定性规则清理 cs_index/cs_index_long 非交易日伪行（保留 2005-01-01 基期行）",
    )
    q.add_argument("--dry-run", action="store_true")
    q.add_argument("--json", action="store_true")
    q.set_defaults(func=cmd_data)
    q = dsub.add_parser("repair-meta", help="重建可派生的 series_meta 统计")
    q.add_argument("--json", action="store_true")
    q.set_defaults(func=cmd_data)
    q = dsub.add_parser("repair-fund-agg", help="按当前持仓明细重算基金行业配置聚合层")
    q.add_argument("--json", action="store_true")
    q.set_defaults(func=cmd_data)
    q = dsub.add_parser("prune-runs", help="清理 artifact_runs 历史，每个产物名保留最近 N 条")
    q.add_argument(
        "--keep",
        type=int,
        default=None,
        help="保留条数；未传且配置未设置 retention.artifact_runs_per_name 时必填",
    )
    q.add_argument("--dry-run", action="store_true", help="只统计将删除的条数，不删除历史行")
    q.add_argument("--json", action="store_true")
    q.set_defaults(func=cmd_data)
    q = dsub.add_parser(
        "prune-fetch-log",
        help="清理 fetch_log 历史，每个 dataset+ref 保留最近 N 条",
    )
    q.add_argument("--keep", type=int, required=True, help="每个 dataset+ref 保留的条数（≥1）")
    q.add_argument("--dataset", help="只清理指定数据集")
    q.add_argument("--dry-run", action="store_true", help="只统计将删除的条数，不删除历史行")
    q.add_argument("--json", action="store_true")
    q.set_defaults(func=cmd_data)
    q = dsub.add_parser("backup")
    q.add_argument("--dest")
    q.set_defaults(func=cmd_data)
    q = dsub.add_parser("vacuum", help="合并 WAL 并回收数据库碎片")
    q.set_defaults(func=cmd_data)
    q = dsub.add_parser("export")
    q.add_argument("--format", choices=["csv", "json"], default="csv")
    q.add_argument("--dataset")
    q.set_defaults(func=cmd_data)
    q = dsub.add_parser("refresh-long")
    q.set_defaults(func=cmd_data)
    q = dsub.add_parser(
        "retry-failed",
        help="按 fetch_log 失败清单与基金报告期缺口定向重抓（不重跑整轮 update）",
    )
    q.add_argument("--dataset", help="只处理指定数据集（如 fund_positions）")
    q.add_argument("--dry-run", action="store_true", help="只列出将重抓的清单，不联网不写库")
    q.add_argument("--json", action="store_true")
    q.set_defaults(func=cmd_data)

    p = sub.add_parser("baseline-compare", help="逐期比较冻结 v5 与当前回测")
    p.add_argument(
        "--old",
        required=True,
        help="冻结基线 backtest.json 路径（同目录可放 policy-config.json 作为指纹基准）",
    )
    p.add_argument("--out", default="报告/基线对照", help="对照输出目录（默认 报告/基线对照）")
    p.set_defaults(func=cmd_baseline_compare)

    p = sub.add_parser("research", help="受控研究实验（不修改正式配置）")
    p.add_argument(
        "--what",
        choices=["bvc", "erp", "buckets", "odds", "odds-proxy", "odds-data"],
        default="bvc",
    )
    p.add_argument("--json", action="store_true", help="odds-data：以 JSON 输出（便于贴回）")
    p.add_argument("--data-dir", default=None, help="CSV 补数目录（覆盖/补充库内缺失序列）")
    p.add_argument("--template-dir", default=None, help="odds-data：生成空 CSV 模板的目录")
    p.add_argument("--input-dir", default=None, help="odds-data：读取已填好 CSV 的目录")
    p.add_argument("--out-dir", default=None, help="odds-data：覆盖率报告输出目录")
    p.add_argument("--check", action="store_true", help="odds-data：检查数据库内 A 类序列覆盖率")
    # 默认只算时点可用口径；article_replication 必须显式指定，且只作对照
    p.add_argument(
        "--mode",
        choices=["point_in_time", "article_replication"],
        default="point_in_time",
        help="odds 口径：point_in_time（默认，唯一可评估）/ article_replication（含前视偏差，仅对照）",
    )
    p.add_argument(
        "--freq",
        choices=["monthly", "weekly", "daily"],
        default="monthly",
        help="odds 频率：monthly（默认，原文口径）/ weekly / daily（按对应窗口换算）",
    )
    p.set_defaults(func=cmd_research)

    p = sub.add_parser("snapshot", help="导出静态 Web 只读 JSON 快照")
    p.add_argument("--output", required=True, help="快照 JSON 输出目录")
    p.set_defaults(func=cmd_snapshot)

    p = sub.add_parser("validation", help="长周期/压力测试")
    p.set_defaults(func=cmd_validation)

    p = sub.add_parser("docs", help="生成 Markdown/数据说明")
    p.set_defaults(func=cmd_docs)

    return parser


def _silence_sw_tls_warning() -> None:
    """akshare 仅对申万宏源站点关闭证书校验，其 urllib3 警告会刷屏；只屏蔽该主机。"""
    from urllib3.exceptions import InsecureRequestWarning

    warnings.filterwarnings(
        "ignore",
        message=r"Unverified HTTPS request is being made to host 'www\.swsresearch\.com'\.",
        category=InsecureRequestWarning,
    )


def main(argv: list[str] | None = None) -> None:
    _silence_sw_tls_warning()
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "cmd", None):
        args.func = cmd_web
        args.host = "127.0.0.1"
        args.port = 8765
        args.no_browser = False
    try:
        args.func(args)
    except (ConfigError, ValueError, RuntimeError) as exc:
        print(f"[错误] {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
    except (EOFError, KeyboardInterrupt):
        raise SystemExit("\n已取消") from None


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    main()
