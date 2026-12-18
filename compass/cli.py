"""命令行入口：Web、更新、核心决策、核心回测、研究、资金面、持仓与数据维护。"""
from __future__ import annotations

import argparse
import json
import socket
import threading
import warnings
from pathlib import Path
from typing import Any

from compass import SCHEMA_VERSION, __version__
from compass.config import Config, load_config
from compass.paths import DB
from compass.storage.repositories import Store


def log(message: str) -> None:
    print(message, flush=True)


def _config(args: argparse.Namespace) -> Config:
    return load_config(Path(args.config) if getattr(args, "config", None) else None)


def _store(args: argparse.Namespace, *, initialize: bool = False, readonly: bool = False) -> Store:
    path = getattr(args, "db", None) or DB
    store = Store(path, readonly=readonly, concurrent_reads=False)
    if initialize:
        store.init()
    return store


def _json_output(args: argparse.Namespace) -> bool:
    return bool(getattr(args, "json", False))


def _print_json(payload: Any) -> None:
    print(json.dumps(payload, ensure_ascii=False, indent=2, default=str))


def _pct(value: Any, digits: int = 1) -> str:
    if value is None:
        return "—"
    return f"{float(value) * 100:.{digits}f}%"


def _num(value: Any, digits: int = 2) -> str:
    if value is None:
        return "—"
    return f"{float(value):.{digits}f}"


# ---------------- Web ----------------
def cmd_web(args: argparse.Namespace) -> None:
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
    probe_host = "127.0.0.1" if host == "localhost" else host
    socket_family = socket.AF_INET6 if ":" in probe_host else socket.AF_INET
    with socket.socket(socket_family, socket.SOCK_STREAM) as probe:
        probe.settimeout(0.5)
        if probe.connect_ex((probe_host, port)) == 0:
            print(
                f"端口 {port} 已被占用（通常是上一个未退出的罗盘 Web 进程）。"
                "请关闭该进程后重试；使用 一键更新.bat 会自动结束旧服务。"
            )
            raise SystemExit(1)
    url = f"http://{host}:{port}"
    if not getattr(args, "no_browser", False):
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    print(f"个人投资罗盘 v{__version__}：{url}（Ctrl+C 退出）")
    uvicorn.run(app, host=host, port=port, log_level="warning")


# ---------------- 更新 ----------------
def cmd_update(args: argparse.Namespace) -> dict[str, Any]:
    from compass.services.update import run_update

    config = _config(args)
    store = _store(args, initialize=True)
    if getattr(args, "refresh_quotes", False):
        from compass.sources.quotes import refresh_portfolio_quotes

        count = refresh_portfolio_quotes(store)
        log(f"[行情] 刷新 {count} 只")
    result = run_update(
        store,
        config,
        fetch=not getattr(args, "no_fetch", False),
        force=bool(getattr(args, "force", False)),
        backfill=bool(getattr(args, "backfill", False)),
        log=log,
    )
    return result


def cmd_all(args: argparse.Namespace) -> None:
    cmd_update(args)
    cmd_decision_backtest(args)
    cmd_docs(args)


# ---------------- 核心决策 ----------------
def _print_decision(snapshot: dict[str, Any]) -> None:
    print("=" * 72)
    print(f"核心决策  as_of={snapshot.get('as_of')}  目标 {_pct(snapshot.get('equity_target'))}  执行目标 {_pct(snapshot.get('execution_target'))}")
    conf = snapshot.get("confidence")
    conf_score = conf.get("score") if isinstance(conf, dict) else conf
    print(
        f"风险分数 {_num(snapshot.get('risk_score'), 3)}（覆盖率 {_pct(snapshot.get('signal_coverage'), 0)}，"
        f"置信度 {_num(conf_score, 2)}）"
    )
    print(
        f"当前权益 {_pct(snapshot.get('current_equity'))}  组合回撤 {_pct(snapshot.get('drawdown'))}"
        f"  护栏 {(snapshot.get('guardrail') or {}).get('status')} / {(snapshot.get('guardrail') or {}).get('name')}"
    )
    print("-" * 72)
    for key, item in (snapshot.get("signals") or {}).items():
        print(f"  {key:<10} 权重 {_pct(item.get('weight'), 0):>4} 分数 {_num(item.get('score'), 3):>6} 状态 {item.get('status')}")
    print("-" * 72)
    alloc = snapshot.get("core_allocations") or {}
    for bucket_id, meta in (alloc.get("buckets") or {}).items():
        print(
            f"  {meta.get('name', bucket_id):<12} 目标 {_pct(meta.get('target_weight')):>6}"
            f"  当前 {_pct(meta.get('current_weight')):>6}  差额 {_num(meta.get('delta_amount'))}"
        )
    print("-" * 72)
    orders = snapshot.get("orders") or []
    if orders:
        for order in orders:
            print(
                f"  {order.get('side'):<4} {order.get('code')} {order.get('name', ''):<12} "
                f"{order.get('shares')} 份 @ {order.get('price')} ≈ {_num(order.get('notional'))} 费 {_num(order.get('fee'))}"
            )
    else:
        print("  无建议单")
    if snapshot.get("orders_skipped_reason"):
        print(f"  跳过说明：{snapshot.get('orders_skipped_reason')}")
    print("=" * 72)


def cmd_check(args: argparse.Namespace) -> None:
    from compass.services.decision import cached_decision_snapshot

    store = _store(args, readonly=True)
    config = _config(args)
    snapshot = cached_decision_snapshot(store, as_of=getattr(args, "as_of", None), config=config.raw)
    if _json_output(args):
        _print_json(snapshot)
    else:
        _print_decision(snapshot)


def cmd_decision(args: argparse.Namespace) -> None:
    from compass.services.decision import build_decision_snapshot
    from compass.services.update import persist_decision

    store = _store(args, initialize=bool(getattr(args, "persist", False)))
    config = _config(args)
    quality = None
    if getattr(args, "persist", False):
        from compass.services.data_quality import assess_data_quality

        quality = assess_data_quality(store, config)
    snapshot = build_decision_snapshot(
        store,
        as_of=getattr(args, "as_of", None),
        config=config.raw,
        data_quality=quality,
    )
    if getattr(args, "persist", False):
        summary = persist_decision(store, config, snapshot, quality or {})
        snapshot["run_id"] = summary["run_id"]
    if _json_output(args):
        _print_json(snapshot)
    else:
        _print_decision(snapshot)


# ---------------- 核心回测 ----------------
def cmd_decision_backtest(args: argparse.Namespace) -> None:
    from compass.services.decision_backtest import run_and_publish_backtest

    store = _store(args, initialize=True)
    config = _config(args)
    payload = run_and_publish_backtest(
        store,
        config,
        save=not getattr(args, "no_save", False),
        start=getattr(args, "start", None),
        end=getattr(args, "end", None),
        progress=log if not _json_output(args) else None,
    )
    if _json_output(args):
        _print_json(payload)
        return
    print("=" * 72)
    print(f"核心回测 {payload['start']} ~ {payload['end']}  run #{payload.get('run_id')}")
    print(f"全样本 / 设计期 / 验证期（硬线：最大回撤 ≤ {_pct(payload['constraints']['max_drawdown_limit'], 0)}）")
    for seg, label in (("full", "全样本"), ("design", "设计期"), ("validation", "验证期")):
        m = payload["metrics"][seg]
        print(
            f"  {label:<4} CAGR {_pct(m.get('cagr')):>7}  波动 {_pct(m.get('vol')):>7}  "
            f"Sharpe {_num(m.get('sharpe')):>5}  最大回撤 {_pct(m.get('max_drawdown')):>7}  "
            f"平均权益 {_pct(m.get('avg_equity_weight')):>6}"
        )
    for key in ("csi300", "bond", "static_30_70", "static_50_50", "sixty_forty"):
        bench = (payload.get("benchmarks") or {}).get(key)
        if not bench:
            continue
        m = bench["metrics"]["full"]
        print(f"  {bench['name']:<26} CAGR {_pct(m.get('cagr')):>7}  最大回撤 {_pct(m.get('max_drawdown')):>7}")
    print(
        f"成交 {payload['stats']['trades']} 笔  费用 {payload['stats']['total_fees']}  "
        f"年化换手 {payload['stats']['annual_turnover']}  护栏月份 {payload['stats']['guardrail_active_months']}  "
        f"再入场 {payload['stats']['reentry_count']} 次"
    )
    print(f"生门：{'通过' if payload['constraints']['gate_passed'] else '未通过'}  {payload['constraints']['gate_failures']}")
    print("=" * 72)


# ---------------- 建议层 ----------------
def cmd_advisory(args: argparse.Namespace) -> None:
    from compass.services.advisory import cached_advisory_snapshot

    store = _store(args, readonly=True)
    config = _config(args)
    payload = cached_advisory_snapshot(store, as_of=getattr(args, "as_of", None), config=config.raw)
    if _json_output(args):
        _print_json(payload)
        return
    summary = payload.get("summary") or {}
    print(f"建议层 as_of={payload.get('as_of')}  共 {summary.get('total', 0)} 项（关注 {summary.get('attention', 0)} / 观察 {summary.get('observe', 0)} / 暂不关注 {summary.get('not_now', 0)} / 数据不足 {summary.get('insufficient', 0)}）")
    print("说明：建议层只给研究建议，不给权重、不生成订单、不进核心回测。")
    for item in payload.get("items") or []:
        exposure = item.get("exposure") or {}
        primary = (item.get("vehicle") or {}).get("primary") or {}
        print(
            f"  {exposure.get('name', ''):<12} {item.get('stance', ''):<5} 分数 {_num(item.get('score'), 3):>6} "
            f"覆盖 {_pct(item.get('coverage'), 0):>4} ETF {primary.get('code', '—')}"
        )


# ---------------- 资金面 ----------------
def cmd_flows(args: argparse.Namespace) -> None:
    from compass.services.queries import Queries
    from compass.services.refresh import refresh_flows

    config = _config(args)
    store = _store(args, initialize=bool(getattr(args, "refresh", False)))
    if getattr(args, "refresh", False):
        result = refresh_flows(store, config, force=bool(getattr(args, "force", False)), log=log)
        log(f"[资金面] 状态 {result.status}，失败 {len(result.failures)} 项")
    queries = Queries(store, config)
    payload = queries.flows(trend_range=getattr(args, "range", "3y"), granularity=getattr(args, "granularity", "week"))
    if _json_output(args):
        _print_json(payload)
        return
    for item in payload.get("summary") or []:
        print(f"  {item['label']:<16} {item['value']:<16} {item['note']}")


# ---------------- 持仓 ----------------
def cmd_portfolio(args: argparse.Namespace) -> None:
    from compass.services.holdings import build_holdings_view

    config = _config(args)
    action = getattr(args, "portfolio_command", "list")
    store = _store(args, initialize=action in ("add", "remove", "cash", "refresh", "flow-add"), readonly=False)
    service = store.portfolio
    if action == "add":
        from compass.domain import ledger

        pf = ledger.portfolio_from_rows([tx.to_dict() for tx in service.transactions()], service.cash())
        tx = ledger.add_transaction(
            pf,
            config.raw,
            side=args.side,
            code=args.code,
            shares=args.shares,
            price=args.price,
            fee=args.fee,
            date=args.date,
            name=args.name,
            market=args.market,
            bucket="",
            note=args.note,
        )
        from compass.domain.serialization import now_str
        from compass.domain.types import Transaction

        store.portfolio.add(Transaction(**tx, created_at=now_str()))
        log(f"已录入：{tx['side']} {tx['code']} {tx['shares']} 份 @ {tx['price']}")
    elif action == "remove":
        removed = service.remove_transaction(args.ref, config.raw)
        log(f"已删除交易：{removed.get('id')}")
    elif action == "cash":
        value = service.set_cash(args.amount)
        log(f"现金已更新：{value:.2f}")
    elif action == "refresh":
        from compass.sources.quotes import refresh_portfolio_quotes

        count = refresh_portfolio_quotes(store)
        log(f"已刷新行情 {count} 只")
    elif action == "flow-add":
        created = service.add_flow(args.date, args.amount, args.note)
        log(f"已记录外部资金流：{created}")
    view = build_holdings_view(store, config)
    if _json_output(args):
        _print_json(view)
        return
    if action == "flows":
        for flow in view.get("flows") or []:
            print(f"  {flow['date']} {flow['amount']:+.2f} {flow['note']}")
        return
    print(
        f"总资产 {_num(view.get('total_assets'))}  现金 {_num(view.get('cash'))}  "
        f"权益 {_pct(view.get('equity_weight'))}  目标 {_pct(view.get('equity_target'))}  "
        f"组合回撤 {_pct(view.get('drawdown'))}"
    )
    for item in view.get("holdings") or []:
        print(
            f"  [{item.get('classification')}] {item.get('code')} {item.get('name', ''):<12} "
            f"{item.get('shares'):g} 份  市值 {_num(item.get('value'))}  目标 {_pct(item.get('target_weight'))}"
        )
    for tx in view.get("transactions") or []:
        print(f"  TX {tx['date']} {tx['side']} {tx['code']} {tx['shares']:g} @ {tx['price']}")


# ---------------- 数据维护 ----------------
def cmd_data(args: argparse.Namespace) -> None:
    from compass.paths import SNAPSHOTS
    from compass.services.data_quality import assess_data_quality
    from compass.services.data_service import DataService
    from compass.sources import long_history

    what = args.data_command
    config = _config(args)
    if what == "migrate":
        store = _store(args, initialize=False)
        backup = store.init()
        if _json_output(args) or True:
            _print_json({"ok": True, "schema_version": SCHEMA_VERSION, "backup": str(backup) if backup else None})
        return
    store = _store(args, initialize=False, readonly=what in ("status", "verify", "quality", "export"))
    service = DataService(store)
    if what == "status":
        from compass.services.data_service import database_version

        infos = store.market.list_datasets()
        payload = {
            "db": str(store.path),
            "bytes": store.path.stat().st_size if store.path.exists() else 0,
            "schema_version": database_version(store.path),
            "datasets": len(infos),
            "observations": sum(item.rows for item in infos),
            "latest": max((item.last_date or "" for item in infos), default=None),
        }
        _print_json(payload)
    elif what == "verify":
        payload = service.verify(quick=False, immutable=True)
        _print_json(payload)
        if not payload.get("ok"):
            raise SystemExit(1)
    elif what == "quality":
        payload = assess_data_quality(store, config)
        if _json_output(args):
            _print_json(payload)
        else:
            print(f"decision_ready={payload['decision_ready']} status={payload['decision_status']} blockers={payload['decision_blocker_count']} warnings={payload['decision_warning_count']}")
            for issue in payload.get("blockers") or []:
                print(f"  BLOCK {issue.get('dataset')}/{issue.get('code')}: {issue.get('message')}")
            for issue in (payload.get("warnings") or [])[:10]:
                print(f"  WARN  {issue.get('dataset')}/{issue.get('code')}: {issue.get('message')}")
    elif what == "repair-meta":
        _print_json(service.rebuild_series_meta())
    elif what == "backup":
        dest = Path(args.dest) if getattr(args, "dest", None) else SNAPSHOTS / f"compass-manual-{__import__('datetime').datetime.now():%Y%m%d-%H%M%S}.db"
        path = service.backup(dest)
        _print_json({"path": str(path), "bytes": path.stat().st_size})
    elif what == "vacuum":
        _print_json(service.vacuum())
    elif what == "export":
        paths = service.export_csv(None, getattr(args, "dataset", None))
        _print_json({"paths": [str(p) for p in paths], "count": len(paths)})
    elif what == "refresh-long":
        _print_json(long_history.refresh_long(store, config))
    elif what == "repair-fund-agg":
        from compass.sources import fund_industry

        _print_json(fund_industry.rebuild_aggregates(store, config))
    elif what == "retry-failed":
        from compass.services.refresh import retry_failed

        payload = retry_failed(store, config, dataset=getattr(args, "dataset", None), dry_run=bool(getattr(args, "dry_run", False)), log=log)
        _print_json(payload)
    elif what == "prune-fetch-log":
        payload = service.prune_fetch_log(int(args.keep), dataset=getattr(args, "dataset", None), dry_run=bool(getattr(args, "dry_run", False)))
        _print_json(payload)
    else:
        raise SystemExit(f"未知 data 子命令：{what}")


# ---------------- 研究 ----------------
def cmd_research(args: argparse.Namespace) -> None:
    what = args.what
    if what == "odds-data":
        from compass.research.odds_data import run_odds_data

        payload = run_odds_data(
            db_path=getattr(args, "db", None) or DB,
            template_dir=getattr(args, "template_dir", None),
            input_dir=getattr(args, "input_dir", None),
            out_dir=getattr(args, "out_dir", None),
            check=bool(getattr(args, "check", False)),
        )
        _print_json(payload)
        return
    from compass.research.panels import build_panels

    config = _config(args)
    store = _store(args, readonly=True)
    panels = build_panels(store, config.raw)
    if what == "odds":
        from compass.research.odds import run_odds_research

        payload = run_odds_research(
            config.raw,
            panels,
            store,
            mode=getattr(args, "mode", "point_in_time"),
            data_dir=getattr(args, "data_dir", None),
            freq=getattr(args, "freq", "monthly"),
        )
        log(f"[研究] 已写入 文档/研究/odds_research{'' if getattr(args, 'freq', 'monthly') == 'monthly' else '_' + getattr(args, 'freq', 'monthly')}.md")
    else:
        from compass.research.odds_proxy import run_odds_proxy_research

        payload = run_odds_proxy_research(config.raw, panels, store)
        log("[研究] 已写入 文档/研究/odds_proxy_research.md")
    if _json_output(args):
        _print_json(payload)


# ---------------- 文档 ----------------
def cmd_docs(args: argparse.Namespace) -> None:
    from compass.services.docs import write_dataset_doc

    config = _config(args)
    store = _store(args, readonly=True)
    path = write_dataset_doc(store, config)
    log(f"[文档] 已生成 {path}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="compass", description=f"个人投资罗盘 v{__version__}（核心决策 + 建议层 + 核心回测）")
    parser.add_argument("--db", default=None, help="数据库路径（默认 data/compass.db）")
    parser.add_argument("--config", default=None, help="configs 目录路径（默认 ./configs）")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("web", aliases=["serve"], help="启动本地 Web 工作台")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--no-browser", action="store_true")
    p.set_defaults(func=cmd_web)

    p = sub.add_parser("update", help="刷新数据并生成核心决策快照")
    p.add_argument("--no-fetch", action="store_true", help="不联网，仅用本地数据重算决策")
    p.add_argument("--force", action="store_true")
    p.add_argument("--backfill", action="store_true")
    p.add_argument("--refresh-quotes", action="store_true")
    p.set_defaults(func=cmd_update)

    p = sub.add_parser("all", help="update + 核心回测 + 文档")
    p.add_argument("--no-fetch", action="store_true")
    p.add_argument("--force", action="store_true")
    p.add_argument("--backfill", action="store_true")
    p.add_argument("--refresh-quotes", action="store_true")
    p.add_argument("--start", default=None)
    p.add_argument("--end", default=None)
    p.add_argument("--no-save", action="store_true")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_all)

    p = sub.add_parser("check", help="终端查看当前核心决策")
    p.add_argument("--as-of", default=None)
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_check)

    p = sub.add_parser("decision", aliases=["decide"], help="生成核心决策快照（只读；--persist 写入决策日志）")
    p.add_argument("--as-of", default=None)
    p.add_argument("--persist", action="store_true")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_decision)

    p = sub.add_parser("backtest", aliases=["decision-backtest"], help="运行核心层回测并写入回测日志")
    p.add_argument("--start", default=None)
    p.add_argument("--end", default=None)
    p.add_argument("--no-save", action="store_true")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_decision_backtest)

    p = sub.add_parser("advisory", help="建议层只读视图（行业/主题/风格建议卡，无权重无订单）")
    p.add_argument("--as-of", default=None)
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_advisory)

    p = sub.add_parser("flows", help="查看/刷新两融、国家队 ETF 与主动基金研究视图")
    p.add_argument("--range", choices=["1y", "3y", "5y", "all"], default="3y")
    p.add_argument("--granularity", choices=["day", "week", "month"], default="week")
    p.add_argument("--refresh", action="store_true")
    p.add_argument("--force", action="store_true")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_flows)

    p = sub.add_parser("portfolio", help="实盘持仓与交易账本")
    psub = p.add_subparsers(dest="portfolio_command", required=True)
    q = psub.add_parser("add")
    q.add_argument("--side", choices=["buy", "sell"], required=True)
    q.add_argument("--code", required=True)
    q.add_argument("--shares", type=float, required=True)
    q.add_argument("--price", type=float, required=True)
    q.add_argument("--fee", type=float, default=0.0)
    q.add_argument("--date", default=None)
    q.add_argument("--name", default="")
    q.add_argument("--market", default=None)
    q.add_argument("--note", default="")
    q.add_argument("--json", action="store_true")
    q.set_defaults(func=cmd_portfolio)
    q = psub.add_parser("remove")
    q.add_argument("--ref", required=True)
    q.add_argument("--json", action="store_true")
    q.set_defaults(func=cmd_portfolio)
    q = psub.add_parser("cash")
    q.add_argument("--amount", type=float, required=True)
    q.add_argument("--json", action="store_true")
    q.set_defaults(func=cmd_portfolio)
    q = psub.add_parser("list")
    q.add_argument("--json", action="store_true")
    q.set_defaults(func=cmd_portfolio)
    q = psub.add_parser("refresh")
    q.add_argument("--json", action="store_true")
    q.set_defaults(func=cmd_portfolio)
    q = psub.add_parser("flow-add")
    q.add_argument("--date", required=True)
    q.add_argument("--amount", type=float, required=True)
    q.add_argument("--note", default="")
    q.set_defaults(func=cmd_portfolio)
    q = psub.add_parser("flows")
    q.add_argument("--json", action="store_true")
    q.set_defaults(func=cmd_portfolio)

    p = sub.add_parser("data", help="数据状态/校验/迁移/备份/维护")
    dsub = p.add_subparsers(dest="data_command", required=True)
    q = dsub.add_parser("status")
    q.add_argument("--json", action="store_true")
    q.set_defaults(func=cmd_data)
    q = dsub.add_parser("verify")
    q.add_argument("--json", action="store_true")
    q.set_defaults(func=cmd_data)
    q = dsub.add_parser("migrate", help="初始化/迁移数据库并自动备份")
    q.add_argument("--json", action="store_true")
    q.set_defaults(func=cmd_data)
    q = dsub.add_parser("quality")
    q.add_argument("--json", action="store_true")
    q.set_defaults(func=cmd_data)
    q = dsub.add_parser("repair-meta")
    q.add_argument("--json", action="store_true")
    q.set_defaults(func=cmd_data)
    q = dsub.add_parser("repair-fund-agg")
    q.add_argument("--json", action="store_true")
    q.set_defaults(func=cmd_data)
    q = dsub.add_parser("backup")
    q.add_argument("--dest")
    q.set_defaults(func=cmd_data)
    q = dsub.add_parser("vacuum")
    q.set_defaults(func=cmd_data)
    q = dsub.add_parser("export")
    q.add_argument("--dataset")
    q.set_defaults(func=cmd_data)
    q = dsub.add_parser("refresh-long")
    q.set_defaults(func=cmd_data)
    q = dsub.add_parser("retry-failed")
    q.add_argument("--dataset")
    q.add_argument("--dry-run", action="store_true")
    q.add_argument("--json", action="store_true")
    q.set_defaults(func=cmd_data)
    q = dsub.add_parser("prune-fetch-log")
    q.add_argument("--keep", type=int, required=True)
    q.add_argument("--dataset")
    q.add_argument("--dry-run", action="store_true")
    q.add_argument("--json", action="store_true")
    q.set_defaults(func=cmd_data)

    p = sub.add_parser("research", help="离线研究（不修改正式配置）")
    p.add_argument("--what", choices=["odds", "odds-proxy", "odds-data"], default="odds")
    p.add_argument("--json", action="store_true")
    p.add_argument("--data-dir", default=None)
    p.add_argument("--template-dir", default=None)
    p.add_argument("--input-dir", default=None)
    p.add_argument("--out-dir", default=None)
    p.add_argument("--check", action="store_true")
    p.add_argument("--mode", choices=["point_in_time", "article_replication"], default="point_in_time")
    p.add_argument("--freq", choices=["monthly", "weekly", "daily"], default="monthly")
    p.set_defaults(func=cmd_research)

    p = sub.add_parser("docs", help="生成 数据集说明.md")
    p.set_defaults(func=cmd_docs)
    return parser


def _silence_sw_tls_warning() -> None:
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
    args.func(args)


if __name__ == "__main__":
    main()
