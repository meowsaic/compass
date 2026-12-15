"""本地 Web API 与构建后的前端静态资源。"""
from __future__ import annotations

import logging
import time
import uuid
from datetime import datetime
from typing import Literal

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from compass import SCHEMA_VERSION, __version__
from compass.application import AppContext
from compass.config import ConfigError, policy_fingerprint
from compass.domain.ledger import PortfolioError
from compass.paths import ROOT
from compass.services.tasks import TaskManager
from compass.storage import db as db_module
from compass.storage.export import backup as backup_db
from compass.storage.export import export_csv, export_json

log = logging.getLogger(__name__)
DIST = ROOT / "web" / "dist"

_VERIFY_CACHE: dict[tuple[str, int, int], tuple[float, dict]] = {}
_VERIFY_TTL_SECONDS = 300


def _cached_verify(path) -> dict:
    """页面首屏用 quick_check + 5 分钟缓存；显式 verify 仍执行完整 integrity_check。"""
    stat = path.stat()
    key = (str(path), stat.st_mtime_ns, stat.st_size, "quick")
    hit = _VERIFY_CACHE.get(key)
    if hit and time.time() - hit[0] < _VERIFY_TTL_SECONDS:
        return {**hit[1], "cached": True}
    result = db_module.verify_database(path, quick=True)
    _VERIFY_CACHE.clear()
    _VERIFY_CACHE[key] = (time.time(), result)
    return {**result, "cached": False}


class ProfileInput(BaseModel):
    capital: float = Field(ge=0)
    monthly: float = Field(ge=0)


class TransactionInput(BaseModel):
    side: Literal["buy", "sell"]
    code: str
    shares: float = Field(gt=0)
    price: float = Field(ge=0)
    fee: float = Field(default=0, ge=0)
    date: str | None = None
    name: str = ""
    market: Literal["sh", "sz", "bj"] | None = None
    bucket: str = ""
    note: str = ""


class CashInput(BaseModel):
    amount: float = Field(ge=0)


def create_app(context: AppContext, *, allowed_hosts: set[str] | None = None) -> FastAPI:
    app = FastAPI(title="个人投资罗盘", version=__version__, docs_url=None, redoc_url=None, openapi_url=None)
    app.state.context = context
    app.state.tasks = TaskManager()
    hosts = allowed_hosts or {"127.0.0.1", "localhost", "::1", "testserver"}

    @app.middleware("http")
    async def local_security(request: Request, call_next):
        host = (request.headers.get("host") or "").split(":")[0].strip("[]").lower()
        if host and host not in hosts:
            return JSONResponse(status_code=400, content={"error": {"code": "invalid_host", "message": "仅允许本地 Host"}})
        if request.method in {"POST", "PUT", "PATCH", "DELETE"} and request.url.path.startswith("/api/"):
            if request.headers.get("x-compass-request") != "1":
                return JSONResponse(status_code=403, content={"error": {"code": "missing_request_header", "message": "本地写请求缺少校验头"}})
            origin = request.headers.get("origin")
            if origin:
                expected = f"{request.url.scheme}://{request.headers.get('host')}"
                if origin.rstrip("/") != expected.rstrip("/"):
                    return JSONResponse(status_code=403, content={"error": {"code": "cross_origin_denied", "message": "拒绝跨来源写请求"}})
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
            "img-src 'self' data:; connect-src 'self'; font-src 'self' data:"
        )
        return response

    @app.exception_handler(RequestValidationError)
    async def validation_handler(request: Request, exc: RequestValidationError):
        return JSONResponse(status_code=422, content={"error": {"code": "validation_error", "message": "输入不合法", "details": exc.errors()}})

    @app.exception_handler(PortfolioError)
    @app.exception_handler(ConfigError)
    async def value_error_handler(request: Request, exc: ValueError):
        return JSONResponse(status_code=400, content={"error": {"code": "invalid_input", "message": str(exc)}})

    @app.exception_handler(Exception)
    async def unexpected_handler(request: Request, exc: Exception):
        error_id = uuid.uuid4().hex[:10]
        log.exception("Unhandled API error %s", error_id)
        return JSONResponse(status_code=500, content={"error": {"code": "internal_error", "message": "服务执行失败，请查看本地日志", "error_id": error_id}})

    @app.get("/api/health")
    def health():
        return {"ok": True, "version": __version__, "schema_version": SCHEMA_VERSION}

    def _latest_analysis_task() -> dict | None:
        """最近一次产出分析的任务状态；失败时页面据此提示“仍是上一轮结论”。"""
        for item in app.state.tasks.list():
            if item.get("kind") in ("update", "recalculate"):
                return {
                    key: item.get(key)
                    for key in ("id", "kind", "status", "message", "created_at", "finished_at", "error")
                }
        return None

    @app.get("/api/overview")
    def overview():
        analysis = context.queries.analysis()
        quality = context.queries.quality()
        info = context.store.artifacts.info("analysis")
        return {
            "analysis": analysis,
            "portfolio": context.queries.portfolio_view(analysis),
            "freshness": context.queries.freshness(),
            "quality": {k: quality[k] for k in ("checked_at", "decision_ready", "status", "issue_count", "blocking_issue_count", "issues")},
            "config_hash": policy_fingerprint(context.config.raw),
            # 任务失败不会改动 artifact：页面必须显式看到“这是上一轮结论”，
            # 否则重算失败后仪表盘仍像刚更新过一样展示旧数字。
            "analysis_status": {
                "task": _latest_analysis_task(),
                "artifact_generated_at": info.generated_at if info else None,
            },
        }

    @app.get("/api/config")
    def config():
        return {"config": context.config.raw, "policy_hash": policy_fingerprint(context.config.raw)}

    @app.put("/api/config/profile")
    def update_profile(payload: ProfileInput):
        context.config.save_profile(payload.capital, payload.monthly)
        return {"profile": context.config.profile, "policy_hash": policy_fingerprint(context.config.raw)}

    @app.get("/api/industries")
    def industries():
        analysis = context.queries.analysis()
        return {"industries": analysis.get("industries", []), "indices": analysis.get("indices", []), "ai_assets": analysis.get("ai_assets", []), "as_of": analysis.get("as_of")}

    @app.get("/api/flows")
    def flows(range: Literal["1y", "3y", "5y", "all"] = "3y", granularity: Literal["day", "week", "month"] = "week"):
        return context.queries.flows(trend_range=range, granularity=granularity)

    @app.get("/api/industry-position")
    def industry_position():
        from compass.services.flows import fund_industry_view

        return fund_industry_view(context.store, context.config)

    @app.get("/api/decision-snapshots")
    def decision_snapshots(limit: int = 12):
        return context.queries.decision_snapshots(limit=max(1, min(60, limit)))

    @app.get("/api/source-health")
    def source_health():
        return context.queries.source_health()

    @app.get("/api/backtest")
    def backtest():
        store = context.store
        return {
            "backtest": store.artifacts.get("backtest") or {},
            "info": store.artifacts.info("backtest"),
            "history": store.artifacts.history("backtest", 10),
            "config_hash": policy_fingerprint(context.config.raw),
            "engine_version": __version__,
        }

    @app.get("/api/portfolio")
    def portfolio():
        view = context.queries.portfolio_view()
        view["transactions"] = [tx.to_dict() for tx in context.store.portfolio.transactions()]
        view["has_account"] = context.store.portfolio.has_account()
        return view

    @app.post("/api/portfolio/transactions")
    def add_transaction(payload: TransactionInput):
        tx = context.portfolio.add(**payload.model_dump())
        return {"transaction": tx, "portfolio": context.queries.portfolio_view()}

    @app.delete("/api/portfolio/transactions/{ref}")
    def remove_transaction(ref: str):
        removed = context.portfolio.remove(ref)
        return {"removed": removed, "portfolio": context.queries.portfolio_view()}

    @app.put("/api/portfolio/cash")
    def set_cash(payload: CashInput):
        value = context.portfolio.set_cash(payload.amount)
        return {"cash": value, "has_account": True, "portfolio": context.queries.portfolio_view()}

    @app.get("/api/data")
    def data_quality():
        quality = context.queries.quality()
        return {
            **quality,
            "fetch_log": context.store.market.fetch_log(100),
            "artifacts": [a.__dict__ for a in context.store.artifacts.list()],
            "verification": _cached_verify(context.store.path),
        }

    @app.post("/api/data/verify")
    def verify_database():
        return db_module.verify_database(context.store.path)

    @app.post("/api/data/backup")
    def create_backup():
        target = context.store.path.parent / "snapshots" / f"compass-{datetime.now():%Y%m%d-%H%M%S}.db"
        path = backup_db(context.store, target)
        return {"path": str(path), "bytes": path.stat().st_size}

    @app.post("/api/data/export")
    def export_data():
        target = context.store.path.parent / "exports"
        paths = export_csv(context.store, target) + export_json(context.store, target)
        return {"paths": [str(p) for p in paths], "count": len(paths)}

    @app.get("/api/tasks")
    def tasks():
        return {"tasks": app.state.tasks.list()}

    @app.get("/api/tasks/{task_id}")
    def task(task_id: str):
        result = app.state.tasks.get(task_id)
        if not result:
            return JSONResponse(status_code=404, content={"error": {"code": "not_found", "message": "任务不存在"}})
        return result

    def submit(kind: str, fn):
        try:
            return app.state.tasks.submit(kind, fn)
        except RuntimeError as exc:
            return JSONResponse(status_code=409, content={"error": {"code": "task_running", "message": str(exc)}})

    @app.post("/api/tasks/update")
    def run_update():
        def job(log):
            from compass.services.update import run_update
            result = run_update(context.store, context.config, fetch=True, log=log)
            refresh = result.get("refresh") or {}
            return {"status": refresh.get("status"), "sources": refresh.get("sources"), "erp": result.get("erp"), "equity_target": result.get("equity_target")}
        return submit("update", job)

    @app.post("/api/tasks/recalculate")
    def recalculate():
        def job(log):
            from compass.services.update import run_update
            result = run_update(context.store, context.config, fetch=False, log=log)
            return {"status": "completed", "erp": result.get("erp"), "equity_target": result.get("equity_target")}
        return submit("recalculate", job)

    @app.post("/api/tasks/backtest")
    def run_backtest():
        def job(log):
            from compass.engine.backtest import main
            payload = main(context.store, context.config)
            return {"end": payload.get("end"), "choice": payload.get("choice")}
        return submit("backtest", job)

    @app.post("/api/tasks/flows")
    def refresh_flows():
        def job(log):
            from compass.sources import etf_universe, fund_industry, fund_position, margin, national_team, sw_benchmark

            failed: dict[str, str] = {}

            def record(dataset: str, failures: dict[str, str]) -> None:
                """与 CLI 的 refresh_core 一致：每个源都写 fetch_log，source_health 才可信。"""
                if failures:
                    detail = "；".join(f"{k}: {v}" for k, v in failures.items())
                    context.store.market.log_fetch(dataset, "", "failed", detail[:200])
                else:
                    context.store.market.log_fetch(dataset, "", "ok")

            try:
                margin.fetch_margin(context.store)
            except Exception as exc:  # noqa: BLE001
                # 两融失败不能拖垮国家队刷新：两个独立来源，一个失败仍是 partial。
                failed["margin"] = f"{type(exc).__name__}: {str(exc)[:200]}"
                record("margin", {"fetch": failed["margin"]})
                log(f"[两融] 刷新失败：{failed['margin']}")
            else:
                record("margin", {})
            # 国家队内部已按数据集写 fetch_log，这里按源再记一条与 CLI 对齐的汇总。
            result = national_team.refresh(context.store, context.config)
            nt_failed = result.get("failed") or {}
            failed.update(nt_failed)
            record("national_team", nt_failed)
            counts = result.get("counts")
            universe = etf_universe.refresh(context.store, context.config)
            counts["universe"] = universe.get("counts")
            universe_failed = universe.get("failed") or {}
            failed.update({f"universe.{k}": v for k, v in universe_failed.items()})
            record("etf_universe", universe_failed)
            # 季度数据：无新报告期时仅补新基金，耗时约 1 秒；季报披露后触发一次全量。
            positions = fund_position.refresh(context.store, context.config)
            counts["fund_position"] = positions.get("counts")
            position_failed = positions.get("failed") or {}
            failed.update({f"fund_position.{k}": v for k, v in position_failed.items()})
            record("fund_position", position_failed)
            industries = fund_industry.refresh(context.store, context.config)
            counts["fund_industry"] = industries.get("counts")
            industry_failed = industries.get("failed") or {}
            failed.update({f"fund_industry.{k}": v for k, v in industry_failed.items()})
            record("fund_industry", industry_failed)
            # 基准权重每月才变一次，20 天内直接跳过，不影响本次刷新耗时。
            benchmark = sw_benchmark.refresh(context.store)
            counts["sw_benchmark"] = benchmark.get("counts")
            benchmark_failed = benchmark.get("failed") or {}
            failed.update({f"sw_benchmark.{k}": v for k, v in benchmark_failed.items()})
            record("sw_benchmark", benchmark_failed)
            if failed:
                return {"status": "partial", "failed": failed, "counts": counts, "message": "部分资金数据刷新失败，缓存仍可使用"}
            return {"status": "completed", "counts": counts, "message": "资金面刷新完成"}
        return submit("flows", job)

    @app.post("/api/tasks/quotes")
    def refresh_quotes():
        def job(log):
            count = context.portfolio.refresh_quotes()
            return {"count": count}
        return submit("quotes", job)

    if DIST.exists():
        from fastapi.staticfiles import StaticFiles

        app.mount("/assets", StaticFiles(directory=DIST / "assets"), name="assets")

        @app.get("/{path:path}", include_in_schema=False)
        def spa(path: str):
            candidate = (DIST / path).resolve() if path else DIST / "index.html"
            if DIST.resolve() in candidate.parents and candidate.is_file() and candidate.name != "index.html":
                return FileResponse(candidate)
            index = DIST / "index.html"
            if index.exists():
                # 入口文件必须每次回源，否则浏览器会继续加载旧版构建。
                return FileResponse(index, headers={"Cache-Control": "no-cache"})
            return {"name": "个人投资罗盘 API", "web_build": False}
    else:
        @app.get("/", include_in_schema=False)
        def root():
            return {"name": "个人投资罗盘 API", "web_build": False, "hint": "前端尚未构建；可先访问 /api/health"}

    return app
