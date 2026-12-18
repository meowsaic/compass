"""本地 Web API 与构建后的前端静态资源。"""
from __future__ import annotations

import logging
import uuid
from datetime import datetime
from typing import Literal

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from compass import __version__
from compass.application import AppContext
from compass.config import ConfigError
from compass.contracts import API_ROUTES, RouteContext, data_summary_payload
from compass.domain.advisory.policy import AdvisoryPolicyError
from compass.domain.decision.policy import PolicyError
from compass.domain.ledger import PortfolioError
from compass.paths import ROOT
from compass.services.data_service import data_stamp, verify_database
from compass.services.holdings import build_holdings_view
from compass.services.tasks import TaskManager

log = logging.getLogger(__name__)
DIST = ROOT / "web" / "dist"

_VERIFY_CACHE: dict[tuple, dict] = {}


def _cached_verify(path, store=None) -> dict:
    key = (str(path), *data_stamp(path), __version__, "quick")
    hit = _VERIFY_CACHE.get(key)
    if hit is not None:
        return {**hit, "cached": True}
    result = verify_database(path, quick=True, immutable=False)
    _VERIFY_CACHE.clear()
    _VERIFY_CACHE[key] = result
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


class FlowInput(BaseModel):
    date: str
    amount: float
    note: str = ""


class FeedbackInput(BaseModel):
    run_id: int
    order_id: str
    action: Literal["executed", "partial", "skipped", "deferred"]
    reason: str = ""


class DecisionGenerateInput(BaseModel):
    as_of: str | None = None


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
    @app.exception_handler(PolicyError)
    @app.exception_handler(AdvisoryPolicyError)
    async def value_error_handler(request: Request, exc: ValueError):
        return JSONResponse(status_code=400, content={"error": {"code": "invalid_input", "message": str(exc)}})

    @app.exception_handler(Exception)
    async def unexpected_handler(request: Request, exc: Exception):
        error_id = uuid.uuid4().hex[:10]
        log.exception("Unhandled API error %s", error_id)
        return JSONResponse(status_code=500, content={"error": {"code": "internal_error", "message": "服务执行失败，请查看本地日志", "error_id": error_id}})

    def _route_context() -> RouteContext:
        return RouteContext(
            store=context.store,
            config=context.config,
            queries=context.queries,
            verify=lambda: _cached_verify(context.db_path, context.store),
            data=context.data,
        )

    def _parse_as_of(as_of: str | None) -> JSONResponse | None:
        if as_of is None:
            return None
        import pandas as pd

        try:
            parsed = pd.Timestamp(as_of)
        except Exception:  # noqa: BLE001
            parsed = None
        if parsed is None or pd.isna(parsed):
            return JSONResponse(
                status_code=400,
                content={"error": {"code": "invalid_input", "message": f"as_of 不是可解析日期：{as_of}"}},
            )
        return None

    @app.get("/api/health")
    def health():
        return API_ROUTES["/api/health"](_route_context())

    @app.get("/api/config")
    def config():
        return API_ROUTES["/api/config"](_route_context())

    @app.put("/api/config/profile")
    def update_profile(payload: ProfileInput):
        context.config.save_profile(payload.capital, payload.monthly)
        return {"profile": context.config.profile, "policy_hash": context.config.policy_hash}

    @app.get("/api/decision")
    def decision(as_of: str | None = None):
        bad = _parse_as_of(as_of)
        if bad is not None:
            return bad
        return API_ROUTES["/api/decision"](_route_context(), as_of=as_of)

    @app.post("/api/decision/generate")
    def generate_decision(payload: DecisionGenerateInput | None = None):
        as_of = payload.as_of if payload is not None else None
        bad = _parse_as_of(as_of)
        if bad is not None:
            return bad
        from compass.services.decision import build_decision_snapshot
        from compass.services.update import persist_decision

        quality = context.queries.quality()
        snapshot = build_decision_snapshot(
            context.store, as_of=as_of, config=context.config.raw, data_quality=quality
        )
        summary = persist_decision(context.store, context.config, snapshot, quality)
        return {"summary": summary, "decision": snapshot}

    @app.get("/api/decision/history")
    def decision_history(limit: int = 12):
        return API_ROUTES["/api/decision/history"](_route_context(), limit=limit)

    @app.get("/api/decision/signal-history")
    def decision_signal_history(months: int = 24, as_of: str | None = None):
        bad = _parse_as_of(as_of)
        if bad is not None:
            return bad
        from compass.services.decision import SIGNAL_HISTORY_MAX_MONTHS, SIGNAL_HISTORY_MIN_MONTHS

        if months < SIGNAL_HISTORY_MIN_MONTHS or months > SIGNAL_HISTORY_MAX_MONTHS:
            return JSONResponse(
                status_code=400,
                content={
                    "error": {
                        "code": "invalid_input",
                        "message": f"months 必须在 {SIGNAL_HISTORY_MIN_MONTHS}–{SIGNAL_HISTORY_MAX_MONTHS} 之间",
                    }
                },
            )
        return API_ROUTES["/api/decision/signal-history"](_route_context(), months=months, as_of=as_of)

    @app.get("/api/decision/feedback")
    def decision_feedback(run_id: int | None = None, limit: int = 100):
        return {"feedback": context.store.decisions.feedback(run_id=run_id, limit=limit)}

    @app.post("/api/decision/feedback")
    def add_decision_feedback(payload: FeedbackInput):
        return context.store.decisions.add_feedback(payload.run_id, payload.order_id, payload.action, payload.reason)

    @app.get("/api/advisory")
    def advisory(as_of: str | None = None):
        from compass.services.advisory import parse_as_of

        if as_of is not None:
            try:
                parse_as_of(as_of)
            except ValueError as exc:
                return JSONResponse(status_code=400, content={"error": {"code": "invalid_input", "message": str(exc)}})
        return API_ROUTES["/api/advisory"](_route_context(), as_of=as_of)

    @app.get("/api/flows")
    def flows(range: Literal["1y", "3y", "5y", "all"] = "3y", granularity: Literal["day", "week", "month"] = "week"):
        return API_ROUTES["/api/flows"](_route_context(), range=range, granularity=granularity)

    @app.get("/api/industry-position")
    def industry_position():
        return API_ROUTES["/api/industry-position"](_route_context())

    @app.get("/api/holdings")
    def holdings(as_of: str | None = None):
        bad = _parse_as_of(as_of)
        if bad is not None:
            return bad
        return API_ROUTES["/api/holdings"](_route_context(), as_of=as_of)

    @app.post("/api/portfolio/transactions")
    def add_transaction(payload: TransactionInput):
        tx = context.portfolio.add(**payload.model_dump())
        return {"transaction": tx, "holdings": build_holdings_view(context.store, context.config)}

    @app.delete("/api/portfolio/transactions/{ref}")
    def remove_transaction(ref: str):
        removed = context.portfolio.remove(ref)
        return {"removed": removed, "holdings": build_holdings_view(context.store, context.config)}

    @app.put("/api/portfolio/cash")
    def set_cash(payload: CashInput):
        value = context.portfolio.set_cash(payload.amount)
        return {
            "cash": value,
            "has_account": True,
            "holdings": build_holdings_view(context.store, context.config),
        }

    @app.get("/api/portfolio/flows")
    def portfolio_flows():
        return {"flows": context.portfolio.flows()}

    @app.post("/api/portfolio/flows")
    def add_portfolio_flow(payload: FlowInput):
        created = context.portfolio.add_flow(payload.date, payload.amount, payload.note)
        return {"flow": created, "flows": context.portfolio.flows()}

    @app.delete("/api/portfolio/flows/{flow_id}")
    def delete_portfolio_flow(flow_id: int):
        removed = context.portfolio.delete_flow(flow_id)
        return {"removed": bool(removed), "flows": context.portfolio.flows()}

    @app.get("/api/backtest")
    def backtest():
        return API_ROUTES["/api/backtest"](_route_context())

    @app.get("/api/source-health")
    def source_health():
        return API_ROUTES["/api/source-health"](_route_context())

    @app.get("/api/data")
    def data_quality():
        return API_ROUTES["/api/data"](_route_context())

    @app.get("/api/data/summary")
    def data_summary():
        return data_summary_payload(_route_context())

    @app.post("/api/data/verify")
    def verify_database_endpoint():
        return context.data.verify(immutable=False)

    @app.post("/api/data/backup")
    def create_backup():
        target = context.db_path.parent / "snapshots" / f"compass-{datetime.now():%Y%m%d-%H%M%S}.db"
        path = context.data.backup(target)
        return {"path": str(path), "bytes": path.stat().st_size}

    @app.post("/api/data/export")
    def export_data():
        target = context.db_path.parent / "exports"
        paths = context.data.export_csv(target)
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
    def run_update_task():
        def job(log):
            from compass.services.update import run_update

            result = run_update(context.store, context.config, fetch=True, log=log)
            return result

        return submit("update", job)

    @app.post("/api/tasks/recalculate")
    def recalculate():
        def job(log):
            from compass.services.update import run_update

            result = run_update(context.store, context.config, fetch=False, log=log)
            return result

        return submit("recalculate", job)

    @app.post("/api/tasks/backtest")
    def run_backtest():
        def job(log):
            from compass.services.decision_backtest import run_and_publish_backtest

            payload = run_and_publish_backtest(context.store, context.config, progress=log)
            return {
                "run_id": payload.get("run_id"),
                "status": payload["constraints"]["gate_passed"],
                "max_drawdown": payload["metrics"]["full"]["max_drawdown"],
                "cagr": payload["metrics"]["full"]["cagr"],
            }

        return submit("backtest", job)

    @app.post("/api/tasks/flows")
    def refresh_flows():
        def job(log):
            from compass.services.refresh import refresh_flows as run_refresh

            result = run_refresh(context.store, context.config, log=log)
            payload = {
                "status": "partial" if result.failures else "completed",
                "failed": result.failures,
                "counts": result.counts,
                "run_id": result.run_id,
                "message": "部分资金数据刷新失败，缓存仍可使用" if result.failures else "资金面刷新完成",
            }
            return payload

        return submit("flows", job)

    @app.post("/api/tasks/quotes")
    def refresh_quotes():
        def job(log):
            count = context.portfolio.refresh_quotes()
            return {"count": count}

        return submit("quotes", job)

    @app.api_route(
        "/api",
        methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS", "HEAD"],
        include_in_schema=False,
    )
    @app.api_route(
        "/api/{path:path}",
        methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS", "HEAD"],
        include_in_schema=False,
    )
    def unknown_api(path: str = ""):
        return JSONResponse(
            status_code=404,
            content={"error": {"code": "not_found", "message": f"未知接口：/api/{path}"}},
        )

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
                return FileResponse(index, headers={"Cache-Control": "no-cache"})
            return {"name": "个人投资罗盘 API", "web_build": False}
    else:
        @app.get("/", include_in_schema=False)
        def root():
            return {"name": "个人投资罗盘 API", "web_build": False, "hint": "前端尚未构建；可先访问 /api/health"}

    return app
