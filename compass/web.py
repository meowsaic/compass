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
from compass.config import ConfigError, policy_fingerprint
from compass.contracts import API_ROUTES, RouteContext
from compass.domain.decision.policy import PolicyError
from compass.domain.ledger import PortfolioError
from compass.paths import ROOT
from compass.services.tasks import TaskManager
from compass.storage import db as db_module
from compass.storage.export import backup as backup_db
from compass.storage.export import export_csv, export_json

log = logging.getLogger(__name__)
DIST = ROOT / "web" / "dist"

_VERIFY_CACHE: dict[tuple, dict] = {}


def _cached_verify(path, store=None) -> dict:
    """页面首屏用 quick_check + 缓存；显式 verify 仍执行完整 integrity_check。

    缓存键包含主库与 WAL 的 data_stamp 和程序版本：任何写入或升级都会失效，
    磁盘缓存跨进程复用同一校验结论，不会读旧快照。
    """
    from compass.services.frame_cache import cached_frame

    key = (str(path), *db_module.data_stamp(path), __version__, "quick")
    hit = _VERIFY_CACHE.get(key)
    if hit is not None:
        return {**hit, "cached": True}

    def build() -> dict:
        # 后台刷新可能正在写库：按 WAL 快照校验，而不是假设主库文件不变。
        return db_module.verify_database(path, quick=True, immutable=False)

    if store is not None:
        result = cached_frame(("verify_database", "quick"), store, build)
    else:
        result = build()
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
            snapshot=False,
            latest_task=_latest_analysis_task,
            verify=lambda: _cached_verify(context.store.path, context.store),
        )

    @app.get("/api/health")
    def health():
        return API_ROUTES["/api/health"](_route_context())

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
        return API_ROUTES["/api/overview"](_route_context())

    @app.get("/api/config")
    def config():
        return API_ROUTES["/api/config"](_route_context())

    @app.put("/api/config/profile")
    def update_profile(payload: ProfileInput):
        context.config.save_profile(payload.capital, payload.monthly)
        return {"profile": context.config.profile, "policy_hash": policy_fingerprint(context.config.raw)}

    @app.get("/api/industries")
    def industries():
        return API_ROUTES["/api/industries"](_route_context())

    @app.get("/api/flows")
    def flows(range: Literal["1y", "3y", "5y", "all"] = "3y", granularity: Literal["day", "week", "month"] = "week"):
        return API_ROUTES["/api/flows"](_route_context(), range=range, granularity=granularity)

    @app.get("/api/industry-position")
    def industry_position():
        return API_ROUTES["/api/industry-position"](_route_context())

    @app.get("/api/decision")
    def decision(as_of: str | None = None):
        # 只读计算完整决策快照；策略仅使用服务端默认 decision_policy.json，
        # 不接受请求方传入任意 policy 路径。
        if as_of is not None:
            import pandas as pd

            try:
                parsed = pd.Timestamp(as_of)
            except Exception:  # noqa: BLE001 - 非法日期统一映射为 400 invalid_input
                parsed = None
            if parsed is None or pd.isna(parsed):
                return JSONResponse(
                    status_code=400,
                    content={
                        "error": {
                            "code": "invalid_input",
                            "message": f"as_of 不是可解析日期：{as_of}",
                        }
                    },
                )
        return API_ROUTES["/api/decision"](_route_context(), as_of=as_of)

    @app.get("/api/decision-snapshots")
    def decision_snapshots(limit: int = 12):
        return API_ROUTES["/api/decision-snapshots"](_route_context(), limit=limit)

    @app.get("/api/advisory")
    def advisory(as_of: str | None = None):
        # 建议层独立只读链路：只给研究建议，不生成订单、不占核心权重、不进核心回测。
        from compass.services.advisory import parse_as_of

        if as_of is not None:
            try:
                parse_as_of(as_of)
            except ValueError as exc:
                return JSONResponse(
                    status_code=400,
                    content={"error": {"code": "invalid_input", "message": str(exc)}},
                )
        return API_ROUTES["/api/advisory"](_route_context(), as_of=as_of)

    @app.get("/api/source-health")
    def source_health():
        return API_ROUTES["/api/source-health"](_route_context())

    @app.get("/api/backtest")
    def backtest():
        return API_ROUTES["/api/backtest"](_route_context())

    @app.get("/api/portfolio")
    def portfolio():
        return API_ROUTES["/api/portfolio"](_route_context())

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
        return API_ROUTES["/api/data"](_route_context())

    @app.post("/api/data/verify")
    def verify_database():
        return db_module.verify_database(context.store.path, immutable=False)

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
            from compass.services.backtest import publish_backtest

            payload = publish_backtest(context.store, context.config)
            return {"end": payload.get("end"), "choice": payload.get("choice")}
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
            }
            if result.failures:
                payload["message"] = "部分资金数据刷新失败，缓存仍可使用"
            else:
                payload["message"] = "资金面刷新完成"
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
        """未知 API 必须返回 JSON 404，不能落进 SPA 的 200 HTML。"""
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
                # 入口文件必须每次回源，否则浏览器会继续加载旧版构建。
                return FileResponse(index, headers={"Cache-Control": "no-cache"})
            return {"name": "个人投资罗盘 API", "web_build": False}
    else:
        @app.get("/", include_in_schema=False)
        def root():
            return {"name": "个人投资罗盘 API", "web_build": False, "hint": "前端尚未构建；可先访问 /api/health"}

    return app
