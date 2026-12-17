"""Web 只读接口基准：冷/热延迟、SQL 查询数与可对比的 JSON 快照。

用法：
    python scripts/bench_api.py --runs 5
    python scripts/bench_api.py --runs 3 --save-json /tmp/before.json

冷测：每个样本前清空进程内缓存、artifact payload 缓存与磁盘视图缓存
（``data/cache``），模拟首次请求；热测：同一进程同一 AppContext 连续请求。
SQL 计数通过包装 ``sqlite3.connect`` 安装 trace 回调，按请求统计语句数。
"""
from __future__ import annotations

import argparse
import json
import shutil
import socket
import sqlite3
import statistics
import threading
import time
import urllib.parse
import urllib.request
from pathlib import Path

ENDPOINTS = [
    "/api/decision",
    "/api/decision?as_of=2025-12-31",
    "/api/advisory",
    "/api/data",
    "/api/overview",
    "/api/flows",
    "/api/industry-position",
    "/api/decision-snapshots",
]

# /api/national-team 并不存在（返回 JSON 404）；国家队数据由 /api/flows 的
# national_team 字段提供，因此按实际路由测 /api/flows。

_TRACE_LOCK = threading.Lock()
_TRACE_ACTIVE = threading.Event()
_TRACE_ROWS: list[str] = []
_ORIG_CONNECT = sqlite3.connect


def _install_sql_trace() -> None:
    def traced_connect(*args, **kwargs):
        conn = _ORIG_CONNECT(*args, **kwargs)

        def callback(statement: str) -> None:
            if _TRACE_ACTIVE.is_set():
                with _TRACE_LOCK:
                    _TRACE_ROWS.append(str(statement))

        conn.set_trace_callback(callback)
        return conn

    sqlite3.connect = traced_connect  # type: ignore[assignment]


def _start_trace() -> None:
    with _TRACE_LOCK:
        _TRACE_ROWS.clear()
    _TRACE_ACTIVE.set()


def _stop_trace() -> dict[str, int]:
    _TRACE_ACTIVE.clear()
    with _TRACE_LOCK:
        rows = list(_TRACE_ROWS)
    selects = [row for row in rows if row.lstrip().upper().startswith(("SELECT", "WITH"))]
    return {"sql_total": len(rows), "sql_select": len(selects)}


def _clear_caches(context, remove_disk: bool) -> None:
    from compass import web as web_module
    from compass.domain.advisory import signals
    from compass.services import frame_cache
    from compass.storage import repositories

    frame_cache._FRAME_CACHE.clear()
    repositories._PAYLOAD_CACHE.clear()
    web_module._VERIFY_CACHE.clear()
    signals._CALENDAR_CACHE.clear()
    context.queries._cache.clear()
    if remove_disk:
        shutil.rmtree(Path(context.store.path).parent / "cache", ignore_errors=True)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _serve(context, port: int):
    import uvicorn

    from compass.web import create_app

    app = create_app(context)
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.time() + 20
    while time.time() < deadline:
        if server.started:
            return server, thread
        time.sleep(0.05)
    raise RuntimeError("uvicorn 启动超时")


def _get(url: str) -> tuple[int, int, dict]:
    with urllib.request.urlopen(url, timeout=180) as response:
        body = response.read()
        return response.status, len(body), json.loads(body)


def _percentile(values: list[float], pct: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    index = (len(ordered) - 1) * pct
    lower = int(index)
    upper = min(lower + 1, len(ordered) - 1)
    weight = index - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def _measure(base: str, endpoint: str, runs: int, cold: bool, context) -> dict:
    timings: list[float] = []
    sql_samples: list[dict[str, int]] = []
    status = 0
    size = 0
    for _ in range(runs):
        if cold:
            _clear_caches(context, remove_disk=True)
        _start_trace()
        started = time.perf_counter()
        status, size, _payload = _get(base + endpoint)
        elapsed = (time.perf_counter() - started) * 1000
        sql = _stop_trace()
        timings.append(elapsed)
        sql_samples.append(sql)
    return {
        "status": status,
        "bytes": size,
        "p50_ms": round(statistics.median(timings), 2),
        "p95_ms": round(_percentile(timings, 0.95), 2),
        "min_ms": round(min(timings), 2),
        "max_ms": round(max(timings), 2),
        "sql_total": int(statistics.median(s["sql_total"] for s in sql_samples)),
        "sql_select": int(statistics.median(s["sql_select"] for s in sql_samples)),
    }


def _save_payloads(base: str, context, output: Path) -> None:
    payloads = {}
    for endpoint in ENDPOINTS:
        _clear_caches(context, remove_disk=True)
        status, _size, payload = _get(base + endpoint)
        if status != 200:
            raise RuntimeError(f"{endpoint} 返回 {status}")
        payloads[endpoint] = payload
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payloads, ensure_ascii=False, indent=1), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", default=None, help="SQLite 数据库路径（默认 data/compass.db）")
    parser.add_argument("--config", default=None, help="配置文件路径（默认 config.json）")
    parser.add_argument("--runs", type=int, default=3, help="每项冷/热样本数")
    parser.add_argument("--endpoints", nargs="*", default=ENDPOINTS)
    parser.add_argument("--save-json", default=None, help="保存各接口 JSON 响应，便于前后对比")
    parser.add_argument("--no-cold", action="store_true", help="跳过冷测")
    parser.add_argument("--no-hot", action="store_true", help="跳过热测")
    args = parser.parse_args()

    _install_sql_trace()
    from compass.application import AppContext

    context = AppContext.open(args.db, args.config)
    port = _free_port()
    server, thread = _serve(context, port)
    base = f"http://127.0.0.1:{port}"
    try:
        results: dict[str, dict] = {}
        for endpoint in args.endpoints:
            entry: dict[str, dict] = {}
            if not args.no_cold:
                entry["cold"] = _measure(base, endpoint, max(1, args.runs), True, context)
            if not args.no_hot:
                entry["hot"] = _measure(base, endpoint, max(1, args.runs), False, context)
            results[endpoint] = entry
        print(json.dumps(results, ensure_ascii=False, indent=2))
        if args.save_json:
            # 保存快照时必须回到冷态，避免读取到此前请求的缓存对象。
            _save_payloads(base, context, Path(args.save_json))
    finally:
        server.should_exit = True
        thread.join(timeout=10)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
