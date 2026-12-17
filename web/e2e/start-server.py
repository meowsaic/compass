"""Playwright E2E 启动器：用正式库/配置的临时副本启动 Web，不写正式文件。

缺少 data/compass.db 时启动一个只回答 /api/health 的占位服务，让 Playwright
正常进入并由测试显式 skip，而不是让 webServer 启动失败后静默/误报。
"""
from __future__ import annotations

import atexit
import json
import os
import shutil
import signal
import sqlite3
import subprocess
import sys
import tempfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PORT = int(os.environ.get("COMPASS_E2E_PORT", "8766"))
FORMAL_DB = Path(os.environ.get("COMPASS_E2E_DB") or ROOT / "data" / "compass.db").resolve()
CONFIGS = Path(os.environ.get("COMPASS_E2E_CONFIGS") or ROOT / "configs").resolve()


def _copy_database(src: Path, dst: Path) -> None:
    """用 SQLite 备份 API 复制一致快照（包含 WAL 中已提交的数据）。"""
    source = sqlite3.connect(f"{src.as_uri()}?mode=ro", uri=True)
    target = sqlite3.connect(str(dst))
    try:
        source.backup(target)
    finally:
        target.close()
        source.close()


def _serve_stub(reason: str) -> None:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler 约定
            if self.path.split("?", 1)[0] == "/api/health":
                self._json(200, {"ok": False, "e2e": "skipped", "reason": reason})
            else:
                self._json(503, {"error": {"code": "e2e_unavailable", "message": reason}})

        def _json(self, status: int, payload: dict) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, fmt: str, *args) -> None:
            return

    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()


def main() -> int:
    if not FORMAL_DB.exists():
        reason = f"缺少 {FORMAL_DB}；请先运行 python -m compass update。E2E 将标记为 skip。"
        print(f"[e2e] {reason}", file=sys.stderr, flush=True)
        _serve_stub(reason)
        return 0
    if not CONFIGS.is_dir():
        print(f"[e2e] 缺少配置目录 {CONFIGS}，无法启动 E2E 服务", file=sys.stderr, flush=True)
        return 1

    work = Path(tempfile.mkdtemp(prefix="compass-e2e-"))
    atexit.register(shutil.rmtree, work, True)
    db_copy = work / "compass.db"
    config_copy = work / "configs"
    _copy_database(FORMAL_DB, db_copy)
    shutil.copytree(CONFIGS, config_copy)

    cmd = [
        sys.executable,
        "-m",
        "compass",
        "--db",
        str(db_copy),
        "--config",
        str(config_copy),
        "web",
        "--no-browser",
        "--port",
        str(PORT),
    ]
    print("[e2e] " + " ".join(cmd), file=sys.stderr, flush=True)
    proc = subprocess.Popen(cmd, cwd=str(ROOT), env={**os.environ, "PYTHONUTF8": "1"})

    def stop(_signum, _frame) -> None:
        proc.terminate()
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    return proc.wait()


if __name__ == "__main__":
    raise SystemExit(main())
