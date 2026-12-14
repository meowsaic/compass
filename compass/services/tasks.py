"""本地后台任务注册表：线程执行、单写任务、状态与有限日志。"""
from __future__ import annotations

import threading
import traceback
import uuid
from collections.abc import Callable
from datetime import datetime
from typing import Any


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


class TaskManager:
    MAX_TASKS = 60

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._tasks: dict[str, dict[str, Any]] = {}
        self._thread: threading.Thread | None = None

    def list(self) -> list[dict[str, Any]]:
        with self._lock:
            return [self._public(t) for t in sorted(self._tasks.values(), key=lambda x: x["created_at"], reverse=True)]

    def get(self, task_id: str) -> dict[str, Any] | None:
        with self._lock:
            task = self._tasks.get(task_id)
            return self._public(task) if task else None

    @staticmethod
    def _public(task: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in task.items() if k != "_worker"}

    def running(self) -> bool:
        with self._lock:
            return any(t["status"] in {"queued", "running"} for t in self._tasks.values())

    def submit(self, kind: str, fn: Callable[[Callable[[str], None]], Any]) -> dict[str, Any]:
        with self._lock:
            if self.running():
                raise RuntimeError("已有后台任务正在执行，请等待完成")
            task_id = uuid.uuid4().hex[:12]
            task: dict[str, Any] = {
                "id": task_id,
                "kind": kind,
                "status": "queued",
                "message": "等待执行",
                "created_at": _now(),
                "started_at": None,
                "finished_at": None,
                "error": None,
                "result": None,
                "logs": [],
            }
            self._tasks[task_id] = task
            if len(self._tasks) > self.MAX_TASKS:
                finished = sorted(
                    (t for t in self._tasks.values() if t["status"] not in {"queued", "running"}),
                    key=lambda t: t["created_at"],
                )
                for old in finished[: max(0, len(self._tasks) - self.MAX_TASKS)]:
                    self._tasks.pop(old["id"], None)
            thread = threading.Thread(target=self._run, args=(task, fn), name=f"compass-{kind}", daemon=True)
            task["_worker"] = thread
            self._thread = thread
            thread.start()
            return self._public(task)

    def _run(self, task: dict[str, Any], fn: Callable[[Callable[[str], None]], Any]) -> None:
        def log(message: str) -> None:
            with self._lock:
                task["logs"].append({"at": _now(), "message": str(message)[-1000:]})
                task["logs"] = task["logs"][-300:]
                task["message"] = str(message)[-300:]

        with self._lock:
            task["status"] = "running"
            task["started_at"] = _now()
            task["message"] = "开始执行"
        try:
            result = fn(log)
            with self._lock:
                result_dict = result if isinstance(result, dict) else {"summary": str(result)}
                partial = result_dict.get("status") == "partial"
                task["status"] = "partial" if partial else "completed"
                task["result"] = result_dict
                task["message"] = "部分数据源失败，已使用可用缓存完成" if partial else "执行完成"
                task["finished_at"] = _now()
        except Exception as exc:  # noqa: BLE001
            with self._lock:
                task["status"] = "failed"
                task["error"] = {"type": type(exc).__name__, "message": str(exc)[:1000]}
                task["message"] = f"失败：{exc}"[:300]
                task["finished_at"] = _now()
            log(traceback.format_exc(limit=8))
