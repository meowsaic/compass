"""统一日志：CLI 与研究报告直接打印。"""
from __future__ import annotations


def log(msg: str) -> None:
    print(msg, flush=True)
