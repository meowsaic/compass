# -*- coding: utf-8 -*-
"""统一日志输出。"""
from __future__ import annotations


def log(msg: str) -> None:
    print(msg, flush=True)
