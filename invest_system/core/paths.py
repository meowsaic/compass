# -*- coding: utf-8 -*-
"""路径常量：导入本模块不产生任何目录副作用。"""
from __future__ import annotations

from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
ROOT = BASE.parent
DATA = BASE / "data"
CONFIG_PATH = BASE / "config.json"
OUTPUT_HTML = ROOT / "投资仪表盘.html"
ARCHIVE_REPORTS = ROOT / "归档" / "旧报告"
DOCS = ROOT / "文档"

UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
)


def ensure_dirs() -> None:
    """需要写文件时显式调用，避免 import 副作用。"""
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / "csindex").mkdir(parents=True, exist_ok=True)
    (DATA / "csindex_dy").mkdir(parents=True, exist_ok=True)
    ARCHIVE_REPORTS.mkdir(parents=True, exist_ok=True)
