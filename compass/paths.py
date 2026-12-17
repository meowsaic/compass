"""项目路径常量：导入本模块不产生目录副作用。"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(os.environ.get("COMPASS_ROOT", Path(__file__).resolve().parents[1])).resolve()
CONFIGS = Path(os.environ.get("COMPASS_CONFIGS", ROOT / "configs")).resolve()
DATA = ROOT / "data"
DB = Path(os.environ.get("COMPASS_DB", DATA / "compass.db")).resolve()
EXPORTS = DATA / "exports"
DOCS = ROOT / "文档"
REPORTS = ROOT / "报告"
SNAPSHOTS = ROOT / "归档" / "数据快照"
COLD_ARCHIVE = ROOT / "归档" / "数据冷库"

UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)
