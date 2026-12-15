"""个人投资罗盘：SQLite + 本地 Web 的 ETF 配置、回测与研究系统。"""
from __future__ import annotations

__version__ = "6.1.1"
SCHEMA_VERSION = 8
# artifact_runs 每个产物名默认保留的历史条数；可用 config.retention 覆盖。
DEFAULT_ARTIFACT_RUNS_KEEP = 40

__all__ = ["DEFAULT_ARTIFACT_RUNS_KEEP", "SCHEMA_VERSION", "__version__"]
