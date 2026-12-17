"""文件断点的持久化助手：抓取层只描述进度，原子落盘由存储层负责。"""
from __future__ import annotations

import os
import pickle
import tempfile
from pathlib import Path
from typing import Any


def save_pickle_atomic(path: Path | str, payload: Any) -> None:
    """把断点/缓存写入临时文件后原子替换，避免中断留下半截文件。"""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=target.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as handle:
            pickle.dump(payload, handle)
        os.replace(tmp, target)
    except Exception:
        Path(tmp).unlink(missing_ok=True)
        raise


def load_pickle(path: Path | str, default: Any = None) -> Any:
    target = Path(path)
    if not target.exists():
        return default
    with target.open("rb") as handle:
        return pickle.load(handle)


def remove_file(path: Path | str) -> None:
    Path(path).unlink(missing_ok=True)
