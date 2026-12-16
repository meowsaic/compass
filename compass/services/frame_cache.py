"""视图层共享的帧缓存：内存命中同一进程，磁盘命中重启后的第一次访问。

资金面首屏要把 observations 里的几十万行 pivot 成几张宽表，冷启动约 6 秒，
而这些输入一天最多更新一次，重复计算没有意义。版本键用数据库文件状态
（主库与 WAL 的 mtime/size），任何写入都会让缓存自动失效，不会读到陈旧结果。
"""
from __future__ import annotations

import hashlib
import os
import pickle
import tempfile
from pathlib import Path
from threading import RLock
from typing import Any

from compass import __version__
from compass.storage import db as db_module
from compass.storage.repositories import Store

_FRAME_CACHE: dict[tuple, tuple[tuple, Any]] = {}
_FRAME_LOCK = RLock()
_CACHE_SUBDIR = "cache"


def _cache_file(store: Store, key: tuple) -> Path:
    digest = hashlib.sha1(repr(key).encode("utf-8")).hexdigest()[:20]
    return Path(store.path).parent / _CACHE_SUBDIR / f"{digest}.pkl"


def _load(store: Store, key: tuple, version: tuple) -> Any | None:
    """读磁盘缓存；文件缺失、损坏或版本不符都按未命中处理。"""
    try:
        with _cache_file(store, key).open("rb") as fh:
            stored_version, value = pickle.load(fh)
    except Exception:  # noqa: BLE001
        return None
    return value if stored_version == version else None


def _dump(store: Store, key: tuple, version: tuple, value: Any) -> None:
    path = _cache_file(store, key)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
        with os.fdopen(fd, "wb") as fh:
            pickle.dump((version, value), fh, protocol=pickle.HIGHEST_PROTOCOL)
        # 原子替换：并发读到的要么是旧完整文件，要么是新完整文件。
        os.replace(tmp, path)
    except Exception:  # noqa: BLE001
        # 缓存写失败只影响下一次冷启动耗时，不能影响本次结果。
        return


def cached_frame(key: tuple, store: Store, build, extra: tuple = ()):
    # 磁盘缓存跨进程/跨升级复用：版本必须同时包含程序版本，避免代码改动但
    # 数据库未变时命中旧结构的缓存。单次结构性改动仍应像 national_team v2
    # 一样显式换 key，以覆盖同一版本号内的滚动升级。
    version = (__version__, str(store.path), *db_module.data_stamp(store.path), *extra)
    with _FRAME_LOCK:
        hit = _FRAME_CACHE.get(key)
        if hit is not None and hit[0] == version:
            return hit[1]
    cached = _load(store, key, version)
    if cached is not None:
        with _FRAME_LOCK:
            _FRAME_CACHE[key] = (version, cached)
        return cached
    value = build()
    with _FRAME_LOCK:
        _FRAME_CACHE[key] = (version, value)
    _dump(store, key, version, value)
    return value
