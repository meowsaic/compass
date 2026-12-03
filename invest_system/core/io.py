# -*- coding: utf-8 -*-
"""文件与网络 IO：唯一实现。"""
from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from core.paths import UA


def read_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def read_csv(path: Path, **kwargs) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path, encoding="utf-8-sig", **kwargs)


def write_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")


def now_str() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M")


def http_get(
    url: str,
    params: dict | None = None,
    timeout: int = 25,
    retries: int = 3,
    headers: dict | None = None,
) -> requests.Response:
    """直连优先，失败后走系统代理；适配本机网络环境。"""
    h = {"User-Agent": UA, "Accept": "*/*"}
    if headers:
        h.update(headers)
    last_err: Exception | None = None
    for i in range(retries):
        try:
            s = requests.Session()
            s.trust_env = False
            r = s.get(url, params=params, headers=h, timeout=timeout, verify=False)
            if r.status_code == 200:
                return r
            last_err = RuntimeError(f"HTTP {r.status_code}")
        except Exception as e:  # noqa: BLE001
            last_err = e
        time.sleep(0.7 * (i + 1))
    try:
        r = requests.get(url, params=params, headers=h, timeout=timeout)
        r.raise_for_status()
        return r
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(f"GET failed: {url} | {last_err} | {e}") from e


def parse_tencent_quotes(text: str) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for line in text.strip().split(";"):
        line = line.strip()
        if not line or "=" not in line:
            continue
        key = line.split("=")[0].replace("v_", "").strip()
        body = line.split('"')[1] if '"' in line else ""
        f = body.split("~")
        if len(f) < 49:
            continue

        def num(i: int, cast=float):
            try:
                return cast(f[i])
            except (ValueError, IndexError):
                return None

        out[key] = {
            "code": key,
            "name": f[1],
            "price": num(3),
            "pre_close": num(4),
            "open": num(5),
            "volume_hand": num(36, int),
            "amount_wan": num(37),
            "time": f[30],
            "change": num(31),
            "change_pct": num(32),
            "high": num(33),
            "low": num(34),
            "turnover_pct": num(38),
            "pe_ttm": num(39),
            "amplitude_pct": num(43),
            "float_mv_yi": num(44),
            "total_mv_yi": num(45),
            "pb": num(46),
            "limit_up": num(47),
            "limit_down": num(48),
        }
    return out
