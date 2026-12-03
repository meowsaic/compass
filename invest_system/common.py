# -*- coding: utf-8 -*-
"""投资罗盘：公共工具"""
from __future__ import annotations

import json
import math
import re
import time
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import numpy as np
import requests

warnings.filterwarnings("ignore")

BASE = Path(__file__).resolve().parent
DATA = BASE / "data"
CONFIG_PATH = BASE / "config.json"
OUTPUT_HTML = BASE.parent / "投资仪表盘.html"
ARCHIVE_REPORTS = BASE.parent / "归档" / "旧报告"

DATA.mkdir(parents=True, exist_ok=True)
(DATA / "csindex").mkdir(parents=True, exist_ok=True)
(DATA / "csindex_dy").mkdir(parents=True, exist_ok=True)
ARCHIVE_REPORTS.mkdir(parents=True, exist_ok=True)

UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
)


def load_config() -> dict[str, Any]:
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        config = json.load(f)
    from validate import validate_config

    validate_config(config)
    return config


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


def pct_rank(series: pd.Series, current: float | None) -> float | None:
    if current is None or (isinstance(current, float) and math.isnan(current)):
        return None
    if isinstance(series, pd.Series):
        s = pd.to_numeric(series, errors="coerce").to_numpy(dtype="float64")
    else:
        s = np.asarray(series, dtype="float64")
    s = s[~np.isnan(s)]
    if len(s) < 12:
        return None
    return round(float((s <= current).mean() * 100), 1)


def safe_float(v: Any) -> float | None:
    try:
        if v is None or (isinstance(v, float) and math.isnan(v)):
            return None
        return float(v)
    except Exception:
        return None


def band_lookup(score: float | None, bands: list) -> tuple:
    if score is None:
        return bands[-1]
    for item in bands:
        if score >= item[0]:
            return item
    return bands[-1]


def fmt_money(x: float | None) -> str:
    if x is None:
        return "—"
    x = float(x)
    if abs(x) >= 1e8:
        return f"{x/1e8:.2f}亿"
    if abs(x) >= 1e4:
        return f"{x/1e4:.1f}万"
    return f"{x:,.0f}"


def fmt_pct(x: float | None, digits: int = 1) -> str:
    if x is None:
        return "—"
    return f"{x*100:.{digits}f}%"


def slug_ref(ref: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", ref)
