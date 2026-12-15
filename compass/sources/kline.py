"""K 线备用行情源：腾讯为主、新浪为备（项目内实现）。

接口形态参考公开的免费行情服务（免费证券数据工具的经验），但不引入外部
脚本目录依赖：统一走本项目 HTTP 层（TLS 校验、主机节流、退避重试）。
用于长历史序列补齐与主源失败时的价格降级。
"""
from __future__ import annotations

import json
import re

import pandas as pd

from compass.sources.http import http_get

KLINE_COLUMNS = ["date", "open", "close", "high", "low", "volume", "amount"]
TENCENT_URL = "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get"
SINA_URL = "https://quotes.sina.cn/cn/api/jsonp_v2.php/var%20_{symbol}/CN_MarketDataService.getKLineData"


def normalize_symbol(code: str, market: str = "") -> str:
    """裸代码补市场前缀：5/6→sh，0/1/3→sz，4/8/9→bj；已有前缀直接返回。"""
    text = str(code or "").strip().lower()
    if text[:2] in ("sh", "sz", "bj") and len(text) > 2:
        return text
    digits = re.sub(r"\D", "", text) or text
    if market in ("sh", "sz", "bj"):
        return f"{market}{digits}"
    if digits.startswith(("5", "6")):
        return f"sh{digits}"
    if digits.startswith(("0", "1", "3")):
        return f"sz{digits}"
    if digits.startswith(("4", "8", "9")):
        return f"bj{digits}"
    return text


def _fmt_date(value: str | None) -> str:
    if not value:
        return ""
    text = str(value)
    if "-" in text:
        return text
    return f"{text[:4]}-{text[4:6]}-{text[6:8]}" if len(text) == 8 else text


def parse_tencent(payload: dict, symbol: str, adjust: str = "") -> pd.DataFrame:
    node = ((payload or {}).get("data") or {}).get(symbol) or {}
    if not isinstance(node, dict):
        return pd.DataFrame(columns=KLINE_COLUMNS)
    rows = node.get(f"{adjust}day") or node.get("day") or []
    records = []
    for row in rows:
        if len(row) < 6:
            continue
        amount = None
        if len(row) > 6:
            try:
                amount = float(row[6])
            except (TypeError, ValueError):
                amount = None
        try:
            records.append(
                {
                    "date": pd.to_datetime(row[0], errors="coerce"),
                    "open": float(row[1]),
                    "close": float(row[2]),
                    "high": float(row[3]),
                    "low": float(row[4]),
                    "volume": float(row[5]),
                    "amount": amount,
                }
            )
        except (TypeError, ValueError):
            continue
    frame = pd.DataFrame(records, columns=KLINE_COLUMNS).dropna(subset=["date", "close"])
    return frame.sort_values("date").reset_index(drop=True)


def parse_sina(text: str) -> pd.DataFrame:
    match = re.search(r"\((\[.*\])\)", text or "", re.S)
    if not match:
        return pd.DataFrame(columns=KLINE_COLUMNS)
    try:
        items = json.loads(match.group(1))
    except json.JSONDecodeError:
        return pd.DataFrame(columns=KLINE_COLUMNS)
    records = []
    for item in items:
        try:
            records.append(
                {
                    "date": pd.to_datetime(item["day"], errors="coerce"),
                    "open": float(item["open"]),
                    "close": float(item["close"]),
                    "high": float(item["high"]),
                    "low": float(item["low"]),
                    "volume": float(item["volume"]),
                    "amount": None,
                }
            )
        except (KeyError, TypeError, ValueError):
            continue
    frame = pd.DataFrame(records, columns=KLINE_COLUMNS).dropna(subset=["date", "close"])
    return frame.sort_values("date").reset_index(drop=True)


def _tencent(symbol: str, start: str, end: str, count: int = 640) -> pd.DataFrame:
    param = f"{symbol},day,{_fmt_date(start)},{_fmt_date(end)},{count},"
    r = http_get(TENCENT_URL, params={"param": param}, timeout=20, retries=2)
    return parse_tencent(r.json(), symbol)


def _sina(symbol: str, count: int = 1023) -> pd.DataFrame:
    url = SINA_URL.format(symbol=symbol)
    r = http_get(
        url,
        params={"symbol": symbol, "scale": "240", "ma": "no", "datalen": str(count)},
        headers={"Referer": "https://finance.sina.com.cn"},
        timeout=20,
        retries=2,
    )
    r.encoding = r.apparent_encoding or "utf-8"
    return parse_sina(r.text)


def fetch_daily(
    code: str,
    *,
    start: str | None = None,
    end: str | None = None,
    market: str = "",
) -> pd.DataFrame:
    """日 K：腾讯为主、新浪为备；两源均失败才抛错。"""
    symbol = normalize_symbol(code, market)
    errors: list[str] = []
    try:
        frame = _tencent(symbol, start or "", end or "")
        if not frame.empty:
            return frame
        errors.append("腾讯返回空")
    except Exception as exc:  # noqa: BLE001
        errors.append(f"腾讯={type(exc).__name__}")
    try:
        frame = _sina(symbol)
        if not frame.empty:
            if start:
                frame = frame[frame["date"] >= pd.Timestamp(start)]
            if end:
                frame = frame[frame["date"] <= pd.Timestamp(end)]
            return frame.reset_index(drop=True)
        errors.append("新浪返回空")
    except Exception as exc:  # noqa: BLE001
        errors.append(f"新浪={type(exc).__name__}")
    raise RuntimeError(f"[K线] {symbol} 两个数据源均失败：{'; '.join(errors)}")
