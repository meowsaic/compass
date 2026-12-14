"""HTTP 与腾讯行情解析：唯一实现。"""
from __future__ import annotations

import threading
import time

import requests

from compass.paths import UA

_local = threading.local()
_rate_lock = threading.Lock()
_next_slot = 0.0


def session() -> requests.Session:
    """线程内复用连接：避免每次请求都重新 TLS 握手，同时保留独立会话。"""
    current = getattr(_local, "session", None)
    if current is None:
        current = requests.Session()
        current.trust_env = False
        current.headers.update({"User-Agent": UA, "Accept": "*/*"})
        _local.session = current
    return current


def throttle(rate: float) -> None:
    """全局限速：数据源对突发并发会返回空页或 5xx，速率比并发数更关键。"""
    global _next_slot
    interval = 1.0 / max(0.5, rate)
    with _rate_lock:
        now = time.monotonic()
        slot = max(now, _next_slot)
        _next_slot = slot + interval
    delay = slot - time.monotonic()
    if delay > 0:
        time.sleep(delay)


def page_headers(referer: str = "https://fundf10.eastmoney.com/", *, ajax: bool = False) -> dict[str, str]:
    """浏览器页面请求头。

    东财 F10 对缺少 Referer、Accept-Language 的请求返回空页或 514，这与请求
    频率无关：同一 IP 用真实浏览器打开同一页面完全正常。抓 HTML 页面时统一
    走这里，避免各抓取器各写一套头。
    """
    headers = {
        "User-Agent": UA,
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "zh-CN,zh;q=0.9",
        "Referer": referer,
        "Connection": "keep-alive",
        "Upgrade-Insecure-Requests": "1",
    }
    if ajax:
        headers["Accept"] = "text/html, */*; q=0.01"
        headers["X-Requested-With"] = "XMLHttpRequest"
    return headers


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

        def num(i: int, cast=float, f=f):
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
