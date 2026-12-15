"""HTTP 与腾讯行情解析：唯一实现。"""
from __future__ import annotations

import logging
import threading
import time
from typing import Any
from urllib.parse import urlsplit

import requests

from compass.paths import UA

log = logging.getLogger(__name__)

_local = threading.local()
_rate_lock = threading.Lock()
_next_slot = 0.0

# TLS 默认校验证书；只有 config.json 的 sources.tls.insecure_hosts 显式列出的主机
# 才关闭校验。策略由 load_config 刷新，缺省为空集会覆盖所有数据源。
_insecure_hosts: frozenset[str] = frozenset()
_warned: set[tuple[str, str]] = set()


def configure_tls_policy(raw: dict[str, Any] | None) -> None:
    """应用配置中的证书豁免名单；未配置时保持全部校验。"""
    global _insecure_hosts
    sources = (raw or {}).get("sources") if isinstance(raw, dict) else None
    tls = (sources or {}).get("tls") if isinstance(sources, dict) else None
    hosts = (tls or {}).get("insecure_hosts") if isinstance(tls, dict) else None
    _insecure_hosts = frozenset(str(h).strip().lower() for h in (hosts or []) if str(h).strip())
    _warned.clear()


def _warn_once(key: tuple[str, str], message: str) -> None:
    if key in _warned:
        return
    _warned.add(key)
    log.warning(message)


def tls_verify(url: str) -> bool:
    """该 URL 是否校验证书；关闭校验必须由配置显式指定，并留一次警告。"""
    host = (urlsplit(url).hostname or "").lower()
    if host and host in _insecure_hosts:
        _warn_once(
            ("skip", host),
            f"TLS 证书校验已按配置关闭：{host}（sources.tls.insecure_hosts）；"
            "该连接可被中间人篡改，仅应在该站点证书链确有缺陷时保留",
        )
        return False
    return True


def log_tls_failure(url: str, exc: BaseException) -> None:
    """证书校验失败时给出可操作提示；默认不降级，避免无提示的明文连接。"""
    host = (urlsplit(url).hostname or "").lower() or url
    _warn_once(
        ("fail", host),
        f"TLS 证书校验失败：{host}（{type(exc).__name__}）；默认不会降级。"
        f"若确认该数据源证书链有缺陷，可在 config.json 的 sources.tls.insecure_hosts 显式加入 {host}",
    )


def _tls_error(exc: BaseException) -> bool:
    return isinstance(exc, requests.exceptions.SSLError)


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


def with_retry(fn, *, attempts: int = 3, base_delay: float = 1.5):
    """交易所/网页接口偶发超时；同一请求短退避重试，避免单日抖动让整段数据落空。"""
    last: Exception | None = None
    for i in range(attempts):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001
            last = exc
            if i < attempts - 1:
                time.sleep(base_delay * (i + 1))
    assert last is not None
    raise last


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
    """直连优先，失败后走系统代理；适配本机网络环境。

    证书校验固定由 tls_verify 决定：调用方无法传入 verify=False，只有显式配置的
    例外主机才关闭校验，并在关闭/失败时记录警告。
    """
    h = {"User-Agent": UA, "Accept": "*/*"}
    if headers:
        h.update(headers)
    verify = tls_verify(url)
    last_err: Exception | None = None
    for i in range(retries):
        try:
            s = requests.Session()
            s.trust_env = False
            r = s.get(url, params=params, headers=h, timeout=timeout, verify=verify)
            if r.status_code == 200:
                return r
            last_err = RuntimeError(f"HTTP {r.status_code}")
        except Exception as e:  # noqa: BLE001
            if _tls_error(e):
                log_tls_failure(url, e)
            last_err = e
        time.sleep(0.7 * (i + 1))
    try:
        r = requests.get(url, params=params, headers=h, timeout=timeout, verify=verify)
        r.raise_for_status()
        return r
    except Exception as e:  # noqa: BLE001
        if _tls_error(e):
            log_tls_failure(url, e)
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
