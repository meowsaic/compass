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
_host_lock = threading.Lock()
_host_next: dict[str, float] = {}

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
        # 默认 trust_env=True：遵循 HTTP(S)_PROXY / NO_PROXY 环境变量。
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


def throttle_host(url: str, interval: float) -> None:
    """同一主机的最小请求间隔。

    中证/东财等站点在连续密集请求后会返回 403/空页，即使总量不大；
    按主机留出间隔比全局 qps 更能避免“同一接口连续调用触发封禁”。
    """
    if interval <= 0:
        return
    host = (urlsplit(url).hostname or "").lower()
    if not host:
        return
    with _host_lock:
        now = time.monotonic()
        slot = max(now, _host_next.get(host, 0.0))
        _host_next[host] = slot + interval
    delay = slot - time.monotonic()
    if delay > 0:
        time.sleep(delay)


def with_retry(fn, *, attempts: int = 3, base_delay: float = 1.5):
    """交易所/网页接口偶发超时；同一请求短退避重试，避免单日抖动让整段数据落空。

    限流类错误（Push2RateLimitError / HTTP 429）退避更长：这类错误短时间重试
    只会延长封禁，必须给服务端恢复窗口。
    """
    last: Exception | None = None
    for i in range(attempts):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001
            last = exc
            if i < attempts - 1:
                delay = base_delay * (i + 1)
                if is_rate_limit(exc):
                    delay = max(delay, 6.0 * (i + 1))
                time.sleep(delay)
    assert last is not None
    raise last


def is_akshare_empty_table_error(exc: BaseException) -> bool:
    """akshare 在接口返回空列表时对缺列 rename/索引抛出的 KeyError。

    这只代表“接口返回空结果（如当日尚未披露）”，不是字段改名/结构错误。
    其他 KeyError/ValueError/缺列必须继续上抛，不能静默当成空日。
    """
    text = str(exc)
    return isinstance(exc, KeyError) and "None of [" in text and "are in the [columns]" in text


def is_rate_limit(exc: BaseException) -> bool:
    """识别限流类错误：名称含 RateLimit、HTTP 429/403、Too Many Requests。"""
    text = f"{type(exc).__name__} {exc}"
    return (
        "RateLimit" in text
        or "429" in text
        or "Too Many Requests" in text
        or "HTTP 403" in text
        or "Forbidden" in text
    )


def parallel_map(
    items: list,
    fn,
    *,
    workers: int = 6,
    rate: float = 10.0,
) -> tuple[list, dict[str, str]]:
    """线程池批量执行：全局限速 + 单任务失败隔离。

    用于「逐股/逐基金」这类 N 次独立请求的场景：连接复用 + 并发能把抓取时间
    从 O(N×延迟) 压到 O(N×延迟/workers)。限速是全局限速，避免并发把服务端打挂。
    返回 (成功结果列表, {失败键: 错误})，调用方自己决定失败是否阻断。
    """
    from concurrent.futures import ThreadPoolExecutor

    results: list = []
    errors: dict[str, str] = {}

    def worker(item):
        throttle(rate)
        try:
            return item, fn(item), None
        except Exception as exc:  # noqa: BLE001
            return item, None, exc

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for item, value, exc in pool.map(worker, items):
            if exc is None:
                results.append(value)
            else:
                errors[str(item)] = f"{type(exc).__name__} {str(exc)[:120]}"
    return results, errors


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
    host_interval: float = 0.0,
) -> requests.Response:
    """复用线程内 Session（自动遵循系统代理环境变量），失败后独立请求兜底。

    连接复用：走线程内共享 Session，避免每次请求重新 TLS 握手（批量抓取时
    单次握手 100-300ms，累计是主要开销）。证书校验固定由 tls_verify 决定：
    调用方无法传入 verify=False，只有显式配置的例外主机才关闭校验，并在
    关闭/失败时记录警告。``host_interval`` 为同一主机的最小请求间隔，
    用于中证这类“短时间连续请求就 403”的站点；403/429 会退避后重试。
    """
    h = {"User-Agent": UA, "Accept": "*/*"}
    if headers:
        h.update(headers)
    verify = tls_verify(url)
    sess = session()
    last_err: Exception | None = None
    for i in range(retries):
        throttle_host(url, host_interval)
        try:
            r = sess.get(url, params=params, headers=h, timeout=timeout, verify=verify)
            if r.status_code == 200:
                return r
            if r.status_code in (403, 429):
                label = "Forbidden" if r.status_code == 403 else "Too Many Requests"
                last_err = RuntimeError(f"HTTP {r.status_code} {label}")
                # 站点限流/临时封禁：给服务端恢复窗口，短重试只会延长封禁。
                time.sleep(4.0 * (i + 1) if r.status_code == 403 else 5.0 * (i + 1))
                continue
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
