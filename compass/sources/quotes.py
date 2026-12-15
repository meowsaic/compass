"""ETF / 持仓行情快照（腾讯行情）。"""
from __future__ import annotations

from typing import Any

from compass.config import Config
from compass.domain.serialization import now_str
from compass.domain.types import Quote
from compass.logging import log
from compass.sources.http import http_get, parse_tencent_quotes
from compass.storage.repositories import Store


def fetch_quotes(items: list[dict[str, Any]], *, strict: bool = False) -> dict[str, dict]:
    codes: list[str] = []
    seen: set[str] = set()
    for x in items:
        market = x.get("market", "sh")
        code = str(x.get("code") or "").strip()
        if not code:
            continue
        key = f"{market}{code}"
        if key not in seen:
            seen.add(key)
            codes.append(key)
    if not codes:
        return {}
    url = "https://qt.gtimg.cn/q=" + ",".join(codes)
    try:
        r = http_get(url, timeout=20, retries=2)
        r.encoding = "gbk"
        quotes = parse_tencent_quotes(r.text)
        if not quotes:
            raise RuntimeError("行情返回为空")
        return quotes
    except Exception as exc:  # noqa: BLE001
        if strict:
            raise RuntimeError(f"行情刷新失败：{type(exc).__name__} {str(exc)[:120]}") from exc
        log(f"[行情] 失败：{type(exc).__name__} {str(exc)[:80]}")
        return {}


def _to_quote(key: str, q: dict) -> Quote:
    return Quote(
        key=key,
        code=str(q.get("code") or key)[-6:],
        market=str(key)[:2] if str(key)[:2] in ("sh", "sz", "bj") else "sh",
        name=str(q.get("name") or ""),
        price=q.get("price"),
        pre_close=q.get("pre_close"),
        change_pct=q.get("change_pct"),
        pe_ttm=q.get("pe_ttm"),
        pb=q.get("pb"),
        updated_at=str(q.get("time") or now_str()),
    )


def refresh_portfolio_quotes(store: Store, config: Config) -> int:
    rows = store.portfolio.transactions()
    if not rows:
        return 0
    items = [{"code": tx.code, "market": tx.market} for tx in rows]
    # 失败必须抛错：返回 0 会让编排层把“行情没抓到”记成成功。
    quotes = fetch_quotes(items, strict=True)
    store.portfolio.save_quotes(_to_quote(k, v) for k, v in quotes.items())
    return len(quotes)


def refresh_etf_quotes(store: Store, config: Config, *, force: bool = False) -> int:
    items = [{"code": i.get("code"), "market": i.get("market", "sh")} for i in config.instruments]
    if not items:
        return 0
    quotes = fetch_quotes(items, strict=True)
    store.portfolio.save_quotes(_to_quote(k, v) for k, v in quotes.items())
    return len(quotes)
