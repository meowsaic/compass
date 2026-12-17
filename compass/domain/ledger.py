"""实盘持仓：交易录入、成本/盈亏核算、行情估值与调仓建议。

设计口径：
- 交易记录是唯一事实来源，positions 由记录按日期顺序聚合得出；
- 买入成本含交易费用，卖出按移动平均成本结转，已实现盈亏单独累计；
- 现金计入防御桶，避免“空仓现金”被误判为低配；
- 调仓建议只使用 analysis.json 已给出的目标权重，不在展示层另造规则。
"""
from __future__ import annotations

import math
import re
import uuid
from datetime import datetime
from typing import Any

SCHEMA_VERSION = 1
OTHER_BUCKET = "other"
OTHER_NAME = "计划外"
DEFENSIVE_BUCKET = "defensive"


class PortfolioError(ValueError):
    """持仓数据或交易记录不合法。"""


def empty_portfolio() -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "updated_at": None,
        "quotes_at": None,
        "cash": 0.0,
        "transactions": [],
    }


def _to_float(v: Any, default: float | None = None) -> float | None:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return default
    return x if math.isfinite(x) else default


def normalize_code(code: Any, market: Any = None) -> tuple[str, str]:
    """把 510300 / sh510300 / 510300.SH 统一成 (sh, 510300)。"""
    raw = str(code or "").strip().lower().replace(".", "")
    m = re.fullmatch(r"(sh|sz|bj)?(\d{6})(sh|sz|bj)?", raw)
    if not m:
        raise PortfolioError(f"代码需为 6 位数字，可带 sh/sz/bj 前缀：{code!r}")
    prefix, digits, suffix = m.group(1), m.group(2), m.group(3)
    mkt = str(market or prefix or suffix or "").strip().lower()
    if not mkt:
        if digits[0] in "569":
            mkt = "sh"
        elif digits[0] in "0123":
            mkt = "sz"
        elif digits[0] in "48":
            mkt = "bj"
        else:
            mkt = "sh"
    if mkt not in ("sh", "sz", "bj"):
        raise PortfolioError(f"市场代码只能是 sh/sz/bj：{market!r}")
    return mkt, digits


def normalize_date(value: Any) -> str:
    if value in (None, ""):
        return datetime.now().strftime("%Y-%m-%d")
    s = str(value).strip().replace("/", "-").replace(".", "-")
    try:
        return datetime.strptime(s, "%Y-%m-%d").strftime("%Y-%m-%d")
    except ValueError as exc:
        raise PortfolioError(f"日期格式应为 YYYY-MM-DD：{value!r}") from exc


def instrument_index(config: dict | None) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for ins in (config or {}).get("instruments", []):
        code = str(ins.get("code") or "").strip()
        if code:
            out[code] = ins
    return out


def quote_key(code: str, market: str) -> str:
    return f"{market}{code}"


def _normalize_tx(tx: dict) -> dict:
    if not isinstance(tx, dict):
        raise PortfolioError("transactions 中每条记录必须是对象")
    side = str(tx.get("side") or "buy").strip().lower()
    if side not in ("buy", "sell"):
        raise PortfolioError(f"side 只能是 buy/sell：{tx.get('side')!r}")
    market, code = normalize_code(tx.get("code"), tx.get("market"))
    shares = _to_float(tx.get("shares"))
    price = _to_float(tx.get("price"))
    fee = _to_float(tx.get("fee"), 0.0)
    if shares is None or shares <= 0:
        raise PortfolioError(f"{code} 的份额必须大于 0")
    if price is None or price < 0:
        raise PortfolioError(f"{code} 的价格不能为负")
    if fee is None or fee < 0:
        raise PortfolioError(f"{code} 的费用不能为负")
    return {
        "id": str(tx.get("id") or uuid.uuid4().hex[:10]),
        "date": normalize_date(tx.get("date")),
        "side": side,
        "code": code,
        "market": market,
        "name": str(tx.get("name") or "").strip(),
        "bucket": str(tx.get("bucket") or "").strip(),
        "shares": float(shares),
        "price": float(price),
        "fee": float(fee),
        "note": str(tx.get("note") or "").strip(),
    }


def portfolio_from_rows(transactions: list[dict], cash: float) -> dict[str, Any]:
    """从数据库行构造账本；交易记录是唯一事实来源。"""
    pf = empty_portfolio()
    pf["cash"] = float(cash)
    pf["transactions"] = [_normalize_tx(t) for t in transactions]
    return pf


def add_transaction(
    pf: dict[str, Any],
    config: dict | None,
    *,
    side: str,
    code: Any,
    shares: Any,
    price: Any,
    fee: Any = 0.0,
    date: Any = None,
    name: str = "",
    market: Any = None,
    bucket: str = "",
    note: str = "",
) -> dict:
    side = str(side or "buy").strip().lower()
    if side not in ("buy", "sell"):
        raise PortfolioError(f"side 只能是 buy/sell：{side!r}")
    market, code = normalize_code(code, market)
    tx = _normalize_tx(
        {
            "date": date,
            "side": side,
            "code": code,
            "market": market,
            "name": name,
            "bucket": bucket,
            "shares": shares,
            "price": price,
            "fee": fee,
            "note": note,
        }
    )
    if side == "sell":
        held = position_map(pf, config).get(quote_key(code, market), {}).get("shares", 0.0)
        if tx["shares"] > held + 1e-9:
            raise PortfolioError(f"卖出 {code} {tx['shares']:g} 份，超过当前持有 {held:g} 份")
    pf.setdefault("transactions", []).append(tx)
    try:
        position_map(pf, config)
    except PortfolioError:
        pf["transactions"].pop()
        raise
    return tx


def remove_transaction(pf: dict[str, Any], ref: Any, config: dict | None = None) -> dict:
    txs = pf.get("transactions", [])
    idx = None
    for i, tx in enumerate(txs):
        if str(tx.get("id")) == str(ref):
            idx = i
            break
    if idx is None:
        try:
            n = int(str(ref))
            if 1 <= n <= len(txs):
                idx = n - 1
        except ValueError:
            pass
    if idx is None:
        raise PortfolioError(f"找不到交易记录：{ref!r}（用 portfolio list 查看序号/ID）")
    removed = txs.pop(idx)
    try:
        position_map(pf, config)
    except PortfolioError:
        txs.insert(idx, removed)
        raise PortfolioError("删除后交易序列不成立（卖出超过持有），已取消删除") from None
    return removed


def set_cash(pf: dict[str, Any], amount: Any) -> float:
    value = _to_float(amount)
    if value is None or value < 0:
        raise PortfolioError("现金余额不能为负")
    pf["cash"] = float(value)
    return pf["cash"]


def position_map(pf: dict[str, Any], config: dict | None = None) -> dict[str, dict]:
    """按日期顺序聚合交易，返回 {sh510300: 持仓}，含已清仓标的的已实现盈亏。"""
    idx = instrument_index(config)
    out: dict[str, dict] = {}
    # 服务层已按持久 seq 排序；这里使用稳定排序且只以日期为次级键，
    # 不能按随机 id 重排同日交易，否则买卖顺序会在重载后颠倒。
    for tx in sorted(
        pf.get("transactions", []),
        key=lambda t: (str(t.get("date") or ""), t.get("seq") if t.get("seq") is not None else 2**63 - 1),
    ):
        market, code = normalize_code(tx.get("code"), tx.get("market"))
        key = quote_key(code, market)
        ins = idx.get(code) or {}
        p = out.setdefault(
            key,
            {
                "key": key,
                "code": code,
                "market": market,
                "name": tx.get("name") or ins.get("name") or code,
                "bucket": tx.get("bucket") or ins.get("bucket") or OTHER_BUCKET,
                "ref": ins.get("ref"),
                "shares": 0.0,
                "cost": 0.0,
                "fee": 0.0,
                "realized": 0.0,
                "last_date": tx.get("date"),
            },
        )
        if tx.get("name"):
            p["name"] = tx["name"]
        if tx.get("bucket"):
            p["bucket"] = tx["bucket"]
        elif p["bucket"] == OTHER_BUCKET and ins.get("bucket"):
            p["bucket"] = ins["bucket"]
        shares = float(tx["shares"])
        price = float(tx["price"])
        fee = float(tx.get("fee") or 0.0)
        p["fee"] += fee
        p["last_date"] = tx.get("date")
        if tx["side"] == "buy":
            p["shares"] += shares
            p["cost"] += shares * price + fee
        else:
            if shares > p["shares"] + 1e-9:
                raise PortfolioError(
                    f"{tx.get('date')} 卖出 {code} {shares:g} 份，超过当时持有的 {p['shares']:g} 份"
                )
            avg = p["cost"] / p["shares"] if p["shares"] > 0 else 0.0
            p["cost"] -= avg * shares
            p["shares"] -= shares
            p["realized"] += shares * price - fee - avg * shares
            if p["shares"] <= 1e-9:
                p["shares"] = 0.0
                p["cost"] = 0.0
    return out
