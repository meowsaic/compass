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

from compass.domain.format import fmt_money, fmt_pct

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


def _pick_quote(key: str, analysis_quotes: dict, portfolio_quotes: dict) -> dict:
    a = analysis_quotes.get(key) or {}
    b = portfolio_quotes.get(key) or {}
    if not a:
        return b
    if not b:
        return a
    return b if str(b.get("time") or "") >= str(a.get("time") or "") else a


def _value_positions(
    rows: list[dict],
    analysis_quotes: dict,
    portfolio_quotes: dict,
    cash: float,
) -> tuple[list[dict], dict]:
    valued: list[dict] = []
    for p in rows:
        avg_cost = p.get("avg_cost")
        if avg_cost is None:
            avg_cost = p["cost"] / p["shares"] if p["shares"] > 0 else 0.0
        q = _pick_quote(p["key"], analysis_quotes, portfolio_quotes)
        price = _to_float(q.get("price"))
        missing = price is None or price <= 0
        if missing:
            price = avg_cost
        value = p["shares"] * price
        pnl = value - p["cost"]
        change = _to_float(q.get("change"))
        change_pct = _to_float(q.get("change_pct"))
        valued.append(
            {
                **p,
                "avg_cost": avg_cost,
                "price": price,
                "quote_name": q.get("name"),
                "quote_time": q.get("time"),
                "quote_missing": missing,
                "change": change,
                "change_pct": change_pct,
                "day_pnl": p["shares"] * change if change is not None else None,
                "value": value,
                "pnl": pnl,
                "pnl_pct": (pnl / p["cost"]) if p["cost"] > 0 else None,
            }
        )
    market_value = sum(x["value"] for x in valued)
    total = market_value + cash
    for x in valued:
        x["weight"] = (x["value"] / total) if total > 0 else 0.0
    totals = {
        "market_value": market_value,
        "cash": cash,
        "total_assets": total,
        "cost": sum(x["cost"] for x in valued),
        "pnl": sum(x["pnl"] for x in valued),
        "day_pnl": sum(x["day_pnl"] for x in valued if x["day_pnl"] is not None),
        "has_day": any(x["day_pnl"] is not None for x in valued),
        "quote_missing": [x["name"] for x in valued if x["quote_missing"]],
        "quote_time": max((str(x["quote_time"] or "") for x in valued), default=""),
    }
    totals["pnl_pct"] = (totals["pnl"] / totals["cost"]) if totals["cost"] > 0 else None
    return valued, totals


def _bucket_rows(
    analysis: dict,
    valued: list[dict],
    cash: float,
    total_assets: float,
    capital: float,
) -> list[dict]:
    rules = analysis.get("rules") or {}
    threshold = float(rules.get("rebalance_threshold", 0.05))
    buckets = analysis.get("buckets") or []
    targets = {str(b.get("id")): float(b.get("target", 0.0)) for b in buckets}
    names = {str(b.get("id")): str(b.get("name", b.get("id"))) for b in buckets}
    current: dict[str, float] = {bid: 0.0 for bid in targets}
    for p in valued:
        bid = p["bucket"] or OTHER_BUCKET
        current[bid] = current.get(bid, 0.0) + p["value"]
    current[DEFENSIVE_BUCKET] = current.get(DEFENSIVE_BUCKET, 0.0) + cash
    denom = total_assets if total_assets > 0 else capital
    if denom <= 0:
        return []

    rows: list[dict] = []
    order = [str(b.get("id")) for b in buckets]
    for bid in order:
        target = targets.get(bid, 0.0)
        cur = current.get(bid, 0.0)
        if target <= 0 and cur <= 0:
            continue
        target_amount = target * denom
        current_weight = (cur / total_assets) if total_assets > 0 else 0.0
        deviation = current_weight - target
        gap = target_amount - cur
        if total_assets <= 0:
            action = "建仓" if target > 0 else "—"
            amount = target_amount
        elif bid == OTHER_BUCKET:
            action, amount = "计划外", cur
        elif abs(deviation) <= threshold:
            action, amount = "持有", 0.0
        elif gap > 0:
            action, amount = "买入", gap
        else:
            action, amount = "卖出", -gap
        rows.append(
            {
                "id": bid,
                "name": names.get(bid, "债券与货币" if bid == DEFENSIVE_BUCKET else OTHER_NAME)
                + ("（含现金）" if bid == DEFENSIVE_BUCKET and cash > 0 else ""),
                "target": target,
                "target_amount": target_amount,
                "current_value": cur,
                "current_weight": current_weight,
                "deviation": deviation,
                "action": action,
                "amount": amount,
                "threshold": threshold,
            }
        )
    # 不在目标桶里的持仓单独列出
    for bid, cur in current.items():
        if bid in targets or bid == OTHER_BUCKET and cur <= 0:
            continue
        rows.append(
            {
                "id": bid,
                "name": OTHER_NAME,
                "target": 0.0,
                "target_amount": 0.0,
                "current_value": cur,
                "current_weight": (cur / total_assets) if total_assets > 0 else 0.0,
                "deviation": (cur / total_assets) if total_assets > 0 else 0.0,
                "action": "计划外",
                "amount": cur,
                "threshold": threshold,
            }
        )
    return rows


def _instrument_rows(
    analysis: dict,
    valued: list[dict],
    total_assets: float,
    capital: float,
) -> list[dict]:
    denom = total_assets if total_assets > 0 else capital
    instruments = analysis.get("instruments") or []
    current = {p["code"]: p for p in valued}
    bucket_targets = {str(b.get("id")): float(b.get("target", 0.0)) for b in (analysis.get("buckets") or [])}
    rows: list[dict] = []
    seen: set[str] = set()
    for ins in instruments:
        code = str(ins.get("code") or "")
        tw = float(ins.get("target_weight", 0.0))
        if not code or tw <= 0:
            continue
        seen.add(code)
        cur = current.get(code, {}).get("value", 0.0)
        target_amount = tw * denom
        gap = target_amount - cur
        if cur <= 0:
            status = "未持有"
        elif abs(gap) <= max(500.0, denom * 0.005):
            status = "接近目标"
        elif gap > 0:
            status = "待补足"
        else:
            status = "超配"
        rows.append(
            {
                "code": code,
                "name": ins.get("name", code),
                "bucket": ins.get("bucket", OTHER_BUCKET),
                "target_weight": tw,
                "target_amount": target_amount,
                "current_value": cur,
                "gap": gap,
                "status": status,
                "in_plan": True,
            }
        )
    for p in valued:
        if p["code"] in seen:
            continue
        bucket_target = bucket_targets.get(p["bucket"], 0.0)
        rows.append(
            {
                "code": p["code"],
                "name": p["name"],
                "bucket": p["bucket"],
                "target_weight": 0.0,
                "target_amount": 0.0,
                "current_value": p["value"],
                "gap": -p["value"],
                "status": "同桶替代" if bucket_target > 0 else "计划外",
                "in_plan": False,
            }
        )
    return rows


def _monthly_rows(
    analysis: dict,
    bucket_rows: list[dict],
    total_assets: float,
    capital: float,
) -> list[dict]:
    profile = analysis.get("profile") or {}
    monthly = float(_to_float(profile.get("monthly"), 0.0) or 0.0)
    if monthly <= 0:
        return []
    denom = total_assets if total_assets > 0 else capital
    if denom <= 0:
        return []
    deficits = {
        r["id"]: max(0.0, r["target_amount"] - r["current_value"])
        for r in bucket_rows
        if r["target"] > 0
    }
    total_deficit = sum(deficits.values())
    alloc: dict[str, float] = {}
    if total_deficit <= 1e-9:
        for r in bucket_rows:
            if r["target"] > 0:
                alloc[r["id"]] = monthly * r["target"]
    else:
        pool = min(monthly, total_deficit)
        for bid, d in deficits.items():
            if d > 0:
                alloc[bid] = pool * d / total_deficit
        rest = monthly - pool
        if rest > 0:
            for r in bucket_rows:
                if r["target"] > 0:
                    alloc[r["id"]] = alloc.get(r["id"], 0.0) + rest * r["target"]
    name_map = {r["id"]: r["name"] for r in bucket_rows}
    return [
        {"id": bid, "name": name_map.get(bid, bid), "amount": amount}
        for bid, amount in sorted(alloc.items(), key=lambda kv: kv[1], reverse=True)
        if amount >= 1
    ]


def _summary(view: dict) -> list[str]:
    t = view["totals"]
    rows = view["buckets"]
    out: list[str] = []
    if not view["positions"]:
        if t["cash"] > 0:
            out.append(f"已记录现金 {fmt_money(t['cash'])}，尚未录入持仓；现金计入防御桶。")
        else:
            out.append("尚未录入持仓：用 portfolio add 录入第一笔买入，或先用 portfolio cash 记录现金。")
    else:
        out.append(
            f"总资产 {fmt_money(t['total_assets'])}（持仓 {fmt_money(t['market_value'])}"
            f" + 现金 {fmt_money(t['cash'])}），浮盈 {fmt_money(t['pnl'])}"
            f"（{fmt_pct(t['pnl_pct'])}）。"
        )
    if view["positions"] and t["cash"] <= 0:
        out.append("现金余额为 0：若买入资金来自现金账户，请用 portfolio cash 同步扣减，否则总资产会被高估。")
    if t.get("quote_missing"):
        out.append(f"{len(t['quote_missing'])} 只有持仓无行情，暂按成本价估值。")
    buys = sorted([r for r in rows if r["action"] == "买入"], key=lambda r: r["amount"], reverse=True)
    sells = sorted([r for r in rows if r["action"] == "卖出"], key=lambda r: r["amount"], reverse=True)
    if buys:
        b = buys[0]
        out.append(
            f"最需要补仓：{b['name']} 当前 {fmt_pct(b['current_weight'])} / 目标 {fmt_pct(b['target'])}，"
            f"建议买入约 {fmt_money(b['amount'])}。"
        )
    if sells:
        s = sells[0]
        out.append(
            f"偏离最大：{s['name']} 当前 {fmt_pct(s['current_weight'])} / 目标 {fmt_pct(s['target'])}，"
            f"建议卖出约 {fmt_money(s['amount'])}。"
        )
    if view["positions"] and not buys and not sells and not view["other_value"]:
        out.append("各桶偏离都在阈值内，按目标权重持有；新增资金优先补低配。")
    if view["other_value"] > 0:
        out.append(f"有 {fmt_money(view['other_value'])} 持仓不在计划桶内，请复核代码或补充桶分类。")
    if view["monthly"] and buys:
        m = view["monthly"][0]
        out.append(f"本月新增资金优先补 {m['name']} 约 {fmt_money(m['amount'])}，不足再按目标权重分配。")
    return out


def build_view(
    analysis: dict | None,
    config: dict | None = None,
    pf: dict | None = None,
    quotes: dict | None = None,
) -> dict[str, Any]:
    """汇总持仓估值、盈亏与调仓建议，供 CLI 和仪表盘共用。"""
    analysis = analysis or {}
    config = config or {}
    if pf is None:
        raise PortfolioError("缺少持仓账本")
    quotes = quotes or {}
    analysis_quotes = analysis.get("etf_quotes") or {}
    pmap = position_map(pf, config)
    valued, totals = _value_positions(
        [p for p in pmap.values() if p["shares"] > 1e-9],
        analysis_quotes,
        quotes,
        float(pf.get("cash") or 0.0),
    )
    totals["fees"] = sum(p["fee"] for p in pmap.values())
    totals["realized_pnl"] = sum(p["realized"] for p in pmap.values())
    profile = analysis.get("profile") or config.get("profile") or {}
    capital = float(_to_float(profile.get("capital"), 0.0) or 0.0)
    bucket_rows = _bucket_rows(analysis, valued, totals["cash"], totals["total_assets"], capital)
    instrument_rows = _instrument_rows(analysis, valued, totals["total_assets"], capital)
    monthly_rows = _monthly_rows(analysis, bucket_rows, totals["total_assets"], capital)
    other_value = sum(r["current_value"] for r in bucket_rows if r["target"] <= 0)
    non_equity_value = sum(
        p["value"]
        for p in valued
        if p["bucket"] in {DEFENSIVE_BUCKET, "gold", "commodity"}
    ) + totals["cash"]
    totals["equity_value"] = totals["total_assets"] - non_equity_value
    totals["equity_ratio"] = (
        totals["equity_value"] / totals["total_assets"] if totals["total_assets"] > 0 else 0.0
    )
    view = {
        "positions": valued,
        "totals": totals,
        "buckets": bucket_rows,
        "instruments": instrument_rows,
        "monthly": monthly_rows,
        "other_value": other_value,
        "cash": totals["cash"],
        "updated_at": pf.get("updated_at"),
        "quotes_at": pf.get("quotes_at"),
        "quote_time": totals.get("quote_time"),
        "has_positions": bool(valued),
    }
    view["advice"] = _summary(view)
    return view
