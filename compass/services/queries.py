"""Web/CLI 共享读模型：资金面/基金研究视图、数据质量与决策日志摘要。"""
from __future__ import annotations

import hashlib
import json
from datetime import date
from threading import RLock
from typing import Any

from compass import __version__
from compass.config import Config, policy_fingerprint
from compass.services.data_quality import cached_data_quality
from compass.services.flows import fund_industry_view, fund_position_view, margin_view, national_team_view
from compass.services.frame_cache import cached_frame as _cached_frame
from compass.services.portfolio import PortfolioService
from compass.storage.repositories import Store


def _flows_summary(payload: dict[str, Any]) -> list[dict[str, str]]:
    """资金面四层摘要：杠杆、被动申赎、主动仓位、行业集中度。"""
    items: list[dict[str, str]] = []
    margin = payload.get("margin") or {}
    latest = margin.get("latest") or {}
    if latest.get("margin_balance") is not None:
        rank = (margin.get("pct_all") or {}).get("margin_balance")
        items.append(
            {
                "label": "两融余额",
                "value": f"{float(latest['margin_balance']):,.0f} 亿",
                "note": f"历史分位 {float(rank):.0f}%" if rank is not None else "历史分位 —",
            }
        )
    groups = (payload.get("national_team") or {}).get("groups") or []
    broad_net = [
        g.get("net_20d_yi")
        for g in groups
        if g.get("kind") == "broad" and g.get("net_20d_yi") is not None
    ]
    if broad_net:
        items.append(
            {
                "label": "宽基ETF 20日净申购",
                "value": f"{sum(broad_net):+,.0f} 亿",
                "note": "份额流代理·份额×收盘价近似",
            }
        )
    position = (payload.get("fund_position") or {}).get("latest") or {}
    if position.get("stock_pct") is not None:
        rank = position.get("pct_rank")
        rank_text = f"{float(rank):.0f}%" if rank is not None else "—"
        lag = position.get("age_days")
        items.append(
            {
                "label": "主动权益仓位",
                "value": f"{float(position['stock_pct']):.1f}%",
                "note": f"{position.get('period') or ''} · 历史分位 {rank_text}"
                + (f" · 距今 {int(lag)} 天" if lag is not None else ""),
            }
        )
    industry = payload.get("fund_industry") or {}
    rows = (industry.get("latest") or {}).get("rows") or []
    if rows:
        top = rows[0]
        lag = (industry.get("latest") or {}).get("age_days")
        items.append(
            {
                "label": "机构配置最高行业",
                "value": str(top.get("name") or "—"),
                "note": f"{float(top.get('weight_pct') or 0):.1f}% · {industry.get('as_of') or ''}"
                + (f" · 距今 {int(lag)} 天" if lag is not None else ""),
            }
        )
    return items


class Queries:
    def __init__(self, store: Store, config: Config) -> None:
        self.store = store
        self.config = config
        self.portfolio = PortfolioService(store, config)
        self._cache: dict[str, tuple[tuple, Any]] = {}
        self._lock = RLock()

    def _memo(self, key: str, build, extra: tuple = ()) -> Any:
        version = (__version__, self.store.data_stamp(), *extra)
        with self._lock:
            hit = self._cache.get(key)
            if hit is not None and hit[0] == version:
                return hit[1]
        value = build()
        with self._lock:
            self._cache[key] = (version, value)
        return value

    def flows(self, *, trend_range: str = "3y", granularity: str = "week") -> dict[str, Any]:
        flows_config = json.dumps(self.config.flows or {}, ensure_ascii=False, sort_keys=True)
        flows_tag = hashlib.sha256(flows_config.encode()).hexdigest()
        today = date.today().isoformat()
        payload = self._memo(
            f"flows:{trend_range}:{granularity}",
            lambda: {
                "margin": margin_view(self.store, trend_range=trend_range, granularity=granularity),
                "national_team": _cached_frame(
                    ("national_team", "v3", trend_range, granularity, flows_tag[:12], today),
                    self.store,
                    lambda: national_team_view(
                        self.store, self.config, trend_range=trend_range, granularity=granularity
                    ),
                ),
                "fund_position": _cached_frame(
                    ("fund_position_view", trend_range, flows_tag[:12], today),
                    self.store,
                    lambda: fund_position_view(self.store, self.config, trend_range=trend_range),
                ),
                "fund_industry": _cached_frame(
                    ("fund_industry_view", flows_tag[:12], today),
                    self.store,
                    lambda: fund_industry_view(self.store, self.config),
                ),
                "trend_range": trend_range,
                "granularity": granularity,
            },
            extra=(flows_tag, today),
        )
        payload["summary"] = _flows_summary(payload)
        return payload

    def quality(self) -> dict[str, Any]:
        return cached_data_quality(self.store, self.config)

    def source_health(self, limit: int = 600) -> dict[str, Any]:
        logs = self.store.market.fetch_log(limit)
        by: dict[str, dict[str, Any]] = {}
        for row in logs:
            name = str(row["dataset"])
            item = by.setdefault(
                name,
                {"dataset": name, "checks": 0, "failed": 0, "last_at": None,
                 "last_status": None, "last_message": ""},
            )
            item["checks"] += 1
            if str(row["status"]).startswith("failed"):
                item["failed"] += 1
            if item["last_at"] is None:
                item["last_at"] = row["at"]
                item["last_status"] = row["status"]
                item["last_message"] = str(row.get("message") or "")[:160]
        sources = sorted(by.values(), key=lambda r: str(r["last_at"]), reverse=True)
        for item in sources:
            item["fail_ratio"] = round(item["failed"] / item["checks"] * 100, 1) if item["checks"] else 0.0
            item["latest_date"] = self.store.market.latest_date(item["dataset"])
        return {"sources": sources, "checked_at": logs[0]["at"] if logs else None}

    def decision_history(self, limit: int = 12) -> list[dict[str, Any]]:
        return self.store.decisions.history(limit=limit)

    def config_hash(self) -> str:
        return policy_fingerprint(self.config.raw)
