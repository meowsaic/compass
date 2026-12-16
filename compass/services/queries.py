"""Web/CLI 共享读模型：只读产物、金额计划与轻量计算。

读模型是（数据库内容, 配置）的纯函数。本地单用户数据每天最多更新一次，
因此按数据库文件状态做进程内缓存：任何写入都会改变主库/WAL 的文件状态，
缓存自动失效，不需要各业务路径手工维护版本号。
"""
from __future__ import annotations

import hashlib
import json
from datetime import date, datetime
from threading import RLock
from typing import Any

from compass import __version__
from compass.config import Config, policy_fingerprint
from compass.domain.allocation import instrument_amounts
from compass.services.data_quality import assess_data_quality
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
        """按（数据库内容, 额外键）缓存；返回值视为只读，调用方不得原地修改。"""
        version = (self.store.data_stamp(), *extra)
        with self._lock:
            hit = self._cache.get(key)
            if hit is not None and hit[0] == version:
                return hit[1]
        value = build()
        with self._lock:
            self._cache[key] = (version, value)
        return value

    def analysis(self) -> dict[str, Any]:
        profile = self.config.profile
        return self._memo(
            "analysis",
            self._build_analysis,
            extra=(self.config.version, str(profile.get("capital")), str(profile.get("monthly"))),
        )

    def _build_analysis(self) -> dict[str, Any]:
        payload = self.store.artifacts.get("analysis") or {}
        if not payload:
            return {}
        # artifact 是历史快照；当前 profile 是用户可编辑的展示/记账输入。
        # 只重算金额，不改变任何目标权重、评分或策略结论。
        payload = self.with_current_profile(payload)
        payload["erp_history"] = self.erp_history()
        return payload

    def with_current_profile(self, payload: dict[str, Any]) -> dict[str, Any]:
        result = {**payload, "profile": self.config.profile}
        try:
            capital = float(self.config.profile.get("capital", 0) or 0)
            monthly = float(self.config.profile.get("monthly", 0) or 0)
        except (TypeError, ValueError):
            return result
        months = int((payload.get("rules") or {}).get("lump_sum_months", 12))
        instruments = []
        for ins in payload.get("instruments", []):
            item = dict(ins)
            weight = float(item.get("target_weight", 0) or 0)
            item.update(instrument_amounts(capital * weight, monthly * weight, months, capital))
            item["monthly_new_ratio"] = weight
            instruments.append(item)
        buckets = []
        for bucket in payload.get("buckets", []):
            item = dict(bucket)
            weight = float(item.get("target", 0) or 0)
            item["target_amount"] = round(capital * weight, 2)
            item["monthly_amount"] = round(monthly * weight, 2)
            buckets.append(item)
        result["instruments"] = instruments
        result["buckets"] = buckets
        return result

    def backtest(self) -> dict[str, Any]:
        return self._memo("backtest", lambda: self.store.artifacts.get("backtest") or {})

    def flows(self, *, trend_range: str = "3y", granularity: str = "week") -> dict[str, Any]:
        flows_config = json.dumps(self.config.raw.get("flows") or {}, ensure_ascii=False, sort_keys=True)
        flows_tag = hashlib.sha256(flows_config.encode()).hexdigest()
        # 视图按“今天”判断哪些报告期已到披露截止日，跨天必须重算：
        # 每天零点过后可能多出一期可用数据，缓存键必须带上自然日。
        today = date.today().isoformat()
        payload = self._memo(
            f"flows:{trend_range}:{granularity}",
            lambda: {
                "margin": margin_view(self.store, trend_range=trend_range, granularity=granularity),
                # 国家队面板要逐 ETF 扫描份额/价格长表，跨进程复用上次结果；
                # 配置里的 ETF 池与窗口会影响输出，因此并入缓存键。
                # v2：share_flow_proxy 改为固定 broad 作用域并新增 scope/scope_count，
                # 旧缓存结构不含这些字段，必须换键失效，不能只依赖数据库 data_stamp。
                "national_team": _cached_frame(
                    ("national_team", "v2", trend_range, granularity, flows_tag[:12], today),
                    self.store,
                    lambda: national_team_view(
                        self.store, self.config, trend_range=trend_range, granularity=granularity
                    ),
                ),
                # 基金仓位/行业视图要反复切片宽表（单个视图上百次 dropna），
                # 结果只随数据库、配置与可用日判断变化，与 granularity 无关，因此单独缓存。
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
        # 摘要只是把四个面板的关键数字提到顶部，避免每次都要滚完整页才能形成判断。
        payload["summary"] = _flows_summary(payload)
        return payload

    def quality(self) -> dict[str, Any]:
        # 质量检查按自然日计算新鲜度；跨天必须重新评估，不能复用昨天的结论。
        return self._memo(
            "quality",
            lambda: assess_data_quality(self.store, self.config),
            extra=(date.today().isoformat(), policy_fingerprint(self.config.raw)),
        )

    def portfolio_view(self, analysis: dict[str, Any] | None = None) -> dict[str, Any]:
        view = self.portfolio.view(analysis if analysis is not None else self.analysis())
        view["has_account"] = self.store.portfolio.has_account()
        return view

    def freshness(self) -> dict[str, Any]:
        analysis = self.analysis()
        as_of_all = analysis.get("as_of") or {}
        as_of = as_of_all.get("sw")
        age = None
        if as_of:
            try:
                age = (datetime.now().date() - datetime.strptime(str(as_of)[:10], "%Y-%m-%d").date()).days
            except ValueError:
                age = None
        info = self.store.artifacts.info("analysis")
        current_hash = policy_fingerprint(self.config.raw)
        artifact_hash = str(analysis.get("config_hash") or (info.config_hash if info else "") or "")
        artifact_engine = str(analysis.get("engine_version") or (info.engine_version if info else "") or "")
        reasons: list[str] = []
        if not analysis:
            reasons.append("缺少分析产物，请先运行 update")
        elif not as_of:
            reasons.append("分析产物缺少数据截止日")
        if info and info.config_version != self.config.version:
            reasons.append(f"配置版本 {info.config_version} ≠ 当前 {self.config.version}")
        if artifact_hash and artifact_hash != current_hash:
            reasons.append("配置指纹已变化，请重算分析")
        if artifact_engine and artifact_engine != __version__:
            reasons.append(f"引擎版本 {artifact_engine} ≠ 当前 {__version__}")
        latest_data: dict[str, str] = {}
        for label, dataset in (("sw", "sw_daily"), ("cs", "cs_index"), ("treasury", "treasury")):
            latest = self.store.market.latest_date(dataset)
            if latest:
                latest_data[label] = str(latest)[:10]
            old = str(as_of_all.get(label) or "")[:10]
            if old and label in latest_data and old < latest_data[label]:
                reasons.append(f"{dataset} 已更新到 {latest_data[label]}，分析截至 {old}")
        if age is not None and age > 10:
            reasons.append(f"分析已 {age} 天未重算（阈值 10 天）")
        return {
            "as_of": as_of,
            "age_days": age,
            "stale": bool(reasons),
            "reasons": reasons,
            "latest_data": latest_data,
            "config_version": self.config.version,
            "artifact_version": info.config_version if info else None,
            "config_hash": current_hash,
            "artifact_hash": artifact_hash or None,
            "engine_version": __version__,
            "artifact_engine_version": artifact_engine or None,
            "generated_at": info.generated_at if info else None,
        }

    def decision_snapshots(self, limit: int = 12) -> dict[str, Any]:
        """分析快照的相邻对比：ERP、权益目标与各桶目标的真实变化。

        同一天多次运行只保留最后一条——否则反复刷新会把“没有变化”淹没在噪声里。
        日期去重下沉到 SQL，只解析最终展示的 <= limit 份 payload；结果按数据库
        内容缓存，前端轮询不会重复解析。
        """
        limit = max(1, int(limit))
        return self._memo(f"decision_snapshots:{limit}", lambda: self._build_decision_snapshots(limit))

    def _build_decision_snapshots(self, limit: int) -> dict[str, Any]:
        runs = self.store.artifacts.recent_daily_runs("analysis", limit=limit)
        ordered = sorted(runs, key=lambda r: str(r["generated_at"]), reverse=True)[:limit]
        if not ordered:
            return {"snapshots": [], "latest": {}, "prev": None, "changes": [], "bucket_changes": []}
        snapshots = []
        for run in ordered:
            payload = run["payload"] or {}
            snapshots.append(
                {
                    "id": run["id"],
                    "generated_at": run["generated_at"],
                    "data_as_of": run["data_as_of"],
                    "erp": payload.get("erp"),
                    "equity_target": payload.get("equity_target"),
                    "buckets": [
                        {"id": b.get("id"), "name": b.get("name"), "target": b.get("target")}
                        for b in (payload.get("buckets") or [])
                    ],
                }
            )
        latest = snapshots[0]
        prev = snapshots[1] if len(snapshots) > 1 else None
        changes: list[dict[str, Any]] = []
        bucket_changes: list[dict[str, Any]] = []
        if prev:
            for key, label in (("erp", "ERP"), ("equity_target", "权益目标")):
                old, new = prev.get(key), latest.get(key)
                if old is not None and new is not None and abs(float(new) - float(old)) > 1e-9:
                    changes.append(
                        {"field": key, "label": label, "from": old, "to": new,
                         "delta": round(float(new) - float(old), 6)}
                    )
            old_buckets = {str(b["id"]): b for b in prev.get("buckets") or []}
            for bucket in latest.get("buckets") or []:
                old = old_buckets.get(str(bucket["id"]))
                if old is None:
                    continue
                a, b = old.get("target"), bucket.get("target")
                if a is None or b is None or abs(float(b) - float(a)) <= 1e-4:
                    continue
                bucket_changes.append(
                    {"id": bucket["id"], "name": bucket["name"], "from": a, "to": b,
                     "delta": round(float(b) - float(a), 6)}
                )
        return {
            "snapshots": snapshots,
            "latest": latest,
            "prev": prev,
            "changes": changes,
            "bucket_changes": bucket_changes,
        }

    def source_health(self, limit: int = 600) -> dict[str, Any]:
        """各数据源最近的抓取健康度：成功/失败次数、最近状态与库内最新日期。"""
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

    def erp_history(self) -> list[dict[str, Any]]:
        return self._memo("erp_history", self._build_erp_history)

    def _build_erp_history(self) -> list[dict[str, Any]]:
        df = self.store.market.load_frame("erp_history", ref="")
        if df.empty or "erp" not in df:
            return []
        series = df["erp"].dropna()
        return [{"date": str(index.date()), "erp": float(value)} for index, value in series.items()]
