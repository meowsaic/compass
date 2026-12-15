"""配置加载、校验与原子保存。"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from compass.paths import CONFIG

_RULE_KEYS = {
    "score_bands",
    "defensive_min",
    "max_equity",
    "min_equity",
    "rebalance_threshold",
    "lump_sum_months",
    "ai_entry_rules",
    "sell_rules",
    "certainty_caps",
    "certainty_thresholds",
    "erp_bands",
    "bucket_valuation_control",
}

# 分析流水线认识的桶 id；其余 id 必须显式声明为自定义桶，避免拼错后静默失效。
EXPECTED_BUCKET_IDS = (
    "broad",
    "resources",
    "dividend",
    "value",
    "overseas",
    "gold",
    "commodity",
    "defensive",
    "ai_watch",
)
KNOWN_BUCKET_IDS = frozenset(EXPECTED_BUCKET_IDS)
# 参与权益预算分配的战术桶：桶内权重来自 members，固定桶（防御/海外/黄金等）
# 直接按 instruments 权重分配。members 缺失时战术桶目标会被静默算成 0。
TACTICAL_BUCKET_IDS = ("broad", "resources", "dividend", "value")


class ConfigError(ValueError):
    """配置结构或取值不合法。"""


def _fail(where: str, msg: str) -> None:
    raise ConfigError(f"{where}: {msg}")


def _num(where: str, value: Any, lo: float | None = None, hi: float | None = None) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError):
        _fail(where, f"必须是数字：{value!r}")
    if lo is not None and v < lo:
        _fail(where, f"不能小于 {lo}：{v}")
    if hi is not None and v > hi:
        _fail(where, f"不能大于 {hi}：{v}")
    return v


def _date(where: str, value: Any) -> datetime:
    try:
        return datetime.fromisoformat(str(value)[:10])
    except (TypeError, ValueError):
        _fail(where, f"日期无法解析：{value!r}")


@dataclass
class Config:
    """对原始 JSON 的轻量封装：保留 raw 供算法/报告使用，同时提供类型化视图。"""

    raw: dict[str, Any]
    path: Path

    @property
    def meta(self) -> dict[str, Any]:
        return self.raw.get("meta") or {}

    @property
    def profile(self) -> dict[str, Any]:
        return self.raw.get("profile") or {}

    @property
    def flows(self) -> dict[str, Any]:
        return self.raw.get("flows") or {}

    @property
    def version(self) -> str:
        return str(self.meta.get("version", "unknown"))

    @property
    def buckets(self) -> list[dict[str, Any]]:
        return list(self.raw.get("buckets") or [])

    @property
    def artifact_runs_keep(self) -> int | None:
        """artifact_runs 自动裁剪条数；缺省为 None，表示保留全部历史。"""
        return retention_keep(self.raw)

    @property
    def instruments(self) -> list[dict[str, Any]]:
        return list(self.raw.get("instruments") or [])

    @property
    def cs_codes(self) -> list[str]:
        """配置中启用的中证指数代码，去重排序。"""
        refs = [str(m.get("ref", "")) for b in self.buckets for m in b.get("members", [])]
        return sorted({ref.split(":", 1)[1] for ref in refs if ref.startswith("cs:")})

    def save_profile(self, capital: float, monthly: float) -> None:
        if capital < 0 or monthly < 0:
            raise ConfigError("本金与月结余不能为负")
        self.raw.setdefault("profile", {})
        self.raw["profile"]["capital"] = float(capital)
        self.raw["profile"]["monthly"] = float(monthly)
        save_config(self.raw, self.path)


def load_config(path: Path | None = None) -> Config:
    p = Path(path or CONFIG)
    with open(p, encoding="utf-8") as f:
        raw = json.load(f)
    validate_config(raw)
    # 证书豁免名单是进程级抓取策略：每次加载配置都刷新，未配置时恢复为全部校验。
    from compass.sources.http import configure_tls_policy

    configure_tls_policy(raw)
    return Config(raw=raw, path=p)


def save_config(raw: dict[str, Any], path: Path | None = None) -> None:
    """原子写：先写临时文件，再 os.replace。"""
    p = Path(path or CONFIG)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(raw, f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, p)


POLICY_KEYS = ("rules", "buckets", "instruments", "engine", "industry_meta")


def retention_keep(raw: dict[str, Any]) -> int | None:
    """artifact_runs 自动裁剪条数；未显式配置时返回 None（保留全部历史）。

    该键不属于策略键，因此不参与 policy_fingerprint。
    """
    block = raw.get("retention")
    if not isinstance(block, dict):
        return None
    value = block.get("artifact_runs_per_name")
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        return None
    return value


def policy_fingerprint(raw: dict[str, Any]) -> str:
    """正式策略与计算假设的稳定指纹；个人金额和展示信息不参与。"""
    policy = {key: raw.get(key) for key in POLICY_KEYS}
    canonical = json.dumps(policy, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _declared_custom_bucket(bucket: dict[str, Any]) -> bool:
    """自定义桶必须显式声明 role 或 custom: true，否则视为拼写错误。"""
    if bucket.get("custom") is True:
        return True
    role = bucket.get("role")
    return isinstance(role, str) and bool(role.strip())


def validate_config(config: dict[str, Any]) -> None:
    """配置结构与枚举校验：非法值直接报错，避免静默切换算法。"""
    if not isinstance(config, dict):
        _fail("config", "必须是 JSON 对象")
    meta = config.get("meta") or {}
    if not str(meta.get("version", "")).strip():
        _fail("config", "缺少 meta.version")
    rules = config.get("rules")
    if not isinstance(rules, dict):
        _fail("config", "缺少 rules")
    unknown = sorted(set(rules) - _RULE_KEYS)
    if unknown:
        _fail("config", f"rules 含未知配置项：{unknown}")
    months = rules.get("lump_sum_months")
    if not isinstance(months, int) or months < 1:
        _fail("config", "rules.lump_sum_months 必须是大于等于 1 的整数")
    profile = config.get("profile") or {}
    _num("profile.capital", profile.get("capital", 0.0), 0.0)
    _num("profile.monthly", profile.get("monthly", 0.0), 0.0)
    _num("rules.rebalance_threshold", rules.get("rebalance_threshold", 0.05), 0.0, 1.0)
    thresholds = rules.get("certainty_thresholds") or {}
    if thresholds:
        high_th = _num("rules.certainty_thresholds.high", thresholds.get("high", 65), 0.0, 100.0)
        medium_th = _num("rules.certainty_thresholds.medium", thresholds.get("medium", 50), 0.0, 100.0)
        if high_th < medium_th:
            _fail("config", "certainty_thresholds 必须 high >= medium")
    score_bands = rules.get("score_bands")
    if not isinstance(score_bands, list) or len(score_bands) < 2:
        _fail("config", "rules.score_bands 必须是至少两档的列表")
    prev_score = None
    for item in score_bands:
        if not isinstance(item, (list, tuple)) or len(item) not in (2, 3):
            _fail("config", f"score_bands 档位格式错误：{item!r}")
        floor, label = float(item[0]), str(item[1]).strip()
        if not 0.0 <= floor <= 100.0:
            _fail("config", f"score_bands 分数超出 0-100：{item!r}")
        if not label:
            _fail("config", f"score_bands 标签为空：{item!r}")
        if len(item) == 3 and not str(item[2]).strip():
            _fail("config", f"score_bands 操作标签为空：{item!r}")
        if prev_score is not None and floor >= prev_score:
            _fail("config", "score_bands 阈值必须严格降序")
        prev_score = floor
    bands = rules.get("erp_bands")
    if not isinstance(bands, list) or len(bands) < 2:
        _fail("config", "rules.erp_bands 必须是至少两档的列表")
    prev = None
    for item in bands:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            _fail("config", f"erp_bands 档位格式错误：{item!r}")
        th, w = float(item[0]), float(item[1])
        if not 0.0 <= w <= 1.0:
            _fail("config", f"erp_bands 权重超出 0-1：{item!r}")
        if prev is not None and th >= prev:
            _fail("config", "erp_bands 阈值必须严格降序")
        prev = th
    prev_weight = -1.0
    for _th, w in sorted((float(x[0]), float(x[1])) for x in bands):
        if w < prev_weight - 1e-12:
            _fail("config", "erp_bands 权重必须随 ERP 升高而单调不减，否则会出现 ERP 越高权益越低")
        prev_weight = w
    bvc = rules.get("bucket_valuation_control") or {}
    if bvc:
        specs = {"": bvc}
        specs.update({str(k): v for k, v in (bvc.get("buckets") or {}).items() if isinstance(v, dict)})
        for name, spec in specs.items():
            where = f"rules.bucket_valuation_control{'.' + name if name else ''}"
            metric = str(spec.get("metric") or ("pb_pct" if name == "resources" else "pe_pct"))
            if metric not in ("pe_pct", "pb_pct", "score"):
                _fail(where, f"metric 非法：{metric!r}（可选 pe_pct/pb_pct/score）")
            if metric == "score":
                cheap = _num(f"{where}.cheap_score", spec.get("cheap_score", 70), 0.0, 100.0)
                expensive = _num(f"{where}.expensive_score", spec.get("expensive_score", 30), 0.0, 100.0)
                if cheap <= expensive:
                    _fail(where, "cheap_score 必须大于 expensive_score")
                _num(f"{where}.cheap_mult", spec.get("cheap_mult", 1.2), 0.0, 2.0)
                _num(f"{where}.expensive_mult", spec.get("expensive_mult", 0.7), 0.0, 2.0)
            else:
                high_pct = _num(f"{where}.high_pct", spec.get("high_pct", 85), 0.0, 100.0)
                low_pct = _num(f"{where}.low_pct", spec.get("low_pct", 15), 0.0, 100.0)
                if high_pct <= low_pct:
                    _fail(where, "high_pct 必须大于 low_pct")
                _num(f"{where}.high_mult", spec.get("high_mult", 0.8), 0.0, 2.0)
                _num(f"{where}.low_mult", spec.get("low_mult", 1.2), 0.0, 2.0)
            if spec.get("max_transfer") is not None:
                _num(f"{where}.max_transfer", spec.get("max_transfer"), 0.0, 0.5)
    _num("rules.max_equity", rules.get("max_equity", 0.7), 0.0, 1.0)
    _num("rules.min_equity", rules.get("min_equity", 0.0), 0.0, 1.0)
    if float(rules.get("min_equity", 0)) > float(rules.get("max_equity", 1)):
        _fail("config", "min_equity 不能大于 max_equity")
    _num("rules.defensive_min", rules.get("defensive_min", 0.3), 0.0, 1.0)
    caps = rules.get("certainty_caps") or {}
    if caps:
        high = _num("rules.certainty_caps.high", caps.get("high", 0.15), 0.0, 1.0)
        medium = _num("rules.certainty_caps.medium", caps.get("medium", 0.08), 0.0, 1.0)
        low = _num("rules.certainty_caps.low", caps.get("low", 0.04), 0.0, 1.0)
        if not high >= medium >= low > 0:
            _fail("config", "certainty_caps 必须 high >= medium >= low > 0")

    buckets = config.get("buckets")
    if not isinstance(buckets, list) or not buckets:
        _fail("config", "buckets 不能为空")
    ids: set[str] = set()
    refs: set[str] = set()
    for b in buckets:
        bid = str(b.get("id", ""))
        if not bid or bid in ids:
            _fail("config", f"bucket id 为空或重复：{bid!r}")
        ids.add(bid)
        if bid not in KNOWN_BUCKET_IDS and not _declared_custom_bucket(b):
            _fail(
                "config",
                f"bucket {bid!r} 不在已知桶 {sorted(KNOWN_BUCKET_IDS)} 中；"
                '自定义桶需在桶定义中显式声明 role（如 "role": "行业轮动"）或 "custom": true '
                "（若为拼写错误，请改成已知桶 id）",
            )
        lo, hi = float(b.get("min", 0.0)), float(b.get("max", 1.0))
        if not 0.0 <= lo <= hi <= 1.0:
            _fail("config", f"bucket {bid} 的 min/max 非法：{lo}/{hi}")
        base = float(b.get("base", 0.0))
        if base < 0:
            _fail("config", f"bucket {bid} 的 base 不能为负")
        for m in b.get("members", []):
            ref = str(m.get("ref", ""))
            if not ref or ref in refs:
                _fail("config", f"bucket {bid} 的成员 ref 为空或重复：{ref!r}")
            refs.add(ref)
            if float(m.get("weight", 0.0)) < 0:
                _fail("config", f"成员 {ref} 的 weight 不能为负")

    codes: set[str] = set()
    for ins in config.get("instruments", []):
        if ins.get("bucket") not in ids:
            _fail("config", f"标的 {ins.get('name')} 引用了不存在的 bucket：{ins.get('bucket')!r}")
        code = str(ins.get("code", "")).strip()
        if not code:
            _fail("config", f"标的 {ins.get('name')} 缺少 code")
        if code in codes:
            _fail("config", f"标的代码重复：{code}")
        codes.add(code)
        if ins.get("market") not in ("sh", "sz", "bj"):
            _fail("config", f"标的 {code} 的 market 非法：{ins.get('market')!r}")
        ref = ins.get("ref")
        if ref is not None and ref not in refs:
            _fail("config", f"标的 {code} 的 ref 不在任何桶成员中：{ref}")

    # 启用成员必须有对应启用标的（同一 ref 允许多个标的）
    active_refs = {
        str(m["ref"])
        for b in buckets
        for m in b.get("members", [])
        if m.get("active", True) and m.get("ref")
    }
    instrument_refs = {
        str(i.get("ref"))
        for i in config.get("instruments", [])
        if i.get("active", True) and i.get("ref")
    }
    missing = sorted(active_refs - instrument_refs)
    if missing:
        _fail("config", f"启用成员缺少启用标的：{missing}")
    orphan = sorted(instrument_refs - active_refs)
    if orphan:
        _fail("config", f"启用标的引用了未启用成员：{orphan}")

    # 战术桶的真实权重来自 members；桶内有启用标的却没有任何启用成员，
    # 或启用标的的 ref 不在该桶启用成员中时，分析会把目标权重静默算成 0。
    for b in buckets:
        bid = str(b.get("id", ""))
        if bid not in TACTICAL_BUCKET_IDS:
            continue
        active_ins = [
            ins
            for ins in config.get("instruments", [])
            if str(ins.get("bucket")) == bid and ins.get("active", True)
        ]
        if not active_ins:
            continue
        active_members = {
            str(m.get("ref"))
            for m in b.get("members", [])
            if m.get("active", True) and m.get("ref")
        }
        if not active_members:
            _fail(
                "config",
                f"bucket {bid} 有启用标的但 members 为空或没有启用成员；"
                "战术桶目标权重会被静默算成 0，请补齐成员或把标的移出该桶",
            )
        lost = sorted(
            str(ins.get("ref") or ins.get("code"))
            for ins in active_ins
            if str(ins.get("ref") or "") not in active_members
        )
        if lost:
            _fail(
                "config",
                f"bucket {bid} 的启用标的 {lost} 未包含在该桶启用成员中；"
                "ref 缺失或未启用会让其目标权重为 0",
            )
    tactical_base = sum(float(b.get("base", 0.0)) for b in buckets if b.get("id") in ("broad", "resources", "dividend", "value"))
    if tactical_base <= 0:
        _fail("config", "战术桶 base 合计必须大于 0")
    fixed_base = sum(float(b.get("base", 0.0)) for b in buckets if b.get("id") in ("gold", "commodity"))
    if float(rules.get("min_equity", 0.0)) + float(rules.get("defensive_min", 0.3)) + fixed_base > 1.0 + 1e-9:
        _fail("config", "min_equity + defensive_min + 黄金/商品 base 不能超过 1")

    cyclical = (config.get("industry_meta") or {}).get("cyclical")
    if not isinstance(cyclical, list) or not all(isinstance(x, str) for x in cyclical):
        _fail("config", "industry_meta.cyclical 必须是字符串代码列表")

    engine = config.get("engine")
    if not isinstance(engine, dict):
        _fail("config", "缺少 engine")
    start = _date("engine.start", engine.get("start", "2011-03-31"))
    design_end = _date("engine.design_end", engine.get("design_end", "2018-12-31"))
    valid_start = _date("engine.valid_start", engine.get("valid_start", "2019-01-01"))
    if not start < design_end < valid_start:
        _fail("config", "engine 日期必须满足 start < design_end < valid_start")
    _num("engine.cost_rate", engine.get("cost_rate", 0.001), 0.0, 0.02)
    for key, value in (engine.get("fees") or {}).items():
        _num(f"engine.fees.{key}", value, 0.0, 0.05)

    _validate_research(config)
    _validate_flows(config)
    _validate_sources(config)
    _validate_retention(config)


def _validate_sources(config: dict[str, Any]) -> None:
    """数据源选项：目前只有 TLS 证书豁免，缺省表示全部校验证书。"""
    sources = config.get("sources")
    if sources is None:
        return
    if not isinstance(sources, dict):
        _fail("sources", "必须是 JSON 对象")
    unknown = sorted(set(sources) - {"tls"})
    if unknown:
        _fail("sources", f"含未知配置项：{unknown}")
    tls = sources.get("tls")
    if tls is None:
        return
    if not isinstance(tls, dict):
        _fail("sources.tls", "必须是 JSON 对象")
    unknown = sorted(set(tls) - {"insecure_hosts"})
    if unknown:
        _fail("sources.tls", f"含未知配置项：{unknown}")
    hosts = tls.get("insecure_hosts")
    if hosts is None:
        return
    if not isinstance(hosts, list):
        _fail("sources.tls.insecure_hosts", "必须是主机名列表")
    for host in hosts:
        if not isinstance(host, str) or not host.strip() or "/" in host or ":" in host:
            _fail("sources.tls.insecure_hosts", f"只能填主机名（不含协议/端口/路径）：{host!r}")


def _validate_retention(config: dict[str, Any]) -> None:
    """历史产物保留策略：整块可省略（默认不裁剪）；显式值必须是 ≥1 的整数。"""
    retention = config.get("retention")
    if retention is None:
        return
    if not isinstance(retention, dict):
        _fail("retention", "必须是 JSON 对象")
    unknown = sorted(set(retention) - {"artifact_runs_per_name"})
    if unknown:
        _fail("retention", f"含未知配置项：{unknown}")
    if "artifact_runs_per_name" not in retention:
        return
    keep = retention["artifact_runs_per_name"]
    if isinstance(keep, bool) or not isinstance(keep, int) or keep < 1:
        _fail("retention.artifact_runs_per_name", "必须是大于等于 1 的整数")


def _validate_research(config: dict[str, Any]) -> None:
    research = config.get("research")
    if research is None:
        return
    if not isinstance(research, dict):
        _fail("research", "必须是 JSON 对象")
    for key in ("long_window", "stress"):
        block = research.get(key) or {}
        if block and block.get("start") is not None:
            _date(f"research.{key}.start", block["start"])


def _validate_probe_codes(where: str, block: dict[str, Any]) -> None:
    """探测代码用于挑出仍在披露的基金；非法代码会被数据源静默跳过。"""
    codes = block.get("probe_codes")
    if codes is None:
        return
    if not isinstance(codes, list):
        _fail(where, "必须是 6 位数字代码列表")
    for code in codes:
        if len(str(code)) != 6 or not str(code).isdigit():
            _fail(where, f"探测代码必须是 6 位数字：{code!r}")


def _validate_flows(config: dict[str, Any]) -> None:
    flows = config.get("flows")
    if flows is None:
        return
    if not isinstance(flows, dict):
        _fail("flows", "必须是 JSON 对象")
    margin = flows.get("margin") or {}
    if margin:
        _date("flows.margin.start", margin.get("start", "2012-09-27"))
    nt = flows.get("national_team") or {}
    if nt:
        _date("flows.national_team.start", nt.get("start", "2023-01-01"))
        seen_codes: set[str] = set()
        for etf in nt.get("etfs") or []:
            code = str(etf.get("code", ""))
            if len(code) != 6 or not code.isdigit():
                _fail("flows.national_team.etfs", f"ETF 代码必须是 6 位数字：{code!r}")
            if etf.get("market") not in ("sh", "sz"):
                _fail("flows.national_team.etfs", f"{code} 的 market 必须是 sh/sz")
            if etf.get("kind") not in ("broad", "sector"):
                _fail("flows.national_team.etfs", f"{code} 的 kind 必须是 broad/sector")
            if code in seen_codes:
                _fail("flows.national_team.etfs", f"ETF 代码重复会重复计数：{code}")
            seen_codes.add(code)
    fp = flows.get("fund_position") or {}
    if fp:
        types = fp.get("types")
        if not isinstance(types, list) or not types or not all(isinstance(t, str) and t.strip() for t in types):
            _fail("flows.fund_position.types", "必须是非空的基金类型字符串列表")
        workers = int(fp.get("workers", 8))
        if not 1 <= workers <= 32:
            _fail("flows.fund_position.workers", "必须在 1-32 之间")
        rate = float(fp.get("rate_limit", 5.0))
        if not 0.5 <= rate <= 20:
            _fail("flows.fund_position.rate_limit", "必须在 0.5-20 之间（东财对突发并发会返回空页）")
        max_fetch = int(fp.get("max_fetch", 600))
        if max_fetch < 1:
            _fail("flows.fund_position.max_fetch", "必须大于 0；单次抓取上限用于规避东财风控")
        _validate_probe_codes("flows.fund_position.probe_codes", fp)
    fi = flows.get("fund_industry") or {}
    if fi:
        workers = int(fi.get("workers", 8))
        if not 1 <= workers <= 32:
            _fail("flows.fund_industry.workers", "必须在 1-32 之间")
        rate = float(fi.get("rate_limit", 2.5))
        if not 0.5 <= rate <= 20:
            _fail("flows.fund_industry.rate_limit", "必须在 0.5-20 之间")
        if int(fi.get("max_fetch", 600)) < 1:
            _fail("flows.fund_industry.max_fetch", "必须大于 0")
        if int(fi.get("top_periods", 2)) < 1:
            _fail("flows.fund_industry.top_periods", "必须大于 0")
        _validate_probe_codes("flows.fund_industry.probe_codes", fi)
