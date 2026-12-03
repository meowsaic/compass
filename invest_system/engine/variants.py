# -*- coding: utf-8 -*-
"""策略变体：在基准配置上叠加参数，不复制回测逻辑。"""
from __future__ import annotations

import copy


def _relax_bucket_mins(cfg: dict) -> None:
    """海外占比提高后，A 股战术仓变小，同步下调各桶的绝对下限，避免约束冲突。"""
    mins = {"broad": 0.08, "resources": 0.05, "dividend": 0.03, "value": 0.04}
    for b in cfg["buckets"]:
        if b["id"] in mins:
            b["min"] = mins[b["id"]]


def _set_overseas(cfg: dict, pct: float) -> None:
    b = next(x for x in cfg["buckets"] if x["id"] == "overseas")
    b["base"], b["min"], b["max"] = pct, max(0.05, pct - 0.05), pct + 0.05


DIV_MEMBERS = {
    "sw:801780": {"ref": "sw:801780", "name": "银行", "kind": "industry", "cyclical": False, "certainty_qual": 2},
    "cs:H30269": {"ref": "cs:H30269", "name": "红利低波50", "kind": "index", "certainty_qual": 3},
    "cs:930955": {"ref": "cs:930955", "name": "红利低波100", "kind": "index", "certainty_qual": 3},
}


def _set_dividend(cfg: dict, weights: dict[str, float]) -> None:
    """替换红利桶成员；930955 需要补一只对应 ETF 才能映射到组合。"""
    b = next(x for x in cfg["buckets"] if x["id"] == "dividend")
    b["members"] = [dict(DIV_MEMBERS[ref], weight=w) for ref, w in weights.items() if w > 0]
    for ins in cfg["instruments"]:
        if ins["bucket"] == "dividend":
            ins["active"] = ins.get("ref") in weights
    if weights.get("cs:930955") and not any(i.get("ref") == "cs:930955" for i in cfg["instruments"]):
        cfg["instruments"].append(
            {
                "bucket": "dividend",
                "name": "红利低波100ETF景顺",
                "code": "515100",
                "market": "sh",
                "weight": weights["cs:930955"],
                "otc": "场外搜：中证红利低波动100指数基金 / ETF联接A",
                "ref": "cs:930955",
            }
        )


NINE_SETS = {
    "nine_a": {
        "broad": {"cs:000300": 0.6, "cs:000905": 0.4},
        "resources": {"sw:801050": 1.0},
        "dividend": {"cs:930955": 0.6, "sw:801780": 0.4},
        "value": {"sw:801150": 1.0},
    },
    "nine_b": {
        "broad": {"cs:000300": 1.0},
        "resources": {"sw:801050": 0.6, "sw:801160": 0.4},
        "dividend": {"cs:930955": 0.6, "sw:801780": 0.4},
        "value": {"sw:801150": 1.0},
    },
    "nine_c": {
        "broad": {"cs:000300": 1.0},
        "resources": {"sw:801050": 1.0},
        "dividend": {"cs:930955": 0.6, "sw:801780": 0.4},
        "value": {"sw:801150": 0.6, "sw:801120": 0.4},
    },
}


def _set_active_members(cfg: dict, mapping: dict[str, dict[str, float]]) -> None:
    """按桶替换 active 成员并同步 instruments；用于 7 只/9 只等持仓数量对照。"""
    spec: dict[str, dict] = {}
    for b in cfg["buckets"]:
        for m in b.get("members", []):
            spec[m["ref"]] = {k: v for k, v in m.items() if k not in ("weight", "active")}
    for bid, weights in mapping.items():
        b = next((x for x in cfg["buckets"] if x["id"] == bid), None)
        if b is None:
            continue
        b["members"] = [
            dict(
                spec.get(ref, {"ref": ref, "name": ref, "kind": "index", "certainty_qual": 3}),
                weight=w,
                active=True,
            )
            for ref, w in weights.items()
            if w > 0
        ]
        for ins in cfg["instruments"]:
            if ins["bucket"] == bid:
                ins["active"] = ins.get("ref") in weights


def overlay_config(base: dict, variant: str) -> dict:
    """在基准配置上叠加策略变体，用于样本外/敏感性比较。"""
    cfg = copy.deepcopy(base)
    rules = cfg["rules"]
    # 配置文件默认简版；评分类变体在这里显式打开倾斜
    rules["weighting"] = "scored"
    if variant in ("base", "static_weights"):
        rules["weighting"] = "simple"
    elif variant == "full20":
        # 历史对照：把候选池全部激活，回到 20 只完整持仓
        rules["weighting"] = "simple"
        for b in cfg["buckets"]:
            for m in b.get("members", []):
                m["active"] = True
        for ins in cfg["instruments"]:
            if ins["bucket"] != "ai_watch":
                ins["active"] = True
    elif variant == "full20_scored":
        # 旧复杂版：激活全部候选，桶级和成员级都按机会分倾斜
        rules["certainty_qual_weight"] = 0.0
        for b in cfg["buckets"]:
            for m in b.get("members", []):
                m["active"] = True
        for ins in cfg["instruments"]:
            if ins["bucket"] != "ai_watch":
                ins["active"] = True
    elif variant in ("div_core", "div_core_eq80"):
        # 红利核心化：红利 22%、宽基 15%、行业卫星 18%
        rules["weighting"] = "simple"
        for b in cfg["buckets"]:
            if b["id"] == "broad":
                b["base"], b["min"], b["max"] = 0.15, 0.10, 0.20
            elif b["id"] == "resources":
                b["base"] = 0.10
            elif b["id"] == "dividend":
                b["base"], b["min"], b["max"] = 0.22, 0.10, 0.30
            elif b["id"] == "value":
                b["base"] = 0.08
            elif b["id"] == "defensive":
                b["base"] = 0.35
        if variant == "div_core_eq80":
            rules["equity_target_bands"] = [[75, 0.78], [60, 0.72], [45, 0.62], [30, 0.52], [0, 0.42]]
            rules["max_equity"] = 0.80
            rules["defensive_min"] = 0.15
    elif variant == "eq80":
        # 放宽非固收上限：权益最高 75% + 黄金 5% = 80%
        rules["weighting"] = "simple"
        rules["equity_target_bands"] = [[75, 0.78], [60, 0.72], [45, 0.62], [30, 0.52], [0, 0.42]]
        rules["max_equity"] = 0.80
        rules["defensive_min"] = 0.15
    elif variant in NINE_SETS:
        rules["weighting"] = "simple"
        _set_active_members(cfg, NINE_SETS[variant])
    elif variant == "qual_40":
        rules["certainty_qual_weight"] = 0.4
    elif variant == "quant_only":
        rules["certainty_qual_weight"] = 0.0
    elif variant == "pure_valuation":
        rules["opportunity_certainty_weight"] = 0.0
    elif variant == "cert_02":
        rules["certainty_qual_weight"] = 0.2
    elif variant == "simple_valuation":
        # 单因子方案：桶级按估值倾斜，桶内固定，不做确定性叠加
        rules["certainty_qual_weight"] = 0.0
        rules["opportunity_certainty_weight"] = 0.0
        rules["member_multiplier_bands"] = [[0, 1.0]]
    elif variant == "no_member_tilt":
        rules["member_multiplier_bands"] = [[0, 1.0]]
    elif variant in ("cyclical_trim", "cyclical_swing"):
        rules["certainty_qual_weight"] = 0.0
        b = next(x for x in cfg["buckets"] if x["id"] == "resources")
        b["min"] = 0.05
        b["member_multiplier_bands"] = [[75, 1.4], [60, 1.15], [45, 1.0], [30, 0.2], [0, 0.0]]
        if variant == "cyclical_trim":
            b["multiplier_bands"] = [[75, 1.3], [60, 1.1], [45, 1.0], [30, 0.5], [0, 0.3]]
        else:
            b["max"] = 0.28
            b["multiplier_bands"] = [[75, 2.0], [60, 1.4], [45, 1.0], [30, 0.5], [0, 0.3]]
    elif variant in ("cyclical_px", "cyclical_px_strong"):
        rules["certainty_qual_weight"] = 0.0
        b = next(x for x in cfg["buckets"] if x["id"] == "resources")
        b["min"] = 0.05
        if variant == "cyclical_px":
            rules["cyclical_take_profit"] = {
                "high_pct": 80, "high_mult": 0.5,
                "low_pct": 20, "low_mult": 1.2, "low_score": 45,
            }
        else:
            rules["cyclical_take_profit"] = {
                "high_pct": 75, "high_mult": 0.4,
                "low_pct": 25, "low_mult": 1.3, "low_score": 45,
            }
    elif variant in (
        "div_930955", "div_100_h", "div_100_930", "div_mix3",
        "div_core_h", "div_core_930", "old_div",
    ):
        rules["weighting"] = "simple"
        rules["certainty_qual_weight"] = 0.0
        if variant == "old_div":
            db = next(x for x in cfg["buckets"] if x["id"] == "dividend")
            db["base"], db["min"], db["max"] = 0.08, 0.04, 0.12
            rb = next(x for x in cfg["buckets"] if x["id"] == "resources")
            rb["base"] = 0.20
            vb = next(x for x in cfg["buckets"] if x["id"] == "value")
            vb["base"] = 0.16
            _set_dividend(cfg, {"sw:801780": 0.5, "cs:H30269": 0.5})
        elif variant == "div_930955":
            _set_dividend(cfg, {"sw:801780": 0.5, "cs:930955": 0.5})
        elif variant == "div_100_h":
            _set_dividend(cfg, {"cs:H30269": 1.0})
        elif variant == "div_100_930":
            _set_dividend(cfg, {"cs:930955": 1.0})
        elif variant == "div_mix3":
            _set_dividend(cfg, {"sw:801780": 0.4, "cs:H30269": 0.3, "cs:930955": 0.3})
        else:
            if variant == "div_core_h":
                _set_dividend(cfg, {"cs:H30269": 1.0})
            else:
                _set_dividend(cfg, {"cs:930955": 1.0})
    elif variant in ("overseas_15", "overseas_20", "overseas_25"):
        pct = int(variant.split("_")[1]) / 100.0
        _set_overseas(cfg, pct)
        _relax_bucket_mins(cfg)
    elif variant == "quant_overseas_20":
        rules["certainty_qual_weight"] = 0.0
        _set_overseas(cfg, 0.20)
        _relax_bucket_mins(cfg)
    elif variant in ("core_overseas20", "core_overseas25"):
        pct = 0.20 if variant.endswith("20") else 0.25
        rules["certainty_qual_weight"] = 0.0
        _set_overseas(cfg, pct)
        core = {
            "broad": (0.20, 0.08, 0.18),
            "resources": (0.16, 0.05, 0.22),
            "dividend": (0.08, 0.03, 0.12),
            "value": (0.12, 0.04, 0.18),
        }
        for b in cfg["buckets"]:
            if b["id"] in core:
                b["base"], b["min"], b["max"] = core[b["id"]]
    elif variant == "gold_10":
        rules["gold_weight"] = 0.10
    elif variant == "erp09_div26":
        # 低风险取向：ERP 权益上限 ×0.9（70%→63%），红利核心 26%（宽基让出 4pp）
        rules["weighting"] = "simple"
        rules["erp_bands"] = [
            [th, min(0.78, max(0.35, w * 0.9))] for th, w in rules["erp_bands"]
        ]
        for b in cfg["buckets"]:
            if b["id"] == "dividend":
                b["base"] = 0.26
            elif b["id"] == "broad":
                b["base"] = 0.11
    elif variant in ("rp1", "rp05"):
        # 风险平价：ERP 定权益总仓位不变，境内四桶按滚动波动率倒数分配资本
        rules["weighting"] = "simple"
        rules["risk_parity"] = 1.0 if variant == "rp1" else 0.5
    elif variant == "nogoldsoy":
        # 去掉黄金与豆粕，10pp 全部转入权益（权益上限 73%，防御 27%）
        rules["weighting"] = "simple"
        rules["gold_weight"] = 0.0
        rules["max_equity"] = 0.80
        rules["erp_bands"] = [
            [th, min(0.78, w + 0.10)] for th, w in rules["erp_bands"]
        ]
        for b in cfg["buckets"]:
            if b["id"] == "commodity":
                b["base"], b["min"], b["max"] = 0.0, 0.0, 0.0
        for ins in cfg["instruments"]:
            if ins["bucket"] in ("gold", "commodity"):
                ins["active"] = False
    else:
        raise ValueError(f"未知变体：{variant}")
    return cfg


VARIANT_LABELS = {
    "base": "当前配置",
    "qual_40": "旧版(定性40%)",
    "quant_only": "复杂-估值×确定性",
    "pure_valuation": "纯估值",
    "cert_02": "定性权重0.2",
    "static_weights": "简版-季度",
    "full20": "20只完整版（旧）",
    "nine_a": "9只-宽基+红利",
    "nine_b": "9只-资源+红利",
    "nine_c": "9只-红利+价值",
    "full20_scored": "20只+机会分倾斜",
    "div_core": "红利核心化",
    "div_core_eq80": "红利核心+80%",
    "eq80": "80%非固收",
    "simple_equity": "简版-季度",
    "simple_valuation": "中档-纯估值",
    "no_member_tilt": "桶内不倾斜",
    "cyclical_trim": "周期低吸高抛",
    "cyclical_swing": "周期摆动",
    "cyclical_px": "周期价格止盈",
    "cyclical_px_strong": "周期强止盈",
    "div_930955": "银行50+低波100",
    "div_100_h": "纯低波50",
    "div_100_930": "纯低波100",
    "div_mix3": "银行40+双低波",
    "div_core_h": "红利核心(低波50)",
    "div_core_930": "红利核心(低波100)",
    "old_div": "旧红利(银行50+低波50)",
    "overseas_15": "海外15%",
    "overseas_20": "海外20%",
    "overseas_25": "海外25%",
    "quant_overseas_20": "纯量化+海外20%",
    "core_overseas20": "宽基核心+海外20%",
    "core_overseas25": "宽基核心+海外25%",
    "gold_10": "黄金10%",
    "erp09_div26": "ERP×0.9+红利26%",
    "rp1": "风险平价1/σ",
    "rp05": "风险平价1/√σ",
    "nogoldsoy": "无金豆-纯权益",
}


