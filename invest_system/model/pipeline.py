# -*- coding: utf-8 -*-
"""分析流水线：raw + config -> analysis。"""
from __future__ import annotations

import math
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

from core.format import band_lookup, clamp, safe_float
from core.io import now_str, write_json
from core.paths import DATA
from model.allocation import _erp_from_raw, _mult, _pe_pct, allocate_with_caps
from model.industries import SCHEMA_VERSION, cyclical_codes, name_overrides
from model.valuation import attach_certainty, build_index_metrics, build_industry_metrics, score_asset


def _py(v: Any) -> Any:
    if isinstance(v, dict):
        return {k: _py(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_py(x) for x in v]
    if isinstance(v, tuple):
        return [_py(x) for x in v]
    if hasattr(v, "item"):
        try:
            return v.item()
        except Exception:
            pass
    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
        return None
    return v


def build_analysis(
    raw: dict,
    config: dict,
    write: bool = True,
    cache: dict | None = None,
    as_of: str | None = None,
) -> dict:
    treasury = float(raw["treasury"]["value"])
    # 回测会反复调用本函数；估值/确定性原始指标只与"数据截止日"有关，与配置无关，可按日期缓存
    cache_key = None
    if cache is not None:
        if as_of is not None:
            cache_key = as_of
        else:
            sw_hist = raw.get("sw_monthly")
            cache_key = (
                str(pd.to_datetime(sw_hist["date"]).max().date())
                if sw_hist is not None and len(sw_hist)
                else "empty"
            )
    if cache_key is not None and cache_key in cache:
        industries, indices = cache[cache_key]
    else:
        industries = build_industry_metrics(raw, config)
        indices = build_index_metrics(raw, config)
        if cache_key is not None:
            cache[cache_key] = (industries, indices)

    # 标记每个资产属于哪个桶
    ref_bucket: dict[str, str] = {}
    ref_cyclical: dict[str, bool] = {}
    for b in config["buckets"]:
        for m in b.get("members", []):
            ref_bucket[m["ref"]] = b["id"]
            if "cyclical" in m:
                ref_cyclical[m["ref"]] = bool(m["cyclical"])

    cyclical_set = cyclical_codes(config)
    assets: dict[str, dict] = {}
    for a in industries:
        ref = a["ref"]
        cyclical = ref_cyclical.get(ref, a["code"] in cyclical_set)
        scored = score_asset(a, treasury, config, cyclical=cyclical)
        scored["bucket"] = ref_bucket.get(ref, "other")
        assets[ref] = scored
    for a in indices:
        ref = a["ref"]
        scored = score_asset(a, treasury, config, cyclical=False)
        scored["bucket"] = ref_bucket.get(ref, "other")
        assets[ref] = scored

    # 行业级确定性 + 机会分（估值 × 确定性）
    attach_certainty(assets, config)

    # 精选模式：候选池不删除，但每个权益桶当期只持有机会分最高的 N 只
    cfg_rules = config["rules"]
    pick_n = int(cfg_rules.get("pick_top_n", 0) or 0)
    members_by_bucket: dict[str, list] = {}
    for b in config["buckets"]:
        ms = [m for m in b.get("members", []) if m.get("active", True)]
        if pick_n and b["id"] in ("broad", "resources", "dividend", "value") and len(ms) > pick_n:
            ms = sorted(
                ms,
                key=lambda m: assets.get(m["ref"], {}).get("score", 50.0),
                reverse=True,
            )[:pick_n]
        members_by_bucket[b["id"]] = ms

    # 估值纪律：权益桶自身估值分位极端时降权/加回；资源用 PB，其余用 PE。
    # base_config = config 原值；base_adjusted = 估值纪律后的基准，二者分开输出。
    base_config = {b["id"]: float(b["base"]) for b in config["buckets"]}
    base_adj = dict(base_config)
    bvc = cfg_rules.get("bucket_valuation_control") or {}
    if bvc:
        for bid in ("broad", "resources", "dividend", "value"):
            ms = members_by_bucket.get(bid) or []
            if not ms:
                continue
            a = assets.get(ms[0]["ref"])
            if not a:
                continue
            pct = a.get("pb_pct") if bid == "resources" else a.get("pe_pct")
            if pct is None:
                continue
            if pct >= float(bvc.get("high_pct", 85)):
                mult = float(bvc.get("high_mult", 0.8))
            elif pct <= float(bvc.get("low_pct", 15)):
                mult = float(bvc.get("low_mult", 1.2))
            else:
                mult = 1.0
            if mult != 1.0:
                diff = base_adj[bid] * (1 - mult)
                base_adj[bid] *= mult
                dest = "defensive" if bid == "broad" else "broad"
                base_adj[dest] = base_adj.get(dest, 0.0) + diff

    # 桶评分
    buckets = []
    for b in config["buckets"]:
        members = members_by_bucket[b["id"]]
        if b.get("score_type") == "fixed" or not members:
            val_score = 50.0
            cert_score = 60.0
            score = 55.0
        else:
            total_w = 0.0
            total_v = 0.0
            total_c = 0.0
            total_o = 0.0
            for m in members:
                a = assets.get(m["ref"])
                if a and a.get("score") is not None:
                    total_w += float(m["weight"])
                    total_v += float(m["weight"]) * float(a.get("valuation_score", a["score"]))
                    total_c += float(m["weight"]) * float(a.get("certainty_score", 50))
                    total_o += float(m["weight"]) * float(a["score"])
            if total_w > 0:
                val_score = total_v / total_w
                cert_score = total_c / total_w
                score = total_o / total_w
            else:
                val_score = cert_score = score = 50.0
        val_score = round(clamp(val_score, 0, 100), 1)
        cert_score = round(clamp(cert_score, 0, 100), 1)
        score = round(clamp(score, 0, 100), 1)
        temp, action = band_lookup(score, config["rules"]["score_bands"])[1:3]
        px_vals = []
        for m in members:
            a = assets.get(m["ref"])
            if a and a.get("px_pct_36") is not None:
                px_vals.append((float(a["px_pct_36"]), float(m["weight"])))
        px_pct = (
            round(sum(v * w for v, w in px_vals) / sum(w for _, w in px_vals), 1)
            if px_vals
            else None
        )
        buckets.append(
            {
                "id": b["id"],
                "name": b["name"],
                "base": float(base_config.get(b["id"], b["base"])),
                "base_config": float(base_config.get(b["id"], b["base"])),
                "base_adjusted": float(base_adj.get(b["id"], b["base"])),
                "min": float(b.get("min", 0)),
                "max": float(b.get("max", 1)),
                "score_type": b.get("score_type", "weighted"),
                "valuation_score": val_score,
                "certainty_score": cert_score,
                "opportunity_score": score,
                "score": score,
                "px_pct_36": px_pct,
                "temperature": temp,
                "action": action,
                "members": members,
            }
        )
    bucket_map = {b["id"]: b for b in buckets}

    # 整体分数与权益目标
    scored_ids = ["broad", "resources", "dividend", "value"]
    if config["rules"].get("ai_enabled"):
        scored_ids.append("ai_watch")
    den = sum(bucket_map[i]["base_adjusted"] for i in scored_ids if i in bucket_map)
    overall_v = sum(bucket_map[i]["base_adjusted"] * bucket_map[i]["valuation_score"] for i in scored_ids if i in bucket_map)
    overall_c = sum(bucket_map[i]["base_adjusted"] * bucket_map[i]["certainty_score"] for i in scored_ids if i in bucket_map)
    overall_o = sum(bucket_map[i]["base_adjusted"] * bucket_map[i]["score"] for i in scored_ids if i in bucket_map)
    if den:
        overall_v, overall_c, overall = overall_v / den, overall_c / den, overall_o / den
    else:
        overall_v = overall_c = overall = 50.0
    overall_v = round(overall_v, 1)
    overall_c = round(overall_c, 1)
    overall = round(overall, 1)
    overall_temp, overall_action = band_lookup(overall, config["rules"]["score_bands"])[1:3]

    rules = config["rules"]
    # 简版权重模式：估值只决定权益总仓位，桶权重和桶内权重保持固定
    simple_mode = rules.get("weighting", "simple") == "simple"
    if rules.get("equity_signal") == "erp":
        erp_value = _erp_from_raw(raw)
        equity_target = float(band_lookup(erp_value, rules.get("erp_bands", rules["equity_target_bands"]))[1])
    else:
        erp_value = None
        equity_target = float(band_lookup(overall, rules["equity_target_bands"])[1])
    gold = float(rules["gold_weight"])
    defensive_min = float(rules["defensive_min"])
    max_equity = float(rules.get("max_equity", 0.65))
    commodity_b = bucket_map.get("commodity")
    commodity_target = (
        clamp(float(commodity_b["base"]), commodity_b["min"], commodity_b["max"])
        if commodity_b
        else 0.0
    )
    equity_target = min(equity_target, max_equity, 1 - gold - commodity_target - defensive_min)
    equity_target = max(equity_target, float(rules.get("min_equity", 0.0)))
    defensive_target = max(0.0, 1 - equity_target - gold - commodity_target)

    overseas_b = bucket_map.get("overseas")
    overseas_target = clamp(overseas_b["base"], overseas_b["min"], overseas_b["max"]) if overseas_b else 0.05
    # 海外也属于权益预算，不能超过当前权益总仓位；权益降到 0 时海外同步降到 0
    overseas_target = min(overseas_target, max(0.0, equity_target))
    ai_target = 0.0
    if rules.get("ai_enabled") and "ai_watch" in bucket_map:
        ai_target = min(float(rules.get("ai_max_weight", 0.08)), bucket_map["ai_watch"]["max"])
        ai_target = min(ai_target, max(0.0, equity_target - overseas_target))

    tactical_total = max(0.0, equity_target - overseas_target - ai_target)
    tactical_ids = ["broad", "resources", "dividend", "value"]
    raw_w: dict[str, float] = {}
    mins: dict[str, float] = {}
    maxs: dict[str, float] = {}
    rp_power = rules.get("risk_parity")  # None 关闭；1.0=1/σ，0.5=1/√σ
    ret_vol = raw.get("ret_vol") or {}
    for bid in tactical_ids:
        b = bucket_map[bid]
        if simple_mode:
            raw_target = base_adj.get(bid, b["base"])
            # 风险平价：桶内成员滚动波动率的倒数（幂次可调），无波动数据时退回基准权重
            if rp_power is not None:
                sigs = [
                    max(float(ret_vol.get(m["ref"], 0.0)), 1e-9)
                    for m in b.get("members", [])
                ]
                sig = (sum(sigs) / len(sigs)) if sigs else 0.0
                if sig >= 0.05:
                    raw_target = (1.0 / sig) ** float(rp_power)
        else:
            raw_target = b["base"] * _mult(b["score"], b.get("multiplier_bands") or rules["multiplier_bands"])
        # 资源桶整体止盈：3 年价格分位高位时降低总仓位，低位且估值不贵时加仓
        tp = rules.get("cyclical_take_profit")
        if tp and bid == "resources" and b.get("px_pct_36") is not None:
            px = float(b["px_pct_36"])
            if px >= float(tp.get("high_pct", 80)):
                raw_target *= float(tp.get("high_mult", 0.5))
            elif px <= float(tp.get("low_pct", 20)) and b["score"] >= float(tp.get("low_score", 45)):
                raw_target *= float(tp.get("low_mult", 1.2))
        raw_w[bid] = raw_target
        mins[bid] = b["min"]
        maxs[bid] = b["max"]
    tactical = allocate_with_caps(raw_w, tactical_total, mins, maxs)

    bucket_targets: dict[str, float] = dict(tactical)
    bucket_targets["overseas"] = overseas_target
    bucket_targets["gold"] = gold
    bucket_targets["commodity"] = commodity_target
    bucket_targets["defensive"] = defensive_target
    bucket_targets["ai_watch"] = ai_target
    # 归一化，处理舍入
    total_check = sum(bucket_targets.values())
    if abs(total_check - 1.0) > 1e-6:
        bucket_targets = {k: v / total_check for k, v in bucket_targets.items()}

    # 桶内成员权重（按估值倾斜）
    member_targets: dict[str, dict[str, float]] = {}
    for bid in tactical_ids:
        b = bucket_map[bid]
        members = b.get("members", [])
        raw_member = {}
        member_bands = (
            b.get("member_multiplier_bands")
            or config["rules"].get("member_multiplier_bands", config["rules"]["multiplier_bands"])
        )
        for m in members:
            a = assets.get(m["ref"])
            s = a["score"] if a else 50.0
            mult = 1.0 if simple_mode else _mult(s, member_bands)
            # 周期行业“底部加仓、冲高兑现”：用 3 年价格分位做独立于估值分的止盈/加仓
            tp = config["rules"].get("cyclical_take_profit")
            if tp and bid == "resources" and a and a.get("cyclical"):
                px = a.get("px_pct_36")
                if px is not None:
                    if px >= float(tp.get("high_pct", 80)):
                        mult *= float(tp.get("high_mult", 0.5))
                    elif px <= float(tp.get("low_pct", 20)) and s >= float(tp.get("low_score", 45)):
                        mult *= float(tp.get("low_mult", 1.2))
            raw_member[m["ref"]] = float(m["weight"]) * mult
        s = sum(raw_member.values())
        if s <= 0:
            raw_member = {m["ref"]: float(m["weight"]) for m in members}
            s = sum(raw_member.values()) or 1.0
        w = {k: v / s for k, v in raw_member.items()}
        # 单行业上限：按确定性分层（高 15% / 中 8% / 低 4%），宽基不设；
        # 桶内只有 1 只时不适用，否则该桶会被砍到 cap 以下、缺口全部堆到防御
        if bid != "broad" and len(w) > 1:
            for _ in range(10):
                excess = 0.0
                free = []
                for ref in w:
                    a = assets.get(ref)
                    cap = float(a.get("certainty_cap", rules.get("max_single_sector", 0.08))) if a else 0.08
                    total_w = bucket_targets[bid] * w[ref]
                    if total_w > cap:
                        excess += total_w - cap
                        w[ref] = cap / bucket_targets[bid] if bucket_targets[bid] > 0 else 0
                    else:
                        free.append(ref)
                if excess <= 1e-9 or not free:
                    break
                free_sum = sum(w[r] for r in free)
                if free_sum <= 0:
                    break
                for r in free:
                    w[r] += excess / bucket_targets[bid] * (w[r] / free_sum) if bucket_targets[bid] > 0 else 0
        member_targets[bid] = w

    # 映射到具体标的
    instruments = []
    for ins in config.get("instruments", []):
        if not ins.get("active", True):
            continue
        bid = ins["bucket"]
        b = bucket_map.get(bid)
        b_target = bucket_targets.get(bid, 0.0)
        if b_target <= 0:
            w_in_bucket = 0.0
        elif bid in member_targets:
            # 战术桶只给仍在成员列表里的标的分配；被调出的成员权重为 0
            w_in_bucket = member_targets[bid].get(ins.get("ref"), 0.0)
        else:
            same = [
                x
                for x in config["instruments"]
                if x["bucket"] == bid and x.get("active", True)
            ]
            s = sum(float(x.get("weight", 0)) for x in same) or 1.0
            w_in_bucket = float(ins.get("weight", 0)) / s
        instruments.append(
            {
                **ins,
                "bucket_name": b["name"] if b else bid,
                "bucket_score": b["score"] if b else 50,
                "bucket_temp": b["temperature"] if b else "合理",
                "target_weight": round(b_target * w_in_bucket, 6),
                "weight_in_bucket": round(w_in_bucket, 6),
            }
        )

    # 归一化：确定性上限可能导致桶内权重加总不足 1，缺口归入防御仓
    total_instrument_w = sum(float(i["target_weight"]) for i in instruments)
    if total_instrument_w > 0 and abs(total_instrument_w - 1.0) > 1e-6:
        if total_instrument_w < 1.0:
            defs = [i for i in instruments if i["bucket"] == "defensive"]
            if defs:
                s = sum(float(i["target_weight"]) for i in defs)
                for i in defs:
                    share = (float(i["target_weight"]) / s) if s > 0 else (1 / len(defs))
                    i["target_weight"] = round(float(i["target_weight"]) + (1 - total_instrument_w) * share, 6)
            else:
                for i in instruments:
                    i["target_weight"] = round(float(i["target_weight"]) / total_instrument_w, 6)
        else:
            for i in instruments:
                i["target_weight"] = round(float(i["target_weight"]) / total_instrument_w, 6)

    # 金额计划
    capital = float(config["profile"].get("capital", 100000))
    monthly = float(config["profile"].get("monthly", 5000))
    months = int(rules.get("lump_sum_months", 12))
    front = rules.get("front_load", {})
    for ins in instruments:
        w = ins["target_weight"]
        target_amount = capital * w
        fm = float(front.get(ins["bucket"], 1.0))
        bscore = ins["bucket_score"]
        if bscore < 45:
            fm *= 0.5
        elif bscore >= 75:
            fm *= 1.1
        fm = clamp(fm, 0.4, 1.6)
        first_month = min(target_amount, target_amount / max(months, 1) * fm)
        remaining = max(0.0, target_amount - first_month)
        monthly_lump = remaining / max(months - 1, 1)
        monthly_new = monthly * w
        ins.update(
            {
                "target_amount": round(target_amount, 2),
                "first_month": round(first_month, 2),
                "monthly_lump": round(monthly_lump, 2),
                "monthly_new": round(monthly_new, 2),
                "monthly_total_first_year": round(monthly_lump + monthly_new, 2),
                "monthly_total_after": round(monthly_new, 2),
                "first_month_ratio": round(first_month / capital, 8) if capital else 0,
                "monthly_lump_ratio": round(monthly_lump / capital, 8) if capital else 0,
                "monthly_new_ratio": round(w, 8),
            }
        )

    # 桶金额汇总（以最终标的权重为准）
    for b in buckets:
        b["target"] = round(sum(float(i["target_weight"]) for i in instruments if i["bucket"] == b["id"]), 6)
        b["target_amount"] = round(capital * b["target"], 2)
        b["monthly_amount"] = round(monthly * b["target"], 2)
        b["delta_vs_base"] = round(b["target"] - b["base_config"], 6)
        b["delta_vs_adjusted"] = round(b["target"] - b["base_adjusted"], 6)

    # 再平衡目标（当前持仓由仪表盘输入）
    rebalance = []
    for b in buckets:
        if b["target"] <= 0 and b["id"] in ("ai_watch", "gold", "commodity"):
            continue
        rebalance.append(
            {
                "id": b["id"],
                "name": b["name"],
                "target_weight": b["target"],
                "target_amount": b["target_amount"],
                "threshold": float(rules.get("rebalance_threshold", 0.05)),
            }
        )

    # 结论摘要
    resource_assets = [assets[m["ref"]] for m in bucket_map["resources"]["members"] if m["ref"] in assets]
    resource_sorted = sorted(resource_assets, key=lambda x: x["score"], reverse=True)
    value_assets = [assets[m["ref"]] for m in bucket_map["value"]["members"] if m["ref"] in assets]
    value_sorted = sorted(value_assets, key=lambda x: x["score"], reverse=True)
    ai_assets = [assets[m["ref"]] for m in bucket_map["ai_watch"]["members"] if m["ref"] in assets]
    ai_avg = round(sum(a["score"] for a in ai_assets) / len(ai_assets), 1) if ai_assets else None

    summary = []
    gold_txt = f"，黄金 {gold*100:.0f}%" if gold > 0 else ""
    summary.append(
        f"整体机会温度 {overall:.0f}（估值 {overall_v:.0f} · 确定性 {overall_c:.0f}，{overall_temp}），权益总仓位目标 {equity_target*100:.0f}%，防御 {defensive_target*100:.0f}%{gold_txt}。"
    )
    if erp_value is not None:
        if commodity_target > 0 or gold > 0:
            summary.append(
                f"ERP {erp_value:.2f}%（1/PE − 10Y 国债），对应权益总仓位 {equity_target*100:.0f}%；"
                f"加商品 {commodity_target*100:.0f}%、黄金 {gold*100:.0f}%，非固收合计 {(equity_target+commodity_target+gold)*100:.0f}%。"
            )
        else:
            summary.append(
                f"ERP {erp_value:.2f}%（1/PE − 10Y 国债），对应权益总仓位 {equity_target*100:.0f}%；不配置黄金/豆粕，非固收合计 {equity_target*100:.0f}%。"
            )
    summary.append(
        f"仓位红线：总权益 {float(rules.get('min_equity', 0.0))*100:.0f}%–{float(rules.get('max_equity', 0.7))*100:.0f}%；"
        f"单只行业ETF ≤ {float(rules.get('max_industry_etf', 0.15))*100:.0f}%，宽基/红利单只 ≤ {float(rules.get('max_broad', 0.3))*100:.0f}%。"
    )
    summary.append(
        f"单行业上限按确定性分层：高确定性 {rules.get('certainty_caps',{}).get('high',0.15)*100:.0f}%、中等 {rules.get('certainty_caps',{}).get('medium',0.08)*100:.0f}%、低 {rules.get('certainty_caps',{}).get('low',0.04)*100:.0f}%。"
    )
    if resource_sorted:
        cheap = [x["name"] for x in resource_sorted if x["score"] >= 60]
        rich = [x["name"] for x in resource_sorted if x["score"] < 45]
        if cheap:
            summary.append(f"资源内部按固定比例持有；{ '、'.join(cheap[:3]) } 的机会分相对偏高，仅作机会温度参考，不额外加仓。")
        if rich:
            summary.append(f"资源内部按固定比例持有；{ '、'.join(rich[:3]) } 的机会分偏低，也不单独减仓，等待季度再平衡自然调整。")
    if value_sorted:
        summary.append(f"价值方向按固定比例持有；{ '、'.join(x['name'] for x in value_sorted[:3]) } 的机会分居前，仅作估值参考，不改变权重。")
    if ai_avg is not None:
        summary.append(
            f"AI/科技机会分 {ai_avg:.0f}（{band_lookup(ai_avg, rules['score_bands'])[1]}），但内部分化：电子/通信 PB 分位偏高、科创50 绝对 PE 不低；当前 AI 仓位 {ai_target*100:.0f}%，只在触发条件满足后启用。"
        )
    summary.append(
        f"防御仓改用短融/货币，10Y国债 {treasury:.2f}% 的久期风险不再作为主要安全垫；防御比例不低于 {defensive_min*100:.0f}%。"
    )

    sw_daily = raw.get("sw_daily")
    sw_monthly = raw.get("sw_monthly")
    if sw_daily is not None and not sw_daily.empty:
        sw_asof = str(sw_daily["date"].max())
    elif sw_monthly is not None and not sw_monthly.empty:
        sw_asof = str(sw_monthly["date"].max())
    else:
        sw_asof = as_of
    analysis = {
        "schema_version": SCHEMA_VERSION,
        "config_version": str(config.get("meta", {}).get("version", "unknown")),
        "generated_at": now_str(),
        "as_of": {
            "sw": sw_asof,
            "cs": max([a["date"] for a in indices], default=None),
            "treasury": raw["treasury"].get("date"),
        },
        "params": {
            "weighting": rules.get("weighting"),
            "equity_signal": rules.get("equity_signal"),
            "erp_bands": rules.get("erp_bands"),
            "max_equity": rules.get("max_equity"),
            "min_equity": rules.get("min_equity"),
            "gold_weight": rules.get("gold_weight"),
            "ai_enabled": rules.get("ai_enabled"),
        },
        "treasury": treasury,
        "erp": round(erp_value, 2) if erp_value is not None else None,
        "overall_score": overall,
        "overall_valuation": overall_v,
        "overall_certainty": overall_c,
        "overall_temperature": overall_temp,
        "overall_action": overall_action,
        "equity_target": round(equity_target, 6),
        "defensive_target": round(defensive_target, 6),
        "gold_target": round(gold, 6),
        "overseas_target": round(overseas_target, 6),
        "ai_target": round(ai_target, 6),
        "buckets": buckets,
        "instruments": instruments,
        "industries": sorted([assets[f"sw:{x['code']}"] for x in industries], key=lambda x: x["score"], reverse=True),
        "indices": sorted([assets[f"cs:{x['code']}"] for x in indices], key=lambda x: x["score"], reverse=True),
        "ai_assets": sorted(ai_assets, key=lambda x: x["score"], reverse=True),
        "rebalance": rebalance,
        "summary": summary,
        "profile": config["profile"],
        "rules": rules,
        "etf_quotes": raw.get("etf_quotes", {}),
    }
    if write:
        write_json(DATA / "analysis.json", _py(analysis))
    return analysis if not write else _py(analysis)
