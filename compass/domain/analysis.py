"""分析流水线：raw + config -> analysis。"""
from __future__ import annotations

import pandas as pd

from compass import SCHEMA_VERSION, __version__
from compass.domain.allocation import _erp_from_raw, allocate_with_caps, instrument_amounts
from compass.domain.config_contract import EXPECTED_BUCKET_IDS, TACTICAL_BUCKET_IDS, policy_fingerprint
from compass.domain.format import band_lookup, clamp
from compass.domain.industries import cyclical_codes
from compass.domain.serialization import clean_json, now_str
from compass.domain.valuation import attach_certainty, build_index_metrics, build_industry_metrics, score_asset


def build_analysis(
    raw: dict,
    config: dict,
    write: bool = True,
    cache: dict | None = None,
    as_of: str | None = None,
) -> dict:
    configured = config.get("instruments")
    if not isinstance(configured, list):
        # 直接 config["instruments"] 会抛 KeyError，页面只能看到 500 而没有可操作信息。
        raise ValueError(
            "配置缺少 instruments 列表（或类型不是数组）：无法把标的映射到桶，"
            "请在 config.json 中补回 instruments 后再重算"
        )
    configured_ids = {str(b.get("id")) for b in config["buckets"]}
    tactical_ids = [bid for bid in TACTICAL_BUCKET_IDS if bid in configured_ids]
    if not tactical_ids:
        raise ValueError(
            "配置缺少全部战术桶（broad/resources/dividend/value）："
            "请在 config.json 的 buckets 中至少保留一个战术桶后再重算"
        )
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
        industries = build_industry_metrics(raw)
        indices = build_index_metrics(raw)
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

    # 候选池中的启用成员按配置固定比例持有；评分只用于展示和确定性上限。
    members_by_bucket: dict[str, list] = {}
    for b in config["buckets"]:
        members_by_bucket[b["id"]] = [m for m in b.get("members", []) if m.get("active", True)]

    # 估值纪律：权益桶自身估值分位极端时降权/加回；资源用 PB，其余用 PE。
    # base_config = config 原值；base_adjusted = 估值纪律后的基准，二者分开输出。
    base_config = {b["id"]: float(b["base"]) for b in config["buckets"]}
    base_adj = dict(base_config)
    bvc = config["rules"].get("bucket_valuation_control") or {}
    if bvc:
        bucket_specs = bvc.get("buckets") or {}
        for bid in ("broad", "resources", "dividend", "value"):
            ms = members_by_bucket.get(bid) or []
            if not ms:
                continue
            a = assets.get(ms[0]["ref"])
            if not a:
                continue
            spec = bucket_specs.get(bid) or bvc
            metric = str(spec.get("metric") or ("pb_pct" if bid == "resources" else "pe_pct"))
            if metric == "score":
                # 综合估值分越高越便宜；方向与 PE/PB 分位相反。
                value = a.get("valuation_score")
                if value is None:
                    continue
                if value >= float(spec.get("cheap_score", 70)):
                    mult = float(spec.get("cheap_mult", 1.2))
                elif value <= float(spec.get("expensive_score", 30)):
                    mult = float(spec.get("expensive_mult", 0.7))
                else:
                    mult = 1.0
            else:
                pct = a.get(metric)
                if pct is None:
                    continue
                if pct >= float(spec.get("high_pct", 85)):
                    mult = float(spec.get("high_mult", 0.8))
                elif pct <= float(spec.get("low_pct", 15)):
                    mult = float(spec.get("low_mult", 1.2))
                else:
                    mult = 1.0
            if mult != 1.0 and base_adj[bid] > 0:
                diff = base_adj[bid] * (1 - mult)
                max_transfer = spec.get("max_transfer")
                if max_transfer is not None:
                    cap = abs(float(max_transfer))
                    if abs(diff) > cap:
                        diff = cap if diff > 0 else -cap
                        mult = 1 - diff / base_adj[bid]
                base_adj[bid] *= mult
                # 非宽基桶的差额转给宽基（最分散的承接桶）；宽基自身触发时差额不转出，
                # 由下面的权益预算归一化被动分给其余权益桶。估值纪律只调整桶间相对权重，
                # 权益总仓位始终只由 ERP 档位决定。
                if bid != "broad":
                    base_adj["broad"] = base_adj.get("broad", 0.0) + diff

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
    missing_buckets = [bid for bid in EXPECTED_BUCKET_IDS if bid not in bucket_map]

    # 整体温度仅用于展示，不参与权益总仓位决策。
    scored_ids = ["broad", "resources", "dividend", "value"]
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
    # 唯一的权益总仓位信号：ERP；评分与温度只用于展示。
    erp_value = _erp_from_raw(raw)
    equity_target = float(band_lookup(erp_value, rules["erp_bands"])[1])
    defensive_min = float(rules["defensive_min"])
    max_equity = float(rules["max_equity"])
    min_equity = float(rules["min_equity"])
    gold_b = bucket_map.get("gold")
    gold = clamp(float(gold_b["base"]), gold_b["min"], gold_b["max"]) if gold_b else 0.0
    commodity_b = bucket_map.get("commodity")
    commodity_target = (
        clamp(float(commodity_b["base"]), commodity_b["min"], commodity_b["max"])
        if commodity_b
        else 0.0
    )
    equity_target = min(equity_target, max_equity, 1 - gold - commodity_target - defensive_min)
    equity_target = max(equity_target, min_equity)
    defensive_target = max(0.0, 1 - equity_target - gold - commodity_target)

    overseas_b = bucket_map.get("overseas")
    overseas_target = clamp(overseas_b["base"], overseas_b["min"], overseas_b["max"]) if overseas_b else 0.0
    # 海外也属于权益预算，不能超过当前权益总仓位；权益降到 0 时海外同步降到 0
    overseas_target = min(overseas_target, max(0.0, equity_target))
    # AI 只提供观察清单；实际启用前需要另行实现并验证触发规则，不保留隐含自动仓位。
    ai_target = 0.0
    tactical_total = max(0.0, equity_target - overseas_target)
    mins_sum = sum(float(bucket_map[bid]["min"]) for bid in tactical_ids)
    maxs_sum = sum(float(bucket_map[bid]["max"]) for bid in tactical_ids)
    if tactical_total > 0 and mins_sum > tactical_total + 1e-9:
        raise ValueError(
            f"战术桶 min 合计 {mins_sum:.2%} 超过可用权益预算 {tactical_total:.2%}；"
            "请降低 min 或提高权益预算"
        )
    if maxs_sum < tactical_total - 1e-9:
        raise ValueError(
            f"战术桶 max 合计 {maxs_sum:.2%} 低于可用权益预算 {tactical_total:.2%}；"
            "请提高 max 或降低权益预算"
        )
    raw_w: dict[str, float] = {}
    mins: dict[str, float] = {}
    maxs: dict[str, float] = {}
    for bid in tactical_ids:
        b = bucket_map.get(bid)
        if not b:
            continue
        raw_w[bid] = base_adj.get(bid, b["base"])
        mins[bid] = b["min"]
        maxs[bid] = b["max"]
    tactical = allocate_with_caps(raw_w, tactical_total, mins, maxs)

    bucket_targets: dict[str, float] = dict(tactical)
    for bid, target in (
        ("overseas", overseas_target),
        ("gold", gold),
        ("commodity", commodity_target),
        ("defensive", defensive_target),
        ("ai_watch", ai_target),
    ):
        if bid in bucket_map:
            bucket_targets[bid] = target
    # 归一化，处理舍入；防御桶也被删除时不能除零
    total_check = sum(bucket_targets.values())
    if total_check > 1e-9 and abs(total_check - 1.0) > 1e-6:
        bucket_targets = {k: v / total_check for k, v in bucket_targets.items()}

    # 有目标预算却没有任何启用标的：后续归一化会把这段预算静默摊到其他桶
    # （历史上防御预算会被并入权益，摘要却仍写“防御 42%”）。这里明确阻断，
    # 要求改配置，而不是悄悄改变配比。
    if defensive_target > 1e-9 and "defensive" not in bucket_map:
        # 防御桶被整个删掉时同样没有标的能承接这笔预算，会等价地并入权益。
        raise ValueError(
            f"配置缺少 defensive 桶，但 ERP 决定的防御预算为 {defensive_target * 100:.1f}%；"
            "请补回 defensive 桶并至少启用一只防御标的，不能把防御预算静默并入权益。"
        )
    active_buckets = {str(i["bucket"]) for i in configured if i.get("active", True)}
    unfunded = [
        (bid, target) for bid, target in bucket_targets.items()
        if target > 1e-9 and bid not in active_buckets
    ]
    if unfunded:
        detail = "、".join(
            f"{bucket_map[bid]['name'] if bid in bucket_map else bid} {target * 100:.1f}%"
            for bid, target in unfunded
        )
        raise ValueError(
            f"以下桶有目标预算但没有启用任何标的：{detail}；"
            "请在 config.json 的 instruments 中至少启用一只该桶的标的，"
            "或把该桶的目标预算调为 0。为避免把预算静默改配到其他桶，本次不生成仓位。"
        )

    # 桶内成员按配置权重固定分配；确定性只通过下面的单行业上限约束风险。
    member_targets: dict[str, dict[str, float]] = {}
    for bid in tactical_ids:
        b = bucket_map.get(bid)
        if not b:
            continue
        members = b.get("members", [])
        raw_member = {m["ref"]: float(m["weight"]) for m in members}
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
                    cap = float((a or {}).get("certainty_cap", 0.08))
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
    for ins in configured:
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
                for x in configured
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
                raise ValueError(
                    f"标的权重合计仅 {total_instrument_w:.2%}，缺口 {(1 - total_instrument_w):.2%} 没有"
                    "任何启用的防御标的可承接；请启用防御桶标的或调整各桶单行业上限，"
                    "不能把缺口静默并入权益。"
                )
        else:
            for i in instruments:
                i["target_weight"] = round(float(i["target_weight"]) / total_instrument_w, 6)

    # 金额计划
    capital = float(config["profile"].get("capital", 100000))
    monthly = float(config["profile"].get("monthly", 5000))
    months = int(rules["lump_sum_months"])
    for ins in instruments:
        w = ins["target_weight"]
        ins.update(instrument_amounts(capital * w, monthly * w, months, capital))
        ins["monthly_new_ratio"] = round(w, 8)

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
        if b["target"] <= 0:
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
    resource_assets = [
        assets[m["ref"]]
        for m in (bucket_map.get("resources") or {}).get("members", [])
        if m["ref"] in assets
    ]
    resource_sorted = sorted(resource_assets, key=lambda x: x["score"], reverse=True)
    value_assets = [
        assets[m["ref"]]
        for m in (bucket_map.get("value") or {}).get("members", [])
        if m["ref"] in assets
    ]
    value_sorted = sorted(value_assets, key=lambda x: x["score"], reverse=True)
    ai_assets = [
        assets[m["ref"]]
        for m in (bucket_map.get("ai_watch") or {}).get("members", [])
        if m["ref"] in assets
    ]
    ai_avg = round(sum(a["score"] for a in ai_assets) / len(ai_assets), 1) if ai_assets else None

    summary = []
    gold_txt = f"，黄金 {gold*100:.0f}%" if gold > 0 else ""
    summary.append(
        f"整体机会温度 {overall:.0f}（估值 {overall_v:.0f} · 确定性 {overall_c:.0f}，{overall_temp}），权益总仓位目标 {equity_target*100:.0f}%，防御 {defensive_target*100:.0f}%{gold_txt}。"
    )
    if missing_buckets:
        summary.append(
            f"配置缺少桶：{'、'.join(missing_buckets)}；相关段落已跳过，仓位按剩余桶与防御仓归一化。"
            "如需恢复，请在 config.json 的 buckets 中补回对应桶定义。"
        )
    if erp_value is not None:
        if commodity_target > 0 or gold > 0:
            summary.append(
                f"ERP {erp_value:.2f}%（沪深300盈利收益率 − 10Y 国债），对应权益总仓位 {equity_target*100:.0f}%；"
                f"加商品 {commodity_target*100:.0f}%、黄金 {gold*100:.0f}%，非固收合计 {(equity_target+commodity_target+gold)*100:.0f}%。"
            )
        else:
            summary.append(
                f"ERP {erp_value:.2f}%（沪深300盈利收益率 − 10Y 国债），对应权益总仓位 {equity_target*100:.0f}%；不配置黄金/豆粕，非固收合计 {equity_target*100:.0f}%。"
            )
    cap_txt = "、".join(
        f"{b['name']} {b['max']*100:.0f}%"
        for b in (bucket_map.get(bid) for bid in tactical_ids)
        if b
    )
    summary.append(
        f"仓位红线：总权益 {min_equity*100:.0f}%–{max_equity*100:.0f}%；"
        f"单只上限由各桶 max 控制（{cap_txt}）。"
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
            f"AI/科技机会分 {ai_avg:.0f}（{band_lookup(ai_avg, rules['score_bands'])[1]}），但内部分化：电子/通信 PB 分位偏高、科创50 绝对 PE 不低；AI 仅作观察清单，当前目标仓位 0%，不会由配置开关自动启用。"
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
        "engine_version": __version__,
        "config_version": str(config.get("meta", {}).get("version", "unknown")),
        "config_hash": policy_fingerprint(config),
        "generated_at": now_str(),
        "as_of": {
            "sw": sw_asof,
            "cs": max([a["date"] for a in indices], default=None),
            "treasury": raw["treasury"].get("date"),
        },
        "params": {
            "decision_mode": "erp_fixed",
            "erp_source": "csindex rolling PE (daily) - treasury; legulegu static PE before 2011-06",
            "erp_bands": rules["erp_bands"],
            "max_equity": max_equity,
            "min_equity": min_equity,
            "ai_mode": "watch_only",
            "lump_sum_months": months,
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
        "missing_buckets": missing_buckets,
        "buckets": buckets,
        "instruments": instruments,
        "industries": sorted([assets[f"sw:{x['code']}"] for x in industries], key=lambda x: x["score"], reverse=True),
        "indices": sorted([assets[f"cs:{x['code']}"] for x in indices], key=lambda x: x["score"], reverse=True),
        "ai_assets": sorted(ai_assets, key=lambda x: x["score"], reverse=True),
        "rebalance": rebalance,
        "summary": summary,
        "profile": config["profile"],
        "rules": rules,
    }
    return clean_json(analysis)
