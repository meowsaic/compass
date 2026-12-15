"""冻结 v5 artifact 与当前回测的可复跑逐期对照。"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from compass.config import policy_fingerprint
from compass.storage.repositories import Store


def _returns(payload: dict[str, Any], choice: str) -> dict[str, float]:
    rows = payload.get("returns") or []
    result = {}
    for row in rows:
        value = row.get(choice)
        if value is not None:
            result[str(row["date"])[:10]] = float(value)
    return result


def compare_baseline(
    old: dict[str, Any],
    new: dict[str, Any],
    config: dict[str, Any],
    frozen_policy: dict[str, Any] | None = None,
) -> dict[str, Any]:
    old_choice = old.get("choice", "简版-季度")
    new_choice = new.get("choice", old_choice)
    old_returns = _returns(old, old_choice)
    new_returns = _returns(new, new_choice)
    dates = sorted(set(old_returns) | set(new_returns))
    changes = []
    for date in dates:
        before = old_returns.get(date)
        after = new_returns.get(date)
        if before is None or after is None or abs(before - after) > 1e-12:
            changes.append({
                "date": date,
                "old_return": before,
                "new_return": after,
                "difference": None if before is None or after is None else after - before,
            })
    old_metrics = (old.get("full_metrics") or {}).get(old_choice, {})
    new_metrics = (new.get("full_metrics") or {}).get(new_choice, {})
    max_change = max(changes, key=lambda row: abs(row["difference"] or 0), default=None)
    current_hash = policy_fingerprint(config)
    old_hash = old.get("config_hash") or ""
    if old_hash:
        # artifact 自带指纹：唯一可证明策略未变的直接证据。
        policy_unchanged: bool | None = old_hash == current_hash
        basis = "artifact_config_hash"
        reference_hash = old_hash
    elif frozen_policy is not None:
        # 旧 artifact 没记录指纹时，用同目录冻结的 policy-config 作为可比基准；
        # 明确标注这是间接推断，不是旧 artifact 自证。
        reference_hash = policy_fingerprint(frozen_policy)
        policy_unchanged = reference_hash == current_hash
        basis = "frozen_policy_config"
    else:
        policy_unchanged = None
        basis = "unknown"
        reference_hash = None
    return {
        "policy_hash_current": current_hash,
        "policy_hash_reference": reference_hash,
        "policy_unchanged": policy_unchanged,
        "policy_check_basis": basis,
        "old_artifact": {"generated_at": old.get("generated_at"), "data_as_of": old.get("data_as_of"), "choice": old_choice},
        "new_artifact": {"generated_at": new.get("generated_at"), "data_as_of": new.get("data_as_of"), "choice": new_choice, "config_hash": new.get("config_hash")},
        "metrics": {
            key: {"old": old_metrics.get(key), "new": new_metrics.get(key)}
            for key in ("cagr", "max_drawdown", "sharpe", "calmar", "months")
        },
        "month_count_old": len(old_returns),
        "month_count_new": len(new_returns),
        "changed_month_count": len(changes),
        "material_change_counts": {
            "abs_diff_gt_0_01pp": sum(abs(row["difference"] or 0) > 0.0001 for row in changes),
            "abs_diff_gt_0_1pp": sum(abs(row["difference"] or 0) > 0.001 for row in changes),
        },
        "material_changes_gt_0_01pp": [row for row in changes if abs(row["difference"] or 0) > 0.0001],
        "max_abs_monthly_difference": max_change,
        "changed_months": changes,
        "weight_turnover_note": "v5 冻结 artifact 仅保存季度日期与最新权重，没有完整逐期权重/换手序列，无法诚实计算旧版逐期最大权重差；当前版可由 run_weights 的 weight_log/turnover_log 重新生成。",
        "attribution": [
            "2013-06、2015-05、2019-01 等月份的申万 dy 曾缺失，旧 panels.ret.fillna(0) 使价格+股息整月收益被当成 0；v6 已从官方日度月内最后有效值补入。",
            "v6 取消未持有/持有资产的静默零收益；实际持仓缺收益直接报错。",
            "费用漂移修复后，权重只随毛收益变化，费用按比例扣除，不再用净收益归一导致权重和漂移。",
            "全期基准从 60/35/5 改为 60/40；60/35/5 仅在 2017-03 后黄金可得区间另列，不影响主策略收益序列。",
        ],
    }


def write_comparison(result: dict[str, Any], out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "backtest-period-comparison.json"
    csv_path = out_dir / "backtest-changed-months.csv"
    json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["date", "old_return", "new_return", "difference"])
        writer.writeheader()
        writer.writerows(result["changed_months"])
    return [json_path, csv_path]


def main(store: Store, config, old_path: Path, out_dir: Path) -> dict[str, Any]:
    if not old_path.is_file():
        raise ValueError(
            f"找不到冻结基线文件：{old_path}；请用 --old 指定 v5 的 backtest.json"
            "（同目录的 policy-config.json 可选，用于间接校验策略指纹）"
        )
    old = json.loads(old_path.read_text(encoding="utf-8"))
    new = store.artifacts.get("backtest")
    if not new:
        raise RuntimeError("当前数据库没有 backtest artifact")
    frozen_path = old_path.parent / "policy-config.json"
    frozen = json.loads(frozen_path.read_text(encoding="utf-8")) if frozen_path.exists() else None
    result = compare_baseline(old, new, config.raw, frozen_policy=frozen)
    result["output_files"] = [str(p) for p in write_comparison(result, out_dir)]
    return result
