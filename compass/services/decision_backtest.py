"""核心层回测服务：调用引擎并写入 backtest_runs。"""
from __future__ import annotations

from typing import Any

from compass.config import Config
from compass.engine.decision_backtest import run_core_backtest
from compass.storage.repositories import Store


def run_and_publish_backtest(
    store: Store,
    config: Config,
    *,
    save: bool = True,
    **kwargs: Any,
) -> dict[str, Any]:
    payload = run_core_backtest(store, config, **kwargs)
    if save:
        run_id = store.backtests.save(
            payload,
            policy_hash=config.policy_hash,
            data_as_of=payload.get("end"),
        )
        payload["run_id"] = run_id
    return payload
