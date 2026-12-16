from __future__ import annotations

import pandas as pd
import pytest

from compass.domain.metrics import drawdown_detail, metrics
from compass.domain.types import Panels


def test_metrics_known_series() -> None:
    idx = pd.date_range("2020-01-31", periods=24, freq="ME")
    ret = pd.Series([0.01] * 24, index=idx)
    m = metrics(ret)
    assert m["cagr"] > 0
    assert m["max_drawdown"] == pytest.approx(0.0)
    dd = drawdown_detail(pd.Series([0.1, -0.2], index=idx[:2]))
    assert dd["dd"] < 0


def test_fee_drift_keeps_weights_consistent() -> None:
    from compass.engine.backtest import drift_weights

    weights = {"a": 0.5, "b": 0.5}
    drifted = drift_weights(weights, {"a": 0.0, "b": 0.0})
    assert sum(drifted.values()) == pytest.approx(1.0)
    assert drifted == pytest.approx(weights)
    drifted = drift_weights(weights, {"a": 0.10, "b": 0.0})
    assert drifted["a"] == pytest.approx(0.55 / 1.05)
    assert drifted["b"] == pytest.approx(0.50 / 1.05)


def test_zero_return_fee_series_keeps_constant_weights() -> None:
    from compass.domain.types import Panels
    from compass.engine.backtest import run_static

    dates = pd.date_range("2020-03-31", periods=4, freq="ME")
    returns = pd.DataFrame({"a": [0.0] * 4, "b": [0.0] * 4}, index=dates)
    panels = Panels(
        sw=pd.DataFrame(), sw_first=pd.Series(dtype="datetime64[ns]"), cs={}, cs_ret={},
        cs_first={}, treasury=pd.DataFrame(), ret=returns, all_dates=dates,
    )
    result = run_static(
        {"a": 0.5, "b": 0.5}, panels, start="2020-03-31", fee=True,
        cost_rate=0.0, fee_overrides={"a": 0.0012, "b": 0.0012},
    )
    assert len(result) == 3
    assert result.iloc[0] == pytest.approx(-0.0001)
    assert result.iloc[1] == pytest.approx(-0.0001)
    assert result.iloc[2] == pytest.approx(-0.0001)


def test_equity_fee_override_applies_to_cs_and_sw() -> None:
    from compass.domain.types import Panels
    from compass.engine.backtest import run_static

    dates = pd.date_range("2020-03-31", periods=4, freq="ME")
    returns = pd.DataFrame({"cs:000300": [0.0] * 4}, index=dates)
    panels = Panels(
        sw=pd.DataFrame(), sw_first=pd.Series(dtype="datetime64[ns]"), cs={}, cs_ret={},
        cs_first={}, treasury=pd.DataFrame(), ret=returns, all_dates=dates,
    )
    result = run_static(
        {"cs:000300": 1.0}, panels, start="2020-03-31", fee=True,
        cost_rate=0.0, fee_overrides={"equity": 0.02},
    )
    assert result.iloc[0] == pytest.approx(-0.02 / 12)


def test_sw_dividend_index_is_complete_before_shift(store) -> None:
    import pandas as pd

    # 5 月有 dy，6 月全缺；reindex 后 7 月应使用 6 月（未知）而不是把 5 月错移。
    frame = pd.DataFrame({
        "date": ["2020-05-31", "2020-07-31"],
        "code": ["801050", "801050"],
        "close": [100.0, 110.0],
        "pe": [10.0, 11.0], "pb": [1.0, 1.1],
        "dy": [2.0, 2.1],
    })
    for date in ["2020-05-31", "2020-07-31"]:
        store.market.upsert_series("sw_monthly", "801050", frame[frame.date == date], ["close", "pe", "pb", "dy"])
    june = pd.DataFrame({"date": ["2020-06-30"], "close": [105.0], "pe": [10.5], "pb": [1.05]})
    store.market.upsert_series("sw_monthly", "801050", june, ["close", "pe", "pb"])
    from compass.engine.panels import sw_frame
    sw = sw_frame(store)
    close = sw.pivot_table(index="date", columns="code", values="close")
    dy = sw.pivot_table(index="date", columns="code", values="dy").reindex(close.index)
    shifted = dy.shift(1)
    assert pd.isna(shifted.loc["2020-07-31", "801050"])
    assert shifted.loc["2020-06-30", "801050"] == pytest.approx(2.0)


def test_missing_held_return_blocks_instead_of_zero(tmp_path) -> None:
    from compass.domain.types import Panels
    from compass.engine.backtest import run_static

    dates = pd.date_range("2020-03-31", periods=5, freq="ME")
    returns = pd.DataFrame({
        "cs:000300": [0.01, float("nan"), 0.02, 0.01, 0.01],
        "defensive": [0.001] * 5,
    }, index=dates)
    panels = Panels(
        sw=pd.DataFrame({"code": [], "date": []}), sw_first=pd.Series(dtype="datetime64[ns]"),
        cs={}, cs_ret={}, cs_first={}, treasury=pd.DataFrame(), ret=returns, all_dates=dates,
    )
    with pytest.raises(ValueError, match="缺少收益"):
        run_static({"cs:000300": 1.0}, panels, start="2020-03-31", fee=False)


def test_missing_unheld_asset_does_not_block(tmp_path) -> None:
    from compass.domain.types import Panels
    from compass.engine.backtest import run_static

    dates = pd.date_range("2020-03-31", periods=4, freq="ME")
    returns = pd.DataFrame({
        "cs:000300": [0.01, 0.01, 0.01, 0.01],
        "defensive": [0.001] * 4,
        "gold": [float("nan")] * 4,
    }, index=dates)
    panels = Panels(
        sw=pd.DataFrame({"code": [], "date": []}), sw_first=pd.Series(dtype="datetime64[ns]"),
        cs={}, cs_ret={}, cs_first={}, treasury=pd.DataFrame(), ret=returns, all_dates=dates,
    )
    result = run_static({"cs:000300": 1.0}, panels, start="2020-03-31", fee=False)
    assert len(result) == 3
    assert result.notna().all()


def test_panels_is_plain_dataclass() -> None:
    p = Panels(
        sw=pd.DataFrame({"code": ["801050"], "date": [pd.Timestamp("2020-01-31")]}),
        sw_first=pd.Series(dtype="datetime64[ns]"),
        cs={}, cs_ret={}, cs_first={}, treasury=pd.DataFrame(),
        ret=pd.DataFrame(), all_dates=pd.DatetimeIndex(["2020-01-31"]),
    )
    assert p.ret.empty
    assert p.pe_source == "csindex"


def _freshness_panels(pe_dates: pd.DatetimeIndex, tr_dates: pd.DatetimeIndex) -> Panels:
    cs300 = pd.DataFrame({
        "date": pe_dates,
        "close": [1.0] * len(pe_dates),
        "pe": [12.0] * len(pe_dates),
        "pe_erp": [12.0] * len(pe_dates),
    })
    treasury = pd.DataFrame({"date": tr_dates, "cn10y": [3.0] * len(tr_dates)})
    return Panels(
        sw=pd.DataFrame(), sw_first=pd.Series(dtype="datetime64[ns]"), cs={"000300": cs300},
        cs_ret={}, cs_first={}, treasury=treasury, ret=pd.DataFrame(), all_dates=tr_dates,
    )


def test_stale_pe_input_blocks_rebalance() -> None:
    from compass.engine.panels import (
        MAX_PE_INPUT_STALE_DAYS,
        assert_input_fresh,
        erp_inputs_at,
    )

    dates = pd.date_range("2020-01-31", periods=3, freq="ME")
    panels = _freshness_panels(dates[:1], dates)  # PE 停在 1 月，利率最新
    _, _, tr_date, pe_date = erp_inputs_at(panels, dates[-1])
    assert tr_date == "2020-03-31"
    assert pe_date == "2020-01-31"
    assert_input_fresh("10Y 国债收益率", tr_date, dates[-1], 15)
    with pytest.raises(ValueError, match="PE"):
        assert_input_fresh("沪深300 PE", pe_date, dates[-1], MAX_PE_INPUT_STALE_DAYS)


def test_stale_rate_input_blocks_rebalance() -> None:
    from compass.engine.panels import (
        MAX_RATE_INPUT_STALE_DAYS,
        assert_input_fresh,
        erp_inputs_at,
    )

    dates = pd.date_range("2020-01-31", periods=3, freq="ME")
    panels = _freshness_panels(dates, dates[:1])  # 利率停在 1 月，PE 最新
    _, _, tr_date, pe_date = erp_inputs_at(panels, dates[-1])
    assert pe_date == "2020-03-31"
    assert tr_date == "2020-01-31"
    assert_input_fresh("沪深300 PE", pe_date, dates[-1], 31)
    with pytest.raises(ValueError, match="国债"):
        assert_input_fresh("10Y 国债收益率", tr_date, dates[-1], MAX_RATE_INPUT_STALE_DAYS)


def _gold_panel_store(tmp_path):
    """最小面板库：申万月度 + 国债长历史 + 标普，刻意不写 gold。"""
    from compass.storage.repositories import Store

    store = Store(tmp_path / "gold-panel.db")
    store.init()
    sw = pd.DataFrame({
        "date": ["2026-10-31", "2026-11-30"],
        "close": [100.0, 101.0],
        "pe": [10.0, 10.1],
        "pb": [1.0, 1.01],
        "dy": [2.0, 2.0],
    })
    store.market.upsert_series("sw_monthly", "801050", sw, ["close", "pe", "pb", "dy"])
    days = pd.date_range(end="2026-12-08", periods=1200, freq="D")
    store.market.upsert_series(
        "treasury_long", "",
        pd.DataFrame({"date": days, "cn10y": 2.5, "cn2y": 1.8}), ["cn10y", "cn2y"],
    )
    spx_days = pd.date_range(end="2026-12-08", periods=90, freq="D")
    store.market.upsert_series(
        "spx", "",
        pd.DataFrame({"date": spx_days, "close": 5000.0}), ["close"],
    )
    return store


def _panel_config() -> dict:
    return {
        "buckets": [
            {"id": "gold", "base": 0.0, "min": 0.0, "max": 0.0, "members": []},
            {"id": "commodity", "base": 0.0, "min": 0.0, "max": 0.0, "members": []},
        ],
        "instruments": [
            {"bucket": "gold", "code": "518880", "weight": 1.0, "active": True},
            {"bucket": "commodity", "code": "159985", "weight": 1.0, "active": True},
        ],
    }


def _positive_gold_policy(target: float = 0.05, **gold_overrides) -> dict:
    from compass.domain.decision.policy import load_decision_policy

    policy = load_decision_policy()
    policy["core"]["gold_commodity"]["target_weight"] = target
    policy["core"]["gold_commodity"].update(gold_overrides)
    return policy


def test_build_panels_gold_missing_with_zero_weight_returns_nan_and_warning(tmp_path, capsys) -> None:
    from compass.engine.panels import build_panels

    store = _gold_panel_store(tmp_path)
    cfg = _panel_config()
    panels = build_panels(store, cfg)
    assert "gold" in panels.ret.columns
    assert panels.ret["gold"].isna().all()
    assert panels.warnings and "gold" in panels.warnings[0]
    assert "WARNING" in capsys.readouterr().out
    # 权重为 0 时，不使用 gold 的回测可正常推进。
    from compass.engine.backtest import run_static

    series = run_static(
        {"defensive": 1.0}, panels, start=str(panels.all_dates.min().date()),
        rebalance_months=(10, 11), fee=False,
    )
    assert not series.empty and series.notna().all()


def test_build_panels_gold_missing_with_positive_config_raises_clear_error(tmp_path) -> None:
    from compass.engine.panels import build_panels

    store = _gold_panel_store(tmp_path)
    cfg = _panel_config()
    cfg["buckets"][0]["base"] = 0.1
    cfg["buckets"][0]["max"] = 0.1
    # config gold 桶 > 0 是旧 analysis/回测的权威来源：即使 policy 为 0 也必须报错。
    with pytest.raises(ValueError, match="gold 缺失，禁止回测/建议"):
        build_panels(store, cfg, policy=_positive_gold_policy(0.0))


def test_gold_policy_semantics_and_config_split(tmp_path) -> None:
    from compass.domain.decision.allocation import allocate_core_weights
    from compass.domain.decision.allocation import (
        gold_commodity_target_weight as policy_gold_weight,
    )
    from compass.engine.panels import build_panels, config_gold_target_weight
    from compass.engine.panels import gold_commodity_target_weight as panel_policy_gold_weight

    store = _gold_panel_store(tmp_path)
    cfg_zero = _panel_config()

    # policy enabled=false：即使目标权重 > 0 也不算黄金。
    disabled = _positive_gold_policy(0.05, enabled=False)
    assert policy_gold_weight(disabled) == 0.0
    assert panel_policy_gold_weight(disabled) == 0.0
    assert allocate_core_weights(0.5, disabled)["buckets"]["gold_commodity"]["target_weight"] == 0.0

    # policy target_weight=0 优先于 default_weight>0。
    zero_target = _positive_gold_policy(0.0, default_weight=0.05)
    assert policy_gold_weight(zero_target) == 0.0
    assert allocate_core_weights(0.5, zero_target)["buckets"]["gold_commodity"]["target_weight"] == 0.0

    # default_weight 只在 target_weight 缺省时生效。
    default_only = _positive_gold_policy(0.05)
    del default_only["core"]["gold_commodity"]["target_weight"]
    default_only["core"]["gold_commodity"]["default_weight"] = 0.05
    assert policy_gold_weight(default_only) == pytest.approx(0.05)
    assert allocate_core_weights(0.5, default_only)["buckets"]["gold_commodity"]["target_weight"] == pytest.approx(0.05)

    # config gold 桶与 policy 分开：build_panels 只看 config gold，不受 policy 影响。
    assert config_gold_target_weight(cfg_zero) == 0.0
    assert config_gold_target_weight({
        "buckets": [{"id": "gold", "base": 0.1, "members": []}],
    }) == pytest.approx(0.1)
    # config 0 + policy 0.1：build_panels 不因 policy 报错。
    panels = build_panels(store, cfg_zero, policy=default_only)
    assert panels.ret["gold"].isna().all()
    # config 0 + policy 0：不报错。
    build_panels(store, cfg_zero, policy=_positive_gold_policy(0.0))
    # commodity（豆粕）与 active instrument 权重都不是 config 黄金桶权重。
    commodity_cfg = {
        "buckets": [
            {"id": "gold", "base": 0.0, "min": 0.0, "max": 0.0, "members": []},
            {"id": "commodity", "base": 0.10, "min": 0.0, "max": 0.10, "members": []},
        ],
        "instruments": [{"bucket": "gold", "code": "518880", "weight": 1.0, "active": True}],
    }
    assert config_gold_target_weight(commodity_cfg) == 0.0
    build_panels(store, commodity_cfg, policy=load_decision_policy_default())


def load_decision_policy_default() -> dict:
    from compass.domain.decision.policy import load_decision_policy

    return load_decision_policy()


def _backtest_panels(gold_from: str | None = None):
    dates = pd.date_range("2016-01-31", "2020-12-31", freq="ME")
    n = len(dates)
    if gold_from is None:
        gold_returns = [float("nan")] * n
    else:
        gold_returns = [
            0.002 if day >= pd.Timestamp(gold_from) else float("nan") for day in dates
        ]
    returns = pd.DataFrame(
        {
            "cs:000300": [0.004 + 0.0001 * (i % 5) for i in range(n)],
            "defensive": [0.001] * n,
            "gold": gold_returns,
        },
        index=dates,
    )
    cs300 = pd.DataFrame({
        "date": dates, "close": [3000.0 + i for i in range(n)],
        "pe": [12.0] * n, "pe_erp": [12.0] * n,
    })
    treasury = pd.DataFrame({"date": dates, "cn10y": [2.5] * n})
    sw = pd.DataFrame(columns=["date", "code", "close", "dy"])
    return Panels(
        sw=sw,
        sw_first=pd.Series(dtype="datetime64[ns]"),
        cs={"000300": cs300},
        cs_ret={},
        cs_first={"000300": dates[0]},
        treasury=treasury,
        ret=returns,
        all_dates=dates,
    )


def test_run_backtest_skips_gold_benchmark_when_gold_missing() -> None:
    from compass.config import load_config
    from compass.engine.backtest import run_backtest

    cfg = load_config().raw
    cfg = {**cfg, "engine": {**dict(cfg.get("engine") or {}), "start": "2016-06-30"}}
    result = run_backtest(cfg, _backtest_panels())
    assert "60/35/5(黄金可得后)" not in result["returns"].columns
    assert any("黄金基准因 gold 缺失未纳入" in note for note in result["benchmark_notes"])
    assert result["excluded_benchmarks"][0]["reason"] == "黄金基准因 gold 缺失未纳入"


def test_run_backtest_skips_gold_benchmark_when_partial_gold_coverage() -> None:
    from compass.config import load_config
    from compass.engine.backtest import run_backtest

    cfg = load_config().raw
    cfg = {**cfg, "engine": {**dict(cfg.get("engine") or {}), "start": "2016-06-30"}}
    # gold 仅 2018 年后有值：2017-04 起的持有月缺失，必须跳过而不是中途报错。
    result = run_backtest(cfg, _backtest_panels(gold_from="2018-01-01"))
    assert "60/35/5(黄金可得后)" not in result["returns"].columns
    assert any("黄金基准因 gold 覆盖不足未纳入" in note for note in result["benchmark_notes"])
    assert result["excluded_benchmarks"][0]["name"] == "60/35/5(黄金可得后)"


def test_run_backtest_does_not_swallow_non_gold_missing_asset() -> None:
    from compass.config import load_config
    from compass.engine.backtest import run_backtest

    cfg = load_config().raw
    cfg = {**cfg, "engine": {**dict(cfg.get("engine") or {}), "start": "2016-06-30"}}
    for missing_asset in ("cs:000300", "defensive"):
        panels = _backtest_panels(gold_from="2016-01-01")
        panels = Panels(
            sw=panels.sw, sw_first=panels.sw_first, cs=panels.cs, cs_ret=panels.cs_ret,
            cs_first=panels.cs_first, treasury=panels.treasury,
            ret=panels.ret.drop(columns=[missing_asset]), all_dates=panels.all_dates,
        )
        with pytest.raises(ValueError, match="缺少.*收益") as exc_info:
            run_backtest(cfg, panels)
        assert "黄金基准" not in str(exc_info.value)
        assert missing_asset in str(exc_info.value)


def test_run_backtest_skips_signal_lag_when_signal_date_in_pe_gap() -> None:
    from dataclasses import replace

    from compass.config import load_config
    from compass.engine.backtest import run_backtest

    panels = _backtest_panels()
    cs300 = panels.cs["000300"].copy()
    gap = (cs300["date"] >= "2016-04-30") & (cs300["date"] <= "2016-05-31")
    cs300.loc[gap, "pe_erp"] = float("nan")
    panels = replace(panels, cs={"000300": cs300})
    cfg = load_config().raw
    cfg = {**cfg, "engine": {**dict(cfg.get("engine") or {}), "start": "2016-06-30"}}

    result = run_backtest(cfg, panels)
    # 主策略成功，仅 signal_lag_1m 序列缺席并记录原因
    assert "简版-季度" in result["returns"].columns
    assert result["signal_lag"] == {}
    assert result["excluded_sensitivities"][0]["name"] == "signal_lag_1m"
    assert any("信号滞后落入 PE 断档" in note for note in result["sensitivity_notes"])
    assert any("未回填" in note for note in result["sensitivity_notes"])


def test_run_backtest_signal_lag_reraises_non_pe_errors(monkeypatch) -> None:
    from compass.config import load_config
    from compass.engine import backtest as backtest_module
    from compass.engine.backtest import run_backtest

    real_run_weights = backtest_module.run_weights

    def fake_run_weights(config, panels, *args, **kwargs):
        if kwargs.get("signal_lag_months"):
            raise ValueError(
                "回测在 2016-05-31 缺少实际持仓资产的收益：['defensive']；"
                "拒绝按 0 收益或现金替代"
            )
        return real_run_weights(config, panels, *args, **kwargs)

    monkeypatch.setattr(backtest_module, "run_weights", fake_run_weights)
    cfg = load_config().raw
    cfg = {**cfg, "engine": {**dict(cfg.get("engine") or {}), "start": "2016-06-30"}}
    with pytest.raises(ValueError, match="缺少.*收益"):
        run_backtest(cfg, _backtest_panels())


def test_build_backtest_payload_and_report_record_gold_benchmark_exclusion(tmp_path, monkeypatch) -> None:
    from dataclasses import replace

    from compass.config import load_config
    from compass.engine import backtest as backtest_module
    from compass.engine import weekly as weekly_module
    from compass.engine.backtest import build_backtest_payload, run_backtest
    from compass.render import backtest_report

    panels = _backtest_panels()
    sw_row = pd.DataFrame({
        "date": [panels.all_dates[-1]], "code": ["801050"], "close": [100.0],
        "pe": [10.0], "pb": [1.0], "dy": [2.0],
    })
    panels_payload = replace(
        panels, sw=sw_row, sw_first=pd.Series({"801050": panels.all_dates[-1]}),
    )
    store = __import__("compass.storage.repositories", fromlist=["Store"]).Store(tmp_path / "bt.db")
    store.init()
    monkeypatch.setattr(backtest_module, "build_panels", lambda *a, **k: panels_payload)
    monkeypatch.setattr(weekly_module, "build_weekly_curve", lambda *a, **k: {})
    cfg = load_config()
    cfg.raw["engine"] = {**dict(cfg.raw.get("engine") or {}), "start": "2016-06-30"}
    result = run_backtest(cfg.raw, panels)
    monkeypatch.setattr(backtest_module, "run_backtest", lambda config, panels: result)
    run = build_backtest_payload(store, cfg)
    assert "60/35/5(黄金可得后)" not in run.result["returns"].columns
    assert any("黄金基准因 gold 缺失未纳入" in note for note in run.payload["benchmark_notes"])
    assert "黄金基准因 gold 缺失未纳入" in run.payload["params"]["benchmark"]
    assert run.payload["excluded_benchmarks"][0]["name"] == "60/35/5(黄金可得后)"

    target = tmp_path / "report.html"
    monkeypatch.setattr(backtest_report, "OUTPUT_HTML", target)
    out = backtest_report.generate_report(run.result, run.stats)
    assert out.exists()
    assert "黄金基准因 gold 缺失未纳入" in out.read_text(encoding="utf-8")


@pytest.mark.integration
def test_rebalance_records_actual_input_dates(seeded_store) -> None:
    from compass.config import load_config
    from compass.engine import backtest
    from compass.engine.panels import (
        MAX_PE_INPUT_STALE_DAYS,
        MAX_RATE_INPUT_STALE_DAYS,
        build_panels,
    )

    cfg = load_config().raw
    panels = build_panels(seeded_store, cfg)
    t = panels.all_dates.max()
    inputs: dict = {}
    backtest.weights_at(cfg, panels, t, cache={}, wcache={}, tag="fresh", inputs=inputs)
    row = inputs[t.strftime("%Y-%m-%d")]
    assert row["pe_date"] and row["rate_date"]
    assert (t - pd.Timestamp(row["pe_date"])).days <= MAX_PE_INPUT_STALE_DAYS
    assert (t - pd.Timestamp(row["rate_date"])).days <= MAX_RATE_INPUT_STALE_DAYS
    assert row["pe"] > 0 and row["cn10y"] >= 0


def test_baseline_compare_policy_check_is_honest() -> None:
    from compass.config import load_config, policy_fingerprint
    from compass.services.baseline_compare import compare_baseline

    cfg = load_config().raw
    old = {"choice": "简版-季度", "returns": [], "full_metrics": {}}
    new = {"choice": "简版-季度", "returns": [], "full_metrics": {}, "config_hash": policy_fingerprint(cfg)}
    # 旧 artifact 无指纹时不能凭“空值”宣布策略未变。
    unknown = compare_baseline(old, new, cfg)
    assert unknown["policy_unchanged"] is None
    assert unknown["policy_check_basis"] == "unknown"
    # 有冻结 policy-config 时可以做间接比对，并标明依据。
    frozen = compare_baseline(old, new, cfg, frozen_policy=cfg)
    assert frozen["policy_unchanged"] is True
    assert frozen["policy_check_basis"] == "frozen_policy_config"
    # artifact 自带指纹时直接比对。
    tampered = compare_baseline(dict(old, config_hash="deadbeef"), new, cfg)
    assert tampered["policy_unchanged"] is False
    assert tampered["policy_check_basis"] == "artifact_config_hash"


@pytest.mark.integration
def test_internal_missing_month_is_not_zero_return(seeded_store) -> None:
    """标普内部整月断档时，该月及恢复月收益都必须是未知，不能填成 0。"""
    from compass.config import load_config
    from compass.engine.panels import build_panels
    from compass.storage import db

    spx = seeded_store.market.load_frame("spx", ref="")
    months = sorted(set(pd.to_datetime(spx.index).to_period("M")))
    mid = months[len(months) // 2]
    with db.transaction(seeded_store.path) as conn:
        conn.execute(
            "DELETE FROM observations WHERE dataset='spx' AND date BETWEEN ? AND ?",
            (mid.start_time.strftime("%Y-%m-%d"), mid.end_time.strftime("%Y-%m-%d")),
        )

    panels = build_panels(seeded_store, load_config().raw)
    missing_month = mid.to_timestamp("M")
    assert pd.isna(panels.ret.loc[missing_month, "overseas"]), "断档月不能显示为 0 收益"
    next_month = (mid + 1).to_timestamp("M")
    if next_month in panels.ret.index:
        assert pd.isna(panels.ret.loc[next_month, "overseas"]), "恢复月缺少上月可比价，收益同样未知"


@pytest.mark.integration
@pytest.mark.full_db
def test_backtest_artifact_baseline(db_store) -> None:
    missing = db_store.capabilities.missing(artifacts=("backtest",))
    if missing:
        pytest.skip(f"DB lacks {', '.join(missing)}")
    bt = db_store.artifacts.get("backtest")
    m = bt["full_metrics"][bt["choice"]]
    # v6.1：ERP 改为分段口径（2011-06 起中证滚动 PE 日频，更早乐咕静态 PE
    # 月频），不再双源各半；月中不再使用上月末 PE，策略指纹未变。
    assert m["cagr"] == pytest.approx(0.06279279240644864, abs=1e-6)
    assert m["max_drawdown"] == pytest.approx(-0.13599191998475701, abs=1e-6)
    v = bt["validation_metrics"][bt["choice"]]
    assert v["cagr"] == pytest.approx(0.06673998634961031, abs=1e-5)
    assert bt["config_hash"].startswith("bb52e983f966")
    assert bt.get("data_fingerprint")
    assert "signal_lag_1m" in bt["sensitivity"]
    assert "adjusted_proxies" in bt["sensitivity"]
    assert bt["attribution"]["by_bucket"]


@pytest.mark.integration
def test_frozen_quarterly_weights(seeded_store) -> None:
    from compass.config import load_config
    from compass.engine import backtest
    from compass.engine.panels import build_panels

    cfg = load_config().raw
    panels = build_panels(seeded_store, cfg)
    expected = {
        "2011-03-31": {"cs:000300": 0.1, "cs:930955": 0.2, "defensive": 0.55, "overseas": 0.05, "sw:801050": 0.053846, "sw:801120": 0.023077, "sw:801150": 0.023077},
        "2020-03-31": {"cs:000300": 0.1, "cs:930955": 0.3, "defensive": 0.37, "overseas": 0.05, "sw:801050": 0.105, "sw:801120": 0.0375, "sw:801150": 0.0375},
    }
    cache, wcache = {}, {}
    for day, weights in expected.items():
        got = backtest.weights_at(cfg, panels, pd.Timestamp(day), cache=cache, wcache=wcache, tag="frozen")
        for key, value in weights.items():
            assert got[key] == pytest.approx(value, abs=1e-9)
