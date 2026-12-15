from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from compass.domain.types import Panels
from compass.research import odds


def _panels(months: int = 240, with_margin: bool = True) -> tuple[object, Panels]:
    rng = np.random.default_rng(11)
    dates = pd.date_range("2005-01-31", periods=months, freq="ME")
    pe = 12 + 6 * np.sin(np.linspace(0, 8 * np.pi, months)) + rng.normal(0, 0.4, months)
    cs300 = pd.DataFrame(
        {
            "date": dates,
            "close": np.cumprod(1 + rng.normal(0.004, 0.07, months)) * 3000,
            "pe": pe,
            "pe_erp": pe,
        }
    )
    y10 = pd.Series(3.0 - np.linspace(0, 1.2, months) + rng.normal(0, 0.1, months), index=dates)
    treasury = pd.DataFrame({"date": dates, "cn2y": (y10 - 0.5).to_numpy(), "cn10y": y10.to_numpy()})
    ret = pd.Series(rng.normal(0.006, 0.07, months), index=dates)

    m_dates = pd.date_range("2012-09-30", "2024-12-31", freq="ME")
    margin = pd.DataFrame(
        {
            "margin_balance": 8000 * np.cumprod(1 + rng.normal(0.01, 0.06, len(m_dates))),
            "avg_guarantee_ratio": 250 + 30 * np.sin(np.linspace(0, 6 * np.pi, len(m_dates))),
        },
        index=m_dates,
    )
    panels = Panels(
        sw=pd.DataFrame(),
        sw_first=pd.Series(dtype="datetime64[ns]"),
        cs={"000300": cs300},
        cs_ret={},
        cs_first={},
        treasury=treasury,
        ret=pd.DataFrame({"cs:000300": ret}),
        all_dates=dates,
    )
    store = SimpleNamespace(
        market=SimpleNamespace(
            load_frame=lambda dataset, ref="": margin if (dataset == "margin" and with_margin) else pd.DataFrame()
        )
    )
    return store, panels


def test_expanding_ecdf_has_no_lookahead() -> None:
    s = pd.Series(np.linspace(0.0, 1.0, 60))
    changed = s.copy()
    changed.iloc[40:] = 100.0
    base = odds._expanding_ecdf(s, min_periods=12)
    after = odds._expanding_ecdf(changed, min_periods=12)
    # 未来值改动不得影响历史分位；样本外的前 11 个月必须留空
    assert base.iloc[:40].equals(after.iloc[:40])
    assert base.iloc[:11].isna().all()
    assert base.dropna().between(0, 1).all()


def test_score_direction_is_inverted_for_negative_dimensions() -> None:
    s = pd.Series(np.linspace(0.0, 1.0, 80))
    positive = odds._score(s, positive=True).dropna()
    negative = odds._score(s, positive=False).dropna()
    assert positive.iloc[-1] > 0.95
    assert negative.iloc[-1] < 0.05


def test_rolling_detrend_removes_constant_level() -> None:
    flat = pd.Series(np.full(200, 5.0))
    assert odds._rolling_detrend(flat).dropna().abs().max() < 1e-9


def test_composite_reports_partial_coverage_when_dimensions_missing() -> None:
    store, panels = _panels()
    scores = odds.build_scores(store, panels)
    # 交易结构情绪维度缺数据：覆盖度必须是 80%，不能因为归一化变成 100%
    assert scores["coverage"].dropna().iloc[-1] == pytest.approx(0.8)
    assert scores["dimensions"]["sentiment"]["score"].empty
    composite = scores["composite"].dropna()
    assert composite.between(0, 1).all()
    # 两融缺失时杠杆维度留空，不得用 0 冒充满分/零分
    store_wo, _ = _panels(with_margin=False)
    no_margin = odds.build_scores(store_wo, panels)
    assert no_margin["dimensions"]["leverage"]["score"].empty
    assert no_margin["coverage"].dropna().iloc[-1] == pytest.approx(0.6)
