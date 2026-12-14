from __future__ import annotations

import pytest

from compass.domain.allocation import allocate_with_caps, erp_value, installment_plan


def test_erp_value() -> None:
    assert erp_value(10, 2.0) == pytest.approx(8.0)
    with pytest.raises(ValueError):
        erp_value(0, 2.0)
    with pytest.raises(ValueError):
        erp_value(10, None)


def test_allocate_with_caps_respects_bounds() -> None:
    w = allocate_with_caps({"a": 0.5, "b": 0.3, "c": 0.2}, 0.6, {"a": 0.1, "b": 0.1, "c": 0.05}, {"a": 0.3, "b": 0.4, "c": 0.3})
    assert sum(w.values()) == pytest.approx(0.6)
    assert w["a"] <= 0.3 + 1e-9
    assert w["c"] >= 0.05 - 1e-9


def test_installment_plan() -> None:
    plan = installment_plan(120000, 10000, 12)
    assert plan["first_month"] == pytest.approx(10000)
    assert plan["monthly_new"] == pytest.approx(10000)
    one = installment_plan(120000, 10000, 1)
    assert one["monthly_lump"] == 0
