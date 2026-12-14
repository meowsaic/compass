from __future__ import annotations

import copy

from compass.config import load_config
from compass.research.buckets import TACTICAL, _bases, _variants


def test_bucket_variants_keep_tactical_total() -> None:
    raw = copy.deepcopy(load_config().raw)
    for name, (_, variant) in _variants(raw).items():
        bases = _bases(variant)
        total = sum(bases[b] for b in TACTICAL)
        assert abs(total - 0.5) < 1e-6, f"{name} 战术 base 合计 {total}"
        assert all(bases[b] >= 0 for b in TACTICAL), name


def test_baseline_variant_does_not_change_config() -> None:
    raw = copy.deepcopy(load_config().raw)
    baseline = _variants(raw)["baseline"][1]
    assert _bases(baseline) == _bases(raw)
    assert baseline is not raw
