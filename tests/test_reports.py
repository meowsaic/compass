from __future__ import annotations

import pytest

from compass.render import markdown


@pytest.mark.integration
def test_markdown_generation(seeded_store, tmp_path, monkeypatch) -> None:
    analysis = seeded_store.artifacts.get("analysis")
    bt = seeded_store.artifacts.get("backtest") or {}
    from compass.config import load_config

    monkeypatch.setattr(markdown, "DOCS", tmp_path)
    path = markdown.generate_markdown(analysis, load_config().raw, bt)
    text = path.read_text(encoding="utf-8")
    assert "当前权益目标" in text
    assert "不是实际持仓权重" in text
    assert "本地 Web" in text
    assert "回测与样本外验证" in text
