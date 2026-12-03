# -*- coding: utf-8 -*-
"""配置加载与校验。"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from core.paths import CONFIG_PATH


def load_config(path: Path | None = None) -> dict[str, Any]:
    with open(path or CONFIG_PATH, "r", encoding="utf-8") as f:
        config = json.load(f)
    from datasource.validate import validate_config

    validate_config(config)
    return config
