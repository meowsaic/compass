"""领域类型：存储、服务与 Web/CLI 之间的稳定契约。"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class Quote:
    key: str
    code: str
    market: str
    name: str = ""
    price: float | None = None
    pre_close: float | None = None
    change_pct: float | None = None
    pe_ttm: float | None = None
    pb: float | None = None
    updated_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Transaction:
    id: str
    date: str
    side: str
    code: str
    market: str
    name: str = ""
    bucket: str = ""
    shares: float = 0.0
    price: float = 0.0
    fee: float = 0.0
    note: str = ""
    created_at: str = ""
    seq: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DatasetInfo:
    key: str
    title: str
    kind: str
    provider: str = ""
    source: str = ""
    endpoint: str = ""
    frequency: str = ""
    notes: str = ""
    updated_at: str | None = None
    rows: int = 0
    refs: int = 0
    fields: int = 0
    first_date: str | None = None
    last_date: str | None = None


@dataclass
class ArtifactInfo:
    name: str
    schema_version: int
    config_version: str
    data_as_of: str | None
    generated_at: str
    config_hash: str = ""
    engine_version: str = ""


@dataclass
class Panels:
    sw: Any
    sw_first: Any
    cs: dict[str, Any]
    cs_ret: dict[str, Any]
    cs_first: dict[str, Any]
    treasury: Any
    ret: Any
    all_dates: Any
    pe_source: str = "csindex"
    warnings: list[str] = field(default_factory=list)
