from __future__ import annotations

import pandas as pd
import pytest

from compass.domain.valuation import build_industry_metrics
from compass.services.data_quality import _cs_index_audit
from compass.services.data_repair import (
    clean_csindex_pseudo_rows,
    repair_sw_imp_proxy,
)
from compass.sources import csindex, long_history
from compass.storage import db
from compass.storage.repositories import Store

EMPTY_DAILY = pd.DataFrame(columns=["date", "code", "name", "close", "pe", "pb", "dy"])


def _coal_rows() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": pd.to_datetime(["2021-12-31", "2022-01-31"]),
            "code": ["801950", "801950"],
            "name": ["煤炭", "煤炭"],
            "close": [2307.15, 2400.0],
            "pe": [10.0, 11.0],
            "pb": [1.4, 1.5],
            "dy": [5.0, 5.2],
        }
    )


def test_imp_field_metadata_excludes_series_even_when_max_name_is_coal() -> None:
    # series_names() 取 MAX(name) 得到“煤炭”，但任一字段带 Imp_ 前缀时仍必须排除。
    raw = {
        "sw_monthly": _coal_rows(),
        "sw_daily": EMPTY_DAILY,
        "sw_monthly_field_names": {
            "801950": {
                "close": "煤炭",
                "pe": "煤炭",
                "pb": "煤炭",
                "dy": "Imp_国防军工",
            }
        },
    }
    assert build_industry_metrics(raw) == []
    # 正常煤炭序列（所有字段均为煤炭）不应被误伤。
    normal = dict(raw, sw_monthly_field_names={"801950": {f: "煤炭" for f in ("close", "pe", "pb", "dy")}})
    rows = build_industry_metrics(normal)
    assert [row["ref"] for row in rows] == ["sw:801950"]
    assert rows[0]["name"] == "煤炭"
    assert rows[0]["pe"] == pytest.approx(11.0)


def test_row_level_imp_name_is_filtered_without_dropping_normal_coal_rows() -> None:
    frame = pd.concat(
        [
            pd.DataFrame(
                {
                    "date": pd.to_datetime(["2014-02-28"]),
                    "code": ["801950"],
                    "name": ["Imp_国防军工"],
                    "close": [926.41],
                    "pe": [86.17],
                    "pb": [5.63],
                    "dy": [0.38],
                }
            ),
            _coal_rows(),
        ],
        ignore_index=True,
    )
    rows = build_industry_metrics({"sw_monthly": frame, "sw_daily": EMPTY_DAILY})
    assert len(rows) == 1
    row = rows[0]
    assert row["name"] == "煤炭"
    # 只统计煤炭两行；若代理行混入，n 会变成 3 且 certainty_years 会被拉长。
    assert row["n"] == 2
    assert row["certainty_years"] == pytest.approx(0.1)
    assert row["pe"] == pytest.approx(11.0)


def test_repair_sw_imp_proxy_is_repeatable_and_fixes_meta(store: Store) -> None:
    proxy_dates = ["2014-02-28", "2014-03-31", "2015-01-30"]
    proxy = pd.DataFrame(
        {
            "date": pd.to_datetime(proxy_dates),
            "close": [926.41, 832.12, 1358.89],
            "pe": [86.17, 77.4, 118.33],
            "pb": [5.63, 4.93, 5.64],
            "dy": [0.38, 0.43, 0.27],
        }
    )
    coal = pd.DataFrame(
        {
            "date": pd.to_datetime(["2021-12-31", "2022-01-31"]),
            "close": [2307.15, 2400.0],
            "pe": [10.0, 11.0],
            "pb": [1.4, 1.5],
            "dy": [5.0, 5.2],
        }
    )
    store.market.upsert_series(
        "sw_monthly", "801950", pd.concat([proxy, coal], ignore_index=True),
        ["close", "pe", "pb", "dy"], name="煤炭",
    )
    with db.transaction(store.path) as conn:
        conn.execute(
            "UPDATE series_meta SET name='Imp_国防军工' WHERE dataset='sw_monthly' AND ref='801950' AND field='dy'"
        )

    result = repair_sw_imp_proxy(store, log=lambda *a, **k: None)
    assert result["deleted_rows"] == len(proxy_dates) * 4
    assert result["deleted_first"] == "2014-02-28"
    assert result["deleted_last"] == "2015-01-30"
    assert result["remaining_rows"] == 8
    assert result["remaining_first"] == "2021-12-31"
    assert result["remaining_last"] == "2022-01-31"
    assert result["meta_names_before"]["dy"] == "Imp_国防军工"
    assert set(result["meta_names_after"].values()) == {"煤炭"}

    frame = store.market.load_frame("sw_monthly", ref="801950")
    assert list(frame.index.strftime("%Y-%m-%d")) == ["2021-12-31", "2022-01-31"]
    assert float(frame.loc["2021-12-31", "pe"]) == pytest.approx(10.0)
    assert db.verify_database(store.path)["ok"] is True

    # 重复执行幂等：不再删行，煤炭行保持不动。
    again = repair_sw_imp_proxy(store, log=lambda *a, **k: None)
    assert again["deleted_rows"] == 0
    assert again["remaining_rows"] == 8


def _seed_cs_index_rows(store: Store) -> None:
    rows = pd.DataFrame(
        {
            "date": pd.to_datetime(
                [
                    "2014-01-01",  # 伪行：与首个有效观测 2014-01-02 完全相同
                    "2014-01-02",
                    "2014-01-03",
                    "2018-06-15",
                    "2018-06-18",  # 伪行：amount=0 且与前一日持平
                    "2018-06-19",
                ]
            ),
            "close": [2321.98, 2321.98, 2290.78, 4380.66, 4380.58, 4161.51],
            "pe": [9.39, 9.39, 9.28, 16.75, 16.75, 15.99],
            "amount": [490.12, 490.12, 577.4, 3319.54, 0.0, 4498.03],
        }
    )
    store.market.upsert_series(
        "cs_index", "000300", rows, ["close", "pe", "amount"], name="000300"
    )
    long_rows = pd.DataFrame(
        {
            "date": pd.to_datetime(
                [
                    "2005-01-01",  # 基期行：数值与下一交易日相同也必须保留
                    "2005-01-04",
                    "2014-01-02",
                    "2018-06-15",
                    "2018-06-18",  # 伪行
                    "2018-06-19",
                ]
            ),
            "close": [982.79, 982.79, 2321.98, 4380.66, 4380.58, 4161.51],
            "pe": [float("nan"), float("nan"), 9.39, 16.75, 16.75, 15.99],
            "amount": [44.32, 44.32, 490.12, 3319.54, 0.0, 4498.03],
        }
    )
    store.market.upsert_series(
        "cs_index_long", "000300", long_rows, ["close", "pe", "amount"], name="000300"
    )


def test_clean_csindex_removes_pseudo_rows_preserves_base_and_normal_rows(store: Store) -> None:
    _seed_cs_index_rows(store)

    dry = clean_csindex_pseudo_rows(store, dry_run=True, log=lambda *a, **k: None)
    assert dry["datasets"]["cs_index"]["deleted_rows"] == 0
    assert dry["datasets"]["cs_index"]["candidate_dates"] == 2
    assert dry["datasets"]["cs_index_long"]["candidate_dates"] == 1
    assert len(store.market.load_series("cs_index")) == 18  # dry-run 不删数据

    result = clean_csindex_pseudo_rows(store, log=lambda *a, **k: None)
    short = result["datasets"]["cs_index"]
    long = result["datasets"]["cs_index_long"]
    assert short["deleted_rows"] == 6  # 2 个伪行日期 × 3 字段
    assert short["first_date"] == "2014-01-01"
    assert short["last_date"] == "2018-06-18"
    assert long["deleted_rows"] == 3  # 2018-06-18 × 3 字段；基期行未被删
    assert long["first_date"] == "2018-06-18"

    cs = store.market.load_frame("cs_index", ref="000300")
    assert list(cs.index.strftime("%Y-%m-%d")) == [
        "2014-01-02", "2014-01-03", "2018-06-15", "2018-06-19",
    ]
    cl = store.market.load_frame("cs_index_long", ref="000300")
    assert list(cl.index.strftime("%Y-%m-%d")) == [
        "2005-01-01", "2005-01-04", "2014-01-02", "2018-06-15", "2018-06-19",
    ]
    assert float(cl.loc["2005-01-01", "close"]) == pytest.approx(982.79)
    assert float(cl.loc["2018-06-19", "close"]) == pytest.approx(4161.51)
    assert db.verify_database(store.path)["ok"] is True

    # 重复执行不再删行。
    again = clean_csindex_pseudo_rows(store, log=lambda *a, **k: None)
    assert again["datasets"]["cs_index"]["deleted_rows"] == 0
    assert again["datasets"]["cs_index_long"]["deleted_rows"] == 0


def test_csindex_fetch_entry_drops_pseudo_rows_but_keeps_base_row(store: Store, monkeypatch) -> None:
    frame = pd.DataFrame(
        {
            "date": pd.to_datetime(
                ["2005-01-01", "2005-01-04", "2018-06-15", "2018-06-18", "2018-06-19"]
            ),
            "close": [982.79, 982.79, 3000.0, 3000.0, 3010.0],
            "pe": [float("nan"), float("nan"), 30.0, 30.0, 31.0],
            "amount": [44.32, 44.32, 100.0, 0.0, 120.0],
        }
    )
    monkeypatch.setattr(long_history, "_cs_long", lambda code, start="20050101": frame.copy())
    assert long_history.refresh_cs_long(store, "000300") > 0
    stored = store.market.load_frame("cs_index_long", ref="000300")
    assert "2005-01-01" in stored.index.strftime("%Y-%m-%d").tolist()
    assert "2018-06-18" not in stored.index.strftime("%Y-%m-%d").tolist()
    # 纯函数：不传保护日期时会命中基期行，传入保护后保留。
    assert bool(csindex.pseudo_row_mask(frame).any())
    kept = csindex.drop_pseudo_rows(frame, protect_dates={csindex.CS_LONG_BASE_DATE})
    assert "2005-01-01" in kept["date"].dt.strftime("%Y-%m-%d").tolist()
    assert "2018-06-18" not in kept["date"].dt.strftime("%Y-%m-%d").tolist()


def test_cs_index_audit_reports_pe_jump_and_short_history_without_modifying(store: Store) -> None:
    store.market.upsert_series(
        "cs_index", "000852",
        pd.DataFrame(
            {
                "date": pd.to_datetime(["2014-09-24", "2014-09-25"]),
                "close": [5984.15, 5989.88],
                "pe": [7.19, 48.97],
                "amount": [100.0, 110.0],
            }
        ),
        ["close", "pe", "amount"], name="000852",
    )
    store.market.upsert_series(
        "cs_index", "000510",
        pd.DataFrame(
            {
                "date": pd.to_datetime(["2014-01-02", "2024-09-03"]),
                "close": [2597.0, 3000.0],
                "amount": [673.71, 500.0],
            }
        ),
        ["close", "amount"], name="000510",
    )
    store.market.upsert_series(
        "cs_index", "000510",
        pd.DataFrame({"date": pd.to_datetime(["2024-09-03"]), "pe": [25.0]}),
        ["pe"], name="000510",
    )

    issues = _cs_index_audit(store, "cs_index")
    jump = next(i for i in issues if i["code"] == "cs_pe_level_jump")
    assert jump["severity"] == "warning"
    assert jump["ref"] == "000852"
    assert jump["date"] == "2014-09-25"
    assert jump["prev"] == pytest.approx(7.19)
    assert jump["current"] == pytest.approx(48.97)
    assert jump["multiple"] == pytest.approx(6.81, abs=0.01)
    assert "上游口径待核验" in jump["note"]
    short = next(i for i in issues if i["code"] == "short_pe_history")
    assert short["severity"] == "warning"
    assert short["ref"] == "000510"
    assert short["pe_first_date"] == "2024-09-03"
    assert "不补值" in short["note"]
    # 审计只告警，不改历史值。
    pe = store.market.load_frame("cs_index", ref="000852")["pe"]
    assert float(pe.loc[pd.Timestamp("2014-09-25")]) == pytest.approx(48.97)
