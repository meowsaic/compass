from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DB = ROOT / "data" / "compass.db"
CONFIG = ROOT / "config.json"


def _db_digest() -> str:
    """正式库的逻辑摘要：用行数与数值合计判断是否被改写。

    不能比较文件字节：SQLite 的 WAL checkpoint 会更新主库头部与校验信息，
    即使没有任何数据变化，文件哈希也会变，导致误报。
    """
    if not DB.exists():
        return ""
    import sqlite3

    conn = sqlite3.connect(str(DB))
    try:
        parts: list[str] = []
        for table in ("observations", "series_meta", "artifacts", "artifact_runs", "fetch_log"):
            try:
                count = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            except sqlite3.OperationalError:
                continue
            parts.append(f"{table}={count}")
        total = conn.execute(
            "SELECT COUNT(*), ROUND(COALESCE(SUM(value), 0), 2) FROM observations"
        ).fetchone()
        parts.append(f"obs={total[0]}/{total[1]}")
        return "|".join(parts)
    finally:
        conn.close()


def _formal_snapshot() -> dict[str, str]:
    """正式配置哈希与数据库逻辑摘要；测试会话前后必须一致。"""
    import hashlib

    config_hash = hashlib.sha256(CONFIG.read_bytes()).hexdigest() if CONFIG.exists() else ""
    return {"config": config_hash, "db": _db_digest()}


def pytest_sessionstart(session):
    """任何测试都不得改写用户正式配置或正式数据库。"""
    session._compass_formal_hash = _formal_snapshot()


def pytest_sessionfinish(session, exitstatus):
    expected = getattr(session, "_compass_formal_hash", {})
    actual = _formal_snapshot()
    changed = [key for key in set(expected) | set(actual) if expected.get(key) != actual.get(key)]
    assert not changed, f"测试修改了正式数据：{changed}；请改用临时配置/数据库"


class _PublicDbCapabilities:
    """真实库副本的能力检测：缺失的数据集/产物由依赖测试显式 skip。"""

    def __init__(self, store) -> None:
        self._store = store
        self._datasets: set[str] | None = None

    @property
    def datasets(self) -> set[str]:
        if self._datasets is None:
            available = {info.key for info in self._store.market.list_datasets() if info.rows > 0}
            if self._store.market.nt_holders_summary()["rows"] > 0:
                available.add("nt_holders")
            self._datasets = available
        return self._datasets

    def has_dataset(self, name: str) -> bool:
        return name in self.datasets

    def has_artifact(self, name: str) -> bool:
        return self._store.artifacts.get(name) is not None

    def missing(
        self,
        *,
        datasets: tuple[str, ...] = (),
        artifacts: tuple[str, ...] = (),
    ) -> list[str]:
        missing = [name for name in datasets if not self.has_dataset(name)]
        missing.extend(f"{name} artifact" for name in artifacts if not self.has_artifact(name))
        return missing


@pytest.fixture()
def store(tmp_path):
    from compass.storage.repositories import Store

    s = Store(tmp_path / "test.db")
    s.init()
    return s


@pytest.fixture()
def db_store(tmp_path):
    """真实库的一致性临时副本；集成测试永远不能写原始个人库。"""
    if not DB.exists():
        pytest.skip("缺少 data/compass.db，跳过集成测试")
    from compass.storage.db import backup
    from compass.storage.repositories import Store

    copy_path = tmp_path / "compass-integration.db"
    backup(DB, copy_path)
    store = Store(copy_path)
    store.init()
    store.capabilities = _PublicDbCapabilities(store)
    return store


@pytest.fixture(scope="session")
def _seeded_template_db(tmp_path_factory):
    """整个会话只构建一次合成分层库模板，每个测试再复制独立副本。"""
    import contextlib
    import io

    import numpy as np
    import pandas as pd

    from compass.config import load_config
    from compass.domain.types import Quote
    from compass.storage.repositories import Store

    path = tmp_path_factory.mktemp("seeded") / "template.db"
    store = Store(path)
    store.init()
    cfg = load_config()
    raw = cfg.raw

    today = pd.Timestamp.today().normalize()
    last_bday = pd.bdate_range(end=today, periods=1)[0]
    month_ends = pd.date_range("2010-01-31", today, freq="ME")
    month_n = len(month_ends)
    bdays_400 = pd.bdate_range(end=last_bday, periods=400)
    bdays_60 = pd.bdate_range(end=last_bday, periods=60)
    bdays_30 = pd.bdate_range(end=last_bday, periods=30)
    bdays_10 = pd.bdate_range(end=last_bday, periods=10)

    config_cs = {
        "000300", "000905", "000852", "930955", "H30269",
        *[
            str(m.get("ref", "")).split(":", 1)[1]
            for b in raw.get("buckets", [])
            for m in b.get("members", [])
            if str(m.get("ref", "")).startswith("cs:")
        ],
    }
    config_sw = {
        str(m.get("ref", "")).split(":", 1)[1]
        for b in raw.get("buckets", [])
        for m in b.get("members", [])
        if str(m.get("ref", "")).startswith("sw:") and m.get("active", True)
    }
    cs_codes = sorted(config_cs)
    sw_codes = sorted(config_sw)

    def _frozen_rank_curve(dates: pd.DatetimeIndex, *, low_at_t2: bool) -> np.ndarray:
        """构造在 2011-03 处于中位、在 2020-03 处于低位/中位的估值序列。

        用于冻结季度权重测试：覆盖估值纪律在中位（mult=1.0）与
        低位（mult=1.2）两类分支，断言保持原数值不变。
        """
        i1 = int(dates.get_loc(pd.Timestamp("2011-03-31")))
        i2 = int(dates.get_loc(pd.Timestamp("2020-03-31")))
        head = np.array([
            16.0, 17.0, 18.0, 17.5, 16.5, 15.5, 14.5, 15.0,
            15.5, 16.0, 17.0, 17.5, 16.5, 15.5, 16.0,
        ])
        values = np.empty(len(dates), dtype=float)
        values[: i1 + 1] = head[: i1 + 1]
        for idx in range(i1 + 1, len(dates)):
            if low_at_t2:
                if idx == i2:
                    values[idx] = 10.0
                elif idx < i2:
                    values[idx] = 17.5 + 2.0 * np.sin((idx - i1) / 7.0)
                else:
                    values[idx] = 15.0 + 2.0 * np.sin((idx - i2) / 9.0)
            else:
                values[idx] = 16.0 if idx == i2 else 16.0 + 1.5 * np.sin((idx - i1) / 4.0)
        return values

    low_curve = _frozen_rank_curve(month_ends, low_at_t2=True)
    mid_curve = _frozen_rank_curve(month_ends, low_at_t2=False)

    # 申万月度：与配置中启用的行业连续无缺月，支撑面板与十年分位。
    k = np.arange(month_n)
    for i, code in enumerate(sw_codes):
        pe = 12.0 + (i % 5) * 0.8 + np.cos(k / 10.0 + i) * 0.5
        pb = 1.2 + (i % 4) * 0.15 + np.sin(k / 9.0 + i) * 0.05
        if code == "801050":
            pb = low_curve * 0.11
        elif code == "801150":
            pe = mid_curve
        store.market.upsert_series(
            "sw_monthly",
            code,
            pd.DataFrame(
                {
                    "date": month_ends,
                    "close": 100.0 + i * 5.0 + k * 0.4 + np.sin(k / 6.0 + i) * 2.0,
                    "pe": pe,
                    "pb": pb,
                    "dy": 2.0 + (i % 3) * 0.3 + np.cos(k / 8.0 + i) * 0.1,
                }
            ),
            ["close", "pe", "pb", "dy"],
            name=f"行业{code}",
        )
    daily_k = np.arange(len(bdays_10))
    for i, code in enumerate(sw_codes):
        store.market.upsert_series(
            "sw_daily",
            code,
            pd.DataFrame(
                {
                    "date": bdays_10,
                    "close": 120.0 + i + daily_k * 0.05,
                    "pe": 12.5 + (i % 4) * 0.2,
                    "pb": 1.3 + (i % 3) * 0.1,
                    "dy": 2.2 + (i % 3) * 0.1,
                }
            ),
            ["close", "pe", "pb", "dy"],
            name=f"行业{code}",
        )

    # 中证长历史：配置代码给月末序列，000985 额外给 400 个交易日供趋势/风险状态。
    for i, code in enumerate([*cs_codes, "000985"]):
        dates = bdays_400 if code == "000985" else month_ends
        n = len(dates)
        idx = np.arange(n)
        pe = 12.0 + (i % 6) * 0.7 + np.cos(idx / 12.0 + i) * 0.3
        if code in {"000300", "930955"}:
            pe = low_curve
        store.market.upsert_series(
            "cs_index_long",
            code,
            pd.DataFrame(
                {
                    "date": dates,
                    "close": 3000.0 + i * 100.0 + idx * 0.5 + np.sin(idx / 10.0 + i) * 20.0,
                    "pe": pe,
                }
            ),
            ["close", "pe"],
            name=f"指数{code}",
        )

    # 中证当期：月末 + 最近 30 个交易日，满足 freshness 与字段检查。
    for i, code in enumerate(cs_codes):
        dates = pd.DatetimeIndex(sorted(set(month_ends) | set(bdays_30)))
        n = len(dates)
        idx = np.arange(n)
        store.market.upsert_series(
            "cs_index",
            code,
            pd.DataFrame(
                {
                    "date": dates,
                    "close": 3100.0 + i * 80.0 + idx * 0.6 + np.sin(idx / 11.0 + i) * 25.0,
                    "pe": 12.5 + (i % 5) * 0.6 + np.cos(idx / 13.0 + i) * 0.3,
                }
            ),
            ["close", "pe"],
            name=f"指数{code}",
        )
        store.market.upsert_series(
            "cs_dividend",
            code,
            pd.DataFrame(
                {
                    "date": bdays_60,
                    "dy1": 2.0 + (i % 4) * 0.2,
                    "dy2": 1.5 + (i % 3) * 0.1,
                }
            ),
            ["dy1", "dy2"],
            name=f"指数{code}",
        )

    store.market.upsert_series(
        "legulegu_pe",
        "000300",
        pd.DataFrame({"date": month_ends, "static_pe": 12.0 + np.sin(k / 12.0) * 0.5}),
        ["static_pe"],
        name="乐咕",
    )

    treasury_dates = pd.bdate_range("2010-01-04", last_bday)
    treasury_origin = treasury_dates[0]
    treasury_days = np.asarray((treasury_dates - treasury_origin).days, dtype=float)
    t1_days = float((pd.Timestamp("2011-03-31") - treasury_origin).days)
    t2_days = float((pd.Timestamp("2020-03-31") - treasury_origin).days)
    y10 = np.interp(
        treasury_days,
        [0.0, t1_days, t2_days, float(treasury_days[-1])],
        [4.0, 3.75, 2.0, 2.5],
    )
    treasury_frame = pd.DataFrame(
        {
            "date": treasury_dates,
            "cn10y": y10,
            "cn2y": y10 - 0.6,
        }
    )
    store.market.upsert_series(
        "treasury_long", "", treasury_frame, ["cn10y", "cn2y"], name="国债长历史"
    )
    store.market.upsert_series(
        "treasury",
        "",
        treasury_frame.tail(400)[["date", "cn10y"]],
        ["cn10y"],
        name="10Y",
    )

    for dataset, base, name in (
        ("spx", 1500.0, "标普500"),
        ("gold", 300.0, "黄金"),
        ("soybean", 3000.0, "豆粕"),
    ):
        store.market.upsert_series(
            dataset,
            "",
            pd.DataFrame(
                {
                    "date": month_ends,
                    "close": base
                    + np.arange(month_n) * (base * 0.005)
                    + np.sin(k / 7.0) * (base * 0.02),
                }
            ),
            ["close"],
            name=name,
        )

    mac_dates = pd.date_range("2010-03-31", today, freq="QE")
    mac_idx = np.arange(len(mac_dates))
    store.market.upsert_series(
        "macro_cn",
        "",
        pd.DataFrame(
            {
                "date": mac_dates,
                "gdp_yoy_nominal": 8.0 + np.sin(mac_idx / 4.0) * 1.5,
                "gdp_ttm": 500000.0 + mac_idx * 12000.0,
            }
        ),
        ["gdp_yoy_nominal", "gdp_ttm"],
        name="中国季度 GDP",
    )

    issuance_dates = pd.date_range("2015-01-31", today, freq="ME")
    issuance_idx = np.arange(len(issuance_dates))
    store.market.upsert_series(
        "fund_issuance",
        "",
        pd.DataFrame(
            {
                "date": issuance_dates,
                "shares_equity": 500.0 + np.sin(issuance_idx / 8.0) * 100.0 + issuance_idx * 0.5,
            }
        ),
        ["shares_equity"],
        name="新成立基金发行份额",
    )

    margin_dates = pd.bdate_range(end=last_bday, periods=500)
    margin_idx = np.arange(len(margin_dates))
    store.market.upsert_series(
        "margin",
        "",
        pd.DataFrame(
            {
                "date": margin_dates,
                "margin_balance": 15000.0 + margin_idx * 2.0,
                "balance_ratio": 2.5,
                "trade_amt_ratio": 8.0,
                "avg_guarantee_ratio": 250.0 + np.sin(margin_idx / 30.0) * 5.0,
                "investor_num": 500000.0 + margin_idx * 10.0,
                "margin_liab_investor_num": 400000.0,
                "fin_balance": 14000.0 + margin_idx * 1.5,
                "loan_balance": 1000.0 + margin_idx * 0.2,
                "margin_trade_amt": 1000.0 + margin_idx * 0.1,
                "total_guarantee": 20000.0 + margin_idx * 3.0,
            }
        ),
        [
            "margin_balance", "balance_ratio", "trade_amt_ratio", "avg_guarantee_ratio",
            "investor_num", "margin_liab_investor_num", "fin_balance", "loan_balance",
            "margin_trade_amt", "total_guarantee",
        ],
        name="两融",
    )

    # 国家队配置池：全部代码同一交易日历，保证总量与宽基拆分都完整。
    nt_items = list((raw.get("flows") or {}).get("national_team", {}).get("etfs") or [])
    nt_dates = bdays_30
    nt_k = np.arange(len(nt_dates))
    for i, item in enumerate(nt_items):
        code = str(item["code"])
        store.market.upsert_series(
            "nt_shares",
            code,
            pd.DataFrame(
                {
                    "date": nt_dates,
                    "shares": 1.0e8 * (1 + i % 5) + nt_k * 1.0e6 * (1 + i % 3),
                }
            ),
            ["shares"],
            name=str(item.get("name") or ""),
        )
        store.market.upsert_series(
            "nt_prices",
            code,
            pd.DataFrame({"date": nt_dates, "close": 1.0 + (i % 10) * 0.5 + nt_k * 0.001}),
            ["close"],
            name=str(item.get("name") or ""),
        )

    holder_rows = []
    for item in nt_items[:2]:
        code = str(item["code"])
        for period, shares in (("2024-06-30", 0.8e8), ("2024-12-31", 1.0e8)):
            holder_rows.append(
                {
                    "code": code,
                    "period": period,
                    "holder": "中央汇金投资有限责任公司",
                    "shares": shares,
                    "pct": 40.0,
                    "group": "汇金投资",
                }
            )
    if holder_rows:
        store.market.upsert_nt_holders(pd.DataFrame(holder_rows))

    universe_cfg = ((raw.get("flows") or {}).get("national_team") or {}).get("universe") or {}
    index_match = {
        str(rule.get("name")): str((rule.get("match") or [""])[0])
        for rule in universe_cfg.get("indexes") or []
    }
    catalog_rows = []
    universe_codes: list[str] = []
    for item in nt_items:
        if item.get("kind") != "broad":
            continue
        tracking = index_match.get(str(item.get("group") or ""), "")
        if not tracking:
            continue
        code = str(item["code"])
        catalog_rows.append(
            {
                "code": code,
                "name": str(item.get("name") or ""),
                "market": str(item.get("market") or "sh"),
                "tracking": tracking,
            }
        )
        universe_codes.append(code)
    store.market.upsert_etf_catalog(catalog_rows)
    u_k = np.arange(len(bdays_10))
    for i, code in enumerate(universe_codes):
        store.market.upsert_series(
            "etf_universe_shares",
            code,
            pd.DataFrame({"date": bdays_10, "shares": 2.0e8 + i * 1.0e7 + u_k * 5.0e5}),
            ["shares"],
            name=code,
            meta={"market": "sh", "index": ""},
        )
        store.market.upsert_series(
            "etf_universe_prices",
            code,
            pd.DataFrame({"date": bdays_10, "close": 2.0 + (i % 8) * 0.3 + u_k * 0.001}),
            ["close"],
            name=code,
            meta={"market": "sh", "index": ""},
        )

    nav_k = np.arange(len(bdays_60))
    for i, code in enumerate(("510300", "563360", "510500", "512100")):
        store.market.upsert_series(
            "etf_nav",
            code,
            pd.DataFrame(
                {
                    "date": bdays_60,
                    "nav": 1.0 + i * 0.1 + nav_k * 0.001,
                    "acc_nav": 1.1 + i * 0.1 + nav_k * 0.001,
                }
            ),
            ["nav", "acc_nav"],
            name=code,
        )

    quote_map: dict[str, tuple[str, str]] = {}
    for ins in raw.get("instruments") or []:
        quote_map[str(ins["code"])] = (
            str(ins.get("market") or "sh"),
            str(ins.get("name") or ""),
        )
    quotes = [
        Quote(
            key=f"{market}{code}",
            code=code,
            market=market,
            name=name,
            price=2.0 + i * 0.1,
            pre_close=2.0 + i * 0.1,
            change_pct=0.0,
            updated_at=f"{today:%Y%m%d}150000",
        )
        for i, (code, (market, name)) in enumerate(sorted(quote_map.items()))
    ]
    if quotes:
        store.portfolio.save_quotes(quotes)

    # 通过生产管线落 analysis / backtest artifact，确保报告/CLI 测试读真实结构。
    from compass.engine.backtest import build_backtest_payload
    from compass.services.update import run_update

    sink = io.StringIO()
    with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
        run_update(store, cfg, fetch=False, log=lambda *a, **k: None)
        backtest_run = build_backtest_payload(store, cfg)
    store.artifacts.put(
        "backtest",
        backtest_run.payload,
        config_version=cfg.version,
        data_as_of=backtest_run.payload["data_as_of"],
        config_hash=backtest_run.payload["config_hash"],
        engine_version=backtest_run.payload["engine_version"],
    )
    return path


@pytest.fixture()
def seeded_store(tmp_path, _seeded_template_db):
    """用合成数据构建的最小完整库，默认集成测试不依赖真实库或其产物。

    覆盖面板与回测、资金面、报告与 CLI 所需数据集，并预置 analysis/backtest
    artifact；日期按运行当天生成，避免数据新鲜度校验把夹具本身判成过期。
    """
    from compass.storage.db import backup
    from compass.storage.repositories import Store

    path = tmp_path / "seeded.db"
    backup(_seeded_template_db, path)
    return Store(path)
