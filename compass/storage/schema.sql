PRAGMA journal_mode=WAL;
PRAGMA synchronous=NORMAL;
PRAGMA foreign_keys=ON;

CREATE TABLE IF NOT EXISTS meta (
  key TEXT PRIMARY KEY,
  value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS datasets (
  key TEXT PRIMARY KEY,
  title TEXT NOT NULL,
  kind TEXT NOT NULL CHECK (kind IN ('input','derived','output')),
  provider TEXT NOT NULL DEFAULT '',
  source TEXT NOT NULL DEFAULT '',
  endpoint TEXT NOT NULL DEFAULT '',
  frequency TEXT NOT NULL DEFAULT '',
  notes TEXT NOT NULL DEFAULT '',
  updated_at TEXT
);

CREATE TABLE IF NOT EXISTS series_meta (
  dataset TEXT NOT NULL REFERENCES datasets(key) ON DELETE CASCADE,
  ref TEXT NOT NULL DEFAULT '',
  field TEXT NOT NULL,
  name TEXT NOT NULL DEFAULT '',
  unit TEXT NOT NULL DEFAULT '',
  attrs TEXT NOT NULL DEFAULT '{}',
  first_date TEXT,
  last_date TEXT,
  row_count INTEGER NOT NULL DEFAULT 0,
  updated_at TEXT,
  PRIMARY KEY (dataset, ref, field)
);

-- release_date 是「最早可用日」：低频数据（GDP 等）的发布日与所属期不同，
-- 研究层必须按 release_date 对齐而不是按 date 回填，否则会引入前视偏差。
-- NULL 表示「收盘即得」，语义等同于 date。
CREATE TABLE IF NOT EXISTS observations (
  dataset TEXT NOT NULL,
  ref TEXT NOT NULL DEFAULT '',
  date TEXT NOT NULL,
  field TEXT NOT NULL,
  value REAL,
  release_date TEXT,
  PRIMARY KEY (dataset, ref, date, field)
) WITHOUT ROWID;

CREATE INDEX IF NOT EXISTS ix_obs_dataset_date ON observations(dataset, date);

CREATE TABLE IF NOT EXISTS artifacts (
  name TEXT PRIMARY KEY,
  schema_version INTEGER NOT NULL,
  config_version TEXT NOT NULL,
  data_as_of TEXT,
  generated_at TEXT NOT NULL,
  payload TEXT NOT NULL,
  config_hash TEXT NOT NULL DEFAULT '',
  engine_version TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS transactions (
  id TEXT PRIMARY KEY,
  date TEXT NOT NULL,
  side TEXT NOT NULL CHECK (side IN ('buy','sell')),
  code TEXT NOT NULL,
  market TEXT NOT NULL CHECK (market IN ('sh','sz','bj')),
  name TEXT NOT NULL DEFAULT '',
  bucket TEXT NOT NULL DEFAULT '',
  shares REAL NOT NULL CHECK (shares > 0),
  price REAL NOT NULL CHECK (price >= 0),
  fee REAL NOT NULL DEFAULT 0 CHECK (fee >= 0),
  note TEXT NOT NULL DEFAULT '',
  created_at TEXT NOT NULL,
  seq INTEGER
);

CREATE INDEX IF NOT EXISTS ix_tx_date ON transactions(date);
CREATE UNIQUE INDEX IF NOT EXISTS ix_transactions_seq ON transactions(seq);

CREATE TABLE IF NOT EXISTS account (
  id INTEGER PRIMARY KEY CHECK (id = 1),
  cash REAL NOT NULL DEFAULT 0 CHECK (cash >= 0),
  updated_at TEXT
);

INSERT OR IGNORE INTO account (id, cash) VALUES (1, 0);

CREATE TABLE IF NOT EXISTS quotes (
  key TEXT PRIMARY KEY,
  code TEXT NOT NULL,
  market TEXT NOT NULL,
  name TEXT NOT NULL DEFAULT '',
  price REAL,
  pre_close REAL,
  change_pct REAL,
  pe_ttm REAL,
  pb REAL,
  updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS nt_holders (
  code TEXT NOT NULL,
  period TEXT NOT NULL,
  holder TEXT NOT NULL,
  shares REAL NOT NULL,
  pct REAL,
  grp TEXT NOT NULL DEFAULT '',
  PRIMARY KEY (code, period, holder)
);

CREATE TABLE IF NOT EXISTS etf_catalog (
  code TEXT PRIMARY KEY,
  name TEXT NOT NULL DEFAULT '',
  market TEXT NOT NULL DEFAULT '',
  tracking TEXT NOT NULL DEFAULT '',
  updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS ix_etf_catalog_tracking ON etf_catalog(tracking);

CREATE TABLE IF NOT EXISTS fund_catalog (
  code TEXT PRIMARY KEY,
  name TEXT NOT NULL DEFAULT '',
  type TEXT NOT NULL DEFAULT '',
  base TEXT NOT NULL DEFAULT '',
  updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS ix_fund_catalog_base ON fund_catalog(base);

CREATE TABLE IF NOT EXISTS stock_industry (
  stock TEXT PRIMARY KEY,
  name TEXT NOT NULL DEFAULT '',
  industry TEXT NOT NULL DEFAULT '',
  industry_name TEXT NOT NULL DEFAULT '',
  updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS ix_stock_industry_industry ON stock_industry(industry);

CREATE TABLE IF NOT EXISTS fetch_log (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  dataset TEXT NOT NULL,
  ref TEXT NOT NULL DEFAULT '',
  status TEXT NOT NULL CHECK (status IN ('ok','cached','failed','skipped')),
  message TEXT NOT NULL DEFAULT '',
  at TEXT NOT NULL,
  run_id TEXT NOT NULL DEFAULT ''
);

CREATE INDEX IF NOT EXISTS ix_fetch_dataset_at ON fetch_log(dataset, at DESC);
CREATE INDEX IF NOT EXISTS ix_observations_dataset_ref_date ON observations(dataset, ref, date);

CREATE TABLE IF NOT EXISTS schema_migrations (
  version INTEGER PRIMARY KEY,
  name TEXT NOT NULL,
  applied_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS artifact_runs (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  name TEXT NOT NULL,
  schema_version INTEGER NOT NULL,
  config_version TEXT NOT NULL,
  config_hash TEXT NOT NULL DEFAULT '',
  engine_version TEXT NOT NULL DEFAULT '',
  data_as_of TEXT,
  generated_at TEXT NOT NULL,
  payload TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS ix_artifact_runs_name_id ON artifact_runs(name, id DESC);
