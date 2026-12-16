"""SQLite connection helpers and schema (stdlib sqlite3, no ORM)."""
from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path

from app.config import settings

SCHEMA = """
CREATE TABLE IF NOT EXISTS rescuers (
  id TEXT PRIMARY KEY,
  display_name TEXT NOT NULL,
  email TEXT NOT NULL UNIQUE,
  password_hash TEXT NOT NULL,
  role TEXT NOT NULL CHECK (role IN ('rescuer','admin')),
  verified INTEGER NOT NULL DEFAULT 1,
  org_type TEXT,
  blurb TEXT,
  avatar_seed TEXT,
  state_name TEXT,
  is_demo INTEGER NOT NULL DEFAULT 1,
  created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS pets (
  id TEXT PRIMARY KEY,
  source TEXT NOT NULL DEFAULT 'test',
  name TEXT,
  species TEXT NOT NULL,
  age_months INTEGER NOT NULL,
  state_code INTEGER,
  state_name TEXT,
  fee INTEGER NOT NULL DEFAULT 0,
  quantity INTEGER NOT NULL DEFAULT 1,
  photo_amt INTEGER NOT NULL DEFAULT 0,
  video_amt INTEGER NOT NULL DEFAULT 0,
  description TEXT NOT NULL DEFAULT '',
  breed_label TEXT,
  rescuer_id TEXT NOT NULL REFERENCES rescuers(id),
  rescuer_listings INTEGER NOT NULL DEFAULT 1,
  rank_test INTEGER,
  thumb_path TEXT,
  hero_path TEXT,
  has_photo INTEGER NOT NULL DEFAULT 0,
  risk REAL NOT NULL,
  risk_pct REAL NOT NULL,
  band TEXT NOT NULL,
  reasons_json TEXT NOT NULL,
  grouped_json TEXT NOT NULL,
  listing_json TEXT NOT NULL,
  availability TEXT NOT NULL DEFAULT 'available' CHECK (availability IN ('available','reserved','medical_hold')),
  created_at TEXT NOT NULL,
  rescored_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_pets_rescuer ON pets(rescuer_id);
CREATE INDEX IF NOT EXISTS idx_pets_risk ON pets(risk DESC);
CREATE INDEX IF NOT EXISTS idx_pets_availability ON pets(availability);

CREATE TABLE IF NOT EXISTS pledges (
  reference TEXT PRIMARY KEY,
  pet_id TEXT NOT NULL REFERENCES pets(id),
  donor_name TEXT NOT NULL,
  donor_email TEXT NOT NULL,
  amount_cents INTEGER NOT NULL CHECK (amount_cents > 0),
  cadence TEXT NOT NULL CHECK (cadence IN ('one_time','monthly')),
  status TEXT NOT NULL CHECK (status IN ('paid','allocated','released','refunded','failed')),
  brand_match TEXT,
  donor_message TEXT,
  last4 TEXT,
  ip_hash TEXT,
  idempotency_key TEXT NOT NULL UNIQUE,
  is_example INTEGER NOT NULL DEFAULT 0,
  created_at TEXT NOT NULL,
  released_at TEXT,
  closed_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_pledges_pet ON pledges(pet_id);
CREATE INDEX IF NOT EXISTS idx_pledges_status ON pledges(status);
CREATE INDEX IF NOT EXISTS idx_pledges_created ON pledges(created_at);
CREATE INDEX IF NOT EXISTS idx_pledges_email ON pledges(donor_email);

CREATE TABLE IF NOT EXISTS pet_updates (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  pet_id TEXT NOT NULL REFERENCES pets(id),
  rescuer_id TEXT NOT NULL REFERENCES rescuers(id),
  note TEXT NOT NULL,
  is_example INTEGER NOT NULL DEFAULT 0,
  created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_updates_pet ON pet_updates(pet_id);

CREATE TABLE IF NOT EXISTS sponsor_matches (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  brand_id TEXT NOT NULL,
  amount_cents INTEGER NOT NULL CHECK (amount_cents > 0),
  pet_id TEXT,
  pledge_ref TEXT,
  is_example INTEGER NOT NULL DEFAULT 0,
  created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_matches_brand ON sponsor_matches(brand_id);

CREATE TABLE IF NOT EXISTS flags (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  kind TEXT NOT NULL,
  entity_ref TEXT NOT NULL,
  detail TEXT NOT NULL,
  status TEXT NOT NULL DEFAULT 'open' CHECK (status IN ('open','dismissed','resolved')),
  resolution TEXT,
  created_at TEXT NOT NULL,
  resolved_at TEXT,
  resolved_by TEXT
);
CREATE INDEX IF NOT EXISTS idx_flags_status ON flags(status);

CREATE TABLE IF NOT EXISTS audit_log (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  actor TEXT NOT NULL,
  action TEXT NOT NULL,
  entity TEXT NOT NULL,
  entity_id TEXT,
  detail_json TEXT,
  created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_audit_created ON audit_log(created_at);

CREATE TABLE IF NOT EXISTS rate_events (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  bucket_key TEXT NOT NULL,
  action TEXT NOT NULL,
  created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_rate_lookup ON rate_events(bucket_key, action, created_at);
"""


def db_path() -> Path:
    return settings.db_path


def connect() -> sqlite3.Connection:
    Path(settings.data_dir).mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(settings.db_path), timeout=20, isolation_level=None)
    conn.row_factory = sqlite3.Row
    conn.execute('PRAGMA foreign_keys = ON')
    conn.execute('PRAGMA busy_timeout = 15000')
    return conn


@contextmanager
def get_conn():
    conn = connect()
    try:
        yield conn
    finally:
        conn.close()


@contextmanager
def write_tx():
    """Serialised write transaction (BEGIN IMMEDIATE) with rollback on error."""
    conn = connect()
    try:
        conn.execute('BEGIN IMMEDIATE')
        yield conn
        conn.execute('COMMIT')
    except Exception:
        conn.execute('ROLLBACK')
        raise
    finally:
        conn.close()


def init_db() -> None:
    Path(settings.data_dir).mkdir(parents=True, exist_ok=True)
    conn = connect()
    try:
        conn.execute('PRAGMA journal_mode = WAL')
        conn.executescript(SCHEMA)
        conn.commit()
    finally:
        conn.close()


def reset_db_files() -> None:
    for suffix in ('', '-wal', '-shm'):
        p = Path(str(settings.db_path) + suffix)
        if p.exists():
            p.unlink()
