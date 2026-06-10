"""Connexion SQLite + DDL — source de vérité du schéma (cf. SPEC §4)."""
from __future__ import annotations

import sqlite3
from pathlib import Path

from cartoia.config import DB_PATH

DDL = """
CREATE TABLE IF NOT EXISTS offers (
  id INTEGER PRIMARY KEY,
  source TEXT NOT NULL CHECK(source IN ('wttj','indeed')),
  source_id TEXT NOT NULL,
  url TEXT NOT NULL,
  apply_url TEXT,
  title TEXT NOT NULL,
  company TEXT,
  contract TEXT,
  contract_raw TEXT,
  remote TEXT,
  city TEXT,
  city_canon TEXT,
  date_posted TEXT,
  date_precision TEXT,
  exp_level TEXT,
  edu_level TEXT,
  profession_fr TEXT,
  family TEXT,
  sal_raw TEXT,
  sal_min_annual REAL,
  sal_max_annual REAL,
  sal_mid_annual REAL,
  sal_parse_method TEXT,
  snippet TEXT,
  raw_text TEXT,
  kw TEXT,
  ats TEXT,
  status INTEGER,
  sponsored INTEGER,
  twin_url TEXT,
  is_twin_dup INTEGER NOT NULL DEFAULT 0,
  UNIQUE(source, source_id)
);
CREATE INDEX IF NOT EXISTS idx_offers_family ON offers(family);
CREATE INDEX IF NOT EXISTS idx_offers_city ON offers(city_canon);
CREATE INDEX IF NOT EXISTS idx_offers_sal ON offers(sal_mid_annual);

CREATE TABLE IF NOT EXISTS skills (
  offer_id INTEGER NOT NULL REFERENCES offers(id),
  skill TEXT NOT NULL,
  method TEXT NOT NULL,
  evidence TEXT,
  UNIQUE(offer_id, skill, method)
);
CREATE INDEX IF NOT EXISTS idx_skills_skill ON skills(skill);

CREATE TABLE IF NOT EXISTS communes (
  city_canon TEXT PRIMARY KEY,
  insee TEXT,
  dept TEXT,
  lat REAL,
  lon REAL,
  geocode_score REAL
);

CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
"""


def get_conn(db_path: Path | str = DB_PATH) -> sqlite3.Connection:
    """Connexion SQLite avec Row factory (résultats accessibles par nom de colonne)."""
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db(db_path: Path | str = DB_PATH) -> sqlite3.Connection:
    """Crée le schéma si absent et retourne la connexion."""
    conn = get_conn(db_path)
    conn.executescript(DDL)
    conn.commit()
    return conn
