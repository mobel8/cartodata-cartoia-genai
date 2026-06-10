"""Configuration centrale CartoIA — chemins, sources, backends LLM.

Source de vérité unique : aucun autre module ne doit contenir de chemin en dur.
"""
from __future__ import annotations

import os
from pathlib import Path

# --- Racines -----------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
REFERENCE_DIR = DATA_DIR / "reference"
GOLDEN_DIR = DATA_DIR / "golden"
INDEX_DIR = DATA_DIR / "index"
DB_PATH = DATA_DIR / "cartoia.db"

# --- Sources scrapées (LECTURE SEULE) ---------------------------------------
# Le chemin du dossier de données n'est PAS versionné :
# 1) variable d'environnement CARTOIA_SOURCES_DIR ;
# 2) sinon fichier local data/sources_dir.txt (gitignoré, une ligne = le chemin) ;
# 3) sinon data/raw/ (y déposer les JSON avec la même arborescence).
def _sources_dir() -> Path:
    env = os.environ.get("CARTOIA_SOURCES_DIR")
    if env:
        return Path(env)
    local = DATA_DIR / "sources_dir.txt"
    if local.exists():
        return Path(local.read_text(encoding="utf-8").strip())
    return DATA_DIR / "raw"

SOURCES_DIR = _sources_dir()
WTTJ_JSON = SOURCES_DIR / "Welcome-to-the-Jungle/data/catinfo2.json"
INDEED_JSON = SOURCES_DIR / "Indeed/data/indeed-catinfo.json"
CROSS_SITE_JSON = SOURCES_DIR / "_cross-site/cross-site.json"
CATALOGUE_RAW_GLOB = str(SOURCES_DIR / "Welcome-to-the-Jungle/data/catalogue-raw*.json")

# --- LLM ----------------------------------------------------------------------
# Backend auto : anthropic si clé présente, sinon ollama si joignable, sinon none.
LLM_BACKEND = os.environ.get("CARTOIA_LLM", "auto")  # auto|anthropic|ollama|none
ANTHROPIC_MODEL = os.environ.get("CARTOIA_MODEL", "claude-haiku-4-5-20251001")
OLLAMA_URL = os.environ.get("CARTOIA_OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.environ.get("CARTOIA_OLLAMA_MODEL", "hermes3:3b")

# --- Géo ----------------------------------------------------------------------
BAN_URL = "https://api-adresse.data.gouv.fr/search/"
# Point de référence des distances (page « Où je me situe », outil geo_distance).
# Configurable, non personnel : défaut = centre de Paris.
REF_CITY = os.environ.get("CARTOIA_REF_CITY", "Paris")
REF_POINT = (float(os.environ.get("CARTOIA_REF_LAT", "48.8566")),
             float(os.environ.get("CARTOIA_REF_LON", "2.3522")))

# --- Annualisation salaire (hypothèses documentées, cf. SPEC §5.2) -------------
ANNUALIZE = {"yearly": 1, "monthly": 12, "daily": 218, "hourly": 1820, "weekly": 52}
SAL_ANNUAL_MIN, SAL_ANNUAL_MAX = 3_000, 400_000  # bornes de rejet aberrants

for _d in (DATA_DIR, REFERENCE_DIR, GOLDEN_DIR, INDEX_DIR):
    _d.mkdir(parents=True, exist_ok=True)
