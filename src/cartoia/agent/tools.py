"""Les 4 outils de l'agent CartoIA : sql_query, rag_search, geo_distance, salary_stats.

Signatures stables (SPEC §6). Tout agrégat exclut is_twin_dup=1.
TOOLS_SPEC expose les définitions JSON Schema pour le tool use du LLM.
"""
from __future__ import annotations

import logging
import math
import re
import unicodedata

from cartoia.config import REF_POINT
from cartoia.db import get_conn

logger = logging.getLogger(__name__)

EARTH_RADIUS_KM = 6371.0
DEFAULT_LIMIT = 200

# Mots-clés SQL interdits (écriture/DDL/méta). NB : REPLACE() est une fonction
# SQL légitime en SELECT, donc volontairement absente de la liste.
_FORBIDDEN_RE = re.compile(
    r"\b(pragma|attach|detach|insert|update|delete|drop|alter|create|vacuum|reindex)\b",
    re.IGNORECASE,
)
_SELECT_RE = re.compile(r"^\s*select\b", re.IGNORECASE)
_LIMIT_RE = re.compile(r"\blimit\s+\d+", re.IGNORECASE)


# ---------------------------------------------------------------------------
# sql_query
# ---------------------------------------------------------------------------
def _sanitize_sql(sql: str) -> str:
    """Garde-fous : SELECT seul, un seul statement, mots-clés interdits, LIMIT forcé.

    Lève ValueError si la requête est refusée ; sinon retourne le SQL réécrit.
    """
    s = sql.strip()
    if s.endswith(";"):
        s = s[:-1].rstrip()
    if ";" in s:
        raise ValueError("Un seul statement SQL autorisé (point-virgule interdit).")
    if not _SELECT_RE.match(s):
        raise ValueError("Seules les requêtes SELECT sont autorisées.")
    m = _FORBIDDEN_RE.search(s)
    if m:
        raise ValueError(f"Mot-clé SQL interdit : {m.group(1).upper()}.")
    if not _LIMIT_RE.search(s):
        s += f" LIMIT {DEFAULT_LIMIT}"
    return s


def sql_query(sql: str) -> list[dict]:
    """Exécute une requête SELECT (lecture seule) sur data/cartoia.db.

    Garde-fous : SELECT uniquement, un seul statement, PRAGMA/ATTACH/INSERT/
    UPDATE/DELETE/DROP interdits, LIMIT 200 forcé si absent.
    """
    safe_sql = _sanitize_sql(sql)
    conn = get_conn()
    try:
        conn.execute("PRAGMA query_only = ON")  # défense en profondeur (interne)
        rows = conn.execute(safe_sql).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# rag_search
# ---------------------------------------------------------------------------
def rag_search(query: str, k: int = 8) -> list[dict]:
    """Recherche hybride dans le texte des offres (délègue à cartoia.rag.search).

    Import paresseux : le module ou l'index peuvent ne pas exister encore.
    Lève RuntimeError avec un message clair en cas d'indisponibilité.
    """
    try:
        from cartoia.rag.search import search  # import paresseux (module parallèle)
    except ImportError as exc:
        raise RuntimeError(f"Recherche RAG indisponible (module absent : {exc}).") from exc
    try:
        return search(query, k=k)
    except FileNotFoundError as exc:
        raise RuntimeError(
            "Index RAG non construit : lancer 'python -m cartoia.rag.index' d'abord."
        ) from exc


# ---------------------------------------------------------------------------
# geo_distance
# ---------------------------------------------------------------------------
def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Distance haversine en km entre deux points (lat, lon) en degrés."""
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlon / 2) ** 2
    return 2 * EARTH_RADIUS_KM * math.asin(math.sqrt(a))


def _norm_city(name: str) -> str:
    """minuscule + accents retirés, pour comparer des noms de communes."""
    nfd = unicodedata.normalize("NFD", name.strip().lower())
    return "".join(c for c in nfd if not unicodedata.combining(c))


def geo_distance(city: str) -> dict:
    """Distance en km entre une commune (table communes) et le point de référence
    (config.REF_POINT, Paris par défaut).

    Ville non géocodée (absente ou lat/lon NULL) -> coordonnées et distance None
    + champ 'error' explicite (anti-hallucination : on n'invente pas de position).
    """
    conn = get_conn()
    try:
        row = conn.execute(
            "SELECT city_canon, lat, lon FROM communes WHERE city_canon = ?", (city.strip(),)
        ).fetchone()
        if row is None:  # repli : comparaison insensible casse/accents
            target = _norm_city(city)
            for r in conn.execute("SELECT city_canon, lat, lon FROM communes"):
                if _norm_city(r["city_canon"]) == target:
                    row = r
                    break
    finally:
        conn.close()

    if row is None or row["lat"] is None or row["lon"] is None:
        return {
            "city": city,
            "lat": None,
            "lon": None,
            "km_from_ref": None,
            "error": "ville non géocodée (absente de la table communes ou sans coordonnées)",
        }
    km = haversine_km(row["lat"], row["lon"], REF_POINT[0], REF_POINT[1])
    return {
        "city": row["city_canon"],
        "lat": row["lat"],
        "lon": row["lon"],
        "km_from_ref": round(km, 1),
    }


# ---------------------------------------------------------------------------
# salary_stats
# ---------------------------------------------------------------------------
def salary_stats(
    family: str | None = None,
    contract: str | None = None,
    city: str | None = None,
) -> dict:
    """Stats de salaire annuel (sal_mid_annual) avec filtres optionnels.

    Exclut is_twin_dup=1 et les salaires rejetés/absents (sal_parse_method
    hors {'wttj_struct','indeed_regex'}). Retourne aussi n_total (offres
    correspondant aux filtres) et coverage_pct, car toute stat salaire doit
    être affichée avec sa couverture (SPEC §6).
    """
    import numpy as np  # numpy est dans requirements.txt ; import local = démarrage léger

    where = ["is_twin_dup = 0"]
    params: list[str] = []
    if family:
        where.append("family = ? COLLATE NOCASE")
        params.append(family.strip())
    if contract:
        where.append("contract = ? COLLATE NOCASE")
        params.append(contract.strip())
    if city:
        where.append("city_canon = ? COLLATE NOCASE")
        params.append(city.strip())
    base = " AND ".join(where)

    conn = get_conn()
    try:
        n_total = conn.execute(f"SELECT COUNT(*) FROM offers WHERE {base}", params).fetchone()[0]
        values = [
            r[0]
            for r in conn.execute(
                f"SELECT sal_mid_annual FROM offers WHERE {base} "
                "AND sal_mid_annual IS NOT NULL "
                "AND sal_parse_method IN ('wttj_struct','indeed_regex')",
                params,
            )
        ]
    finally:
        conn.close()

    if not values:
        return {
            "n": 0, "p25": None, "p50": None, "p75": None, "min": None, "max": None,
            "n_total": n_total, "coverage_pct": 0.0,
        }
    p25, p50, p75 = (float(p) for p in np.percentile(values, [25, 50, 75]))
    return {
        "n": len(values),
        "p25": round(p25),
        "p50": round(p50),
        "p75": round(p75),
        "min": round(min(values)),
        "max": round(max(values)),
        "n_total": n_total,
        "coverage_pct": round(100 * len(values) / n_total, 1) if n_total else 0.0,
    }


# ---------------------------------------------------------------------------
# Définitions JSON Schema pour le LLM (format neutre = natif Anthropic)
# ---------------------------------------------------------------------------
FAMILIES = ["DS_ML", "IA_GEN", "DATA_ENG", "BI", "DATA_PRODUCT", "AUTRE"]
CONTRACTS = ["CDI", "CDD", "Stage", "Alternance", "Freelance", "VIE", "Interim"]

TOOLS_SPEC: list[dict] = [
    {
        "name": "sql_query",
        "description": (
            "Exécute une requête SQL SELECT (lecture seule) sur la base SQLite des offres "
            "d'emploi data/IA en Île-de-France. Tables : "
            "offers(id, source['wttj'|'indeed'], url, title, company, contract, remote, city, "
            "city_canon, date_posted, date_precision, profession_fr, family, sal_raw, "
            "sal_min_annual, sal_max_annual, sal_mid_annual, sal_parse_method, snippet, "
            "kw, ats, twin_url, is_twin_dup), "
            "skills(offer_id, skill, method, evidence), "
            "communes(city_canon, insee, dept, lat, lon, geocode_score), "
            "meta(key, value). "
            "TOUJOURS exclure is_twin_dup=1 des agrégats (doublons cross-site). "
            "Un seul SELECT, sans point-virgule ; LIMIT 200 forcé si absent."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "sql": {"type": "string", "description": "Requête SELECT (un seul statement)"}
            },
            "required": ["sql"],
        },
    },
    {
        "name": "rag_search",
        "description": (
            "Recherche hybride (BM25 + dense) en texte libre dans les offres. "
            "Retourne offer_id, title, company, city, url, score, snippet. "
            "À utiliser pour 'cherche/trouve des offres de ...'."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Requête en français"},
                "k": {"type": "integer", "description": "Nombre de résultats (défaut 8)"},
            },
            "required": ["query"],
        },
    },
    {
        "name": "geo_distance",
        "description": (
            "Distance en km (haversine) entre une commune d'Île-de-France géocodée "
            "et le point de référence configurable (défaut : centre de Paris)."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "Nom de la commune (ex: 'Paris')"}
            },
            "required": ["city"],
        },
    },
    {
        "name": "salary_stats",
        "description": (
            "Statistiques de salaire annuel (n, p25, p50, p75, min, max, n_total, "
            "coverage_pct) sur les offres, hors doublons et salaires rejetés. "
            "Filtres optionnels : family, contract, city. TOUJOURS citer la couverture "
            "(n offres avec salaire / n_total) avec les chiffres."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "family": {"type": "string", "enum": FAMILIES, "description": "Famille de métiers"},
                "contract": {"type": "string", "enum": CONTRACTS, "description": "Type de contrat"},
                "city": {"type": "string", "description": "Ville (city_canon, ex: 'Paris')"},
            },
            "required": [],
        },
    },
]

# Dispatch nom -> fonction (utilisé par react.py et router.py).
TOOL_FUNCS = {
    "sql_query": sql_query,
    "rag_search": rag_search,
    "geo_distance": geo_distance,
    "salary_stats": salary_stats,
}
