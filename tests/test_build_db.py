"""Tests de cohérence sur data/cartoia.db (SPEC §7).

Comptages EXACTS figés au premier build (2026-06-10), tolérance 0 : si la source
change, le test échoue et on met à jour consciemment. Skip complet si les sources
scrapées ou la DB sont absentes (CI GitHub).
"""
import json
from datetime import date

import pytest

from cartoia.config import CROSS_SITE_JSON, DB_PATH, INDEED_JSON, WTTJ_JSON

_SOURCES_OK = all(p.exists() for p in (WTTJ_JSON, INDEED_JSON, CROSS_SITE_JSON))
pytestmark = pytest.mark.skipif(
    not _SOURCES_OK or not DB_PATH.exists(),
    reason="sources scrapées ou data/cartoia.db absentes (CI)",
)


@pytest.fixture(scope="module")
def conn():
    from cartoia.db import get_conn

    c = get_conn()
    yield c
    c.close()


def one(conn, sql: str) -> int:
    return conn.execute(sql).fetchone()[0]


def counts(conn, sql: str) -> dict:
    return {r[0]: r[1] for r in conn.execute(sql)}


# --- Totaux (SPEC §7) -------------------------------------------------------------

def test_totaux(conn):
    assert one(conn, "SELECT COUNT(*) FROM offers") == 7923
    by_source = counts(conn, "SELECT source, COUNT(*) FROM offers GROUP BY source")
    assert by_source == {"wttj": 2171, "indeed": 5752}


def test_contrats_wttj(conn):
    got = counts(
        conn,
        "SELECT contract, COUNT(*) FROM offers WHERE source='wttj' "
        "AND contract IS NOT NULL GROUP BY contract",
    )
    assert got == {"CDI": 1417, "Stage": 336, "Alternance": 326, "CDD": 61,
                   "Freelance": 21, "VIE": 3}


def test_paris_city_canon(conn):
    assert one(
        conn, "SELECT COUNT(*) FROM offers WHERE source='wttj' AND city_canon='Paris'"
    ) == 1216


def test_ats(conn):
    got = counts(
        conn,
        "SELECT ats, COUNT(*) FROM offers WHERE source='wttj' AND ats IS NOT NULL GROUP BY ats",
    )
    assert got == {"external": 1457, "wkit": 490, "kombo": 217}
    # Les 7 offres 404 n'ont pas d'ats → NULL.
    assert one(conn, "SELECT COUNT(*) FROM offers WHERE source='wttj' AND ats IS NULL") == 7


def test_profession_fr_distinctes(conn):
    assert one(
        conn, "SELECT COUNT(DISTINCT profession_fr) FROM offers WHERE profession_fr IS NOT NULL"
    ) == 18


def test_status_200(conn):
    assert one(conn, "SELECT COUNT(*) FROM offers WHERE source='wttj' AND status=200") == 2164


def test_indeed_snippet(conn):
    assert one(
        conn, "SELECT COUNT(*) FROM offers WHERE source='indeed' AND snippet IS NOT NULL"
    ) == 4561


# --- Salaires ----------------------------------------------------------------------

def test_salaires_comptages(conn):
    assert one(
        conn, "SELECT COUNT(*) FROM offers WHERE source='indeed' AND sal_raw IS NOT NULL"
    ) == 1686
    indeed = counts(
        conn,
        "SELECT sal_parse_method, COUNT(*) FROM offers WHERE source='indeed' "
        "AND sal_parse_method IS NOT NULL GROUP BY sal_parse_method",
    )
    assert indeed == {"indeed_regex": 1635, "rejected": 51}
    wttj = counts(
        conn,
        "SELECT sal_parse_method, COUNT(*) FROM offers WHERE source='wttj' "
        "AND sal_parse_method IS NOT NULL GROUP BY sal_parse_method",
    )
    assert wttj == {"wttj_struct": 344, "rejected": 5}


def test_salaires_coherence(conn):
    # method NULL → aucune valeur annualisée.
    assert one(
        conn,
        "SELECT COUNT(*) FROM offers WHERE sal_parse_method IS NULL AND ("
        "sal_min_annual IS NOT NULL OR sal_max_annual IS NOT NULL OR sal_mid_annual IS NOT NULL)",
    ) == 0
    # method 'rejected' → valeurs NULL (jamais de valeur aberrante stockée).
    assert one(
        conn,
        "SELECT COUNT(*) FROM offers WHERE sal_parse_method='rejected' AND ("
        "sal_min_annual IS NOT NULL OR sal_max_annual IS NOT NULL OR sal_mid_annual IS NOT NULL)",
    ) == 0
    # method parsée → mid toujours présent et dans les bornes.
    assert one(
        conn,
        "SELECT COUNT(*) FROM offers WHERE sal_parse_method IN ('wttj_struct','indeed_regex') "
        "AND (sal_mid_annual IS NULL OR sal_mid_annual < 3000 OR sal_mid_annual > 400000)",
    ) == 0


# --- Dates ---------------------------------------------------------------------------

def test_dates_precision(conn):
    got = counts(
        conn,
        "SELECT COALESCE(date_precision,'NULL'), COUNT(*) FROM offers GROUP BY date_precision",
    )
    assert got == {"exact": 2164, "approx": 2117, "floor30": 3635, "NULL": 7}
    # exact réservé au WTTJ, approx/floor30 réservés à Indeed.
    assert one(
        conn, "SELECT COUNT(*) FROM offers WHERE source='indeed' AND date_precision='exact'"
    ) == 0
    assert one(
        conn,
        "SELECT COUNT(*) FROM offers WHERE source='wttj' "
        "AND date_precision IN ('approx','floor30')",
    ) == 0


# --- Twins (§5.6) ----------------------------------------------------------------------

def test_twins(conn):
    # Aucune offre WTTJ marquée doublon : la WTTJ est la golden record.
    assert one(conn, "SELECT COUNT(*) FROM offers WHERE source='wttj' AND is_twin_dup=1") == 0
    assert one(conn, "SELECT COUNT(*) FROM offers WHERE is_twin_dup=1") == 273
    assert one(
        conn, "SELECT COUNT(*) FROM offers WHERE source='wttj' AND twin_url IS NOT NULL"
    ) == 257
    # Réciprocité : chaque WTTJ avec twin_url pointe vers une offre Indeed marquée
    # doublon qui pointe en retour vers elle.
    assert one(
        conn,
        "SELECT COUNT(*) FROM offers w JOIN offers i ON i.url = w.twin_url "
        "AND i.source='indeed' WHERE w.source='wttj' AND w.twin_url IS NOT NULL "
        "AND i.is_twin_dup=1 AND i.twin_url = w.url",
    ) == 257


# --- Familles et meta ---------------------------------------------------------------

def test_familles(conn):
    got = counts(conn, "SELECT family, COUNT(*) FROM offers GROUP BY family")
    assert set(got) <= {"IA_GEN", "DS_ML", "DATA_ENG", "BI", "DATA_PRODUCT", "AUTRE"}
    assert sum(got.values()) == 7923
    assert one(conn, "SELECT COUNT(*) FROM offers WHERE family IS NULL") == 0


def test_meta(conn):
    scan = conn.execute("SELECT value FROM meta WHERE key='scan_date_indeed'").fetchone()
    assert scan is not None
    assert scan[0] == date.fromtimestamp(INDEED_JSON.stat().st_mtime).isoformat()
    raw = conn.execute("SELECT value FROM meta WHERE key='build_counts'").fetchone()
    assert raw is not None
    build_counts = json.loads(raw[0])
    assert build_counts["total"] == 7923
    assert build_counts["by_source"] == {"wttj": 2171, "indeed": 5752}
    assert "salary_by_period" in build_counts
