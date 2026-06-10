"""Tests du matching profil <-> offres (cartoia.matching.match).

Les tests purs (Jaccard, tokens) tournent partout ; ceux qui lisent la DB
sont skippés si data/cartoia.db est absente (CI sans données sources).
"""
from __future__ import annotations

import pytest

from cartoia.config import DB_PATH
from cartoia.matching.match import (
    EXAMPLE_PROFILE,
    _detect_skills,
    _tokens_fallback,
    jaccard,
    match_profile,
)

needs_db = pytest.mark.skipif(
    not DB_PATH.exists(), reason="data/cartoia.db absente (CI sans données)"
)


# --- Jaccard pur (valeurs en dur) ---------------------------------------------

def test_jaccard_vides() -> None:
    assert jaccard(set(), set()) == 0.0


def test_jaccard_identiques() -> None:
    assert jaccard({"python", "sql"}, {"python", "sql"}) == 1.0


def test_jaccard_disjoints() -> None:
    assert jaccard({"python"}, {"java"}) == 0.0


def test_jaccard_partiel() -> None:
    # |{b}| / |{a, b, c}| = 1/3
    assert jaccard({"a", "b"}, {"b", "c"}) == pytest.approx(1 / 3)


def test_jaccard_un_cote_vide() -> None:
    assert jaccard({"python"}, set()) == 0.0


def test_jaccard_symetrique() -> None:
    a, b = {"python", "sql", "spark"}, {"sql", "airflow"}
    assert jaccard(a, b) == jaccard(b, a)


# --- Dégradation en tokens ------------------------------------------------------

def test_tokens_fallback_basique() -> None:
    assert _tokens_fallback("Python, SQL !") == ["python", "sql"]


def test_tokens_fallback_caracteres_speciaux() -> None:
    tokens = _tokens_fallback("C++ et c# et scikit-learn")
    assert "c++" in tokens and "c#" in tokens and "scikit-learn" in tokens


def test_tokens_fallback_vide() -> None:
    assert _tokens_fallback("") == []


# --- Détection de skills du profil (lexique partagé, sans DB) -------------------

def test_detect_skills_profil_exemple() -> None:
    skills, method = _detect_skills(EXAMPLE_PROFILE)
    if method != "lexicon":
        pytest.skip("lexique skills_lexicon indisponible (dégradation tokens)")
    assert {"Python", "SQL", "Power BI", "Pandas", "scikit-learn", "Streamlit"} <= set(skills)


# --- Structure de retour (DB réelle) ---------------------------------------------

@needs_db
def test_match_profile_structure() -> None:
    res = match_profile(EXAMPLE_PROFILE, k=5)
    assert {"skills_detected", "matches", "salary_position"} <= set(res)
    assert isinstance(res["matches"], list) and len(res["matches"]) <= 5
    for m in res["matches"]:
        assert {
            "offer_id", "title", "company", "city", "url",
            "score", "skills_common", "skills_missing",
        } <= set(m)
        # une skill ne peut pas être à la fois commune et manquante
        assert not set(m["skills_common"]) & set(m["skills_missing"])
        # les skills communes appartiennent au profil détecté
        detected_lower = {s.lower() for s in res["skills_detected"]}
        assert {s.lower() for s in m["skills_common"]} <= detected_lower


@needs_db
def test_match_profile_scores_tries() -> None:
    res = match_profile(EXAMPLE_PROFILE, k=10)
    scores = [m["score"] for m in res["matches"]]
    assert scores == sorted(scores, reverse=True)
    assert all(0.0 <= s <= 1.0 for s in scores)


@needs_db
def test_match_profile_filtre_famille() -> None:
    res = match_profile(EXAMPLE_PROFILE, k=5, family="BI")
    assert len(res["matches"]) <= 5
    from cartoia.db import get_conn

    conn = get_conn()
    try:
        for m in res["matches"]:
            row = conn.execute(
                "SELECT family, is_twin_dup FROM offers WHERE id = ?",
                (m["offer_id"],),
            ).fetchone()
            assert row["family"] == "BI"
            assert row["is_twin_dup"] == 0
    finally:
        conn.close()


@needs_db
def test_match_profile_salary_position() -> None:
    sp = match_profile(EXAMPLE_PROFILE, k=10)["salary_position"]
    assert {
        "matched_total", "matched_with_salary", "matched_median_annual",
        "market_family", "market_n_with_salary", "market_coverage_pct",
        "percentile", "note",
    } <= set(sp)
    if sp["percentile"] is not None:
        assert 0.0 <= sp["percentile"] <= 100.0
        assert sp["matched_with_salary"] >= 1
        assert sp["market_n_with_salary"] >= 1
    assert sp["note"]  # toujours une explication lisible


@needs_db
def test_match_profile_sans_skill_reconnu() -> None:
    # profil sans aucun terme du marché : structure valide, pas de plantage
    res = match_profile("xyzzy plugh frobnicate", k=3)
    assert {"skills_detected", "matches", "salary_position"} <= set(res)
    assert isinstance(res["matches"], list)
