"""Tests du module RAG : tokenisation et RRF purs (CI), recherche réelle (skipif)."""
from __future__ import annotations

import pytest

from cartoia.config import DB_PATH
from cartoia.rag.index import BM25_PATH, tokenize
from cartoia.rag.search import _dedup_twins, _rrf_fuse

# ---------------------------------------------------------------- tokenisation

def test_tokenize_minuscules_et_accents():
    assert tokenize("Ingénieur Données / IA") == ["ingenieur", "donnees", "ia"]


def test_tokenize_alphanum_et_ponctuation():
    assert tokenize("Data Engineer (H/F) — dbt, Airflow v2.5 !") == [
        "data", "engineer", "h", "f", "dbt", "airflow", "v2", "5",
    ]


def test_tokenize_chaine_vide_et_symboles():
    assert tokenize("") == []
    assert tokenize("€ — ... !!") == []


def test_tokenize_melange_accents_chiffres():
    assert tokenize("Alternance BI à Évry-Courcouronnes 91000") == [
        "alternance", "bi", "a", "evry", "courcouronnes", "91000",
    ]


# ------------------------------------------------------------------------- RRF

def test_rrf_doc_present_dans_les_deux_listes():
    scores = _rrf_fuse([[1, 2, 3], [2, 3, 4]], k=60)
    # doc 2 : rang 2 (liste 1) + rang 1 (liste 2)
    assert scores[2] == pytest.approx(1 / 62 + 1 / 61)
    # doc 1 : rang 1 dans une seule liste
    assert scores[1] == pytest.approx(1 / 61)
    # doc 4 : rang 3 dans une seule liste
    assert scores[4] == pytest.approx(1 / 63)


def test_rrf_doc_partage_bat_doc_unique():
    scores = _rrf_fuse([[10, 20], [30, 20]], k=60)
    # doc 20 (rang 2 + rang 2) > doc 10 (rang 1 seul) : c'est le but du RRF
    assert scores[20] > scores[10]


def test_rrf_liste_unique_preserve_l_ordre():
    scores = _rrf_fuse([[5, 6, 7]], k=60)
    assert scores[5] > scores[6] > scores[7]


def test_rrf_listes_vides():
    assert _rrf_fuse([]) == {}
    assert _rrf_fuse([[], []]) == {}


# ----------------------------------------------------------------- dédup twins

def test_dedup_twins_garde_la_wttj():
    rows = [
        {"id": 1, "source": "wttj", "url": "https://wttj/a", "twin_url": "https://indeed/a"},
        {"id": 2, "source": "indeed", "url": "https://indeed/a", "twin_url": "https://wttj/a"},
        {"id": 3, "source": "indeed", "url": "https://indeed/b", "twin_url": None},
    ]
    kept = _dedup_twins(rows)
    assert [r["id"] for r in kept] == [1, 3]


def test_dedup_twins_indeed_seul_est_garde():
    # La jumelle WTTJ n'est PAS dans les résultats -> l'Indeed reste.
    rows = [{"id": 2, "source": "indeed", "url": "https://indeed/a", "twin_url": "https://wttj/a"}]
    assert _dedup_twins(rows) == rows


# ------------------------------------------------- recherche réelle (skip CI)

INDEX_READY = BM25_PATH.exists() and DB_PATH.exists()
needs_index = pytest.mark.skipif(
    not INDEX_READY, reason="index BM25 ou cartoia.db absent (CI sans données)"
)


@needs_index
def test_search_retourne_le_bon_format():
    from cartoia.rag.search import search

    results = search("data engineer", k=5)
    assert 0 < len(results) <= 5
    for r in results:
        assert set(r) == {"offer_id", "title", "company", "city", "url", "score", "snippet"}
        assert isinstance(r["offer_id"], int)
        assert r["score"] > 0


@needs_index
def test_search_scores_decroissants():
    from cartoia.rag.search import search

    results = search("machine learning python", k=10)
    scores = [r["score"] for r in results]
    assert scores == sorted(scores, reverse=True)


@needs_index
def test_search_filtre_contract():
    from cartoia.db import get_conn
    from cartoia.rag.search import search

    results = search("alternance data analyst", k=10, filters={"contract": "Alternance"})
    assert results, "le filtre ne doit pas vider ce pool (vérifié au build)"
    conn = get_conn()
    try:
        for r in results:
            row = conn.execute(
                "SELECT contract FROM offers WHERE id = ?", (r["offer_id"],)
            ).fetchone()
            assert row["contract"] == "Alternance"
    finally:
        conn.close()


@needs_index
def test_search_filtre_inconnu_leve():
    from cartoia.rag.search import search

    with pytest.raises(ValueError):
        search("data", k=5, filters={"ville": "Paris"})


@needs_index
def test_search_requete_vide():
    from cartoia.rag.search import search

    assert search("— !!") == []
