"""Tests de l'API FastAPI (app/api.py) — fastapi.testclient.

Tous les tests dépendant de data/cartoia.db sont skippés si la base est absente
(CI GitHub sans données sources). Le backend LLM est forcé à 'none' pour que
/agent/ask passe par le router déterministe (pas d'appel réseau).
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

# app/ n'est pas un package installé : on ajoute la racine projet au path.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from cartoia.config import DB_PATH  # noqa: E402

pytestmark = pytest.mark.skipif(
    not DB_PATH.exists(), reason="data/cartoia.db absente (CI sans données sources)"
)


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient

    from app.api import app

    with TestClient(app) as c:
        yield c


# ---------------------------------------------------------------------------
# /health
# ---------------------------------------------------------------------------
def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["ok"] is True
    assert body["db_exists"] is True
    assert body["n_offers"] > 0


# ---------------------------------------------------------------------------
# /offers
# ---------------------------------------------------------------------------
def test_offers_default(client):
    r = client.get("/offers")
    assert r.status_code == 200
    body = r.json()
    assert body["n"] == len(body["items"]) <= 50
    first = body["items"][0]
    for key in ("id", "source", "title", "url"):
        assert key in first


def test_offers_filters(client):
    r = client.get("/offers", params={"family": "DS_ML", "contract": "CDI",
                                      "city": "Paris", "limit": 10})
    assert r.status_code == 200
    body = r.json()
    assert body["n"] <= 10
    for item in body["items"]:
        assert item["family"] == "DS_ML"
        assert item["contract"] == "CDI"
        assert item["city_canon"] == "Paris"


def test_offers_limit_invalide(client):
    assert client.get("/offers", params={"limit": 0}).status_code == 422
    assert client.get("/offers", params={"limit": 9999}).status_code == 422


# ---------------------------------------------------------------------------
# /stats/salary
# ---------------------------------------------------------------------------
def test_stats_salary_global(client):
    r = client.get("/stats/salary")
    assert r.status_code == 200
    body = r.json()
    # n et couverture TOUJOURS présents (SPEC §6)
    assert body["n"] > 0
    assert body["n_total"] >= body["n"]
    assert 0 < body["coverage_pct"] <= 100
    assert body["p25"] <= body["p50"] <= body["p75"]
    # garde-fous d'annualisation (SPEC §5.2)
    assert 3_000 <= body["min"] and body["max"] <= 400_000


def test_stats_salary_filtre_vide(client):
    r = client.get("/stats/salary", params={"city": "VilleInexistante123"})
    assert r.status_code == 200
    body = r.json()
    assert body["n"] == 0
    assert body["p50"] is None  # pas de stat inventée sur un groupe vide
    assert body["coverage_pct"] == 0.0


# ---------------------------------------------------------------------------
# /skills/top
# ---------------------------------------------------------------------------
def test_skills_top(client):
    r = client.get("/skills/top", params={"limit": 5})
    assert r.status_code == 200
    body = r.json()
    assert body["method"] == "lexicon"
    assert len(body["items"]) <= 5
    if len(body["items"]) >= 2:  # tri décroissant
        assert body["items"][0]["n_offers"] >= body["items"][1]["n_offers"]


def test_skills_top_family(client):
    r = client.get("/skills/top", params={"family": "DS_ML", "limit": 10})
    assert r.status_code == 200
    assert r.json()["family"] == "DS_ML"


# ---------------------------------------------------------------------------
# /search — 503 propre si l'index RAG n'est pas construit
# ---------------------------------------------------------------------------
def test_search(client):
    r = client.get("/search", params={"q": "data engineer python", "k": 5})
    assert r.status_code in (200, 503)
    if r.status_code == 200:
        body = r.json()
        assert len(body["items"]) <= 5
        for hit in body["items"]:
            assert hit["url"].startswith("http")
    else:
        assert "indisponible" in r.json()["detail"].lower()


def test_search_q_obligatoire(client):
    assert client.get("/search").status_code == 422


# ---------------------------------------------------------------------------
# /agent/ask — backend forcé à 'none' → router déterministe, sans réseau
# ---------------------------------------------------------------------------
def test_agent_ask_router(client, monkeypatch):
    try:
        import cartoia.agent.llm as llm_mod

        monkeypatch.setattr(llm_mod, "LLM_BACKEND", "none")
    except ImportError:
        pass  # module agent absent : l'API tombera en fallback router
    r = client.post("/agent/ask", json={"question": "combien d'offres en CDI ?"})
    assert r.status_code in (200, 503)
    if r.status_code == 200:
        body = r.json()
        assert body["answer"]
        assert isinstance(body["steps"], list)
        assert isinstance(body["sources"], list)
        assert body["backend"]


def test_agent_ask_question_vide(client):
    assert client.post("/agent/ask", json={"question": ""}).status_code == 422
