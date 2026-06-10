"""API FastAPI read-only sur data/cartoia.db (uvicorn app.api:app).

Endpoints :
- GET  /health          : état de l'API et de la base.
- GET  /offers          : liste d'offres filtrable (family/contract/city), hors doublons twins.
- GET  /stats/salary    : percentiles de salaire annualisé + n + couverture (SPEC §6).
- GET  /skills/top      : top skills (table skills, method='lexicon').
- GET  /search          : recherche hybride RAG (import paresseux cartoia.rag.search).
- POST /agent/ask       : question à l'agent (import paresseux cartoia.agent.react,
                          fallback router déterministe).

Tous les agrégats excluent is_twin_dup=1 (SPEC §6). Lecture seule : aucune écriture en base.
"""
from __future__ import annotations

import logging
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from cartoia.config import DB_PATH
from cartoia.db import get_conn

logger = logging.getLogger(__name__)

app = FastAPI(
    title="CartoIA API",
    description="Observatoire du marché Data/IA en Île-de-France — lecture seule.",
    version="0.1.0",
)

# Méthodes de parsing salaire considérées comme exploitables (SPEC §4/§6).
_SAL_OK_METHODS = ("wttj_struct", "indeed_regex")


# ---------------------------------------------------------------------------
# Modèles de réponse (pydantic)
# ---------------------------------------------------------------------------
class HealthOut(BaseModel):
    ok: bool
    db_exists: bool
    n_offers: int | None = None


class OfferOut(BaseModel):
    id: int
    source: str
    title: str
    company: str | None = None
    contract: str | None = None
    remote: str | None = None
    city_canon: str | None = None
    family: str | None = None
    date_posted: str | None = None
    date_precision: str | None = None
    sal_min_annual: float | None = None
    sal_max_annual: float | None = None
    sal_mid_annual: float | None = None
    url: str


class OffersOut(BaseModel):
    n: int
    filters: dict[str, str | None]
    items: list[OfferOut]


class SalaryStatsOut(BaseModel):
    """Stats de salaire annualisé. n et couverture TOUJOURS présents (SPEC §6)."""

    n: int = Field(description="offres avec salaire annualisé exploitable")
    n_total: int = Field(description="offres correspondant aux filtres (hors twins)")
    coverage_pct: float = Field(description="100 * n / n_total")
    p25: float | None = None
    p50: float | None = None
    p75: float | None = None
    min: float | None = None
    max: float | None = None
    filters: dict[str, str | None]


class SkillCount(BaseModel):
    skill: str
    n_offers: int


class SkillsTopOut(BaseModel):
    family: str | None = None
    method: str = "lexicon"
    items: list[SkillCount]


class SearchHit(BaseModel):
    offer_id: int
    title: str
    company: str | None = None
    city: str | None = None
    url: str
    score: float
    snippet: str | None = None


class SearchOut(BaseModel):
    q: str
    k: int
    items: list[SearchHit]


class AskIn(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


class AskOut(BaseModel):
    answer: str
    steps: list[dict[str, Any]]
    sources: list[str]
    backend: str


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _require_db() -> None:
    """503 si la base n'a pas encore été construite."""
    if not DB_PATH.exists():
        raise HTTPException(
            status_code=503,
            detail=f"{DB_PATH} absente : lancer d'abord python -m cartoia.ingest.build_db",
        )


def _where(family: str | None, contract: str | None, city: str | None) -> tuple[str, list[str]]:
    """Clause WHERE commune : exclut toujours is_twin_dup=1 (SPEC §6)."""
    clauses = ["is_twin_dup = 0"]
    params: list[str] = []
    if family:
        clauses.append("family = ? COLLATE NOCASE")
        params.append(family.strip())
    if contract:
        clauses.append("contract = ? COLLATE NOCASE")
        params.append(contract.strip())
    if city:
        clauses.append("city_canon = ? COLLATE NOCASE")
        params.append(city.strip())
    return " AND ".join(clauses), params


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@app.get("/health", response_model=HealthOut)
def health() -> HealthOut:
    """État de l'API et de la base (nombre d'offres si disponible)."""
    if not DB_PATH.exists():
        return HealthOut(ok=False, db_exists=False, n_offers=None)
    conn = get_conn()
    try:
        n = conn.execute("SELECT COUNT(*) FROM offers").fetchone()[0]
    finally:
        conn.close()
    return HealthOut(ok=True, db_exists=True, n_offers=n)


@app.get("/offers", response_model=OffersOut)
def offers(
    family: str | None = Query(None, description="DS_ML|IA_GEN|DATA_ENG|BI|DATA_PRODUCT|AUTRE"),
    contract: str | None = Query(None, description="CDI|CDD|Stage|Alternance|Freelance|VIE|Interim"),
    city: str | None = Query(None, description="city_canon, ex: Paris"),
    limit: int = Query(50, ge=1, le=500),
) -> OffersOut:
    """Liste d'offres (hors doublons twins), triées par date décroissante."""
    _require_db()
    where, params = _where(family, contract, city)
    conn = get_conn()
    try:
        rows = conn.execute(
            "SELECT id, source, title, company, contract, remote, city_canon, family, "
            "date_posted, date_precision, sal_min_annual, sal_max_annual, sal_mid_annual, url "
            f"FROM offers WHERE {where} "
            "ORDER BY date_posted IS NULL, date_posted DESC, id LIMIT ?",
            [*params, limit],
        ).fetchall()
    finally:
        conn.close()
    items = [OfferOut(**dict(r)) for r in rows]
    return OffersOut(
        n=len(items),
        filters={"family": family, "contract": contract, "city": city},
        items=items,
    )


@app.get("/stats/salary", response_model=SalaryStatsOut)
def stats_salary(
    family: str | None = Query(None),
    contract: str | None = Query(None),
    city: str | None = Query(None),
) -> SalaryStatsOut:
    """Percentiles de salaire annualisé (sal_mid_annual).

    Exclut is_twin_dup=1 et sal_parse_method='rejected'/NULL. La couverture
    (n / n_total) est toujours retournée (SPEC §6).
    """
    _require_db()
    import numpy as np  # import local : démarrage léger

    where, params = _where(family, contract, city)
    conn = get_conn()
    try:
        n_total = conn.execute(f"SELECT COUNT(*) FROM offers WHERE {where}", params).fetchone()[0]
        values = [
            r[0]
            for r in conn.execute(
                f"SELECT sal_mid_annual FROM offers WHERE {where} "
                "AND sal_mid_annual IS NOT NULL AND sal_parse_method IN (?, ?)",
                [*params, *_SAL_OK_METHODS],
            )
        ]
    finally:
        conn.close()

    filters = {"family": family, "contract": contract, "city": city}
    if not values:
        return SalaryStatsOut(n=0, n_total=n_total, coverage_pct=0.0, filters=filters)
    p25, p50, p75 = (round(float(p)) for p in np.percentile(values, [25, 50, 75]))
    return SalaryStatsOut(
        n=len(values),
        n_total=n_total,
        coverage_pct=round(100 * len(values) / n_total, 1) if n_total else 0.0,
        p25=p25,
        p50=p50,
        p75=p75,
        min=round(min(values)),
        max=round(max(values)),
        filters=filters,
    )


@app.get("/skills/top", response_model=SkillsTopOut)
def skills_top(
    family: str | None = Query(None),
    limit: int = Query(25, ge=1, le=100),
) -> SkillsTopOut:
    """Top skills extraits par lexique déterministe (method='lexicon'), hors twins."""
    _require_db()
    sql = (
        "SELECT s.skill, COUNT(DISTINCT s.offer_id) AS n_offers "
        "FROM skills s JOIN offers o ON o.id = s.offer_id "
        "WHERE s.method = 'lexicon' AND o.is_twin_dup = 0"
    )
    params: list[str | int] = []
    if family:
        sql += " AND o.family = ? COLLATE NOCASE"
        params.append(family.strip())
    sql += " GROUP BY s.skill ORDER BY n_offers DESC, s.skill LIMIT ?"
    params.append(limit)
    conn = get_conn()
    try:
        rows = conn.execute(sql, params).fetchall()
    finally:
        conn.close()
    return SkillsTopOut(
        family=family,
        items=[SkillCount(skill=r["skill"], n_offers=r["n_offers"]) for r in rows],
    )


@app.get("/search", response_model=SearchOut)
def search(
    q: str = Query(min_length=1, max_length=500),
    k: int = Query(10, ge=1, le=50),
) -> SearchOut:
    """Recherche hybride BM25(+dense)/RRF — import paresseux de cartoia.rag.search."""
    _require_db()
    try:
        from cartoia.rag.search import search as rag_search  # import paresseux
    except ImportError as exc:
        raise HTTPException(status_code=503, detail=f"Module RAG indisponible : {exc}") from exc
    try:
        results = rag_search(q, k=k)
    except (FileNotFoundError, RuntimeError, OSError) as exc:
        raise HTTPException(status_code=503, detail=f"Index RAG indisponible : {exc}") from exc
    return SearchOut(q=q, k=k, items=[SearchHit(**r) for r in results])


@app.post("/agent/ask", response_model=AskOut)
def agent_ask(body: AskIn) -> AskOut:
    """Question en langage naturel à l'agent CartoIA.

    Import paresseux de cartoia.agent.react ; si indisponible, fallback sur le
    router déterministe (cartoia.agent.router). Le backend effectif est retourné.
    """
    _require_db()
    backend_name = "router"
    try:
        from cartoia.agent.react import ask  # import paresseux

        try:
            from cartoia.agent.llm import get_backend

            backend_name = get_backend().name
            if backend_name == "none":
                backend_name = "router"
        except Exception:  # noqa: BLE001 — le nom du backend est informatif
            backend_name = "inconnu"
        result = ask(body.question)
    except ImportError as exc:
        logger.warning("cartoia.agent.react indisponible (%s) : fallback router.", exc)
        try:
            from cartoia.agent.router import answer  # fallback déterministe
        except ImportError as exc2:
            raise HTTPException(
                status_code=503, detail=f"Agent indisponible : {exc2}"
            ) from exc2
        backend_name = "router"
        result = answer(body.question)
    except Exception as exc:  # noqa: BLE001 — l'API ne doit pas crasher sur une question
        raise HTTPException(status_code=500, detail=f"Erreur agent : {exc}") from exc

    return AskOut(
        answer=result.get("answer", ""),
        steps=result.get("steps", []),
        sources=result.get("sources", []),
        backend=backend_name,
    )
