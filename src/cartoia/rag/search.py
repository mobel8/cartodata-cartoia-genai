"""Recherche hybride BM25 + dense avec fusion RRF (SPEC §6).

API : ``search(query, k=10, filters=None) -> list[dict]`` où chaque résultat
contient {offer_id, title, company, city, url, score, snippet}.

Pipeline : BM25 top-50 -> (+ cosinus dense top-50 si embeddings.npy existe)
-> fusion RRF (k=60) -> dédup twins (la WTTJ gagne) -> filtres -> top-k.

Décision d'anti-sur-ingénierie : PAS de Chroma/FAISS. Pour ~8 000 documents,
un produit matrice-vecteur numpy sur des embeddings L2-normalisés calcule
tous les cosinus en quelques millisecondes ; une base vectorielle n'apporterait
que de la complexité (serveur, persistance, dépendances) sans gain mesurable.
"""
from __future__ import annotations

import logging
import pickle
from typing import Any

import numpy as np

from cartoia.db import get_conn
from cartoia.rag.index import (
    BM25_PATH,
    EMBEDDINGS_IDS_PATH,
    EMBEDDINGS_PATH,
    DENSE_MODEL,
    tokenize,
)

logger = logging.getLogger(__name__)

TOP_N = 50  # profondeur des listes BM25 et dense avant fusion
RRF_K = 60  # constante RRF standard
SNIPPET_FALLBACK_LEN = 200  # extrait de raw_text si snippet absent (WTTJ)

ALLOWED_FILTERS = {"family", "contract", "city_canon", "sal_min"}

# Caches module (l'index est immuable entre deux builds).
_BM25_CACHE: dict | None = None
_EMB_CACHE: tuple[np.ndarray, np.ndarray] | None = None
_MODEL_CACHE: Any = None


def _load_bm25() -> dict:
    """Charge bm25.pkl (une seule fois par process)."""
    global _BM25_CACHE
    if _BM25_CACHE is None:
        if not BM25_PATH.exists():
            raise FileNotFoundError(
                f"{BM25_PATH} absent : lancer d'abord python -m cartoia.rag.index"
            )
        with open(BM25_PATH, "rb") as f:
            _BM25_CACHE = pickle.load(f)
    return _BM25_CACHE


def _bm25_ranking(query_tokens: list[str]) -> list[int]:
    """Top-50 BM25 (offer_ids, score > 0 uniquement — un score nul = aucun terme commun)."""
    data = _load_bm25()
    scores = data["bm25"].get_scores(query_tokens)
    order = np.argsort(scores)[::-1][:TOP_N]
    return [data["offer_ids"][i] for i in order if scores[i] > 0]


def _dense_ranking(query: str) -> list[int] | None:
    """Top-50 cosinus si l'index dense existe, sinon None (dégradation prévue)."""
    global _EMB_CACHE, _MODEL_CACHE
    if not (EMBEDDINGS_PATH.exists() and EMBEDDINGS_IDS_PATH.exists()):
        return None
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        logger.warning("embeddings.npy présent mais sentence-transformers absent : BM25 seul.")
        return None
    try:
        if _EMB_CACHE is None:
            _EMB_CACHE = (np.load(EMBEDDINGS_PATH), np.load(EMBEDDINGS_IDS_PATH))
        if _MODEL_CACHE is None:
            _MODEL_CACHE = SentenceTransformer(DENSE_MODEL)
        embeddings, ids = _EMB_CACHE
        q = _MODEL_CACHE.encode([query], normalize_embeddings=True)[0].astype(np.float32)
        sims = embeddings @ q  # cosinus (vecteurs L2-normalisés au build)
        order = np.argsort(sims)[::-1][:TOP_N]
        return [int(ids[i]) for i in order]
    except Exception as exc:  # noqa: BLE001 — modèle indisponible = dégradation prévue
        logger.warning("Recherche dense impossible (%s) : BM25 seul.", exc)
        return None


def _rrf_fuse(rankings: list[list[int]], k: int = RRF_K) -> dict[int, float]:
    """Fusion Reciprocal Rank Fusion : score(d) = somme 1/(k + rang) (rang 1-based)."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return scores


def _dedup_twins(rows: list[dict]) -> list[dict]:
    """Si une offre WTTJ et sa jumelle Indeed sont toutes deux présentes,
    ne garde que la WTTJ (golden record, cf. SPEC §5.6)."""
    wttj_urls = {r["url"] for r in rows if r["source"] == "wttj"}
    return [
        r for r in rows
        if not (r["source"] == "indeed" and r.get("twin_url") in wttj_urls)
    ]


def _apply_filters(rows: list[dict], filters: dict) -> list[dict]:
    """Filtres exacts : family, contract, city_canon ; sal_min sur sal_mid_annual.

    sal_min exclut les offres SANS salaire annualisé (on ne peut pas vérifier
    qu'elles atteignent le seuil — anti-hallucination).
    """
    unknown = set(filters) - ALLOWED_FILTERS
    if unknown:
        raise ValueError(f"Filtres inconnus : {sorted(unknown)} (permis : {sorted(ALLOWED_FILTERS)})")
    out = rows
    for key in ("family", "contract", "city_canon"):
        if filters.get(key) is not None:
            out = [r for r in out if r[key] == filters[key]]
    if filters.get("sal_min") is not None:
        sal_min = float(filters["sal_min"])
        out = [r for r in out if r["sal_mid_annual"] is not None and r["sal_mid_annual"] >= sal_min]
    return out


def search(query: str, k: int = 10, filters: dict | None = None) -> list[dict]:
    """Recherche hybride sur les offres (SPEC §6).

    Args:
        query: requête en texte libre (FR).
        k: nombre de résultats retournés.
        filters: optionnel, clés permises : family, contract, city_canon, sal_min.

    Returns:
        Liste de dicts {offer_id, title, company, city, url, score, snippet},
        triés par score RRF décroissant. snippet = snippet Indeed, ou à défaut
        un extrait de raw_text (WTTJ), ou None (jamais de texte inventé).
    """
    query_tokens = tokenize(query)
    if not query_tokens:
        return []

    rankings = [_bm25_ranking(query_tokens)]
    dense = _dense_ranking(query)
    if dense:
        rankings.append(dense)

    fused = _rrf_fuse(rankings)
    if not fused:
        return []
    # Tri déterministe : score décroissant, puis offer_id croissant.
    candidate_ids = sorted(fused, key=lambda oid: (-fused[oid], oid))

    conn = get_conn()
    try:
        placeholders = ",".join("?" * len(candidate_ids))
        db_rows = conn.execute(
            f"SELECT id, source, title, company, city, city_canon, url, snippet, "
            f"raw_text, twin_url, family, contract, sal_mid_annual "
            f"FROM offers WHERE id IN ({placeholders})",
            candidate_ids,
        ).fetchall()
    finally:
        conn.close()

    by_id = {row["id"]: dict(row) for row in db_rows}
    rows = [by_id[oid] for oid in candidate_ids if oid in by_id]

    rows = _dedup_twins(rows)
    if filters:
        rows = _apply_filters(rows, filters)

    results = []
    for r in rows[:k]:
        snippet = r["snippet"] or (
            (r["raw_text"] or "")[:SNIPPET_FALLBACK_LEN] or None
        )
        results.append({
            "offer_id": r["id"],
            "title": r["title"],
            "company": r["company"],
            "city": r["city"],
            "url": r["url"],
            "score": round(fused[r["id"]], 6),
            "snippet": snippet,
        })
    return results
