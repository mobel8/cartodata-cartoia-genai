"""Construction de l'index RAG : BM25 (obligatoire) + dense (optionnel).

Corpus = toutes les offres de la table ``offers`` (twins inclus, le flag
``is_twin_dup`` est mémorisé pour la dédup au moment de la recherche).
Texte indexé = title + company + city + snippet + raw_text tronqué à 600 car.

Sorties dans ``data/index/`` :
- ``bm25.pkl``            : {"bm25": BM25Okapi, "offer_ids", "is_twin_dup", ...}
- ``embeddings.npy``      : matrice float32 L2-normalisée (si sentence-transformers dispo)
- ``embeddings_ids.npy``  : offer_ids alignés sur les lignes de embeddings.npy

Exécution : ``python -m cartoia.rag.index``
"""
from __future__ import annotations

import logging
import pickle
import re
import time
import unicodedata

from rank_bm25 import BM25Okapi

from cartoia.config import INDEX_DIR
from cartoia.db import get_conn

logger = logging.getLogger(__name__)

BM25_PATH = INDEX_DIR / "bm25.pkl"
EMBEDDINGS_PATH = INDEX_DIR / "embeddings.npy"
EMBEDDINGS_IDS_PATH = INDEX_DIR / "embeddings_ids.npy"

# Modèle dense multilingue (FR ok), choisi pour sa légèreté (CPU-friendly).
DENSE_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"

RAW_TEXT_TRUNC = 600  # raw_text WTTJ bruité : 600 car suffisent pour le signal lexical

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Tokenisation FR simple : minuscules, accents supprimés, tokens alphanumériques.

    Ex : 'Ingénieur Données / IA' -> ['ingenieur', 'donnees', 'ia']
    """
    text = unicodedata.normalize("NFD", text.lower())
    text = "".join(c for c in text if not unicodedata.combining(c))
    return _TOKEN_RE.findall(text)


def build_corpus() -> tuple[list[int], list[str], list[int]]:
    """Lit les offres en DB et assemble le texte indexable de chacune.

    Retourne (offer_ids, texts, is_twin_dup) alignés. Les twins sont INCLUS
    dans l'index (la dédup se fait à la recherche, cf. search.py).
    """
    conn = get_conn()
    try:
        rows = conn.execute(
            "SELECT id, title, company, city, snippet, raw_text, is_twin_dup "
            "FROM offers ORDER BY id"
        ).fetchall()
    finally:
        conn.close()

    offer_ids: list[int] = []
    texts: list[str] = []
    twin_flags: list[int] = []
    for row in rows:
        parts = [
            row["title"],
            row["company"],
            row["city"],
            row["snippet"],
            (row["raw_text"] or "")[:RAW_TEXT_TRUNC],
        ]
        offer_ids.append(row["id"])
        texts.append(" ".join(p for p in parts if p))
        twin_flags.append(row["is_twin_dup"])
    return offer_ids, texts, twin_flags


def build_bm25(offer_ids: list[int], texts: list[str], twin_flags: list[int]) -> None:
    """Construit l'index BM25 et le sauvegarde dans data/index/bm25.pkl."""
    tokenized = [tokenize(t) for t in texts]
    bm25 = BM25Okapi(tokenized)
    payload = {
        "bm25": bm25,
        "offer_ids": offer_ids,
        "is_twin_dup": twin_flags,
        "n_docs": len(offer_ids),
    }
    with open(BM25_PATH, "wb") as f:
        pickle.dump(payload, f)
    logger.info("BM25 sauvegardé : %d documents -> %s", len(offer_ids), BM25_PATH)


def build_dense(offer_ids: list[int], texts: list[str]) -> bool:
    """Encode le corpus avec sentence-transformers si disponible (OPTIONNEL).

    Dégradation propre et PRÉVUE : si la lib est absente ou que le modèle ne
    peut pas être chargé (pas de réseau...), on log et on continue — la
    recherche fonctionne en BM25 seul.
    """
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        logger.warning("sentence-transformers absent : index dense ignoré (BM25 seul).")
        return False

    import numpy as np

    try:
        t0 = time.time()
        model = SentenceTransformer(DENSE_MODEL)
        embeddings = model.encode(
            texts,
            batch_size=64,
            show_progress_bar=False,
            normalize_embeddings=True,  # cosinus = simple produit scalaire ensuite
        ).astype(np.float32)
        np.save(EMBEDDINGS_PATH, embeddings)
        np.save(EMBEDDINGS_IDS_PATH, np.asarray(offer_ids, dtype=np.int64))
        logger.info(
            "Embeddings sauvegardés : %s %s en %.0f s -> %s",
            embeddings.shape, embeddings.dtype, time.time() - t0, EMBEDDINGS_PATH,
        )
        return True
    except Exception as exc:  # noqa: BLE001 — échec réseau/modèle = dégradation prévue
        logger.warning("Index dense impossible (%s) : BM25 seul.", exc)
        return False


def build_index() -> dict:
    """Construit BM25 (obligatoire) puis dense (optionnel). Retourne un résumé."""
    offer_ids, texts, twin_flags = build_corpus()
    if not offer_ids:
        raise RuntimeError("Aucune offre en DB : lancer d'abord cartoia.ingest.build_db")
    build_bm25(offer_ids, texts, twin_flags)
    dense_ok = build_dense(offer_ids, texts)
    return {"n_docs": len(offer_ids), "n_twin_dup": sum(twin_flags), "dense": dense_ok}


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    summary = build_index()
    logger.info("Index construit : %s", summary)
