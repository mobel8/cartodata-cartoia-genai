"""Matching profil texte libre <-> offres : « where do I stand ? ».

Pipeline :
1. skills du profil via le lexique partagé ``cartoia.enrich.skills_lexicon``
   (import paresseux ; dégradation en tokens bruts si le module est absent) ;
2. score par offre = combinaison 50/50 entre le Jaccard des skills (table
   ``skills``, normalisé min-max sur le vivier) et le score RRF de
   ``cartoia.rag.search`` (import paresseux ; sans index, Jaccard seul) ;
3. ``skills_common`` / ``skills_missing`` par offre (missing = à apprendre) ;
4. ``salary_position`` : percentile de la médiane salariale des offres
   matchées vs le marché de la famille (exclut ``is_twin_dup=1`` et
   ``rejected`` ; n et couverture toujours affichés — SPEC §6).

Anti-hallucination : tous les chiffres viennent de la DB ; champ absent = None.

Exécution : python -m cartoia.matching.match [--profile ...] [--k 10] [--family DS_ML]
"""
from __future__ import annotations

import argparse
import json
import logging
import re
import sqlite3
import statistics
from collections import Counter

from cartoia.config import DB_PATH
from cartoia.db import get_conn

logger = logging.getLogger(__name__)

RAG_POOL = 50  # profondeur du vivier RAG avant combinaison
JACCARD_WEIGHT = 0.5
RAG_WEIGHT = 0.5

EXAMPLE_PROFILE = (
    "Data analyst junior, Python, SQL, Power BI, pandas, scikit-learn, "
    "dashboards Streamlit"
)


def jaccard(a: set[str], b: set[str]) -> float:
    """Indice de Jaccard |a∩b| / |a∪b| ; 0.0 si les deux ensembles sont vides."""
    if not a and not b:
        return 0.0
    return len(a & b) / len(a | b)


def _tokens_fallback(text: str) -> list[str]:
    """Dégradation sans lexique : tokens minuscules >= 2 caractères, dédupliqués.

    Conserve + # . - à l'intérieur des tokens (c++, c#, .net, scikit-learn).
    """
    return sorted({t for t in re.split(r"[^\w+#.-]+", text.lower()) if len(t) >= 2})


def _detect_skills(profile_text: str) -> tuple[list[str], str]:
    """Skills du profil -> (liste triée, méthode ∈ {'lexicon', 'tokens'}).

    Import paresseux du lexique partagé (même référentiel que la table skills,
    aucune duplication) ; si le module n'existe pas encore : tokens bruts.
    """
    try:
        from cartoia.enrich.skills_lexicon import extract_skills
    except ImportError:
        logger.warning("skills_lexicon indisponible : dégradation en tokens bruts.")
        return _tokens_fallback(profile_text), "tokens"
    return sorted({skill for skill, _ in extract_skills(profile_text)}), "lexicon"


def _rag_scores(profile_text: str, family: str | None) -> dict[int, float] | None:
    """Scores RRF {offer_id: score} via cartoia.rag.search, ou None si indisponible."""
    try:
        from cartoia.rag.search import search
    except ImportError:
        logger.warning("cartoia.rag.search indisponible : score Jaccard seul.")
        return None
    try:
        filters = {"family": family} if family else None
        hits = search(profile_text, k=RAG_POOL, filters=filters)
    except FileNotFoundError as exc:
        logger.warning("Index RAG absent (%s) : score Jaccard seul.", exc)
        return None
    return {hit["offer_id"]: float(hit["score"]) for hit in hits}


def _offer_skills(
    conn: sqlite3.Connection, family: str | None
) -> dict[int, set[str]]:
    """Skills par offre depuis la table skills (hors doublons twins, famille opt.)."""
    sql = (
        "SELECT s.offer_id, s.skill FROM skills s"
        " JOIN offers o ON o.id = s.offer_id WHERE o.is_twin_dup = 0"
    )
    params: list[str] = []
    if family:
        sql += " AND o.family = ?"
        params.append(family)
    out: dict[int, set[str]] = {}
    for row in conn.execute(sql, params):
        out.setdefault(row["offer_id"], set()).add(row["skill"])
    return out


def _valid_ids(
    conn: sqlite3.Connection, ids: list[int], family: str | None
) -> set[int]:
    """Filtre une liste d'ids : hors doublons twins, famille optionnelle."""
    if not ids:
        return set()
    sql = (
        f"SELECT id FROM offers WHERE id IN ({','.join('?' * len(ids))})"
        " AND is_twin_dup = 0"
    )
    params: list = list(ids)
    if family:
        sql += " AND family = ?"
        params.append(family)
    return {row["id"] for row in conn.execute(sql, params)}


def _salary_position(
    conn: sqlite3.Connection, match_rows: list[sqlite3.Row], family: str | None
) -> dict:
    """Percentile de la médiane salariale des offres matchées vs le marché.

    Marché = offres de la famille (argument, sinon famille majoritaire des
    matches, sinon marché global), hors is_twin_dup=1 et 'rejected'.
    Couverture salariale toujours affichée (SPEC §6).
    """
    with_sal = [
        r["sal_mid_annual"]
        for r in match_rows
        if r["sal_mid_annual"] is not None and r["sal_parse_method"] != "rejected"
    ]
    out: dict = {
        "matched_total": len(match_rows),
        "matched_with_salary": len(with_sal),
        "matched_median_annual": None,
        "market_family": None,
        "market_total": 0,
        "market_n_with_salary": 0,
        "market_coverage_pct": None,
        "percentile": None,
        "note": "",
    }
    if not with_sal:
        out["note"] = (
            "aucune offre matchée avec salaire exploitable : percentile non calculable"
        )
        return out
    median = statistics.median(with_sal)
    out["matched_median_annual"] = round(median)

    market_family = family
    if market_family is None:
        fams = [r["family"] for r in match_rows if r["family"]]
        market_family = Counter(fams).most_common(1)[0][0] if fams else None
    out["market_family"] = market_family  # None = marché global

    where = "FROM offers WHERE is_twin_dup = 0"
    params: list[str] = []
    if market_family:
        where += " AND family = ?"
        params.append(market_family)
    out["market_total"] = conn.execute(
        "SELECT COUNT(*) AS n " + where, params
    ).fetchone()["n"]
    market_vals = [
        r["sal_mid_annual"]
        for r in conn.execute(
            "SELECT sal_mid_annual "
            + where
            + " AND sal_mid_annual IS NOT NULL AND sal_parse_method != 'rejected'",
            params,
        )
    ]
    out["market_n_with_salary"] = len(market_vals)
    if out["market_total"]:
        out["market_coverage_pct"] = round(
            100 * len(market_vals) / out["market_total"], 1
        )
    if market_vals:
        below = sum(1 for v in market_vals if v <= median)
        out["percentile"] = round(100 * below / len(market_vals), 1)
        out["note"] = (
            f"médiane des offres matchées avec salaire "
            f"({len(with_sal)}/{len(match_rows)}) au P{out['percentile']} du "
            f"marché {market_family or 'global'} "
            f"(couverture {len(market_vals)}/{out['market_total']} offres)"
        )
    else:
        out["note"] = "marché sans salaire exploitable : percentile non calculable"
    return out


def match_profile(
    profile_text: str, k: int = 10, family: str | None = None
) -> dict:
    """Positionne un profil texte libre face aux offres de la DB.

    Args:
        profile_text: profil en texte libre (FR/EN).
        k: nombre d'offres retournées.
        family: filtre optionnel (DS_ML|IA_GEN|DATA_ENG|BI|DATA_PRODUCT|AUTRE).

    Returns:
        {skills_detected, skills_method, rag_used,
         matches: [{offer_id, title, company, city, url, score, jaccard,
                    skills_common, skills_missing}],
         salary_position}
    """
    if not DB_PATH.exists():
        raise FileNotFoundError(
            f"{DB_PATH} absente : lancer d'abord python -m cartoia.ingest.build_db"
        )
    skills_detected, skills_method = _detect_skills(profile_text)
    profile_set = {s.lower() for s in skills_detected}

    conn = get_conn()
    conn.execute("PRAGMA busy_timeout = 30000")  # autres modules en parallèle
    try:
        offer_skills = _offer_skills(conn, family)
        jac = {
            oid: jaccard(profile_set, {s.lower() for s in sk})
            for oid, sk in offer_skills.items()
        }
        jac = {oid: v for oid, v in jac.items() if v > 0}

        rag = _rag_scores(profile_text, family)
        rag_valid: dict[int, float] = {}
        if rag:
            # les résultats RAG peuvent contenir des doublons twins Indeed
            keep = _valid_ids(conn, list(rag), family)
            rag_valid = {oid: s for oid, s in rag.items() if oid in keep}

        candidates = set(jac) | set(rag_valid)
        max_j = max(jac.values(), default=0.0)
        max_r = max(rag_valid.values(), default=0.0)

        scored: list[tuple[float, int]] = []
        for oid in candidates:
            jn = jac.get(oid, 0.0) / max_j if max_j > 0 else 0.0
            if rag is None:  # pas d'index : Jaccard brut (déjà dans [0,1])
                combined = jac.get(oid, 0.0)
            else:
                rn = rag_valid.get(oid, 0.0) / max_r if max_r > 0 else 0.0
                combined = JACCARD_WEIGHT * jn + RAG_WEIGHT * rn
            scored.append((combined, oid))
        scored.sort(key=lambda t: (-t[0], t[1]))  # déterministe
        top = scored[:k]

        rows: list[sqlite3.Row] = []
        if top:
            ids = [oid for _, oid in top]
            fetched = conn.execute(
                "SELECT id, title, company, city, url, family,"
                " sal_mid_annual, sal_parse_method FROM offers"
                f" WHERE id IN ({','.join('?' * len(ids))})",
                ids,
            ).fetchall()
            by_id = {r["id"]: r for r in fetched}
            rows = [by_id[oid] for oid in ids]

        matches = []
        for (score, oid), row in zip(top, rows):
            osk = offer_skills.get(oid, set())
            matches.append(
                {
                    "offer_id": oid,
                    "title": row["title"],
                    "company": row["company"],
                    "city": row["city"],
                    "url": row["url"],
                    "score": round(score, 4),
                    "jaccard": round(jac.get(oid, 0.0), 4),
                    "skills_common": sorted(
                        s for s in osk if s.lower() in profile_set
                    ),
                    "skills_missing": sorted(
                        s for s in osk if s.lower() not in profile_set
                    ),
                }
            )

        return {
            "skills_detected": skills_detected,
            "skills_method": skills_method,
            "rag_used": rag is not None,
            "matches": matches,
            "salary_position": _salary_position(conn, rows, family),
        }
    finally:
        conn.close()


def main() -> None:
    """Point d'entrée CLI : matching sur la DB réelle + rapport lisible."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Matching profil <-> offres CartoIA")
    parser.add_argument("--profile", default=EXAMPLE_PROFILE, help="profil texte libre")
    parser.add_argument("--k", type=int, default=10, help="nombre d'offres")
    parser.add_argument("--family", default=None, help="filtre famille (ex: BI)")
    args = parser.parse_args()

    result = match_profile(args.profile, k=args.k, family=args.family)
    logger.info("profil : %s", args.profile)
    logger.info(
        "skills détectés (%s) : %s",
        result["skills_method"],
        ", ".join(result["skills_detected"]) or "(aucun)",
    )
    logger.info("RAG utilisé : %s | matches : %d", result["rag_used"], len(result["matches"]))
    for rank, m in enumerate(result["matches"], start=1):
        logger.info(
            "#%2d score=%.4f jaccard=%.4f  %s — %s (%s)",
            rank, m["score"], m["jaccard"], m["title"], m["company"], m["city"],
        )
        logger.info(
            "     communs: %s | à apprendre: %s",
            ", ".join(m["skills_common"]) or "-",
            ", ".join(m["skills_missing"]) or "-",
        )
    logger.info("salary_position : %s", json.dumps(result["salary_position"], ensure_ascii=False))


if __name__ == "__main__":
    main()
