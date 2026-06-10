"""Métriques d'évaluation contre le jeu doré : P/R/F1 skills + exact-match salaire.

compare(predictions, golden) où predictions = {offer_id: {skills: [str],
sal_min_annual: float|None, sal_max_annual: float|None}}.
Une offre du golden absente des prédictions = prédiction vide (pénalise le rappel).

Normalisation des skills avant comparaison : minuscules, espaces normalisés,
petite table d'alias de formes de surface (sklearn → scikit-learn…) pour ne pas
pénaliser un simple écart d'écriture entre annotation et lexique.

Exécution : python -m cartoia.evals.metrics --method lexicon
(charge les prédictions depuis la table skills + offers.sal_* et évalue).
"""
from __future__ import annotations

import argparse
import json
import logging
import re

from cartoia.db import get_conn
from cartoia.evals.golden import load_golden

logger = logging.getLogger(__name__)

# Alias forme de surface → canon lexique (uniquement des écarts d'écriture avérés).
_ALIASES = {
    "sklearn": "scikit-learn",
    "powerbi": "power bi",
    "k8s": "kubernetes",
    "golang": "go",
    "postgres": "postgresql",
    "postgre sql": "postgresql",
    "gdpr": "rgpd",
    "google cloud": "gcp",
    "amazon web services": "aws",
    "chatgpt": "gpt",
    "elk": "elasticsearch",
}


def _norm_skill(s: str) -> str:
    """Normalise un nom de skill pour la comparaison (casse, espaces, alias)."""
    n = re.sub(r"\s+", " ", s).strip().lower()
    return _ALIASES.get(n, n)


def _sal_match(pred: float | None, gold: float | None, tol: float = 0.01) -> bool:
    """Exact-match salaire : deux None = match ; sinon égalité numérique (±tol)."""
    if pred is None and gold is None:
        return True
    if pred is None or gold is None:
        return False
    return abs(float(pred) - float(gold)) <= tol


def compare(predictions: dict[int, dict], golden: list[dict]) -> dict:
    """Compare des prédictions au jeu doré → P/R/F1 skills + exact-match salaire.

    Micro-moyenne sur l'ensemble des offres du golden (TP/FP/FN agrégés).
    """
    tp = fp = fn = 0
    sal_min_ok = sal_max_ok = sal_both_ok = 0
    n_gold_with_sal = 0
    per_offer_missing = 0

    for entry in golden:
        oid = entry["offer_id"]
        exp = entry["expected"]
        pred = predictions.get(oid)
        if pred is None:
            pred = {"skills": [], "sal_min_annual": None, "sal_max_annual": None}
            per_offer_missing += 1

        gold_sk = {_norm_skill(s) for s in exp["skills"]}
        pred_sk = {_norm_skill(s) for s in pred.get("skills", [])}
        tp += len(gold_sk & pred_sk)
        fp += len(pred_sk - gold_sk)
        fn += len(gold_sk - pred_sk)

        min_ok = _sal_match(pred.get("sal_min_annual"), exp["sal_min_annual"])
        max_ok = _sal_match(pred.get("sal_max_annual"), exp["sal_max_annual"])
        sal_min_ok += min_ok
        sal_max_ok += max_ok
        sal_both_ok += min_ok and max_ok
        if exp["sal_min_annual"] is not None or exp["sal_max_annual"] is not None:
            n_gold_with_sal += 1

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    n = len(golden)
    return {
        "n_golden": n,
        "n_pred_missing": per_offer_missing,
        "skills": {"tp": tp, "fp": fp, "fn": fn,
                   "precision": round(precision, 4), "recall": round(recall, 4),
                   "f1": round(f1, 4)},
        "salary": {"n_gold_with_salary": n_gold_with_sal,
                   "exact_min": sal_min_ok, "exact_max": sal_max_ok,
                   "exact_both": sal_both_ok,
                   "accuracy_both": round(sal_both_ok / n, 4) if n else 0.0},
    }


def predictions_from_db(method: str, offer_ids: list[int]) -> dict[int, dict]:
    """Prédictions depuis la DB : table skills (method=…) + offers.sal_*_annual."""
    conn = get_conn()
    try:
        conn.execute("PRAGMA busy_timeout = 30000")
        placeholders = ",".join("?" for _ in offer_ids)
        preds: dict[int, dict] = {}
        for row in conn.execute(
            f"SELECT id, sal_min_annual, sal_max_annual FROM offers"
            f" WHERE id IN ({placeholders})", offer_ids,
        ):
            preds[row["id"]] = {"skills": [],
                                "sal_min_annual": row["sal_min_annual"],
                                "sal_max_annual": row["sal_max_annual"]}
        for row in conn.execute(
            f"SELECT offer_id, skill FROM skills"
            f" WHERE method = ? AND offer_id IN ({placeholders})",
            [method, *offer_ids],
        ):
            if row["offer_id"] in preds:
                preds[row["offer_id"]]["skills"].append(row["skill"])
        return preds
    finally:
        conn.close()


def main() -> None:
    """CLI : évalue une méthode d'extraction (lexicon|llm) contre le jeu doré."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Évaluation contre le jeu doré")
    parser.add_argument("--method", default="lexicon", choices=["lexicon", "llm"],
                        help="méthode de la table skills à évaluer")
    args = parser.parse_args()

    golden = load_golden()
    offer_ids = [e["offer_id"] for e in golden]

    conn = get_conn()
    n_method = conn.execute("SELECT COUNT(*) FROM skills WHERE method = ?",
                            (args.method,)).fetchone()[0]
    conn.close()
    if n_method == 0:
        logger.warning("table skills vide pour method=%r : à lancer en intégration.",
                       args.method)

    preds = predictions_from_db(args.method, offer_ids)
    report = compare(preds, golden)
    report["method"] = args.method
    report["n_skills_rows_method"] = n_method
    logger.info("rapport éval : %s", json.dumps(report, ensure_ascii=True))


if __name__ == "__main__":
    main()
