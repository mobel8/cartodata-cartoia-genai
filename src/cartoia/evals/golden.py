"""Chargement + validation du jeu d'éval doré (data/golden/golden_set.jsonl).

Format JSONL : première ligne = en-tête {_meta: ...} (provenance, conventions),
puis une entrée par offre :
    {offer_id, source, url, input_text,
     expected: {skills: [str], seniority: str|null,
                sal_min_annual: float|null, sal_max_annual: float|null}}

Invariant anti-hallucination : chaque skill annoté est un substring
case-insensitive de input_text (espaces normalisés) — contrôlé par validate_golden().

Exécution : python -m cartoia.evals.golden (code retour 1 si annotation invalide).
"""
from __future__ import annotations

import json
import logging
import re
import sys
from pathlib import Path

from cartoia.config import GOLDEN_DIR

logger = logging.getLogger(__name__)

GOLDEN_PATH = GOLDEN_DIR / "golden_set.jsonl"

_REQUIRED_KEYS = {"offer_id", "source", "url", "input_text", "expected"}
_EXPECTED_KEYS = {"skills", "seniority", "sal_min_annual", "sal_max_annual"}


def _norm(s: str) -> str:
    """minuscules + espaces (insécables compris) normalisés — pour le test substring."""
    return re.sub(r"\s+", " ", s).strip().lower()


def load_golden(path: Path | str = GOLDEN_PATH) -> list[dict]:
    """Charge les entrées du jeu doré (en ignorant la ligne d'en-tête _meta)."""
    entries: list[dict] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if "_meta" in obj:
                continue
            entries.append(obj)
    return entries


def validate_golden(entries: list[dict] | None = None,
                    path: Path | str = GOLDEN_PATH) -> dict:
    """Valide le jeu doré : structure + chaque skill substring de input_text.

    Retourne {ok, n_entries, n_skills, n_invalid, invalid: [{offer_id, problem}]}.
    """
    if entries is None:
        entries = load_golden(path)
    invalid: list[dict] = []
    n_skills = 0
    seen_ids: set[int] = set()
    for e in entries:
        oid = e.get("offer_id")
        missing = _REQUIRED_KEYS - e.keys()
        if missing:
            invalid.append({"offer_id": oid, "problem": f"clés manquantes : {sorted(missing)}"})
            continue
        if oid in seen_ids:
            invalid.append({"offer_id": oid, "problem": "offer_id en double"})
        seen_ids.add(oid)
        exp = e["expected"]
        missing_exp = _EXPECTED_KEYS - exp.keys()
        if missing_exp:
            invalid.append({"offer_id": oid,
                            "problem": f"expected incomplet : {sorted(missing_exp)}"})
            continue
        text_norm = _norm(e["input_text"])
        for skill in exp["skills"]:
            n_skills += 1
            if _norm(skill) not in text_norm:
                invalid.append({"offer_id": oid,
                                "problem": f"skill non présent dans input_text : {skill!r}"})
    report = {"ok": not invalid, "n_entries": len(entries),
              "n_skills": n_skills, "n_invalid": len(invalid), "invalid": invalid}
    return report


def main() -> None:
    """CLI : valide data/golden/golden_set.jsonl et affiche le rapport."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    report = validate_golden()
    logger.info("validation golden : %s", json.dumps(
        {k: report[k] for k in ("ok", "n_entries", "n_skills", "n_invalid")}))
    for item in report["invalid"]:
        logger.error("offre %s : %s", item["offer_id"], item["problem"])
    sys.exit(0 if report["ok"] else 1)


if __name__ == "__main__":
    main()
