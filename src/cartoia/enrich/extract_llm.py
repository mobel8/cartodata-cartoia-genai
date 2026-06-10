"""Extraction structurée d'offres par LLM — schéma Pydantic + evidence_span vérifiable.

Règle d'or anti-hallucination (présente dans le prompt système) :
- un champ NON mentionné dans le texte vaut null, jamais une valeur plausible ;
- chaque skill est accompagné d'un ``evidence_span`` = CITATION EXACTE copiée du texte.
``verify_spans()`` contrôle ensuite que chaque span est bien un substring exact du texte
source (après normalisation des espaces) → taux d'hallucination mesurable.

Backend LLM : import paresseux de :mod:`cartoia.agent.llm` (module d'un autre périmètre,
peut être absent) ; si absent ou backend 'none' → NotImplementedError propre.

Exécution : python -m cartoia.enrich.extract_llm --limit 5 [--family DS_ML]
(stocke les skills vérifiés dans la table ``skills`` avec method='llm').
"""
from __future__ import annotations

import argparse
import json
import logging
import re
from typing import Literal

from pydantic import BaseModel, Field, field_validator

from cartoia.db import get_conn

logger = logging.getLogger(__name__)

Seniority = Literal["stage", "alternance", "junior", "confirme", "senior"]

# Valeurs tolérées en entrée (accents, synonymes évidents) → canon.
_SENIORITY_MAP = {
    "stage": "stage", "stagiaire": "stage", "internship": "stage", "intern": "stage",
    "alternance": "alternance", "apprentissage": "alternance", "apprenti": "alternance",
    "junior": "junior", "débutant": "junior", "debutant": "junior",
    "confirme": "confirme", "confirmé": "confirme", "confirmee": "confirme",
    "confirmée": "confirme", "intermédiaire": "confirme", "intermediaire": "confirme",
    "senior": "senior", "sénior": "senior",
}


class SkillEvidence(BaseModel):
    """Un skill extrait + la citation exacte du texte qui le prouve."""

    name: str
    evidence_span: str = ""


class ExtractedOffer(BaseModel):
    """Sortie structurée de l'extraction LLM d'une offre d'emploi."""

    skills: list[SkillEvidence] = Field(default_factory=list)
    seniority: Seniority | None = None
    role_type: str | None = None
    sal_min_annual: float | None = None
    sal_max_annual: float | None = None
    languages_required: list[str] = Field(default_factory=list)

    @field_validator("seniority", mode="before")
    @classmethod
    def _canon_seniority(cls, v: object) -> str | None:
        """Tolère les variantes ('confirmé', 'Senior') ; valeur inconnue → None."""
        if v is None or not isinstance(v, str):
            return None
        return _SENIORITY_MAP.get(v.strip().lower())


SYSTEM_PROMPT = """Tu extrais des informations STRUCTURÉES d'offres d'emploi françaises.
Réponds UNIQUEMENT avec un objet JSON, sans texte autour, au format :
{"skills": [{"name": str, "evidence_span": str}],
 "seniority": "stage"|"alternance"|"junior"|"confirme"|"senior"|null,
 "role_type": str|null,
 "sal_min_annual": number|null, "sal_max_annual": number|null,
 "languages_required": [str]}

RÈGLE D'OR (anti-hallucination) :
- Un champ NON mentionné dans le texte vaut null (ou liste vide). N'invente JAMAIS
  une valeur plausible.
- evidence_span = CITATION EXACTE copiée-collée du texte source (mêmes caractères),
  contenant la mention du skill. Pas de paraphrase.
- skills = technologies/outils/méthodes LITTÉRALEMENT présents dans le texte.
- sal_min_annual / sal_max_annual : en euros PAR AN (mensuel ×12, journalier ×218,
  horaire ×1820), uniquement si un salaire figure dans le texte.
- languages_required : langues humaines exigées (ex. "anglais"), seulement si explicites."""

_USER_TEMPLATE = "Texte de l'offre :\n---\n{text}\n---\nJSON :"


def compose_offer_text(title: str | None, sal_raw: str | None,
                       snippet: str | None, raw_text: str | None = None) -> str:
    """Concatène les champs texte PROPRES à l'offre (parts non vides, séparées par \\n).

    raw_text est VOLONTAIREMENT IGNORÉ : c'est un chunk de page LISTE WTTJ qui
    contient les cartes des offres voisines — extraire dedans attribue à l'offre
    des skills du voisin (même biais que le fix skills_lexicon). Le paramètre est
    conservé pour compatibilité mais n'entre pas dans la composition.
    Même composition que le jeu doré (cf. data/golden/golden_set.jsonl, ligne _meta).
    """
    return "\n".join(p for p in (title, sal_raw, snippet) if p)


def _get_backend():
    """Backend LLM via import paresseux ; NotImplementedError si indisponible."""
    try:
        from cartoia.agent.llm import get_backend
    except ImportError as exc:  # module d'un autre périmètre, peut-être absent
        raise NotImplementedError(f"cartoia.agent.llm indisponible : {exc}") from exc
    backend = get_backend()
    if backend.name == "none":
        raise NotImplementedError(
            "Aucun backend LLM (ni ANTHROPIC_API_KEY, ni Ollama joignable) : "
            "extraction LLM impossible."
        )
    return backend


def _parse_json_block(text: str) -> dict:
    """Extrait le premier objet JSON d'une réponse LLM (tolère les fences markdown)."""
    cleaned = re.sub(r"```(?:json)?", "", text).strip()
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start == -1 or end <= start:
        raise ValueError(f"Pas d'objet JSON dans la réponse LLM : {text[:200]!r}")
    return json.loads(cleaned[start:end + 1])


def extract(offer_text: str) -> ExtractedOffer:
    """Extraction structurée d'une offre via le backend LLM configuré.

    Lève NotImplementedError si aucun backend, ValueError si la réponse n'est pas
    un JSON valide pour le schéma.
    """
    backend = _get_backend()
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": _USER_TEMPLATE.format(text=offer_text)},
    ]
    out = backend.complete(messages)
    data = _parse_json_block(out["text"])
    return ExtractedOffer.model_validate(data)


def _norm_ws(s: str) -> str:
    """Normalise les espaces (insécables compris) en espaces simples."""
    return re.sub(r"\s+", " ", s).strip()


def verify_spans(extraction: ExtractedOffer, source_text: str) -> dict:
    """Vérifie que chaque evidence_span est un substring exact du texte source.

    Comparaison après normalisation des espaces (insécables → espace simple),
    casse conservée (citation exacte). Retourne
    {n_spans, n_verified, hallucination_rate}.
    """
    src = _norm_ws(source_text)
    n_spans = len(extraction.skills)
    n_verified = sum(
        1 for sk in extraction.skills
        if sk.evidence_span and _norm_ws(sk.evidence_span) in src
    )
    rate = (n_spans - n_verified) / n_spans if n_spans else 0.0
    return {"n_spans": n_spans, "n_verified": n_verified, "hallucination_rate": rate}


def extract_offers(limit: int, family: str | None = None) -> dict:
    """Extrait `limit` offres de la DB via le LLM et stocke les skills VÉRIFIÉS.

    Seuls les skills dont l'evidence_span est vérifié sont insérés (method='llm') —
    les spans non vérifiés sont comptés comme hallucinations et écartés.
    Idempotent par offre : DELETE des lignes method='llm' de l'offre avant insertion.
    """
    conn = get_conn()
    try:
        conn.execute("PRAGMA busy_timeout = 30000")
        # snippet exigé : sans texte propre à l'offre (les WTTJ n'ont qu'un titre),
        # une extraction LLM n'apporterait rien de vérifiable.
        sql = ("SELECT id, title, sal_raw, snippet, raw_text FROM offers"
               " WHERE snippet IS NOT NULL AND snippet != ''")
        params: list = []
        if family:
            sql += " AND family = ?"
            params.append(family)
        sql += " ORDER BY id LIMIT ?"
        params.append(limit)
        offers = conn.execute(sql, params).fetchall()

        report = {"n_offers": len(offers), "n_ok": 0, "n_errors": 0,
                  "n_spans": 0, "n_verified": 0, "skills_inserted": 0}
        for offer in offers:
            text = compose_offer_text(offer["title"], offer["sal_raw"],
                                      offer["snippet"], offer["raw_text"])
            try:
                extraction = extract(text)
            except NotImplementedError:
                raise  # pas de backend : inutile de boucler
            except Exception as exc:  # noqa: BLE001 — erreur réseau/JSON : on continue
                logger.warning("offre %d : extraction échouée (%s)", offer["id"], exc)
                report["n_errors"] += 1
                continue
            spans = verify_spans(extraction, text)
            report["n_ok"] += 1
            report["n_spans"] += spans["n_spans"]
            report["n_verified"] += spans["n_verified"]

            src = _norm_ws(text)
            verified = [sk for sk in extraction.skills
                        if sk.evidence_span and _norm_ws(sk.evidence_span) in src]
            conn.execute("DELETE FROM skills WHERE offer_id = ? AND method = 'llm'",
                         (offer["id"],))
            conn.executemany(
                "INSERT OR IGNORE INTO skills(offer_id, skill, method, evidence)"
                " VALUES (?, ?, 'llm', ?)",
                [(offer["id"], sk.name, sk.evidence_span) for sk in verified],
            )
            report["skills_inserted"] += len(verified)
        conn.commit()
        report["hallucination_rate"] = (
            (report["n_spans"] - report["n_verified"]) / report["n_spans"]
            if report["n_spans"] else 0.0
        )
        return report
    finally:
        conn.close()


def main() -> None:
    """CLI : extraction LLM sur N offres + rapport (taux d'hallucination des spans)."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Extraction structurée LLM → table skills")
    parser.add_argument("--limit", type=int, default=5, help="nombre d'offres à traiter")
    parser.add_argument("--family", default=None,
                        help="filtre famille (DS_ML|IA_GEN|DATA_ENG|BI|DATA_PRODUCT|AUTRE)")
    args = parser.parse_args()
    report = extract_offers(args.limit, args.family)
    logger.info("rapport extraction LLM : %s", json.dumps(report, ensure_ascii=True))


if __name__ == "__main__":
    main()
