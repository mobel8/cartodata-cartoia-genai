"""Famille métier weak-label depuis le titre (SPEC §5.7).

Regex ordonnées, premier match gagne. Insensible à la casse ET aux accents
(le titre est normalisé NFD sans diacritiques avant le match). Toujours présenté
comme weak label — la taxonomie « propre » reste profession_fr (WTTJ).

Micro-ajustement documenté : l'alternative 'data scien' du SPEC est un préfixe
(scientist/science) ; avec la frontière de mot finale du SPEC elle ne matcherait
jamais — on la code 'data scien\\w*'. Les autres alternatives sont reprises verbatim.
"""
from __future__ import annotations

import re
import unicodedata

FAMILIES = ("IA_GEN", "DS_ML", "DATA_ENG", "BI", "DATA_PRODUCT", "AUTRE")

_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("IA_GEN", re.compile(
        r"\b(genai|gen ai|ia g[ée]n[ée]rative|llm|rag|prompt|agent(?:ique)?s? ia"
        r"|nlp|computer vision|vision)\b", re.IGNORECASE)),
    ("DS_ML", re.compile(
        r"\b(data scien\w*|machine learning|ml engineer|ia|intelligence artificielle"
        r"|deep learning|mlops)\b", re.IGNORECASE)),
    ("DATA_ENG", re.compile(
        r"\b(data engineer|ing[ée]nieur (?:data|donn[ée]es)|etl|big data|dataops"
        r"|cloud data)\b", re.IGNORECASE)),
    ("BI", re.compile(
        r"\b(bi|business intelligence|data analyst|d[ée]cisionnel|dataviz|power bi"
        r"|tableau|analytics engineer)\b", re.IGNORECASE)),
    ("DATA_PRODUCT", re.compile(
        r"\b(data (?:product|steward|governance|gouvernance|manager|quality|qualit[ée])"
        r"|master data|mdm)\b", re.IGNORECASE)),
]


def _strip_accents(text: str) -> str:
    """Supprime les diacritiques ('Ingénieur' → 'Ingenieur')."""
    return "".join(c for c in unicodedata.normalize("NFD", text) if unicodedata.category(c) != "Mn")


def family_from_title(title: str) -> str:
    """Titre d'offre → famille weak-label (IA_GEN|DS_ML|DATA_ENG|BI|DATA_PRODUCT|AUTRE)."""
    if not title:
        return "AUTRE"
    text = _strip_accents(title).lower()
    for family, pattern in _PATTERNS:
        if pattern.search(text):
            return family
    return "AUTRE"
