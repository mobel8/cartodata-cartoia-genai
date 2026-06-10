"""Parsing salaire FR — texte libre Indeed + champs structurés WTTJ + annualisation.

Règles SPEC §5.1/§5.2. Tout salaire non reconnu ou aberrant → valeurs NULL,
jamais de valeur inventée (règle anti-hallucination).
"""
from __future__ import annotations

import logging
import re

from cartoia.config import ANNUALIZE, SAL_ANNUAL_MAX, SAL_ANNUAL_MIN

logger = logging.getLogger(__name__)

# Nombre FR : milliers séparés par espace / insécable ( ,  ), virgule décimale.
_NUM = r"(?:\d{1,3}(?:[   ]\d{3})+|\d+)(?:,\d+)?"
# Périodes rencontrées dans les chaînes Indeed (apostrophe droite ou typographique).
_PERIOD = r"(par an|par mois|par jour|par semaine|par heure|de l['’]heure)"

# Formats §5.1 — l'ordre compte : fourchette avant valeur seule.
_RE_RANGE = re.compile(rf"de\s*({_NUM})\s*€\s*à\s*({_NUM})\s*€\s*{_PERIOD}", re.IGNORECASE)
_RE_FROM = re.compile(rf"à\s*partir\s*de\s*({_NUM})\s*€\s*{_PERIOD}", re.IGNORECASE)
_RE_UPTO = re.compile(rf"jusqu['’]à\s*({_NUM})\s*€\s*{_PERIOD}", re.IGNORECASE)
_RE_SINGLE = re.compile(rf"({_NUM})\s*€\s*{_PERIOD}", re.IGNORECASE)

_PERIOD_MAP = {
    "par an": "yearly",
    "par mois": "monthly",
    "par jour": "daily",
    "par semaine": "weekly",
    "par heure": "hourly",
    "de l'heure": "hourly",
}


def _to_float(s: str) -> float:
    """Convertit '29 577,01' / '1 823' en float (séparateurs FR)."""
    return float(s.replace(" ", "").replace(" ", "").replace(" ", "").replace(",", "."))


def _norm_period(label: str) -> str | None:
    """Libellé de période ('par an', "de l’heure"…) → clé ANNUALIZE."""
    return _PERIOD_MAP.get(label.lower().replace("’", "'"))


def annualize(
    sal_min: float | None, sal_max: float | None, period: str | None
) -> tuple[float | None, float | None, float | None, bool]:
    """Annualise (min, max) selon la période (clés de config.ANNUALIZE).

    Retourne (min_annual, max_annual, mid_annual, rejected).
    mid = moyenne des bornes disponibles (une seule borne → cette borne).
    Garde-fous §5.2 : mid hors [SAL_ANNUAL_MIN, SAL_ANNUAL_MAX] → rejet (valeurs None).
    Période inconnue ou aucune borne → (None, None, None, False) : pas de parse, pas de rejet.
    """
    factor = ANNUALIZE.get(period or "")
    if factor is None or (sal_min is None and sal_max is None):
        return None, None, None, False
    mn = sal_min * factor if sal_min is not None else None
    mx = sal_max * factor if sal_max is not None else None
    bounds = [v for v in (mn, mx) if v is not None]
    mid = sum(bounds) / len(bounds)
    if mid < SAL_ANNUAL_MIN or mid > SAL_ANNUAL_MAX:
        return None, None, None, True
    return mn, mx, mid, False


def _result(
    mn: float | None, mx: float | None, mid: float | None, method: str | None, period: str | None
) -> dict:
    return {
        "sal_min_annual": mn,
        "sal_max_annual": mx,
        "sal_mid_annual": mid,
        "method": method,
        "period": period,
    }


def parse_salary(text: str | None) -> dict | None:
    """Parse une chaîne salaire Indeed FR (§5.1) → dict annualisé ou None.

    Formats : 'De X € à Y € par an', 'À partir de X €…', "Jusqu'à X €…", 'X € par an'.
    Retour : {sal_min_annual, sal_max_annual, sal_mid_annual, method, period}
    avec method ∈ {'indeed_regex', 'rejected'} ; None si rien de reconnu.
    """
    if not text:
        return None
    mn: float | None = None
    mx: float | None = None
    label: str | None = None
    m = _RE_RANGE.search(text)
    if m:
        mn, mx, label = _to_float(m.group(1)), _to_float(m.group(2)), m.group(3)
    else:
        m = _RE_FROM.search(text)
        if m:
            mn, label = _to_float(m.group(1)), m.group(2)
        else:
            m = _RE_UPTO.search(text)
            if m:
                mx, label = _to_float(m.group(1)), m.group(2)
            else:
                m = _RE_SINGLE.search(text)
                if m:
                    mn = mx = _to_float(m.group(1))
                    label = m.group(2)
    if label is None:
        return None
    period = _norm_period(label)
    a_min, a_max, a_mid, rejected = annualize(mn, mx, period)
    if rejected:
        return _result(None, None, None, "rejected", period)
    if a_mid is None:
        return None
    return _result(a_min, a_max, a_mid, "indeed_regex", period)


def parse_wttj_salary(sal_min: object, sal_max: object, sal_per: object) -> dict | None:
    """Parse les champs structurés WTTJ (salMin/salMax numériques ou '', salPer).

    salPer ∈ {yearly, monthly, daily} (§5.2) ; période absente/inconnue → None
    (on n'invente pas une période). Retour comme parse_salary, method ∈
    {'wttj_struct', 'rejected'} ou None.
    """
    mn = float(sal_min) if isinstance(sal_min, (int, float)) and not isinstance(sal_min, bool) else None
    mx = float(sal_max) if isinstance(sal_max, (int, float)) and not isinstance(sal_max, bool) else None
    period = sal_per if isinstance(sal_per, str) and sal_per in ANNUALIZE else None
    a_min, a_max, a_mid, rejected = annualize(mn, mx, period)
    if rejected:
        return _result(None, None, None, "rejected", period)
    if a_mid is None:
        return None
    return _result(a_min, a_max, a_mid, "wttj_struct", period)
