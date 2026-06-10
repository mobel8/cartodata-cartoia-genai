"""Fallback déterministe SANS LLM : regex d'intentions FR -> outils -> réponse.

Garantit que la démo fonctionne toujours, même sans clé Anthropic ni Ollama.
answer(question) retourne le même format que react.ask : {answer, steps, sources}.
"""
from __future__ import annotations

import logging
import re
import unicodedata

from cartoia.config import REF_CITY, REF_POINT
from cartoia.db import get_conn
from cartoia.agent.tools import geo_distance, haversine_km, rag_search, salary_stats, sql_query

logger = logging.getLogger(__name__)

GEO_RADIUS_KM = 10.0  # rayon par défaut pour 'offres près de <ville>'
TOP_SKILLS_DEFAULT = 10

# Regex (sur texte normalisé sans accents) -> famille. L'ordre compte :
# libellés longs d'abord ; les préfixes (ex. 'data scien') n'ont pas de \b final.
_FAMILY_PATTERNS: list[tuple[str, str]] = [
    (r"\bdata engineer", "DATA_ENG"),
    (r"\bingenieur (data|donnees)\b", "DATA_ENG"),
    (r"\bdata eng\b", "DATA_ENG"),
    (r"\bdata scien", "DS_ML"),
    (r"\bmachine learning\b", "DS_ML"),
    (r"\bdeep learning\b", "DS_ML"),
    (r"\bmlops\b", "DS_ML"),
    (r"\bia generative\b", "IA_GEN"),
    (r"\bgen ?ai\b", "IA_GEN"),
    (r"\bllm", "IA_GEN"),
    (r"\bnlp\b", "IA_GEN"),
    (r"\bcomputer vision\b", "IA_GEN"),
    (r"\bdata analyst", "BI"),
    (r"\bbusiness intelligence\b", "BI"),
    (r"\bdecisionnel", "BI"),
    (r"\bdataviz\b", "BI"),
    (r"\banalytics engineer", "BI"),
    (r"\bdata product", "DATA_PRODUCT"),
    (r"\bgouvernance\b", "DATA_PRODUCT"),
    (r"\bdata steward", "DATA_PRODUCT"),
    (r"\bbi\b", "BI"),  # mot court en dernier
    (r"\bml\b", "DS_ML"),
]

_CONTRACT_PATTERNS: list[tuple[str, str]] = [
    (r"\balternance\b", "Alternance"),
    (r"\bapprentissage\b", "Alternance"),
    (r"\bcontrat pro\b", "Alternance"),
    (r"\bstag(e|iaire)s?\b", "Stage"),
    (r"\bfreelance\b", "Freelance"),
    (r"\bindependant\b", "Freelance"),
    (r"\binterim\b", "Interim"),
    (r"\bcdd\b", "CDD"),
    (r"\bcdi\b", "CDI"),
    (r"\bv\.i\.e\.?\b", "VIE"),  # 'vie' nu est trop ambigu en français
]

HELP_TEXT = (
    "Mode démo sans LLM : je comprends ces questions (regex) :\n"
    "- « quel est le salaire d'un data engineer (en CDI, à Paris) ? »\n"
    "- « combien d'offres en alternance à Paris ? »\n"
    "- « top 10 compétences en BI »\n"
    "- « offres data science près de Saint-Denis »\n"
    "- « cherche des offres de prompt engineering »\n"
    "Familles connues : DS_ML, IA_GEN, DATA_ENG, BI, DATA_PRODUCT, AUTRE."
)

_CITY_CACHE: dict[str, str] | None = None  # nom normalisé -> city_canon


def _norm(text: str) -> str:
    """minuscule + accents retirés (comparaisons robustes en FR)."""
    nfd = unicodedata.normalize("NFD", text.lower())
    return "".join(c for c in nfd if not unicodedata.combining(c))


def _city_map() -> dict[str, str]:
    """Charge (une fois) la table communes : nom normalisé -> city_canon."""
    global _CITY_CACHE
    if _CITY_CACHE is None:
        conn = get_conn()
        try:
            rows = conn.execute("SELECT city_canon FROM communes").fetchall()
        finally:
            conn.close()
        _CITY_CACHE = {_norm(r["city_canon"]): r["city_canon"] for r in rows}
    return _CITY_CACHE


def _detect_family(q_norm: str) -> str | None:
    """Détecte une famille de métiers dans la question normalisée."""
    for pattern, family in _FAMILY_PATTERNS:
        if re.search(pattern, q_norm):
            return family
    m = re.search(r"\b(ds_ml|ia_gen|data_eng|data_product|autre)\b", q_norm)
    return m.group(1).upper() if m else None


def _detect_contract(q_norm: str) -> str | None:
    """Détecte un type de contrat canon dans la question normalisée."""
    for pattern, contract in _CONTRACT_PATTERNS:
        if re.search(pattern, q_norm):
            return contract
    return None


def _detect_city(q_norm: str) -> str | None:
    """Détecte une commune connue (table communes) dans la question (plus long d'abord)."""
    for name_norm in sorted(_city_map(), key=len, reverse=True):
        if re.search(rf"\b{re.escape(name_norm)}\b", q_norm):
            return _city_map()[name_norm]
    return None


def _label(family: str | None, contract: str | None, city: str | None) -> str:
    """Libellé lisible des filtres détectés."""
    parts = []
    if family:
        parts.append(f"famille {family}")
    if contract:
        parts.append(f"contrat {contract}")
    if city:
        parts.append(f"à {city}")
    return ", ".join(parts) if parts else "toutes offres data/IA confondues"


def _fmt_eur(value: float | int | None) -> str:
    return "?" if value is None else f"{int(value):,} €".replace(",", " ")


# ---------------------------------------------------------------------------
# Intentions
# ---------------------------------------------------------------------------
def _answer_salary(family: str | None, contract: str | None, city: str | None) -> dict:
    stats = salary_stats(family=family, contract=contract, city=city)
    step = {"tool": "salary_stats",
            "arguments": {"family": family, "contract": contract, "city": city}, "ok": True}
    if stats["n"] == 0:
        answer = (
            f"Je ne sais pas : aucune offre avec salaire exploitable pour {_label(family, contract, city)} "
            f"({stats['n_total']} offres correspondantes, 0 avec salaire annualisé)."
        )
        return {"answer": answer, "steps": [step], "sources": []}
    answer = (
        f"Salaire annuel pour {_label(family, contract, city)} : "
        f"médiane {_fmt_eur(stats['p50'])} (p25 {_fmt_eur(stats['p25'])} – p75 {_fmt_eur(stats['p75'])}, "
        f"min {_fmt_eur(stats['min'])}, max {_fmt_eur(stats['max'])}). "
        f"Couverture salariale : {stats['n']} offres avec salaire sur {stats['n_total']} "
        f"offres correspondantes ({stats['coverage_pct']} %), hors doublons cross-site."
    )
    return {"answer": answer, "steps": [step], "sources": []}


def _answer_count(family: str | None, contract: str | None, city: str | None) -> dict:
    where = ["is_twin_dup = 0"]
    if family:
        where.append(f"family = '{family}'")  # valeurs issues de nos listes blanches, pas de l'utilisateur
    if contract:
        where.append(f"contract = '{contract}'")
    if city:
        where.append(f"city_canon = '{city.replace(chr(39), chr(39) * 2)}'")
    sql = f"SELECT COUNT(*) AS n FROM offers WHERE {' AND '.join(where)}"
    rows = sql_query(sql)
    n = rows[0]["n"] if rows else 0
    step = {"tool": "sql_query", "arguments": {"sql": sql}, "ok": True}
    answer = (
        f"{n} offres pour {_label(family, contract, city)} "
        f"(hors doublons cross-site, base 2171 WTTJ + 5752 Indeed)."
    )
    return {"answer": answer, "steps": [step], "sources": []}


def _answer_top_skills(q_norm: str, family: str | None) -> dict:
    m = re.search(r"top\s*(\d+)", q_norm)
    k = int(m.group(1)) if m else TOP_SKILLS_DEFAULT
    k = max(1, min(k, 50))
    fam_clause = f"AND o.family = '{family}' " if family else ""
    sql = (
        "SELECT s.skill, COUNT(DISTINCT s.offer_id) AS n FROM skills s "
        "JOIN offers o ON o.id = s.offer_id "
        f"WHERE o.is_twin_dup = 0 {fam_clause}"
        f"GROUP BY s.skill ORDER BY n DESC LIMIT {k}"
    )
    rows = sql_query(sql)
    step = {"tool": "sql_query", "arguments": {"sql": sql}, "ok": True}
    if not rows:
        answer = (
            "Je ne sais pas : aucune compétence extraite pour ces critères "
            "(la table skills est peut-être encore vide — lancer l'enrichissement)."
        )
        return {"answer": answer, "steps": [step], "sources": []}
    scope = f"famille {family}" if family else "toutes familles"
    lines = [f"{i}. {r['skill']} ({r['n']} offres)" for i, r in enumerate(rows, start=1)]
    answer = (
        f"Top {len(rows)} compétences ({scope}, hors doublons, extraction lexicon sur le texte des offres) :\n"
        + "\n".join(lines)
    )
    return {"answer": answer, "steps": [step], "sources": []}


def _answer_geo(q_norm: str, family: str | None) -> dict:
    steps: list[dict] = []
    # Cible : texte après 'près de/du', sinon ville détectée n'importe où.
    m = re.search(r"(?:pres|autour|a cote|a proximite)\s+d[eu']?\s*(?:la\s|le\s|l')?([a-z' \-]+)", q_norm)
    candidate = m.group(1).strip(" ?!.") if m else ""
    target_name, target_lat, target_lon = None, None, None

    # « près de chez moi / autour de moi / près d'ici » → point de référence (config).
    if re.search(r"pres de chez moi|autour de moi|pres d.ici", q_norm):
        target_name, (target_lat, target_lon) = REF_CITY, REF_POINT
    else:
        city = (_detect_city(_norm(candidate)) if candidate else None) or _detect_city(q_norm)
        if city:
            geo = geo_distance(city)
            steps.append({"tool": "geo_distance", "arguments": {"city": city}, "ok": "error" not in geo})
            if geo.get("lat") is not None:
                target_name, target_lat, target_lon = geo["city"], geo["lat"], geo["lon"]
        if target_name is None:
            # Ville introuvable en table (ou non géocodée) : repli sur le point
            # de référence configurable (config.REF_CITY / config.REF_POINT).
            target_name, (target_lat, target_lon) = REF_CITY, REF_POINT

    # Communes dans le rayon (308 communes géocodées : calcul en Python trivial).
    conn = get_conn()
    try:
        communes = conn.execute(
            "SELECT city_canon, lat, lon FROM communes WHERE lat IS NOT NULL AND lon IS NOT NULL"
        ).fetchall()
    finally:
        conn.close()
    nearby = [
        r["city_canon"] for r in communes
        if haversine_km(r["lat"], r["lon"], target_lat, target_lon) <= GEO_RADIUS_KM
    ]
    if target_name not in nearby:
        nearby.append(target_name)

    in_list = ", ".join("'" + c.replace("'", "''") + "'" for c in nearby)
    fam_clause = f"AND family = '{family}' " if family else ""
    sql_count = (
        f"SELECT COUNT(*) AS n FROM offers WHERE is_twin_dup = 0 {fam_clause}"
        f"AND city_canon IN ({in_list})"
    )
    n = sql_query(sql_count)[0]["n"]
    steps.append({"tool": "sql_query", "arguments": {"sql": sql_count}, "ok": True})

    sql_ex = (
        f"SELECT title, company, city_canon, url FROM offers WHERE is_twin_dup = 0 {fam_clause}"
        f"AND city_canon IN ({in_list}) ORDER BY date_posted DESC LIMIT 5"
    )
    examples = sql_query(sql_ex)
    steps.append({"tool": "sql_query", "arguments": {"sql": sql_ex}, "ok": True})

    scope = f" (famille {family})" if family else ""
    lines = [
        f"- {e['title']} — {e['company'] or '?'} ({e['city_canon']}) : {e['url']}"
        for e in examples
    ]
    answer = (
        f"{n} offres{scope} dans un rayon de {GEO_RADIUS_KM:.0f} km autour de {target_name} "
        f"({len(nearby)} communes géocodées dans le rayon), hors doublons cross-site."
        + ("\nExemples :\n" + "\n".join(lines) if lines else "")
    )
    return {"answer": answer, "steps": steps, "sources": [e["url"] for e in examples]}


def _answer_search(question: str) -> dict:
    q_clean = re.sub(
        r"^\s*(cherche[rz]?|trouve[rz]?|recherche[rz]?)\s+(moi\s+)?(des?\s+|les?\s+|une?\s+)?(offres?\s+(de\s+|d')?)?",
        "", question.strip(), flags=re.IGNORECASE,
    ).strip(" ?!.")
    step_args = {"query": q_clean or question, "k": 8}
    try:
        results = rag_search(q_clean or question, k=8)
    except RuntimeError as exc:
        return {
            "answer": f"Recherche indisponible : {exc}",
            "steps": [{"tool": "rag_search", "arguments": step_args, "ok": False}],
            "sources": [],
        }
    step = {"tool": "rag_search", "arguments": step_args, "ok": True}
    if not results:
        return {"answer": "Aucune offre trouvée pour cette recherche.", "steps": [step], "sources": []}
    lines = [
        f"- {r['title']} — {r['company'] or '?'} ({r['city'] or '?'}) : {r['url']}"
        for r in results
    ]
    answer = f"{len(results)} offres trouvées (recherche hybride BM25/RRF) :\n" + "\n".join(lines)
    return {"answer": answer, "steps": [step], "sources": [r["url"] for r in results]}


# ---------------------------------------------------------------------------
# Point d'entrée
# ---------------------------------------------------------------------------
def answer(question: str) -> dict:
    """Route la question vers l'intention détectée. Même format que react.ask()."""
    q_norm = _norm(question)
    family = _detect_family(q_norm)
    contract = _detect_contract(q_norm)
    city = _detect_city(q_norm)

    if re.search(r"(combien|nombre)[^.?!]{0,30}?d.?\s*offres", q_norm):
        return _answer_count(family, contract, city)
    if re.search(r"\bsalaires?\b|combien gagne|remunerations?|\bpaye\b", q_norm):
        return _answer_salary(family, contract, city)
    if re.search(r"top\s*\d*\s*(?:des?\s+|les?\s+)?(competences?|skills?)|competences? les plus", q_norm):
        return _answer_top_skills(q_norm, family)
    if re.search(r"\b(pres|autour|a cote|a proximite)\s+d[eu']?", q_norm):
        return _answer_geo(q_norm, family)
    if re.search(r"^\s*(cherche|trouve|recherche)", q_norm):
        return _answer_search(question)

    return {"answer": HELP_TEXT, "steps": [], "sources": []}


if __name__ == "__main__":
    import json
    import sys

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    question_cli = " ".join(sys.argv[1:]) or "aide"
    print(json.dumps(answer(question_cli), ensure_ascii=False, indent=2))
