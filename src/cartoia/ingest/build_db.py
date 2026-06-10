"""Consolidation des 4 sources → data/cartoia.db (SPEC §3, §4, §5).

Point d'entrée : python -m cartoia.ingest.build_db

Idempotence : à chaque run la table offers est VIDÉE (DELETE FROM) puis reconstruite,
ainsi que skills (ses lignes référencent des offers.id qui changent au rebuild ; le
module enrich la repeuple). Choix DELETE plutôt que DROP : le DDL reste la propriété
exclusive de cartoia.db (source de vérité, NE PAS MODIFIER).

Particularités des sources (vérifiées sur disque) :
- indeed-catinfo.json : OBJET {jk: offre}, pas un tableau.
- cross-site.json : {byUrl: {url: {otherSite, otherUrl, ...}}}.
- catalogue-raw*.json : tableaux [{url, text}] ; certains fichiers sont DOUBLEMENT
  encodés (chaîne JSON contenant un tableau JSON) ; les fichiers tardifs (mtime)
  écrasent les anciens pour une même url. WTTJ uniquement.
- 7 offres WTTJ en status 404 ne contiennent que {url, status} : title='' (NOT NULL),
  tous les autres champs NULL — on n'invente rien.
"""
from __future__ import annotations

import glob
import json
import logging
from collections import Counter
from datetime import date, datetime, timezone
from pathlib import Path

from cartoia.config import (
    CATALOGUE_RAW_GLOB,
    CROSS_SITE_JSON,
    DB_PATH,
    INDEED_JSON,
    WTTJ_JSON,
)
from cartoia.db import init_db
from cartoia.ingest.dates import parse_relative_date
from cartoia.ingest.salary import parse_salary, parse_wttj_salary
from cartoia.ingest.triage import family_from_title

logger = logging.getLogger(__name__)

# §5.5 — WTTJ remoteRaw → canon ('unknown' et absent → NULL).
REMOTE_WTTJ = {"no": "sur_site", "punctual": "occasionnel", "partial": "partiel", "fulltime": "total"}

# §5.4 — Indeed jobTypes → canon (Temps plein / Temps partiel seuls → NULL).
CONTRACT_INDEED = {
    "CDI": "CDI",
    "CDD": "CDD",
    "Stage": "Stage",
    "Alternance": "Alternance",
    "Contrat pro": "Alternance",
    "Apprentissage": "Alternance",
    "Indépendant / freelance": "Freelance",
    "Intérim": "Interim",
}

COLUMNS = (
    "source", "source_id", "url", "apply_url", "title", "company", "contract",
    "contract_raw", "remote", "city", "city_canon", "date_posted", "date_precision",
    "exp_level", "edu_level", "profession_fr", "family", "sal_raw", "sal_min_annual",
    "sal_max_annual", "sal_mid_annual", "sal_parse_method", "snippet", "raw_text",
    "kw", "ats", "status", "sponsored", "twin_url", "is_twin_dup",
)
_INSERT = f"INSERT INTO offers ({', '.join(COLUMNS)}) VALUES ({', '.join('?' * len(COLUMNS))})"


def _load_json(path: Path | str) -> object:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _canon_city(city: object) -> str | None:
    """Ville → city_canon : trim + espaces normalisés ; casse Titre appliquée
    uniquement si la casse source est dégénérée (tout minuscule / tout majuscule),
    pour ne pas corrompre 'Issy-les-Moulineaux' ou 'La Défense'."""
    if not city or not isinstance(city, str):
        return None
    s = " ".join(city.split())
    if not s:
        return None
    if s.islower() or s.isupper():
        s = s.title()
    return s


def _contract_indeed(job_types: list[str] | None) -> tuple[str | None, str | None]:
    """jobTypes Indeed → (contrat canon ou None, contract_raw joint par '|')."""
    if not job_types:
        return None, None
    raw = "|".join(job_types)
    for jt in job_types:
        canon = CONTRACT_INDEED.get(jt)
        if canon:
            return canon, raw
    return None, raw  # 'Temps plein'/'Temps partiel' seuls → NULL


def _load_catalogue_raw() -> dict[str, str]:
    """catalogue-raw*.json → {url: text}, fichiers triés par mtime croissant
    (les plus récents écrasent), double décodage JSON si nécessaire."""
    chunks: dict[str, str] = {}
    files = sorted(glob.glob(CATALOGUE_RAW_GLOB), key=lambda p: Path(p).stat().st_mtime)
    for path in files:
        data = _load_json(path)
        if isinstance(data, str):  # fichier doublement encodé
            data = json.loads(data)
        for item in data:
            url, text = item.get("url"), item.get("text")
            if url and text:
                chunks[url] = text
    logger.info("catalogue-raw: %d fichiers, %d urls distinctes", len(files), len(chunks))
    return chunks


def _wttj_row(o: dict, raw_map: dict[str, str]) -> tuple:
    """Offre WTTJ (catinfo2.json) → tuple pour INSERT."""
    sal = parse_wttj_salary(o.get("salMin"), o.get("salMax"), o.get("salPer"))
    has_sal = o.get("salMin") not in ("", None) or o.get("salMax") not in ("", None)
    sal_raw = (
        f"salMin={o.get('salMin')};salMax={o.get('salMax')};salPer={o.get('salPer')}"
        if has_sal else None
    )
    title = o.get("name") or ""
    prof = (o.get("profession") or {}).get("fr") or None
    iso = o.get("date") or None
    return (
        "wttj", o["url"], o["url"], o.get("applyUrl") or None, title, None,
        o.get("contract") or None, o.get("ctRaw") or None,
        REMOTE_WTTJ.get(o.get("remoteRaw") or ""), o.get("city") or None,
        _canon_city(o.get("city")), iso, "exact" if iso else None,
        o.get("exp") or None, o.get("edu") or None, prof,
        family_from_title(title), sal_raw,
        sal["sal_min_annual"] if sal else None,
        sal["sal_max_annual"] if sal else None,
        sal["sal_mid_annual"] if sal else None,
        sal["method"] if sal else None,
        None, raw_map.get(o["url"]), None, o.get("ats") or None,
        o.get("status"), None, None, 0,
    )


def _indeed_row(o: dict, scan_date: date) -> tuple:
    """Offre Indeed (indeed-catinfo.json) → tuple pour INSERT."""
    sal = parse_salary(o.get("salary"))
    contract, contract_raw = _contract_indeed(o.get("jobTypes"))
    date_posted, precision = parse_relative_date(o.get("date"), scan_date)
    # §5.5 décision figée : Indeed remote=true → 'oui_non_precise', false/absent → NULL.
    remote = "oui_non_precise" if o.get("remote") is True else None
    title = o.get("title") or ""
    return (
        "indeed", o["jk"], o["url"], None, title, o.get("company") or None,
        contract, contract_raw, remote, o.get("city") or None,
        _canon_city(o.get("city")), date_posted, precision, None, None, None,
        family_from_title(title), o.get("salary") or None,
        sal["sal_min_annual"] if sal else None,
        sal["sal_max_annual"] if sal else None,
        sal["sal_mid_annual"] if sal else None,
        sal["method"] if sal else None,
        o.get("snippet") or None, None, o.get("kw") or None, None, None,
        1 if o.get("sponsored") else 0, None, 0,
    )


def _apply_twins(conn) -> dict[str, int]:
    """§5.6 — cross-site.json byUrl : twin_url des deux côtés,
    is_twin_dup=1 côté Indeed uniquement (la WTTJ est la golden record)."""
    by_url = _load_json(CROSS_SITE_JSON)["byUrl"]
    twin_set = dup_set = 0
    for url, info in by_url.items():
        other = info.get("otherUrl")
        if not other:
            continue
        cur = conn.execute("UPDATE offers SET twin_url = ? WHERE url = ?", (other, url))
        twin_set += cur.rowcount
        cur = conn.execute(
            "UPDATE offers SET is_twin_dup = 1 WHERE url = ? AND source = 'indeed'", (url,)
        )
        dup_set += cur.rowcount
    return {"byUrl_entries": len(by_url), "twin_url_set": twin_set, "indeed_dup_marked": dup_set}


def _collect_counts(conn) -> dict:
    """Comptages clés observés (stockés en meta 'build_counts')."""
    def rows(sql: str) -> dict:
        return {str(r[0]): r[1] for r in conn.execute(sql)}

    one = lambda sql: conn.execute(sql).fetchone()[0]  # noqa: E731
    return {
        "total": one("SELECT COUNT(*) FROM offers"),
        "by_source": rows("SELECT source, COUNT(*) FROM offers GROUP BY source"),
        "contracts": rows("SELECT COALESCE(contract,'NULL'), COUNT(*) FROM offers GROUP BY contract"),
        "contracts_wttj": rows(
            "SELECT COALESCE(contract,'NULL'), COUNT(*) FROM offers WHERE source='wttj' GROUP BY contract"),
        "families": rows("SELECT family, COUNT(*) FROM offers GROUP BY family"),
        "remote": rows("SELECT COALESCE(remote,'NULL'), COUNT(*) FROM offers GROUP BY remote"),
        "date_precision": rows(
            "SELECT COALESCE(date_precision,'NULL'), COUNT(*) FROM offers GROUP BY date_precision"),
        "salary_methods": rows(
            "SELECT COALESCE(sal_parse_method,'NULL'), COUNT(*) FROM offers GROUP BY sal_parse_method"),
        "salary_methods_by_source": {
            src: rows(
                "SELECT COALESCE(sal_parse_method,'NULL'), COUNT(*) FROM offers "
                f"WHERE source='{src}' GROUP BY sal_parse_method")
            for src in ("wttj", "indeed")
        },
        "ats": rows("SELECT COALESCE(ats,'NULL'), COUNT(*) FROM offers GROUP BY ats"),
        "wttj_status_200": one("SELECT COUNT(*) FROM offers WHERE source='wttj' AND status=200"),
        "wttj_paris": one(
            "SELECT COUNT(*) FROM offers WHERE source='wttj' AND city_canon='Paris'"),
        "profession_fr_distinct": one(
            "SELECT COUNT(DISTINCT profession_fr) FROM offers WHERE profession_fr IS NOT NULL"),
        "indeed_sal_raw": one(
            "SELECT COUNT(*) FROM offers WHERE source='indeed' AND sal_raw IS NOT NULL"),
        "indeed_snippet": one(
            "SELECT COUNT(*) FROM offers WHERE source='indeed' AND snippet IS NOT NULL"),
        "wttj_raw_text": one(
            "SELECT COUNT(*) FROM offers WHERE source='wttj' AND raw_text IS NOT NULL"),
        "twins": {
            "indeed_dup": one("SELECT COUNT(*) FROM offers WHERE is_twin_dup=1"),
            "wttj_with_twin": one(
                "SELECT COUNT(*) FROM offers WHERE source='wttj' AND twin_url IS NOT NULL"),
            "indeed_with_twin": one(
                "SELECT COUNT(*) FROM offers WHERE source='indeed' AND twin_url IS NOT NULL"),
        },
    }


def _salary_period_counts(wttj: list[dict], indeed: dict[str, dict]) -> dict:
    """Comptage 'période|méthode' des salaires parsés, par source.

    Re-parse léger des seuls champs salaire (déterministe, même code que l'insert) :
    la période n'a pas de colonne dans offers, on la compte ici pour build_counts.
    """
    out: dict[str, dict[str, int]] = {}
    tallies = {
        "wttj": Counter(
            f"{s['period']}|{s['method']}"
            for o in wttj
            if (s := parse_wttj_salary(o.get("salMin"), o.get("salMax"), o.get("salPer")))
        ),
        "indeed": Counter(
            f"{s['period']}|{s['method']}"
            for o in indeed.values()
            if (s := parse_salary(o.get("salary")))
        ),
    }
    for src, counter in tallies.items():
        out[src] = dict(sorted(counter.items()))
    return out


def build(db_path: Path | str = DB_PATH) -> dict:
    """Construit (ou reconstruit) la table offers + meta. Retourne build_counts."""
    for src in (WTTJ_JSON, INDEED_JSON, CROSS_SITE_JSON):
        if not Path(src).exists():
            raise FileNotFoundError(f"Source absente: {src}")

    scan_date = date.fromtimestamp(INDEED_JSON.stat().st_mtime)
    logger.info("scan_date Indeed (mtime) = %s", scan_date)

    raw_map = _load_catalogue_raw()
    wttj = _load_json(WTTJ_JSON)
    indeed = _load_json(INDEED_JSON)
    logger.info("Sources: WTTJ=%d, Indeed=%d", len(wttj), len(indeed))

    conn = init_db(db_path)
    try:
        # Idempotence : skills d'abord (FK vers offers.id), puis offers.
        conn.execute("DELETE FROM skills")
        conn.execute("DELETE FROM offers")
        conn.executemany(_INSERT, (_wttj_row(o, raw_map) for o in wttj))
        conn.executemany(_INSERT, (_indeed_row(o, scan_date) for o in indeed.values()))
        twin_counts = _apply_twins(conn)

        counts = _collect_counts(conn)
        counts["twins"].update(twin_counts)
        counts["salary_by_period"] = _salary_period_counts(wttj, indeed)
        meta = {
            "scan_date_indeed": scan_date.isoformat(),
            "build_ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "build_counts": json.dumps(counts, ensure_ascii=False),
        }
        conn.executemany(
            "INSERT INTO meta (key, value) VALUES (?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            meta.items(),
        )
        conn.commit()
    finally:
        conn.close()
    logger.info("Build OK: %s", json.dumps(counts, ensure_ascii=False, indent=2))
    return counts


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    build()


if __name__ == "__main__":
    main()
