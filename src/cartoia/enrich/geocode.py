"""Géocodage BAN des communes (city_canon) → table communes (SPEC §4, §8).

Pour chaque city_canon distinct de la table offers, interroge l'API BAN
(config.BAN_URL, q=<ville>, type=municipality, limit=1). Le résultat n'est
conservé que si son code INSEE appartient à l'Île-de-France (75/77/78/91/
92/93/94/95) ; sinon lat/lon restent NULL (anti-hallucination : on n'invente
jamais une coordonnée).

Cas ambigus observés en réel : 'Saint-Ouen' seul renvoie la commune du
Loir-et-Cher (41226), 'Évry' celle de l'Yonne (89162). Un second appel de
secours (limit=10 + biais de proximité lat/lon sur le point de référence,
centre IDF) retient alors
le premier candidat francilien dont le nom est compatible avec la requête
(ex. 'Saint-Ouen-sur-Seine' 93070, 'Évry-Courcouronnes' 91228).

Cache disque : data/reference/communes_geo.json — une relance ne re-géocode
que les villes absentes du cache (les erreurs réseau ne sont pas mises en
cache). Exécution : python -m cartoia.enrich.geocode
"""
from __future__ import annotations

import json
import logging
import math
import re
import time
import unicodedata
from typing import Any

import httpx

from cartoia.config import BAN_URL, REF_POINT, REFERENCE_DIR
from cartoia.db import get_conn

logger = logging.getLogger(__name__)

CACHE_PATH = REFERENCE_DIR / "communes_geo.json"
IDF_DEPTS = ("75", "77", "78", "91", "92", "93", "94", "95")
TIMEOUT_S = 10.0
RETRIES = 3            # nouvelles tentatives après le 1er échec (backoff 1s/2s/4s)
THROTTLE_S = 0.11      # ~9 req/s max (consigne : <= 10 req/s)
MAX_CONSECUTIVE_NETWORK_ERRORS = 5  # coupe-circuit si le réseau est mort

_RE_POSTAL = re.compile(r"^(\d{5})\s+(.+)$")


# --- Fonctions pures (testées sans réseau) -------------------------------------

def strip_accents(text: str) -> str:
    """Retire les accents ('Évry' → 'Evry') pour les comparaisons de noms."""
    nfkd = unicodedata.normalize("NFKD", text)
    return "".join(c for c in nfkd if not unicodedata.combining(c))


def normalize_city_query(city: str) -> str:
    """Normalise un nom de ville avant requête BAN.

    Gère : espaces parasites, apostrophe typographique, 'St-'/'Ste-' → 'Saint-'/
    'Sainte-', code postal en tête ('75008 Paris' → 'Paris 8e', '92100
    Boulogne-Billancourt' → 'Boulogne-Billancourt'). 'Paris 15e'/'Paris 1er'
    sont laissés tels quels (BAN renvoie l'arrondissement-municipalité).
    """
    q = re.sub(r"\s+", " ", city.replace("’", "'")).strip()
    m = _RE_POSTAL.match(q)
    if m:
        postal, rest = m.group(1), m.group(2).strip()
        if postal.startswith("75") and strip_accents(rest).lower() == "paris":
            arr = int(postal) - 75000
            if arr == 116:  # 75116 = second code postal du 16e
                arr = 16
            if 1 <= arr <= 20:
                return "Paris 1er" if arr == 1 else f"Paris {arr}e"
            return "Paris"
        q = rest
    q = re.sub(r"\bSte[-\s]", lambda m: "Sainte" + m.group(0)[-1], q)
    q = re.sub(r"\bSt[-\s]", lambda m: "Saint" + m.group(0)[-1], q)
    return q


def is_idf_insee(insee: str | None) -> bool:
    """True si le code INSEE est francilien (départements 75/77/78/91-95)."""
    if not insee or len(insee) < 2:
        return False
    return insee[:2] in IDF_DEPTS


def names_compatible(query: str, candidate: str) -> bool:
    """True si le nom de commune candidat correspond raisonnablement à la requête.

    Comparaison sans accents ni casse, par préfixe : 'Saint-Ouen' accepte
    'Saint-Ouen-sur-Seine' mais pas 'Vernou-la-Celle' pour 'Vernon'.
    """
    a = strip_accents(query).lower().replace("'", " ").replace("-", " ").strip()
    b = strip_accents(candidate).lower().replace("'", " ").replace("-", " ").strip()
    if not a or not b:
        return False
    return a.startswith(b) or b.startswith(a)


def parse_ban_feature(feature: dict[str, Any]) -> dict[str, Any]:
    """Extrait {lat, lon, insee, dept, score, label} d'une feature GeoJSON BAN."""
    props = feature.get("properties", {})
    lon, lat = feature.get("geometry", {}).get("coordinates", (None, None))
    insee = props.get("citycode")
    return {
        "lat": lat,
        "lon": lon,
        "insee": insee,
        "dept": insee[:2] if insee and len(insee) >= 2 else None,
        "score": props.get("score"),
        "label": props.get("label"),
    }


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Distance haversine en km entre deux points (lat, lon) en degrés."""
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = math.radians(lat2 - lat1), math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


# --- Appels BAN ----------------------------------------------------------------

def _ban_request(client: httpx.Client, query: str, limit: int = 1,
                 near: tuple[float, float] | None = None) -> list[dict[str, Any]]:
    """Appelle BAN (type=municipality) avec throttle et 3 retries + backoff.

    Lève httpx.TransportError si le réseau reste injoignable après retries.
    """
    params: dict[str, Any] = {"q": query, "type": "municipality", "limit": limit}
    if near is not None:  # biais de proximité (lat/lon) pour les noms ambigus
        params["lat"], params["lon"] = near
    last_exc: Exception | None = None
    for attempt in range(RETRIES + 1):
        if attempt:
            time.sleep(2 ** (attempt - 1))  # backoff 1s, 2s, 4s
        time.sleep(THROTTLE_S)
        try:
            resp = client.get(BAN_URL, params=params)
            if resp.status_code >= 500:  # erreur serveur : on retente
                last_exc = httpx.HTTPStatusError(
                    f"BAN HTTP {resp.status_code}", request=resp.request, response=resp)
                continue
            resp.raise_for_status()
            return resp.json().get("features", [])
        except httpx.TransportError as exc:  # DNS/timeout : routeur capricieux
            last_exc = exc
            logger.debug("BAN tentative %d échouée pour %r : %s", attempt + 1, query, exc)
    raise last_exc if last_exc else httpx.TransportError("BAN injoignable")


def geocode_city(client: httpx.Client, city: str) -> dict[str, Any]:
    """Géocode une ville → entrée de cache {lat, lon, insee, dept, score, ...}.

    reason: None (succès IDF) | 'hors_idf' | 'introuvable'. Appel principal
    limit=1 ; si le résultat n'est pas francilien, appel de secours avec
    biais de proximité vers le point de référence (centre IDF, cf. docstring module).
    """
    query = normalize_city_query(city)
    entry: dict[str, Any] = {"lat": None, "lon": None, "insee": None, "dept": None,
                             "score": None, "label": None, "query": query, "reason": None}
    if len(query) < 3:  # BAN exige q >= 3 caractères
        entry["reason"] = "introuvable"
        return entry

    features = _ban_request(client, query, limit=1)
    best = parse_ban_feature(features[0]) if features else None
    if best and is_idf_insee(best["insee"]):
        entry.update(best)
        return entry

    # Secours : candidats proches du point de référence, premier francilien au nom compatible.
    for feature in _ban_request(client, query, limit=10, near=REF_POINT):
        cand = parse_ban_feature(feature)
        if is_idf_insee(cand["insee"]) and names_compatible(query, cand["label"] or ""):
            entry.update(cand)
            logger.info("Secours proximité : %r → %s (%s)", city, cand["label"], cand["insee"])
            return entry

    if best:  # trouvé mais hors IDF → lat/lon NULL, on trace le label trouvé
        entry["reason"] = "hors_idf"
        entry["label"] = best["label"]
        logger.info("Hors IDF : %r → %s (INSEE %s), lat/lon NULL", city, best["label"], best["insee"])
    else:
        entry["reason"] = "introuvable"
        logger.info("Introuvable sur BAN : %r (requête %r)", city, query)
    return entry


# --- Cache + DB ----------------------------------------------------------------

def load_cache() -> dict[str, dict[str, Any]]:
    """Charge le cache JSON (vide si absent)."""
    if CACHE_PATH.exists():
        with open(CACHE_PATH, encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_cache(cache: dict[str, dict[str, Any]]) -> None:
    """Écrit le cache JSON trié (diff git lisibles)."""
    with open(CACHE_PATH, "w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False, indent=2, sort_keys=True)


def get_distinct_cities(conn) -> list[str]:
    """city_canon distincts non vides de la table offers."""
    rows = conn.execute(
        "SELECT DISTINCT city_canon FROM offers "
        "WHERE city_canon IS NOT NULL AND city_canon != '' ORDER BY city_canon").fetchall()
    return [r["city_canon"] for r in rows]


def fill_communes(conn, cities: list[str], cache: dict[str, dict[str, Any]]) -> None:
    """Remplit la table communes (une ligne par city_canon, NULL si non géocodé)."""
    for city in cities:
        e = cache.get(city, {})
        conn.execute(
            "INSERT OR REPLACE INTO communes (city_canon, insee, dept, lat, lon, geocode_score) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (city, e.get("insee"), e.get("dept"), e.get("lat"), e.get("lon"), e.get("score")))
    conn.commit()


def check_reference(cache: dict[str, dict[str, Any]]) -> bool | None:
    """Vérifie que 'Paris' géocodé est à < 5 km de config.REF_POINT."""
    entry = cache.get("Paris")
    if not entry or entry.get("lat") is None:
        return None
    dist = haversine_km(entry["lat"], entry["lon"], *REF_POINT)
    ok = dist < 5.0
    log = logger.info if ok else logger.warning
    log("Contrôle référence : 'Paris' à %.2f km de config.REF_POINT (%s)",
        dist, "OK" if ok else "ÉCART > 5 km")
    return ok


def main() -> dict[str, Any]:
    """Géocode les city_canon manquants, remplit communes, retourne les stats."""
    conn = get_conn()
    conn.execute("PRAGMA busy_timeout = 30000")  # agents en parallèle sur la DB
    cities = get_distinct_cities(conn)
    cache = load_cache()
    missing = [c for c in cities if c not in cache]
    logger.info("%d communes distinctes, %d déjà en cache, %d à géocoder",
                len(cities), len(cities) - len(missing), len(missing))

    network_errors = 0
    consecutive = 0
    with httpx.Client(timeout=TIMEOUT_S, follow_redirects=True,
                      headers={"User-Agent": "CartoIA/0.1 (geocodage communes IDF)"}) as client:
        for i, city in enumerate(missing, 1):
            try:
                cache[city] = geocode_city(client, city)
                consecutive = 0
            except httpx.HTTPError as exc:  # transitoire : PAS mis en cache
                network_errors += 1
                consecutive += 1
                logger.warning("Échec réseau pour %r : %s", city, exc)
                if consecutive >= MAX_CONSECUTIVE_NETWORK_ERRORS:
                    logger.error("Réseau injoignable (%d échecs consécutifs), arrêt du géocodage.",
                                 consecutive)
                    break
            if i % 25 == 0:  # sauvegarde intermédiaire (reprise possible)
                save_cache(cache)
    save_cache(cache)
    fill_communes(conn, cities, cache)

    entries = [cache[c] for c in cities if c in cache]
    stats = {
        "communes_distinctes": len(cities),
        "geocodees_idf": sum(1 for e in entries if e.get("lat") is not None),
        "hors_idf": sum(1 for e in entries if e.get("reason") == "hors_idf"),
        "introuvables": sum(1 for e in entries if e.get("reason") == "introuvable"),
        "echecs_reseau": network_errors,
        "reference_ok": check_reference(cache),
    }
    logger.info("Géocodage terminé : %s", stats)
    conn.close()
    return stats


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    print(json.dumps(main(), ensure_ascii=False, indent=2))
