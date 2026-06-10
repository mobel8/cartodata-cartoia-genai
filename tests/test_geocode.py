"""Tests géocodage BAN (SPEC §8) — fonctions pures sans réseau, sauf marqueur network."""
import pytest

from cartoia.config import REF_POINT
from cartoia.enrich.geocode import (
    check_reference,
    haversine_km,
    is_idf_insee,
    names_compatible,
    normalize_city_query,
    parse_ban_feature,
)

# --- normalize_city_query -------------------------------------------------------


def test_normalize_simple():
    assert normalize_city_query("Paris") == "Paris"
    assert normalize_city_query("  Paris  ") == "Paris"
    assert normalize_city_query("Vélizy-Villacoublay") == "Vélizy-Villacoublay"


def test_normalize_code_postal_paris():
    assert normalize_city_query("75008 Paris") == "Paris 8e"
    assert normalize_city_query("75001 Paris") == "Paris 1er"
    assert normalize_city_query("75116 Paris") == "Paris 16e"
    # code postal 75 hors plage arrondissement → 'Paris' simple
    assert normalize_city_query("75056 Paris") == "Paris"


def test_normalize_code_postal_autre_ville():
    assert normalize_city_query("92100 Boulogne-Billancourt") == "Boulogne-Billancourt"


def test_normalize_arrondissement_laisse_tel_quel():
    assert normalize_city_query("Paris 15e") == "Paris 15e"
    assert normalize_city_query("Paris 1er") == "Paris 1er"


def test_normalize_saint():
    assert normalize_city_query("St-Denis") == "Saint-Denis"
    assert normalize_city_query("St Denis") == "Saint Denis"
    assert normalize_city_query("Ste-Geneviève-des-Bois") == "Sainte-Geneviève-des-Bois"
    # 'Stains' ne doit PAS devenir 'Saintains'
    assert normalize_city_query("Stains") == "Stains"


def test_normalize_apostrophe_typographique():
    assert normalize_city_query("Saint-Ouen-l’Aumône") == "Saint-Ouen-l'Aumône"


# --- is_idf_insee ----------------------------------------------------------------


def test_is_idf_insee_franciliens():
    for insee in ("75056", "75115", "77181", "78640", "91174", "92062", "93013", "94081", "95572"):
        assert is_idf_insee(insee), insee


def test_is_idf_insee_hors_idf():
    for insee in ("69123", "41226", "89162", "2A004", "27681"):
        assert not is_idf_insee(insee), insee


def test_is_idf_insee_degenere():
    assert not is_idf_insee(None)
    assert not is_idf_insee("")
    assert not is_idf_insee("7")


# --- names_compatible -------------------------------------------------------------


def test_names_compatible_prefixe():
    assert names_compatible("Saint-Ouen", "Saint-Ouen-sur-Seine")
    assert names_compatible("Évry", "Évry-Courcouronnes")
    assert names_compatible("Corbeil", "Corbeil-Essonnes")
    assert names_compatible("Le Chesnay", "Le Chesnay-Rocquencourt")


def test_names_compatible_rejets():
    assert not names_compatible("Vernon", "Vernou-la-Celle-sur-Seine")
    assert not names_compatible("Lyon", "Meudon")
    assert not names_compatible("", "Paris")


# --- parse_ban_feature ------------------------------------------------------------


def test_parse_ban_feature():
    feature = {
        "type": "Feature",
        "geometry": {"type": "Point", "coordinates": [2.347, 48.859]},
        "properties": {"label": "Paris", "score": 0.948, "citycode": "75056",
                       "postcode": "75001", "type": "municipality"},
    }
    parsed = parse_ban_feature(feature)
    assert parsed == {"lat": 48.859, "lon": 2.347, "insee": "75056",
                      "dept": "75", "score": 0.948, "label": "Paris"}


def test_parse_ban_feature_incomplet():
    parsed = parse_ban_feature({"properties": {}, "geometry": {}})
    assert parsed["lat"] is None and parsed["lon"] is None
    assert parsed["insee"] is None and parsed["dept"] is None


# --- haversine_km ------------------------------------------------------------------


def test_haversine_point_identique():
    assert haversine_km(*REF_POINT, *REF_POINT) == pytest.approx(0.0)


def test_haversine_un_degre_latitude():
    # 1° de latitude ≈ 111,2 km (constante géométrique, rayon terrestre 6371 km)
    assert haversine_km(48.0, 2.0, 49.0, 2.0) == pytest.approx(111.2, abs=0.5)


# --- check_reference (mock, sans réseau) --------------------------------------------


def test_check_reference_ok():
    cache = {"Paris": {"lat": 48.859, "lon": 2.347, "insee": "75056"}}
    assert check_reference(cache) is True


def test_check_reference_absent_ou_non_geocode():
    assert check_reference({}) is None
    assert check_reference({"Paris": {"lat": None, "lon": None}}) is None


# --- réseau (optionnel) ------------------------------------------------------------


@pytest.mark.network
def test_geocode_paris_reel():
    """Appel BAN réel : Paris doit tomber à < 5 km de config.REF_POINT."""
    import httpx

    from cartoia.enrich.geocode import TIMEOUT_S, geocode_city

    try:
        with httpx.Client(timeout=TIMEOUT_S, follow_redirects=True) as client:
            entry = geocode_city(client, "Paris")
    except httpx.HTTPError as exc:
        pytest.skip(f"réseau indisponible : {exc}")
    assert entry["insee"] == "75056"
    assert haversine_km(entry["lat"], entry["lon"], *REF_POINT) < 5.0
