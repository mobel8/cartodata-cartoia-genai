"""Tests parsing salaire (SPEC §5.1/§5.2) — chaînes en dur, sans données sources."""
import pytest

from cartoia.ingest.salary import annualize, parse_salary, parse_wttj_salary


# --- parse_salary (texte libre Indeed) -----------------------------------------

def test_fourchette_annuelle_insecables():
    r = parse_salary("De 45 000 € à 50 000 € par an")
    assert r["sal_min_annual"] == 45000
    assert r["sal_max_annual"] == 50000
    assert r["sal_mid_annual"] == 47500
    assert r["method"] == "indeed_regex"
    assert r["period"] == "yearly"


def test_valeur_seule_annuelle():
    r = parse_salary("70 000 € par an")
    assert (r["sal_min_annual"], r["sal_max_annual"], r["sal_mid_annual"]) == (70000, 70000, 70000)
    assert r["method"] == "indeed_regex"


def test_a_partir_de_min_seul():
    r = parse_salary("À partir de 60 000 € par an")
    assert r["sal_min_annual"] == 60000
    assert r["sal_max_annual"] is None
    assert r["sal_mid_annual"] == 60000


def test_jusqua_max_seul_apostrophe_typographique():
    r = parse_salary("Jusqu’à 55 000 € par an")
    assert r["sal_min_annual"] is None
    assert r["sal_max_annual"] == 55000
    assert r["sal_mid_annual"] == 55000


def test_jusqua_apostrophe_droite_mensuel():
    r = parse_salary("Jusqu'à 2 600 € par mois")
    assert r["sal_max_annual"] == 2600 * 12
    assert r["period"] == "monthly"


def test_mensuel_alternance_virgule_decimale():
    # Cas réel : fourchette alternance — les bas salaires NE sont PAS rejetés.
    r = parse_salary("De 492,22 € à 1 823,03 € par mois")
    assert r["sal_min_annual"] == pytest.approx(5906.64)
    assert r["sal_max_annual"] == pytest.approx(21876.36)
    assert r["method"] == "indeed_regex"


def test_mensuel_valeur_seule():
    r = parse_salary("2 560 € par mois")
    assert r["sal_mid_annual"] == 30720


def test_journalier():
    r = parse_salary("600 € par jour")
    assert r["sal_mid_annual"] == 600 * 218


def test_horaire_de_l_heure():
    r = parse_salary("35 € de l’heure")
    assert r["sal_mid_annual"] == 35 * 1820
    assert r["period"] == "hourly"


def test_horaire_virgule_decimale():
    r = parse_salary("13,50 € de l'heure")
    assert r["sal_mid_annual"] == pytest.approx(13.5 * 1820)


def test_hebdomadaire():
    r = parse_salary("1 000 € par semaine")
    assert r["sal_mid_annual"] == 52000


def test_zero_rejete():
    r = parse_salary("0 € par an")
    assert r["method"] == "rejected"
    assert r["sal_min_annual"] is None
    assert r["sal_max_annual"] is None
    assert r["sal_mid_annual"] is None


def test_aberrant_haut_rejete():
    r = parse_salary("500 000 € par an")
    assert r["method"] == "rejected"


def test_pas_de_salaire():
    assert parse_salary("Temps plein") is None
    assert parse_salary("") is None
    assert parse_salary(None) is None


# --- annualize ------------------------------------------------------------------

def test_annualize_yearly():
    assert annualize(45000, 50000, "yearly") == (45000, 50000, 47500, False)


def test_annualize_monthly_min_seul():
    assert annualize(2000, None, "monthly") == (24000, None, 24000, False)


def test_annualize_sans_bornes_ou_periode():
    assert annualize(None, None, "yearly") == (None, None, None, False)
    assert annualize(1000, 1000, None) == (None, None, None, False)
    assert annualize(1000, 1000, "quinzaine") == (None, None, None, False)


def test_annualize_garde_fous():
    assert annualize(100, 100, "yearly") == (None, None, None, True)        # < 3 000
    assert annualize(500000, None, "yearly") == (None, None, None, True)    # > 400 000
    # Alternance légitime : 492,22 €/mois → 5 906,64 €/an, conservé.
    mn, mx, mid, rejected = annualize(492.22, None, "monthly")
    assert not rejected
    assert mid == pytest.approx(5906.64)


# --- parse_wttj_salary (champs structurés) ---------------------------------------

def test_wttj_struct_yearly():
    r = parse_wttj_salary(45000, 60000, "yearly")
    assert (r["sal_min_annual"], r["sal_max_annual"], r["sal_mid_annual"]) == (45000, 60000, 52500)
    assert r["method"] == "wttj_struct"


def test_wttj_max_seul_chaine_vide():
    r = parse_wttj_salary("", 60000, "yearly")
    assert r["sal_min_annual"] is None
    assert r["sal_max_annual"] == 60000
    assert r["sal_mid_annual"] == 60000


def test_wttj_periode_absente():
    # Valeurs présentes mais salPer vide : on n'invente pas la période → None.
    assert parse_wttj_salary(40000, 50000, "") is None
    assert parse_wttj_salary("", "", "yearly") is None
    assert parse_wttj_salary(None, None, None) is None


def test_wttj_monthly_aberrant_rejete():
    # Cas réel : 38 000–45 000 étiquetés 'monthly' → > 400 000 €/an → rejet.
    r = parse_wttj_salary(38000, 45000, "monthly")
    assert r["method"] == "rejected"
    assert r["sal_mid_annual"] is None
