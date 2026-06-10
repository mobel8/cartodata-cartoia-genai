"""Tests skills_lexicon — vrais/faux positifs en chaînes dures (tournent sans données sources)."""
from __future__ import annotations

import sqlite3

import pytest

from cartoia.config import DB_PATH
from cartoia.enrich.skills_lexicon import EVIDENCE_WINDOW, LEXICON, extract_skills


def _names(text: str) -> set[str]:
    return {skill for skill, _ in extract_skills(text)}


# --- Lexique -----------------------------------------------------------------

def test_taille_lexique():
    # ~180 skills demandés ; on fige une fourchette raisonnable.
    assert 180 <= len(LEXICON) <= 260


def test_ia_ai_ne_sont_pas_des_skills():
    assert "IA" not in LEXICON
    assert "AI" not in LEXICON
    assert _names("Expert IA et AI enthusiast") == set()


# --- Vrais positifs -----------------------------------------------------------

def test_power_bi_dans_titre():
    names = _names("Consultant Power BI senior")
    assert names == {"Power BI"}
    assert "Power Query" not in names


def test_multi_skills_titre():
    assert _names("Data Engineer Python / Spark / Airflow sur AWS") >= {
        "Python", "Spark", "Airflow", "AWS"}


def test_r_mot_isole():
    assert _names("Python, R et SQL") == {"Python", "R", "SQL"}


def test_go_via_golang():
    assert _names("Développeur Go (Golang)") == {"Go"}


def test_sas_majuscule():
    assert "SAS" in _names("Programmation SAS et SQL")


def test_dax_et_power_query():
    assert _names("Modélisation DAX et Power Query") == {"DAX", "Power Query"}


def test_famille_c():
    assert _names("Maîtrise de C, C++ et C#") == {"C", "C++", "C#"}
    # 'C++' seul ne doit pas donner 'C'
    assert _names("Développeur C++") == {"C++"}


def test_tableau_outil():
    assert "Tableau" in _names("Maîtrise de Tableau et Power BI")


def test_excel_majuscule():
    assert _names("Excel avancé (TCD, macros VBA)") == {"Excel", "VBA"}


def test_camembert_sans_bert():
    names = _names("Fine-tuning de CamemBERT")
    assert "CamemBERT" in names and "fine-tuning" in names
    assert "BERT" not in names
    assert "BERT" in _names("Modèles BERT et GPT-4")


def test_transformers_pluriel_seulement():
    assert _names("transformer les données en insights") == set()
    assert _names("Bibliothèque Transformers de Hugging Face") == {
        "transformers", "Hugging Face"}


def test_cicd_et_variantes():
    assert "CI/CD" in _names("pipeline CI/CD sous GitLab")
    assert "CI/CD" in _names("intégration continue et déploiement")


def test_api_rest_ordre_francais():
    assert _names("Conception d'API REST et GraphQL") == {"API", "REST", "GraphQL"}


def test_k8s():
    assert "Kubernetes" in _names("déploiement k8s")


# --- Faux positifs ------------------------------------------------------------

def test_r_dans_r_et_d():
    assert "R" not in _names("Ingénieur R&D data")


def test_go_dans_gouvernance():
    assert "Go" not in _names("Gouvernance des données")


def test_sas_minuscule():
    assert "SAS" not in _names("un sas de sécurité dans la phrase")


def test_dax_ville():
    assert "DAX" not in _names("poste basé à Dax")


def test_tableau_de_bord():
    assert "Tableau" not in _names("construire un tableau de bord")
    assert "Tableau" not in _names("Tableau de bord commercial")


def test_excel_verbe_anglais():
    assert "Excel" not in _names("you will excel in this role")


def test_frontieres_de_mots():
    assert "Java" not in _names("Développeur JavaScript")
    assert "Scala" not in _names("architecture scalable")
    assert "Git" not in _names("digital natives")
    assert "Copilot" not in _names("copilote de la stratégie data")
    assert "REST" not in _names("the rest of the team")


def test_spark_minuscule_verbe():
    assert "Spark" not in _names("spark your career")


def test_c_est_apostrophes():
    # « C'est » (droite et typographique) n'est pas le langage C.
    assert "C" not in _names("C'est une équipe data ambitieuse")
    assert "C" not in _names("C’est pourquoi nous recrutons")


def test_sigle_strict_fin_de_texte_tronquee():
    # Un sigle strict en toute fin de texte = artefact de troncature (raw_text coupé).
    assert "C" not in _names("105 collaborateurs Tech C")
    assert "C" not in _names("105 collaborateurs Tech C  ")
    # … mais reste détecté quand le texte continue.
    assert "C" in _names("Maîtrise de C, ainsi que Python")


def test_entite_html_collee():
    assert "C" not in _names("alignment with A&amp;C data")


def test_c_ellipse_tronquee():
    assert "C" not in _names("aussi bien individuellement que collectivement. C… la suite")


def test_go_expressions_business():
    assert "Go" not in _names("Junior Go to Market Specialist — Digital")
    assert "Go" not in _names("pour le Go Live prévu en septembre 2026.")
    assert "Go" in _names("expérience en Go, Java et Python appréciée")


# --- Evidence -----------------------------------------------------------------

def test_evidence_substring_exact():
    text = ("Nous cherchons un Data Engineer maîtrisant Python, Spark et Airflow "
            "sur AWS, avec Docker et Kubernetes en production.")
    result = extract_skills(text)
    assert result
    for _skill, evidence in result:
        assert evidence in text


def test_evidence_fenetre_40():
    text = "x" * 100 + " Python " + "y" * 100
    result = dict(extract_skills(text))
    evidence = result["Python"]
    # ±40 caractères autour du span 'Python' (6 caractères)
    assert len(evidence) == 6 + 2 * EVIDENCE_WINDOW
    assert "Python" in evidence and evidence in text


def test_dedup_par_skill():
    skills = [s for s, _ in extract_skills("Python python PYTHON")]
    assert skills == ["Python"]


# --- Cohérence DB (skip si la base n'existe pas, ex. CI) -----------------------

needs_db = pytest.mark.skipif(not DB_PATH.exists(), reason="data/cartoia.db absente (CI)")


@needs_db
def test_db_skills_lexicon_coherente():
    conn = sqlite3.connect(DB_PATH)
    try:
        n_offers = conn.execute("SELECT COUNT(*) FROM offers").fetchone()[0]
        if n_offers == 0:
            pytest.skip("table offers vide")
        n = conn.execute(
            "SELECT COUNT(*) FROM skills WHERE method = 'lexicon'").fetchone()[0]
        assert n > 0, "extraction lexicon non exécutée (python -m cartoia.enrich.skills_lexicon)"
        # Tous les skills insérés appartiennent au lexique, jamais 'IA'/'AI'.
        names = {r[0] for r in conn.execute(
            "SELECT DISTINCT skill FROM skills WHERE method = 'lexicon'")}
        assert names <= set(LEXICON)
        n_null_evidence = conn.execute(
            "SELECT COUNT(*) FROM skills WHERE method = 'lexicon' AND evidence IS NULL"
        ).fetchone()[0]
        assert n_null_evidence == 0
    finally:
        conn.close()
