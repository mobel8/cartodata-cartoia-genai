"""Tests triage famille weak-label (SPEC §5.7) — titres en dur, sans données sources."""
from cartoia.ingest.triage import family_from_title


def test_ia_gen():
    assert family_from_title("LLM Engineer") == "IA_GEN"
    assert family_from_title("Ingénieur IA générative (H/F)") == "IA_GEN"
    assert family_from_title("Computer Vision Engineer") == "IA_GEN"


def test_ia_gen_prioritaire_sur_ds_ml():
    # IA_GEN est testé avant DS_ML : premier match gagne.
    assert family_from_title("Data Scientist NLP") == "IA_GEN"


def test_ds_ml():
    assert family_from_title("Data Scientist Senior (H/F)") == "DS_ML"
    assert family_from_title("Ingénieur Machine Learning") == "DS_ML"
    assert family_from_title("Consultant IA") == "DS_ML"


def test_data_eng():
    assert family_from_title("Data Engineer confirmé") == "DATA_ENG"
    assert family_from_title("Ingénieur données H/F") == "DATA_ENG"
    assert family_from_title("Développeur ETL") == "DATA_ENG"


def test_bi():
    assert family_from_title("Data Analyst junior") == "BI"
    assert family_from_title("Consultant Power BI") == "BI"
    assert family_from_title("Consultant décisionnel") == "BI"


def test_data_product():
    assert family_from_title("Data Product Manager") == "DATA_PRODUCT"
    assert family_from_title("Data Steward (F/H)") == "DATA_PRODUCT"


def test_autre():
    assert family_from_title("Chef de projet MOA") == "AUTRE"
    assert family_from_title("Développeur Python") == "AUTRE"
    assert family_from_title("") == "AUTRE"


def test_insensible_casse_et_accents():
    assert family_from_title("DATA SCIENTIST") == "DS_ML"
    assert family_from_title("ingenieur ia generative") == "IA_GEN"  # sans accents
