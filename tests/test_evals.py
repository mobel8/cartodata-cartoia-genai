"""Tests évals : verify_spans (anti-hallucination), jeu doré, métriques.

Les tests sur chaînes en dur tournent partout (CI comprise) ; les tests sur le
fichier doré réel sont skippés s'il est absent.
"""
from __future__ import annotations

import pytest

from cartoia.enrich.extract_llm import (
    ExtractedOffer,
    SkillEvidence,
    compose_offer_text,
    verify_spans,
)
from cartoia.evals.golden import GOLDEN_PATH, load_golden, validate_golden
from cartoia.evals.metrics import compare

# Texte source avec espace insécable fine (U+202F) et double espace volontaires.
SOURCE = "Data Engineer H/F\nMaîtrise de Python, SQL et  Spark requise."


# --- verify_spans (chaînes en dur) ------------------------------------------------

def test_verify_spans_span_exact_ok():
    ext = ExtractedOffer(
        skills=[SkillEvidence(name="Python", evidence_span="Maîtrise de Python")])
    assert verify_spans(ext, SOURCE) == {
        "n_spans": 1, "n_verified": 1, "hallucination_rate": 0.0}


def test_verify_spans_span_invente_ko():
    ext = ExtractedOffer(skills=[
        SkillEvidence(name="Kubernetes", evidence_span="expertise Kubernetes confirmée")])
    rep = verify_spans(ext, SOURCE)
    assert rep["n_verified"] == 0
    assert rep["hallucination_rate"] == 1.0


def test_verify_spans_espaces_normalises():
    """Span cité avec espaces simples = texte source à espaces insécables/multiples."""
    ext = ExtractedOffer(skills=[
        SkillEvidence(name="SQL", evidence_span="SQL et Spark"),
        SkillEvidence(name="Spark", evidence_span="Python, SQL et Spark requise."),
    ])
    assert verify_spans(ext, SOURCE)["n_verified"] == 2


def test_verify_spans_casse_stricte():
    """La citation doit être exacte : la casse ne se normalise pas."""
    ext = ExtractedOffer(
        skills=[SkillEvidence(name="Python", evidence_span="maîtrise de python")])
    assert verify_spans(ext, SOURCE)["n_verified"] == 0


def test_verify_spans_sans_skill():
    assert verify_spans(ExtractedOffer(), SOURCE) == {
        "n_spans": 0, "n_verified": 0, "hallucination_rate": 0.0}


def test_extracted_offer_seniority_tolerante():
    assert ExtractedOffer.model_validate({"seniority": "Confirmé"}).seniority == "confirme"
    assert ExtractedOffer.model_validate({"seniority": "n/a"}).seniority is None
    assert ExtractedOffer.model_validate({"seniority": None}).seniority is None


def test_compose_offer_text_ignore_les_vides():
    """Parts vides ignorées ; raw_text (chunk de page liste WTTJ) volontairement exclu."""
    assert compose_offer_text("Titre", None, "", "texte") == "Titre"
    assert compose_offer_text("Titre", "40 000 € par an", None, None) == "Titre\n40 000 € par an"


# --- métriques (chaînes en dur) ----------------------------------------------------

def _mini_golden() -> list[dict]:
    return [
        {"offer_id": 1, "source": "indeed", "url": "u1", "input_text": "t1",
         "expected": {"skills": ["Python", "SQL"], "seniority": None,
                      "sal_min_annual": 40000.0, "sal_max_annual": 50000.0}},
        {"offer_id": 2, "source": "wttj", "url": "u2", "input_text": "t2",
         "expected": {"skills": ["Power BI"], "seniority": None,
                      "sal_min_annual": None, "sal_max_annual": None}},
    ]


def test_compare_precision_rappel_f1():
    preds = {1: {"skills": ["python", "Spark"],
                 "sal_min_annual": 40000.0, "sal_max_annual": None}}
    rep = compare(preds, _mini_golden())
    # tp=1 (python), fp=1 (spark), fn=2 (sql + power bi, offre 2 sans prédiction)
    assert rep["skills"] == {"tp": 1, "fp": 1, "fn": 2,
                             "precision": 0.5, "recall": 0.3333, "f1": 0.4}
    # salaire : offre 1 min exact / max raté ; offre 2 None==None des deux côtés
    assert rep["salary"]["exact_min"] == 2
    assert rep["salary"]["exact_max"] == 1
    assert rep["salary"]["exact_both"] == 1
    assert rep["n_pred_missing"] == 1


def test_compare_alias_sklearn():
    golden = [{"offer_id": 1, "source": "indeed", "url": "u", "input_text": "t",
               "expected": {"skills": ["scikit-learn"], "seniority": None,
                            "sal_min_annual": None, "sal_max_annual": None}}]
    preds = {1: {"skills": ["sklearn"], "sal_min_annual": None, "sal_max_annual": None}}
    rep = compare(preds, golden)
    assert rep["skills"]["tp"] == 1
    assert rep["skills"]["fp"] == 0


def test_compare_parfait():
    preds = {1: {"skills": ["SQL", "Python"],
                 "sal_min_annual": 40000.0, "sal_max_annual": 50000.0},
             2: {"skills": ["power bi"], "sal_min_annual": None, "sal_max_annual": None}}
    rep = compare(preds, _mini_golden())
    assert rep["skills"]["f1"] == 1.0
    assert rep["salary"]["exact_both"] == 2


# --- jeu doré réel (skip si absent : CI sans données) -------------------------------

needs_golden = pytest.mark.skipif(
    not GOLDEN_PATH.exists(), reason="golden_set.jsonl absent (CI sans données)")


@needs_golden
def test_golden_valide_et_complet():
    entries = load_golden()
    assert len(entries) == 60
    report = validate_golden(entries)
    assert report["ok"], report["invalid"]
    assert report["n_invalid"] == 0


@needs_golden
def test_golden_mix_salaires():
    """Mix du jeu doré : 15 indeed + 10 wttj avec salaire attendu, 35 sans."""
    entries = load_golden()
    with_sal = [e for e in entries
                if e["expected"]["sal_min_annual"] is not None
                or e["expected"]["sal_max_annual"] is not None]
    assert sum(1 for e in with_sal if e["source"] == "indeed") == 15
    assert sum(1 for e in with_sal if e["source"] == "wttj") == 10
    assert len(entries) - len(with_sal) == 35


@needs_golden
def test_golden_pas_de_meta_dans_les_entrees():
    assert all("_meta" not in e for e in load_golden())
