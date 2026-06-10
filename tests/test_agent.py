"""Tests de l'agent : garde-fous sql_query, haversine, router (DB skipif absente)."""
from __future__ import annotations

import pytest

from cartoia.config import DB_PATH
from cartoia.agent.tools import _sanitize_sql, haversine_km

DB_PRESENT = DB_PATH.exists()
needs_db = pytest.mark.skipif(not DB_PRESENT, reason="data/cartoia.db absente (CI sans données)")


# ---------------------------------------------------------------------------
# Garde-fous sql_query (purs, sans DB)
# ---------------------------------------------------------------------------
class TestSanitizeSql:
    def test_drop_table_refuse(self):
        with pytest.raises(ValueError):
            _sanitize_sql("DROP TABLE offers")

    def test_injection_multi_statement_refuse(self):
        with pytest.raises(ValueError):
            _sanitize_sql("SELECT 1; DELETE FROM offers")

    def test_pragma_refuse(self):
        with pytest.raises(ValueError):
            _sanitize_sql("PRAGMA table_info(offers)")

    def test_update_refuse(self):
        with pytest.raises(ValueError):
            _sanitize_sql("UPDATE offers SET title = 'x'")

    def test_insert_dans_select_refuse(self):
        with pytest.raises(ValueError):
            _sanitize_sql("SELECT * FROM offers WHERE title = 'a' UNION INSERT INTO offers VALUES (1)")

    def test_attach_refuse(self):
        with pytest.raises(ValueError):
            _sanitize_sql("ATTACH DATABASE 'x.db' AS x")

    def test_limit_force_si_absent(self):
        assert _sanitize_sql("SELECT title FROM offers").endswith("LIMIT 200")

    def test_limit_existant_conserve(self):
        out = _sanitize_sql("SELECT title FROM offers LIMIT 5")
        assert "LIMIT 5" in out and not out.endswith("LIMIT 200")

    def test_point_virgule_final_tolere(self):
        assert _sanitize_sql("SELECT 1;").startswith("SELECT 1")

    def test_select_minuscules_accepte(self):
        assert _sanitize_sql("select count(*) from offers").endswith("LIMIT 200")


# ---------------------------------------------------------------------------
# Haversine (pur, sans DB)
# ---------------------------------------------------------------------------
class TestHaversine:
    def test_un_degre_de_latitude(self):
        # 1° de latitude ~ 111.19 km partout sur le globe.
        assert haversine_km(48.0, 2.0, 49.0, 2.0) == pytest.approx(111.19, abs=0.5)

    def test_distance_nulle(self):
        assert haversine_km(48.9357, 2.4244, 48.9357, 2.4244) == 0.0

    def test_paris_versailles(self):
        # Centre de Paris (48.8566, 2.3522) <-> Versailles (48.8049, 2.1204) : ~13-18 km.
        d = haversine_km(48.8566, 2.3522, 48.8049, 2.1204)
        assert 10.0 < d < 20.0


# ---------------------------------------------------------------------------
# Outils + router sur la vraie DB (skip en CI)
# ---------------------------------------------------------------------------
@needs_db
class TestToolsAvecDb:
    def test_sql_query_select_simple(self):
        from cartoia.agent.tools import sql_query

        rows = sql_query("SELECT COUNT(*) AS n FROM offers WHERE is_twin_dup = 0")
        assert rows and rows[0]["n"] > 0

    def test_geo_distance_versailles(self):
        from cartoia.agent.tools import geo_distance

        # Distance réelle Versailles <-> REF_POINT (Paris) vérifiée en base : ~17.9 km.
        res = geo_distance("Versailles")
        assert res["km_from_ref"] is not None
        assert 10.0 < res["km_from_ref"] < 25.0

    def test_geo_distance_ville_inconnue(self):
        from cartoia.agent.tools import geo_distance

        res = geo_distance("VilleQuiNexistePas")
        assert res["km_from_ref"] is None
        assert "error" in res

    def test_salary_stats_global(self):
        from cartoia.agent.tools import salary_stats

        stats = salary_stats()
        assert stats["n"] > 0
        assert stats["p25"] <= stats["p50"] <= stats["p75"]
        assert stats["n_total"] >= stats["n"]
        assert 0 < stats["coverage_pct"] <= 100


@needs_db
class TestRouter:
    def test_question_canonique_comptage(self):
        from cartoia.agent.router import answer

        res = answer("combien d'offres en CDI ?")
        assert set(res) == {"answer", "steps", "sources"}
        assert res["steps"], "le router doit avoir appelé au moins un outil"
        assert any(ch.isdigit() for ch in res["answer"])

    def test_comptage_tournure_y_a_t_il(self):
        from cartoia.agent.router import answer

        res = answer("Combien y a-t-il d'offres en CDI ?")
        assert res["steps"], "le router doit reconnaître la tournure « combien y a-t-il »"
        assert any(ch.isdigit() for ch in res["answer"])

    def test_question_salaire_couverture_affichee(self):
        from cartoia.agent.router import answer

        res = answer("quel est le salaire d'un data engineer ?")
        assert "ouverture" in res["answer"] or "je ne sais pas" in res["answer"].lower()

    def test_question_inconnue_renvoie_aide(self):
        from cartoia.agent.router import answer

        res = answer("quelle heure est-il ?")
        assert "je comprends" in res["answer"].lower() or "démo" in res["answer"].lower()


class TestParseTextualToolCall:
    """Récupération d'un appel d'outil émis en JSON texte (petits modèles locaux)."""

    def test_appel_json_recupere(self):
        from cartoia.agent.react import _parse_textual_tool_call

        text = '{"function:  ": "salary_stats", "arguments": {"city": "Paris"}}'
        call = _parse_textual_tool_call(text)
        assert call is not None
        assert call["name"] == "salary_stats"
        assert call["arguments"] == {"city": "Paris"}

    def test_texte_normal_ignore(self):
        from cartoia.agent.react import _parse_textual_tool_call

        assert _parse_textual_tool_call("Il y a 1417 offres en CDI.") is None

    def test_json_sans_outil_connu_ignore(self):
        from cartoia.agent.react import _parse_textual_tool_call

        assert _parse_textual_tool_call('{"resultat": "42", "details": {"a": 1}}') is None


class TestLooksLikeGarbledToolCall:
    """Détection d'une « réponse finale » qui est en fait un appel d'outil raté."""

    def test_balise_tool_response_detectee(self):
        from cartoia.agent.react import _looks_like_garbled_tool_call

        garbage = '<tool_response>\n{ "function: \'salary_stats\', " arguments:\n{"city": "Paris"}\n}'
        assert _looks_like_garbled_tool_call(garbage) is True

    def test_json_corrompu_avec_outil_connu_detecte(self):
        from cartoia.agent.react import _looks_like_garbled_tool_call

        assert _looks_like_garbled_tool_call('{ "function: sql_query", arguments: }') is True

    def test_json_corrompu_avec_prefixe_detecte(self):
        from cartoia.agent.react import _looks_like_garbled_tool_call

        garbage = ')$_\n{ "arguments" : "salary_stats",\n  "name" : "salary_stats"\n}'
        assert _looks_like_garbled_tool_call(garbage) is True

    def test_reponse_normale_ignoree(self):
        from cartoia.agent.react import _looks_like_garbled_tool_call

        assert _looks_like_garbled_tool_call("Il y a 1417 offres en CDI.") is False


def test_get_backend_retourne_un_backend():
    """get_backend() retourne toujours un LLMBackend nommé (réseau facultatif)."""
    from cartoia.agent.llm import LLMBackend, get_backend

    backend = get_backend()
    assert isinstance(backend, LLMBackend)
    assert backend.name in {"anthropic", "ollama", "none"}
