"""Boucle agent CartoIA : LLM + outils (tool use natif Anthropic / Ollama).

ask(question, max_steps=6) -> {answer, steps, sources}.
Backend 'none' -> délégation au router déterministe (la démo marche toujours).
"""
from __future__ import annotations

import json
import logging

from cartoia.agent.llm import get_backend
from cartoia.agent.tools import TOOL_FUNCS, TOOLS_SPEC

logger = logging.getLogger(__name__)

MAX_OBS_CHARS = 4000  # tronque les observations d'outils (contexte limité, hermes3 CPU)

SYSTEM_PROMPT = (
    "Tu es CartoIA, l'observatoire conversationnel du marché de l'emploi data/IA en "
    "Île-de-France, construit sur 2171 offres Welcome to the Jungle et 5752 offres Indeed "
    "scrapées par l'auteur du projet.\n"
    "Tu disposes de 4 outils : sql_query (SELECT sur la base SQLite des offres), rag_search "
    "(recherche texte libre), geo_distance (km depuis le point de référence, Paris par "
    "défaut), salary_stats (stats salaire).\n"
    "Règles absolues :\n"
    "- Réponds UNIQUEMENT à partir des résultats des outils. N'invente JAMAIS un chiffre, "
    "un skill, une coordonnée ou un fait.\n"
    "- Cite tes sources : les URLs des offres utilisées, quand il y en a.\n"
    "- Pour toute statistique de salaire, affiche TOUJOURS la couverture salariale "
    "(n offres avec salaire / n_total offres correspondantes).\n"
    "- Dans tout agrégat SQL, exclus toujours is_twin_dup=1 (doublons cross-site).\n"
    "- Familles (weak labels) : DS_ML, IA_GEN, DATA_ENG, BI, DATA_PRODUCT, AUTRE. "
    "Contrats : CDI, CDD, Stage, Alternance, Freelance, VIE, Interim.\n"
    "- Si les outils ne permettent pas de répondre, dis « je ne sais pas ».\n"
    "Réponds en français, de façon concise."
)


def _run_tool(name: str, arguments: dict) -> dict:
    """Exécute un outil, sans jamais lever : {"ok": bool, "data"|"error": ...}."""
    func = TOOL_FUNCS.get(name)
    if func is None:
        return {"ok": False, "error": f"outil inconnu : {name}"}
    try:
        return {"ok": True, "data": func(**arguments)}
    except TypeError as exc:  # mauvais arguments fournis par le LLM
        return {"ok": False, "error": f"arguments invalides pour {name} : {exc}"}
    except Exception as exc:  # noqa: BLE001 — l'erreur devient une observation pour le LLM
        return {"ok": False, "error": str(exc)}


def _parse_textual_tool_call(text: str) -> dict | None:
    """Récupère un appel d'outil écrit en JSON dans le TEXTE de la réponse.

    Certains petits modèles locaux (ex. hermes3:3b) émettent parfois l'appel
    sous forme de JSON brut au lieu du champ tool_calls natif d'Ollama.
    Conditions strictes : le texte entier est un objet JSON contenant le nom
    d'un outil connu (et au plus un dict d'arguments), sinon None.
    """
    t = text.strip()
    if not (t.startswith("{") and t.endswith("}")):
        return None
    try:
        data = json.loads(t)
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None
    name, arguments = None, None
    for value in data.values():  # clés parfois malformées -> on regarde les valeurs
        if isinstance(value, str) and value.strip() in TOOL_FUNCS:
            name = value.strip()
        elif isinstance(value, dict):
            arguments = value
    if name is None:
        return None
    return {"id": "call_text_0", "name": name, "arguments": arguments or {}}


_TOOL_GARBAGE_MARKERS = ("<tool_call", "<tool_response", "</tool")


def _looks_like_garbled_tool_call(text: str) -> bool:
    """Heuristique : la « réponse finale » est en fait un appel d'outil raté.

    Petits modèles locaux (hermes3:3b) : JSON corrompu ou balises <tool_call>
    dans le texte, irrécupérables par _parse_textual_tool_call. Dans ce cas on
    préfère le repli déterministe plutôt que d'afficher ce texte à l'utilisateur.
    """
    t = text.strip().lower()
    if any(marker in t for marker in _TOOL_GARBAGE_MARKERS):
        return True
    return "{" in t and any(name in t for name in TOOL_FUNCS)


def _extract_urls(data: object) -> list[str]:
    """Collecte les champs 'url' dans une liste de dicts (résultats d'outils)."""
    urls: list[str] = []
    if isinstance(data, list):
        for item in data:
            if isinstance(item, dict) and isinstance(item.get("url"), str):
                urls.append(item["url"])
    return urls


def _observation_text(result: dict) -> str:
    """Sérialise le résultat d'outil pour le LLM (JSON tronqué à MAX_OBS_CHARS)."""
    payload = result["data"] if result["ok"] else {"error": result["error"]}
    text = json.dumps(payload, ensure_ascii=False, default=str)
    if len(text) > MAX_OBS_CHARS:
        text = text[:MAX_OBS_CHARS] + "... [tronqué]"
    return text


def ask(question: str, max_steps: int = 6) -> dict:
    """Pose une question à l'agent. Retourne {answer, steps, sources}.

    max_steps borne le nombre de tours LLM avec outils ; au-delà, une dernière
    complétion sans outils force la réponse finale.
    """
    backend = get_backend()
    if backend.name == "none":
        from cartoia.agent.router import answer as router_answer  # import paresseux

        logger.info("Backend LLM 'none' : délégation au router déterministe.")
        return router_answer(question)

    messages: list[dict] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    steps: list[dict] = []
    sources: list[str] = []

    for _ in range(max_steps):
        result = backend.complete(messages, tools=TOOLS_SPEC)
        if not result["tool_calls"]:
            recovered = _parse_textual_tool_call(result["text"])
            if recovered is None:
                if _looks_like_garbled_tool_call(result["text"]):
                    from cartoia.agent.router import answer as router_answer  # import paresseux

                    logger.warning(
                        "réponse LLM = appel d'outil corrompu, repli sur le router déterministe")
                    fallback = router_answer(question)
                    fallback["steps"] = steps + fallback["steps"]
                    return fallback
                return {"answer": result["text"].strip(), "steps": steps, "sources": _dedup(sources)}
            logger.info("appel d'outil récupéré depuis le texte : %s", recovered["name"])
            result = {"text": "", "tool_calls": [recovered]}

        messages.append({
            "role": "assistant",
            "content": result["text"],
            "tool_calls": result["tool_calls"],
        })
        for tc in result["tool_calls"]:
            obs = _run_tool(tc["name"], tc["arguments"])
            steps.append({"tool": tc["name"], "arguments": tc["arguments"], "ok": obs["ok"]})
            if obs["ok"]:
                sources.extend(_extract_urls(obs["data"]))
            logger.info("outil %s(%s) -> ok=%s", tc["name"], tc["arguments"], obs["ok"])
            messages.append({
                "role": "tool",
                "tool_call_id": tc["id"],
                "name": tc["name"],
                "content": _observation_text(obs),
            })

    # Budget d'étapes épuisé : réponse finale forcée, sans outils.
    messages.append({
        "role": "user",
        "content": "Donne maintenant ta réponse finale avec les informations déjà obtenues, "
                   "ou dis « je ne sais pas ».",
    })
    result = backend.complete(messages, tools=None)
    answer = result["text"].strip() or "je ne sais pas"
    return {"answer": answer, "steps": steps, "sources": _dedup(sources)}


def _dedup(urls: list[str], cap: int = 10) -> list[str]:
    """Déduplique en gardant l'ordre, plafonné à cap URLs."""
    seen: dict[str, None] = {}
    for u in urls:
        if u not in seen:
            seen[u] = None
    return list(seen)[:cap]


if __name__ == "__main__":
    import sys

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    question_cli = " ".join(sys.argv[1:]) or "combien d'offres en CDI ?"
    print(json.dumps(ask(question_cli), ensure_ascii=False, indent=2))
