"""Backends LLM multi-fournisseurs : anthropic | ollama | none (SPEC §6).

Format de messages neutre (commun aux deux backends) :
    {"role": "system"|"user", "content": str}
    {"role": "assistant", "content": str, "tool_calls": [{"id", "name", "arguments"}]}
    {"role": "tool", "tool_call_id": str, "name": str, "content": str}

Format d'outils neutre (= format natif Anthropic, converti pour Ollama) :
    {"name": str, "description": str, "input_schema": {...}}

complete() retourne toujours : {"text": str, "tool_calls": [{"id", "name", "arguments"}]}.
"""
from __future__ import annotations

import json
import logging
import os
from abc import ABC, abstractmethod

import httpx

from cartoia.config import ANTHROPIC_MODEL, LLM_BACKEND, OLLAMA_MODEL, OLLAMA_URL

logger = logging.getLogger(__name__)

OLLAMA_TIMEOUT = 300.0  # secondes — hermes3 sur CPU est lent
OLLAMA_PING_TIMEOUT = 3.0  # détection rapide de disponibilité


class LLMBackend(ABC):
    """Interface commune à tous les backends LLM."""

    name: str = "abstract"

    @abstractmethod
    def complete(self, messages: list[dict], tools: list[dict] | None = None) -> dict:
        """Une complétion. Retourne {"text": str, "tool_calls": [{"id","name","arguments"}]}."""


class NoneBackend(LLMBackend):
    """Aucun LLM disponible : l'appelant doit basculer sur le router déterministe."""

    name = "none"

    def complete(self, messages: list[dict], tools: list[dict] | None = None) -> dict:
        raise RuntimeError(
            "Aucun backend LLM disponible (ni ANTHROPIC_API_KEY, ni Ollama joignable). "
            "Utiliser cartoia.agent.router.answer()."
        )


class AnthropicBackend(LLMBackend):
    """Backend API Anthropic (tool use natif), modèle config.ANTHROPIC_MODEL."""

    name = "anthropic"

    def __init__(self, model: str = ANTHROPIC_MODEL) -> None:
        import anthropic  # import local : le backend n'est construit que si la clé existe

        self._client = anthropic.Anthropic()
        self.model = model

    def complete(self, messages: list[dict], tools: list[dict] | None = None) -> dict:
        system, anth_messages = self._convert_messages(messages)
        kwargs: dict = {
            "model": self.model,
            "max_tokens": 1024,
            "messages": anth_messages,
        }
        if system:
            kwargs["system"] = system
        if tools:
            kwargs["tools"] = tools  # format neutre = format natif Anthropic
        resp = self._client.messages.create(**kwargs)

        text = "".join(b.text for b in resp.content if b.type == "text")
        tool_calls = [
            {"id": b.id, "name": b.name, "arguments": dict(b.input)}
            for b in resp.content
            if b.type == "tool_use"
        ]
        return {"text": text, "tool_calls": tool_calls}

    @staticmethod
    def _convert_messages(messages: list[dict]) -> tuple[str, list[dict]]:
        """Format neutre -> (system, messages Anthropic avec blocs tool_use/tool_result)."""
        system_parts: list[str] = []
        out: list[dict] = []
        for m in messages:
            role = m["role"]
            if role == "system":
                system_parts.append(m["content"])
            elif role == "user":
                out.append({"role": "user", "content": m["content"]})
            elif role == "assistant":
                blocks: list[dict] = []
                if m.get("content"):
                    blocks.append({"type": "text", "text": m["content"]})
                for tc in m.get("tool_calls") or []:
                    blocks.append({
                        "type": "tool_use",
                        "id": tc["id"],
                        "name": tc["name"],
                        "input": tc["arguments"],
                    })
                out.append({"role": "assistant", "content": blocks or m.get("content", "")})
            elif role == "tool":
                block = {
                    "type": "tool_result",
                    "tool_use_id": m["tool_call_id"],
                    "content": m["content"],
                }
                # Regroupe les résultats consécutifs dans le même message user.
                if out and out[-1]["role"] == "user" and isinstance(out[-1]["content"], list):
                    out[-1]["content"].append(block)
                else:
                    out.append({"role": "user", "content": [block]})
        return "\n".join(system_parts), out


class OllamaBackend(LLMBackend):
    """Backend Ollama local via POST /api/chat (function calling natif, ex. hermes3)."""

    name = "ollama"

    def __init__(self, model: str = OLLAMA_MODEL, url: str = OLLAMA_URL) -> None:
        self.model = model
        self.url = url.rstrip("/")

    def complete(self, messages: list[dict], tools: list[dict] | None = None) -> dict:
        payload: dict = {
            "model": self.model,
            "messages": self._convert_messages(messages),
            "stream": False,
        }
        if tools:
            payload["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": t["name"],
                        "description": t["description"],
                        "parameters": t["input_schema"],
                    },
                }
                for t in tools
            ]
        resp = httpx.post(f"{self.url}/api/chat", json=payload, timeout=OLLAMA_TIMEOUT)
        resp.raise_for_status()
        msg = resp.json().get("message", {})

        tool_calls = []
        for i, tc in enumerate(msg.get("tool_calls") or []):
            fn = tc.get("function", {})
            args = fn.get("arguments") or {}
            if isinstance(args, str):  # certains modèles renvoient une chaîne JSON
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {}
            tool_calls.append({"id": f"call_{i}", "name": fn.get("name", ""), "arguments": args})
        return {"text": msg.get("content", "") or "", "tool_calls": tool_calls}

    @staticmethod
    def _convert_messages(messages: list[dict]) -> list[dict]:
        """Format neutre -> format /api/chat d'Ollama."""
        out: list[dict] = []
        for m in messages:
            if m["role"] == "assistant" and m.get("tool_calls"):
                out.append({
                    "role": "assistant",
                    "content": m.get("content", "") or "",
                    "tool_calls": [
                        {"function": {"name": tc["name"], "arguments": tc["arguments"]}}
                        for tc in m["tool_calls"]
                    ],
                })
            elif m["role"] == "tool":
                out.append({"role": "tool", "content": m["content"]})
            else:
                out.append({"role": m["role"], "content": m["content"]})
        return out


def _ollama_reachable(url: str = OLLAMA_URL) -> bool:
    """True si GET /api/tags répond (Ollama tourne en local)."""
    try:
        r = httpx.get(f"{url.rstrip('/')}/api/tags", timeout=OLLAMA_PING_TIMEOUT)
        return r.status_code == 200
    except httpx.HTTPError:
        return False


def get_backend() -> LLMBackend:
    """Choisit le backend selon config.LLM_BACKEND (SPEC §6).

    auto : ANTHROPIC_API_KEY présent -> anthropic ; sinon Ollama joignable -> ollama ;
    sinon none (le router déterministe prend le relais).
    """
    choice = LLM_BACKEND
    if choice == "anthropic":
        return AnthropicBackend()
    if choice == "ollama":
        return OllamaBackend()
    if choice == "none":
        return NoneBackend()

    # auto-détection
    if os.environ.get("ANTHROPIC_API_KEY"):
        try:
            return AnthropicBackend()
        except Exception as exc:  # noqa: BLE001 — sdk absent/cassé : on dégrade
            logger.warning("Backend anthropic indisponible (%s), essai Ollama.", exc)
    if _ollama_reachable():
        return OllamaBackend()
    logger.info("Aucun LLM détecté : backend 'none' (router déterministe).")
    return NoneBackend()
