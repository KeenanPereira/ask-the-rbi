"""A small client for any OpenAI-compatible chat API.

LLM_BASE_URL, LLM_API_KEY and LLM_MODEL pick the provider, so the same code runs
against a local llama.cpp server or a hosted model.
"""
from __future__ import annotations

import json
import os
from typing import Protocol

import httpx


class LLM(Protocol):
    model: str

    def json(self, messages: list[dict], schema: dict) -> tuple[dict, dict]: ...


class ChatLLM:
    def __init__(self, base_url: str | None = None, api_key: str | None = None, model: str | None = None,
                 timeout: float = 600):
        self.base_url = (base_url or os.environ.get("LLM_BASE_URL") or "http://127.0.0.1:8089/v1").rstrip("/")
        self.model = model or os.environ.get("LLM_MODEL") or "phi-3-mini"
        key = api_key or os.environ.get("LLM_API_KEY") or "none"
        self._http = httpx.Client(headers={"Authorization": f"Bearer {key}"}, timeout=timeout)

    def json(self, messages: list[dict], schema: dict) -> tuple[dict, dict]:
        """One reply that follows `schema`, and the token counts. {} if it was not valid JSON."""
        r = self._http.post(
            f"{self.base_url}/chat/completions",
            json={
                "model": self.model,
                "messages": messages,
                "temperature": 0,
                "max_tokens": 120,
                "response_format": {"type": "json_schema", "json_schema": {"name": "answer", "strict": True, "schema": schema}},
            },
        )
        r.raise_for_status()
        body = r.json()
        usage = body.get("usage") or {}
        tokens = {"prompt": usage.get("prompt_tokens", 0), "completion": usage.get("completion_tokens", 0)}
        try:
            reply = json.loads(body["choices"][0]["message"]["content"])
        except (json.JSONDecodeError, KeyError, TypeError):
            reply = {}
        return (reply if isinstance(reply, dict) else {}), tokens
