from __future__ import annotations

import json
import os
from abc import ABC, abstractmethod
from typing import Any, Dict


class LLMClient(ABC):
    """
    Minimal abstraction over an LLM provider that returns JSON-only responses.

    Concrete implementations should enforce (via prompts) that the model returns
    a single JSON object with no surrounding prose.
    """

    @abstractmethod
    def generate_json(self, system_prompt: str, user_prompt: str) -> str:
        """
        Return the model's response as a raw string that SHOULD be JSON.

        The caller is responsible for parsing/validation and any repair loop.
        """
        raise NotImplementedError


class OpenAILLMClient(LLMClient):
    """
    OpenAI ChatCompletion-based implementation.

    Expects OPENAI_API_KEY to be set. Uses gpt-4.1-mini by default, but the
    model can be overridden via the OPENAI_MODEL environment variable.
    """

    def __init__(self, model: str | None = None) -> None:
        import openai

        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY is not set")
        openai.api_key = api_key
        self._openai = openai
        self._model = model or os.getenv("OPENAI_MODEL", "gpt-4.1-mini")

    def generate_json(self, system_prompt: str, user_prompt: str) -> str:
        response = self._openai.ChatCompletion.create(
            model=self._model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.0,
        )
        return response["choices"][0]["message"]["content"]


class AnthropicLLMClient(LLMClient):
    """
    Anthropic Messages API implementation.

    Expects ANTHROPIC_API_KEY to be set. Uses claude-3-5-sonnet by default,
    but the model can be overridden via the ANTHROPIC_MODEL environment
    variable.
    """

    def __init__(self, model: str | None = None) -> None:
        import anthropic

        api_key = os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            raise RuntimeError("ANTHROPIC_API_KEY is not set")
        self._client = anthropic.Anthropic(api_key=api_key)
        self._model = model or os.getenv("ANTHROPIC_MODEL", "claude-3-5-sonnet-latest")

    def generate_json(self, system_prompt: str, user_prompt: str) -> str:
        msg = self._client.messages.create(
            model=self._model,
            max_tokens=2048,
            temperature=0.0,
            system=system_prompt,
            messages=[{"role": "user", "content": user_prompt}],
        )
        # Messages API returns a list of content blocks; we expect a single text block.
        if not msg.content:
            raise RuntimeError("Anthropic response had no content")
        text_blocks = [c.text for c in msg.content if hasattr(c, "text")]
        if not text_blocks:
            raise RuntimeError("Anthropic response had no text content")
        return text_blocks[0]


class OllamaLLMClient(LLMClient):
    """
    Local Ollama API – no API key, free. Requires Ollama installed and a model pulled.

    Example: install from https://ollama.com, then run:
      ollama pull llama3.2
    Set MEMORY_OLLAMA_MODEL=llama3.2 or pass model to __init__.
    """

    def __init__(self, model: str | None = None, base_url: str = "http://localhost:11434") -> None:
        self._model = model or os.getenv("MEMORY_OLLAMA_MODEL", "llama3.2")
        self._base_url = base_url.rstrip("/")

    def generate_json(self, system_prompt: str, user_prompt: str) -> str:
        import requests
        url = f"{self._base_url}/api/chat"
        payload = {
            "model": self._model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
        }
        resp = requests.post(url, json=payload, timeout=120)
        resp.raise_for_status()
        data = resp.json()
        msg = data.get("message") or {}
        return msg.get("content", "")


def get_default_llm() -> LLMClient:
    """
    Factory that selects an LLM provider based on environment.

    - MEMORY_LLM_PROVIDER=openai|anthropic|ollama (default: openai)
    - ollama: no key needed; requires Ollama running locally.
    """
    provider = os.getenv("MEMORY_LLM_PROVIDER", "openai").lower()
    if provider == "anthropic":
        return AnthropicLLMClient()
    if provider == "openai":
        return OpenAILLMClient()
    if provider == "ollama":
        return OllamaLLMClient()
    raise ValueError(f"Unsupported MEMORY_LLM_PROVIDER: {provider}. Use: openai, anthropic, or ollama.")


def extract_json_from_text(text: str) -> str:
    """
    Best-effort extraction of a JSON object from a model response.

    Many models wrap JSON in code fences or add commentary; this helper
    attempts to slice out the first top-level JSON object or array.
    """
    text = text.strip()

    # Quick path: already looks like JSON.
    if (text.startswith("{") and text.endswith("}")) or (
        text.startswith("[") and text.endswith("]")
    ):
        return text

    # Try to find a JSON object.
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        candidate = text[start : end + 1]
        try:
            json.loads(candidate)
            return candidate
        except json.JSONDecodeError:
            pass

    # Try to find a JSON array.
    start = text.find("[")
    end = text.rfind("]")
    if start != -1 and end != -1 and end > start:
        candidate = text[start : end + 1]
        try:
            json.loads(candidate)
            return candidate
        except json.JSONDecodeError:
            pass

    # Give up and return the original; caller will raise.
    return text

