"""LLM clients. Both are free: Ollama runs locally; Groq has a free tier (optional).

Both are asked for JSON-only output (Ollama `format: json`, Groq `response_format: json_object`).
"""
from __future__ import annotations

import time

import requests

from .config import settings


class LLMError(Exception):
    pass


class LLM:
    name: str

    def chat(self, system: str, user: str) -> str: ...


def _post_with_retry(url: str, payload: dict, headers: dict | None = None, retries: int = 2) -> dict:
    last: Exception | None = None
    for attempt in range(retries + 1):
        try:
            r = requests.post(url, json=payload, headers=headers or {}, timeout=settings.llm_timeout_s)
            if r.status_code == 429 or r.status_code >= 500:
                raise LLMError(f"HTTP {r.status_code}: {r.text[:200]}")
            r.raise_for_status()
            return r.json()
        except requests.ConnectionError as exc:
            last = LLMError(f"Cannot reach LLM at {url}. Is it running? ({exc.__class__.__name__})")
        except requests.Timeout:
            last = LLMError(f"LLM timed out after {settings.llm_timeout_s}s")
        except (LLMError, requests.HTTPError, ValueError) as exc:
            last = exc if isinstance(exc, LLMError) else LLMError(str(exc))
        if attempt < retries:
            time.sleep(1.5 * (attempt + 1))
    raise last or LLMError("unknown LLM error")


class OllamaLLM(LLM):
    def __init__(self, model: str | None = None, url: str | None = None):
        self.model = model or settings.ollama_model
        self.url = (url or settings.ollama_url).rstrip("/")
        self.name = f"ollama/{self.model}"

    def chat(self, system: str, user: str) -> str:
        data = _post_with_retry(f"{self.url}/api/chat", {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "format": "json",
            "stream": False,
            "options": {"temperature": settings.llm_temperature, "num_ctx": 8192},
        })
        if "error" in data:
            raise LLMError(data["error"])
        return data.get("message", {}).get("content", "")

    def available(self) -> tuple[bool, str]:
        try:
            r = requests.get(f"{self.url}/api/tags", timeout=3)
            names = [m["name"] for m in r.json().get("models", [])]
            if not any(n == self.model or n.startswith(self.model + ":") or n.split(":")[0] == self.model
                       for n in names):
                return False, f"Ollama is running but model '{self.model}' is not pulled (have: {names or 'none'})."
            return True, "ok"
        except Exception as exc:  # noqa: BLE001
            return False, f"Ollama not reachable at {self.url} ({exc.__class__.__name__})."


class GroqLLM(LLM):
    URL = "https://api.groq.com/openai/v1/chat/completions"

    def __init__(self, model: str | None = None, api_key: str | None = None):
        self.model = model or settings.groq_model
        self.key = api_key or settings.groq_api_key
        self.name = f"groq/{self.model}"
        if not self.key:
            raise LLMError("GROQ_API_KEY is not set.")

    def chat(self, system: str, user: str) -> str:
        data = _post_with_retry(self.URL, {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "temperature": settings.llm_temperature,
            "response_format": {"type": "json_object"},
        }, headers={"Authorization": f"Bearer {self.key}"})
        return data["choices"][0]["message"]["content"]

    def available(self) -> tuple[bool, str]:
        return True, "ok"


def get_llm() -> LLM:
    if settings.llm_provider == "groq":
        return GroqLLM()
    return OllamaLLM()
