"""LLM clients.

* ``openai_compatible`` – any endpoint implementing ``POST {base_url}/chat/completions``
  (OpenAI, many hosted/open-source servers). Uses only the standard library.
* ``echo`` – deterministic offline client for tests and dry runs; it never calls a
  network and answers with the first sentence of the provided context.
"""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any, Protocol

from rwqa.types import Usage


class LLMError(RuntimeError):
    """Readable failure of an LLM call (connection, HTTP status, bad response)."""


@dataclass
class ChatResponse:
    text: str
    usage: Usage


class LLMClient(Protocol):
    model: str

    def chat(self, messages: list[dict[str, str]], temperature: float = 0.0, max_tokens: int = 256) -> ChatResponse: ...


class OpenAICompatibleClient:
    def __init__(
        self,
        model: str,
        base_url: str = "https://api.openai.com/v1",
        api_key_env: str = "GENERATOR_API_KEY",
        timeout_s: float = 60.0,
        max_retries: int = 3,
        extra_body: dict[str, Any] | None = None,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = os.environ.get(api_key_env, "")
        if not self.api_key:
            if urllib.parse.urlparse(self.base_url).hostname in ("localhost", "127.0.0.1", "::1"):
                self.api_key = "none"  # local servers (LM Studio, Ollama) ignore the key
            else:
                raise RuntimeError(f"environment variable {api_key_env} is empty")
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.extra_body = extra_body or {}

    def chat(self, messages: list[dict[str, str]], temperature: float = 0.0, max_tokens: int = 256) -> ChatResponse:
        body = {"model": self.model, "messages": messages, "temperature": temperature, "max_tokens": max_tokens}
        body.update(self.extra_body)
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
            method="POST",
        )
        delay = 2.0
        for attempt in range(self.max_retries + 1):
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                    data = json.loads(resp.read())
                break
            except urllib.error.HTTPError as exc:
                if exc.code in (429, 500, 502, 503, 504) and attempt < self.max_retries:
                    time.sleep(delay)
                    delay *= 2
                    continue
                detail = exc.read().decode(errors="replace")[:300]
                raise LLMError(
                    f"HTTP {exc.code} from {self.base_url} (model '{self.model}'): {detail}"
                ) from exc
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                reason = getattr(exc, "reason", exc)
                raise LLMError(
                    f"cannot reach {self.base_url} (model '{self.model}'): {reason}. "
                    "Check base_url in the candidate/eval config (is it still a placeholder like "
                    "api.example.com?) and that the server is running."
                ) from exc
        try:
            text = data["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"unexpected response from {self.base_url}: {str(data)[:300]}") from exc
        u = data.get("usage") or {}
        return ChatResponse(
            text=text.strip(),
            usage=Usage(self.model, u.get("prompt_tokens", 0), u.get("completion_tokens", 0), 1),
        )


_SENT = re.compile(r"(?<=[.!?])\s+")


class EchoClient:
    """Offline stand-in: returns the first sentence after the 'Context:' marker."""

    def __init__(self, model: str = "echo", **_ignored: Any) -> None:
        # extra keys (base_url, api_key_env) may be inherited via `extends:`
        self.model = model

    def chat(self, messages: list[dict[str, str]], temperature: float = 0.0, max_tokens: int = 256) -> ChatResponse:
        prompt = messages[-1]["content"]
        context = prompt.split("Context:", 1)[-1].strip()
        body = re.sub(r"^\[\d+\][^\n]*\n", "", context)  # drop the first source header
        first = _SENT.split(body.strip(), maxsplit=1)[0] if body.strip() else "I don't know"
        n_in = len(prompt.split())
        return ChatResponse(text=first[:500], usage=Usage(self.model, n_in, len(first.split()), 1))


def build_client(spec: dict[str, Any]) -> LLMClient:
    spec = dict(spec)
    provider = spec.pop("provider", "openai_compatible")
    if provider == "openai_compatible":
        return OpenAICompatibleClient(**spec)
    if provider == "echo":
        return EchoClient(**spec)
    raise ValueError(f"unknown LLM provider '{provider}'")
