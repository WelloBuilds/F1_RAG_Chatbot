"""Talks to the language models. Every real provider (Groq, OpenRouter, Hugging Face, Ollama) uses the same OpenAI-style
'chat completions' request, so one small class covers them all. Uses only the Python standard library.
chat() NEVER raises: any problem becomes an LLMResponse with ok=False."""
import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Dict, List, Optional

from .config import ModelSpec
from .mock_models import MockFailure, latency_of, respond

RETRY_STATUS = (429, 500, 502, 503, 504)       # rate limit / temporary server problems: wait and try again
MAX_RETRIES = 2
THINK_RE = re.compile(r"<think>.*?</think>", re.S | re.I)      # some reasoning models print their thoughts first
_last_call: Dict[str, float] = {}


@dataclass
class LLMResponse:
    ok: bool
    text: str = ""
    kind: str = "ok"                       # "ok" | "no_key" (no API key set) | "error" (the call failed)
    error: str = ""                        # technical detail for the log only
    latency_s: float = 0.0
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    tokens_estimated: bool = False         # True when the provider sent no token counts and we estimated (about 4 characters per token)


def estimate_tokens(text: str) -> int:
    return max(1, round(len(text) / 4))


class OpenAICompatibleProvider:
    def __init__(self, needs_key: bool = True):
        self.needs_key = needs_key

    def chat(self, spec: ModelSpec, messages: List[Dict[str, str]]) -> LLMResponse:
        key = os.environ.get(spec.api_key_env, "").strip() if spec.api_key_env else ""
        if self.needs_key and not key:
            return LLMResponse(False, kind="no_key", error=f"{spec.api_key_env} is not set")
        payload = {"model": spec.model, "messages": messages, "temperature": spec.temperature, "max_tokens": spec.max_tokens}
        headers = {"Content-Type": "application/json", "Accept": "application/json", "User-Agent": "f1-graph-rag/1.0"}
        if key:
            headers["Authorization"] = f"Bearer {key}"
        url = spec.base_url.rstrip("/") + "/chat/completions"
        self._throttle(spec)
        last_error = ""
        for attempt in range(MAX_RETRIES + 1):
            started = time.perf_counter()
            try:
                request = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
                with urllib.request.urlopen(request, timeout=spec.timeout_s) as handle:
                    body = json.loads(handle.read().decode("utf-8"))
                latency = time.perf_counter() - started
                return self._parse(body, messages, latency, key)
            except urllib.error.HTTPError as exc:
                last_error = f"HTTP {exc.code}: {self._clean(exc.read().decode('utf-8', 'replace')[:300], key)}"
                if exc.code in RETRY_STATUS and attempt < MAX_RETRIES:
                    time.sleep(self._wait(exc, attempt))
                    continue
                break
            except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
                last_error = self._clean(f"{type(exc).__name__}: {exc}", key)
                refused = isinstance(getattr(exc, "reason", exc), ConnectionRefusedError)       # nothing is listening (e.g. Ollama not started): retrying is pointless
                if attempt < MAX_RETRIES and not refused:
                    time.sleep(1.5 * (attempt + 1))
                    continue
                break
        return LLMResponse(False, kind="error", error=last_error)

    @staticmethod
    def _parse(body, messages, latency, key) -> LLMResponse:
        try:
            text = THINK_RE.sub("", body["choices"][0]["message"]["content"] or "").strip()
        except (KeyError, IndexError, TypeError):
            return LLMResponse(False, kind="error", error="unexpected response format", latency_s=latency)
        if not text:
            return LLMResponse(False, kind="error", error="empty answer from the model", latency_s=latency)
        usage = body.get("usage") or {}
        tokens_in, tokens_out = usage.get("prompt_tokens"), usage.get("completion_tokens")
        estimated = tokens_in is None or tokens_out is None
        if estimated:
            tokens_in = estimate_tokens("\n".join(m["content"] for m in messages))
            tokens_out = estimate_tokens(text)
        return LLMResponse(True, text, "ok", "", latency, int(tokens_in), int(tokens_out), estimated)

    @staticmethod
    def _wait(exc: urllib.error.HTTPError, attempt: int) -> float:
        try:
            return min(float(exc.headers.get("Retry-After", "")), 30.0)
        except (TypeError, ValueError):
            return 2.0 * (attempt + 1)

    @staticmethod
    def _throttle(spec: ModelSpec) -> None:
        if spec.min_interval_s > 0:
            wait = _last_call.get(spec.id, 0.0) + spec.min_interval_s - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            _last_call[spec.id] = time.monotonic()

    @staticmethod
    def _clean(text: str, key: str) -> str:
        return text.replace(key, "***") if key else text           # a key must never end up in a log


def available_models(spec: ModelSpec) -> List[str]:
    """Model ids the provider says this key can use (GET <base_url>/models). [] if it cannot be asked."""
    key = os.environ.get(spec.api_key_env, "").strip() if spec.api_key_env else ""
    try:
        request = urllib.request.Request(spec.base_url.rstrip("/") + "/models", headers={"Authorization": f"Bearer {key}", "User-Agent": "f1-graph-rag/1.0"})
        with urllib.request.urlopen(request, timeout=20) as handle:
            return sorted(m["id"] for m in json.loads(handle.read().decode("utf-8")).get("data", []))
    except Exception:                                   # noqa: BLE001  (only a convenience for the ping command)
        return []


class MockProvider:
    """Offline test double (see mock_models.py). Latency is the model's fixed fake value; nothing sleeps."""

    def chat(self, spec: ModelSpec, messages: List[Dict[str, str]]) -> LLMResponse:
        prompt = "\n\n".join(m["content"] for m in messages)
        try:
            text = respond(spec.model, prompt)
        except MockFailure as exc:
            return LLMResponse(False, kind="error", error=str(exc), latency_s=latency_of(spec.model))
        return LLMResponse(True, text, "ok", "", latency_of(spec.model), estimate_tokens(prompt), estimate_tokens(text), True)


PROVIDERS = {"groq": OpenAICompatibleProvider(), "openrouter": OpenAICompatibleProvider(), "huggingface": OpenAICompatibleProvider(),
             "ollama": OpenAICompatibleProvider(needs_key=False), "mock": MockProvider()}
