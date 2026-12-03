"""HTTP transports. One per wire format, no provider SDK, so every request can be recorded.

- OpenAICompatTransport: /chat/completions and /embeddings (OpenAI, Gemini's compat endpoint,
  and any hosted open-weight model that speaks the OpenAI wire format).
- GeminiNativeTransport: generateContent. Needed for raw-PDF input (inlineData) and for the
  exact thinking-token accounting (usageMetadata) that the compat route may blur.

API keys are read from the environment at call time and never stored or logged.
"""

from __future__ import annotations

import base64
import os
from pathlib import Path
from typing import Any, Protocol

import httpx

from tender_bench.hashing import sha256_bytes
from tender_bench.llm.types import (
    ChatRequest,
    ChatResponse,
    ContextOverflow,
    EmbedRequest,
    EmbedResponse,
    MissingApiKey,
    PermanentError,
    RawUsage,
    TransientError,
    UnsupportedRequest,
)

GEMINI_OPENAI_BASE = "https://generativelanguage.googleapis.com/v1beta/openai"
GEMINI_NATIVE_BASE = "https://generativelanguage.googleapis.com/v1beta"
DEFAULT_TIMEOUT_S = 300.0


class Transport(Protocol):
    def chat(self, req: ChatRequest) -> ChatResponse: ...

    def embed(self, req: EmbedRequest) -> EmbedResponse: ...


def _api_key(env_name: str | None) -> str:
    if not env_name:
        raise MissingApiKey("no api_key_env configured for this model")
    key = os.environ.get(env_name)
    if not key:
        raise MissingApiKey(f"environment variable {env_name} is not set")
    return key


def _raise_for_status(resp: httpx.Response) -> None:
    code = resp.status_code
    if code < 400:
        return
    body = resp.text[:500]
    if code in (408, 429) or code >= 500:
        ra = resp.headers.get("retry-after")
        try:
            retry_after = float(ra) if ra else None
        except ValueError:
            retry_after = None
        raise TransientError(f"HTTP {code}: {body}", status=code, retry_after=retry_after)
    low = body.lower()
    if code == 400 and (
        "context_length" in low
        or "context length" in low
        or "maximum context" in low
        or "token count exceeds" in low
        or "too many tokens" in low
    ):
        raise ContextOverflow(f"HTTP {code}: {body}", status=code)
    raise PermanentError(f"HTTP {code}: {body}", status=code)


def _post(client: httpx.Client, url: str, headers: dict[str, str], body: dict[str, Any]) -> Any:
    try:
        resp = client.post(url, headers=headers, json=body)
    except httpx.TimeoutException as e:
        raise TransientError(f"timeout: {e}") from e
    except httpx.TransportError as e:
        raise TransientError(f"transport error: {e}") from e
    _raise_for_status(resp)
    return resp.json()


class OpenAICompatTransport:
    def __init__(
        self,
        base_url: str,
        api_key_env: str | None,
        *,
        completion_includes_thinking: bool = True,
        client: httpx.Client | None = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.api_key_env = api_key_env
        self.completion_includes_thinking = completion_includes_thinking
        self._client = client or httpx.Client(timeout=DEFAULT_TIMEOUT_S)

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {_api_key(self.api_key_env)}"}

    def chat(self, req: ChatRequest) -> ChatResponse:
        messages = []
        for m in req.messages:
            content = m.get("content")
            if isinstance(content, list):
                if any(p.get("type") == "file" for p in content):
                    raise UnsupportedRequest(
                        "file parts need the gemini_native transport (raw PDF reference arm)"
                    )
                content = "".join(p.get("text", "") for p in content)
            messages.append({"role": m["role"], "content": content})
        body: dict[str, Any] = {"model": req.model, "messages": messages}
        if req.temperature is not None:
            body["temperature"] = req.temperature
        if req.response_format is not None:
            body["response_format"] = req.response_format
        body.update(req.params)
        data = _post(self._client, f"{self.base_url}/chat/completions", self._headers(), body)
        choice = (data.get("choices") or [{}])[0]
        text = (choice.get("message") or {}).get("content") or ""
        u = data.get("usage") or {}
        details = u.get("completion_tokens_details") or {}
        prompt_details = u.get("prompt_tokens_details") or {}
        usage = RawUsage(
            prompt_tokens=u.get("prompt_tokens"),
            completion_tokens=u.get("completion_tokens"),
            thinking_tokens=details.get("reasoning_tokens"),
            cached_tokens=prompt_details.get("cached_tokens"),
            completion_includes_thinking=self.completion_includes_thinking,
        )
        return ChatResponse(text=text, usage=usage, finish_reason=choice.get("finish_reason"))

    def embed(self, req: EmbedRequest) -> EmbedResponse:
        body = {"model": req.model, "input": req.inputs}
        data = _post(self._client, f"{self.base_url}/embeddings", self._headers(), body)
        rows = sorted(data.get("data") or [], key=lambda r: r.get("index", 0))
        u = data.get("usage") or {}
        tokens = u.get("prompt_tokens", u.get("total_tokens"))
        return EmbedResponse(vectors=[r["embedding"] for r in rows], tokens=tokens)


class GeminiNativeTransport:
    def __init__(
        self,
        api_key_env: str | None,
        base_url: str | None = None,
        *,
        client: httpx.Client | None = None,
    ):
        self.base_url = (base_url or GEMINI_NATIVE_BASE).rstrip("/")
        self.api_key_env = api_key_env
        self._client = client or httpx.Client(timeout=DEFAULT_TIMEOUT_S)

    def chat(self, req: ChatRequest) -> ChatResponse:
        system_parts: list[dict[str, Any]] = []
        contents: list[dict[str, Any]] = []
        for m in req.messages:
            parts = self._parts(m.get("content"))
            if m["role"] == "system":
                system_parts.extend(parts)
            else:
                role = "model" if m["role"] == "assistant" else "user"
                contents.append({"role": role, "parts": parts})
        gen: dict[str, Any] = {}
        if req.temperature is not None:
            gen["temperature"] = req.temperature
        if req.response_format and req.response_format.get("type") == "json_object":
            gen["responseMimeType"] = "application/json"
        gen.update(req.params.get("generation_config", {}))
        body: dict[str, Any] = {"contents": contents}
        if system_parts:
            body["systemInstruction"] = {"parts": system_parts}
        if gen:
            body["generationConfig"] = gen
        url = f"{self.base_url}/models/{req.model}:generateContent"
        headers = {"x-goog-api-key": _api_key(self.api_key_env)}
        data = _post(self._client, url, headers, body)
        cands = data.get("candidates") or []
        cand = cands[0] if cands else {}
        text = "".join(p.get("text", "") for p in (cand.get("content") or {}).get("parts", []))
        um = data.get("usageMetadata") or {}
        usage = RawUsage(
            prompt_tokens=um.get("promptTokenCount"),
            completion_tokens=um.get("candidatesTokenCount"),
            thinking_tokens=um.get("thoughtsTokenCount"),
            cached_tokens=um.get("cachedContentTokenCount"),
            # Native semantics: candidatesTokenCount excludes thinking tokens.
            completion_includes_thinking=False,
        )
        return ChatResponse(text=text, usage=usage, finish_reason=cand.get("finishReason"))

    def embed(self, req: EmbedRequest) -> EmbedResponse:
        raise UnsupportedRequest("embeddings use the openai_compat transport")

    @staticmethod
    def _parts(content: Any) -> list[dict[str, Any]]:
        if isinstance(content, str):
            return [{"text": content}]
        out: list[dict[str, Any]] = []
        for p in content or []:
            if p.get("type") == "file":
                data = Path(p["path"]).read_bytes()
                if sha256_bytes(data) != p["sha256"]:
                    raise PermanentError(f"file {p['path']} changed since the request was built")
                out.append(
                    {
                        "inlineData": {
                            "mimeType": p["mime_type"],
                            "data": base64.b64encode(data).decode("ascii"),
                        }
                    }
                )
            else:
                out.append({"text": p.get("text", "")})
        return out
