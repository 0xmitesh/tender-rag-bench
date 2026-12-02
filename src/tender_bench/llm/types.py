"""Neutral request/response types shared by every transport and by the cassette."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from tender_bench.hashing import canonical_json, sha256_text


class LLMError(Exception):
    """Base class for model-call failures."""


class TransientError(LLMError):
    """429 / 5xx / timeout: worth a retry."""

    def __init__(self, message: str, status: int | None = None, retry_after: float | None = None):
        super().__init__(message)
        self.status = status
        self.retry_after = retry_after


class PermanentError(LLMError):
    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


class ContextOverflow(PermanentError):
    """The prompt does not fit the model context. Counted as a failure, never dropped."""


class ReplayMiss(LLMError):
    """Replay mode found no recorded response for the request hash."""


class SpendRefused(LLMError):
    """A guard refused a live call (no explicit spend approval, test run, or budget used up)."""


class BudgetExceeded(SpendRefused):
    pass


class MissingApiKey(LLMError):
    pass


class UnsupportedRequest(PermanentError):
    pass


@dataclass(frozen=True)
class ChatRequest:
    model: str
    messages: list[dict[str, Any]]
    temperature: float | None = None
    response_format: dict[str, Any] | None = None
    params: dict[str, Any] = field(default_factory=dict)

    def canonical(self) -> dict[str, Any]:
        """Hashable form. File parts are reduced to (mime, sha256): the bytes never enter a hash
        or a cassette."""
        msgs: list[dict[str, Any]] = []
        for m in self.messages:
            content = m.get("content")
            if isinstance(content, list):
                parts = []
                for part in content:
                    if part.get("type") == "file":
                        parts.append(
                            {
                                "type": "file",
                                "mime_type": part["mime_type"],
                                "sha256": part["sha256"],
                            }
                        )
                    else:
                        parts.append(part)
                msgs.append({**m, "content": parts})
            else:
                msgs.append(m)
        return {
            "kind": "chat",
            "model": self.model,
            "messages": msgs,
            "temperature": self.temperature,
            "response_format": self.response_format,
            "params": self.params,
        }

    def sha(self) -> str:
        return sha256_text(canonical_json(self.canonical()))


@dataclass(frozen=True)
class EmbedRequest:
    model: str
    inputs: list[str]

    def canonical(self) -> dict[str, Any]:
        return {"kind": "embed", "model": self.model, "inputs": self.inputs}

    def sha(self) -> str:
        return sha256_text(canonical_json(self.canonical()))


@dataclass
class RawUsage:
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    thinking_tokens: int | None = None
    cached_tokens: int | None = None
    # True when completion_tokens already contains the thinking tokens (OpenAI semantics).
    completion_includes_thinking: bool = True

    def to_json(self) -> dict[str, Any]:
        return dict(self.__dict__)


@dataclass
class ChatResponse:
    text: str
    usage: RawUsage
    finish_reason: str | None = None

    def to_json(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "usage": self.usage.to_json(),
            "finish_reason": self.finish_reason,
        }

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> ChatResponse:
        return cls(d["text"], RawUsage(**d["usage"]), d.get("finish_reason"))


@dataclass
class EmbedResponse:
    vectors: list[list[float]]
    tokens: int | None = None  # None: the provider reported no usage

    def to_json(self) -> dict[str, Any]:
        return {"vectors": self.vectors, "tokens": self.tokens}

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> EmbedResponse:
        return cls(d["vectors"], d.get("tokens"))
