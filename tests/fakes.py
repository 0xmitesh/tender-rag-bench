"""Scripted fake transport and a deterministic hash embedder. No network, no quota."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable

from tender_bench.llm.types import (
    ChatRequest,
    ChatResponse,
    EmbedRequest,
    EmbedResponse,
    RawUsage,
)


def hash_vector(text: str, dim: int = 64) -> list[float]:
    """Bag-of-words hashing embedding, L2 normalised. Shared words give similar vectors."""
    v = [0.0] * dim
    for w in text.lower().split():
        h = int(hashlib.sha256(w.encode()).hexdigest(), 16)
        v[h % dim] += 1.0
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


class FakeTransport:
    """Chat replies come from `script`: a list of ChatResponse/exceptions, or a callable."""

    def __init__(self, script: list | Callable[[ChatRequest], ChatResponse] | None = None):
        self.script = script
        self.chat_requests: list[ChatRequest] = []
        self.embed_requests: list[EmbedRequest] = []

    def chat(self, req: ChatRequest) -> ChatResponse:
        self.chat_requests.append(req)
        if callable(self.script):
            return self.script(req)
        item = self.script.pop(0) if self.script else ChatResponse("ok", RawUsage(10, 5))
        if isinstance(item, Exception):
            raise item
        return item

    def embed(self, req: EmbedRequest) -> EmbedResponse:
        self.embed_requests.append(req)
        tokens = sum(len(t.split()) for t in req.inputs)
        return EmbedResponse([hash_vector(t) for t in req.inputs], tokens=tokens)
