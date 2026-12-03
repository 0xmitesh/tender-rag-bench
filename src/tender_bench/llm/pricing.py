"""Offline cost calculator. Cost never comes from an API field."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict

from tender_bench.hashing import sha256_file


class ChatPrice(BaseModel):
    model_config = ConfigDict(extra="forbid")
    input_per_mtok: float
    output_per_mtok: float  # output price also applies to thinking tokens
    cached_input_per_mtok: float | None = None
    note: str | None = None


class EmbedPrice(BaseModel):
    model_config = ConfigDict(extra="forbid")
    input_per_mtok: float
    note: str | None = None


class PricingFile(BaseModel):
    model_config = ConfigDict(extra="forbid")
    source_url: str
    fetched: str
    currency: str = "USD"
    note: str = ""
    chat: dict[str, ChatPrice]
    embedding: dict[str, EmbedPrice]


class PricingMissing(KeyError):
    pass


class Pricing:
    def __init__(self, data: PricingFile, sha256: str, path: str = ""):
        self.data = data
        self.sha256 = sha256
        self.path = path

    @classmethod
    def load(cls, path: str | Path) -> Pricing:
        p = Path(path)
        raw = yaml.safe_load(p.read_text(encoding="utf-8"))
        return cls(PricingFile.model_validate(raw), sha256_file(p), str(path))

    def chat_cost(
        self, model: str, in_tok: int, out_tok: int, thinking_tok: int, cached_tok: int
    ) -> tuple[float, float]:
        """Return (list_cost, cached_cost) in USD.

        list_cost has no caching discount (the headline). cached_cost applies the cached-input
        rate when the model has one (secondary column). in_tok includes cached tokens.
        """
        try:
            p = self.data.chat[model]
        except KeyError as e:
            raise PricingMissing(f"no chat price for model {model!r} in {self.path}") from e
        out_total = out_tok + thinking_tok
        list_cost = (in_tok * p.input_per_mtok + out_total * p.output_per_mtok) / 1e6
        if p.cached_input_per_mtok is None:
            return list_cost, list_cost
        fresh = max(in_tok - cached_tok, 0)
        cached_cost = (
            fresh * p.input_per_mtok
            + cached_tok * p.cached_input_per_mtok
            + out_total * p.output_per_mtok
        ) / 1e6
        return list_cost, cached_cost

    def embed_cost(self, model: str, tokens: int) -> float:
        try:
            p = self.data.embedding[model]
        except KeyError as e:
            raise PricingMissing(f"no embedding price for model {model!r} in {self.path}") from e
        return tokens * p.input_per_mtok / 1e6
