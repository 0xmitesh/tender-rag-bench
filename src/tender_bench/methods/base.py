"""The shared method interface. Every contestant implements exactly this.

A method sees a TenderData (the frozen OCR pages of one tender bundle) and a question, and
returns a MethodAnswer. All model traffic goes through the ModelClient passed in, so cost,
tokens and latency are metered the same way for every method, and replay covers every call.

Pages are always the GLOBAL 1-based page number across the tender bundle (see PageRow).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from tender_bench.buckets import bucket_for_pages
from tender_bench.hashing import sha256_obj
from tender_bench.llm.client import ModelClient
from tender_bench.schemas import CallRecord, PageRow


@dataclass(frozen=True)
class PdfFile:
    """A source PDF in the local fetch cache (only the raw-PDF reference arm reads these)."""

    file_id: str
    path: Path
    sha256: str
    pages: int
    first_page: int  # global page number of this file's page 1


@dataclass
class TenderData:
    tender_id: str
    pages: list[PageRow]
    pdfs: list[PdfFile] = field(default_factory=list)

    @property
    def total_pages(self) -> int:
        return len(self.pages)

    @property
    def bucket(self) -> str:
        return bucket_for_pages(self.total_pages)

    def page_map(self) -> dict[int, str]:
        return {p.page: p.text for p in self.pages}

    @property
    def bundle_sha(self) -> str:
        """Identity of the exact text a method was given."""
        return sha256_obj([[p.page, p.text_sha256] for p in self.pages])


@dataclass
class PrepareResult:
    """Index-build work for one tender. Reported separately from per-question cost."""

    calls: list[CallRecord] = field(default_factory=list)
    local_ms: int = 0
    diagnostics: dict[str, Any] = field(default_factory=dict)


@dataclass
class MethodAnswer:
    answer_text: str
    pages_shown: list[int] = field(default_factory=list)
    tokens_shown: int = 0
    local_ms: int = 0
    diagnostics: dict[str, Any] = field(default_factory=dict)


def with_suffix(question: str, suffix: str) -> str:
    return f"{question} {suffix}".strip()


class Method(ABC):
    name: str = ""
    version: str = "1"
    is_reference: bool = False

    def __init__(self, settings: dict[str, Any] | None = None):
        self.settings: dict[str, Any] = dict(settings or {})

    @property
    def settings_hash(self) -> str:
        return sha256_obj({"name": self.name, "version": self.version, "settings": self.settings})

    def prepare(self, tender: TenderData, client: ModelClient) -> PrepareResult:
        """Build any per-tender index. Default: nothing to build."""
        return PrepareResult()

    @abstractmethod
    def answer(
        self, question: str, tender: TenderData, client: ModelClient, *, suffix: str = ""
    ) -> MethodAnswer:
        """Answer one question.

        `question` is the raw golden question; `suffix` is the shared citation and NOT_FOUND
        instruction every method must put in front of its model. Retrieval steps should search
        with the raw question, and generation steps should see `with_suffix(question, suffix)`.
        """

    def describe(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "settings": self.settings,
            "settings_hash": self.settings_hash,
            "is_reference": self.is_reference,
        }
