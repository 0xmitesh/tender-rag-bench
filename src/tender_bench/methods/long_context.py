"""Long context: the whole tender in one call.

long_context_text  - the shared OCR text, every page, one call. A head-to-head contestant.
long_context_pdf   - the source PDFs sent to the model directly (Gemini reads the pages
                     itself, as TenderLens does today). REFERENCE ARM ONLY: it does not read
                     the shared OCR text, so it never enters the head-to-head. It measures the
                     accuracy cost of moving TenderLens to OCR text.

A prompt that does not fit the model context is a counted failure (ContextOverflow), never a
silent truncation. When max_context_tokens is configured the check happens before the call.
"""

from __future__ import annotations

import time

from tender_bench.hashing import sha256_text
from tender_bench.llm.client import ModelClient
from tender_bench.llm.types import ContextOverflow
from tender_bench.methods.base import Method, MethodAnswer, TenderData, with_suffix
from tender_bench.methods.prompts import (
    ANSWER_SYSTEM,
    ANSWER_SYSTEM_SHA,
    render_pages,
    user_message,
)
from tender_bench.tokens import approx_tokens


class LongContextText(Method):
    name = "long_context_text"
    version = "1"

    def __init__(self, settings=None):
        super().__init__(settings)
        self.settings.setdefault("temperature", 0.0)
        self.settings["system_prompt_sha"] = ANSWER_SYSTEM_SHA

    def answer(
        self, question: str, tender: TenderData, client: ModelClient, *, suffix: str = ""
    ) -> MethodAnswer:
        t0 = time.perf_counter()
        pages = [(p.page, p.text) for p in tender.pages]
        body = render_pages(pages)
        est = approx_tokens(body)
        limit = client.chat_cfg.max_context_tokens if client.chat_cfg else None
        if limit is not None and est > limit:
            raise ContextOverflow(
                f"{tender.tender_id}: about {est} prompt tokens exceed max_context_tokens {limit}"
            )
        messages = [
            {"role": "system", "content": ANSWER_SYSTEM},
            {"role": "user", "content": user_message(body, with_suffix(question, suffix))},
        ]
        local_ms = int((time.perf_counter() - t0) * 1000)
        r = client.chat(messages, temperature=self.settings["temperature"])
        return MethodAnswer(
            answer_text=r.text,
            pages_shown=[n for n, _ in pages],
            tokens_shown=est,
            local_ms=local_ms,
            diagnostics={"finish_reason": r.finish_reason, "prompt_tokens_estimate": est},
        )


PDF_SYSTEM = (
    "You answer questions about an Indian public tender from the attached PDF files. "
    "Page numbers run across all files of the tender in order: the first page of the first "
    "file is page 1, and the next file continues after the last page of the previous one. "
    "The attachment list below gives each file's first page number. Answer concisely, quote "
    "exact values as written, and cite the page of every fact as [page N] using that global "
    "numbering. If a later document such as a corrigendum changes a value, give the amended "
    "value and cite both pages. If two places conflict, report both. If the documents do not "
    "contain the answer, reply exactly NOT_FOUND and do not guess."
)


class LongContextPdf(Method):
    name = "long_context_pdf"
    version = "1"
    is_reference = True

    def __init__(self, settings=None):
        super().__init__(settings)
        self.settings.setdefault("temperature", 0.0)
        self.settings["system_prompt_sha"] = sha256_text(PDF_SYSTEM)

    def answer(
        self, question: str, tender: TenderData, client: ModelClient, *, suffix: str = ""
    ) -> MethodAnswer:
        if not tender.pdfs:
            raise ValueError(f"{tender.tender_id}: no local PDFs (run `bench fetch` first)")
        if client.chat_cfg is None or client.chat_cfg.provider != "gemini_native":
            raise ValueError("long_context_pdf needs a model with provider gemini_native")
        t0 = time.perf_counter()
        listing = "\n".join(
            f"- attachment {i + 1}: file {f.file_id}, first page number {f.first_page}, "
            f"{f.pages} pages"
            for i, f in enumerate(tender.pdfs)
        )
        content: list[dict] = [{"type": "text", "text": f"Attachments:\n{listing}"}]
        for f in tender.pdfs:
            content.append(
                {
                    "type": "file",
                    "mime_type": "application/pdf",
                    "path": str(f.path),
                    "sha256": f.sha256,
                }
            )
        content.append({"type": "text", "text": f"Question: {with_suffix(question, suffix)}"})
        messages = [
            {"role": "system", "content": PDF_SYSTEM},
            {"role": "user", "content": content},
        ]
        local_ms = int((time.perf_counter() - t0) * 1000)
        r = client.chat(messages, temperature=self.settings["temperature"])
        return MethodAnswer(
            answer_text=r.text,
            pages_shown=list(range(1, tender.total_pages + 1)),
            tokens_shown=r.call.in_tok,
            local_ms=local_ms,
            diagnostics={"finish_reason": r.finish_reason, "reads_raw_pdf": True},
        )
