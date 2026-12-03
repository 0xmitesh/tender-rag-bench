"""Prompts shared by long context and hybrid. Density RAG keeps its own upstream prompts.

One system prompt and one page header format for every method that builds its own prompt, so
the only difference between long context and hybrid is which pages the model is shown.
Prompt text is part of the method version: change it and bump the version.
"""

from __future__ import annotations

from tender_bench.hashing import sha256_text

ANSWER_SYSTEM = (
    "You answer questions about an Indian public tender using only the document pages given. "
    "Each page starts with a header like [Page 12]. Page numbers run across all files of the "
    "tender in order. Answer concisely and quote exact values (amounts, dates, durations, "
    "names) as written. Cite the page of every fact as [page N]. If a later document such as "
    "a corrigendum changes a value, give the amended value and cite both pages. If two pages "
    "state conflicting values, report both with their pages. If the pages do not contain the "
    "answer, reply exactly NOT_FOUND and do not guess."
)

ANSWER_SYSTEM_SHA = sha256_text(ANSWER_SYSTEM)


def page_block(page: int, text: str) -> str:
    return f"[Page {page}]\n{text}"


def render_pages(pages: list[tuple[int, str]]) -> str:
    return "\n\n".join(page_block(n, t) for n, t in pages)


def user_message(pages_text: str, question: str) -> str:
    return f"Document pages:\n\n{pages_text}\n\nQuestion: {question}"
