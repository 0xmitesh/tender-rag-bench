"""Hybrid RAG: dense + BM25 retrieval, reciprocal-rank fusion, cross-encoder rerank.

A standard strong-baseline pipeline, built to be fair to RAG:
  chunk pages (never across a page, so every chunk has an exact page number)
  -> dense top-N (shared embedder) and BM25 top-N
  -> RRF fusion
  -> cross-encoder rerank of the fused candidates
  -> top-K chunks, grouped by page in page order, then one answer call.

Reads the same frozen OCR pages as every other method. The embedder is the shared one from the
run config. The reranker is a local model (no API quota); it is behind a Protocol so tests use
a fake and so it can be swapped.
"""

from __future__ import annotations

import math
import re
import time
from collections import Counter
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from tender_bench.llm.client import ModelClient
from tender_bench.methods.base import (
    Method,
    MethodAnswer,
    PrepareResult,
    TenderData,
    with_suffix,
)
from tender_bench.methods.prompts import (
    ANSWER_SYSTEM,
    ANSWER_SYSTEM_SHA,
    render_pages,
    user_message,
)
from tender_bench.tokens import approx_tokens

_WORD = re.compile(r"\w+", re.UNICODE)
DEFAULTS: dict[str, Any] = {
    "chunk_tokens": 300,
    "chunk_overlap_tokens": 50,
    "dense_top_n": 50,
    "bm25_top_n": 50,
    "rrf_k": 60,
    "rerank_top_n": 40,
    "final_top_k": 8,
    "embed_batch": 64,
    "bm25_k1": 1.5,
    "bm25_b": 0.75,
    "reranker_model": "BAAI/bge-reranker-v2-m3",
    "temperature": 0.0,
}


@dataclass(frozen=True)
class Chunk:
    cid: int
    page: int
    text: str


def tokenize(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def chunk_page(page: int, text: str, start_id: int, target: int, overlap: int) -> list[Chunk]:
    """Split one page into line-aligned chunks of about `target` tokens with `overlap` carry."""
    units: list[str] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if approx_tokens(line) > target:
            words = line.split()
            buf: list[str] = []
            for w in words:
                buf.append(w)
                if approx_tokens(" ".join(buf)) >= target:
                    units.append(" ".join(buf))
                    buf = []
            if buf:
                units.append(" ".join(buf))
        else:
            units.append(line)
    if not units:
        return [Chunk(start_id, page, text.strip() or text)]
    chunks: list[Chunk] = []
    cur: list[str] = []
    cur_tok = 0
    for u in units:
        ut = approx_tokens(u)
        if cur and cur_tok + ut > target:
            chunks.append(Chunk(start_id + len(chunks), page, "\n".join(cur)))
            carry: list[str] = []
            carry_tok = 0
            for prev in reversed(cur):
                pt = approx_tokens(prev)
                if carry_tok + pt > overlap:
                    break
                carry.insert(0, prev)
                carry_tok += pt
            cur, cur_tok = carry, carry_tok
        cur.append(u)
        cur_tok += ut
    if cur:
        chunks.append(Chunk(start_id + len(chunks), page, "\n".join(cur)))
    return chunks


class Bm25:
    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.n = len(docs)
        self.lens = [len(d) for d in docs]
        self.avgdl = (sum(self.lens) / self.n) if self.n else 0.0
        self.tf: list[Counter[str]] = [Counter(d) for d in docs]
        df: Counter[str] = Counter()
        for c in self.tf:
            df.update(c.keys())
        self.idf = {t: math.log(1 + (self.n - n + 0.5) / (n + 0.5)) for t, n in df.items()}

    def scores(self, query: list[str]) -> list[float]:
        out = [0.0] * self.n
        for t in set(query):
            idf = self.idf.get(t)
            if idf is None:
                continue
            for i, c in enumerate(self.tf):
                f = c.get(t, 0)
                if f:
                    denom = f + self.k1 * (1 - self.b + self.b * self.lens[i] / (self.avgdl or 1))
                    out[i] += idf * f * (self.k1 + 1) / denom
        return out


def rrf(rankings: list[list[int]], k: int = 60) -> list[tuple[int, float]]:
    """Reciprocal-rank fusion. Ties break by lower id so results are deterministic."""
    score: dict[int, float] = {}
    for ranking in rankings:
        for rank, cid in enumerate(ranking, 1):
            score[cid] = score.get(cid, 0.0) + 1.0 / (k + rank)
    return sorted(score.items(), key=lambda kv: (-kv[1], kv[0]))


def _top(scores: list[float] | np.ndarray, n: int) -> list[int]:
    order = sorted(range(len(scores)), key=lambda i: (-float(scores[i]), i))
    return [i for i in order[:n] if float(scores[i]) > 0 or n >= len(scores)]


class Reranker(Protocol):
    def score(self, query: str, passages: list[str]) -> list[float]: ...


class CrossEncoderReranker:
    """sentence-transformers cross-encoder, loaded on first use (install the `rerank` extra)."""

    def __init__(self, model_name: str):
        self.model_name = model_name
        self._model: Any = None

    def score(self, query: str, passages: list[str]) -> list[float]:
        if self._model is None:
            try:
                from sentence_transformers import CrossEncoder
            except ImportError as e:  # pragma: no cover - needs the optional extra
                raise RuntimeError(
                    "the hybrid reranker needs the 'rerank' extra: uv sync --extra rerank"
                ) from e
            self._model = CrossEncoder(self.model_name)
        return [float(s) for s in self._model.predict([(query, p) for p in passages])]


@dataclass
class _Index:
    chunks: list[Chunk]
    bm25: Bm25
    vecs: np.ndarray


class Hybrid(Method):
    name = "hybrid"
    version = "1"

    def __init__(self, settings: dict[str, Any] | None = None, reranker: Reranker | None = None):
        merged = {**DEFAULTS, **(settings or {})}
        super().__init__(merged)
        self.settings["system_prompt_sha"] = ANSWER_SYSTEM_SHA
        self._reranker = reranker
        self._indexes: dict[str, _Index] = {}

    @property
    def reranker(self) -> Reranker:
        if self._reranker is None:
            self._reranker = CrossEncoderReranker(self.settings["reranker_model"])
        return self._reranker

    def prepare(self, tender: TenderData, client: ModelClient) -> PrepareResult:
        s = self.settings
        t0 = time.perf_counter()
        chunks: list[Chunk] = []
        for p in tender.pages:
            chunks.extend(
                chunk_page(
                    p.page, p.text, len(chunks), s["chunk_tokens"], s["chunk_overlap_tokens"]
                )
            )
        bm25 = Bm25([tokenize(c.text) for c in chunks], s["bm25_k1"], s["bm25_b"])
        local_build = int((time.perf_counter() - t0) * 1000)
        with client.track() as calls:
            vecs: list[list[float]] = []
            for i in range(0, len(chunks), s["embed_batch"]):
                batch = [c.text[:8000] for c in chunks[i : i + s["embed_batch"]]]
                vecs.extend(client.embed(batch).vectors)
        arr = np.array(vecs, dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms[norms == 0] = 1
        self._indexes[tender.tender_id] = _Index(chunks, bm25, arr / norms)
        return PrepareResult(
            calls=list(calls),
            local_ms=local_build,
            diagnostics={"chunks": len(chunks), "pages": tender.total_pages},
        )

    def retrieve(self, query: str, tender: TenderData, client: ModelClient) -> dict[str, Any]:
        s = self.settings
        idx = self._indexes.get(tender.tender_id)
        if idx is None:
            raise RuntimeError(f"hybrid: prepare() was not run for {tender.tender_id}")
        qvec = client.embed([query]).vectors[0]  # a metered model call, not local time
        t0 = time.perf_counter()
        qv = np.array(qvec, dtype=np.float32)
        n = np.linalg.norm(qv)
        qv = qv / n if n else qv
        dense_scores = idx.vecs @ qv
        dense_rank = _top(dense_scores, s["dense_top_n"])
        bm25_rank = _top(idx.bm25.scores(tokenize(query)), s["bm25_top_n"])
        fused = rrf([dense_rank, bm25_rank], s["rrf_k"])[: s["rerank_top_n"]]
        cand = [cid for cid, _ in fused]
        rr = self.reranker.score(query, [idx.chunks[c].text for c in cand])
        order = sorted(range(len(cand)), key=lambda i: (-rr[i], cand[i]))
        keep = [cand[i] for i in order[: s["final_top_k"]]]
        return {
            "local_ms": int((time.perf_counter() - t0) * 1000),
            "kept": keep,
            "dense_top": dense_rank[:10],
            "bm25_top": bm25_rank[:10],
            "chunks": idx.chunks,
        }

    def answer(
        self, question: str, tender: TenderData, client: ModelClient, *, suffix: str = ""
    ) -> MethodAnswer:
        r = self.retrieve(question, tender, client)
        t0 = time.perf_counter()
        chunks: list[Chunk] = r["chunks"]
        by_page: dict[int, list[Chunk]] = {}
        for cid in r["kept"]:
            by_page.setdefault(chunks[cid].page, []).append(chunks[cid])
        pages = [
            (pg, "\n...\n".join(c.text for c in sorted(cs, key=lambda c: c.cid)))
            for pg, cs in sorted(by_page.items())
        ]
        body = render_pages(pages)
        messages = [
            {"role": "system", "content": ANSWER_SYSTEM},
            {"role": "user", "content": user_message(body, with_suffix(question, suffix))},
        ]
        local_ms = r["local_ms"] + int((time.perf_counter() - t0) * 1000)
        res = client.chat(messages, temperature=self.settings["temperature"])
        return MethodAnswer(
            answer_text=res.text,
            pages_shown=[p for p, _ in pages],
            tokens_shown=approx_tokens(body),
            local_ms=local_ms,
            diagnostics={
                "kept_chunks": r["kept"],
                "dense_top": r["dense_top"],
                "bm25_top": r["bm25_top"],
                "finish_reason": res.finish_reason,
            },
        )
