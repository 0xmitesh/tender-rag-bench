from __future__ import annotations

import json
from pathlib import Path

import pytest

from tender_bench.llm.client import ModelClient, SpendGuard
from tender_bench.llm.pricing import Pricing
from tender_bench.llm.types import ChatResponse, ContextOverflow, RawUsage
from tender_bench.methods.base import PdfFile, TenderData
from tender_bench.methods.density_upstream import (
    LOCK_PATH,
    UpstreamMismatch,
    compute_lock,
    verify_upstream,
)
from tender_bench.methods.hybrid import Bm25, Hybrid, chunk_page, rrf, tokenize
from tender_bench.methods.long_context import LongContextPdf, LongContextText
from tender_bench.methods.registry import build_method
from tender_bench.schemas import EmbeddingConfig, MethodSpec, ModelConfig
from tests.fakes import FakeTransport

CHAT = ModelConfig(id="m-1", family="fam-a", provider="openai_compat")
EMB = EmbeddingConfig(id="e-1", family="fam-a")
PRICING = "pricing/gemini-2026-12-02.yaml"
SUFFIX = "Cite as [page N]."


def _client(tmp_path: Path, transport, monkeypatch, cfg=CHAT) -> ModelClient:
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    pricing = Pricing.load(PRICING)
    pricing.data.chat["m-1"] = pricing.data.chat["gemini-3.1-flash-lite"]
    pricing.data.embedding["e-1"] = pricing.data.embedding["gemini-embedding-001"]
    return ModelClient(
        chat_cfg=cfg,
        embed_cfg=EMB,
        chat_transport=transport,
        embed_transport=transport,
        mode="record",
        cassette_path=tmp_path / "c.jsonl",
        pricing=pricing,
        guard=SpendGuard(allow_spend=True, budget_usd=5.0),
        sleep=lambda s: None,
    )


class FakeReranker:
    """Scores by word overlap with the query. Deterministic, no model download."""

    def score(self, query: str, passages: list[str]) -> list[float]:
        q = set(tokenize(query))
        return [float(len(q & set(tokenize(p)))) for p in passages]


def test_long_context_text_sends_every_page_in_one_call(tender, tmp_path, monkeypatch):
    ft = FakeTransport([ChatResponse("Rs. 2,50,000 [page 2]", RawUsage(500, 20))])
    c = _client(tmp_path, ft, monkeypatch)
    m = LongContextText()
    out = m.answer("What is the EMD?", tender, c, suffix=SUFFIX)
    assert len(ft.chat_requests) == 1
    user = ft.chat_requests[0].messages[1]["content"]
    for n in range(1, 7):
        assert f"[Page {n}]" in user
    assert "What is the EMD? Cite as [page N]." in user
    assert out.pages_shown == [1, 2, 3, 4, 5, 6]


def test_long_context_overflow_is_a_failure_not_a_truncation(tender, tmp_path, monkeypatch):
    cfg = CHAT.model_copy(update={"max_context_tokens": 10})
    c = _client(tmp_path, FakeTransport(), monkeypatch, cfg=cfg)
    with pytest.raises(ContextOverflow):
        LongContextText().answer("q?", tender, c)


def test_pdf_arm_is_a_reference_and_needs_native_gemini(tender, tmp_path, monkeypatch):
    m = LongContextPdf()
    assert m.is_reference
    c = _client(tmp_path, FakeTransport(), monkeypatch)
    pdf = tmp_path / "a.pdf"
    pdf.write_bytes(b"%PDF-1.4 fake")
    t = TenderData(tender.tender_id, tender.pages, [PdfFile("f1", pdf, "0" * 64, 4, 1)])
    with pytest.raises(ValueError, match="gemini_native"):
        m.answer("q?", t, c)
    with pytest.raises(ValueError, match="no local PDFs"):
        m.answer("q?", tender, c)


def test_pdf_arm_builds_file_parts(tender, tmp_path, monkeypatch):
    cfg = CHAT.model_copy(update={"provider": "gemini_native"})
    ft = FakeTransport([ChatResponse("ok [page 2]", RawUsage(900, 5))])
    c = _client(tmp_path, ft, monkeypatch, cfg=cfg)
    pdf = tmp_path / "a.pdf"
    pdf.write_bytes(b"%PDF-1.4 fake")
    t = TenderData(tender.tender_id, tender.pages, [PdfFile("f1", pdf, "ab" * 32, 4, 1)])
    LongContextPdf().answer("q?", t, c, suffix=SUFFIX)
    parts = ft.chat_requests[0].messages[1]["content"]
    assert any(p.get("type") == "file" for p in parts)
    # The cassette never holds PDF bytes, only (mime, sha256).
    cassette = (tmp_path / "c.jsonl").read_text(encoding="utf-8")
    assert "fake" not in cassette and "ab" * 32 in cassette


def test_chunker_never_crosses_pages_and_keeps_all_text():
    text = "\n".join(f"line number {i} with some words" for i in range(60))
    chunks = chunk_page(7, text, 0, target=40, overlap=10)
    assert len(chunks) > 3 and all(c.page == 7 for c in chunks)
    assert [c.cid for c in chunks] == list(range(len(chunks)))
    joined = "\n".join(c.text for c in chunks)
    for i in range(60):
        assert f"line number {i} " in joined


def test_bm25_ranks_the_matching_doc_first():
    docs = [
        tokenize(t) for t in ["emd amount rs 250000", "completion in 12 months", "bid validity"]
    ]
    b = Bm25(docs)
    s = b.scores(tokenize("earnest emd amount"))
    assert s.index(max(s)) == 0


def test_rrf_is_deterministic_and_rewards_agreement():
    fused = rrf([[3, 1, 2], [1, 3, 9]], k=60)
    assert [c for c, _ in fused[:2]] == [1, 3] or [c for c, _ in fused[:2]] == [3, 1]
    assert fused == rrf([[3, 1, 2], [1, 3, 9]], k=60)


def test_hybrid_retrieves_the_right_page_and_meters_index_cost(tender, tmp_path, monkeypatch):
    ft = FakeTransport([ChatResponse("Rs. 2,50,000 [page 2]", RawUsage(200, 10))])
    c = _client(tmp_path, ft, monkeypatch)
    m = Hybrid({"final_top_k": 2, "chunk_tokens": 60}, reranker=FakeReranker())
    prep = m.prepare(tender, c)
    assert prep.diagnostics["chunks"] >= 6 and any(x.kind == "embed" for x in prep.calls)
    with c.track() as calls:
        out = m.answer("What is the earnest money deposit EMD amount?", tender, c, suffix=SUFFIX)
    assert 2 in out.pages_shown and len(out.pages_shown) <= 2
    kinds = [x.kind for x in calls]
    assert kinds == ["embed", "chat"]  # per-question calls exclude index building
    sent = ft.chat_requests[0].messages[1]["content"]
    assert "[Page 2]" in sent and "[Page 6]" not in sent


def test_hybrid_requires_prepare(tender, tmp_path, monkeypatch):
    c = _client(tmp_path, FakeTransport(), monkeypatch)
    with pytest.raises(RuntimeError, match="prepare"):
        Hybrid(reranker=FakeReranker()).answer("q?", tender, c)


def test_settings_hash_changes_with_settings():
    a = Hybrid({"final_top_k": 4})
    b = Hybrid({"final_top_k": 5})
    assert a.settings_hash != b.settings_hash
    assert a.settings_hash == Hybrid({"final_top_k": 4}).settings_hash


def test_registry_builds_all_four():
    for name in ("density_upstream", "long_context_text", "hybrid", "long_context_pdf"):
        assert build_method(MethodSpec(name=name)).name == name


def test_density_upstream_matches_pinned_lock():
    verify_upstream()


def test_density_upstream_detects_modified_source(tmp_path):
    import density_rag

    pkg = Path(density_rag.__file__).parent
    copy = tmp_path / "density_rag"
    copy.mkdir()
    for p in pkg.glob("*.py"):
        copy.joinpath(p.name).write_bytes(p.read_bytes())
    verify_upstream(copy)
    copy.joinpath("core.py").write_text("# patched\n" + copy.joinpath("core.py").read_text())
    with pytest.raises(UpstreamMismatch, match=r"core.py"):
        verify_upstream(copy)


def test_lock_file_is_well_formed():
    lock = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    assert lock["commit"] == "28a66264f34bd8937b4df1779cabaf725c810eca"
    assert lock["files"] == compute_lock()["files"]
