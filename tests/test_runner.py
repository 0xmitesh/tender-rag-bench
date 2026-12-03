from __future__ import annotations

import json
from pathlib import Path

import pytest

from tender_bench.corpus.manifest import CorpusPaths, save_manifest
from tender_bench.corpus.pages import write_lock, write_pages
from tender_bench.golden import (
    GoldenError,
    load_golden,
    make_split,
    quote_in_page,
    read_split,
    scored_rows,
    validate_golden,
    write_split,
)
from tender_bench.hashing import sha256_text
from tender_bench.llm.client import ModelClient, SpendGuard
from tender_bench.llm.pricing import Pricing
from tender_bench.llm.types import ChatResponse, ContextOverflow, RawUsage
from tender_bench.results import load_rows, render_markdown
from tender_bench.runner import RunOptions, RunRefused, classify_failure, execute_run
from tender_bench.schemas import (
    EmbeddingConfig,
    GoldenRow,
    Manifest,
    ManifestFile,
    ManifestTender,
    MethodSpec,
    ModelConfig,
    RunConfig,
    TuningRecord,
)
from tests.conftest import SYNTH_PAGES, make_pages
from tests.fakes import FakeTransport
from tests.test_methods import FakeReranker

CHAT = ModelConfig(id="m-1", family="fam-a", provider="openai_compat")
EMB = EmbeddingConfig(id="e-1", family="fam-a")
PRICING = "pricing/gemini-2026-12-02.yaml"


def _golden(fact_id="F1", split="dev", status="confirmed", **kw) -> dict:
    row = {
        "fact_id": fact_id,
        "tender_id": "SYN001",
        "question": "What is the earnest money deposit?",
        "category": "financial",
        "answer_type": "amount",
        "expected": {
            "value": "Rs. 2,50,000",
            "normalized": {"kind": "amount", "rupees": 250000},
        },
        "expected_pages": [[2]],
        "evidence": [{"page": 2, "quote": "Earnest money deposit (EMD) is Rs. 2,50,000"}],
        "split": split,
        "status": status,
        "drafted_by": {"kind": "human", "id": "test"},
        "confirmed_by": {"who": "t", "role": "owner", "date": "2026-12-02", "method": "read"}
        if status == "confirmed"
        else None,
    }
    row.update(kw)
    return row


def _manifest() -> Manifest:
    files = [
        ManifestFile(
            file_id="f1",
            role="base",
            title="NIT",
            url="https://example.test/a.pdf",
            sha256="a" * 64,
            pages=4,
            text_layer="good",
        ),
        ManifestFile(
            file_id="f2",
            role="corrigendum",
            title="Corr",
            url="https://example.test/b.pdf",
            sha256="b" * 64,
            pages=2,
            text_layer="good",
        ),
    ]
    t = ManifestTender(
        tender_id="SYN001",
        title="Synthetic road",
        issuer="Synthetic Dept",
        category="works",
        languages=["en"],
        scan_type="born_digital",
        files=files,
    )
    return Manifest(generated="2026-12-02", terms_note="synthetic", tenders=[t])


@pytest.fixture
def project(tmp_path: Path) -> Path:
    """A synthetic repo root: manifest, frozen pages, lock, split and one golden question."""
    root = tmp_path
    m = _manifest()
    paths = CorpusPaths(
        manifest=root / "corpus" / "manifest.json",
        pdf_cache=root / ".cache" / "pdfs",
        pages_dir=root / "corpus" / "tenders",
    )
    paths.manifest.parent.mkdir(parents=True)
    save_manifest(m, paths.manifest)
    write_pages(make_pages(), paths.pages("SYN001"))
    write_lock(m, paths)
    (root / "golden").mkdir()
    write_split(root / "golden" / "split.json", {"SYN001": "dev"})
    (root / "golden" / "synthetic.jsonl").write_text(
        json.dumps(_golden("F1")) + "\n" + json.dumps(_golden("F2", status="draft")) + "\n",
        encoding="utf-8",
    )
    (root / "pricing").mkdir()
    (root / "pricing" / "p.yaml").write_text(Path(PRICING).read_text(encoding="utf-8"), "utf-8")
    return root


def _client(root: Path, transport, monkeypatch) -> ModelClient:
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    pricing = Pricing.load(PRICING)
    pricing.data.chat["m-1"] = pricing.data.chat["gemini-3.1-flash-lite"]
    pricing.data.embedding["e-1"] = pricing.data.embedding["gemini-embedding-001"]
    return ModelClient(
        chat_cfg=CHAT,
        embed_cfg=EMB,
        chat_transport=transport,
        embed_transport=transport,
        mode="record",
        cassette_path=root / "c.jsonl",
        pricing=pricing,
        guard=SpendGuard(allow_spend=True, budget_usd=5.0),
        sleep=lambda s: None,
    )


def _cfg(split="dev", runs=2, methods=("long_context_text", "hybrid"), **kw) -> RunConfig:
    tuning = TuningRecord(trials=0, note="defaults") if split == "test" else None
    return RunConfig(
        run_id=kw.pop("run_id", "r1"),
        pricing_file="pricing/p.yaml",
        model=CHAT,
        embedding=EMB,
        runs=runs,
        split=split,
        methods=[MethodSpec(name=n, tuning=tuning) for n in methods],
        **kw,
    )


def _answer(req) -> ChatResponse:
    return ChatResponse("The EMD is Rs. 2,50,000 [page 2]", RawUsage(400, 12))


def test_run_writes_rows_for_confirmed_questions_only(project, monkeypatch):
    ft = FakeTransport(_answer)
    opts = RunOptions(
        root=project,
        client=_client(project, ft, monkeypatch),
        reranker=FakeReranker(),
        log=lambda *_: None,
    )
    summary = execute_run(_cfg(), opts)
    assert summary.status == "complete" and summary.failures == 0
    rows = load_rows(project / "runs" / "r1" / "results.jsonl")
    assert len(rows) == 2 * 2  # 2 methods x 1 confirmed question x 2 runs; the draft is skipped
    assert {r.fact_id for r in rows} == {"F1"}
    assert {r.method for r in rows} == {"long_context_text", "hybrid"}
    assert all(r.bucket == "small" and r.split == "dev" for r in rows)
    lc = next(r for r in rows if r.method == "long_context_text")
    assert lc.totals.chat_calls == 1
    assert lc.totals.pages_shown_to_llm == [1, 2, 3, 4, 5, 6]
    assert lc.totals.cost_usd_list > 0
    prep = [
        json.loads(x) for x in (project / "runs" / "r1" / "prepare.jsonl").read_text().splitlines()
    ]
    hy = next(p for p in prep if p["method"] == "hybrid")
    assert hy["totals"]["embed_calls"] >= 1  # index build is reported apart from per-question cost
    run = json.loads((project / "runs" / "r1" / "run.json").read_text(encoding="utf-8"))
    assert run["status"] == "complete" and run["golden_questions"] == 1
    assert run["pricing_sha256"] and run["answer_prompt_sha256"]


def test_rerun_resumes_and_does_not_duplicate(project, monkeypatch):
    ft = FakeTransport(_answer)
    opts = RunOptions(
        root=project,
        client=_client(project, ft, monkeypatch),
        reranker=FakeReranker(),
        log=lambda *_: None,
    )
    execute_run(_cfg(), opts)
    n_calls = len(ft.chat_requests)
    s2 = execute_run(_cfg(), opts)
    assert s2.rows_written == 0 and s2.rows_skipped == 4
    assert len(ft.chat_requests) == n_calls
    assert len(load_rows(project / "runs" / "r1" / "results.jsonl")) == 4


def test_failures_are_rows_not_gaps(project, monkeypatch):
    ft = FakeTransport(lambda req: (_ for _ in ()).throw(ContextOverflow("too big")))
    opts = RunOptions(root=project, client=_client(project, ft, monkeypatch), log=lambda *_: None)
    summary = execute_run(_cfg(methods=("long_context_text",), runs=1), opts)
    (row,) = load_rows(project / "runs" / "r1" / "results.jsonl")
    assert row.failure_kind == "context_overflow" and "too big" in (row.error or "")
    assert summary.failures == 1


def test_budget_stop_is_clean_and_resumable(project, monkeypatch):
    c = _client(project, FakeTransport(_answer), monkeypatch)
    c.guard.budget_usd = 1e-9  # first priced call blows the budget
    opts = RunOptions(root=project, client=c, log=lambda *_: None)
    summary = execute_run(_cfg(methods=("long_context_text",), runs=3), opts)
    assert summary.status.startswith("stopped:")
    run = json.loads((project / "runs" / "r1" / "run.json").read_text(encoding="utf-8"))
    assert run["status"].startswith("stopped:")


def test_integrity_check_blocks_a_drifted_corpus(project, monkeypatch):
    p = project / "corpus" / "tenders" / "SYN001" / "pages.jsonl"
    p.write_text(p.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    opts = RunOptions(root=project, client=_client(project, FakeTransport(_answer), monkeypatch))
    with pytest.raises(RunRefused, match="corpus integrity"):
        execute_run(_cfg(), opts)


def test_quote_not_on_the_page_blocks_the_run(project, monkeypatch):
    bad = _golden("F1", evidence=[{"page": 2, "quote": "text that is not on that page at all"}])
    (project / "golden" / "synthetic.jsonl").write_text(json.dumps(bad) + "\n", encoding="utf-8")
    opts = RunOptions(root=project, client=_client(project, FakeTransport(_answer), monkeypatch))
    with pytest.raises(RunRefused, match="not found verbatim"):
        execute_run(_cfg(), opts)


def test_test_split_is_scored_once_per_method_settings(project, monkeypatch):
    write_split(project / "golden" / "split.json", {"SYN001": "test"})
    (project / "golden" / "synthetic.jsonl").write_text(
        json.dumps(_golden("F1", split="test")) + "\n", encoding="utf-8"
    )
    ft = FakeTransport(_answer)
    opts = RunOptions(root=project, client=_client(project, ft, monkeypatch), log=lambda *_: None)
    cfg = _cfg(split="test", runs=1, methods=("long_context_text",))
    execute_run(cfg, opts)
    again = _cfg(split="test", runs=1, methods=("long_context_text",), run_id="r2")
    with pytest.raises(RunRefused, match="scored once"):
        execute_run(again, opts)
    opts.allow_repeat_test = True
    assert execute_run(again, opts).status == "complete"


def test_test_split_needs_a_tuning_record():
    with pytest.raises(ValueError, match="tuning record"):
        RunConfig(
            run_id="x",
            pricing_file="p.yaml",
            model=CHAT,
            embedding=EMB,
            split="test",
            methods=[MethodSpec(name="hybrid")],
        )


def test_judge_family_must_differ():
    from tender_bench.schemas import JudgeConfig

    with pytest.raises(ValueError, match="different family"):
        RunConfig(
            run_id="x",
            pricing_file="p.yaml",
            model=CHAT,
            embedding=EMB,
            judge=JudgeConfig(model=CHAT),
            methods=[MethodSpec(name="hybrid")],
        )


def test_pdf_arm_must_be_a_reference():
    with pytest.raises(ValueError, match="reference arm"):
        RunConfig(
            run_id="x",
            pricing_file="p.yaml",
            model=CHAT,
            embedding=EMB,
            methods=[MethodSpec(name="long_context_pdf")],
        )


def test_classify_failure():
    assert classify_failure(ContextOverflow("x")) == "context_overflow"
    assert classify_failure(TimeoutError()) == "timeout"
    assert classify_failure(ValueError("x")) == "error"


# ------------------------------------------------------------------ golden


def test_load_golden_reports_file_and_line(tmp_path):
    (tmp_path / "a.jsonl").write_text(
        json.dumps(_golden("F1")) + "\n" + '{"fact_id": "F2"}\n', encoding="utf-8"
    )
    with pytest.raises(GoldenError) as e:
        load_golden(tmp_path)
    assert "a.jsonl:2" in str(e.value)


def test_confirmed_rows_need_a_human():
    with pytest.raises(ValueError, match="confirmed_by"):
        GoldenRow.model_validate(_golden("F1", confirmed_by=None))


def test_scored_rows_filters_status_split_and_tender():
    rows = [
        GoldenRow.model_validate(_golden(f"F{i}", split=s, status=st))
        for i, (s, st) in enumerate([("dev", "confirmed"), ("dev", "draft"), ("test", "confirmed")])
    ]
    assert [r.fact_id for r in scored_rows(rows, "dev")] == ["F0"]
    assert [r.fact_id for r in scored_rows(rows, "test")] == ["F2"]
    assert scored_rows(rows, "dev", ["NOPE"]) == []


def test_quote_matching_ignores_whitespace_and_case():
    assert quote_in_page("earnest   money\ndeposit", "Earnest money deposit (EMD) is")
    assert not quote_in_page("earnest money fee", "Earnest money deposit (EMD) is")


def test_validate_golden_catches_structure_problems():
    m = _manifest()
    rows = [
        GoldenRow.model_validate(_golden("F1")),
        GoldenRow.model_validate(_golden("F1")),  # duplicate id
        GoldenRow.model_validate(
            _golden("F2", expected_pages=[[99]], evidence=[{"page": 99, "quote": "beyond the end"}])
        ),
        GoldenRow.model_validate(_golden("F3", split="test")),  # tender straddles dev and test
    ]
    text = " | ".join(validate_golden(rows, m, None, {"SYN001": "dev"}))
    assert "duplicate fact_id" in text
    assert "exceed the tender's 6 pages" in text
    assert "differs from split.json" in text
    assert "split across dev and test" in text


def test_validate_golden_checks_quotes_against_frozen_text():
    m = _manifest()
    texts = {"SYN001": {p: t for p, (_f, _g, t) in enumerate(SYNTH_PAGES, 1)}}
    ok = GoldenRow.model_validate(_golden("F1"))
    assert validate_golden([ok], m, texts) == []


def test_not_found_rows_need_no_pages_and_corrigendum_needs_its_block():
    nf = _golden(
        "N1",
        answer_type="not_found",
        expected={},
        expected_pages=[],
        evidence=[],
        not_found={"reason": "The tender never states a pre-bid meeting venue."},
    )
    assert GoldenRow.model_validate(nf).answer_type == "not_found"
    with pytest.raises(ValueError, match="corrigendum block"):
        GoldenRow.model_validate(_golden("C1", answer_type="corrigendum"))


# ------------------------------------------------------------------ split


def test_split_is_deterministic_stratified_and_per_tender():
    pages = {f"S{i}": 20 for i in range(10)} | {f"M{i}": 100 for i in range(6)} | {"L0": 400}
    a, b = make_split(pages), make_split(dict(reversed(list(pages.items()))))
    assert a == b
    dev = [t for t, s in a.items() if s == "dev"]
    assert 3 <= len(dev) <= 6  # about 30 percent overall
    assert sum(1 for t in dev if t.startswith("S")) == 3
    assert sum(1 for t in dev if t.startswith("M")) == 2
    assert a["L0"] == "test"  # a lone tender is held out


def test_split_file_round_trip(tmp_path):
    s = make_split({"A": 10, "B": 10, "C": 10})
    write_split(tmp_path / "split.json", s)
    assert read_split(tmp_path / "split.json") == s
    assert sha256_text("x")  # hashing import in use


def test_markdown_render_handles_empty_and_reference_groups():
    cell = {
        "n": 2,
        "correct_and_cited": 0.5,
        "fact_accuracy": 0.5,
        "cite_hit": 1.0,
        "not_found_accuracy": None,
        "false_abstain_rate": 0.0,
        "failure_rate": 0.0,
        "n_unscored": 0,
        "cost_usd_list_per_q": 0.001,
        "latency_s_p50": 1.2,
        "latency_s_p95": 2.0,
        "run_spread": 0.0,
    }
    agg = {
        "methods": {"hybrid": {"all": cell, "by_bucket": {"small": cell}}},
        "reference": {"long_context_pdf": {"all": cell, "by_bucket": {"small": cell}}},
    }
    md = render_markdown(agg)
    assert "Reference arms (not ranked)" in md and "| hybrid | 2 | 50.0 |" in md
    assert "n/a" in md
