"""Run the contestants over the golden questions and write results.jsonl.

One run = one RunConfig. For every tender in the chosen split, every method gets the same frozen
OCR pages and the same questions, `runs` times. Every model call goes through one ModelClient
(live, record or replay). Failures are recorded as failure rows, never dropped. Budget or daily
allowance exhaustion stops the run cleanly; rerunning resumes where it stopped.

Guards:
  - the corpus must match corpus.lock, so "the same OCR text" is verified, not assumed
  - split=test needs a tuning record per method (RunConfig) and is scored once: a second test
    run of the same method settings under a different run_id is refused (test ledger)
  - only confirmed golden rows run
"""

from __future__ import annotations

import json
import platform
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

from tender_bench.corpus.manifest import CorpusPaths, load_manifest, select_tenders
from tender_bench.corpus.pages import load_tender_data, verify_lock
from tender_bench.golden import (
    GoldenError,
    load_golden,
    page_text_map,
    read_split,
    scored_rows,
    validate_golden,
)
from tender_bench.hashing import sha256_file, sha256_obj
from tender_bench.llm.client import (
    EmbedCache,
    Mode,
    ModelClient,
    RateLimiter,
    SpendGuard,
    make_transport,
    totals_from_calls,
)
from tender_bench.llm.pricing import Pricing
from tender_bench.llm.types import BudgetExceeded, ContextOverflow, ReplayMiss, SpendRefused
from tender_bench.methods.base import Method, MethodAnswer, PrepareResult, TenderData
from tender_bench.methods.hybrid import Reranker
from tender_bench.methods.prompts import ANSWER_SYSTEM_SHA
from tender_bench.methods.registry import build_method
from tender_bench.results import ResultsWriter, write_json
from tender_bench.schemas import GoldenRow, ResultRow, RunConfig, Totals


class RunRefused(Exception):
    """A pre-registered rule or integrity check blocked the run before any model call."""


@dataclass
class RunOptions:
    root: Path = Path(".")
    out_dir: Path | None = None
    mode: Mode = "replay"
    cassette: Path | None = None
    allow_spend: bool = False
    budget_usd: float | None = None
    skip_lock_check: bool = False
    allow_repeat_test: bool = False
    reranker: Reranker | None = None
    index_root: Path | None = None
    client: ModelClient | None = None  # injected by tests
    log: Any = print


@dataclass
class RunSummary:
    run_id: str
    out_dir: Path
    status: str
    rows_written: int = 0
    rows_skipped: int = 0
    failures: int = 0
    prepare_cost_usd_list: float = 0.0
    notes: list[str] = field(default_factory=list)


def classify_failure(exc: BaseException) -> str:
    if isinstance(exc, ContextOverflow):
        return "context_overflow"
    if isinstance(exc, TimeoutError | httpx.TimeoutException):
        return "timeout"
    return "error"


def _git(root: Path, *args: str) -> str | None:
    try:
        r = subprocess.run(
            ["git", *args], cwd=root, capture_output=True, text=True, timeout=20, check=False
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout.strip() if r.returncode == 0 else None


def build_client(cfg: RunConfig, opts: RunOptions, out_dir: Path) -> ModelClient:
    if opts.client is not None:
        return opts.client
    pricing = Pricing.load(opts.root / cfg.pricing_file)
    cassette = opts.cassette or out_dir / "cassette.jsonl"
    chat_t = emb_t = None
    if opts.mode != "replay":
        chat_t = make_transport(cfg.model, kind="chat")
        emb_t = make_transport(cfg.embedding, kind="embed")
    return ModelClient(
        chat_cfg=cfg.model,
        embed_cfg=cfg.embedding,
        chat_transport=chat_t,
        embed_transport=emb_t,
        mode=opts.mode,
        cassette_path=cassette,
        pricing=pricing,
        guard=SpendGuard(opts.allow_spend, opts.budget_usd if opts.budget_usd else cfg.budget_usd),
        limiter=RateLimiter(cfg.rpm, cfg.max_rpd, opts.root / ".bench_state" / "rpd.json"),
        embed_cache=EmbedCache(opts.root / ".cache" / "embeddings"),
    )


def _ledger_check(root: Path, cfg: RunConfig, methods: list[Method], allow_repeat: bool) -> None:
    ledger = root / "runs" / "test_ledger.jsonl"
    if cfg.split != "test" or not ledger.exists() or allow_repeat:
        return
    prior = [json.loads(x) for x in ledger.read_text(encoding="utf-8").splitlines() if x.strip()]
    for m in methods:
        for p in prior:
            if p["settings_hash"] == m.settings_hash and p["run_id"] != cfg.run_id:
                raise RunRefused(
                    f"test split already scored for {m.name} settings {m.settings_hash[:12]} "
                    f"in run {p['run_id']!r}. The test split is scored once per run: "
                    "change the settings through dev tuning, or pass --allow-repeat-test "
                    "and say so in the report."
                )


def _ledger_add(root: Path, cfg: RunConfig, methods: list[Method]) -> None:
    if cfg.split != "test":
        return
    ledger = root / "runs" / "test_ledger.jsonl"
    ledger.parent.mkdir(parents=True, exist_ok=True)
    with ledger.open("a", encoding="utf-8", newline="\n") as f:
        for m in methods:
            rec = {
                "run_id": cfg.run_id,
                "method": m.name,
                "settings_hash": m.settings_hash,
                "at": datetime.now(UTC).isoformat(timespec="seconds"),
            }
            f.write(json.dumps(rec) + "\n")


def _failure_row(
    base: dict[str, Any], exc: BaseException, calls: list, pricing: Pricing, billing: dict[str, str]
) -> ResultRow:
    return ResultRow(
        **base,
        answer_text="",
        error=f"{type(exc).__name__}: {str(exc)[:500]}",
        failure_kind=classify_failure(exc),  # type: ignore[arg-type]
        calls=calls,
        totals=totals_from_calls(calls, pricing, billing),
    )


def execute_run(cfg: RunConfig, opts: RunOptions) -> RunSummary:
    root = opts.root
    out_dir = opts.out_dir or root / "runs" / cfg.run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = CorpusPaths(
        manifest=root / cfg.corpus_dir / "manifest.json",
        pdf_cache=root / ".cache" / "pdfs",
        pages_dir=root / cfg.corpus_dir / "tenders",
    )
    manifest = load_manifest(paths.manifest)
    tenders = select_tenders(manifest, cfg.tender_ids)

    # Integrity: the frozen pages must be the locked pages.
    if not opts.skip_lock_check:
        problems = verify_lock(manifest, paths, [t.tender_id for t in tenders])
        if problems:
            raise RunRefused("corpus integrity check failed:\n  " + "\n  ".join(problems))

    # Golden rows: validate against the frozen text, run only confirmed rows of the split.
    golden_dir = root / cfg.golden_dir
    try:
        goldens = load_golden(golden_dir)
    except GoldenError as e:
        raise RunRefused("golden set is invalid:\n  " + "\n  ".join(e.problems)) from e
    split_path = golden_dir / "split.json"
    split = read_split(split_path) if split_path.exists() else None
    problems = validate_golden(goldens, manifest, page_text_map(paths, manifest), split)
    if problems:
        raise RunRefused("golden set is invalid:\n  " + "\n  ".join(problems[:20]))
    chosen_ids = {t.tender_id for t in tenders}
    todo = [g for g in scored_rows(goldens, cfg.split, cfg.tender_ids) if g.tender_id in chosen_ids]
    if not todo:
        raise RunRefused(f"no confirmed golden rows for split {cfg.split!r} in the chosen tenders")

    methods: list[tuple[Method, bool]] = [
        (build_method(s, reranker=opts.reranker, index_root=opts.index_root), False)
        for s in cfg.methods
    ]
    methods += [
        (build_method(s, reranker=opts.reranker, index_root=opts.index_root), True)
        for s in cfg.reference_arms
    ]
    _ledger_check(root, cfg, [m for m, _ in methods], opts.allow_repeat_test)

    client = build_client(cfg, opts, out_dir)
    pricing = client.pricing or Pricing.load(root / cfg.pricing_file)
    billing = {cfg.model.id: cfg.model.billing, cfg.embedding.id: cfg.embedding.billing}
    writer = ResultsWriter(out_dir / "results.jsonl")
    summary = RunSummary(cfg.run_id, out_dir, "running")

    manifest_doc = {
        "run_id": cfg.run_id,
        "started": datetime.now(UTC).isoformat(timespec="seconds"),
        "mode": opts.mode,
        "split": cfg.split,
        "runs": cfg.runs,
        "model": cfg.model.model_dump(mode="json"),
        "embedding": cfg.embedding.model_dump(mode="json"),
        "methods": [{**m.describe(), "tuning": _tuning(cfg, m)} for m, _ in methods],
        "pricing_file": cfg.pricing_file,
        "pricing_sha256": pricing.sha256,
        "answer_prompt_sha256": ANSWER_SYSTEM_SHA,
        "question_suffix": cfg.question_suffix,
        "corpus_lock_sha256": sha256_file(paths.lock) if paths.lock.exists() else None,
        "golden_questions": len(todo),
        "tenders": sorted(chosen_ids),
        "git_commit": _git(root, "rev-parse", "HEAD"),
        "git_dirty": bool(_git(root, "status", "--porcelain")),
        "python": platform.python_version(),
        "status": "running",
    }
    write_json(out_dir / "run.json", manifest_doc)
    write_json(out_dir / "config.json", cfg.model_dump(mode="json"))

    by_tender: dict[str, list[GoldenRow]] = {}
    for g in todo:
        by_tender.setdefault(g.tender_id, []).append(g)
    prepare_log = out_dir / "prepare.jsonl"
    stop: BaseException | None = None
    is_ref = {m.name: ref for m, ref in methods}

    try:
        for t in tenders:
            qs = by_tender.get(t.tender_id)
            if not qs:
                continue
            need_pdfs = any(m.name == "long_context_pdf" for m, _ in methods)
            tender = load_tender_data(t, paths, with_pdfs=need_pdfs)
            for method, _ in methods:
                pending = [
                    (g, i)
                    for g in qs
                    for i in range(cfg.runs)
                    if not writer.has(_key(cfg, method, g, i))
                ]
                summary.rows_skipped += len(qs) * cfg.runs - len(pending)
                if not pending:
                    continue
                opts.log(f"[{t.tender_id}] {method.name}: {len(pending)} rows")
                _run_method_on_tender(
                    cfg,
                    method,
                    tender,
                    pending,
                    client,
                    pricing,
                    billing,
                    writer,
                    prepare_log,
                    summary,
                    is_ref[method.name],
                    opts,
                )
    except (BudgetExceeded, SpendRefused, ReplayMiss) as e:
        stop = e
    finally:
        doc = dict(manifest_doc)
        doc["ended"] = datetime.now(UTC).isoformat(timespec="seconds")
        doc["rows_written"] = summary.rows_written
        doc["failures"] = summary.failures
        doc["prepare_cost_usd_list"] = summary.prepare_cost_usd_list
        doc["status"] = "complete" if stop is None else f"stopped: {type(stop).__name__}: {stop}"
        write_json(out_dir / "run.json", doc)
    summary.status = doc["status"]
    if stop is None:
        _ledger_add(root, cfg, [m for m, _ in methods])
    elif isinstance(stop, ReplayMiss):
        raise stop  # a replay miss means the fixture is incomplete: never score around it
    return summary


def _tuning(cfg: RunConfig, m: Method) -> dict[str, Any] | None:
    for spec in [*cfg.methods, *cfg.reference_arms]:
        if spec.name == m.name and spec.tuning:
            return spec.tuning.model_dump(mode="json")
    return None


def _key(cfg: RunConfig, method: Method, g: GoldenRow, run_idx: int):
    return (method.name, method.settings_hash, g.tender_id, g.fact_id, run_idx, cfg.run_id)


def _run_method_on_tender(
    cfg: RunConfig,
    method: Method,
    tender: TenderData,
    pending: list[tuple[GoldenRow, int]],
    client: ModelClient,
    pricing: Pricing,
    billing: dict[str, str],
    writer: ResultsWriter,
    prepare_log: Path,
    summary: RunSummary,
    is_reference: bool,
    opts: RunOptions,
) -> None:
    prep_error: BaseException | None = None
    with client.track() as prep_calls:
        t0 = time.perf_counter()
        try:
            prep: PrepareResult = method.prepare(tender, client)
        except (BudgetExceeded, SpendRefused, ReplayMiss):
            raise
        except Exception as e:
            prep_error = e
            prep = PrepareResult()
        prep_ms = int((time.perf_counter() - t0) * 1000)
    ptot = totals_from_calls(list(prep_calls), pricing, billing)
    ptot.latency_ms_local = prep.local_ms or prep_ms
    summary.prepare_cost_usd_list += ptot.cost_usd_list
    with prepare_log.open("a", encoding="utf-8", newline="\n") as f:
        f.write(
            json.dumps(
                {
                    "run_id": cfg.run_id,
                    "method": method.name,
                    "settings_hash": method.settings_hash,
                    "tender_id": tender.tender_id,
                    "totals": ptot.model_dump(mode="json"),
                    "diagnostics": prep.diagnostics,
                    "error": None
                    if prep_error is None
                    else f"{type(prep_error).__name__}: {prep_error}",
                }
            )
            + "\n"
        )

    def one(item: tuple[GoldenRow, int]) -> ResultRow:
        g, run_idx = item
        base = dict(
            run_id=cfg.run_id,
            method=method.name,
            method_version=method.version,
            settings_hash=method.settings_hash,
            tender_id=g.tender_id,
            fact_id=g.fact_id,
            run_idx=run_idx,
            bucket=tender.bucket,
            split=cfg.split,
            is_reference=is_reference,
        )
        if prep_error is not None:
            return _failure_row(base, prep_error, [], pricing, billing)
        with client.track() as calls:
            try:
                ans: MethodAnswer = method.answer(
                    g.question, tender, client, suffix=cfg.question_suffix
                )
            except (BudgetExceeded, SpendRefused, ReplayMiss):
                raise
            except Exception as e:
                return _failure_row(base, e, list(calls), pricing, billing)
        totals: Totals = totals_from_calls(list(calls), pricing, billing)
        totals.latency_ms_local = ans.local_ms
        totals.pages_shown_to_llm = ans.pages_shown
        totals.tokens_shown_to_llm = ans.tokens_shown
        return ResultRow(
            **base,
            answer_text=ans.answer_text,
            calls=list(calls),
            totals=totals,
            diagnostics=ans.diagnostics,
        )

    def work(item: tuple[GoldenRow, int]) -> None:
        row = one(item)
        writer.append(row)
        summary.rows_written += 1
        if row.failure_kind != "none":
            summary.failures += 1

    if cfg.concurrency == 1:
        for item in pending:
            work(item)
    else:
        with ThreadPoolExecutor(max_workers=cfg.concurrency) as pool:
            for fut in [pool.submit(work, it) for it in pending]:
                fut.result()  # re-raises a stop condition from a worker


def config_hash(cfg: RunConfig) -> str:
    return sha256_obj(cfg.model_dump(mode="json"))
