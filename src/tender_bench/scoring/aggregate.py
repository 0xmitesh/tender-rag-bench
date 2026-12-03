"""Aggregate scored rows per method and size bucket.

Reports the pre-registered quantities: correct_and_cited (headline), fact accuracy, citation
hit (exact and +/-1 page), citation precision and recall, not-found accuracy, false-abstain
rate, failure rate, cost per question (list price headline, cached and billed as secondary
columns), tokens, latency p50/p95 (provider + local, no rate-limit waits), run-to-run spread
and answer consistency.

Not here (out of scope for the harness PR): cluster bootstrap CIs and the tie rule. The data
needed for them is kept per row in results.jsonl.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable
from typing import Any

from tender_bench.schemas import ScoredRow


def percentile(values: list[float], q: float) -> float | None:
    """Nearest-rank percentile (q in 0..100)."""
    if not values:
        return None
    v = sorted(values)
    k = max(0, min(len(v) - 1, math.ceil(q / 100 * len(v)) - 1))
    return v[k]


def _rate(flags: list[bool | None]) -> float | None:
    known = [f for f in flags if f is not None]
    return (sum(known) / len(known)) if known else None


def _mean(vals: list[float | None]) -> float | None:
    known = [v for v in vals if v is not None]
    return (sum(known) / len(known)) if known else None


def _cell(rows: list[ScoredRow]) -> dict[str, Any]:
    scored = [r for r in rows if not r.scores.needs_judge]
    answerable = [r for r in scored if r.answer_type != "not_found"]
    not_found = [r for r in scored if r.answer_type == "not_found"]
    n = len(rows)
    totals = [r.row.totals for r in rows]
    lat = [(t.latency_ms_provider + t.latency_ms_local) / 1000 for t in totals]
    per_run: dict[int, list[bool | None]] = defaultdict(list)
    for r in scored:
        per_run[r.row.run_idx].append(r.scores.correct_and_cited)
    run_rates = [x for x in (_rate(v) for v in per_run.values()) if x is not None]
    by_q: dict[tuple[str, str], list[bool]] = defaultdict(list)
    for r in scored:
        if r.scores.correct_and_cited is not None:
            by_q[(r.row.tender_id, r.row.fact_id)].append(r.scores.correct_and_cited)
    multi = [v for v in by_q.values() if len(v) > 1]
    return {
        "n": n,
        "n_unscored": n - len(scored),
        "correct_and_cited": _rate([r.scores.correct_and_cited for r in scored]),
        "fact_accuracy": _mean([r.scores.fact for r in scored]),
        "cite_hit": _rate([r.scores.cite_hit for r in answerable]),
        "cite_hit_tol1": _rate([r.scores.cite_hit_tol1 for r in answerable]),
        "cite_precision": _mean([r.scores.cite_precision for r in answerable]),
        "cite_recall": _mean([r.scores.cite_recall for r in answerable]),
        "invalid_citation_rate": _rate([bool(r.scores.invalid_cited_pages) for r in answerable]),
        "not_found_accuracy": _rate([r.scores.not_found_correct for r in not_found]),
        "false_abstain_rate": _rate([r.scores.false_abstain for r in answerable]),
        "failure_rate": _rate([r.scores.failure for r in rows]),
        "n_answerable": len(answerable),
        "n_not_found": len(not_found),
        "cost_usd_list_per_q": _mean([t.cost_usd_list for t in totals]),
        "cost_usd_cached_per_q": _mean([t.cost_usd_cached for t in totals]),
        "cost_usd_billed_per_q": _mean([t.cost_usd_billed for t in totals]),
        "in_tok_per_q": _mean([float(t.in_tok) for t in totals]),
        "out_tok_per_q": _mean([float(t.out_tok + t.thinking_tok) for t in totals]),
        "embed_tok_per_q": _mean([float(t.embed_tok) for t in totals]),
        "chat_calls_per_q": _mean([float(t.chat_calls) for t in totals]),
        "tokens_shown_per_q": _mean([float(t.tokens_shown_to_llm) for t in totals]),
        "latency_s_p50": percentile(lat, 50),
        "latency_s_p95": percentile(lat, 95),
        "wait_s_mean": _mean([t.wait_ms / 1000 for t in totals]),
        "run_spread": (max(run_rates) - min(run_rates)) if len(run_rates) > 1 else None,
        "consistency": _rate([len(set(v)) == 1 for v in multi]) if multi else None,
    }


def aggregate(scored: Iterable[ScoredRow]) -> dict[str, Any]:
    """Return {"methods": {method: {"all": cell, "by_bucket": {bucket: cell}}}}.

    Reference arms are kept apart under "reference" and never mixed into the head-to-head.
    """
    groups: dict[tuple[bool, str], list[ScoredRow]] = defaultdict(list)
    for s in scored:
        groups[(s.row.is_reference, s.row.method)].append(s)
    out: dict[str, Any] = {"methods": {}, "reference": {}}
    for (is_ref, method), rows in sorted(groups.items()):
        buckets: dict[str, list[ScoredRow]] = defaultdict(list)
        for r in rows:
            buckets[r.row.bucket].append(r)
        out["reference" if is_ref else "methods"][method] = {
            "all": _cell(rows),
            "by_bucket": {b: _cell(v) for b, v in sorted(buckets.items())},
        }
    return out
