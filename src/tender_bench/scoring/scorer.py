"""Score one result row against its golden row.

Headline: correct_and_cited = the fact is right AND the cited pages hit an acceptable page set.
On not_found rows the honest answer is the correct one: correct_and_cited = not_found_correct
(the answer abstains and asserts no concrete value). On answerable rows an abstention is a miss
and is counted as false_abstain, so a method cannot win by always saying NOT_FOUND.

Failures (errors, timeouts, context overflow, budget) are scored as incorrect and flagged,
never dropped. When the judge is needed but absent, the fact stays None and needs_judge is set:
such rows are excluded from rates and counted, never guessed.
"""

from __future__ import annotations

from collections.abc import Iterable

from tender_bench.schemas import TYPED, GoldenRow, ResultRow, ScoredRow, Scores
from tender_bench.scoring.abstain import asserts_value, is_abstain
from tender_bench.scoring.citations import score_citations
from tender_bench.scoring.judge import Judge, judge_input
from tender_bench.scoring.normalize import list_recall, typed_fact, value_present


def _failure(g: GoldenRow) -> Scores:
    nf = g.answer_type == "not_found"
    return Scores(
        fact=0.0,
        cite_hit=None if nf else False,
        cite_hit_tol1=None if nf else False,
        correct_and_cited=False,
        abstained=False,
        not_found_correct=False if nf else None,
        false_abstain=None if nf else False,
        failure=True,
    )


def _fact_for_answerable(g: GoldenRow, answer: str) -> float | None:
    """Deterministic fact score, or None when the judge must decide."""
    t = g.answer_type
    if t in TYPED:
        return typed_fact(t, g.expected, answer)
    if t == "list":
        recall = list_recall(g.expected.items or [], answer)
        return 1.0 if recall >= 1.0 else None
    if t == "conflict" and g.conflict:
        res = [value_present(v.value, answer) for v in g.conflict.values]
        return 1.0 if all(r is True for r in res) else None
    if t == "corrigendum" and g.corrigendum:
        res = value_present(g.corrigendum.amended.value, answer)
        if res is True:
            return 1.0
        if res is False:
            return 0.0
        return None
    return None  # text


def _cite_hit(g: GoldenRow, cited: list[int], base_hit: bool, base_tol1: bool) -> tuple[bool, bool]:
    cset = set(cited)
    near = cset | {p + d for p in cset for d in (-1, 1)}
    if g.answer_type == "conflict" and g.conflict:
        return (
            all(set(v.pages) & cset for v in g.conflict.values),
            all(set(v.pages) & near for v in g.conflict.values),
        )
    if g.answer_type == "corrigendum" and g.corrigendum:
        amend = set(g.corrigendum.amended.pages)
        return bool(amend & cset), bool(amend & near)
    return base_hit, base_tol1


def score_row(
    g: GoldenRow, row: ResultRow, total_pages: int, judge: Judge | None = None
) -> ScoredRow:
    if row.failure_kind != "none" or row.error:
        return ScoredRow(row=row, answer_type=g.answer_type, scores=_failure(g))
    answer = row.answer_text
    abstained = is_abstain(answer)

    if g.answer_type == "not_found":
        ok = abstained and not asserts_value(answer)
        s = Scores(
            fact=1.0 if ok else 0.0,
            abstained=abstained,
            not_found_correct=ok,
            correct_and_cited=ok,
        )
        return ScoredRow(row=row, answer_type=g.answer_type, scores=s)

    cs = score_citations(answer, g.expected_pages, total_pages)
    hit, hit1 = _cite_hit(g, cs.cited, cs.hit, cs.hit_tol1)
    s = Scores(
        cite_hit=hit,
        cite_hit_tol1=hit1,
        cite_precision=cs.precision,
        cite_recall=cs.recall,
        invalid_cited_pages=cs.invalid,
        cited_pages=cs.cited,
        abstained=abstained,
        false_abstain=abstained,
    )
    if abstained:
        s.fact = 0.0
    else:
        s.fact = _fact_for_answerable(g, answer)
        if s.fact is None:
            if judge is None:
                s.needs_judge = True
            else:
                v = judge.judge(judge_input(g, answer))
                s.judge_used = True
                s.judge_reason = v.reason
                s.fact = v.fact
                s.needs_judge = v.fact is None
    if s.fact is not None:
        s.correct_and_cited = s.fact >= 1.0 and hit
    return ScoredRow(row=row, answer_type=g.answer_type, scores=s)


def score_rows(
    goldens: dict[tuple[str, str], GoldenRow],
    rows: Iterable[ResultRow],
    pages_by_tender: dict[str, int],
    judge: Judge | None = None,
) -> list[ScoredRow]:
    out: list[ScoredRow] = []
    for r in rows:
        g = goldens.get((r.tender_id, r.fact_id))
        if g is None:
            raise KeyError(f"result row for unknown golden fact {r.tender_id}/{r.fact_id}")
        out.append(score_row(g, r, pages_by_tender[r.tender_id], judge))
    return out
