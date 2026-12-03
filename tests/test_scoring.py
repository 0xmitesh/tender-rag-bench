from __future__ import annotations

from datetime import date
from decimal import Decimal

import pytest

from tender_bench.schemas import (
    ConfirmedBy,
    ConflictBlock,
    ConflictValue,
    CorrigendumBlock,
    CorrigendumSide,
    DraftedBy,
    Evidence,
    Expected,
    GoldenRow,
    NotFoundBlock,
    ResultRow,
    Totals,
)
from tender_bench.scoring.abstain import asserts_value, is_abstain
from tender_bench.scoring.aggregate import aggregate, percentile
from tender_bench.scoring.citations import parse_citations, score_citations
from tender_bench.scoring.judge import (
    FakeJudge,
    JudgeVerdict,
    cohen_kappa,
    sample_for_calibration,
)
from tender_bench.scoring.normalize import (
    list_recall,
    parse_amounts,
    parse_dates,
    parse_durations,
    typed_fact,
)
from tender_bench.scoring.scorer import score_row


@pytest.mark.parametrize(
    "text",
    [
        "Rs. 2,50,000/-",
        "INR 250000",
        "₹ 2.5 lakh",
        "rupees two and a half lakh is Rs 2.50 Lakhs",
        "Rs.2,50,000 [page 2]",
        "रू २,५०,०००/-",
    ],
)
def test_amount_formats_agree(text):
    assert Decimal(250000) in parse_amounts(text)


def test_amount_crore_and_no_false_money():
    assert Decimal(12500000) in parse_amounts("Rs. 1.25 crore")
    assert parse_amounts("within 12 months of 2026, see clause 14") == set()


@pytest.mark.parametrize(
    "text",
    ["15-03-2027", "15/03/2027", "15.03.2027", "15th March 2027", "March 15, 2027", "2027-03-15"],
)
def test_date_formats_agree(text):
    assert parse_dates(text) == {date(2027, 3, 15)}


def test_duration_forms():
    assert parse_durations("twelve (12) months") == parse_durations("12 months")
    assert parse_durations("1 year") == parse_durations("12 months")
    assert parse_durations("2 weeks") == parse_durations("14 days")


def test_typed_fact_decides_only_when_safe():
    amt = Expected(value="Rs. 2,50,000", normalized={"kind": "amount", "rupees": "250000"})
    assert typed_fact("amount", amt, "The EMD is Rs. 2.5 lakh [page 2].") == 1.0
    assert typed_fact("amount", amt, "The EMD is Rs. 5,00,000.") == 0.0
    # Two different candidates: undecidable here, the judge decides.
    assert typed_fact("amount", amt, "Rs. 2,50,000 or Rs. 5,00,000") is None
    assert typed_fact("amount", amt, "two and a half lakh") is None
    dt = Expected(value="15-03-2027", normalized={"kind": "date", "iso": "2027-03-15"})
    assert typed_fact("date", dt, "Extended to 15th March 2027") == 1.0
    assert typed_fact("date", dt, "28-02-2027") == 0.0
    b = Expected(value="yes")
    assert typed_fact("boolean", b, "Yes, it is required.") == 1.0
    assert typed_fact("boolean", b, "No.") == 0.0
    e = Expected(value="Open", aliases=["open tender", "e-tender"])
    assert typed_fact("enum", e, "It is an open tender") == 1.0


def test_list_recall():
    assert (
        list_recall(["PAN card", "GST certificate"], "Needs a pan card and GST Certificate") == 1.0
    )
    assert list_recall(["PAN card", "GST certificate"], "PAN card only") == 0.5


def test_citation_parser_forms():
    assert parse_citations("x [page 5]") == [5]
    assert parse_citations("x [Page 5] y [PAGE 9]") == [5, 9]
    assert parse_citations("[pages 5, 7]") == [5, 7]
    assert parse_citations("see [p. 12]") == [12]
    assert parse_citations("on page 5-7") == [5, 6, 7]
    assert parse_citations("pages 5 and 8") == [5, 8]
    assert parse_citations("[Page 5; Page 9]") == [5, 9]
    assert parse_citations("no citation here, 5 days") == []
    assert parse_citations("page 1-900") == []  # a guess, not a citation


def test_citation_scoring_any_of_sets_and_invalid():
    s = score_citations("answer [page 2] [page 99]", [[2], [3, 4]], total_pages=6)
    assert s.hit and s.invalid == [99] and s.cited == [2]
    miss = score_citations("answer [page 3]", [[3, 4]], total_pages=6)
    assert not miss.hit and miss.hit_tol1 and miss.recall == 0.5
    assert score_citations("none", [[1]], 6).precision is None


def test_abstain_detection():
    assert is_abstain("NOT_FOUND")
    assert is_abstain("not found")
    assert is_abstain("The document does not specify the penalty.")
    assert not is_abstain("Rs. 2,50,000 [page 2]")
    assert not is_abstain("")
    assert asserts_value("NOT_FOUND, but maybe Rs. 5 lakh")
    assert not asserts_value("NOT_FOUND")


# ------------------------------------------------------------------ scorer


def golden(**kw) -> GoldenRow:
    base = dict(
        fact_id="q1",
        tender_id="T1",
        question="What is the EMD amount?",
        category="emd",
        answer_type="amount",
        expected=Expected(value="Rs. 2,50,000", normalized={"kind": "amount", "rupees": "250000"}),
        expected_pages=[[2]],
        evidence=[Evidence(page=2, quote="EMD is Rs. 2,50,000")],
        split="dev",
        status="confirmed",
        drafted_by=DraftedBy(kind="human", id="t"),
        confirmed_by=ConfirmedBy(who="o", role="owner", date="2026-12-02", method="page-flip"),
    )
    base.update(kw)
    return GoldenRow(**base)


def result(answer: str, method="m", run_idx=0, bucket="small", **kw) -> ResultRow:
    return ResultRow(
        run_id="r",
        method=method,
        method_version="1",
        settings_hash="h",
        tender_id="T1",
        fact_id="q1",
        run_idx=run_idx,
        bucket=bucket,
        split="dev",
        answer_text=answer,
        **kw,
    )


def test_correct_and_cited_needs_both():
    g = golden()
    both = score_row(g, result("Rs. 2,50,000 [page 2]"), 6)
    assert both.scores.correct_and_cited is True
    no_cite = score_row(g, result("Rs. 2,50,000"), 6)
    assert no_cite.scores.fact == 1.0 and no_cite.scores.correct_and_cited is False
    wrong_page = score_row(g, result("Rs. 2,50,000 [page 5]"), 6)
    assert wrong_page.scores.cite_hit is False and wrong_page.scores.correct_and_cited is False
    wrong_val = score_row(g, result("Rs. 9,00,000 [page 2]"), 6)
    assert wrong_val.scores.fact == 0.0 and wrong_val.scores.correct_and_cited is False


def test_false_abstain_is_a_miss_and_flagged():
    s = score_row(golden(), result("NOT_FOUND"), 6)
    assert s.scores.false_abstain is True and s.scores.correct_and_cited is False


def test_not_found_rows():
    g = golden(
        answer_type="not_found",
        expected=Expected(),
        expected_pages=[],
        evidence=[],
        not_found=NotFoundBlock(reason="absent"),
    )
    assert score_row(g, result("NOT_FOUND"), 6).scores.not_found_correct is True
    halluc = score_row(g, result("The fee is Rs. 5,000 [page 3]"), 6)
    assert halluc.scores.not_found_correct is False and halluc.scores.correct_and_cited is False
    both = score_row(g, result("NOT_FOUND, probably Rs. 5,000"), 6)
    assert both.scores.not_found_correct is False


def test_failure_is_incorrect_and_flagged():
    s = score_row(golden(), result("", failure_kind="context_overflow", error="too big"), 6)
    assert s.scores.failure and s.scores.correct_and_cited is False and s.scores.fact == 0.0


def test_judge_used_only_for_the_residue():
    g = golden()
    j = FakeJudge(1.0)
    score_row(g, result("Rs. 2,50,000 [page 2]"), 6, j)
    assert j.seen == []  # decided deterministically
    s = score_row(g, result("two and a half lakh rupees [page 2]"), 6, j)
    assert len(j.seen) == 1 and s.scores.judge_used and s.scores.correct_and_cited is True


def test_without_judge_residue_is_flagged_not_guessed():
    s = score_row(golden(), result("two and a half lakh rupees [page 2]"), 6, None)
    assert s.scores.needs_judge and s.scores.fact is None and s.scores.correct_and_cited is None


def test_judge_unusable_verdict_stays_unscored():
    s = score_row(
        golden(), result("two and a half lakh [page 2]"), 6, FakeJudge(JudgeVerdict(None))
    )
    assert s.scores.needs_judge and s.scores.correct_and_cited is None


def test_corrigendum_needs_amended_value_and_amending_page():
    g = golden(
        answer_type="corrigendum",
        expected=Expected(value="15-03-2027"),
        expected_pages=[[5]],
        evidence=[Evidence(page=5, quote="extended to 15-03-2027")],
        corrigendum=CorrigendumBlock(
            original=CorrigendumSide(value="28-02-2027", pages=[1]),
            amended=CorrigendumSide(value="15-03-2027", pages=[5]),
        ),
    )
    ok = score_row(g, result("Extended to 15-03-2027 (was 28-02-2027) [page 5] [page 1]"), 6)
    assert ok.scores.correct_and_cited is True
    stale = score_row(g, result("The last date is 28-02-2027 [page 1]"), 6)
    assert stale.scores.fact == 0.0 and stale.scores.correct_and_cited is False


def test_conflict_needs_both_values_each_cited():
    g = golden(
        answer_type="conflict",
        expected=Expected(),
        expected_pages=[[2, 3]],
        evidence=[Evidence(page=2, quote="completion 12 months")],
        conflict=ConflictBlock(
            values=[
                ConflictValue(value="12 months", pages=[2]),
                ConflictValue(value="18 months", pages=[3]),
            ]
        ),
    )
    ok = score_row(g, result("12 months [page 2] but 18 months [page 3]"), 6)
    assert ok.scores.correct_and_cited is True
    one = score_row(g, result("12 months [page 2]"), 6, FakeJudge(0.0))
    assert one.scores.correct_and_cited is False


# ------------------------------------------------------------------ aggregate


def test_percentile_nearest_rank():
    assert percentile([1, 2, 3, 4, 5], 50) == 3
    assert percentile([1, 2, 3, 4, 5], 95) == 5
    assert percentile([], 50) is None


def test_aggregate_buckets_runs_and_reference_separation():
    g = golden()
    rows = []
    for run in range(3):
        ans = "Rs. 2,50,000 [page 2]" if run < 2 else "Rs. 1 [page 2]"
        r = result(ans, run_idx=run)
        r.totals = Totals(cost_usd_list=0.01, latency_ms_provider=2000, latency_ms_local=100)
        rows.append(score_row(g, r, 6))
    ref = result("Rs. 2,50,000 [page 2]", method="long_context_pdf", is_reference=True)
    rows.append(score_row(g, ref, 6))
    agg = aggregate(rows)
    cell = agg["methods"]["m"]["by_bucket"]["small"]
    assert cell["n"] == 3 and round(cell["correct_and_cited"], 3) == round(2 / 3, 3)
    assert cell["run_spread"] == 1.0 and cell["consistency"] == 0.0
    assert cell["cost_usd_list_per_q"] == pytest.approx(0.01)
    assert cell["latency_s_p50"] == pytest.approx(2.1)
    assert "long_context_pdf" in agg["reference"] and "long_context_pdf" not in agg["methods"]


def test_aggregate_excludes_unjudged_rows_from_rates():
    g = golden()
    s = score_row(g, result("two and a half lakh [page 2]"), 6, None)
    cell = aggregate([s])["methods"]["m"]["all"]
    assert cell["n"] == 1 and cell["n_unscored"] == 1 and cell["correct_and_cited"] is None


def test_kappa_and_calibration_sampling():
    assert cohen_kappa(["a", "b", "a", "b"], ["a", "b", "a", "b"]) == 1.0
    assert cohen_kappa(["a", "a", "b", "b"], ["a", "b", "a", "b"]) == 0.0
    with pytest.raises(ValueError):
        cohen_kappa([], [])
    g = golden()
    j = FakeJudge(1.0)
    rows = [score_row(g, result(f"two lakh fifty thousand [page 2] {i}"), 6, j) for i in range(30)]
    a = sample_for_calibration(rows, n=10, seed=1)
    b = sample_for_calibration(rows, n=10, seed=1)
    assert len(a) == 10 and [x.row.answer_text for x in a] == [x.row.answer_text for x in b]
