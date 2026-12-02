"""The judge interface and the model-backed judge.

The judge sees only what it needs: the question, the expected answer (value, items, aliases),
the evidence quotes, and the answer under test. It never sees which method produced the answer
(blind), runs at temperature 0, and must come from a different model family than the answering
model (enforced in RunConfig). It is asked only about the residue the deterministic normalisers
could not decide.

Calibration: sample_for_calibration() draws answers for a human to label blind; cohen_kappa()
compares human and judge labels. Publish both with the judge prompt hash.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from typing import Any, Protocol

from tender_bench.hashing import sha256_text
from tender_bench.llm.client import ModelClient
from tender_bench.schemas import GoldenRow, ScoredRow

JUDGE_PROMPT_VERSION = "judge-v1"
JUDGE_SYSTEM = (
    "You grade an answer to a question about an Indian public tender against a reference. "
    "You are given the question, the reference answer (and accepted aliases or items), the "
    "evidence quote from the tender, and the answer to grade. Ignore page citations and "
    "style. Grade only whether the facts match the reference.\n"
    "Return JSON with keys:\n"
    '  "verdict": "correct" | "partial" | "incorrect"\n'
    '  "abstained": true if the answer says the information is not available, else false\n'
    '  "reason": one short sentence\n'
    "Rules: numbers, dates and amounts are correct only if they equal the reference after "
    "unit and format conversion (2.5 lakh = 2,50,000). An answer that gives the reference "
    "value together with a different, conflicting value is incorrect. For a list, correct "
    "means every reference item is present and no wrong item is added; partial means some "
    "reference items are present. For a corrigendum question the amended value must be the "
    "answer. For a conflict question both values must be reported. Do not use outside "
    "knowledge."
)
JUDGE_PROMPT_SHA = sha256_text(JUDGE_SYSTEM + JUDGE_PROMPT_VERSION)
_VERDICT = {"correct": 1.0, "partial": 0.5, "incorrect": 0.0}


@dataclass
class JudgeInput:
    question: str
    answer_type: str
    expected_value: str | None
    expected_items: list[str] | None
    aliases: list[str]
    evidence: list[str]
    answer: str
    extra: dict[str, Any] = field(default_factory=dict)  # conflict/corrigendum values


@dataclass
class JudgeVerdict:
    fact: float | None  # 1.0 correct, 0.5 partial, 0.0 incorrect, None if unusable
    abstained: bool | None = None
    reason: str = ""


class Judge(Protocol):
    prompt_sha: str

    def judge(self, ji: JudgeInput) -> JudgeVerdict: ...


def judge_input(g: GoldenRow, answer: str) -> JudgeInput:
    extra: dict[str, Any] = {}
    if g.conflict:
        extra["conflicting_values_all_must_be_reported"] = [v.value for v in g.conflict.values]
    if g.corrigendum:
        extra["original_value"] = g.corrigendum.original.value
        extra["amended_value_is_the_answer"] = g.corrigendum.amended.value
    if g.not_found:
        extra["note"] = "The tender does not contain this answer. Abstaining is correct."
    return JudgeInput(
        question=g.question,
        answer_type=g.answer_type,
        expected_value=g.expected.value,
        expected_items=g.expected.items,
        aliases=g.expected.aliases,
        evidence=[e.quote for e in g.evidence],
        answer=answer,
        extra=extra,
    )


class LLMJudge:
    prompt_sha = JUDGE_PROMPT_SHA

    def __init__(self, client: ModelClient, temperature: float = 0.0):
        self.client = client
        self.temperature = temperature

    def judge(self, ji: JudgeInput) -> JudgeVerdict:
        payload = {
            "question": ji.question,
            "answer_type": ji.answer_type,
            "reference": {
                "value": ji.expected_value,
                "items": ji.expected_items,
                "aliases": ji.aliases,
                **ji.extra,
            },
            "evidence_quotes": ji.evidence,
            "answer_to_grade": ji.answer,
        }
        messages = [
            {"role": "system", "content": JUDGE_SYSTEM},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False, indent=1)},
        ]
        r = self.client.chat(
            messages, temperature=self.temperature, response_format={"type": "json_object"}
        )
        try:
            data = json.loads(r.text)
            fact = _VERDICT[str(data["verdict"]).strip().lower()]
            abst = data.get("abstained")
            return JudgeVerdict(
                fact, abst if isinstance(abst, bool) else None, str(data.get("reason", ""))[:300]
            )
        except (ValueError, KeyError, TypeError):
            return JudgeVerdict(None, None, "unparseable judge output")


class FakeJudge:
    """Scripted judge for tests: returns the verdict a callable (or a fixed value) decides."""

    prompt_sha = "fake-judge"

    def __init__(self, decide: Any = 1.0):
        self.decide = decide
        self.seen: list[JudgeInput] = []

    def judge(self, ji: JudgeInput) -> JudgeVerdict:
        self.seen.append(ji)
        v = self.decide(ji) if callable(self.decide) else self.decide
        if isinstance(v, JudgeVerdict):
            return v
        return JudgeVerdict(v, None, "fake")


# --------------------------------------------------------------------------- calibration


def sample_for_calibration(
    scored: list[ScoredRow], n: int = 100, seed: int = 20261202
) -> list[ScoredRow]:
    """Stratified by answer_type, then by method, so every kind of answer is labelled.

    Seeded, so the same inputs give the same sample. Only judged rows are eligible: the point
    is to measure the judge where it was used.
    """
    pool = [s for s in scored if s.scores.judge_used]
    rng = random.Random(seed)
    rng.shuffle(pool)
    buckets: dict[tuple[str, str], list[ScoredRow]] = {}
    for s in pool:
        buckets.setdefault((s.answer_type, s.row.method), []).append(s)
    out: list[ScoredRow] = []
    keys = sorted(buckets)
    while len(out) < min(n, len(pool)):
        progressed = False
        for k in keys:
            if buckets[k] and len(out) < n:
                out.append(buckets[k].pop())
                progressed = True
        if not progressed:
            break
    return out


def cohen_kappa(a: list[str], b: list[str]) -> float:
    """Cohen's kappa for two raters over the same items (categorical labels)."""
    if len(a) != len(b) or not a:
        raise ValueError("kappa needs two equal-length, non-empty label lists")
    n = len(a)
    labels = sorted(set(a) | set(b))
    po = sum(1 for x, y in zip(a, b, strict=True) if x == y) / n
    pe = sum((a.count(lab) / n) * (b.count(lab) / n) for lab in labels)
    if pe == 1.0:
        return 1.0
    return (po - pe) / (1 - pe)
