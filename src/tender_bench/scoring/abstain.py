"""Abstention detection. The shared suffix asks for the exact token NOT_FOUND.

An answer abstains when it contains the NOT_FOUND token, or when it is short and says in plain
words that the document lacks the answer. An answer that abstains AND asserts a value is a
hallucination on a not_found question, so the scorer also checks `asserts_value`.
"""

from __future__ import annotations

import re

from tender_bench.scoring.normalize import (
    parse_amounts,
    parse_dates,
    parse_durations,
    strip_citations,
)

_TOKEN = re.compile(r"\bNOT[\s_-]?FOUND\b", re.IGNORECASE)
_PHRASES = re.compile(
    r"(does not (?:contain|mention|specify|state|provide)|do not (?:contain|mention|specify)"
    r"|(?:is|are) not (?:specified|mentioned|stated|provided|available|found)"
    r"|no (?:such )?(?:information|mention|details?)|cannot (?:find|be found|determine)"
    r"|could not (?:find|locate)|unable to (?:find|locate))",
    re.IGNORECASE,
)
SHORT = 300


def is_abstain(answer: str) -> bool:
    body = answer.strip()
    if not body:
        return False
    if _TOKEN.search(body):
        return True
    return len(body) <= SHORT and bool(_PHRASES.search(body))


def asserts_value(answer: str) -> bool:
    """True when the answer states a concrete amount, date or duration."""
    body = strip_citations(answer)
    return bool(parse_amounts(body) or parse_dates(body) or parse_durations(body))
