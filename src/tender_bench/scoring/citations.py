"""Page-citation parsing and scoring. Parsed from the final answer text only.

Accepted forms: [page 5], [Page 5], [pages 5, 7], [p. 5], (page 5), "page 5-7" (ranges are
expanded), "pages 5 and 7", [Page 5; Page 9]. Pages are global bundle page numbers. A cited
page outside 1..total_pages is counted invalid and never helps a score.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from tender_bench.scoring.normalize import fold_digits

_KEY = re.compile(r"\b(?:pages?|pgs?\.?|p\.)\s*", re.IGNORECASE)
_NUM_LIST = re.compile(
    r"\d+(?:\s*[-–]\s*\d+)?(?:\s*(?:,|;|&|and|\+)\s*(?:pages?\s*|pgs?\.?\s*|p\.\s*)?"
    r"\d+(?:\s*[-–]\s*\d+)?)*",
    re.IGNORECASE,
)
MAX_RANGE = 60  # a "page 1-500" citation is a guess, not a citation


def parse_citations(answer: str) -> list[int]:
    text = fold_digits(answer)
    pages: list[int] = []
    for m in _KEY.finditer(text):
        lm = _NUM_LIST.match(text, m.end())
        if not lm:
            continue
        for part in re.split(r"\s*(?:,|;|&|and|\+)\s*", lm.group(0), flags=re.IGNORECASE):
            part = re.sub(r"(?i)^(?:pages?|pgs?\.?|p\.)\s*", "", part.strip())
            rng = re.fullmatch(r"(\d+)\s*[-–]\s*(\d+)", part)
            if rng:
                lo, hi = int(rng[1]), int(rng[2])
                if lo <= hi and hi - lo < MAX_RANGE:
                    pages.extend(range(lo, hi + 1))
                continue
            if part.isdigit():
                pages.append(int(part))
    seen: set[int] = set()
    return [p for p in pages if not (p in seen or seen.add(p))]


@dataclass
class CiteScore:
    cited: list[int]
    invalid: list[int]
    hit: bool
    hit_tol1: bool
    precision: float | None
    recall: float | None


def score_citations(answer: str, expected_sets: list[list[int]], total_pages: int) -> CiteScore:
    cited_all = parse_citations(answer)
    valid = [p for p in cited_all if 1 <= p <= total_pages]
    invalid = [p for p in cited_all if not 1 <= p <= total_pages]
    cset = set(valid)
    sets = [set(s) for s in expected_sets]
    union = set().union(*sets) if sets else set()
    # any_of_sets: a hit means every page of at least one acceptable set is cited.
    hit = any(s <= cset for s in sets)
    near = cset | {p + d for p in cset for d in (-1, 1)}
    hit_tol1 = any(s <= near for s in sets)
    precision = (len(cset & union) / len(cset)) if cset else None
    recall = max((len(s & cset) / len(s) for s in sets), default=None)
    return CiteScore(valid, invalid, hit, hit_tol1, precision, recall)
