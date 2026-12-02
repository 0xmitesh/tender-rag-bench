"""Deterministic answer matching for typed facts. Handles Indian formats.

Rule: decide deterministically only when the decision is safe. When the answer holds zero or
several different candidate values, or the type is free text, return None and let the judge
decide. The judge therefore sees only the residue, which keeps judge cost and variance down.

Handled: Rs. / INR / rupee sign, "/-", lakh/lac/crore/thousand/million, Indian digit
grouping (2,50,000), Unicode digits (Devanagari, Tamil, ...), dd-mm-yyyy and dd/mm/yyyy
(day first), ISO dates, "15th Dec 2026", "December 15, 2026", durations in days/weeks/
months/years including number words. "30 days" vs "one month" is NOT converted: use aliases.
"""

from __future__ import annotations

import contextlib
import re
import unicodedata
from datetime import date
from decimal import Decimal, InvalidOperation
from typing import Any

from tender_bench.schemas import Expected

_CITATION = re.compile(r"[\[(][^\])]*\b(?:pages?|pgs?|p\.)[^\])]*[\])]", re.IGNORECASE)
_MONTHS = {
    m: i
    for i, names in enumerate(
        [
            ("jan", "january"),
            ("feb", "february"),
            ("mar", "march"),
            ("apr", "april"),
            ("may",),
            ("jun", "june"),
            ("jul", "july"),
            ("aug", "august"),
            ("sep", "sept", "september"),
            ("oct", "october"),
            ("nov", "november"),
            ("dec", "december"),
        ],
        1,
    )
    for m in names
}
_MONTH_RE = "|".join(sorted(_MONTHS, key=len, reverse=True))
_DATE_NUM = re.compile(r"\b(\d{1,2})\s*[-/.]\s*(\d{1,2})\s*[-/.]\s*(\d{4}|\d{2})\b")
_DATE_ISO = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
_DATE_DMY = re.compile(
    rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?({_MONTH_RE})\w*\.?,?\s+(\d{{4}})\b", re.I
)
_DATE_MDY = re.compile(
    rf"\b({_MONTH_RE})\w*\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?,?\s+(\d{{4}})\b", re.I
)
_UNITS = {
    "thousand": Decimal(1000),
    "lakh": Decimal(100000),
    "lakhs": Decimal(100000),
    "lac": Decimal(100000),
    "lacs": Decimal(100000),
    "crore": Decimal(10**7),
    "crores": Decimal(10**7),
    "cr": Decimal(10**7),
    "crs": Decimal(10**7),
    "million": Decimal(10**6),
    "mn": Decimal(10**6),
}
_AMOUNT = re.compile(
    r"(?P<cur>rs\.?|inr|rupees?|₹)?\s*"
    r"(?P<num>\d{1,3}(?:,\d{2,3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
    r"\s*(?P<unit>crores?|crs?\b\.?|lakhs?|lacs?|thousand|million|mn\b)?"
    r"\s*(?P<slash>/-)?",
    re.IGNORECASE,
)
_NUMBER = re.compile(r"\d{1,3}(?:,\d{2,3})+(?:\.\d+)?|\d+(?:\.\d+)?")
_WORDS = {
    **{
        w: i
        for i, w in enumerate(
            [
                "zero",
                "one",
                "two",
                "three",
                "four",
                "five",
                "six",
                "seven",
                "eight",
                "nine",
                "ten",
                "eleven",
                "twelve",
            ]
        )
    },
    "fifteen": 15,
    "twenty": 20,
    "thirty": 30,
    "forty-five": 45,
    "sixty": 60,
    "ninety": 90,
}
_DURATION = re.compile(
    r"(?P<n>\d+(?:\.\d+)?|" + "|".join(sorted(_WORDS, key=len, reverse=True)) + r")"
    r"(?:\s*\(\s*\d+\s*\))?\s*-?\s*(?P<u>days?|weeks?|months?|years?)\b",
    re.I,
)
# Month-family and day-family durations are not mixed (365 days vs 12 months is an alias call).
_DUR_FACTOR = {"day": ("d", 1), "week": ("d", 7), "month": ("m", 1), "year": ("m", 12)}


def fold_digits(text: str) -> str:
    """Map any Unicode decimal digit (Devanagari, Tamil, ...) to ASCII."""
    out = []
    for ch in text:
        if ch.isdigit() and not ch.isascii():
            try:
                out.append(str(unicodedata.decimal(ch)))
                continue
            except (ValueError, TypeError):
                pass
        out.append(ch)
    return "".join(out)


def strip_citations(text: str) -> str:
    return _CITATION.sub(" ", text)


def _clean(text: str) -> str:
    return fold_digits(strip_citations(text))


def _blank_dates(text: str) -> str:
    for rx in (_DATE_ISO, _DATE_NUM, _DATE_DMY, _DATE_MDY):
        text = rx.sub(" ", text)
    return text


def _dec(s: str) -> Decimal | None:
    try:
        return Decimal(s.replace(",", ""))
    except InvalidOperation:
        return None


def parse_amounts(text: str) -> set[Decimal]:
    """Rupee amounts. A bare number counts only with a currency marker, a unit, '/-' or Indian
    digit grouping, so years, clause numbers and durations are not read as money."""
    t = _blank_dates(_clean(text))
    t = _DURATION.sub(" ", t)
    found: set[Decimal] = set()
    for m in _AMOUNT.finditer(t):
        num = _dec(m.group("num"))
        if num is None:
            continue
        unit = (m.group("unit") or "").lower().rstrip(".")
        marked = bool(m.group("cur") or unit or m.group("slash") or "," in m.group("num"))
        if not marked:
            continue
        mult = _UNITS.get(unit, Decimal(1))
        found.add((num * mult).normalize())
    return found


def parse_dates(text: str) -> set[date]:
    t = _clean(text)
    found: set[date] = set()

    def add(y: int, mo: int, d: int) -> None:
        with contextlib.suppress(ValueError):
            found.add(date(y + 2000 if y < 100 else y, mo, d))

    for m in _DATE_ISO.finditer(t):
        add(int(m[1]), int(m[2]), int(m[3]))
    for m in _DATE_NUM.finditer(t):
        add(int(m[3]), int(m[2]), int(m[1]))  # day first
    for m in _DATE_DMY.finditer(t):
        add(int(m[3]), _MONTHS[m[2].lower()], int(m[1]))
    for m in _DATE_MDY.finditer(t):
        add(int(m[3]), _MONTHS[m[1].lower()], int(m[2]))
    return found


def parse_durations(text: str) -> set[tuple[str, Decimal]]:
    out: set[tuple[str, Decimal]] = set()
    for m in _DURATION.finditer(_clean(text)):
        raw = m.group("n").lower()
        n = Decimal(_WORDS[raw]) if raw in _WORDS else _dec(raw)
        if n is None:
            continue
        family, factor = _DUR_FACTOR[m.group("u").lower().rstrip("s")]
        out.add((family, (n * factor).normalize()))
    return out


def parse_numbers(text: str) -> set[Decimal]:
    t = _blank_dates(_clean(text))
    return {n.normalize() for m in _NUMBER.finditer(t) if (n := _dec(m.group(0))) is not None}


def norm_text(s: str) -> str:
    s = fold_digits(unicodedata.normalize("NFKC", s)).casefold()
    s = re.sub(r"[\s ]+", " ", re.sub(r"[^\w\s]", " ", s))
    return s.strip()


def contains_text(haystack: str, needle: str) -> bool:
    n = norm_text(needle)
    return bool(n) and n in norm_text(haystack)


def _expected_str(expected: Expected, key: str) -> str | None:
    if expected.normalized and expected.normalized.get(key) is not None:
        return str(expected.normalized[key])
    return expected.value


def _decide(expected_vals: set[Any], candidates: set[Any]) -> float | None:
    """1.0 if the single candidate is the expected value, 0.0 if it is another value, else None."""
    if len(candidates) != 1:
        return None
    return 1.0 if candidates <= expected_vals else 0.0


def typed_fact(answer_type: str, expected: Expected, answer: str) -> float | None:
    """Score a typed answer. Returns 1.0 / 0.0 when decidable, None when the judge must decide."""
    if answer_type == "amount":
        want = _expected_str(expected, "rupees")
        exp = parse_amounts(want) if want is not None else set()
        d = _dec(want) if want is not None else None
        if d is not None and not exp:
            exp = {d.normalize()}
        return _decide(exp, parse_amounts(answer)) if exp else None
    if answer_type == "date":
        want = _expected_str(expected, "iso")
        exp_d = parse_dates(want) if want else set()
        return _decide(exp_d, parse_dates(answer)) if exp_d else None
    if answer_type == "duration":
        want = _expected_str(expected, "text")
        exp_u = parse_durations(want) if want else set()
        return _decide(exp_u, parse_durations(answer)) if exp_u else None
    if answer_type == "number":
        want = _expected_str(expected, "value")
        d = _dec(want.replace(" ", "")) if want else None
        if d is None:
            return None
        return _decide({d.normalize()}, parse_numbers(answer))
    if answer_type == "boolean":
        want = (_expected_str(expected, "value") or "").strip().lower()
        truth = {"true": True, "yes": True, "false": False, "no": False}.get(want)
        first = re.match(r"\W*(yes|no|true|false)\b", answer.strip(), re.I)
        if truth is None or not first:
            return None
        got = first.group(1).lower() in ("yes", "true")
        return 1.0 if got == truth else 0.0
    if answer_type == "enum":
        forms = [expected.value or "", *expected.aliases]
        if any(f and contains_text(answer, f) for f in forms):
            return 1.0
        return None
    return None


def value_present(value: str, answer: str) -> bool | None:
    """Is a free-form expected value (conflict/corrigendum side) stated in the answer?

    Tries date, amount, then duration, then plain text. None means the judge must decide.
    """
    dates = parse_dates(value)
    if dates:
        return bool(dates & parse_dates(answer))
    amounts = parse_amounts(value)
    if amounts:
        return bool(amounts & parse_amounts(answer))
    durs = parse_durations(value)
    if durs:
        return bool(durs & parse_durations(answer))
    return True if contains_text(answer, value) else None


def list_recall(items: list[str], answer: str) -> float:
    if not items:
        return 1.0
    hit = sum(1 for it in items if contains_text(answer, it))
    return hit / len(items)
