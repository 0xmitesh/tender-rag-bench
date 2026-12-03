"""Text-layer quality gate: decide per page whether the PDF's own text can be trusted.

A page uses its PDF text only when it passes every check. Otherwise the page is rendered and
OCRed. This is mechanical: no manual fixing of any page (owner decision C4).

Checks, in order:
  empty        fewer than MIN_CHARS non-space characters
  replacement  more than 2 percent U+FFFD or private-use characters (broken font mapping)
  html_tags    literal <br> style tags from a bad OCR layer
  doubled      duplicated glyphs ("EEMMDD"): most letters appear twice in a row
  legacy_font  Devanagari or Tamil expected but the text is mostly Latin-1 lookalike symbols
               (legacy font mojibake such as Kruti Dev read as Latin)
  low_alpha    under 40 percent of non-space characters are letters or digits

The thresholds are first guesses, calibrated on the C30 hard case by `bench pin`. The decision
and its reason are stored per page (PageRow.gate_reason) so any call can be audited.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

MIN_CHARS = 40
_TAG = re.compile(r"</?(?:br|p|div|span|td|tr)\b[^>]*>", re.IGNORECASE)
_DOUBLED_RUN = re.compile(r"(\w)\1")
# Latin-1 supplement and Latin Extended chars that legacy Hindi fonts decode to.
_LEGACY_MOJIBAKE = re.compile(r"[À-ÿŒœŠšŸ‘-”†-•]")


@dataclass(frozen=True)
class PageVerdict:
    usable: bool
    reason: str  # "ok" or the failing check


def _non_space(text: str) -> str:
    return "".join(ch for ch in text if not ch.isspace())


def _is_alnum_like(ch: str) -> bool:
    return ch.isalnum() or unicodedata.category(ch).startswith("M")


def assess_page_text(text: str, *, expect_indic: bool = False) -> PageVerdict:
    s = _non_space(text)
    if len(s) < MIN_CHARS:
        return PageVerdict(False, "empty")
    bad = sum(1 for ch in s if ch == "�" or 0xE000 <= ord(ch) <= 0xF8FF)
    if bad / len(s) > 0.02:
        return PageVerdict(False, "replacement")
    if _TAG.search(text):
        return PageVerdict(False, "html_tags")
    letters = [ch for ch in s if ch.isalpha()]
    if len(letters) >= 60:
        runs = sum(1 for _ in _DOUBLED_RUN.finditer("".join(letters)))
        # Natural English has ~2-4 percent doubled letters; a doubled glyph layer has ~45+.
        if runs / len(letters) > 0.30:
            return PageVerdict(False, "doubled")
    if expect_indic:
        indic = sum(1 for ch in s if 0x0900 <= ord(ch) <= 0x0DFF)
        mojibake = len(_LEGACY_MOJIBAKE.findall(s))
        if indic / len(s) < 0.05 and mojibake / len(s) > 0.10:
            return PageVerdict(False, "legacy_font")
    alnum = sum(1 for ch in s if _is_alnum_like(ch))
    if alnum / len(s) < 0.40:
        return PageVerdict(False, "low_alpha")
    return PageVerdict(True, "ok")


def classify_file(verdicts: list[PageVerdict]) -> str:
    """Summarise a whole file for the manifest: good | partial | garbled | none."""
    if not verdicts:
        return "none"
    n = len(verdicts)
    ok = sum(1 for v in verdicts if v.usable)
    reasons = [v.reason for v in verdicts if not v.usable]
    if ok == n:
        return "good"
    if ok == 0 and all(r == "empty" for r in reasons):
        return "none"
    if ok / n < 0.5 and any(r != "empty" for r in reasons):
        return "garbled"
    if ok == 0:
        return "none"
    return "partial"


def summarise_reasons(verdicts: list[PageVerdict]) -> dict[str, int]:
    out: dict[str, int] = {}
    for v in verdicts:
        out[v.reason] = out.get(v.reason, 0) + 1
    return out
