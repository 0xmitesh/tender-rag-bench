"""Approximate token counting, used only where a provider reports no usage.

It is a rough count (word and punctuation pieces, with a heavier weight for non-Latin
scripts). Anything counted this way is flagged `tokens_estimated` in call records so
that an estimate is never presented as a measured number.
"""

from __future__ import annotations

import re

_PIECE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def approx_tokens(text: str) -> int:
    if not text:
        return 0
    total = 0.0
    for piece in _PIECE.findall(text):
        if piece.isascii():
            total += max(1.0, len(piece) / 4.0)
        else:
            # Indic and other non-Latin scripts tokenise at roughly one token per 1-2 chars.
            total += max(1.0, len(piece) / 1.5)
    return int(total + 0.999)
