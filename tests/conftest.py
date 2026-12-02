from __future__ import annotations

import pytest

from tender_bench.hashing import sha256_text
from tender_bench.methods.base import TenderData
from tender_bench.schemas import PageRow
from tender_bench.tokens import approx_tokens

# A synthetic two-file tender. The facts are invented; nothing here is real tender data.
SYNTH_PAGES = [
    (
        "f1",
        1,
        "NOTICE INVITING TENDER\nName of work: Construction of a village road\nTender ID: SYN-001",
    ),
    (
        "f1",
        2,
        "Earnest money deposit (EMD) is Rs. 2,50,000/- payable by demand draft.\nBid validity 90 days.",
    ),
    (
        "f1",
        3,
        "Time of completion: 12 months from the date of the work order.\nLiquidated damages 0.5% per week.",
    ),
    (
        "f1",
        4,
        "Eligibility: bidders must have completed one similar work worth Rs. 40 lakh in the last 5 years.",
    ),
    (
        "f2",
        5,
        "CORRIGENDUM 1\nThe last date of submission is extended to 15-03-2027 from 28-02-2027.",
    ),
    ("f2", 6, "All other terms and conditions remain unchanged."),
]


def make_pages(tender_id: str = "SYN001") -> list[PageRow]:
    rows = []
    for page, (fid, gp, text) in enumerate(SYNTH_PAGES, 1):
        rows.append(
            PageRow(
                tender_id=tender_id,
                page=page,
                file_id=fid,
                file_page=gp if fid == "f1" else gp - 4,
                text=text,
                text_sha256=sha256_text(text),
                source="pdf-text",
                char_count=len(text),
                token_count=approx_tokens(text),
            )
        )
    return rows


@pytest.fixture
def tender() -> TenderData:
    return TenderData(tender_id="SYN001", pages=make_pages())
