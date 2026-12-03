"""`bench pin`: fetch each file once, then record its SHA-256, size, page count and text layer.

This is how the manifest gets its hashes. The scout only recorded 12 hex characters for most
files, so a pin run also cross-checks that prefix: a mismatch means the issuer re-uploaded the
file since the scout looked, and the golden answers must be written against the new bytes.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import date

import httpx

from tender_bench.corpus.fetch import FetchError, fetch_file
from tender_bench.corpus.manifest import CorpusPaths
from tender_bench.corpus.pages import INDIC_LANGS
from tender_bench.corpus.pdfio import PdfError, extract_texts, page_count
from tender_bench.corpus.textlayer import assess_page_text, classify_file, summarise_reasons
from tender_bench.schemas import ManifestFile, ManifestTender


def pin_file(
    tender: ManifestTender,
    f: ManifestFile,
    paths: CorpusPaths,
    client: httpx.Client,
    *,
    today: str | None = None,
    delay_s: float = 1.0,
    sleep: Callable[[float], None] | None = None,
) -> tuple[ManifestFile, list[str]]:
    """Return (updated file entry, warnings). Raises FetchError when the file cannot be had."""
    kwargs = {"delay_s": delay_s}
    if sleep is not None:
        kwargs["sleep"] = sleep
    res = fetch_file(tender, f, paths, client, **kwargs)
    warnings: list[str] = []
    if f.scout_sha12 and not res.sha256.startswith(f.scout_sha12):
        warnings.append(
            f"{tender.tender_id}/{f.file_id}: sha256 {res.sha256[:12]} differs from the scout's "
            f"{f.scout_sha12}: the issuer changed the file after 2026-12-02"
        )
    try:
        pages = page_count(res.path)
        texts = extract_texts(res.path)
    except PdfError as e:
        raise FetchError(f"{tender.tender_id}/{f.file_id}: {e}") from e
    expect_indic = bool(INDIC_LANGS & {x.lower() for x in tender.languages})
    verdicts = [assess_page_text(t, expect_indic=expect_indic) for t in texts]
    updated = f.model_copy(
        update={
            "sha256": res.sha256,
            "bytes": res.bytes,
            "pages": pages,
            "text_layer": classify_file(verdicts),
            "text_layer_detail": summarise_reasons(verdicts),
            "retrieved_at": today or date.today().isoformat(),
        }
    )
    if f.pages and f.pages != pages:
        warnings.append(f"{tender.tender_id}/{f.file_id}: page count {f.pages} -> {pages}")
    return updated, warnings
