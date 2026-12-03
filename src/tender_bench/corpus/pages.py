"""Build, freeze, lock and load the page text every method reads.

pages.jsonl is the frozen contract: one row per global page of a tender bundle. It is published
as a release asset, never committed with the PDFs. corpus.lock records the SHA-256 of every
pages.jsonl so a run can refuse to start on a corpus that drifted.
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections.abc import Callable
from pathlib import Path

from tender_bench.corpus.manifest import CorpusPaths
from tender_bench.corpus.ocr import OcrEngine
from tender_bench.corpus.pdfio import extract_texts, page_count, render_png
from tender_bench.corpus.textlayer import assess_page_text
from tender_bench.hashing import canonical_json, sha256_bytes, sha256_file, sha256_text
from tender_bench.methods.base import PdfFile, TenderData
from tender_bench.schemas import Manifest, ManifestTender, PageRow
from tender_bench.tokens import approx_tokens

PLACEHOLDER = "[no text extracted]"
INDIC_LANGS = {"hi", "ta", "or", "od", "te", "kn", "mr", "bn", "pa", "gu", "ml"}
_CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


class CorpusError(Exception):
    pass


def clean_text(text: str) -> str:
    """Normalise line endings and drop control characters. Content is otherwise untouched."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _CTRL.sub("", text)
    text = unicodedata.normalize("NFC", text)
    return "\n".join(line.rstrip() for line in text.split("\n")).strip()


def _row(
    tender_id: str,
    page: int,
    file_id: str,
    file_page: int,
    text: str,
    source: str,
    *,
    engine: str | None = None,
    conf: float | None = None,
    gate_reason: str | None = None,
) -> PageRow:
    return PageRow(
        tender_id=tender_id,
        page=page,
        file_id=file_id,
        file_page=file_page,
        text=text,
        text_sha256=sha256_text(text),
        source=source,  # type: ignore[arg-type]
        ocr_engine=engine,
        ocr_conf=conf,
        gate_reason=gate_reason,
        char_count=len(text),
        token_count=approx_tokens(text),
    )


def build_tender_pages(
    tender: ManifestTender,
    paths: CorpusPaths,
    engine: OcrEngine | None,
    *,
    progress: Callable[[str], None] | None = None,
) -> list[PageRow]:
    """Turn a tender's cached PDFs into frozen page rows.

    ocr_policy: auto = use the PDF text per page when it passes the gate, else OCR;
    force_ocr = OCR every page (hard case C30); text_layer = never OCR (placeholder if empty).
    """
    expect_indic = bool(INDIC_LANGS & {x.lower() for x in tender.languages})
    rows: list[PageRow] = []
    page_no = 0
    for f in tender.files:
        pdf = paths.pdf(tender.tender_id, f.file_id)
        if not pdf.exists():
            raise CorpusError(
                f"{tender.tender_id}/{f.file_id}: not fetched ({pdf}); run `bench fetch`"
            )
        if f.sha256 and sha256_file(pdf) != f.sha256:
            raise CorpusError(
                f"{tender.tender_id}/{f.file_id}: cached file differs from pinned sha256"
            )
        n = page_count(pdf)
        texts = [""] * n if tender.ocr_policy == "force_ocr" else extract_texts(pdf)
        for i in range(n):
            page_no += 1
            raw = clean_text(texts[i]) if i < len(texts) else ""
            verdict = assess_page_text(raw, expect_indic=expect_indic)
            use_text = tender.ocr_policy == "text_layer" or (
                tender.ocr_policy == "auto" and verdict.usable
            )
            if use_text and raw:
                rows.append(
                    _row(
                        tender.tender_id,
                        page_no,
                        f.file_id,
                        i + 1,
                        raw,
                        "pdf-text",
                        gate_reason=verdict.reason,
                    )
                )
                continue
            reason = "force_ocr" if tender.ocr_policy == "force_ocr" else verdict.reason
            if engine is None or tender.ocr_policy == "text_layer":
                rows.append(
                    _row(
                        tender.tender_id,
                        page_no,
                        f.file_id,
                        i + 1,
                        PLACEHOLDER,
                        "placeholder",
                        gate_reason=reason,
                    )
                )
                continue
            if progress:
                progress(f"{tender.tender_id} page {page_no}: OCR ({reason})")
            res = engine.recognize(render_png(pdf, i), tender.languages)
            text = clean_text(res.text)
            tag = f"{engine.name} {engine.version}"
            if text:
                rows.append(
                    _row(
                        tender.tender_id,
                        page_no,
                        f.file_id,
                        i + 1,
                        text,
                        "ocr",
                        engine=tag,
                        conf=res.conf,
                        gate_reason=reason,
                    )
                )
            else:
                rows.append(
                    _row(
                        tender.tender_id,
                        page_no,
                        f.file_id,
                        i + 1,
                        PLACEHOLDER,
                        "placeholder",
                        engine=tag,
                        conf=res.conf,
                        gate_reason=reason,
                    )
                )
    return rows


def write_pages(rows: list[PageRow], path: Path) -> str:
    """Write pages.jsonl (LF, stable key order). Returns the file SHA-256."""
    path.parent.mkdir(parents=True, exist_ok=True)
    body = "".join(
        canonical_json(r.model_dump(mode="json", exclude_none=True)) + "\n" for r in rows
    )
    data = body.encode("utf-8")
    path.write_bytes(data)
    return sha256_bytes(data)


def read_pages(path: Path) -> list[PageRow]:
    rows = [
        PageRow.model_validate_json(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    for i, r in enumerate(rows, 1):
        if r.page != i:
            raise CorpusError(f"{path}: page numbers must run 1..N, got {r.page} at row {i}")
        if sha256_text(r.text) != r.text_sha256:
            raise CorpusError(f"{path}: text_sha256 mismatch on page {r.page}")
    if not rows:
        raise CorpusError(f"{path}: no pages")
    return rows


# ------------------------------------------------------------------------------ lock


def build_lock(manifest: Manifest, paths: CorpusPaths) -> dict:
    tenders: dict[str, dict] = {}
    for t in manifest.tenders:
        p = paths.pages(t.tender_id)
        if not p.exists():
            continue
        rows = read_pages(p)
        tenders[t.tender_id] = {
            "pages_sha256": sha256_file(p),
            "pages": len(rows),
            "tokens": sum(r.token_count for r in rows),
            "ocr_pages": sum(1 for r in rows if r.source == "ocr"),
            "placeholder_pages": sum(1 for r in rows if r.source == "placeholder"),
            "source_sha256": {f.file_id: f.sha256 for f in t.files},
        }
    return {"schema_version": 1, "tenders": tenders}


def write_lock(manifest: Manifest, paths: CorpusPaths) -> dict:
    lock = build_lock(manifest, paths)
    paths.lock.write_text(
        json.dumps(lock, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    return lock


def verify_lock(
    manifest: Manifest, paths: CorpusPaths, tender_ids: list[str] | None = None
) -> list[str]:
    """Return problems comparing frozen pages to corpus.lock. Empty means the corpus is intact."""
    if not paths.lock.exists():
        return [f"{paths.lock} is missing: run `bench lock`"]
    lock = json.loads(paths.lock.read_text(encoding="utf-8"))
    problems: list[str] = []
    for t in manifest.tenders:
        if tender_ids and t.tender_id not in tender_ids:
            continue
        entry = lock["tenders"].get(t.tender_id)
        p = paths.pages(t.tender_id)
        if entry is None:
            problems.append(f"{t.tender_id}: not in corpus.lock")
            continue
        if not p.exists():
            problems.append(f"{t.tender_id}: {p} missing (download the release asset)")
            continue
        if sha256_file(p) != entry["pages_sha256"]:
            problems.append(f"{t.tender_id}: pages.jsonl differs from corpus.lock")
        want = {f.file_id: f.sha256 for f in t.files}
        if want != entry["source_sha256"]:
            problems.append(f"{t.tender_id}: manifest source hashes differ from corpus.lock")
    return problems


# ------------------------------------------------------------------------------ load


def load_tender_data(
    tender: ManifestTender, paths: CorpusPaths, *, with_pdfs: bool = False
) -> TenderData:
    rows = read_pages(paths.pages(tender.tender_id))
    pdfs: list[PdfFile] = []
    if with_pdfs:
        first = 1
        for f in tender.files:
            p = paths.pdf(tender.tender_id, f.file_id)
            if not p.exists() or not f.sha256 or not f.pages:
                raise CorpusError(f"{tender.tender_id}/{f.file_id}: PDF not cached or not pinned")
            pdfs.append(PdfFile(f.file_id, p, f.sha256, f.pages, first))
            first += f.pages
    return TenderData(tender.tender_id, rows, pdfs)
