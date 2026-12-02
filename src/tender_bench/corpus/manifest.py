"""Corpus manifest: load, save, validate, and the local cache layout.

Layout (all outside git, see .gitignore):
  .cache/pdfs/<tender_id>/<file_id>.pdf      fetched source PDFs (untrusted data)
  corpus/tenders/<tender_id>/pages.jsonl     frozen OCR pages (published as a release asset)
  corpus/corpus.lock                          hash of every frozen pages.jsonl
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from tender_bench.schemas import Manifest, ManifestTender

DEFAULT_MANIFEST = Path("corpus/manifest.json")
DEFAULT_PDF_CACHE = Path(".cache/pdfs")
DEFAULT_PAGES_DIR = Path("corpus/tenders")


@dataclass(frozen=True)
class CorpusPaths:
    manifest: Path = DEFAULT_MANIFEST
    pdf_cache: Path = DEFAULT_PDF_CACHE
    pages_dir: Path = DEFAULT_PAGES_DIR

    def pdf(self, tender_id: str, file_id: str) -> Path:
        return self.pdf_cache / tender_id / f"{file_id}.pdf"

    def pages(self, tender_id: str) -> Path:
        return self.pages_dir / tender_id / "pages.jsonl"

    @property
    def lock(self) -> Path:
        return self.pages_dir.parent / "corpus.lock"


def load_manifest(path: str | Path = DEFAULT_MANIFEST) -> Manifest:
    return Manifest.model_validate_json(Path(path).read_text(encoding="utf-8"))


def save_manifest(manifest: Manifest, path: str | Path = DEFAULT_MANIFEST) -> None:
    """Write with stable key order and a trailing newline so diffs stay small."""
    data = manifest.model_dump(mode="json", exclude_none=True)
    text = json.dumps(data, indent=2, ensure_ascii=False) + "\n"
    Path(path).write_text(text, encoding="utf-8", newline="\n")


def select_tenders(manifest: Manifest, ids: list[str] | None) -> list[ManifestTender]:
    if not ids:
        return list(manifest.tenders)
    by_id = {t.tender_id: t for t in manifest.tenders}
    missing = [i for i in ids if i not in by_id]
    if missing:
        raise KeyError(f"unknown tender ids: {missing}")
    return [by_id[i] for i in ids]


def validate_manifest(manifest: Manifest, *, require_pins: bool = False) -> list[str]:
    """Return a list of problems. Empty means valid.

    require_pins=True is the release gate: every file needs sha256, bytes and pages, and every
    tender needs a Wayback URL or an explicit note explaining the gap.
    """
    problems: list[str] = []
    for t in manifest.tenders:
        for f in t.files:
            where = f"{t.tender_id}/{f.file_id}"
            if not f.url.startswith(("http://", "https://")):
                problems.append(f"{where}: url is not http(s)")
            if require_pins:
                if not f.sha256:
                    problems.append(f"{where}: sha256 missing (run `bench pin`)")
                if not f.pages:
                    problems.append(f"{where}: pages missing (run `bench pin`)")
                if f.text_layer == "unknown":
                    problems.append(f"{where}: text_layer unknown (run `bench pin`)")
                if not f.wayback_url and not f.wayback_note:
                    problems.append(f"{where}: no wayback_url and no wayback_note")
    return problems
