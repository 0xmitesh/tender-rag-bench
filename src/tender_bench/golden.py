"""Golden-set loading, validation and the dev/test split.

Format: JSONL, one GoldenRow per line, any number of files under golden/ (see golden/README.md).
Only `confirmed` rows are ever scored (VISION: human-confirmed answers only). Drafts load and
validate, so they can be reviewed, but run selection ignores them.

Split: assigned per TENDER, never per question, so no tender straddles dev and test. The
assignment is stratified by size bucket, seeded, and frozen in golden/split.json.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

from pydantic import ValidationError

from tender_bench.buckets import bucket_for_pages
from tender_bench.corpus.manifest import CorpusPaths
from tender_bench.hashing import sha256_text
from tender_bench.schemas import GoldenRow, Manifest

DEV_FRACTION = 0.30
SPLIT_SEED = "tender-rag-bench-split-v1"
SPLIT_FILE = "split.json"


class GoldenError(Exception):
    def __init__(self, problems: list[str]):
        super().__init__("\n".join(problems))
        self.problems = problems


def load_golden(golden_dir: str | Path) -> list[GoldenRow]:
    """Load every *.jsonl under golden_dir. Raises GoldenError listing file:line problems."""
    rows: list[GoldenRow] = []
    problems: list[str] = []
    for f in sorted(Path(golden_dir).glob("*.jsonl")):
        for n, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            try:
                rows.append(GoldenRow.model_validate_json(line))
            except ValidationError as e:
                msgs = "; ".join(f"{'.'.join(map(str, x['loc']))}: {x['msg']}" for x in e.errors())
                problems.append(f"{f.name}:{n}: {msgs}")
            except ValueError as e:
                problems.append(f"{f.name}:{n}: {e}")
    if problems:
        raise GoldenError(problems)
    return rows


# ---------------------------------------------------------------------------- split


def make_split(
    tender_pages: dict[str, int], *, dev_fraction: float = DEV_FRACTION, seed: str = SPLIT_SEED
) -> dict[str, str]:
    """Stratified, seeded, per-tender split. Same input always gives the same output.

    Within each size bucket tenders are ordered by sha256(seed + id) and the first
    round(dev_fraction * n) go to dev (at least one when the bucket has two or more tenders, so
    each bucket has a dev set to tune on and a test set to report).
    """
    by_bucket: dict[str, list[str]] = defaultdict(list)
    for tid, pages in tender_pages.items():
        by_bucket[bucket_for_pages(pages)].append(tid)
    out: dict[str, str] = {}
    for _bucket, ids in by_bucket.items():
        ids.sort(key=lambda t: sha256_text(f"{seed}:{t}"))
        n_dev = round(dev_fraction * len(ids))
        # a lone tender goes to test: held-out beats tunable
        n_dev = min(max(n_dev, 1), len(ids) - 1) if len(ids) >= 2 else 0
        for i, tid in enumerate(ids):
            out[tid] = "dev" if i < n_dev else "test"
    return dict(sorted(out.items()))


def write_split(path: Path, split: dict[str, str], *, seed: str = SPLIT_SEED) -> None:
    body = {"seed": seed, "dev_fraction": DEV_FRACTION, "tenders": split}
    path.write_text(json.dumps(body, indent=2) + "\n", encoding="utf-8", newline="\n")


def read_split(path: Path) -> dict[str, str]:
    return json.loads(path.read_text(encoding="utf-8"))["tenders"]


# ---------------------------------------------------------------------------- validation

_WS = re.compile(r"\s+")


def _norm(s: str) -> str:
    return _WS.sub(" ", s).strip().casefold()


def quote_in_page(quote: str, page_text: str) -> bool:
    """Verbatim match after whitespace and case normalisation. OCR text is the reference."""
    return _norm(quote) in _norm(page_text)


def validate_golden(
    rows: list[GoldenRow],
    manifest: Manifest,
    page_texts: dict[str, dict[int, str]] | None = None,
    split: dict[str, str] | None = None,
) -> list[str]:
    """Cross-check rows against the corpus. Returns problems; empty means valid.

    page_texts maps tender_id -> {page: text} from the frozen pages.jsonl. When absent, only
    structural checks run (a golden set can be reviewed before OCR exists).
    """
    problems: list[str] = []
    totals = {t.tender_id: t.total_pages for t in manifest.tenders}
    seen: set[tuple[str, str]] = set()
    tender_split: dict[str, set[str]] = defaultdict(set)
    for r in rows:
        w = f"{r.tender_id}/{r.fact_id}"
        if (r.tender_id, r.fact_id) in seen:
            problems.append(f"{w}: duplicate fact_id")
        seen.add((r.tender_id, r.fact_id))
        if r.tender_id not in totals:
            problems.append(f"{w}: tender_id is not in the manifest")
            continue
        total = totals[r.tender_id]
        tender_split[r.tender_id].add(r.split)
        if split is not None and r.tender_id in split and split[r.tender_id] != r.split:
            problems.append(
                f"{w}: split {r.split!r} differs from split.json {split[r.tender_id]!r}"
            )
        pages_used: set[int] = {p for s in r.expected_pages for p in s}
        pages_used |= {e.page for e in r.evidence}
        if r.not_found:
            pages_used |= set(r.not_found.near_miss_pages)
        if r.conflict:
            pages_used |= {p for v in r.conflict.values for p in v.pages}
        if r.corrigendum:
            pages_used |= set(r.corrigendum.original.pages) | set(r.corrigendum.amended.pages)
        if total is not None:
            bad = sorted(p for p in pages_used if p > total)
            if bad:
                problems.append(f"{w}: pages {bad} exceed the tender's {total} pages")
        union = {p for s in r.expected_pages for p in s}
        stray = sorted({e.page for e in r.evidence} - union) if r.expected_pages else []
        if stray:
            problems.append(f"{w}: evidence on pages {stray} that no expected_pages set names")
        if page_texts is not None and r.tender_id in page_texts:
            pt = page_texts[r.tender_id]
            for e in r.evidence:
                text = pt.get(e.page)
                if text is None:
                    problems.append(f"{w}: evidence page {e.page} has no text")
                elif not quote_in_page(e.quote, text):
                    problems.append(f"{w}: evidence quote not found verbatim on page {e.page}")
    for tid, splits in tender_split.items():
        if len(splits) > 1:
            problems.append(
                f"{tid}: questions are split across dev and test; the split is per tender"
            )
    return problems


def scored_rows(
    rows: list[GoldenRow], split: str, tender_ids: list[str] | None = None
) -> list[GoldenRow]:
    """The rows a run may score: confirmed, in the requested split."""
    out = [r for r in rows if r.status == "confirmed" and r.split == split]
    if tender_ids:
        out = [r for r in out if r.tender_id in set(tender_ids)]
    return out


def golden_index(rows: list[GoldenRow]) -> dict[tuple[str, str], GoldenRow]:
    return {(r.tender_id, r.fact_id): r for r in rows}


def page_text_map(paths: CorpusPaths, manifest: Manifest) -> dict[str, dict[int, str]]:
    """Read every available pages.jsonl into {tender: {page: text}}. Missing files are skipped."""
    from tender_bench.corpus.pages import read_pages

    out: dict[str, dict[int, str]] = {}
    for t in manifest.tenders:
        p = paths.pages(t.tender_id)
        if p.exists():
            out[t.tender_id] = {r.page: r.text for r in read_pages(p)}
    return out
