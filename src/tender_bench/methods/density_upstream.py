"""density-rag, run UNCHANGED from the pinned upstream commit.

The contestant is the upstream code as published. This wrapper only:
  - injects our metered client (an OpenAI-shaped shim) so cost, replay and guards apply,
  - turns the shared OCR pages into upstream's input format,
  - builds one index per tender bundle (upstream keys pages by number, so two files of one
    tender would collide otherwise; global page numbers across the bundle avoid that),
  - verifies the installed upstream files match density_upstream.lock.json (LF-normalised
    SHA-256 per file), so "unchanged" is checked, not assumed.

Upstream's own prompts, temperatures (several are 1), thresholds and loop limits are kept.
Only the loop limits are exposed as settings, at upstream's defaults.
"""

from __future__ import annotations

import importlib.util
import json
import tempfile
import time
from pathlib import Path
from typing import Any

from tender_bench.hashing import sha256_bytes
from tender_bench.llm.client import ModelClient, OpenAIShim
from tender_bench.methods.base import (
    Method,
    MethodAnswer,
    PrepareResult,
    TenderData,
    with_suffix,
)

UPSTREAM_URL = "https://github.com/theybash/density-rag"
UPSTREAM_COMMIT = "28a66264f34bd8937b4df1779cabaf725c810eca"
LOCK_PATH = Path(__file__).with_name("density_upstream.lock.json")
# Upstream defaults of density_explore (core.py at the pinned commit).
DEFAULTS: dict[str, Any] = {"max_rounds": 10, "max_navigate_pages": 8, "max_read_more_pages": 8}


class UpstreamMismatch(RuntimeError):
    pass


def _package_dir() -> Path:
    spec = importlib.util.find_spec("density_rag")
    if spec is None or not spec.origin:
        raise UpstreamMismatch("density-rag is not installed (uv sync installs the pinned commit)")
    return Path(spec.origin).parent


def lf_sha256(path: Path) -> str:
    """Hash with CRLF folded to LF so a Windows checkout matches the upstream tarball."""
    return sha256_bytes(path.read_bytes().replace(b"\r\n", b"\n"))


def compute_lock(package_dir: Path | None = None) -> dict[str, Any]:
    pkg = package_dir or _package_dir()
    files = {p.name: lf_sha256(p) for p in sorted(pkg.glob("*.py"))}
    return {
        "upstream": UPSTREAM_URL,
        "commit": UPSTREAM_COMMIT,
        "normalisation": "CRLF folded to LF before SHA-256",
        "files": files,
    }


def verify_upstream(package_dir: Path | None = None, lock_path: Path | None = None) -> None:
    lock = json.loads((lock_path or LOCK_PATH).read_text(encoding="utf-8"))
    if lock["commit"] != UPSTREAM_COMMIT:
        raise UpstreamMismatch("lock file commit differs from the code's pinned commit")
    actual = compute_lock(package_dir)["files"]
    if actual != lock["files"]:
        diff = sorted(
            k for k in set(actual) | set(lock["files"]) if actual.get(k) != lock["files"].get(k)
        )
        raise UpstreamMismatch(
            f"installed density_rag differs from the pinned commit in: {', '.join(diff)}"
        )


class DensityUpstream(Method):
    name = "density_upstream"
    version = "1"

    def __init__(self, settings: dict[str, Any] | None = None, index_root: Path | None = None):
        super().__init__({**DEFAULTS, **(settings or {})})
        self.settings["upstream_commit"] = UPSTREAM_COMMIT
        self._root = Path(index_root) if index_root else None
        self._tmp: tempfile.TemporaryDirectory[str] | None = None
        self._dirs: dict[str, Path] = {}
        self._verified = False

    def _index_dir(self, tender_id: str) -> Path:
        if self._root is None:
            self._tmp = tempfile.TemporaryDirectory(prefix="density-idx-")
            self._root = Path(self._tmp.name)
        return self._root / tender_id

    def _check(self) -> None:
        if not self._verified:
            verify_upstream()
            self._verified = True

    def prepare(self, tender: TenderData, client: ModelClient) -> PrepareResult:
        self._check()
        from density_rag.indexer import build_index

        emb = client.embed_cfg
        if emb is None:
            raise ValueError("density_upstream needs an embedding model in the client")
        out = self._index_dir(tender.tender_id)
        pages = [{"page_num": p.page, "text": p.text} for p in tender.pages]
        t0 = time.perf_counter()
        with client.track() as calls:
            build_index(pages, str(out), OpenAIShim(client), embedding_model=emb.id)
        self._dirs[tender.tender_id] = out
        wall = int((time.perf_counter() - t0) * 1000)
        provider = sum(c.latency_ms + c.wait_ms for c in calls)
        return PrepareResult(
            calls=list(calls),
            local_ms=max(wall - provider, 0),
            diagnostics={"pages_indexed": len(pages)},
        )

    def answer(
        self, question: str, tender: TenderData, client: ModelClient, *, suffix: str = ""
    ) -> MethodAnswer:
        self._check()
        from density_rag import density_explore

        d = self._dirs.get(tender.tender_id)
        if d is None:
            raise RuntimeError(f"density_upstream: prepare() was not run for {tender.tender_id}")
        cfg, emb = client.chat_cfg, client.embed_cfg
        if cfg is None or emb is None:
            raise ValueError("density_upstream needs chat and embedding models in the client")
        s = self.settings
        t0 = time.perf_counter()
        with client.track() as calls:
            result = density_explore(
                with_suffix(question, suffix),
                [str(d)],
                OpenAIShim(client),
                model=cfg.id,
                embedding_model=emb.id,
                max_rounds=s["max_rounds"],
                max_navigate_pages=s["max_navigate_pages"],
                max_read_more_pages=s["max_read_more_pages"],
                verbose=False,
            )
        wall = int((time.perf_counter() - t0) * 1000)
        provider = sum(c.latency_ms + c.wait_ms for c in calls)
        pages_read = sorted(result["pages_read"].keys())
        return MethodAnswer(
            answer_text=result["answer"] or "",
            pages_shown=pages_read,
            tokens_shown=sum(c.in_tok for c in calls if c.kind == "chat"),
            local_ms=max(wall - provider, 0),
            diagnostics={
                "rounds": len(result["round_history"]),
                "upstream_llm_calls": result["llm_calls"],
                "upstream_embed_calls": result["embed_calls"],
                "found_data_count": len(result["found_data"]),
                "round_actions": [r.get("action") for r in result["round_history"]],
                "upstream_cited_pages": sorted(result["cited_pages"].keys()),
            },
        )
