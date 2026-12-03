"""Record/replay store. One JSONL file; requests are matched by canonical hash.

Cassettes hold request and response bodies, never headers or keys. Identical requests made
several times are replayed in recorded order, and an exhausted or unknown hash HARD-FAILS.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

from tender_bench.llm.types import ChatRequest, EmbedRequest, ReplayMiss


class Cassette:
    def __init__(self, path: Path):
        self.path = Path(path)
        self._lock = threading.Lock()
        self._entries: dict[str, list[dict[str, Any]]] = {}
        self._cursor: dict[str, int] = {}
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    e = json.loads(line)
                    self._entries.setdefault(e["sha"], []).append(e)

    def __len__(self) -> int:
        return sum(len(v) for v in self._entries.values())

    def append(
        self, req: ChatRequest | EmbedRequest, response: dict[str, Any], latency_ms: int
    ) -> None:
        sha = req.sha()
        entry: dict[str, Any] = {
            "sha": sha,
            "kind": req.canonical()["kind"],
            "request": _request_body(req),
            "response": response,
            "latency_ms": latency_ms,
        }
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps(entry, ensure_ascii=False, separators=(",", ":")) + "\n")
            self._entries.setdefault(sha, []).append(entry)

    def lookup(self, req: ChatRequest | EmbedRequest) -> dict[str, Any]:
        sha = req.sha()
        with self._lock:
            entries = self._entries.get(sha)
            if not entries:
                raise ReplayMiss(
                    f"replay miss: no recorded response for {req.canonical()['kind']} request "
                    f"{sha[:12]} (model {req.model})"
                )
            i = self._cursor.get(sha, 0)
            if i >= len(entries):
                raise ReplayMiss(
                    f"replay exhausted: request {sha[:12]} was recorded {len(entries)} time(s) "
                    "and has been asked for more times than that"
                )
            self._cursor[sha] = i + 1
            return entries[i]


def _request_body(req: ChatRequest | EmbedRequest) -> dict[str, Any]:
    if isinstance(req, EmbedRequest):
        # Keep transcripts readable and small: vectors are stored, inputs are summarised.
        return {
            "model": req.model,
            "n_inputs": len(req.inputs),
            "first_input_preview": req.inputs[0][:120] if req.inputs else "",
        }
    return req.canonical()
