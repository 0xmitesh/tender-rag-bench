"""Results files: append-only results.jsonl, scored output, and a plain markdown summary.

results.jsonl is the raw record: one ResultRow per (method, tender, fact, run_idx), written the
moment the row finishes, so a crash or a budget stop loses nothing and a rerun resumes. Scoring
is a separate step (`bench score`) so the judge can be re-run or swapped without re-answering.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

from tender_bench.schemas import ResultRow, ScoredRow

RowKey = tuple[str, str, str, str, int, str]  # method, settings_hash, tender, fact, run_idx, run_id


def row_key(r: ResultRow) -> RowKey:
    return (r.method, r.settings_hash, r.tender_id, r.fact_id, r.run_idx, r.run_id)


class ResultsWriter:
    """Thread-safe append-only JSONL writer that knows which rows already exist."""

    def __init__(self, path: Path):
        self.path = path
        self._lock = threading.Lock()
        path.parent.mkdir(parents=True, exist_ok=True)
        self.done: set[RowKey] = {row_key(r) for r in load_rows(path)} if path.exists() else set()

    def has(self, key: RowKey) -> bool:
        return key in self.done

    def append(self, row: ResultRow) -> None:
        line = row.model_dump_json(exclude_defaults=False) + "\n"
        with self._lock:
            with self.path.open("a", encoding="utf-8", newline="\n") as f:
                f.write(line)
                f.flush()
            self.done.add(row_key(row))


def load_rows(path: Path) -> list[ResultRow]:
    return [
        ResultRow.model_validate_json(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def write_scored(path: Path, scored: list[ScoredRow]) -> None:
    body = "".join(s.model_dump_json() + "\n" for s in scored)
    path.write_text(body, encoding="utf-8", newline="\n")


def write_json(path: Path, obj: Any) -> None:
    path.write_text(
        json.dumps(obj, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{100 * x:.1f}"


def _num(x: float | None, nd: int = 4) -> str:
    return "n/a" if x is None else f"{x:.{nd}f}"


def render_markdown(agg: dict[str, Any], *, title: str = "Results") -> str:
    """A plain table per size bucket. Not the results page: a readable dump of the numbers."""
    out = [f"# {title}", ""]
    for section, heading in (
        ("methods", "Head-to-head"),
        ("reference", "Reference arms (not ranked)"),
    ):
        group = agg.get(section) or {}
        if not group:
            continue
        out += [f"## {heading}", ""]
        buckets = sorted({b for m in group.values() for b in m["by_bucket"]})
        for b in ["all", *buckets]:
            out += [
                f"### {b}",
                "",
                "| method | n | correct+cited % | fact % | cite hit % | not-found % "
                "| false-abstain % | fail % | unscored | list $/q | p50 s | p95 s | spread |",
                "| :-- | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: |",
            ]
            for name, m in group.items():
                c = m["all"] if b == "all" else m["by_bucket"].get(b)
                if c is None:
                    continue
                out.append(
                    f"| {name} | {c['n']} | {_pct(c['correct_and_cited'])} | "
                    f"{_pct(c['fact_accuracy'])} | {_pct(c['cite_hit'])} | "
                    f"{_pct(c['not_found_accuracy'])} | {_pct(c['false_abstain_rate'])} | "
                    f"{_pct(c['failure_rate'])} | {c['n_unscored']} | "
                    f"{_num(c['cost_usd_list_per_q'])} | {_num(c['latency_s_p50'], 2)} | "
                    f"{_num(c['latency_s_p95'], 2)} | {_pct(c['run_spread'])} |"
                )
            out.append("")
    out += [
        "Index-build cost is reported separately in prepare.jsonl and run.json, not in $/q.",
        "Cost is computed offline from the pinned pricing file at list price (no cache discount).",
        "",
    ]
    return "\n".join(out)
