"""`bench`: the command line for every step, from fetching the corpus to scoring a run.

Nothing here spends money unless you pass --mode live or --mode record together with
--allow-spend and a --budget-usd. Defaults are safe: replay mode, no network for models.
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
import tarfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import yaml

from tender_bench import golden as golden_mod
from tender_bench.corpus import manifest as man
from tender_bench.corpus import pages as pages_mod
from tender_bench.corpus.fetch import FetchError, fetch_file, make_client
from tender_bench.corpus.ocr import OcrUnavailable, TesseractEngine
from tender_bench.corpus.pin import pin_file
from tender_bench.corpus.wayback import archive_file
from tender_bench.hashing import sha256_file
from tender_bench.llm.client import (
    ModelClient,
    RateLimiter,
    SpendGuard,
    make_transport,
    totals_from_calls,
)
from tender_bench.llm.pricing import Pricing
from tender_bench.llm.types import LLMError
from tender_bench.results import load_rows, render_markdown, write_json, write_scored
from tender_bench.runner import RunOptions, RunRefused, execute_run
from tender_bench.schemas import (
    GoldenRow,
    Manifest,
    RunConfig,
    ScoredRow,
)
from tender_bench.scoring.aggregate import aggregate
from tender_bench.scoring.judge import LLMJudge, cohen_kappa, judge_input, sample_for_calibration
from tender_bench.scoring.scorer import score_rows
from tender_bench.smoke import run_smoke

LABELS = {1.0: "correct", 0.5: "partial", 0.0: "incorrect"}


# ------------------------------------------------------------------------------ helpers


def _paths(root: Path) -> man.CorpusPaths:
    return man.CorpusPaths(
        manifest=root / "corpus" / "manifest.json",
        pdf_cache=root / ".cache" / "pdfs",
        pages_dir=root / "corpus" / "tenders",
    )


def _load_cfg(path: str) -> RunConfig:
    return RunConfig.model_validate(yaml.safe_load(Path(path).read_text(encoding="utf-8")))


def _say(msg: str = "") -> None:
    print(msg, flush=True)


def _build_client(
    cfg: RunConfig,
    root: Path,
    *,
    mode: str,
    chat_cfg: Any,
    cassette: Path | None,
    allow_spend: bool,
    budget: float | None,
    with_embed: bool = True,
) -> ModelClient:
    pricing = Pricing.load(root / cfg.pricing_file)
    live = mode != "replay"
    return ModelClient(
        chat_cfg=chat_cfg,
        embed_cfg=cfg.embedding if with_embed else None,
        chat_transport=make_transport(chat_cfg, kind="chat") if live else None,
        embed_transport=make_transport(cfg.embedding, kind="embed")
        if live and with_embed
        else None,
        mode=mode,  # type: ignore[arg-type]
        cassette_path=cassette,
        pricing=pricing,
        guard=SpendGuard(allow_spend, budget),
        limiter=RateLimiter(cfg.rpm, cfg.max_rpd, root / ".bench_state" / "rpd.json"),
    )


def _selected(manifest: Manifest, ids: list[str] | None):
    return man.select_tenders(manifest, ids)


# ------------------------------------------------------------------------------ corpus


def cmd_validate(a: argparse.Namespace) -> int:
    root = Path(a.root)
    paths = _paths(root)
    manifest = man.load_manifest(paths.manifest)
    problems = man.validate_manifest(manifest, require_pins=a.require_pins)
    gdir = root / "golden"
    if gdir.exists() and any(gdir.glob("*.jsonl")):
        try:
            rows = golden_mod.load_golden(gdir)
        except golden_mod.GoldenError as e:
            problems += e.problems
        else:
            split_path = gdir / golden_mod.SPLIT_FILE
            split = golden_mod.read_split(split_path) if split_path.exists() else None
            texts = golden_mod.page_text_map(paths, manifest)
            problems += golden_mod.validate_golden(rows, manifest, texts, split)
            confirmed = sum(1 for r in rows if r.status == "confirmed")
            _say(f"golden: {len(rows)} rows, {confirmed} confirmed")
    for p in problems:
        _say(f"PROBLEM {p}")
    n_files = sum(len(t.files) for t in manifest.tenders)
    _say(f"manifest: {len(manifest.tenders)} tenders, {n_files} files")
    _say("ok" if not problems else f"{len(problems)} problem(s)")
    return 1 if problems else 0


def cmd_fetch(a: argparse.Namespace) -> int:
    paths = _paths(Path(a.root))
    manifest = man.load_manifest(paths.manifest)
    bad = 0
    with make_client() as client:
        for t in _selected(manifest, a.tender):
            for f in t.files:
                try:
                    r = fetch_file(t, f, paths, client, delay_s=a.delay)
                    _say(
                        f"ok   {t.tender_id}/{f.file_id} {r.source} {r.bytes} bytes {r.sha256[:12]}"
                    )
                except FetchError as e:
                    bad += 1
                    _say(f"FAIL {e}")
    return 1 if bad else 0


def _save_with(manifest: Manifest, paths: man.CorpusPaths, updated: dict) -> Manifest:
    """Replace updated tenders by id and write the manifest (progress survives a crash)."""
    manifest = manifest.model_copy(
        update={"tenders": [updated.get(t.tender_id, t) for t in manifest.tenders]}
    )
    man.save_manifest(manifest, paths.manifest)
    return manifest


def cmd_pin(a: argparse.Namespace) -> int:
    paths = _paths(Path(a.root))
    manifest = man.load_manifest(paths.manifest)
    bad = 0
    with make_client() as client:
        for t in _selected(manifest, a.tender):
            files = []
            for f in t.files:
                try:
                    upd, warns = pin_file(t, f, paths, client, delay_s=a.delay)
                except FetchError as e:
                    bad += 1
                    _say(f"FAIL {e}")
                    files.append(f)
                    continue
                for w in warns:
                    _say(f"WARN {w}")
                _say(
                    f"pin  {t.tender_id}/{f.file_id} {upd.pages}p {upd.text_layer} "
                    f"{(upd.sha256 or '')[:12]}"
                )
                files.append(upd)
            manifest = _save_with(
                manifest, paths, {t.tender_id: t.model_copy(update={"files": files})}
            )
    return 1 if bad else 0


def cmd_wayback(a: argparse.Namespace) -> int:
    paths = _paths(Path(a.root))
    manifest = man.load_manifest(paths.manifest)
    with make_client(180.0) as client:
        for t in _selected(manifest, a.tender):
            files = []
            for f in t.files:
                if f.wayback_url and not a.refresh:
                    files.append(f)
                    continue
                out = archive_file(client, f.url, f.sha256, save=not a.no_save)
                _say(
                    f"{'ok  ' if out.wayback_url else 'GAP '} {t.tender_id}/{f.file_id} "
                    f"{out.wayback_url or out.note}"
                )
                files.append(
                    f.model_copy(update={"wayback_url": out.wayback_url, "wayback_note": out.note})
                )
                time.sleep(a.delay)
            manifest = _save_with(
                manifest, paths, {t.tender_id: t.model_copy(update={"files": files})}
            )
    return 0


def cmd_ocr(a: argparse.Namespace) -> int:
    paths = _paths(Path(a.root))
    manifest = man.load_manifest(paths.manifest)
    engine = None if a.no_ocr else TesseractEngine()
    if engine is not None:
        try:
            _say(f"engine: {engine.name} {engine.version}")
        except OcrUnavailable as e:
            _say(f"ERROR {e}")
            return 2
    for t in _selected(manifest, a.tender):
        rows = pages_mod.build_tender_pages(t, paths, engine, progress=_say if a.verbose else None)
        sha = pages_mod.write_pages(rows, paths.pages(t.tender_id))
        n_ocr = sum(1 for r in rows if r.source == "ocr")
        n_ph = sum(1 for r in rows if r.source == "placeholder")
        _say(f"{t.tender_id}: {len(rows)} pages, {n_ocr} ocr, {n_ph} placeholder, sha {sha[:12]}")
    return 0


def cmd_lock(a: argparse.Namespace) -> int:
    paths = _paths(Path(a.root))
    manifest = man.load_manifest(paths.manifest)
    lock = pages_mod.write_lock(manifest, paths)
    _say(f"corpus.lock: {len(lock['tenders'])} tenders")
    return 0


def cmd_pack(a: argparse.Namespace) -> int:
    """Pack frozen pages and corpus.lock into a reproducible tar.gz: the release asset."""
    root = Path(a.root)
    paths = _paths(root)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    files = [*sorted(paths.pages_dir.glob("*/pages.jsonl")), paths.lock]
    with (
        out.open("wb") as raw,
        gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as gz,
        tarfile.open(fileobj=gz, mode="w") as tar,
    ):
        for f in files:
            info = tar.gettarinfo(str(f), arcname=f.relative_to(root).as_posix())
            info.mtime, info.uid, info.gid, info.uname, info.gname = 0, 0, 0, "", ""
            with f.open("rb") as fh:
                tar.addfile(info, fh)
    _say(f"{out} {out.stat().st_size} bytes sha256 {sha256_file(out)}")
    return 0


def cmd_unpack(a: argparse.Namespace) -> int:
    """Unpack the release asset into the repo, refusing any path outside corpus/."""
    root = Path(a.root).resolve()
    with tarfile.open(a.archive, "r:gz") as tar:
        for m in tar.getmembers():
            target = (root / m.name).resolve()
            ok = m.isfile() and root in target.parents and m.name.startswith("corpus/")
            if not ok:
                _say(f"REFUSED unsafe or unexpected member {m.name!r}")
                return 2
        tar.extractall(root, filter="data")
    manifest = man.load_manifest(_paths(root).manifest)
    problems = pages_mod.verify_lock(manifest, _paths(root))
    for p in problems:
        _say(f"PROBLEM {p}")
    _say("corpus intact" if not problems else "corpus does not match corpus.lock")
    return 1 if problems else 0


def cmd_split(a: argparse.Namespace) -> int:
    root = Path(a.root)
    paths = _paths(root)
    manifest = man.load_manifest(paths.manifest)
    pages = {t.tender_id: t.total_pages for t in manifest.tenders}
    missing = [k for k, v in pages.items() if v is None]
    if missing:
        _say(f"ERROR page counts missing for {missing}: run `bench pin` first")
        return 2
    target = root / "golden" / golden_mod.SPLIT_FILE
    if target.exists() and not a.force:
        _say(f"ERROR {target} exists. The split is frozen; --force rewrites it.")
        return 2
    split = golden_mod.make_split({k: v for k, v in pages.items() if v is not None})
    target.parent.mkdir(parents=True, exist_ok=True)
    golden_mod.write_split(target, split)
    dev = sum(1 for v in split.values() if v == "dev")
    _say(f"split: {dev} dev, {len(split) - dev} test tenders -> {target}")
    return 0


def cmd_schema(a: argparse.Namespace) -> int:
    out = Path(a.root) / "schemas"
    out.mkdir(exist_ok=True)
    for name, model in (
        ("golden-row", GoldenRow),
        ("manifest", Manifest),
        ("run-config", RunConfig),
    ):
        write_json(out / f"{name}.schema.json", model.model_json_schema())
        _say(f"wrote {out / (name + '.schema.json')}")
    return 0


# ------------------------------------------------------------------------------ model work


def cmd_smoke(a: argparse.Namespace) -> int:
    root = Path(a.root)
    cfg = _load_cfg(a.config)
    cassette = root / "results" / "compat-smoke.cassette.jsonl"
    client = _build_client(
        cfg,
        root,
        mode=a.mode,
        chat_cfg=cfg.model,
        cassette=cassette,
        allow_spend=a.allow_spend,
        budget=a.budget_usd,
    )
    report = run_smoke(cfg, client)
    out = root / "results" / "compat-smoke.json"
    out.parent.mkdir(exist_ok=True)
    write_json(out, report)
    for c in report["checks"]:
        flag = {True: "ok  ", False: "FAIL", None: "skip"}[c["ok"]]
        _say(f"{flag} {c['name']} {c.get('error') or c.get('skipped') or ''}")
    _say(f"cost (list price): ${report['total_cost_usd_list']}  report: {out}")
    return 0 if report["all_ok"] else 1


def cmd_run(a: argparse.Namespace) -> int:
    root = Path(a.root)
    cfg = _load_cfg(a.config)
    opts = RunOptions(
        root=root,
        out_dir=Path(a.out_dir) if a.out_dir else None,
        mode=a.mode,
        cassette=Path(a.cassette) if a.cassette else None,
        allow_spend=a.allow_spend,
        budget_usd=a.budget_usd,
        allow_repeat_test=a.allow_repeat_test,
        log=_say,
    )
    try:
        s = execute_run(cfg, opts)
    except RunRefused as e:
        _say(f"REFUSED {e}")
        return 2
    _say(
        f"{s.status}: {s.rows_written} rows written, {s.rows_skipped} already done, "
        f"{s.failures} failures; index-build list cost ${s.prepare_cost_usd_list:.4f}; {s.out_dir}"
    )
    return 0 if s.status == "complete" else 1


def _golden_index(root: Path, cfg: RunConfig) -> dict[tuple[str, str], GoldenRow]:
    return golden_mod.golden_index(golden_mod.load_golden(root / cfg.golden_dir))


def cmd_score(a: argparse.Namespace) -> int:
    root = Path(a.root)
    run_dir = Path(a.run)
    cfg = RunConfig.model_validate_json((run_dir / "config.json").read_text(encoding="utf-8"))
    manifest = man.load_manifest(_paths(root).manifest)
    pages = {t.tender_id: t.total_pages or 0 for t in manifest.tenders}
    rows = load_rows(run_dir / "results.jsonl")
    judge = None
    jclient = None
    if cfg.judge and not a.no_judge:
        jclient = _build_client(
            cfg,
            root,
            mode=a.judge_mode,
            chat_cfg=cfg.judge.model,
            cassette=run_dir / "judge-cassette.jsonl",
            allow_spend=a.allow_spend,
            budget=a.budget_usd,
            with_embed=False,
        )
        judge = LLMJudge(jclient, cfg.judge.temperature)
    scored = score_rows(_golden_index(root, cfg), rows, pages, judge)
    write_scored(run_dir / "scored.jsonl", scored)
    agg = aggregate(scored)
    write_json(run_dir / "aggregate.json", agg)
    (run_dir / "results.md").write_text(
        render_markdown(agg, title=f"Results: {cfg.run_id}"), encoding="utf-8", newline="\n"
    )
    judged = sum(1 for s in scored if s.scores.judge_used)
    unscored = sum(1 for s in scored if s.scores.needs_judge)
    meta: dict[str, Any] = {
        "rows": len(scored),
        "judged": judged,
        "unscored_needs_judge": unscored,
        "judge": None,
    }
    if jclient and cfg.judge:
        pricing = jclient.pricing
        cost = (
            totals_from_calls(jclient.calls, pricing, {cfg.judge.model.id: "paid"})
            if pricing
            else None
        )
        meta["judge"] = {
            "model": cfg.judge.model.id,
            "family": cfg.judge.model.family,
            "prompt_version": cfg.judge.prompt_version,
            "prompt_sha256": judge.prompt_sha if judge else None,
            "cost_usd_list": cost.cost_usd_list if cost else None,
        }
    write_json(run_dir / "score.json", meta)
    _say(f"scored {len(scored)} rows ({judged} judged, {unscored} unscored)")
    _say(f"table: {run_dir / 'results.md'}")
    return 0


def _load_scored(run_dir: Path) -> list[ScoredRow]:
    return [
        ScoredRow.model_validate_json(x)
        for x in (run_dir / "scored.jsonl").read_text(encoding="utf-8").splitlines()
        if x.strip()
    ]


def _key(s: ScoredRow) -> str:
    r = s.row
    return f"{r.method}|{r.tender_id}|{r.fact_id}|{r.run_idx}"


def cmd_judge_sample(a: argparse.Namespace) -> int:
    root = Path(a.root)
    run_dir = Path(a.run)
    cfg = RunConfig.model_validate_json((run_dir / "config.json").read_text(encoding="utf-8"))
    gi = _golden_index(root, cfg)
    sample = sample_for_calibration(_load_scored(run_dir), a.n)
    sheet, key = [], {}
    for s in sample:
        g = gi[(s.row.tender_id, s.row.fact_id)]
        ji = judge_input(g, s.row.answer_text)
        sheet.append(
            {
                "key": _key(s),
                "question": ji.question,
                "answer_type": ji.answer_type,
                "reference": ji.expected_value or ji.expected_items,
                "evidence": ji.evidence,
                "answer": ji.answer,
                "label": None,
            }
        )
        key[_key(s)] = LABELS.get(s.scores.fact if s.scores.fact is not None else -1.0)
    sheet_path = run_dir / "judge_calibration_sheet.jsonl"
    sheet_path.write_text(
        "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in sheet),
        encoding="utf-8",
        newline="\n",
    )
    write_json(run_dir / "judge_calibration_key.json", key)
    _say(f"{len(sheet)} items for human labelling (label: correct|partial|incorrect): {sheet_path}")
    _say("The sheet is blind: it carries no judge verdict. The key file holds the verdicts.")
    return 0


def cmd_judge_kappa(a: argparse.Namespace) -> int:
    run_dir = Path(a.run)
    key = json.loads((run_dir / "judge_calibration_key.json").read_text(encoding="utf-8"))
    human, judge = [], []
    for line in Path(a.labels).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        d = json.loads(line)
        if d.get("label") in LABELS.values() and d["key"] in key:
            human.append(d["label"])
            judge.append(key[d["key"]])
    if not human:
        _say("ERROR no labelled items matched the key")
        return 2
    kappa = cohen_kappa(human, judge)
    agree = sum(1 for x, y in zip(human, judge, strict=True) if x == y) / len(human)
    write_json(run_dir / "judge_kappa.json", {"n": len(human), "kappa": kappa, "agreement": agree})
    _say(f"n={len(human)} kappa={kappa:.3f} agreement={agree:.3f}")
    return 0


# ------------------------------------------------------------------------------ parser


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="bench", description=__doc__)
    p.add_argument("--root", default=".", help="repo root (default: current directory)")
    sub = p.add_subparsers(dest="cmd", required=True)

    def add(
        name: str, fn: Callable[[argparse.Namespace], int], help_: str
    ) -> argparse.ArgumentParser:
        sp = sub.add_parser(name, help=help_)
        sp.set_defaults(fn=fn)
        return sp

    def tenders(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--tender", action="append", help="limit to this tender id (repeatable)")

    sp = add("validate", cmd_validate, "check manifest, golden set and split")
    sp.add_argument(
        "--require-pins", action="store_true", help="release gate: hashes, pages, wayback"
    )
    sp = add("fetch", cmd_fetch, "download source PDFs into .cache/pdfs and verify hashes")
    tenders(sp)
    sp.add_argument("--delay", type=float, default=1.0)
    sp = add("pin", cmd_pin, "fetch and record sha256, pages, text-layer quality in the manifest")
    tenders(sp)
    sp.add_argument("--delay", type=float, default=1.0)
    sp = add("wayback", cmd_wayback, "archive source URLs in the Wayback Machine, record snapshots")
    tenders(sp)
    sp.add_argument("--no-save", action="store_true", help="only look for existing snapshots")
    sp.add_argument(
        "--refresh", action="store_true", help="redo files that already have a snapshot"
    )
    sp.add_argument("--delay", type=float, default=15.0)
    sp = add("ocr", cmd_ocr, "build frozen pages.jsonl (text layer where good, OCR elsewhere)")
    tenders(sp)
    sp.add_argument("--no-ocr", action="store_true", help="mark image-only pages as placeholders")
    sp.add_argument("--verbose", action="store_true")
    add("lock", cmd_lock, "write corpus/corpus.lock from the frozen pages")
    sp = add("pack", cmd_pack, "pack pages.jsonl and corpus.lock into the release asset")
    sp.add_argument("--out", default="dist/corpus-pages.tar.gz")
    sp = add("unpack", cmd_unpack, "unpack the release asset and verify it against corpus.lock")
    sp.add_argument("archive")
    sp = add("split", cmd_split, "write the frozen per-tender dev/test split")
    sp.add_argument("--force", action="store_true")
    add("schema", cmd_schema, "write JSON schemas for golden rows, manifest and run config")

    def model_flags(sp: argparse.ArgumentParser, default_mode: str) -> None:
        sp.add_argument("--mode", choices=["replay", "record", "live"], default=default_mode)
        sp.add_argument("--allow-spend", action="store_true", help="required for record and live")
        sp.add_argument("--budget-usd", type=float, help="hard stop on list-price spend")

    sp = add("smoke", cmd_smoke, "a few tiny calls that settle provider assumptions")
    sp.add_argument("--config", required=True)
    model_flags(sp, "record")
    sp = add("run", cmd_run, "run methods over the golden questions")
    sp.add_argument("--config", required=True)
    sp.add_argument("--out-dir")
    sp.add_argument("--cassette")
    sp.add_argument("--allow-repeat-test", action="store_true")
    model_flags(sp, "replay")
    sp = add("score", cmd_score, "score a run (deterministic checks first, judge for the rest)")
    sp.add_argument("--run", required=True)
    sp.add_argument("--no-judge", action="store_true")
    sp.add_argument("--judge-mode", choices=["replay", "record", "live"], default="replay")
    sp.add_argument("--allow-spend", action="store_true")
    sp.add_argument("--budget-usd", type=float)
    sp = add("judge-sample", cmd_judge_sample, "draw the blind sheet for human judge calibration")
    sp.add_argument("--run", required=True)
    sp.add_argument("-n", type=int, default=100)
    sp = add("judge-kappa", cmd_judge_kappa, "compare human labels with the judge (Cohen's kappa)")
    sp.add_argument("--run", required=True)
    sp.add_argument("--labels", required=True)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.fn(args))
    except (FileNotFoundError, KeyError, ValueError, LLMError) as e:
        _say(f"ERROR {type(e).__name__}: {e}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
