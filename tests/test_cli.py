from __future__ import annotations

import json
from pathlib import Path

import yaml

from tender_bench.cli import main
from tender_bench.golden import load_golden
from tender_bench.llm.client import ModelClient, SpendGuard
from tender_bench.llm.pricing import Pricing
from tender_bench.llm.types import ChatResponse, RawUsage
from tender_bench.runner import RunOptions, execute_run
from tender_bench.schemas import (
    EmbeddingConfig,
    JudgeConfig,
    MethodSpec,
    ModelConfig,
    RunConfig,
)
from tender_bench.scoring.judge import LLMJudge
from tender_bench.scoring.scorer import score_rows
from tender_bench.smoke import run_smoke
from tests.fakes import FakeTransport
from tests.test_runner import _golden, project  # noqa: F401  (fixture)

CHAT = ModelConfig(id="m-1", family="fam-a", provider="openai_compat")
JUDGE = ModelConfig(id="j-1", family="fam-b", provider="openai_compat")
EMB = EmbeddingConfig(id="e-1", family="fam-a")


def _extend_pricing(root: Path) -> None:
    p = root / "pricing" / "p.yaml"
    d = yaml.safe_load(p.read_text(encoding="utf-8"))
    base = d["chat"]["gemini-3.1-flash-lite"]
    d["chat"]["m-1"] = dict(base)
    d["chat"]["j-1"] = dict(base)
    d["embedding"]["e-1"] = dict(d["embedding"]["gemini-embedding-001"])
    p.write_text(yaml.safe_dump(d), encoding="utf-8")


def _client(root: Path, cfg_model, transport, cassette: Path, monkeypatch) -> ModelClient:
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    return ModelClient(
        chat_cfg=cfg_model,
        embed_cfg=EMB,
        chat_transport=transport,
        embed_transport=transport,
        mode="record",
        cassette_path=cassette,
        pricing=Pricing.load(root / "pricing" / "p.yaml"),
        guard=SpendGuard(allow_spend=True, budget_usd=5.0),
        sleep=lambda s: None,
    )


def _write_cfg(root: Path, **kw) -> Path:
    cfg = RunConfig(
        run_id="r1",
        pricing_file="pricing/p.yaml",
        model=CHAT,
        embedding=EMB,
        runs=1,
        methods=[MethodSpec(name="long_context_text")],
        judge=JudgeConfig(model=JUDGE),
        **kw,
    )
    path = root / "run.yaml"
    path.write_text(yaml.safe_dump(cfg.model_dump(mode="json")), encoding="utf-8")
    return path


def test_replay_run_then_score_with_judge_then_calibration(project, monkeypatch, capsys):  # noqa: F811
    root = project
    _extend_pricing(root)
    text_row = _golden(
        "F3",
        answer_type="text",
        expected={"value": "demand draft"},
        evidence=[{"page": 2, "quote": "payable by demand draft"}],
        question="How is the earnest money payable?",
    )
    with (root / "golden" / "synthetic.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(text_row) + "\n")
    cfg_path = _write_cfg(root)
    cfg = RunConfig.model_validate(yaml.safe_load(cfg_path.read_text(encoding="utf-8")))

    # 1. record the model calls once (this is the only step that would cost money live)
    cassette = root / "runs" / "rec" / "cassette.jsonl"
    ft = FakeTransport(
        lambda req: ChatResponse("Rs. 2,50,000 by demand draft [page 2]", RawUsage(300, 9))
    )
    execute_run(
        cfg,
        RunOptions(
            root=root,
            out_dir=root / "runs" / "rec",
            client=_client(root, CHAT, ft, cassette, monkeypatch),
            log=lambda *_: None,
        ),
    )
    calls_recorded = len(ft.chat_requests)
    assert calls_recorded == 2

    # 2. replay through the CLI: zero model calls, identical rows
    rc = main(
        [
            "--root",
            str(root),
            "run",
            "--config",
            str(cfg_path),
            "--out-dir",
            str(root / "runs" / "r1"),
            "--cassette",
            str(cassette),
            "--mode",
            "replay",
        ]
    )
    assert rc == 0 and len(ft.chat_requests) == calls_recorded
    run_dir = root / "runs" / "r1"
    rows = [json.loads(x) for x in (run_dir / "results.jsonl").read_text("utf-8").splitlines()]
    assert len(rows) == 2 and all(r["calls"][0]["replayed"] for r in rows)

    # 3. record the judge verdicts, then score through the CLI in replay
    verdict = ChatResponse(
        '{"verdict": "correct", "abstained": false, "reason": "matches"}', RawUsage(80, 12)
    )
    jclient = _client(
        root, JUDGE, FakeTransport(lambda r: verdict), run_dir / "judge-cassette.jsonl", monkeypatch
    )
    from tender_bench.results import load_rows

    gi = {(g.tender_id, g.fact_id): g for g in load_golden(root / "golden")}
    score_rows(gi, load_rows(run_dir / "results.jsonl"), {"SYN001": 6}, LLMJudge(jclient))
    rc = main(["--root", str(root), "score", "--run", str(run_dir)])
    assert rc == 0
    agg = json.loads((run_dir / "aggregate.json").read_text("utf-8"))
    cell = agg["methods"]["long_context_text"]["all"]
    assert cell["n"] == 2 and cell["correct_and_cited"] == 1.0
    meta = json.loads((run_dir / "score.json").read_text("utf-8"))
    assert meta["judged"] == 1 and meta["judge"]["family"] == "fam-b"
    assert "long_context_text" in (run_dir / "results.md").read_text("utf-8")

    # 4. blind calibration sheet, a human who agrees, kappa
    assert main(["--root", str(root), "judge-sample", "--run", str(run_dir), "-n", "5"]) == 0
    sheet = run_dir / "judge_calibration_sheet.jsonl"
    items = [json.loads(x) for x in sheet.read_text("utf-8").splitlines()]
    assert len(items) == 1 and "verdict" not in json.dumps(items[0]).lower()
    labels = run_dir / "labels.jsonl"
    labels.write_text(json.dumps({"key": items[0]["key"], "label": "correct"}) + "\n", "utf-8")
    assert (
        main(["--root", str(root), "judge-kappa", "--run", str(run_dir), "--labels", str(labels)])
        == 0
    )
    assert json.loads((run_dir / "judge_kappa.json").read_text("utf-8"))["agreement"] == 1.0
    assert "kappa" in capsys.readouterr().out


def test_validate_split_schema_and_pack_roundtrip(project, capsys):  # noqa: F811
    root = project
    assert main(["--root", str(root), "validate"]) == 0
    assert main(["--root", str(root), "validate", "--require-pins"]) == 1  # no wayback info
    assert main(["--root", str(root), "split"]) == 2  # frozen split exists: refuses to overwrite
    assert main(["--root", str(root), "split", "--force"]) == 0
    assert main(["--root", str(root), "schema"]) == 0
    assert (root / "schemas" / "golden-row.schema.json").exists()

    out = root / "dist" / "pages.tar.gz"
    assert main(["--root", str(root), "pack", "--out", str(out)]) == 0
    first = out.read_bytes()
    assert main(["--root", str(root), "pack", "--out", str(out)]) == 0
    assert out.read_bytes() == first  # reproducible: same bytes, same sha256

    pages = root / "corpus" / "tenders" / "SYN001" / "pages.jsonl"
    pages.unlink()
    assert main(["--root", str(root), "unpack", str(out)]) == 0
    assert pages.exists()
    assert "corpus intact" in capsys.readouterr().out


def test_unpack_refuses_members_outside_corpus(tmp_path, capsys):
    import io
    import tarfile

    bad = tmp_path / "bad.tar.gz"
    with tarfile.open(bad, "w:gz") as tar:
        info = tarfile.TarInfo("../evil.txt")
        info.size = 2
        tar.addfile(info, io.BytesIO(b"hi"))
    (tmp_path / "corpus").mkdir()
    assert main(["--root", str(tmp_path / "corpus"), "unpack", str(bad)]) == 2
    assert "REFUSED" in capsys.readouterr().out


def test_unknown_run_config_errors_cleanly(tmp_path, capsys):
    assert main(["--root", str(tmp_path), "run", "--config", str(tmp_path / "nope.yaml")]) == 2
    assert "ERROR" in capsys.readouterr().out


# ------------------------------------------------------------------ smoke


def _smoke_cfg(provider="openai_compat") -> RunConfig:
    return RunConfig(
        run_id="s",
        pricing_file="pricing/p.yaml",
        model=CHAT.model_copy(update={"provider": provider}),
        embedding=EMB,
        methods=[MethodSpec(name="hybrid")],
    )


def _smoke_transport(json_ok: bool = True) -> FakeTransport:
    def reply(req):
        text = "pong"
        last = json.dumps(req.messages[-1]["content"])
        if req.response_format:
            text = '{"verdict": "correct"}' if json_ok else "Sure! verdict: correct"
        elif "17 multiplied" in last:
            text = "391"
        elif "bid validity" in last.lower():
            text = "77"
        return ChatResponse(text, RawUsage(20, 4, thinking_tokens=6))

    return FakeTransport(reply)


def test_smoke_reports_every_assumption(project, monkeypatch):  # noqa: F811
    _extend_pricing(project)
    cfg = _smoke_cfg()
    client = _client(project, cfg.model, _smoke_transport(), project / "s.jsonl", monkeypatch)
    rep = run_smoke(cfg, client)
    names = {c["name"]: c for c in rep["checks"]}
    assert rep["all_ok"], rep["checks"]
    assert names["chat_plain"]["ok"] and names["embedding"]["dims"] == [64]
    assert names["chat_thinking_usage"]["thinking_tok"] == 6
    assert names["pdf_part"]["ok"] is None and "gemini_native" in names["pdf_part"]["skipped"]
    assert rep["total_cost_usd_list"] > 0


def test_smoke_flags_a_model_that_ignores_json_mode(project, monkeypatch):  # noqa: F811
    _extend_pricing(project)
    cfg = _smoke_cfg()
    client = _client(
        project, cfg.model, _smoke_transport(json_ok=False), project / "s.jsonl", monkeypatch
    )
    rep = run_smoke(cfg, client)
    assert rep["failed"] == ["chat_json_object"]
    json_check = next(c for c in rep["checks"] if c["name"] == "chat_json_object")
    assert "prompt" in json_check["advice"]


def test_smoke_checks_pdf_input_for_native_gemini(project, monkeypatch):  # noqa: F811
    _extend_pricing(project)
    cfg = _smoke_cfg("gemini_native")
    client = _client(project, cfg.model, _smoke_transport(), project / "s.jsonl", monkeypatch)
    rep = run_smoke(cfg, client)
    pdf = next(c for c in rep["checks"] if c["name"] == "pdf_part")
    assert pdf["ok"] is True
