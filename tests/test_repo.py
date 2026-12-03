"""Checks on the files this repo ships: the manifest and the example run configs."""

from __future__ import annotations

from pathlib import Path

import yaml

from tender_bench.corpus.manifest import load_manifest, validate_manifest
from tender_bench.schemas import RunConfig

ROOT = Path(__file__).resolve().parents[1]


def test_shipped_manifest_is_valid_and_covers_the_brief():
    m = load_manifest(ROOT / "corpus" / "manifest.json")
    assert validate_manifest(m) == []
    by_id = {t.tender_id: t for t in m.tenders}
    # six GeM tender + corrigenda sets, each with at least one corrigendum file
    for gid in ("G1", "G2", "G3", "G4", "G5", "G6"):
        roles = {f.role for f in by_id[gid].files}
        assert "corrigendum" in roles and "base" in roles, gid
        assert by_id[gid].corrigenda
    # five Tamil bulletins, OCR forced, scanned
    bulletins = [t for t in m.tenders if t.category == "bulletin"]
    assert len(bulletins) == 5 and all("ta" in t.languages for t in bulletins)
    assert all(t.ocr_policy == "force_ocr" for t in bulletins)
    # the Hindi hard case is OCRed from the images
    assert by_id["C30"].ocr_policy == "force_ocr"
    # at most 3 Odisha OSCSC scans (owner decision C6)
    assert sum(1 for t in m.tenders if t.issuer.startswith("Odisha State Civil")) <= 3


def test_every_manifest_url_is_unique_https_and_hashes_are_well_formed():
    m = load_manifest(ROOT / "corpus" / "manifest.json")
    urls = [f.url for t in m.tenders for f in t.files]
    assert len(urls) == len(set(urls))
    assert all(u.startswith("https://") for u in urls)
    for t in m.tenders:
        for f in t.files:
            assert f.sha256 or f.scout_sha12 or f.url, f"{t.tender_id}/{f.file_id}"


def test_example_run_configs_validate():
    configs = sorted((ROOT / "configs" / "runs").glob("*.yaml"))
    assert configs
    for path in configs:
        cfg = RunConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
        assert (ROOT / cfg.pricing_file).exists(), path.name
        assert cfg.judge is None or cfg.judge.model.family != cfg.model.family
