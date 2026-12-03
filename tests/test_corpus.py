from __future__ import annotations

import httpx
import pytest

from tender_bench.corpus.fetch import (
    FetchError,
    HashMismatch,
    fetch_file,
    raw_wayback_url,
    user_agents_for,
)
from tender_bench.corpus.manifest import CorpusPaths, validate_manifest
from tender_bench.corpus.ocr import OcrPage, parse_tsv, tesseract_lang_arg
from tender_bench.corpus.pages import (
    PLACEHOLDER,
    build_tender_pages,
    read_pages,
    verify_lock,
    write_lock,
    write_pages,
)
from tender_bench.corpus.pdfio import extract_texts, looks_like_pdf, page_count
from tender_bench.corpus.pin import pin_file
from tender_bench.corpus.textlayer import assess_page_text, classify_file
from tender_bench.corpus.wayback import archive_file
from tender_bench.hashing import sha256_bytes
from tender_bench.schemas import Manifest, ManifestFile, ManifestTender
from tests.pdfgen import image_pdf, text_pdf

GOOD = "Earnest money deposit is Rs. 2,50,000 payable by demand draft. Bid validity 90 days."
NO_SLEEP = lambda s: None  # noqa: E731


# ------------------------------------------------------------------ text layer gate


@pytest.mark.parametrize(
    ("text", "kw", "reason"),
    [
        (GOOD, {}, "ok"),
        ("", {}, "empty"),
        ("page 3", {}, "empty"),
        ("�" * 10 + GOOD, {}, "replacement"),
        ("Bid <br> validity " + GOOD, {}, "html_tags"),
        ("".join(c * 2 for c in GOOD if c != " "), {}, "doubled"),
        ("....,,,,;;;;----____====" * 6, {}, "low_alpha"),
        ("ÀÁÂÃÄÅÆÇÈÉÊËÌÍÎÏÐÑÒÓÔÕÖ×ØÙÚÛÜÝÞß" * 3, {"expect_indic": True}, "legacy_font"),
    ],
)
def test_gate_reasons(text, kw, reason):
    v = assess_page_text(text, **kw)
    assert v.reason == reason
    assert v.usable == (reason == "ok")


def test_gate_accepts_devanagari_when_expected():
    text = "निविदा सूचना: बयाना राशि 2,50,000 रुपये है और बोली की वैधता 90 दिन है। " * 2
    assert assess_page_text(text, expect_indic=True).usable


def test_classify_file():
    ok, bad, empty = (assess_page_text(t) for t in (GOOD, "�" * 80, ""))
    assert classify_file([ok, ok]) == "good"
    assert classify_file([empty, empty]) == "none"
    assert classify_file([ok, bad, bad]) == "garbled"
    assert classify_file([ok, ok, empty]) == "partial"
    assert classify_file([]) == "none"


# ------------------------------------------------------------------ ocr helpers


def test_tesseract_lang_arg():
    assert tesseract_lang_arg(["hi"]) == "hin+eng"
    assert tesseract_lang_arg(["ta", "en"]) == "tam+eng"
    with pytest.raises(ValueError):
        tesseract_lang_arg(["xx"])


def test_parse_tsv_reading_order_and_confidence():
    head = "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext"
    rows = [
        head,
        "5\t1\t1\t1\t1\t1\t0\t0\t1\t1\t90\tEarnest",
        "5\t1\t1\t1\t1\t2\t0\t0\t1\t1\t80\tmoney",
        "5\t1\t1\t1\t2\t1\t0\t0\t1\t1\t70\tdeposit",
        "5\t1\t2\t1\t1\t1\t0\t0\t1\t1\t-1\t",
        "5\t1\t2\t1\t1\t2\t0\t0\t1\t1\t60\tBid",
    ]
    page = parse_tsv("\n".join(rows))
    assert page.text == "Earnest money\ndeposit\n\nBid"
    assert page.conf == pytest.approx(0.75)


class FakeOcr:
    name = "fake-ocr"
    version = "0"

    def __init__(self, text="Scanned page text about the tender fee Rs. 5,000"):
        self.text = text
        self.calls = 0

    def recognize(self, png: bytes, langs: list[str]) -> OcrPage:
        assert png.startswith(b"\x89PNG")
        self.calls += 1
        return OcrPage(self.text, 0.9)


# ------------------------------------------------------------------ fetch


def _client(handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def _tender(files: list[ManifestFile], **kw) -> ManifestTender:
    base = dict(
        tender_id="T1",
        title="Synthetic road",
        issuer="Synthetic Dept",
        category="works",
        languages=["en"],
        scan_type="born_digital",
        files=files,
    )
    base.update(kw)
    return ManifestTender(**base)


def _file(url="https://example.test/a.pdf", **kw) -> ManifestFile:
    return ManifestFile(file_id="f1", role="base", title="NIT", url=url, **kw)


def test_pdf_sniff():
    assert looks_like_pdf(b"%PDF-1.7 ...")
    assert not looks_like_pdf(b"<html><body>Access Denied</body></html>")


def test_user_agent_per_host():
    assert "tender-rag-bench" in user_agents_for("https://bidplus.gem.gov.in/x.pdf")[0]
    assert user_agents_for("https://example.test/x.pdf")[0].startswith("Mozilla/5.0")


def test_wayback_raw_url():
    u = "https://web.archive.org/web/20261202101010/https://example.test/a.pdf"
    assert raw_wayback_url(u) == (
        "https://web.archive.org/web/20261202101010id_/https://example.test/a.pdf"
    )


def test_fetch_downloads_verifies_and_caches(tmp_path):
    data = text_pdf([GOOD])
    f = _file(sha256=sha256_bytes(data))
    paths = CorpusPaths(pdf_cache=tmp_path / "pdfs", pages_dir=tmp_path / "tenders")
    hits = []

    def handler(req):
        hits.append(req.url)
        return httpx.Response(200, content=data)

    res = fetch_file(_tender([f]), f, paths, _client(handler), sleep=NO_SLEEP)
    assert res.source == "live" and res.sha256 == f.sha256
    again = fetch_file(_tender([f]), f, paths, _client(handler), sleep=NO_SLEEP)
    assert again.source == "cache" and len(hits) == 1


def test_html_error_page_served_as_200_fails_loudly(tmp_path):
    f = _file()
    paths = CorpusPaths(pdf_cache=tmp_path / "pdfs", pages_dir=tmp_path / "t")

    def handler(req):
        return httpx.Response(200, content=b"<html>Request Rejected</html>")

    with pytest.raises(FetchError, match="not a PDF"):
        fetch_file(_tender([f]), f, paths, _client(handler), sleep=NO_SLEEP)
    assert not paths.pdf("T1", "f1").exists()


def test_hash_mismatch_never_lands_in_the_cache(tmp_path):
    f = _file(sha256="0" * 64)
    paths = CorpusPaths(pdf_cache=tmp_path / "pdfs", pages_dir=tmp_path / "t")

    def handler(req):
        return httpx.Response(200, content=text_pdf([GOOD]))

    with pytest.raises(HashMismatch):
        fetch_file(_tender([f]), f, paths, _client(handler), sleep=NO_SLEEP)
    assert not paths.pdf("T1", "f1").exists()


def test_changed_live_file_falls_back_to_wayback(tmp_path):
    original = text_pdf([GOOD])
    f = _file(
        sha256=sha256_bytes(original),
        wayback_url="https://web.archive.org/web/20261202101010/https://example.test/a.pdf",
    )
    paths = CorpusPaths(pdf_cache=tmp_path / "pdfs", pages_dir=tmp_path / "t")

    def handler(req):
        if "web.archive.org" in str(req.url):
            assert "id_/" in str(req.url)
            return httpx.Response(200, content=original)
        return httpx.Response(200, content=text_pdf(["The issuer re-uploaded an edited file."]))

    res = fetch_file(_tender([f]), f, paths, _client(handler), sleep=NO_SLEEP)
    assert res.source == "wayback"
    assert paths.pdf("T1", "f1").read_bytes() == original


def test_stale_cache_is_dropped_and_refetched(tmp_path):
    data = text_pdf([GOOD])
    f = _file(sha256=sha256_bytes(data))
    paths = CorpusPaths(pdf_cache=tmp_path / "pdfs", pages_dir=tmp_path / "t")
    target = paths.pdf("T1", "f1")
    target.parent.mkdir(parents=True)
    target.write_bytes(b"%PDF-stale")
    res = fetch_file(
        _tender([f]), f, paths, _client(lambda r: httpx.Response(200, content=data)), sleep=NO_SLEEP
    )
    assert res.source == "live"


# ------------------------------------------------------------------ pdf io + pages


def test_text_pdf_roundtrip(tmp_path):
    p = tmp_path / "a.pdf"
    p.write_bytes(text_pdf([GOOD, "Second page"]))
    assert page_count(p) == 2
    texts = extract_texts(p)
    assert "Earnest money deposit" in texts[0]
    assert "Second page" in texts[1]


def _corpus(tmp_path, tender: ManifestTender, pdfs: dict[str, bytes]):
    paths = CorpusPaths(
        manifest=tmp_path / "manifest.json",
        pdf_cache=tmp_path / "pdfs",
        pages_dir=tmp_path / "corpus" / "tenders",
    )
    for fid, data in pdfs.items():
        target = paths.pdf(tender.tender_id, fid)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    return paths


def test_build_pages_uses_text_layer_and_ocrs_scans(tmp_path):
    f1 = _file(sha256=None)
    f2 = ManifestFile(file_id="f2", role="corrigendum", title="Corr", url="https://example.test/b")
    t = _tender([f1, f2])
    paths = _corpus(tmp_path, t, {"f1": text_pdf([GOOD, GOOD + " two"]), "f2": image_pdf(2)})
    engine = FakeOcr()
    rows = build_tender_pages(t, paths, engine)
    assert [r.page for r in rows] == [1, 2, 3, 4]
    assert [r.source for r in rows] == ["pdf-text", "pdf-text", "ocr", "ocr"]
    assert [(r.file_id, r.file_page) for r in rows] == [("f1", 1), ("f1", 2), ("f2", 1), ("f2", 2)]
    assert engine.calls == 2
    assert rows[2].gate_reason == "empty" and rows[2].ocr_engine == "fake-ocr 0"


def test_build_pages_without_engine_marks_placeholders(tmp_path):
    t = _tender([_file()])
    paths = _corpus(tmp_path, t, {"f1": image_pdf(1)})
    (row,) = build_tender_pages(t, paths, None)
    assert row.source == "placeholder" and row.text == PLACEHOLDER


def test_force_ocr_ignores_a_text_layer(tmp_path):
    t = _tender([_file()], ocr_policy="force_ocr")
    paths = _corpus(tmp_path, t, {"f1": text_pdf([GOOD])})
    engine = FakeOcr("OCR reading of the hard case page, long enough to keep")
    (row,) = build_tender_pages(t, paths, engine)
    assert row.source == "ocr" and row.gate_reason == "force_ocr"
    assert "hard case" in row.text


def test_build_pages_refuses_a_cached_file_that_differs_from_the_pin(tmp_path):
    t = _tender([_file(sha256="1" * 64)])
    paths = _corpus(tmp_path, t, {"f1": text_pdf([GOOD])})
    with pytest.raises(Exception, match="differs from pinned"):
        build_tender_pages(t, paths, None)


def _manifest(t: ManifestTender) -> Manifest:
    return Manifest(generated="2026-12-02", terms_note="n", tenders=[t])


def test_pages_freeze_and_lock_detect_drift(tmp_path):
    f = _file(sha256="2" * 64)
    t = _tender([f])
    paths = _corpus(tmp_path, t, {"f1": text_pdf([GOOD])})
    pdf_bytes = paths.pdf("T1", "f1").read_bytes()
    t = _tender([f.model_copy(update={"sha256": sha256_bytes(pdf_bytes)})])
    rows = build_tender_pages(t, paths, None)
    write_pages(rows, paths.pages("T1"))
    m = _manifest(t)
    write_lock(m, paths)
    assert verify_lock(m, paths) == []
    assert read_pages(paths.pages("T1"))[0].text.startswith("Earnest money")
    # tamper with a frozen page: the row text and its sha no longer agree
    p = paths.pages("T1")
    p.write_text(p.read_text(encoding="utf-8").replace("Earnest", "Earnezt"), encoding="utf-8")
    problems = verify_lock(m, paths)
    assert problems and "differs from corpus.lock" in problems[0]


def test_verify_lock_reports_missing_lock(tmp_path):
    t = _tender([_file()])
    paths = _corpus(tmp_path, t, {})
    assert "bench lock" in verify_lock(_manifest(t), paths)[0]


# ------------------------------------------------------------------ pin


def test_pin_records_hash_pages_and_text_layer(tmp_path):
    data = text_pdf([GOOD, GOOD])
    f = _file(scout_sha12=sha256_bytes(data)[:12])
    t = _tender([f])
    paths = _corpus(tmp_path, t, {})
    upd, warns = pin_file(
        t,
        f,
        paths,
        _client(lambda r: httpx.Response(200, content=data)),
        today="2026-12-02",
        sleep=NO_SLEEP,
    )
    assert upd.sha256 == sha256_bytes(data) and upd.pages == 2 and upd.text_layer == "good"
    assert upd.retrieved_at == "2026-12-02" and warns == []


def test_pin_warns_when_the_scout_hash_differs(tmp_path):
    data = text_pdf([GOOD])
    f = _file(scout_sha12="abcdefabcdef")
    t = _tender([f])
    _, warns = pin_file(
        t,
        f,
        _corpus(tmp_path, t, {}),
        _client(lambda r: httpx.Response(200, content=data)),
        sleep=NO_SLEEP,
    )
    assert warns and "scout" in warns[0]


def test_validate_manifest_release_gate():
    t = _tender([_file()])
    m = _manifest(t)
    assert validate_manifest(m) == []
    gate = validate_manifest(m, require_pins=True)
    assert any("sha256 missing" in p for p in gate)
    assert any("wayback" in p for p in gate)


# ------------------------------------------------------------------ wayback


def test_wayback_uses_existing_snapshot_when_bytes_match():
    data = text_pdf([GOOD])
    snap = "http://web.archive.org/web/20261202101010/https://example.test/a.pdf"

    def handler(req):
        if "available" in str(req.url):
            return httpx.Response(
                200,
                json={
                    "archived_snapshots": {
                        "closest": {"available": True, "status": "200", "url": snap}
                    }
                },
            )
        return httpx.Response(200, content=data)

    out = archive_file(
        _client(handler), "https://example.test/a.pdf", sha256_bytes(data), sleep=NO_SLEEP
    )
    assert out.wayback_url == snap.replace("http://", "https://") and out.note is None


def test_wayback_records_a_note_when_bytes_differ():
    snap = "https://web.archive.org/web/20261202101010/https://example.test/a.pdf"

    def handler(req):
        if "available" in str(req.url):
            return httpx.Response(
                200,
                json={
                    "archived_snapshots": {
                        "closest": {"available": True, "status": "200", "url": snap}
                    }
                },
            )
        return httpx.Response(200, content=b"%PDF-different")

    out = archive_file(_client(handler), "https://example.test/a.pdf", "3" * 64, sleep=NO_SLEEP)
    assert out.wayback_url is None and "bytes differ" in out.note


def test_wayback_rate_limit_leaves_a_gap_note():
    def handler(req):
        if "available" in str(req.url):
            return httpx.Response(200, json={"archived_snapshots": {}})
        return httpx.Response(429)

    out = archive_file(_client(handler), "https://example.test/a.pdf", "3" * 64, sleep=NO_SLEEP)
    assert out.wayback_url is None and "rate limited" in out.note


def test_wayback_save_page_now_then_verify():
    data = text_pdf([GOOD])
    snap_path = "/web/20261202111111/https://example.test/a.pdf"

    def handler(req):
        url = str(req.url)
        if "available" in url:
            return httpx.Response(200, json={"archived_snapshots": {}})
        if "/save/" in url:
            return httpx.Response(200, headers={"content-location": snap_path}, content=b"ok")
        return httpx.Response(200, content=data)

    out = archive_file(
        _client(handler), "https://example.test/a.pdf", sha256_bytes(data), sleep=NO_SLEEP
    )
    assert out.wayback_url == "https://web.archive.org" + snap_path and out.note is None
