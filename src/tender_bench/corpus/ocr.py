"""OCR engines. The pipeline only sees the OcrEngine protocol, so the engine is swappable.

TesseractEngine shells out to the tesseract CLI (installed by ocr/Dockerfile for the release
build). It reads the page PNG on stdin and parses TSV output, which gives per-word confidence.
No manual fixing of OCR output is ever done (owner decision C4): what the engine returns is
what every method sees.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from dataclasses import dataclass
from typing import Protocol

# Manifest language tags to tesseract traineddata names.
TESSERACT_LANGS = {
    "en": "eng",
    "hi": "hin",
    "ta": "tam",
    "or": "ori",
    "od": "ori",
    "te": "tel",
    "kn": "kan",
    "mr": "mar",
    "bn": "ben",
    "pa": "pan",
    "gu": "guj",
    "ml": "mal",
}


@dataclass(frozen=True)
class OcrPage:
    text: str
    conf: float | None  # 0..1 mean word confidence, None when the engine gives none


class OcrEngine(Protocol):
    name: str

    @property
    def version(self) -> str: ...

    def recognize(self, png: bytes, langs: list[str]) -> OcrPage: ...


class OcrUnavailable(RuntimeError):
    pass


def tesseract_lang_arg(langs: list[str]) -> str:
    codes: list[str] = []
    for lang in langs:
        code = TESSERACT_LANGS.get(lang.lower())
        if code is None:
            raise ValueError(f"no tesseract language code known for {lang!r}")
        if code not in codes:
            codes.append(code)
    if "eng" not in codes:
        codes.append("eng")  # tender text is mixed with English numerals and terms
    return "+".join(codes)


def parse_tsv(tsv: str) -> OcrPage:
    """Rebuild reading-order text from tesseract TSV; mean confidence over real words."""
    lines: dict[tuple[int, int, int, int], list[str]] = {}
    confs: list[float] = []
    for row in tsv.splitlines()[1:]:
        cols = row.split("\t")
        if len(cols) < 12 or cols[0] != "5":
            continue
        text = cols[11].strip()
        if not text:
            continue
        key = (int(cols[1]), int(cols[2]), int(cols[3]), int(cols[4]))
        lines.setdefault(key, []).append(text)
        try:
            c = float(cols[10])
        except ValueError:
            continue
        if c >= 0:
            confs.append(c / 100)
    out: list[str] = []
    prev_par: tuple[int, int, int] | None = None
    for key in sorted(lines):
        par = key[:3]
        if prev_par is not None and par != prev_par:
            out.append("")
        out.append(" ".join(lines[key]))
        prev_par = par
    conf = sum(confs) / len(confs) if confs else None
    return OcrPage("\n".join(out).strip(), conf)


class TesseractEngine:
    name = "tesseract"

    def __init__(self, cmd: str = "tesseract", psm: int = 3, oem: int = 1, timeout_s: int = 300):
        self.cmd = cmd
        self.psm = psm
        self.oem = oem
        self.timeout_s = timeout_s
        self._version: str | None = None

    def _require(self) -> str:
        path = shutil.which(self.cmd)
        if not path:
            raise OcrUnavailable(
                f"{self.cmd!r} not found on PATH. Build the pinned container: "
                "`docker build -f ocr/Dockerfile -t tender-bench-ocr .` and run the pipeline "
                "inside it."
            )
        return path

    @property
    def version(self) -> str:
        if self._version is None:
            path = self._require()
            r = subprocess.run(
                [path, "--version"], capture_output=True, text=True, timeout=30, check=False
            )
            first = (r.stdout or r.stderr).splitlines()
            m = re.search(r"tesseract\s+(\S+)", first[0] if first else "")
            self._version = m[1] if m else "unknown"
        return self._version

    def recognize(self, png: bytes, langs: list[str]) -> OcrPage:
        path = self._require()
        args = [
            path,
            "stdin",
            "stdout",
            "-l",
            tesseract_lang_arg(langs),
            "--psm",
            str(self.psm),
            "--oem",
            str(self.oem),
            "tsv",
        ]
        r = subprocess.run(
            args, input=png, capture_output=True, timeout=self.timeout_s, check=False
        )
        if r.returncode != 0:
            raise OcrUnavailable(f"tesseract failed: {r.stderr.decode('utf-8', 'replace')[:300]}")
        return parse_tsv(r.stdout.decode("utf-8", "replace"))
