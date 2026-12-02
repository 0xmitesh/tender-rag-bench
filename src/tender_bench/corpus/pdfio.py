"""Thin PDF reader over pypdfium2 (the `ocr` extra). Source PDFs are untrusted data.

Nothing here executes anything from a PDF. pdfium is a native parser, so keep it patched and run
the pipeline from the pinned container for the release build (see ocr/Dockerfile).
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

PDF_MAGIC = b"%PDF-"


class PdfError(Exception):
    pass


def looks_like_pdf(head: bytes) -> bool:
    """A real PDF has %PDF- near the start. HTML error pages served as 200 do not."""
    return PDF_MAGIC in head[:1024]


def _pdfium() -> Any:
    try:
        import pypdfium2
    except ImportError as e:  # pragma: no cover - dev group installs it
        raise PdfError("pypdfium2 is not installed: run `uv sync --extra ocr`") from e
    return pypdfium2


def page_count(path: Path) -> int:
    pdfium = _pdfium()
    try:
        pdf = pdfium.PdfDocument(str(path))
    except Exception as e:
        raise PdfError(f"cannot open {path.name}: {e}") from e
    try:
        return len(pdf)
    finally:
        pdf.close()


def extract_texts(path: Path) -> list[str]:
    """The PDF's own text layer, one string per page (may be empty or garbage)."""
    pdfium = _pdfium()
    try:
        pdf = pdfium.PdfDocument(str(path))
    except Exception as e:
        raise PdfError(f"cannot open {path.name}: {e}") from e
    out: list[str] = []
    try:
        for i in range(len(pdf)):
            page = pdf[i]
            try:
                tp = page.get_textpage()
                try:
                    out.append(tp.get_text_range() or "")
                finally:
                    tp.close()
            finally:
                page.close()
    finally:
        pdf.close()
    return out


def render_png(path: Path, index: int, dpi: int = 300) -> bytes:
    """Render page `index` (0-based) to PNG bytes."""
    pdfium = _pdfium()
    pdf = pdfium.PdfDocument(str(path))
    try:
        page = pdf[index]
        try:
            bitmap = page.render(scale=dpi / 72)
            img = bitmap.to_pil()
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            return buf.getvalue()
        finally:
            page.close()
    finally:
        pdf.close()
