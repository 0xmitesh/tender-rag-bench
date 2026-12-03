"""Tiny synthetic PDFs for tests. Invented content only; no real tender data."""

from __future__ import annotations

import io
from pathlib import Path

from tender_bench.minipdf import text_pdf  # noqa: F401


def image_pdf(n_pages: int) -> bytes:
    """A PDF of blank raster pages: no text layer, like a scan."""
    from PIL import Image

    imgs = [Image.new("RGB", (200, 280), "white") for _ in range(n_pages)]
    buf = io.BytesIO()
    imgs[0].save(buf, format="PDF", save_all=True, append_images=imgs[1:])
    return buf.getvalue()


def write(path: Path, data: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path
