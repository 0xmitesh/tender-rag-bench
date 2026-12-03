"""Method registry. Config names map to implementations here and nowhere else."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from tender_bench.methods.base import Method
from tender_bench.methods.density_upstream import DensityUpstream
from tender_bench.methods.hybrid import Hybrid, Reranker
from tender_bench.methods.long_context import LongContextPdf, LongContextText
from tender_bench.schemas import MethodSpec

METHOD_NAMES = ("density_upstream", "long_context_text", "hybrid", "long_context_pdf")


def build_method(
    spec: MethodSpec,
    *,
    reranker: Reranker | None = None,
    index_root: Path | None = None,
) -> Method:
    settings: dict[str, Any] = dict(spec.settings)
    if spec.name == "density_upstream":
        return DensityUpstream(settings, index_root=index_root)
    if spec.name == "long_context_text":
        return LongContextText(settings)
    if spec.name == "hybrid":
        return Hybrid(settings, reranker=reranker)
    if spec.name == "long_context_pdf":
        return LongContextPdf(settings)
    raise ValueError(f"unknown method {spec.name!r}")
