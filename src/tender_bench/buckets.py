"""Pre-registered document-size buckets (see PREREG.md). Pages, not tokens."""

from __future__ import annotations

SMALL_MAX_PAGES = 50
MEDIUM_MAX_PAGES = 150

BUCKETS = ("small", "medium", "large")


def bucket_for_pages(total_pages: int) -> str:
    """small <= 50 pages, medium 51-150, large > 150."""
    if total_pages < 1:
        raise ValueError(f"total_pages must be >= 1, got {total_pages}")
    if total_pages <= SMALL_MAX_PAGES:
        return "small"
    if total_pages <= MEDIUM_MAX_PAGES:
        return "medium"
    return "large"
