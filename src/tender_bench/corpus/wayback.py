"""Wayback Machine snapshots for corpus URLs (public documents only).

`archive_file` checks for an existing snapshot, otherwise asks Save Page Now to capture the URL,
then downloads the raw snapshot bytes (id_ form) and compares the SHA-256 with the pin. Only a
snapshot that reproduces the pinned bytes is recorded as wayback_url. Anything else is recorded
as a wayback_note explaining the gap (rate limit, blocked, too large, bytes differ), never
silently skipped.

Save Page Now is rate limited for anonymous callers. The caller passes a `sleep`; on HTTP 429
this backs off and gives up for the file after `max_attempts`, leaving a note.
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from urllib.parse import quote

import httpx

from tender_bench.corpus.fetch import PLAIN_UA, raw_wayback_url
from tender_bench.hashing import sha256_bytes

AVAILABLE_API = "https://archive.org/wayback/available"
SAVE_URL = "https://web.archive.org/save/"
_SNAP = re.compile(r"/web/(\d{4,14})/(https?://.+)")


@dataclass
class WaybackOutcome:
    wayback_url: str | None
    note: str | None


def _snapshot_from_headers(r: httpx.Response, url: str) -> str | None:
    loc = r.headers.get("content-location") or ""
    m = _SNAP.search(loc)
    if m:
        return f"https://web.archive.org/web/{m[1]}/{m[2]}"
    final = str(r.url)
    m = _SNAP.search(final)
    if m and r.status_code == 200:
        return f"https://web.archive.org/web/{m[1]}/{m[2]}"
    return None


def find_existing(client: httpx.Client, url: str) -> str | None:
    try:
        r = client.get(AVAILABLE_API, params={"url": url}, headers={"User-Agent": PLAIN_UA})
        r.raise_for_status()
        closest = r.json().get("archived_snapshots", {}).get("closest")
    except (httpx.HTTPError, ValueError):
        return None
    if closest and closest.get("available") and closest.get("status") == "200":
        return str(closest["url"]).replace("http://", "https://", 1)
    return None


def save_page_now(
    client: httpx.Client,
    url: str,
    *,
    max_attempts: int = 3,
    backoff_s: float = 60.0,
    sleep: Callable[[float], None] = time.sleep,
) -> tuple[str | None, str | None]:
    """Return (snapshot_url, failure_reason)."""
    reason = "not attempted"
    for attempt in range(max_attempts):
        try:
            r = client.get(
                SAVE_URL + quote(url, safe=":/?=&%"),
                headers={"User-Agent": PLAIN_UA},
                follow_redirects=True,
                timeout=httpx.Timeout(180.0, connect=30.0),
            )
        except httpx.HTTPError as e:
            reason = f"{type(e).__name__}"
            sleep(backoff_s)
            continue
        if r.status_code == 429:
            reason = "rate limited (HTTP 429)"
            sleep(backoff_s * (attempt + 1))
            continue
        snap = _snapshot_from_headers(r, url)
        if snap:
            return snap, None
        reason = f"Save Page Now returned HTTP {r.status_code} without a snapshot"
        if r.status_code in (400, 403, 404, 523, 524):
            break
        sleep(backoff_s)
    return None, reason


def verify_snapshot(client: httpx.Client, snapshot: str, sha256: str) -> tuple[bool, str]:
    try:
        r = client.get(
            raw_wayback_url(snapshot),
            headers={"User-Agent": PLAIN_UA},
            follow_redirects=True,
            timeout=httpx.Timeout(180.0, connect=30.0),
        )
    except httpx.HTTPError as e:
        return False, f"snapshot not readable ({type(e).__name__})"
    if r.status_code != 200:
        return False, f"snapshot returned HTTP {r.status_code}"
    got = sha256_bytes(r.content)
    if got != sha256:
        return False, f"snapshot bytes differ (sha256 {got[:12]} vs pinned {sha256[:12]})"
    return True, "ok"


def archive_file(
    client: httpx.Client,
    url: str,
    sha256: str | None,
    *,
    sleep: Callable[[float], None] = time.sleep,
    save: bool = True,
) -> WaybackOutcome:
    snap = find_existing(client, url)
    reason = None
    if snap is None and save:
        snap, reason = save_page_now(client, url, sleep=sleep)
    if snap is None:
        return WaybackOutcome(None, f"no snapshot: {reason or 'none exists and saving was off'}")
    if sha256 is None:
        return WaybackOutcome(snap, "snapshot not verified against a pin")
    ok, why = verify_snapshot(client, snap, sha256)
    if ok:
        return WaybackOutcome(snap, None)
    return WaybackOutcome(None, f"snapshot taken but {why}: {snap}")
