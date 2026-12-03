"""Fetch source PDFs into the local cache and verify them. Downloads are untrusted data.

Rules:
- Never executed, never written inside git-tracked paths (default cache is .cache/pdfs, ignored).
- A response is a PDF only if %PDF- appears in its first KB. HTML-instead-of-PDF fails loudly.
- If the manifest pins a SHA-256 the bytes must match. On a mismatch the live URL has changed
  (issuers re-upload edited files under the same name): fall back to the Wayback copy, and fail
  loudly if that also differs. A mismatching file is never kept at the cache path.
- Polite: one request at a time per host with a delay, identifying User-Agent.
- GeM buyer documents sit behind F5 bot defence that blocks browser-like User-Agents, while some
  issuer sites block non-browser ones. Hosts are mapped to the UA that works (HOST_UA).
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

import httpx

from tender_bench.corpus.manifest import CorpusPaths
from tender_bench.corpus.pdfio import looks_like_pdf
from tender_bench.hashing import sha256_bytes
from tender_bench.schemas import ManifestFile, ManifestTender

BROWSER_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/124.0 Safari/537.36"
)
PLAIN_UA = "tender-rag-bench-fetch/0.1 (research benchmark; public documents only)"
# Hosts that reject browser-like agents. Everything else gets BROWSER_UA first, then PLAIN_UA.
HOST_UA: dict[str, str] = {
    "bidplus.gem.gov.in": PLAIN_UA,
    "fulfilment.gem.gov.in": PLAIN_UA,
    "mkp.gem.gov.in": PLAIN_UA,
}
MAX_BYTES = 300 * 1024 * 1024
_WAYBACK_TS = re.compile(r"(https?://web\.archive\.org/web/)(\d{4,14})(?:id_)?(/.*)")


class FetchError(Exception):
    pass


class HashMismatch(FetchError):
    pass


@dataclass
class FetchResult:
    path: Path
    sha256: str
    bytes: int
    source: str  # "cache" | "live" | "wayback"
    url: str


def raw_wayback_url(url: str) -> str:
    """Wayback serves the original bytes (no toolbar rewriting) with the id_ flag."""
    m = _WAYBACK_TS.match(url)
    return f"{m[1]}{m[2]}id_{m[3]}" if m else url


def user_agents_for(url: str) -> list[str]:
    host = urlparse(url).hostname or ""
    pinned = HOST_UA.get(host)
    if pinned:
        return [pinned, BROWSER_UA]
    return [BROWSER_UA, PLAIN_UA]


def _download(client: httpx.Client, url: str) -> bytes:
    """GET with UA fallback. Returns verified-PDF bytes or raises FetchError."""
    last = "no attempt"
    for ua in user_agents_for(url):
        try:
            r = client.get(
                url,
                headers={"User-Agent": ua, "Accept": "application/pdf,*/*"},
                follow_redirects=True,
            )
        except httpx.HTTPError as e:
            last = f"{type(e).__name__}: {e}"
            continue
        if r.status_code != 200:
            last = f"HTTP {r.status_code}"
            continue
        body = r.content
        if len(body) > MAX_BYTES:
            raise FetchError(f"{url}: {len(body)} bytes exceeds the {MAX_BYTES} byte cap")
        if not looks_like_pdf(body):
            ctype = r.headers.get("content-type", "?")
            last = f"200 but not a PDF (content-type {ctype}, {len(body)} bytes)"
            continue
        return body
    raise FetchError(f"{url}: {last}")


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_bytes(data)
    tmp.replace(path)


def fetch_file(
    tender: ManifestTender,
    f: ManifestFile,
    paths: CorpusPaths,
    client: httpx.Client,
    *,
    delay_s: float = 1.0,
    sleep: Callable[[float], None] = time.sleep,
    use_wayback: bool = True,
) -> FetchResult:
    """Return a verified local copy of one manifest file, downloading it if needed."""
    target = paths.pdf(tender.tender_id, f.file_id)
    if target.exists():
        data = target.read_bytes()
        sha = sha256_bytes(data)
        if f.sha256 is None or sha == f.sha256:
            return FetchResult(target, sha, len(data), "cache", f.url)
        target.unlink()  # stale cache that no longer matches the pin

    sources: list[tuple[str, str]] = [("live", f.url)]
    if use_wayback and f.wayback_url:
        sources.append(("wayback", raw_wayback_url(f.wayback_url)))

    errors: list[str] = []
    for label, url in sources:
        if label == "live":
            sleep(delay_s)
        try:
            data = _download(client, url)
        except FetchError as e:
            errors.append(f"{label}: {e}")
            continue
        sha = sha256_bytes(data)
        if f.sha256 is not None and sha != f.sha256:
            errors.append(f"{label}: sha256 {sha[:12]} differs from pinned {f.sha256[:12]}")
            continue
        _atomic_write(target, data)
        return FetchResult(target, sha, len(data), label, url)
    detail = "; ".join(errors)
    cls = HashMismatch if any("differs from pinned" in e for e in errors) else FetchError
    raise cls(f"{tender.tender_id}/{f.file_id}: {detail}")


def make_client(timeout_s: float = 60.0) -> httpx.Client:
    """HTTP client that verifies TLS against the operating system trust store.

    Several issuer sites (for example nhidcl.com) serve an incomplete certificate chain. Browsers
    and curl repair it by fetching the missing intermediate; the bundled certifi store does not.
    truststore delegates to the OS verifier, so verification stays on and these hosts work.
    """
    import ssl

    import truststore

    ctx = truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    return httpx.Client(timeout=httpx.Timeout(timeout_s, connect=20.0), verify=ctx)
