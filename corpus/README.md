# Corpus

`manifest.json` is the corpus. One entry per tender, one or more files per tender:
issuer, source URL(s), `scout_sha12` (the hash prefix the 2026-12-02 scout saw) or the full
`sha256`, page count, text-layer quality, a Wayback snapshot, and notes. The `bench pin` command
fills hashes and counts from the live files; `bench wayback` records snapshots.

No PDF is ever committed. `.cache/pdfs/` and `corpus/tenders/` are gitignored.

## Terms and personal data

No source grants an explicit licence to redistribute these PDFs. The CPPP policy, as summarised
in the scout report, says reuse needs permission from the owning department; that summary is
unconfirmed, and the owner should read the live policy before publishing anything beyond
URLs, hashes and scripts. This repo therefore holds links, hashes and a fetch script. The OCR text
derived from the PDFs is published as a release asset, which the owner decides to do and which
can be withdrawn on request. Some documents contain official email addresses, phone numbers and
signature blocks; golden answers are tender facts, not names or contact details of officials.

## Selection (33 tenders, 60 files)

Chosen from the scout shortlist and the follow-up search, to cover each requirement:

| Group | Tenders |
| :-- | :-- |
| Works, born-digital | C01, C04 (NIT + RFP), C07, C12, C14, C20, C22 |
| Works, scanned or mixed | C05 (17 scanned annexure pages), C15, C17 (27 pages with no text layer) |
| Odisha OSCSC scans (2 of 6, to avoid one-issuer skew) | C44 (garbled OCR), C48 (OCR has `<br>` tags) |
| Goods | C25 (scanned), C27 (329 pages), C28 (292 pages, mixed) |
| Services and RFPs | C37, C38, C41 |
| Hindi and bilingual | C30 (hard case: mojibake text layer, OCR from images), C32, C35 (doubled glyphs) |
| Short scan stress | C43 (4 pages) |
| GeM tender + corrigenda sets | G1-G6: base documents, attachments and every substantive corrigendum |
| Tamil bulletins | R1-R5: Greater Chennai Corporation weekly bulletins, 100% scanned Tamil |

Notes:

- G1 is the IMD radiosonde bid (scout C26), G2 the IIT Kanpur GPU bid (C56 is its corrigendum 9),
  G3 the SBI catering bid (C55 is its corrigendum 1), G4 the I&B dashboard bid (scout C42).
  Those scout entries are folded into the sets, not listed twice.
- G1's RFP is 152 pages, which puts it in the large bucket.
- Kept out: C02, C06, C08-C11, C13, C16, C18, C19, C21, C23, C24, C26,
  C29, C31 (C30 is the one kept Hindi hard case), C33, C34, C36, C39, C40, C42, C45-C47, C49 and
  all standalone corrigenda C50-C59 (their base documents were not assembled). They remain
  candidates in the scout report if the owner wants more.
- Closed tenders are the standard: the documents are static.
- Page numbers in golden answers depend on the exact bytes. `bench fetch` fails loudly on any
  hash mismatch, and `bench pin` warns when a file differs from the scout's prefix.

## Link rot

The scout saw about 12% of probed URLs die or block. Run `bench wayback` before publishing and
keep the snapshot URL in the manifest. Gaps (rate limit, a page that does not archive) are
written to `wayback_note`, not hidden.

Wayback status at the time of writing: 19 of 60 files have a verified snapshot (the snapshot bytes
match the pinned SHA-256). 41 files have a `wayback_note`: Save Page Now answered HTTP 520/523 for
GeM, Odisha and HP hosts (the origin refuses Wayback's crawler), HTTP 404 for one Chennai bulletin,
and one URL (C28) only has an older snapshot with different bytes, which is not accepted. For those
files the pinned SHA-256 is the integrity anchor, and the mirror tarball release asset is the
availability anchor (owner action, see the PR).

Pin observations: the text-layer check marks C48 garbled, C30 and C35 only `partial`, and C15, C43
and C44 `good` although they are scans. Those scans are covered by `ocr_policy: force_ocr`. The
heuristic needs calibration on real OCR output before it is trusted for `auto`.
