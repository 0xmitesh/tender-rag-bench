# Golden set

Expected answers live here as JSONL, one object per line, any number of `*.jsonl` files.
Lines starting with `#` and blank lines are ignored. The schema is `GoldenRow` in
`src/tender_bench/schemas.py`; `uv run bench schema` writes JSON Schemas to `schemas/`.

This folder holds no answers yet. Drafting them is separate work, and no row counts until a
human confirms it.

## Rules (from VISION.md)

- Only `status: "confirmed"` rows are scored. A confirmed row needs `confirmed_by`.
  Drafts, `disputed` and `retired` rows load and validate but never run.
- A model may draft (`drafted_by.kind: "model"`). The owner confirms.
- Every answerable row names the page it comes from (`expected_pages`) and carries at least one
  verbatim `evidence` quote. `bench validate` checks that each quote appears in the frozen text
  of that page, so a wrong page number or a misquote fails before any run.
- Public tenders only. No customer or private documents, in any split.
- `synthetic: true` marks model-generated material (for example a company profile). It must be
  labelled, and `drafted_by.kind` must be `model`.
- The set is published in full. There is no private split.

## Fields

```json
{
  "fact_id": "F12",
  "tender_id": "C07",
  "question": "What is the earnest money deposit?",
  "category": "financial",
  "answer_type": "amount",
  "expected": {"value": "Rs. 25,00,000", "normalized": {"kind": "amount", "rupees": 2500000}, "aliases": ["25 lakh"]},
  "expected_pages": [[14], [14, 15]],
  "evidence": [{"page": 14, "quote": "Earnest Money Deposit of Rs. 25,00,000"}],
  "tags": ["table"],
  "split": "dev",
  "status": "draft",
  "drafted_by": {"kind": "model", "id": "drafter-1"},
  "confirmed_by": null
}
```

- `tender_id` is a manifest id. Page numbers are **global pages** of that tender: the files of a
  multi-file tender are concatenated in manifest order, and `pages.jsonl` maps each global page to
  `file_id` and `file_page`.
- `expected_pages` is a list of acceptable page sets (`any_of_sets`). A cited page set counts as a
  hit if it intersects any one set. Use several sets when the same fact is stated in more than one
  place. A one-page citation tolerance (+/-1) is also reported, as a secondary column.
- `split` must equal the tender's entry in `golden/split.json` (per tender, never per question).

## Answer types and normalized values

Typed answers are compared deterministically after normalising Indian formats ("Rs. 2,50,000",
"2.5 lakh", "Rs 1.2 crore", "31st March 2026", "31/03/2026", "ninety days", "3 months").

| `answer_type` | `expected` | `normalized` |
| :-- | :-- | :-- |
| `amount` | `value` | `{"kind": "amount", "rupees": 250000}` |
| `date` | `value` | `{"kind": "date", "iso": "2026-03-31"}` |
| `duration` | `value` | `{"kind": "duration", "text": "90 days"}` |
| `number`, `boolean`, `enum` | `value` | optional, `kind` must match the type |
| `list` | `items` | every item must appear in the answer |
| `text` | `value` | judged (different model family), never by string match |
| `not_found` | none | needs a `not_found` block: `reason`, optional `near_miss_pages` |
| `conflict` | | a `conflict` block with two or more `{value, pages}`; the answer must report them all |
| `corrigendum` | | a `corrigendum` block: `original` and `amended` `{value, pages}`; the **amended** value is correct |

`not_found` rows are required in the set: "not found" is the right answer when the tender does
not contain the fact, and a wrong "not found" on an answerable row is a miss (`false_abstain`).
For corrigendum rows the tender is a multi-file set (`role: base` and `role: corrigendum`).

## Split

```
uv run bench split            # writes golden/split.json (refuses to overwrite)
uv run bench split --force    # only before any golden row exists
```

About 30% of tenders go to dev, stratified by size bucket and seeded, so the same corpus always
gives the same split. Tune on dev. Test is scored once per method.
