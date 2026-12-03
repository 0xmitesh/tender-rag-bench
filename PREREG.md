# Pre-registration

Fixed before any scored run. Changing a value below after results are seen invalidates the
affected comparison; if one must change, say so in the commit and rerun the whole field.

## Values chosen by the owner

| Item | Value |
| :-- | :-- |
| Dev / test split | about 30% dev, assigned per tender (never per question), stratified by size bucket, seeded, frozen in `golden/split.json` |
| Test use | each method is scored on test once per run; tuning happens on dev only; the tuning each method received is recorded with the run and published |
| Minimum effect (tie threshold) | 3 points of `correct_and_cited` |
| Size buckets (global pages per tender) | small up to 50, medium 51-150, large over 150 |
| Runs per method | 3 |
| Constant model | one answering model for every method; default `gemini-3.1-flash-lite`, a config value, free to change before the first scored run |
| Embedder | `gemini-embedding-001` (shared by hybrid and density); a config value |
| Judge | a different model family from the answering model, pinned and recorded; calibrated on 100 human-labelled answers (Cohen's kappa reported) |
| Long-context arm | the shared OCR text in one call; implicit-cache discounts are a secondary cost column, headline cost is list price |
| Raw-PDF arm | reference row only, reported separately, never part of the contest |
| Corpus text | one frozen OCR output (`corpus.lock`) used by every method |

## Metrics

- **Headline:** `correct_and_cited` = the fact is right and the cited pages hit an acceptable
  page set.
- Beside it, always: fact accuracy; citation hit exact and +/-1 page; citation precision and
  recall; honest "not found" accuracy; false-abstain rate; failure rate (errors, timeouts,
  context overflow, budget stops are scored as incorrect, never dropped); cost per question;
  input, output and thinking tokens; latency p50 and p95; run-to-run spread; answer consistency.
- All reported per method and per size bucket.
- Index-building cost (embeddings, density indexes) is measured by `Method.prepare()` and
  reported separately from per-question cost.
- Cost is computed from the pricing file in `pricing/`, not from any API field, so replays
  reproduce it.

## Rules of the questions

- "Not found" is the correct answer when the tender lacks the fact. An answer that abstains and
  also asserts a value counts as wrong. A "not found" on an answerable question is a miss.
- Conflict rows: the answer must report every conflicting value. Corrigendum rows: the amended
  value is correct. List rows: every item must be present.
- Free-text answers are judged by the judge model (other family); everything with a typed
  expected value is decided deterministically first, and the judge only sees what the
  deterministic check cannot decide.
- Rows without a verdict because the judge is absent are counted and excluded from rates, never
  guessed.

## Not decided yet (owner)

- **Composite score weights.** VISION requires them written before any scored run. They are not
  set here. Until the owner sets them, only the individual axes are reported.
- Latency range that gates a winner, and the tie rule's implementation (bootstrap confidence
  intervals): not part of the harness PR.
- Second model family for the rerun of the declared winner.

## Test ledger

`runs/test_ledger.jsonl` records every test-split scoring by method and settings hash. A second
test run of the same settings under a new run id is refused unless `--allow-repeat-test` is
given, and the override is logged.
