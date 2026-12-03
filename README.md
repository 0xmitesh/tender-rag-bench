# tender-rag-bench

Head-to-head evaluation of retrieval methods on public Indian tender documents. It decides which
method TenderLens should use by evidence. Read [VISION.md](VISION.md) first: it is the contract
every change here is checked against. The pre-registered choices (split, buckets, runs, minimum
effect) are in [PREREG.md](PREREG.md).

This repository is the harness: the method interface, the three contestants plus one reference
row, the corpus manifest and OCR pipeline, the golden-set format, the scorer and the runner.
It does not contain golden answers, scored results or a results page yet.

## Contestants

All three read the same frozen OCR text, on the same model, with the same prompt suffix.

| Name | What it is |
| :-- | :-- |
| `density_upstream` | [theybash/density-rag](https://github.com/theybash/density-rag), pinned at commit `28a66264f34bd8937b4df1779cabaf725c810eca`, run unchanged through a thin OpenAI-style shim |
| `long_context_text` | the whole OCR text of a tender in one call |
| `hybrid` | dense (embedding) + BM25 retrieval, reciprocal-rank fusion, cross-encoder reranker |
| `long_context_pdf` | **reference row only**: Gemini reads the raw PDF. It is never part of the contest and is reported separately |

The model, embedder and judge are config values (`configs/runs/*.yaml`). The default is
`gemini-3.1-flash-lite` with `gemini-embedding-001`; any OpenAI-compatible endpoint works too.
The judge must be a different model family from the answering model, and the config refuses to
load otherwise.

## Install

Python 3.12 and [uv](https://docs.astral.sh/uv/).

```
uv sync                 # installs everything, including the pinned density-rag commit
uv sync --extra rerank  # only for real hybrid runs: local bge-reranker-v2-m3 (large download)
uv run bench --help
```

## Checks (no model quota, no network)

```
uv run ruff check
uv run ruff format --check
uv run pytest
```

Tests never call a model. Sockets are disabled during pytest, every model call goes through a
record/replay layer, and live calls are refused inside a test run.

## Corpus

`corpus/manifest.json` lists each tender: issuer, source URLs, page count, text-layer quality,
SHA-256 and a Wayback snapshot. No PDFs are in git. See [corpus/README.md](corpus/README.md) for
selection and terms.

```
uv run bench fetch              # download PDFs into .cache/pdfs and verify every SHA-256
uv run bench validate --require-pins   # release gate: hashes, pages, Wayback links present
```

### OCR text

Pages with a good text layer keep it. Image-only or garbled pages are OCRed with Tesseract
(`eng`, `hin`, `tam`, `ori`), with no manual fixing. The result is frozen as
`corpus/tenders/<id>/pages.jsonl` and hashed in `corpus/corpus.lock`. The runner refuses to start
if the text does not match the lock, so "the same OCR text for every method" is checked.

Tesseract is pinned by a container:

```
docker build -f ocr/Dockerfile -t tender-bench-ocr .
docker run --rm -v "$PWD:/work" tender-bench-ocr bench fetch
docker run --rm -v "$PWD:/work" tender-bench-ocr bench ocr
docker run --rm -v "$PWD:/work" tender-bench-ocr bench lock
uv run bench pack --out dist/corpus-pages.tar.gz      # the release asset, reproducible bytes
uv run bench unpack dist/corpus-pages.tar.gz          # anyone else: download, unpack, verify
```

The frozen pages are published as a release asset, not committed.

## Golden set

Format and rules: [golden/README.md](golden/README.md). Only `confirmed` rows are scored. The
dev/test split is per tender, stratified by size bucket, frozen in `golden/split.json`
(`bench split`).

## Run

1. **Smoke test (owner, one time, a few cents).** It settles the provider facts the code cannot
   know: usage reporting, JSON mode, thinking-token accounting, embeddings, raw-PDF input.

   ```
   export GEMINI_API_KEY=...          # never commit a key
   uv run bench smoke --config configs/runs/dev-gemini.yaml --mode record --allow-spend --budget-usd 0.10
   ```

   It writes `results/compat-smoke.json` and says which config values to set. Without
   `--allow-spend` and a budget, nothing live runs.

2. **Dev run** (records every model call to a cassette):

   ```
   uv run bench run --config configs/runs/dev-gemini.yaml --mode record --allow-spend --budget-usd 5
   ```

   A rerun resumes where it stopped. Budget exhaustion stops the run cleanly.

3. **Replay** any recorded run with zero quota: `--mode replay --cassette runs/<id>/cassette.jsonl`.

4. **Score:**

   ```
   uv run bench score --run runs/<id> --no-judge                 # deterministic checks only
   uv run bench score --run runs/<id> --judge-mode record --allow-spend --budget-usd 2
   ```

   Outputs `results.md`, `aggregate.json` and `score.json` inside the run folder.

5. **Judge calibration** (100 answers, human-labelled):

   ```
   uv run bench judge-sample --run runs/<id> -n 100     # blind sheet, no judge verdicts shown
   uv run bench judge-kappa --run runs/<id> --labels labels.jsonl
   ```

6. **Test split.** `split: test` in the config needs a tuning record per method (`trials: 0`
   is an honest value). Each method's test run is scored once; a second test run of the same
   settings is refused unless `--allow-repeat-test` is passed, and that is logged.

Headline score is `correct_and_cited`: the fact is right and the cited pages hit an acceptable
page set. Reported beside it: fact accuracy, citation hit, honest "not found", false abstain,
failure rate, cost per question, tokens and latency, each per method and per size bucket
(small up to 50 pages, medium 51-150, large over 150).

## Layout

```
src/tender_bench/   llm/ (client, record/replay) methods/ corpus/ scoring/ runner, cli
configs/runs/       run configs        pricing/   offline price tables (cost is computed, not read)
corpus/             manifest.json, README   golden/   schema docs, split, golden rows
ocr/                pinned OCR image   tests/     all offline
```
