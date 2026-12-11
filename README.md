# Hospital Claims QA

A local question and review tool for Indonesian hospital claims. Look up readmissions, group claims with differing diagnosis codes, and open the records and policy sources behind the answer.

The demo uses generated claim and encounter records. Claims, code-review flags, and readmission results in the demo are simulated. Policy references come from public guidance.

## Run locally

On Apple Silicon macOS with Python 3.12, run:

```sh
./scripts/bootstrap
./scripts/run
```

Open [localhost:8765](http://127.0.0.1:8765). The first start generates 520,000 claim rows and builds the source index. Later starts reuse both. Stop the app and its two model processes with Ctrl-C.

Setup downloads about 2 GB and keeps the Python environment, compiler, models, index, and generated database under `../internal/runtime` by default. To choose another directory, pass it to `bootstrap` and set `CLAIMS_WORK_DIR` when running the app. Both the web app and the model endpoints bind to loopback.

## Try these questions

- `Berapa readmisi dalam 30 hari terakhir?` shows a count, the dates used, and up to 12 example records.
- `Berapa klaim tanpa resume medis di RS 3 pada Juni 2024?` applies a date range and a hospital filter.
- `Periksa klaim KLM-1007.` shows the submitted and recorded codes and whether the resume is present.
- `Versi ICD-10 apa yang dipakai untuk kode diagnosis INA-CBG?` opens the guidance behind the answer.
- `Apa isi label tentang interaksi klaritromisin dan simvastatin?` opens the matching drug label. A pair outside the source set prompts for more evidence.

For the JSON API, open [API docs](http://127.0.0.1:8765/docs). Dates in queries can be given as ISO dates or as a month and year. A relative day count uses the selected end date, or the last day in the dataset. The 30-day readmission definition uses a prior inpatient discharge, even when that discharge falls before the selected reporting period.

## How answers are built

DuckDB answers supported count and record queries using validated arguments and fixed read-only statements. The local language models can choose an operation or choose a source, while the app builds numeric answers from query results. The sample claim groups are synthetic labels. A code difference is a prompt for review.

For policy and drug-label questions, multilingual E5 embeds source notes. Qdrant retrieves passages by type and can filter by source and version. Reranking gives exact terms and code names extra weight. The displayed note links to the original policy or label. The small label set supports evidence lookup for the included pairs.

Prompt and retrieval changes can be tested against the same question set without training a new model. Fine-tuning would require a larger labeled set of examples and an independent check that it improves a task like intent selection. Exact counts still come from the database.

See [method and results](docs/evaluation.md) for commands, measurements, and failure cases.
