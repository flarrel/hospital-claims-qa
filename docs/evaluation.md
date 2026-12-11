# Evaluation

## Method

The default dataset is generated locally. It has 520,000 claims for 10,000 simulated members across eight hospitals. Visit spacing, documentation flags, and code differences are controlled by the generator. The data exercises query logic and scale. It does not estimate rates in real hospitals.

The fixed question set covers 36 aggregate queries, 24 single-claim reviews, 24 policy questions, 16 supported drug-label questions, and 20 cases that should ask for clarification. A Python implementation counts visits independently of the DuckDB query. Expected claim flags come from the generator rules, and the source questions specify an expected source ID.

A case passes when the operation, exact count or flags, source ID, or clarification state matches its expected result. The checked-assertion rate covers wrong numeric results, claim flags, wrong-source answers, and any answer where clarification was expected. It excludes omitted answers, which still lower case accuracy. HTTP latency includes the application, model round trip, and response body.

## Results

Measured on Apple Silicon with macOS 14.3 and local models. Each accuracy run used one client.

| Run | Correct | Full-response p50 | Full-response p95 | Unsupported or incorrect assertions |
|---|---:|---:|---:|---:|
| Initial prompt and dense-search baseline | 103/120 | 361 ms | 607 ms | 19/129 |
| Initial evidence-backed version | 112/120 | 14 ms | 472 ms | 8/124 |
| Release regression after routing changes | 118/120 | 12 ms | 344 ms | 0/122 |

The first two runs used the fixed set before their results were reviewed. The release run reused the same questions after fixing the observed errors. A follow-up smoke run passed 12 additional scenarios.

- The release got 36/36 aggregate cases, 24/24 claim reviews, 22/24 policy questions, 16/16 supported drug-label questions, and 20/20 clarification cases. There were no HTTP errors.
- The prompt-only claim-review baseline got 19/24. The release compares recorded and submitted codes and reads the missing-summary flag directly from the record. It got 24/24.
- The small and larger models each got 16/16 on the supported drug-label cases in the initial evidence-backed version. Exact ingredient pairs limit the acceptable label sources.
- Policy retrieval placed the expected source first for 17/24 dense-only searches and 20/24 after reranking. Both retrieved the expected source in the top four for 23/24 cases. The separate source-selection check includes the app's topic and version filters.
- The two release misses were both about who prepares the discharge summary. The app asked for clarification despite retrieving the doctor-responsibility note. Earlier versions also returned unrelated sources or routed a summary count to readmissions.

The release's p95 for the query step was 13 ms and for retrieval was 5 ms. In a pre-release cold/warm check, the first policy request took 525 ms after startup and repeats took 205–207 ms. Model loading is outside those request timings.

## Routing, cache, and throughput

The load test repeats eight policy and label questions for 24 requests per configuration. All four runs got 24/24 correct.

| Configuration | Requests/sec | Full-response p95 | Modeled cost per 24 requests |
|---|---:|---:|---:|
| Larger model only, cache off | 2.78 | 397 ms | $0.00379500 |
| Routed models, cache off | 3.09 | 405 ms | $0.00298950 |
| Routed models, cache on | 4.24 | 278 ms | $0.00093469 |
| Routed models, cache off, two concurrent clients | 4.15 | 778 ms | $0.00298950 |

The server reused 3,471 prompt tokens in the cached run. At illustrative rates of $1.00 per million tokens for the larger model and $0.25 for the smaller model, with reused input priced at 25%, routing and caching lowered the modeled cost by 75.4% on this repeated workload. The app paid $0 in API fees during the local runs. Concurrent batching raised throughput, with a higher p95 for individual requests.

## Run the checks

Start the app with `./scripts/run`. From the checkout, use another terminal:

```sh
work_dir="$(cd ../internal/runtime && pwd)"
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$work_dir/tmp"
"$work_dir/venv/bin/python" -m unittest discover -s tests -v
"$work_dir/venv/bin/python" -m claims_qa.evaluate --workers 1
"$work_dir/venv/bin/python" -m claims_qa.evaluate --strategies large --families drug --output drug-large.json
"$work_dir/venv/bin/python" -m claims_qa.benchmark
```

The commands save case results and measured usage in the work directory. Use distinct `--output` filenames to keep results from multiple runs. Source IDs and public references are in [the source set](../claims_qa/sources.json).

For a walkthrough, start with claim KLM-1007. A reviewer sees the recorded and submitted codes, the missing resume, and the cited guidance. An engineer can follow the same check through the typed request, fixed SQL, and expected flags in the eval. Next, ask a policy question to show source retrieval and open a cited passage.
