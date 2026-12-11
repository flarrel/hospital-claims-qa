from argparse import ArgumentParser
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx

from .__main__ import DEFAULT_RUNTIME
from .cases import held_out
from .evaluate import run
from .retrieval import Evidence, load_passages


def retrieval_metrics(runtime, cases):
    metrics = {}
    with TemporaryDirectory(prefix="rank-", dir=runtime / "tmp") as draft:
        copy = Path(draft)
        (copy / "models").symlink_to(runtime.resolve() / "models", target_is_directory=True)
        index = Evidence(copy)
        try:
            for name, rerank in (("dense", False), ("dense_and_reranked", True)):
                ranked = [
                    (case.expected["source"], [p.id for p in index.search(case.question, "policy", rerank=rerank)])
                    for case in cases if case.family == "policy"
                ]
                metrics[name] = {
                    "questions": len(ranked),
                    "recall_at_1": sum(source in hits[:1] for source, hits in ranked),
                    "recall_at_4": sum(source in hits[:4] for source, hits in ranked),
                }
        finally:
            index.close()
    return metrics


def modeled_cost(usage, small_rate, large_rate, cached_fraction):
    rates = {"small": small_rate, "large": large_rate}
    cost = 0.0
    for model, tokens in usage.items():
        reused = min(tokens["prompt"], tokens["cached"])
        billed = tokens["prompt"] - reused + tokens["completion"] + reused * cached_fraction
        cost += rates[model] * billed / 1_000_000
    return round(cost, 8)


def main():
    parser = ArgumentParser(description="Measure routing, cache reuse and concurrent inference.")
    parser.add_argument("--url", default="http://127.0.0.1:8765")
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_RUNTIME)
    parser.add_argument("--small-rate", type=float, default=0.25, help="Illustrative USD per 1M tokens.")
    parser.add_argument("--large-rate", type=float, default=1.0, help="Illustrative USD per 1M tokens.")
    parser.add_argument("--cached-fraction", type=float, default=0.25)
    args = parser.parse_args()
    if min(args.small_rate, args.large_rate) < 0 or not 0 <= args.cached_fraction <= 1:
        parser.error("Use nonnegative rates and a cache fraction between 0 and 1.")
    _, passages = load_passages()
    evidence = {p.id: p for p in passages}
    cases = [c for c in held_out() if c.family in {"policy", "drug"}]
    workload = cases[::5] * 3
    workload = [replace(case, id=f"bench-{index:02d}") for index, case in enumerate(workload, 1)]
    trials = {
        "always_large_uncached": ("large_uncached", 1),
        "routed_uncached": ("uncached", 1),
        "routed_cached": ("v2", 1),
        "routed_concurrent_uncached": ("uncached", 2),
    }
    results = {}
    with httpx.Client(base_url=args.url, timeout=90, trust_env=False) as client:
        for name, (strategy, workers) in trials.items():
            summary, _ = run(client, workload, strategy, workers, evidence)
            summary["modeled_cost_usd"] = modeled_cost(
                summary["usage"], args.small_rate, args.large_rate, args.cached_fraction
            )
            summary["clients"] = workers
            results[name] = summary
            print(name, json.dumps(summary), flush=True)
    report = {
        "assumptions": {
            "small_usd_per_million": args.small_rate, "large_usd_per_million": args.large_rate,
            "cached_input_price_fraction": args.cached_fraction,
            "price_basis": "Illustrative rates applied to measured tokens, not provider charges.",
        },
        "runs": results,
        "policy_retrieval": retrieval_metrics(args.work_dir, cases),
    }
    print("policy_retrieval", json.dumps(report["policy_retrieval"]), flush=True)
    (args.work_dir / "benchmark.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
