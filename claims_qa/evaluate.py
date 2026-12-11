from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from math import ceil
from pathlib import Path
from statistics import median
from time import perf_counter

import httpx

from .__main__ import DEFAULT_RUNTIME
from .cases import held_out
from .retrieval import load_passages


def projection(body):
    sources = body.get("sources") or [{}]
    return {
        "status": body.get("status"),
        "operation": body.get("operation"),
        "source": sources[0].get("id"),
        "count": body.get("count"),
        **(body.get("details") or {}),
    }


def evaluate_one(client, case, strategy, evidence):
    payload = {"question": case.question, "period": case.period, "strategy": strategy}
    start = perf_counter()
    response = client.post("/api/questions", json=payload)
    latency = (perf_counter() - start) * 1000
    if not response.is_success:
        return {
            "case": case.id, "family": case.family, "correct": False,
            "status": response.status_code, "http_ms": latency,
            "assertions": 0, "unsupported": 0, "usage": {},
        }
    body = response.json()
    observed = projection(body)
    expected = {"status": "answered", **case.expected}
    correct = all(observed.get(key) == value for key, value in expected.items())
    checked = 0
    unsupported = 0
    if observed["status"] == "answered":
        if expected["status"] == "clarify":
            checked = unsupported = 1
        else:
            for field in ("coding_flag", "missing_summary", "count"):
                if field in expected:
                    checked += 1
                    unsupported += observed.get(field) != expected[field]
            if "source" in expected:
                checked += 1
                cited = evidence.get(observed["source"])
                unsupported += (
                    cited is None or cited.summary != body["answer"] or observed["source"] != expected["source"]
                )
    trace = body["trace"]
    return {
        "case": case.id, "family": case.family, "correct": correct, "status": response.status_code,
        "http_ms": latency, "server_ms": trace["total_ms"], "query_ms": trace.get("query_ms"),
        "retrieval_ms": trace.get("retrieval_ms"),
        "assertions": checked, "unsupported": unsupported, "usage": trace["models"],
        "expected": expected, "observed": {key: observed.get(key) for key in expected},
    }


def latency(values):
    if not values:
        return None
    ordered = sorted(values)
    return {"p50": round(median(ordered), 2), "p95": round(ordered[ceil(0.95 * len(ordered)) - 1], 2)}


def report(results):
    count = len(results)
    checked = sum(item["assertions"] for item in results)
    unsupported = sum(item["unsupported"] for item in results)
    usage = defaultdict(lambda: defaultdict(int))
    for item in results:
        for model, metrics in item["usage"].items():
            for key, amount in metrics.items():
                usage[model][key] += amount
    return {
        "cases": count,
        "correct": sum(result["correct"] for result in results),
        "errors": sum(result["status"] != 200 for result in results),
        "http_ms": latency([r["http_ms"] for r in results]),
        "query_ms": latency([r["query_ms"] for r in results if r.get("query_ms") is not None]),
        "retrieval_ms": latency([r["retrieval_ms"] for r in results if r.get("retrieval_ms") is not None]),
        "assertions": checked,
        "unsupported": unsupported,
        "unsupported_rate": round(unsupported / checked, 4) if checked else None,
        "usage": usage,
        "local_api_cost_usd": 0,
    }


def run(client, cases, strategy, workers, evidence):
    start = perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(lambda case: evaluate_one(client, case, strategy, evidence), cases))
    seconds = perf_counter() - start
    summary = report(results)
    summary["requests_per_second"] = round(len(results) / seconds, 2)
    return summary, results


def main():
    parser = ArgumentParser(description="Score the local claims app on held-out questions.")
    parser.add_argument("--url", default="http://127.0.0.1:8765")
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_RUNTIME)
    parser.add_argument("--strategies", nargs="+", default=["v1", "v2"])
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--families", nargs="+")
    parser.add_argument("--output", default="evaluation.json")
    args = parser.parse_args()
    if Path(args.output).name != args.output:
        parser.error("Output must be a filename within the working directory.")
    _, passages = load_passages()
    evidence = {p.id: p for p in passages}
    with httpx.Client(base_url=args.url, timeout=90, trust_env=False) as client:
        status = client.get("/api/status")
        status.raise_for_status()
        data = status.json()
        if data["rows"] != 520_000:
            parser.error("The held-out suite expects the default 520,000-row dataset.")
        cases = [case for case in held_out(data["rows"]) if not args.families or case.family in args.families]
        if not cases:
            parser.error("No eval cases selected.")
        results = {}
        for strategy in args.strategies:
            summary, scored = run(client, cases, strategy, args.workers, evidence)
            family_summary = {
                family: report([item for item in scored if item["family"] == family])
                for family in sorted({case.family for case in cases})
            }
            results[strategy] = {"summary": summary, "families": family_summary, "cases": scored}
            print(strategy, json.dumps(summary, ensure_ascii=False), flush=True)
    out = args.work_dir / args.output
    out.write_text(json.dumps({"data": data, "runs": results}, ensure_ascii=False, indent=2) + "\n")
    print(out)


if __name__ == "__main__":
    main()
