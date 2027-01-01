"""Run actual inference with cache disabled. Run from the repository root."""
import argparse
import asyncio
import json
import random
import re
import statistics
import time
from pathlib import Path

from gateway_lab.core import Gateway
from gateway_lab.providers import TransformersLocal
from gateway_lab.types import Request


def correct(text, answer):
    match = re.fullmatch(r"\s*(-?\d+)\s*[.]?\s*", text)
    return bool(match and int(match.group(1)) == int(answer))


def correct_reasoning(text, answer):
    matches = re.findall(r"final\s+answer\s*:\s*(-?\d[\d,]*)", text, flags=re.IGNORECASE)
    return bool(matches and int(matches[-1].replace(",", "")) == int(answer))


def summarize(rows):
    report = {}
    for strategy in ("small", "large", "routed", "learned"):
        subset = [r for r in rows if r["strategy"] == strategy]
        if not subset:
            continue
        times = sorted(r["latency_ms"] for r in subset)
        report[strategy] = {
            "n": len(subset), "accuracy": sum(r["correct"] for r in subset)/len(subset),
            "mean_ms": statistics.mean(times),
            "median_ms": statistics.median(times),
            "p95_ms": times[max(0, __import__("math").ceil(.95*len(times))-1)],
            "mean_input_tokens": statistics.mean(r["input_tokens"] for r in subset),
            "mean_output_tokens": statistics.mean(r["output_tokens"] for r in subset),
            "large_fraction": sum(r["model"] == "large" for r in subset)/len(subset),
        }
    return report


async def run(args):
    cases = [json.loads(line) for line in Path(args.cases).read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    if args.limit:
        cases = cases[:args.limit]
    gateway = Gateway({"small": TransformersLocal(args.small, args.threads, True, args.numeric_only),
                       "large": TransformersLocal(args.large, args.threads, True, args.numeric_only)}, retries=0)
    # Warm up both models outside measured requests.
    for strategy in ("small", "large"):
        await gateway.generate(Request("What is 1 + 1? Reply with only the integer.", 16), strategy, False)
    strategies = ("small", "large", "routed", "learned") if args.learned else ("small", "large", "routed")
    jobs = [(case, strategy) for case in cases for strategy in strategies]
    random.Random(17).shuffle(jobs)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    with out.open("w", encoding="utf-8") as stream:
        for case, strategy in jobs:
            result = await gateway.generate(Request(case["prompt"], args.max_tokens), strategy, False)
            row = {"id": case["id"], "category": case["category"], "strategy": strategy,
                   "answer": case["answer"], "response": result.text, "correct": (correct_reasoning if args.reasoning else correct)(result.text, case["answer"]),
                   "model": result.model, "latency_ms": result.latency_ms,
                   "input_tokens": result.input_tokens, "output_tokens": result.output_tokens,
                   "fallback": result.fallback}
            rows.append(row)
            stream.write(json.dumps(row) + "\n")
            stream.flush()
            print(f"{len(rows)}/{len(jobs)} {strategy} {case['id']} {result.latency_ms:.0f}ms", flush=True)
    summary = summarize(rows)
    Path(args.summary).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--small", required=True)
    parser.add_argument("--large", required=True)
    parser.add_argument("--cases", default="benchmarks/cases.jsonl")
    parser.add_argument("--output", default="results/raw.jsonl")
    parser.add_argument("--summary", default="results/summary.json")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--max-tokens", type=int, default=20)
    parser.add_argument("--reasoning", action="store_true")
    parser.add_argument("--numeric-only", action="store_true")
    parser.add_argument("--learned", action="store_true", help="Also run the bundled learned router")
    asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    main()
