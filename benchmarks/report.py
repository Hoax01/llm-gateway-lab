"""Summarize completed raw runs without requiring model dependencies."""
import argparse
import json
import random
import statistics
from pathlib import Path

from .run import summarize


def paired_interval(rows, first, second, seed=7, repeats=2000):
    a = {r["id"]: int(r["correct"]) for r in rows if r["strategy"] == first}
    b = {r["id"]: int(r["correct"]) for r in rows if r["strategy"] == second}
    if not a or a.keys() != b.keys():
        raise ValueError("Strategies must have matching nonempty question IDs")
    delta = [a[k]-b[k] for k in sorted(a)]
    rng = random.Random(seed)
    draws = sorted(statistics.mean(rng.choices(delta, k=len(delta))) for _ in range(repeats))
    return {"difference": statistics.mean(delta), "ci95": [draws[int(.025*repeats)], draws[int(.975*repeats)-1]]}


def oracle_analysis(rows):
    small = {r["id"]: r["correct"] for r in rows if r["strategy"] == "small"}
    large = {r["id"]: r["correct"] for r in rows if r["strategy"] == "large"}
    if not small or small.keys() != large.keys():
        raise ValueError("Missing paired model results")
    ids = sorted(small)
    return {"oracle_accuracy": statistics.mean(bool(small[i] or large[i]) for i in ids),
            "small_only_correct": sum(small[i] and not large[i] for i in ids),
            "large_only_correct": sum(large[i] and not small[i] for i in ids),
            "both_correct": sum(small[i] and large[i] for i in ids),
            "both_wrong": sum(not small[i] and not large[i] for i in ids)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("raw", nargs="?", default="results/raw.jsonl")
    args = parser.parse_args()
    rows = [json.loads(line) for line in Path(args.raw).read_text(encoding="utf-8").splitlines() if line]
    report = {"strategies": summarize(rows),
              "routed_minus_large_accuracy": paired_interval(rows, "routed", "large"),
              "routed_minus_small_accuracy": paired_interval(rows, "routed", "small"),
              "oracle": oracle_analysis(rows), "categories": {}}
    for category in sorted({r["category"] for r in rows}):
        report["categories"][category] = summarize([r for r in rows if r["category"] == category])
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
