"""Fit on train only, report validation and untouched test paired outcomes."""
import argparse
import hashlib
import json
import math
import random
import statistics
from pathlib import Path

from benchmarks.collect_diverse import fingerprint, load_rows
from benchmarks.learned_routing import budget_threshold, fit
from gateway_lab.core import RuleRouter
from gateway_lab.learned_router import FEATURES, FEATURE_VERSION, features, sigmoid


def load_pairs(cases, rows):
    indexed = {}
    identities = {}
    for row in rows:
        key = (row["id"], row["strategy"])
        if key in indexed or key[1] not in ("small", "large") or row.get("fallback"):
            raise ValueError("Duplicate or invalid model result")
        if "model_sha256" in row:
            prior = identities.setdefault(key[1], row["model_sha256"])
            if prior != row["model_sha256"]:
                raise ValueError("Mixed model revisions in results")
        indexed[key] = row
    pairs = []
    for case in cases:
        pair = {}
        for model in ("small", "large"):
            row = indexed.get((case["id"], model))
            if not row or row["case_sha256"] != fingerprint(case) or row["answer"] != case["answer"]:
                raise ValueError("Missing or mismatched result for " + case["id"])
            if row["model"] != model:
                raise ValueError("Unexpected model")
            pair[model] = row
        pairs.append((case["id"], case["prompt"], pair))
    if len(indexed) != 2*len(cases):
        raise ValueError("Unexpected extra results")
    return pairs


def choice(prompt, weights, threshold):
    score = sigmoid(sum(w*x for w, x in zip(weights, features(prompt))))
    return "large" if score >= threshold else "small"


def metrics(pairs, weights, threshold):
    rule = RuleRouter()
    selections = {}
    for name in ("small", "large", "rule", "learned", "oracle"):
        chosen = []
        for ident, prompt, pair in pairs:
            if name in ("small", "large"):
                selected = name
            elif name == "rule":
                selected = rule.choose(prompt)
            elif name == "learned":
                selected = choice(prompt, weights, threshold)
            else:
                selected = "large" if pair["large"]["correct"] and not pair["small"]["correct"] else "small"
            chosen.append((ident, selected, pair[selected]))
        selections[name] = chosen
    summary = {}
    for name, chosen in selections.items():
        times = sorted(r["latency_ms"] for _, _, r in chosen)
        summary[name] = {"n": len(chosen), "correct": sum(r["correct"] for _, _, r in chosen),
                         "accuracy": statistics.mean(r["correct"] for _, _, r in chosen),
                         "large_fraction": statistics.mean(m == "large" for _, m, _ in chosen),
                         "mean_selected_latency_ms": statistics.mean(times),
                         "p95_selected_latency_ms": times[math.ceil(.95*len(times))-1]}
    deltas = {}
    for baseline in ("small", "large", "rule"):
        a = [int(r["correct"]) for _, _, r in selections["learned"]]
        b = [int(r["correct"]) for _, _, r in selections[baseline]]
        delta = [x-y for x, y in zip(a, b)]
        rng = random.Random(2031)
        draws = sorted(statistics.mean(rng.choices(delta, k=len(delta))) for _ in range(2000))
        deltas["learned_minus_"+baseline] = {"accuracy_difference": statistics.mean(delta),
                                            "paired_bootstrap_ci95": [draws[50], draws[1949]]}
    return {"strategies": summary, "paired_accuracy_differences": deltas}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", default="benchmarks/diverse-cases.jsonl")
    parser.add_argument("--raw", default="results/diverse-paired.jsonl")
    parser.add_argument("--model", default="gateway_lab/router_model_diverse.json")
    parser.add_argument("--report", default="results/diverse-routing.json")
    parser.add_argument("--large-budget", type=float, default=.25)
    args = parser.parse_args()
    cases = load_rows(Path(args.cases))
    pairs = load_pairs(cases, load_rows(Path(args.raw)))
    splits = {s: [] for s in ("train", "validation", "test")}
    domains = {}
    for case, pair in zip(cases, pairs):
        splits[case["split"]].append(pair)
        domains.setdefault(case["domain"], {s: [] for s in splits})[case["split"]].append(pair)
    if any(not p for p in splits.values()):
        raise ValueError("All three splits are required")
    weights = fit(splits["train"])
    threshold = budget_threshold(splits["train"], weights, args.large_budget)
    model = {"feature_version": FEATURE_VERSION, "features": list(FEATURES), "weights": weights,
             "threshold": threshold, "training": {"target_large_fraction": args.large_budget,
             "steps": 1500, "rate": .15, "regularization": .05, "positive_weight": 3,
             "train_n": len(splits["train"]), "cases_sha256": hashlib.sha256(
                 json.dumps(cases, sort_keys=True, ensure_ascii=False).encode()).hexdigest()}}
    report = {"method": "Train-only fit and cutoff; fixed validation and test splits",
              "limitations": "Constrained numeric or A-D decoding, English benchmark tasks, single CPU timing per model and case. Latencies are selected recorded times, excluding routing and HTTP. Oracle uses labels. Test is disjoint by normalized prompt, not necessarily by semantic content.",
              "split_counts": {s: len(p) for s, p in splits.items()},
              "train_large_only": sum(p["large"]["correct"] and not p["small"]["correct"] for _, _, p in splits["train"]),
              "validation": metrics(splits["validation"], weights, threshold),
              "test": metrics(splits["test"], weights, threshold),
              "test_by_domain": {d: metrics(p["test"], weights, threshold) for d, p in domains.items() if p["test"]}}
    Path(args.model).write_text(json.dumps(model, indent=2)+"\n", encoding="utf-8")
    Path(args.report).write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(report["test"], indent=2))


if __name__ == "__main__":
    main()
