"""Train and evaluate on recorded paired outputs without running model inference.

The fixed ID split is made before fitting. Timing estimates reuse the chosen
provider's recorded latency and exclude router overhead and network time.
"""
import argparse
import json
import random
import statistics
from pathlib import Path

from gateway_lab.core import RuleRouter
from gateway_lab.learned_router import FEATURES, FEATURE_VERSION, LearnedRouter, features, sigmoid


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def paired_cases(cases, raw):
    prompts = {}
    for case in cases:
        if case["id"] in prompts:
            raise ValueError("Duplicate case ID")
        prompts[case["id"]] = case
    pairs = {}
    for row in raw:
        strategy = row["strategy"]
        if strategy not in ("small", "large"):
            continue
        ident = row["id"]
        if ident not in prompts or row.get("fallback") or row.get("model") != strategy:
            raise ValueError("Unmatched case or fallback result")
        if str(row["answer"]) != str(prompts[ident]["answer"]):
            raise ValueError("Answer mismatch")
        pair = pairs.setdefault(ident, {})
        if strategy in pair:
            raise ValueError("Duplicate strategy result")
        pair[strategy] = row
    if set(pairs) != set(prompts) or any(set(p) != {"small", "large"} for p in pairs.values()):
        raise ValueError("Every case needs paired small and large results")
    return [(ident, prompts[ident]["prompt"], pairs[ident]) for ident in sorted(pairs)]


def split_cases(pairs, seed=2027, test_fraction=0.5):
    if len(pairs) < 4 or not 0 < test_fraction < 1:
        raise ValueError("Need at least four pairs and a valid test fraction")
    # Stratify on the training target so rare large-only wins can appear
    # in both splits. Singletons stay in training.
    groups = {False: [], True: []}
    for pair in pairs:
        groups[bool(pair[2]["large"]["correct"] and not pair[2]["small"]["correct"])].append(pair)
    rng = random.Random(seed)
    train, test = [], []
    for group in groups.values():
        group = sorted(group, key=lambda p: p[0])
        rng.shuffle(group)
        n_test = max(1, min(len(group)-1, round(len(group)*test_fraction))) if len(group) > 1 else 0
        test.extend(group[:n_test])
        train.extend(group[n_test:])
    if not train or not test:
        raise ValueError("Insufficient examples for a nonempty stratified split")
    rng.shuffle(train)
    rng.shuffle(test)
    return train, test


def fit(pairs, steps=1500, rate=0.15, regularization=0.05, positive_weight=3.0):
    examples = [(features(prompt), int(p["large"]["correct"] and not p["small"]["correct"]))
                for _, prompt, p in pairs]
    weights = [0.0] * len(FEATURES)
    for _ in range(steps):
        gradient = [0.0] * len(weights)
        for x, label in examples:
            error = (sigmoid(sum(w*v for w, v in zip(weights, x))) - label) * (positive_weight if label else 1.0)
            for j, value in enumerate(x):
                gradient[j] += error * value
        for j in range(len(weights)):
            penalty = regularization * weights[j] if j else 0.0
            weights[j] -= rate * (gradient[j] / len(examples) + penalty)
    return weights


def budget_threshold(train, weights, large_budget):
    """Choose a cutoff from training scores for an approximate large-model budget."""
    if not 0 < large_budget < 1:
        raise ValueError("Large budget must be between zero and one")
    scores = sorted((sigmoid(sum(w*x for w, x in zip(weights, features(prompt))))
                     for _, prompt, _ in train), reverse=True)
    n = max(1, min(len(scores)-1, round(len(scores)*large_budget)))
    return (scores[n-1] + scores[n]) / 2


def evaluate(pairs, weights, threshold):
    rule = RuleRouter()
    results = {}
    for name in ("small", "large", "rule", "learned", "oracle"):
        selected = []
        for ident, prompt, pair in pairs:
            if name in ("small", "large"):
                choice = name
            elif name == "rule":
                choice = rule.choose(prompt)
            elif name == "oracle":
                choice = "large" if pair["large"]["correct"] and not pair["small"]["correct"] else "small"
            else:
                score = sigmoid(sum(w*x for w, x in zip(weights, features(prompt))))
                choice = "large" if score >= threshold else "small"
            selected.append((choice, pair[choice]))
        times = sorted(row["latency_ms"] for _, row in selected)
        import math
        results[name] = {
            "n": len(selected), "correct": sum(bool(r["correct"]) for _, r in selected),
            "accuracy": statistics.mean(bool(r["correct"]) for _, r in selected),
            "large_fraction": statistics.mean(c == "large" for c, _ in selected),
            "mean_selected_latency_ms": statistics.mean(times),
            "p95_selected_latency_ms": times[math.ceil(.95*len(times))-1],
        }
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", default="benchmarks/gsm8k-numeric.jsonl")
    parser.add_argument("--raw", default="results/numeric-raw.jsonl")
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--large-budget", type=float, default=0.25,
                        help="Approximate fraction of training prompts sent to the large model")
    parser.add_argument("--model", default="gateway_lab/router_model.json")
    parser.add_argument("--report", default="results/learned-routing.json")
    args = parser.parse_args()
    pairs = paired_cases(read_jsonl(args.cases), read_jsonl(args.raw))
    train, test = split_cases(pairs, args.seed)
    weights = fit(train)
    threshold = budget_threshold(train, weights, args.large_budget)
    model = {"feature_version": FEATURE_VERSION, "features": list(FEATURES),
             "weights": weights, "threshold": threshold,
             "training": {"seed": args.seed, "steps": 1500, "rate": 0.15,
                          "regularization": 0.05, "positive_weight": 3.0,
                          "target_large_fraction": args.large_budget,
                          "train_ids": sorted(i for i, _, _ in train)}}
    report = {
        "method": "Fixed seeded split stratified by large-only correctness; offline selection from paired recorded outputs",
        "limitations": "Small exploratory sample; latency is selected recorded provider time, excluding routing and HTTP overhead. Oracle uses answers and cannot be deployed.",
        "seed": args.seed, "train_ids": sorted(i for i, _, _ in train),
        "test_ids": sorted(i for i, _, _ in test),
        "train_large_only": sum(bool(p["large"]["correct"] and not p["small"]["correct"]) for _, _, p in train),
        "test_large_only": sum(bool(p["large"]["correct"] and not p["small"]["correct"]) for _, _, p in test),
        "target_large_fraction": args.large_budget, "threshold": threshold,
        "test": evaluate(test, weights, threshold),
    }
    Path(args.model).write_text(json.dumps(model, indent=2)+"\n", encoding="utf-8")
    Path(args.report).write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(report["test"], indent=2))


if __name__ == "__main__":
    main()
