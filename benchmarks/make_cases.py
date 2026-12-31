"""Deterministic, synthetic arithmetic benchmark. No model-generated labels."""
import json
import random
from pathlib import Path


def make_cases(seed=42, count=36):
    rng = random.Random(seed)
    cases = []
    for i in range(count):
        a, b, c = (rng.randint(3, 35) for _ in range(3))
        kind = i % 4
        if kind == 0:
            question, answer = f"What is {a} + {b}?", a + b
            category = "addition"
        elif kind == 1:
            question, answer = f"What is {a} times {b}?", a * b
            category = "multiplication"
        elif kind == 2:
            question = f"Start with {a}, multiply by {b}, then subtract {c}. What remains?"
            answer = a * b - c
            category = "two_step"
        else:
            d = rng.randint(2, 9)
            question = f"Start with {a}, multiply by {b}, then subtract {c}, then divide by {d} using floor division. What remains?"
            answer = (a * b - c) // d
            category = "three_step"
        cases.append({"id": f"q{i:03}", "category": category,
                      "prompt": question + " Reply with only the integer.",
                      "answer": str(answer)})
    rng.shuffle(cases)
    return cases


if __name__ == "__main__":
    target = Path(__file__).with_name("cases.jsonl")
    target.write_text("".join(json.dumps(c) + "\n" for c in make_cases()), encoding="utf-8")
