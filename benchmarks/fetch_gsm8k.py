"""Fetch and deterministically sample the MIT-licensed GSM8K test split."""
import json
import random
import re
from pathlib import Path
from urllib.request import urlopen

REVISION = "3101c7d5072418e28b9008a6636bde82a006892c"
URL = f"https://raw.githubusercontent.com/openai/grade-school-math/{REVISION}/grade_school_math/data/test.jsonl"


def main():
    with urlopen(URL, timeout=60) as response:
        data = [json.loads(line) for line in response.read().decode().splitlines() if line]
    indexes = sorted(random.Random(2026).sample(range(len(data)), 40))
    rows = []
    for index in indexes:
        item = data[index]
        answer = item["answer"].split("####")[-1].strip().replace(",", "")
        if not re.fullmatch(r"-?\d+", answer):
            raise ValueError(f"Noninteger answer at index {index}")
        rows.append({"id": f"gsm{index:04}", "category": "gsm8k",
                     "prompt": item["question"] + " Reply with only the integer.",
                     "answer": answer})
    Path(__file__).with_name("gsm8k.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    remaining = sorted(set(range(len(data))) - set(indexes))
    held_out = sorted(random.Random(2027).sample(remaining, 32))
    reasoning = []
    for index in held_out:
        item = data[index]
        answer = item["answer"].split("####")[-1].strip().replace(",", "")
        if not re.fullmatch(r"-?\d+", answer):
            raise ValueError(f"Noninteger answer at index {index}")
        reasoning.append({"id": f"gsm{index:04}", "category": "gsm8k_reasoning",
                          "prompt": item["question"] + " Solve briefly. End with Final answer: <integer>.",
                          "answer": answer})
    Path(__file__).with_name("gsm8k-reasoning.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in reasoning), encoding="utf-8")

    numeric = [{**r, "category": "gsm8k_numeric",
                "prompt": r["prompt"].removesuffix(" Solve briefly. End with Final answer: <integer>.") +
                          " Reply with only the integer."} for r in reasoning]
    Path(__file__).with_name("gsm8k-numeric.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in numeric), encoding="utf-8")


if __name__ == "__main__":
    main()
