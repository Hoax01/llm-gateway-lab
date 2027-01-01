"""Build a fixed, disjoint multi-domain routing dataset from public benchmarks."""
import argparse
import json
import random
import time
import urllib.parse
import urllib.request
from pathlib import Path
from benchmarks.collect_diverse import fingerprint

SEED = 2031
GSM_REV = "3101c7d5072418e28b9008a6636bde82a006892c"
GSM_URL = f"https://raw.githubusercontent.com/openai/grade-school-math/{GSM_REV}/grade_school_math/data"
LETTERS = "ABCD"


def get_json(url):
    for attempt in range(5):
        try:
            with urllib.request.urlopen(url, timeout=90) as response:
                return json.load(response)
        except Exception:
            if attempt == 4:
                raise
            time.sleep(2 ** attempt)


def get_lines(url):
    with urllib.request.urlopen(url, timeout=90) as response:
        return [json.loads(line) for line in response.read().decode().splitlines() if line]


def mc_prompt(question, choices):
    return question.strip() + "\n" + "\n".join(f"{letter}. {choice.strip()}" for letter, choice in zip(LETTERS, choices)) + "\nReply with only the letter."


def gsm(split, excluded):
    rows = get_lines(f"{GSM_URL}/{split}.jsonl")
    result = []
    for i, row in enumerate(rows):
        ident = f"gsm{i:04}"
        if ident in excluded:
            continue
        answer = row["answer"].split("####")[-1].strip().replace(",", "")
        if not answer.lstrip("-").isdigit():
            continue
        result.append({"id": f"gsm-{split}-{i}", "domain": "math", "format": "number",
                       "prompt": row["question"] + " Reply with only the integer.", "answer": answer})
    return result


def hf_rows(dataset, config, split, rng):
    def page(offset, length=100):
        params = urllib.parse.urlencode(dict(dataset=dataset, config=config, split=split,
                                             offset=offset, length=length))
        return get_json("https://datasets-server.huggingface.co/rows?" + params)
    first = page(0, 1)
    total = first["num_rows_total"]
    # Sample windows for large datasets to keep requests modest.
    offsets = list(range(0, total, 100))
    rng.shuffle(offsets)
    rows = []
    for offset in offsets[:4]:
        rows.extend(item["row"] for item in page(offset, min(100, total-offset))["rows"])
    return rows


def arc(split, rng):
    result = []
    for row in hf_rows("allenai/ai2_arc", "ARC-Challenge", split, rng):
        choices = row["choices"]
        labels = choices["label"]
        if len(labels) != 4 or row["answerKey"] not in labels:
            continue
        answer = LETTERS[labels.index(row["answerKey"])]
        result.append({"id": f"arc-{split}-{row['id']}", "domain": "science", "format": "choice",
                       "prompt": mc_prompt(row["question"], choices["text"]), "answer": answer})
    return result


def hella(split, rng):
    result = []
    for row in hf_rows("Rowan/hellaswag", "default", split, rng):
        if len(row["endings"]) != 4 or str(row["label"]) not in "0123" or len(str(row["label"])) != 1:
            continue
        result.append({"id": f"hella-{split}-{row['ind']}", "domain": "commonsense", "format": "choice",
                       "prompt": mc_prompt("Choose the most plausible continuation.\n" + row["ctx"], row["endings"]),
                       "answer": LETTERS[int(row["label"])]})
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="benchmarks/diverse-cases.jsonl")
    args = parser.parse_args()
    rng = random.Random(SEED)
    old = set()
    for name in ("gsm8k.jsonl", "gsm8k-numeric.jsonl", "gsm8k-reasoning.jsonl"):
        for line in Path(__file__).with_name(name).read_text(encoding="utf-8-sig").splitlines():
            old.add(json.loads(line)["id"])
    sources = [
        ("math", gsm("train", set()), gsm("test", old)),
        ("science", arc("train", rng), arc("test", rng)),
        ("commonsense", hella("train", rng), hella("validation", rng)),
    ]
    output = []
    seen = set()
    for domain, training, testing in sources:
        def sample(rows, count):
            candidates = []
            for row in rows:
                key = " ".join(row["prompt"].lower().split())
                if key not in seen:
                    seen.add(key)
                    candidates.append(row)
            if len(candidates) < count:
                raise ValueError(f"Insufficient {domain} examples")
            return rng.sample(candidates, count)
        train_val = sample(training, 100)
        for i, row in enumerate(train_val):
            output.append({**row, "split": "train" if i < 80 else "validation"})
        output.extend({**row, "split": "test"} for row in sample(testing, 40))
    manifest_path = Path(__file__).with_name("diverse-manifest.jsonl")
    if manifest_path.exists():
        expected = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines() if line]
        actual = [{**{k: r[k] for k in ("id", "domain", "split", "format")},
                   "case_sha256": fingerprint(r)} for r in output]
        if actual != expected:
            raise ValueError("Upstream data differs from the published manifest; review source changes before proceeding")
    Path(args.output).write_text("".join(json.dumps(r, ensure_ascii=False)+"\n" for r in output), encoding="utf-8")
    print(f"Wrote {len(output)} examples to {args.output}")


if __name__ == "__main__":
    main()
