"""Collect paired local-model outputs for the diverse routing experiment.

Runs each model separately and appends one checkpoint per completed request.
Resume uses the case fingerprint and refuses mismatched model identities.
"""
import argparse
import hashlib
import json
import math
import time
from pathlib import Path


def fingerprint(case):
    return hashlib.sha256(json.dumps(case, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def load_rows(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


class LocalRunner:
    def __init__(self, path, threads):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        torch.set_num_threads(threads)
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(path, local_files_only=True,
                                                        torch_dtype=torch.float32).eval()
        self.digits = [self.tokenizer.encode(str(i), add_special_tokens=False) for i in range(10)]
        self.minus = self.tokenizer.encode("-", add_special_tokens=False)
        self.letters = [self.tokenizer.encode(c, add_special_tokens=False) for c in "ABCD"]
        if any(len(x) != 1 for x in self.digits + self.letters + [self.minus]):
            raise ValueError("This constrained benchmark requires single-token digits and letters")

    def run(self, case):
        tok, torch = self.tokenizer, self.torch
        prompt = tok.apply_chat_template([{"role": "user", "content": case["prompt"]}],
                                          tokenize=False, add_generation_prompt=True)
        inputs = tok(prompt, return_tensors="pt", add_special_tokens=False)
        start = inputs.input_ids.shape[1]
        digits = [x[0] for x in self.digits]
        letters = [x[0] for x in self.letters]
        minus, eos = self.minus[0], tok.eos_token_id
        def allowed(batch_id, ids):
            if case["format"] == "choice":
                return letters
            generated = ids[start:].tolist()
            if not generated:
                return digits + [minus]
            if generated == [minus]:
                return digits
            return digits + [eos]
        options = dict(max_new_tokens=1 if case["format"] == "choice" else 10,
                       do_sample=False, pad_token_id=eos, eos_token_id=eos,
                       prefix_allowed_tokens_fn=allowed)
        t = time.perf_counter()
        with torch.inference_mode():
            output = self.model.generate(**inputs, **options)
        elapsed = (time.perf_counter()-t)*1000
        tokens = output[0, start:]
        answer = tok.decode(tokens, skip_special_tokens=True).strip()
        return answer, elapsed, start, len(tokens)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", default="benchmarks/diverse-cases.jsonl")
    parser.add_argument("--output", default="results/diverse-paired.jsonl")
    parser.add_argument("--small", required=True)
    parser.add_argument("--large", required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--model", choices=["small", "large", "both"], default="both")
    parser.add_argument("--limit", type=int, help="Smoke-test first N cases")
    args = parser.parse_args()
    cases = load_rows(Path(args.cases))
    if args.limit:
        cases = cases[:args.limit]
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    existing = load_rows(path)
    done = {(r["id"], r["strategy"]): r for r in existing}
    if len(done) != len(existing):
        raise ValueError("Duplicate checkpoints")
    models = {"small": args.small, "large": args.large}
    for name in (["small", "large"] if args.model == "both" else [args.model]):
        model_path = Path(models[name]).resolve()
        identity = json.loads((model_path / "source.json").read_text(encoding="utf-8-sig"))
        model_key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        pending = []
        for case in cases:
            prior = done.get((case["id"], name))
            if prior:
                if prior["case_sha256"] != fingerprint(case) or prior["model_sha256"] != model_key:
                    raise ValueError("Checkpoint does not match current data or model")
            else:
                pending.append(case)
        if not pending:
            continue
        runner = LocalRunner(str(model_path), args.threads)
        # Warm-up is excluded from the saved measurements.
        runner.run(pending[0])
        with path.open("a", encoding="utf-8") as stream:
            for i, case in enumerate(pending, 1):
                answer, latency, inp, out = runner.run(case)
                row = {"id": case["id"], "strategy": name, "model": name,
                       "domain": case["domain"], "split": case["split"], "answer": case["answer"],
                       "response": answer, "correct": answer == case["answer"], "latency_ms": latency,
                       "input_tokens": inp, "output_tokens": out, "fallback": False,
                       "case_sha256": fingerprint(case), "model_sha256": model_key}
                stream.write(json.dumps(row, ensure_ascii=False)+"\n")
                stream.flush()
                if i % 20 == 0 or i == len(pending):
                    print(f"{name}: {i}/{len(pending)}", flush=True)
        del runner
        import gc
        gc.collect()


if __name__ == "__main__":
    main()
