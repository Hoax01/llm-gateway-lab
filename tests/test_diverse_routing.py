import pytest

from benchmarks.collect_diverse import fingerprint
from benchmarks.train_diverse import load_pairs, metrics


def test_pairs_require_matching_complete_checkpoints():
    case = {"id": "x", "prompt": "question", "answer": "A"}
    rows = [{"id": "x", "strategy": model, "model": model, "answer": "A",
             "correct": model == "large", "latency_ms": 100,
             "case_sha256": fingerprint(case)} for model in ("small", "large")]
    pairs = load_pairs([case], rows)
    assert metrics(pairs, [0.0]*9, 0.5)["strategies"]["large"]["correct"] == 1
    with pytest.raises(ValueError):
        load_pairs([case], rows[:1])
    with pytest.raises(ValueError):
        load_pairs([{**case, "prompt": "changed"}], rows)
    with pytest.raises(ValueError):
        load_pairs([case], rows + rows[:1])
