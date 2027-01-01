import asyncio
import json

import pytest
from fastapi.testclient import TestClient

from benchmarks.learned_routing import budget_threshold, fit, paired_cases, split_cases
from gateway_lab.api import create_app
from gateway_lab.core import Gateway
from gateway_lab.learned_router import FEATURES, FEATURE_VERSION, LearnedRouter, features
from gateway_lab.types import Completion, Request


def sample_pairs():
    return [(str(i), f"Question {i}", {"small": {"correct": i % 2 == 0},
                                       "large": {"correct": True}}) for i in range(8)]


def test_split_is_repeatable_and_disjoint():
    train, test = split_cases(sample_pairs())
    assert (train, test) == split_cases(sample_pairs())
    assert {p[0] for p in train}.isdisjoint(p[0] for p in test)
    assert any(not p[2]["small"]["correct"] for p in train)
    assert any(not p[2]["small"]["correct"] for p in test)
    assert fit(train) == fit(train)


def test_pair_validation_rejects_duplicates_and_missing():
    cases = [{"id": "a", "prompt": "question", "answer": "1"}]
    row = {"id": "a", "strategy": "small", "model": "small", "answer": "1", "correct": True}
    with pytest.raises(ValueError):
        paired_cases(cases, [row])
    with pytest.raises(ValueError):
        paired_cases(cases, [row, row])


def test_model_validation_and_feature_shape(tmp_path):
    assert len(features("Compare 3 times 4, then add 2.")) == len(FEATURES)
    path = tmp_path / "model.json"
    path.write_text(json.dumps({"feature_version": FEATURE_VERSION, "features": list(FEATURES),
                                "weights": [1.0] * len(FEATURES), "threshold": 0.5}))
    assert LearnedRouter(path).choose("hello") == "large"
    path.write_text('{"feature_version": 999}')
    with pytest.raises(ValueError):
        LearnedRouter(path)


def test_gateway_and_api_learned_strategy():
    class Provider:
        async def generate(self, request):
            return Completion("answer", 3, 1)

    class AlwaysLarge:
        def choose(self, prompt):
            return "large"

    gateway = Gateway({"small": Provider(), "large": Provider()}, learned_router=AlwaysLarge())
    result = asyncio.run(gateway.generate(Request("test"), "learned", False))
    assert result.model == "large"
    with TestClient(create_app(gateway)) as client:
        response = client.post("/generate", json={"prompt": "test", "strategy": "learned"})
        assert response.status_code == 200
        assert response.json()["model"] == "large"


def test_bundled_model_loads():
    router = LearnedRouter()
    assert router.choose("What is 2 + 2?") in {"small", "large"}


def test_budget_cutoff_uses_training_scores():
    pairs = sample_pairs()
    weights = fit(pairs)
    assert 0 <= budget_threshold(pairs, weights, 0.25) <= 1
    with pytest.raises(ValueError):
        budget_threshold(pairs, weights, 1.5)
