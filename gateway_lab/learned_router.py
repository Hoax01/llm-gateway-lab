"""Small, dependency-free logistic router for paired model evaluations."""
import json
import math
import re
from pathlib import Path

FEATURE_VERSION = 1
FEATURES = ("bias", "words", "numbers", "sentences", "then", "each", "times", "percent", "compare")
DEFAULT_MODEL = Path(__file__).with_name("router_model_diverse.json")


def features(prompt: str) -> list[float]:
    text = prompt.lower()
    words = re.findall(r"\b\w+\b", text)
    return [
        1.0, min(len(words) / 100, 3.0),
        min(len(re.findall(r"\d+(?:\.\d+)?", text)) / 8, 3.0),
        min(len(re.findall(r"[.!?]+", text)) / 8, 3.0),
        float(bool(re.search(r"\bthen\b", text))),
        float(bool(re.search(r"\b(each|per)\b", text))),
        float(bool(re.search(r"\b(times|multiply|multiplied)\b", text))),
        float("%" in text or "percent" in text),
        float(bool(re.search(r"\b(compare|difference|more|less)\b", text))),
    ]


def sigmoid(value: float) -> float:
    if value >= 0:
        return 1 / (1 + math.exp(-value))
    e = math.exp(value)
    return e / (1 + e)


class LearnedRouter:
    """Select large when the weighted classifier score exceeds a budget cutoff."""
    def __init__(self, model_path=DEFAULT_MODEL):
        data = json.loads(Path(model_path).read_text(encoding="utf-8"))
        if data.get("feature_version") != FEATURE_VERSION or data.get("features") != list(FEATURES):
            raise ValueError("Router model feature version does not match")
        self.weights = [float(w) for w in data["weights"]]
        self.threshold = float(data["threshold"])
        if len(self.weights) != len(FEATURES) or not all(map(math.isfinite, self.weights)) or not 0 <= self.threshold <= 1:
            raise ValueError("Invalid router model")

    def score(self, prompt: str) -> float:
        return sigmoid(sum(w * x for w, x in zip(self.weights, features(prompt))))

    def choose(self, prompt: str) -> str:
        return "large" if self.score(prompt) >= self.threshold else "small"
