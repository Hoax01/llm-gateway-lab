import asyncio
import time
from collections import OrderedDict, Counter
from dataclasses import asdict, dataclass

from .types import Completion, Provider, ProviderError, Request, TransientError
from .learned_router import LearnedRouter


@dataclass
class RuleRouter:
    """A transparent heuristic using only the incoming prompt."""
    word_limit: int = 35

    def choose(self, prompt: str) -> str:
        words = prompt.lower().split()
        signals = (" then ", " remaining ", " altogether ", " each ", " compare ", " explain ")
        return "large" if len(words) > self.word_limit or any(s in f" {prompt.lower()} " for s in signals) else "small"


class TTLCache:
    def __init__(self, capacity=256, ttl=300, clock=time.monotonic):
        self.capacity, self.ttl, self.clock = capacity, ttl, clock
        self.items = OrderedDict()

    def get(self, key):
        entry = self.items.get(key)
        if entry is None:
            return None
        expiry, value = entry
        if expiry <= self.clock():
            del self.items[key]
            return None
        self.items.move_to_end(key)
        return value

    def put(self, key, value):
        if self.capacity <= 0 or self.ttl <= 0:
            return
        self.items[key] = (self.clock() + self.ttl, value)
        self.items.move_to_end(key)
        while len(self.items) > self.capacity:
            self.items.popitem(last=False)


@dataclass
class Result:
    text: str
    model: str
    input_tokens: int
    output_tokens: int
    latency_ms: float
    cache_hit: bool
    fallback: bool
    attempts: int
    estimated_cost_usd: float | None = None

    def as_dict(self):
        return asdict(self)


class Gateway:
    def __init__(self, providers: dict[str, Provider], router=None, cache=None, retries=1, rates=None, learned_router=None):
        self.providers = providers
        self.router = router or RuleRouter()
        self.learned_router = learned_router
        self.cache = cache if cache is not None else TTLCache()
        self.retries = retries
        self.rates = rates or {}
        self.metrics = Counter()

    async def generate(self, request: Request, strategy="routed", use_cache=True):
        if strategy not in {"small", "large", "routed", "learned"}:
            raise ValueError("Unknown strategy")
        if strategy == "learned":
            if self.learned_router is None:
                self.learned_router = LearnedRouter()
            selected = self.learned_router.choose(request.prompt)
        else:
            selected = self.router.choose(request.prompt) if strategy == "routed" else strategy
        start = time.perf_counter()
        key = (selected, request)
        cached = self.cache.get(key) if use_cache and request.temperature == 0 else None
        if cached:
            self.metrics["cache_hits"] += 1
            completion, model, fallback = cached
            self.metrics["requests"] += 1
            return Result(completion.text, model, completion.input_tokens, completion.output_tokens,
                          (time.perf_counter()-start)*1000, True, fallback, 0, 0.0 if model in self.rates else None)
        attempts = 0
        completion = None
        model = selected
        fallback = False
        for candidate in (selected, "large" if selected == "small" else "small"):
            model = candidate
            fallback = candidate != selected
            for retry in range(self.retries + 1):
                attempts += 1
                try:
                    completion = await self.providers[candidate].generate(request)
                    break
                except TransientError:
                    self.metrics["provider_errors"] += 1
                    if retry < self.retries:
                        await asyncio.sleep(min(0.1 * 2**retry, 1))
                except ProviderError:
                    self.metrics["provider_errors"] += 1
                    break
            if completion is not None:
                break
        if completion is None:
            self.metrics["failed_requests"] += 1
            raise ProviderError("All configured models failed")
        self.metrics["requests"] += 1
        self.metrics["model_" + model] += 1
        self.metrics["fallbacks"] += int(fallback)
        if use_cache and request.temperature == 0 and not fallback:
            self.cache.put(key, (completion, model, fallback))
        rate = self.rates.get(model)
        cost = ((completion.input_tokens * rate[0] + completion.output_tokens * rate[1]) / 1_000_000
                if rate is not None else None)
        self.metrics["input_tokens"] += completion.input_tokens
        self.metrics["output_tokens"] += completion.output_tokens
        return Result(completion.text, model, completion.input_tokens, completion.output_tokens,
                      (time.perf_counter()-start)*1000, False, fallback, attempts, cost)
