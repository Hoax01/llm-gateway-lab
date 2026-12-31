import asyncio
import httpx
import pytest
from fastapi.testclient import TestClient

from gateway_lab.api import create_app
from gateway_lab.core import Gateway, RuleRouter, TTLCache
from gateway_lab.providers import AnthropicHTTP, openai, xai
from gateway_lab.types import Completion, ProviderError, Request, TransientError
from benchmarks.run import correct, summarize


class Fake:
    def __init__(self, text="ok", failures=0, error=TransientError):
        self.text, self.failures, self.error, self.calls = text, failures, error, 0

    async def generate(self, request):
        self.calls += 1
        if self.calls <= self.failures:
            raise self.error("failed")
        return Completion(self.text, 5, 2)


def test_router():
    router = RuleRouter()
    assert router.choose("What is 2 + 3?") == "small"
    assert router.choose("Multiply 3 by 4, then subtract 1.") == "large"
    assert router.choose("word " * 36) == "large"


def test_cache_expiry_lru():
    now = [0]
    cache = TTLCache(2, 10, lambda: now[0])
    cache.put("a", 1)
    cache.put("b", 2)
    assert cache.get("a") == 1
    cache.put("c", 3)
    assert cache.get("b") is None
    now[0] = 10
    assert cache.get("a") is None


def test_cache_and_sampling():
    async def scenario():
        a, b = Fake(), Fake()
        gateway = Gateway({"small": a, "large": b})
        req = Request("hello")
        assert not (await gateway.generate(req)).cache_hit
        assert (await gateway.generate(req)).cache_hit
        await gateway.generate(Request("hello", temperature=.5))
        assert a.calls == 2 and b.calls == 0
    asyncio.run(scenario())


def test_retry_and_fallback():
    async def scenario():
        a, b = Fake(failures=2), Fake("large")
        gateway = Gateway({"small": a, "large": b}, retries=1)
        result = await gateway.generate(Request("hello"))
        assert result.fallback and result.model == "large" and result.attempts == 3
        assert gateway.metrics["provider_errors"] == 2
        assert not (await gateway.generate(Request("hello"))).cache_hit
    asyncio.run(scenario())


def test_permanent_failure_and_both_fail():
    async def scenario():
        a, b = Fake(failures=10, error=ProviderError), Fake(failures=10)
        gateway = Gateway({"small": a, "large": b}, retries=0)
        with pytest.raises(ProviderError):
            await gateway.generate(Request("hello"))
        assert a.calls == b.calls == 1
        assert gateway.metrics["failed_requests"] == 1
    asyncio.run(scenario())


def test_api_validation():
    gateway = Gateway({"small": Fake("answer"), "large": Fake()})
    with TestClient(create_app(gateway)) as client:
        assert client.get("/health").status_code == 200
        assert client.post("/generate", json={"prompt": ""}).status_code == 422
        assert client.post("/generate", json={"prompt": "hello"}).json()["text"] == "answer"
        assert client.get("/metrics").json()["requests"] == 1


@pytest.mark.parametrize("factory,env", [(openai,"OPENAI_API_KEY"), (xai,"XAI_API_KEY")])
def test_chat_adapter(monkeypatch, factory, env):
    monkeypatch.setenv(env, "test")
    async def scenario():
        def handler(req):
            assert req.headers["Authorization"] == "Bearer test"
            return httpx.Response(200, json={"choices":[{"message":{"content":"hi"}}],
                                               "usage":{"prompt_tokens":3,"completion_tokens":1}})
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            result = await factory("test-model", client).generate(Request("hello"))
            assert result == Completion("hi", 3, 1)
    asyncio.run(scenario())


def test_anthropic_adapter(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    async def scenario():
        def handler(req):
            assert req.headers["x-api-key"] == "test"
            return httpx.Response(200, json={"content":[{"type":"text","text":"hi"}],
                                            "usage":{"input_tokens":4,"output_tokens":2}})
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            assert await AnthropicHTTP("test", client).generate(Request("hi")) == Completion("hi", 4, 2)
    asyncio.run(scenario())


def test_scoring():
    assert correct(" 42. ", "42")
    assert not correct("The answer is 42", "42")
    assert not correct("41", "42")

def test_optional_rate_card():
    async def scenario():
        gateway = Gateway({"small": Fake(), "large": Fake()}, rates={"small": (1, 2)})
        result = await gateway.generate(Request("hello"))
        assert result.estimated_cost_usd == pytest.approx(0.000009)
        cached = await gateway.generate(Request("hello"))
        assert cached.estimated_cost_usd == 0
        assert gateway.metrics["input_tokens"] == 5
    asyncio.run(scenario())

def test_fixed_benchmark_data():
    import json
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    for name, n in (("cases.jsonl", 36), ("gsm8k.jsonl", 40)):
        rows = [json.loads(s) for s in (root / "benchmarks" / name).read_text(encoding="utf-8").splitlines()]
        assert len(rows) == n == len({r["id"] for r in rows})
        assert all(r["answer"].lstrip("-").isdigit() for r in rows)


def test_http_error_classification():
    from gateway_lab.providers import check_status
    with pytest.raises(TransientError):
        check_status(httpx.Response(429))
    with pytest.raises(ProviderError):
        check_status(httpx.Response(401))

def test_oracle_and_reasoning_scoring():
    from benchmarks.report import oracle_analysis, paired_interval
    from benchmarks.run import correct_reasoning
    rows = [{"id":"a","strategy":"small","correct":False},
            {"id":"a","strategy":"large","correct":True},
            {"id":"b","strategy":"small","correct":True},
            {"id":"b","strategy":"large","correct":True}]
    assert oracle_analysis(rows)["oracle_accuracy"] == 1
    assert paired_interval(rows, "large", "small")["difference"] == .5
    assert correct_reasoning("Working. Final answer: 1,200", "1200")
    assert not correct_reasoning("No final marker", "12")
