import os

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .core import Gateway
from .providers import TransformersLocal
from .types import ProviderError, Request


class GenerateInput(BaseModel):
    prompt: str = Field(min_length=1, max_length=12000)
    max_tokens: int = Field(default=64, ge=1, le=512)
    temperature: float = Field(default=0, ge=0, le=2)
    strategy: str = Field(default="routed", pattern="^(small|large|routed|learned)$")
    use_cache: bool = True


def local_gateway():
    return Gateway({
        "small": TransformersLocal(os.getenv("GATEWAY_SMALL_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")),
        "large": TransformersLocal(os.getenv("GATEWAY_LARGE_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")),
    })


def create_app(gateway=None):
    gateway = gateway or local_gateway()
    app = FastAPI(title="LLM Gateway Lab", version="0.1.0")

    @app.post("/generate")
    async def generate(body: GenerateInput):
        try:
            result = await gateway.generate(Request(body.prompt, body.max_tokens, body.temperature),
                                            body.strategy, body.use_cache)
            return result.as_dict()
        except ProviderError:
            raise HTTPException(status_code=503, detail="All configured models failed")

    @app.get("/metrics")
    async def metrics():
        return dict(gateway.metrics)

    @app.get("/health")
    async def health():
        return {"status": "ok", "models_loaded": "lazy"}

    return app


app = create_app()
