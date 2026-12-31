import asyncio
import os
import time

import httpx

from .types import Completion, ProviderError, Request, TransientError


class ChatHTTP:
    """OpenAI-compatible chat completions, used by OpenAI and xAI."""
    def __init__(self, model: str, base_url: str, key_env: str, client=None):
        self.model, self.url, self.key_env = model, base_url.rstrip("/") + "/chat/completions", key_env
        self.client = client

    async def generate(self, request: Request) -> Completion:
        key = os.environ.get(self.key_env)
        if not key:
            raise ProviderError(f"Missing environment variable {self.key_env}")
        payload = {"model": self.model, "messages": [{"role": "user", "content": request.prompt}],
                   "max_tokens": request.max_tokens, "temperature": request.temperature}
        try:
            if self.client:
                response = await self.client.post(self.url, json=payload, headers={"Authorization": f"Bearer {key}"})
            else:
                async with httpx.AsyncClient(timeout=60) as client:
                    response = await client.post(self.url, json=payload, headers={"Authorization": f"Bearer {key}"})
            check_status(response)
            data = response.json()
            usage = data.get("usage") or {}
            return Completion(data["choices"][0]["message"]["content"] or "",
                              usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0))
        except httpx.TransportError as exc:
            raise TransientError("Provider transport failed") from exc
        except (KeyError, ValueError, TypeError) as exc:
            raise ProviderError("Invalid provider response") from exc


def check_status(response):
    if response.status_code == 429 or response.status_code >= 500:
        raise TransientError(f"Provider HTTP {response.status_code}")
    if response.is_error:
        raise ProviderError(f"Provider HTTP {response.status_code}")


class AnthropicHTTP:
    def __init__(self, model: str, client=None):
        self.model, self.client = model, client

    async def generate(self, request: Request) -> Completion:
        key = os.environ.get("ANTHROPIC_API_KEY")
        if not key:
            raise ProviderError("Missing environment variable ANTHROPIC_API_KEY")
        headers = {"x-api-key": key, "anthropic-version": "2023-06-01"}
        payload = {"model": self.model, "max_tokens": request.max_tokens,
                   "temperature": request.temperature, "messages": [{"role": "user", "content": request.prompt}]}
        try:
            if self.client:
                response = await self.client.post("https://api.anthropic.com/v1/messages", headers=headers, json=payload)
            else:
                async with httpx.AsyncClient(timeout=60) as client:
                    response = await client.post("https://api.anthropic.com/v1/messages", headers=headers, json=payload)
            check_status(response)
            data = response.json()
            usage = data.get("usage") or {}
            return Completion("".join(c["text"] for c in data["content"] if c["type"] == "text"),
                              usage.get("input_tokens", 0), usage.get("output_tokens", 0))
        except httpx.TransportError as exc:
            raise TransientError("Provider transport failed") from exc
        except (KeyError, ValueError, TypeError) as exc:
            raise ProviderError("Invalid provider response") from exc


def openai(model, client=None):
    return ChatHTTP(model, "https://api.openai.com/v1", "OPENAI_API_KEY", client)


def xai(model, client=None):
    return ChatHTTP(model, "https://api.x.ai/v1", "XAI_API_KEY", client)


class TransformersLocal:
    """Lazy CPU inference. One lock serializes generation and model initialization."""
    def __init__(self, model: str, threads: int = 4, local_only: bool = False, numeric_only: bool = False):
        self.model_id, self.threads, self.local_only = model, threads, local_only
        self.numeric_only = numeric_only
        self.model = self.tokenizer = None
        self.lock = asyncio.Lock()

    def _generate(self, request):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        if self.model is None:
            torch.set_num_threads(self.threads)
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_id, local_files_only=self.local_only)
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_id, local_files_only=self.local_only, torch_dtype=torch.float32).eval()
        messages = [{"role": "user", "content": request.prompt}]
        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
        options = {"max_new_tokens": request.max_tokens, "do_sample": request.temperature > 0,
                   "pad_token_id": self.tokenizer.eos_token_id}
        if request.temperature > 0:
            options["temperature"] = request.temperature
        if self.numeric_only:
            digits = [self.tokenizer.encode(str(i), add_special_tokens=False) for i in range(10)]
            minus = self.tokenizer.encode("-", add_special_tokens=False)
            if any(len(x) != 1 for x in digits) or len(minus) != 1:
                raise ValueError("Numeric decoding requires single-token digits and minus")
            digit_ids = [x[0] for x in digits]
            start = inputs.input_ids.shape[1]
            eos = self.tokenizer.eos_token_id
            def allowed_tokens(batch_id, ids):
                generated = ids[start:].tolist()
                if not generated:
                    return digit_ids + [minus[0]]
                if generated == [minus[0]]:
                    return digit_ids
                return digit_ids + [eos]
            options["prefix_allowed_tokens_fn"] = allowed_tokens
            options["eos_token_id"] = eos
        with torch.inference_mode():
            output = self.model.generate(**inputs, **options)
        n = inputs.input_ids.shape[1]
        tokens = output[0, n:]
        return Completion(self.tokenizer.decode(tokens, skip_special_tokens=True), n, len(tokens))

    async def generate(self, request):
        async with self.lock:
            try:
                return await asyncio.to_thread(self._generate, request)
            except Exception as exc:
                raise ProviderError(f"Local inference failed: {type(exc).__name__}") from exc


class Ollama:
    def __init__(self, model: str, base_url="http://localhost:11434"):
        self.model, self.url = model, base_url.rstrip("/") + "/api/generate"

    async def generate(self, request):
        try:
            async with httpx.AsyncClient(timeout=120) as client:
                response = await client.post(self.url, json={"model": self.model, "prompt": request.prompt,
                    "stream": False, "options": {"num_predict": request.max_tokens, "temperature": request.temperature}})
            check_status(response)
            data = response.json()
            return Completion(data["response"], data.get("prompt_eval_count", 0), data.get("eval_count", 0))
        except httpx.TransportError as exc:
            raise TransientError("Ollama transport failed") from exc
        except (KeyError, ValueError, TypeError) as exc:
            raise ProviderError("Invalid Ollama response") from exc
