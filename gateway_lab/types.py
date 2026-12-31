from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class Request:
    prompt: str
    max_tokens: int = 64
    temperature: float = 0.0


@dataclass(frozen=True)
class Completion:
    text: str
    input_tokens: int
    output_tokens: int


class Provider(Protocol):
    async def generate(self, request: Request) -> Completion: ...


class ProviderError(Exception):
    """A provider failed or returned an invalid response."""


class TransientError(ProviderError):
    """A potentially recoverable transport or service error."""
