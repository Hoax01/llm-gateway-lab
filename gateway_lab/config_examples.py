"""Configure provider adapters here. Credentials are read from environment variables."""
import os

from .core import Gateway
from .providers import AnthropicHTTP, Ollama, openai, xai


def cloud_example():
    return Gateway({"small": openai(os.environ["OPENAI_MODEL"]),
                    "large": AnthropicHTTP(os.environ["ANTHROPIC_MODEL"])})


def xai_example():
    return Gateway({"small": xai(os.environ["XAI_SMALL_MODEL"]),
                    "large": xai(os.environ["XAI_LARGE_MODEL"])})


def ollama_example():
    return Gateway({"small": Ollama(os.environ["OLLAMA_SMALL_MODEL"]),
                    "large": Ollama(os.environ["OLLAMA_LARGE_MODEL"])})
