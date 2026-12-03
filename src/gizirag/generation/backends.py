"""Chat model backends shared by generation and the LLM judge.

``Completion`` is the provider-neutral result every backend returns. This module holds
the client for the OpenAI API and for any OpenAI-compatible server (vLLM, Ollama); the
native Anthropic client lives in ``anthropic_backend``. ``make_backend`` picks one from
the configuration, so switching models or providers is a configuration change only.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Protocol, TypeVar

from tqdm.auto import tqdm

from ..config import EndpointConfig

T = TypeVar("T")
R = TypeVar("R")


@dataclass(frozen=True)
class Completion:
    text: str
    model: str
    finish_reason: str | None  # provider stop reason, e.g. "end_turn", "max_tokens", "stop"
    prompt_tokens: int | None
    completion_tokens: int | None  # includes thinking / reasoning tokens where billed
    latency_s: float | None  # None for Message Batches results


class ChatBackend(Protocol):
    model: str

    async def complete(self, prompt: str) -> Completion: ...


class OpenAICompatibleBackend:
    def __init__(
        self,
        model: str,
        base_url: str | None,
        api_key: str | None = "EMPTY",
        temperature: float | None = None,
        max_tokens: int = 768,
        seed: int | None = None,
        reasoning_effort: str | None = None,
        official_api: bool = False,
        timeout_s: float = 300.0,
        max_retries: int = 5,
    ) -> None:
        from openai import AsyncOpenAI

        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.seed = seed
        self.reasoning_effort = reasoning_effort
        self.official_api = official_api
        self.client = AsyncOpenAI(
            base_url=base_url, api_key=api_key, timeout=timeout_s, max_retries=max_retries
        )

    def request_params(self, prompt: str) -> dict:
        # A single user message: some chat templates (e.g. Gemma 2) reject a system role.
        params: dict = {"model": self.model, "messages": [{"role": "user", "content": prompt}]}
        # The OpenAI API counts reasoning tokens against max_completion_tokens; most
        # OpenAI-compatible servers still expect max_tokens.
        params["max_completion_tokens" if self.official_api else "max_tokens"] = self.max_tokens
        if self.temperature is not None:
            params["temperature"] = self.temperature
        if self.seed is not None:
            params["seed"] = self.seed
        if self.reasoning_effort is not None:
            params["reasoning_effort"] = self.reasoning_effort
        return params

    async def complete(self, prompt: str) -> Completion:
        start = time.perf_counter()
        response = await self.client.chat.completions.create(**self.request_params(prompt))
        latency = time.perf_counter() - start
        choice = response.choices[0]
        usage = response.usage
        return Completion(
            text=(choice.message.content or "").strip(),
            model=response.model,
            finish_reason=choice.finish_reason,
            prompt_tokens=getattr(usage, "prompt_tokens", None),
            completion_tokens=getattr(usage, "completion_tokens", None),
            latency_s=latency,
        )


_FAMILIES = (
    ("claude", "anthropic-claude"),
    ("gpt-", "openai-gpt"),
    ("qwen", "qwen"),
    ("gemma", "google-gemma"),
    ("sea-lion", "google-gemma"),  # Gemma-SEA-LION and Sahabat-AI are Gemma fine-tunes
    ("sahabatai", "google-gemma"),
    ("gemini", "google-gemini"),
    ("llama", "meta-llama"),
    ("mistral", "mistral"),
)


def model_family(model: str) -> str:
    """Model family used to keep the judge independent of the generator (Bab 4).

    The organisation prefix ("Qwen/", "aisingapore/") is ignored; OpenAI o-series ids
    (o1, o3, ...) belong to the GPT family.
    """
    name = model.lower().rsplit("/", 1)[-1]
    if len(name) > 1 and name[0] == "o" and name[1].isdigit():
        return "openai-gpt"
    for marker, family in _FAMILIES:
        if marker in name:
            return family
    return name


def make_backend(endpoint: EndpointConfig) -> ChatBackend:
    """Build the client that ``endpoint.provider`` names."""
    if endpoint.provider == "anthropic":
        from .anthropic_backend import AnthropicBackend

        return AnthropicBackend(
            endpoint.model, endpoint.max_tokens, endpoint.effort, api_key=endpoint.api_key()
        )
    if endpoint.provider == "openai" and endpoint.api_key() is None:
        raise RuntimeError(f"Set the environment variable {endpoint.api_key_env}")
    return OpenAICompatibleBackend(
        endpoint.model,
        endpoint.base_url,
        endpoint.api_key(),
        endpoint.temperature,
        endpoint.max_tokens,
        endpoint.seed,
        endpoint.reasoning_effort,
        official_api=endpoint.provider == "openai",
    )


async def run_concurrently(
    items: Sequence[T],
    worker: Callable[[T], Awaitable[R]],
    concurrency: int,
    description: str = "",
) -> list[R | BaseException]:
    """Run ``worker`` over ``items`` with at most ``concurrency`` requests in flight.

    A vLLM server batches concurrent requests on the GPU, so this is also the fastest way
    to use a local model. Exceptions are returned instead of raised so one failed request
    does not stop the run; failed items are simply retried on the next invocation.
    """
    semaphore = asyncio.Semaphore(concurrency)
    progress = tqdm(total=len(items), desc=description)

    async def guarded(item: T) -> R | BaseException:
        async with semaphore:
            try:
                return await worker(item)
            except Exception as exc:  # noqa: BLE001 - recorded and reported by the caller
                return exc
            finally:
                progress.update(1)

    try:
        return await asyncio.gather(*(guarded(item) for item in items))
    finally:
        progress.close()
