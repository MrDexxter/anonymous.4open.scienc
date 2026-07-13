from __future__ import annotations

import threading
import time
from typing import Optional

import openai

from chain_action_search.types import TokenUsage


class LLMClient:
    """OpenAI-compatible client pointed at Nscale. Thread-safe with per-client semaphore."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        timeout_s: float = 120.0,
        max_concurrency: int = 8,
    ) -> None:
        self._client = openai.OpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=timeout_s,
        )
        self._semaphore = threading.Semaphore(max_concurrency)

    def complete(
        self,
        model: str,
        messages: list[dict],
        temperature: float,
        max_tokens: int,
        seed: Optional[int] = None,
        stop: Optional[list[str]] = None,
    ) -> tuple[str, TokenUsage]:
        """Send a chat completion request. Returns (content, usage)."""
        kwargs: dict = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if seed is not None:
            kwargs["seed"] = seed
        if stop is not None:
            kwargs["stop"] = stop

        with self._semaphore:
            response = self._retry_complete(**kwargs)

        content = response.choices[0].message.content or ""
        usage = TokenUsage(
            prompt_tokens=response.usage.prompt_tokens,
            completion_tokens=response.usage.completion_tokens,
            model=model,
            seed=seed,
            cached_tokens=_extract_cached_tokens(response.usage),
        )
        return content, usage

    def _retry_complete(self, **kwargs) -> openai.types.chat.ChatCompletion:
        backoff = 1.0
        for attempt in range(6):
            try:
                return self._client.chat.completions.create(**kwargs)
            except openai.RateLimitError:
                if attempt == 5:
                    raise
                time.sleep(backoff)
                backoff = min(backoff * 2, 60.0)


def _extract_cached_tokens(usage: object) -> int:
    """Read cached prompt tokens if the provider reports them (OpenAI-compatible
    `usage.prompt_tokens_details.cached_tokens`). Returns 0 when unsupported."""
    details = getattr(usage, "prompt_tokens_details", None)
    if details is None:
        return 0
    cached = getattr(details, "cached_tokens", None)
    if cached is None and isinstance(details, dict):
        cached = details.get("cached_tokens")
    return int(cached or 0)
