from __future__ import annotations

from typing import Optional

from chain_action_search.types import TokenUsage


_FAKE_STRATEGY_BLOCK = """\
### STRATEGY_NAME
greedy
### STRATEGY_SUMMARY
Direct greedy implementation.
### CODE
```python
{code}
```"""

_FALLBACK_CODE = "    pass  # FakeLLMClient placeholder"


class FakeLLMClient:
    """Drop-in replacement for LLMClient used in --dry-run mode.

    Returns well-formed fenced-section output wrapping the canonical solution
    when available, so the full parse → verify pipeline exercises every path
    without spending tokens.
    """

    def __init__(self, canonical_solutions: dict[str, str] | None = None) -> None:
        self._canonical: dict[str, str] = canonical_solutions or {}
        self._call_count = 0

    def register(self, task_id: str, code: str) -> None:
        self._canonical[task_id] = code

    def complete(
        self,
        model: str,
        messages: list[dict],
        temperature: float,
        max_tokens: int,
        seed: Optional[int] = None,
        stop: Optional[list[str]] = None,
    ) -> tuple[str, TokenUsage]:
        self._call_count += 1
        code = self._pick_code(messages)
        content = _FAKE_STRATEGY_BLOCK.format(code=code)
        usage = TokenUsage(
            prompt_tokens=len(content) // 4,
            completion_tokens=len(code) // 4,
            model=model,
            seed=seed,
        )
        return content, usage

    def _pick_code(self, messages: list[dict]) -> str:
        # Try to extract task_id hint from system message
        for msg in messages:
            if msg.get("role") == "system":
                content = msg.get("content", "")
                for task_id, code in self._canonical.items():
                    if task_id in content:
                        return code
        # Return first canonical solution or placeholder
        if self._canonical:
            return next(iter(self._canonical.values()))
        return _FALLBACK_CODE
