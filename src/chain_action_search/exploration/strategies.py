from __future__ import annotations


def required_strategy_for_attempt(
    attempt_index: int,
    past_strategies: list[str],
    strategy_list: list[str],
) -> str:
    """Return the strategy name to request for the given attempt.

    Rotates through strategy_list for attempts 0..N-2.
    The final attempt (index == max_attempts - 1) requests invention.
    """
    n = len(strategy_list)
    if n == 0:
        return "any approach"

    # Last attempt in a cycle (attempt_index >= n) → invent new
    if attempt_index >= n:
        if past_strategies:
            tried = ", ".join(f'"{s}"' for s in past_strategies)
            return f"invent a new approach different from: {tried}"
        return "invent a new approach"

    return strategy_list[attempt_index % n]
