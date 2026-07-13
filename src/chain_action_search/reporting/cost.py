from __future__ import annotations

from typing import Optional

from chain_action_search.config import ModelPricing, compute_cost
from chain_action_search.storage.jsonl_writer import read_jsonl


def recompute_cost_from_jsonl(
    jsonl_path: str,
    pricing: dict[str, ModelPricing],
    strict: bool = True,
) -> Optional[float]:
    """Re-read JSONL and recompute total cost from raw token counts + pricing.

    Returns None if any model is unpriced (never returns wrong total).
    """
    records = read_jsonl(jsonl_path)
    total = 0.0
    for rec in records:
        cost = _record_cost(rec, pricing, strict)
        if cost is None:
            return None
        total += cost
    return total


def _record_cost(rec: dict, pricing: dict[str, ModelPricing], strict: bool) -> Optional[float]:
    attempts = rec.get("attempts", [])
    total: float = 0.0

    for attempt in attempts:
        usage = attempt.get("usage", {})
        model = usage.get("model", "")
        prompt_tok = usage.get("prompt_tokens", 0)
        completion_tok = usage.get("completion_tokens", 0)
        c = compute_cost(prompt_tok, completion_tok, model, pricing, strict)
        if c is None:
            return None
        total += c

    sel_usage = rec.get("selector_usage")
    if sel_usage:
        model = sel_usage.get("model", "")
        c = compute_cost(
            sel_usage.get("prompt_tokens", 0),
            sel_usage.get("completion_tokens", 0),
            model,
            pricing,
            strict,
        )
        if c is None:
            return None
        total += c

    return total
