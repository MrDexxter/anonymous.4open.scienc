from __future__ import annotations

import math
from typing import Optional

from chain_action_search.storage.jsonl_writer import read_jsonl


def compute_summary(jsonl_path: str) -> dict:
    """Compute pass@1, costs, and early-stop curve for one run."""
    records = read_jsonl(jsonl_path)
    if not records:
        return {}

    total = len(records)
    passed = sum(1 for r in records if r.get("final_verifier_hidden", {}).get("status") == "pass")
    pass_at_1 = passed / total if total else 0.0

    costs = [r.get("total_cost_usd") for r in records]
    total_cost = sum(c for c in costs if c is not None) if all(c is not None for c in costs) else None

    prompt_toks = sum(r.get("total_prompt_tokens", 0) for r in records)
    completion_toks = sum(r.get("total_completion_tokens", 0) for r in records)

    first_hidden = [r.get("first_hidden_pass_index") for r in records]
    early_stop = _early_stop_curve(first_hidden)

    return {
        "total_problems": total,
        "passed": passed,
        "pass_at_1": pass_at_1,
        "total_cost_usd": total_cost,
        "total_prompt_tokens": prompt_toks,
        "total_completion_tokens": completion_toks,
        "early_stop_curve": early_stop,
    }


def _early_stop_curve(first_hidden_pass_indices: list[Optional[int]]) -> dict[int, float]:
    """For each max_k, what fraction of problems had a hidden pass by attempt k?"""
    max_attempts = 8
    curve = {}
    total = len(first_hidden_pass_indices)
    if not total:
        return curve

    for k in range(1, max_attempts + 1):
        passed_by_k = sum(
            1 for idx in first_hidden_pass_indices
            if idx is not None and idx < k
        )
        curve[k] = passed_by_k / total
    return curve


def aggregate_seeds(summaries: list[dict]) -> dict:
    """Aggregate per-seed summaries into mean ± SE."""
    if not summaries:
        return {}

    n = len(summaries)
    pass_at_1s = [s["pass_at_1"] for s in summaries]
    costs = [s.get("total_cost_usd") for s in summaries]

    mean_pass = sum(pass_at_1s) / n
    se_pass = _se(pass_at_1s)

    mean_cost = None
    se_cost = None
    if all(c is not None for c in costs):
        mean_cost = sum(costs) / n
        se_cost = _se(costs)

    return {
        "n_seeds": n,
        "mean_pass_at_1": mean_pass,
        "se_pass_at_1": se_pass,
        "mean_cost_usd": mean_cost,
        "se_cost_usd": se_cost,
        "per_seed": summaries,
    }


def _se(values: list[float]) -> float:
    n = len(values)
    if n < 2:
        return 0.0
    mean = sum(values) / n
    variance = sum((x - mean) ** 2 for x in values) / (n - 1)
    return math.sqrt(variance / n)
