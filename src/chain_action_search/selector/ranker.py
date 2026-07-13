from __future__ import annotations

from chain_action_search.config import SelectorConfig
from chain_action_search.types import Candidate


def select_topk(candidates: list[Candidate], cfg: SelectorConfig) -> list[Candidate]:
    """Select top-k candidates for the synthesizer.

    Ranking priority (descending):
    1. Public pass-rate (for HumanEval this is binary: smoke pass or not).
    2. Attempt index (earlier = lower = better tie-break).
    3. parse_ok (True > False) as final tie-breaker.

    Returns: passing candidates + up to best_failing_count best-failing,
             hard-capped at max_candidates total.

    Edge cases:
    - 0 parseable candidates: include the single best even if parse_ok=False.
    - 0 passing: return best_failing_count best-failing.
    """
    if not candidates:
        return []

    def sort_key(c: Candidate) -> tuple:
        return (
            -c.verifier_public.pass_rate,   # higher is better
            c.attempt_index,                 # earlier is better
            0 if c.parse_ok else 1,          # parse_ok wins tie
        )

    sorted_all = sorted(candidates, key=sort_key)

    passing = [c for c in sorted_all if c.verifier_public.passed == c.verifier_public.total and c.verifier_public.total > 0]
    # Smoke tests: total=1, passed=1 is a pass
    # For empty public tests (total=0): treat as neither passing nor failing
    if not passing:
        passing = [c for c in sorted_all if c.verifier_public.total > 0 and c.verifier_public.passed == c.verifier_public.total]

    failing = [c for c in sorted_all if c not in passing]

    selected = list(passing)
    selected += failing[: cfg.best_failing_count]

    # Edge: no parseable candidates → include best anyway
    if not selected:
        selected = [sorted_all[0]]

    # Hard cap
    selected = selected[: cfg.max_candidates]
    return selected
