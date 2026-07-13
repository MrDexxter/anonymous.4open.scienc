from __future__ import annotations

import pytest

from chain_action_search.config import SelectorConfig
from chain_action_search.selector.ranker import select_topk
from chain_action_search.types import Candidate, TestFailure, TokenUsage, VerifierResult


def _cfg(max_candidates: int = 8, best_failing_count: int = 2) -> SelectorConfig:
    return SelectorConfig(
        model="m", temperature=0.2, max_tokens=512,
        max_candidates=max_candidates,
        best_failing_count=best_failing_count,
        mode="synthesize",
    )


def _usage() -> TokenUsage:
    return TokenUsage(prompt_tokens=10, completion_tokens=20, model="m")


def _vr(passed: int, total: int) -> VerifierResult:
    return VerifierResult(
        status="pass" if passed == total else "fail",
        passed=passed, total=total,
        failures=[], stdout="", stderr="", elapsed_s=0.1,
    )


def _candidate(attempt: int, passed: int, total: int, parse_ok: bool = True) -> Candidate:
    return Candidate(
        attempt_index=attempt,
        requested_strategy="s", strategy_name="s", strategy_summary="",
        code="def f(): pass",
        raw_output="", prompt="",
        usage=_usage(),
        parse_ok=parse_ok,
        reprompted=False,
        verifier_public=_vr(passed, total),
        verifier_hidden=_vr(0, 1),
    )


def test_all_passing():
    candidates = [_candidate(i, 3, 3) for i in range(5)]
    result = select_topk(candidates, _cfg(max_candidates=3))
    assert len(result) == 3


def test_zero_passing_returns_best_failing():
    candidates = [
        _candidate(0, 0, 3),
        _candidate(1, 1, 3),
        _candidate(2, 2, 3),
    ]
    result = select_topk(candidates, _cfg(best_failing_count=2))
    # Should pick the two best-failing (attempt 2 and 1)
    rates = [c.verifier_public.pass_rate for c in result]
    assert rates[0] >= rates[-1]


def test_empty_candidates():
    assert select_topk([], _cfg()) == []


def test_parse_ok_tiebreaker():
    c_ok = _candidate(0, 1, 2, parse_ok=True)
    c_bad = _candidate(0, 1, 2, parse_ok=False)
    result = select_topk([c_bad, c_ok], _cfg(max_candidates=1))
    assert result[0].parse_ok is True


def test_max_candidates_cap():
    candidates = [_candidate(i, i, 10) for i in range(20)]
    result = select_topk(candidates, _cfg(max_candidates=5))
    assert len(result) <= 5


def test_no_parseable_returns_single():
    candidates = [_candidate(i, 0, 1, parse_ok=False) for i in range(3)]
    result = select_topk(candidates, _cfg(max_candidates=2))
    assert len(result) >= 1


def test_passing_plus_failing():
    passing = [_candidate(i, 3, 3) for i in range(3)]
    failing = [_candidate(i + 3, 0, 3) for i in range(5)]
    result = select_topk(passing + failing, _cfg(best_failing_count=2, max_candidates=8))
    # All passing + 2 failing
    assert len(result) == 5
    pass_results = [c for c in result if c.verifier_public.pass_rate == 1.0]
    assert len(pass_results) == 3
