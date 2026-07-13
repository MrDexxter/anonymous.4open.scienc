from __future__ import annotations

import pytest

from chain_action_search.config import PromptsConfig
from chain_action_search.exploration.prompts import (
    build_followup_messages,
    build_initial_messages,
)
from chain_action_search.types import Candidate, TestFailure, TokenUsage, VerifierResult


def _make_candidate(
    attempt_index: int,
    strategy_name: str = "greedy",
    passed: int = 0,
    total: int = 3,
    has_failures: bool = True,
) -> Candidate:
    failures = []
    if has_failures and passed < total:
        failures.append(
            TestFailure(
                test_name="t0", input_repr="foo(1)",
                expected_repr=None, actual_repr=None,
                error_type="AssertionError", error_message="wrong answer",
            )
        )
    vr = VerifierResult(
        status="fail" if passed < total else "pass",
        passed=passed, total=total,
        failures=failures, stdout="", stderr="", elapsed_s=0.1,
    )
    return Candidate(
        attempt_index=attempt_index,
        requested_strategy=strategy_name,
        strategy_name=strategy_name,
        strategy_summary="A simple approach.",
        code="def f(): pass",
        raw_output="",
        prompt="",
        usage=TokenUsage(10, 20, "model"),
        parse_ok=True,
        reprompted=False,
        verifier_public=vr,
        verifier_hidden=vr,
    )


@pytest.fixture
def prompts_cfg():
    return PromptsConfig(
        feedback_max_chars_per_test=200,
        feedback_total_token_cap=500,
        reprompt_on_parse_fail=True,
    )


def test_initial_messages_structure():
    msgs = build_initial_messages("def foo(x): ...", "HumanEval/0", "greedy")
    assert msgs[0]["role"] == "system"
    assert msgs[1]["role"] == "user"
    assert "greedy" in msgs[1]["content"]
    assert "HumanEval/0" in msgs[1]["content"]


def test_followup_includes_feedback(prompts_cfg):
    candidates = [_make_candidate(0, "greedy", passed=1, total=3)]
    msgs = build_followup_messages("solve this", "HumanEval/1", "dynamic programming", candidates, prompts_cfg)
    user_content = msgs[1]["content"]
    assert "dynamic programming" in user_content
    assert "greedy" in user_content
    assert "1/3" in user_content


def test_feedback_token_cap_respected(prompts_cfg):
    """Many candidates: feedback block should stay within token cap."""
    candidates = [_make_candidate(i, f"strat_{i}") for i in range(20)]
    msgs = build_followup_messages("solve", "T/0", "new", candidates, prompts_cfg)
    # Rough check: content under cap * 4 chars (plus prompt overhead)
    assert len(msgs[1]["content"]) < prompts_cfg.feedback_total_token_cap * 4 + 2000
