from __future__ import annotations

from chain_action_search.selector.synthesizer import synthesize
from chain_action_search.types import (
    BenchmarkProblem,
    Candidate,
    TestSuite,
    TokenUsage,
    VerifierResult,
)


def make_problem() -> BenchmarkProblem:
    return BenchmarkProblem(
        benchmark="humaneval", task_id="t/0", prompt="Write a solution.",
        entry_point="solution", tests=TestSuite(public=[], hidden=[]),
        canonical_solution=None, raw={},
    )


def passing_verifier_result(total: int = 1) -> VerifierResult:
    return VerifierResult(status="pass", passed=total, total=total,
                          failures=[], stdout="", stderr="", elapsed_s=0.1)


def failing_verifier_result() -> VerifierResult:
    return VerifierResult(status="fail", passed=0, total=1,
                          failures=[], stdout="", stderr="", elapsed_s=0.1)


class StubClient:
    """Returns a canned completion; records the max_tokens it was called with."""

    def __init__(self, content: str):
        self.content = content
        self.last_max_tokens: int | None = None

    def complete(self, model, messages, temperature, max_tokens, seed=None, stop=None):
        self.last_max_tokens = max_tokens
        return self.content, TokenUsage(prompt_tokens=120, completion_tokens=4, model=model)


def _cand(i: int, code: str, pub_pass: bool = True) -> Candidate:
    return Candidate(
        attempt_index=i,
        requested_strategy="s",
        strategy_name="s",
        strategy_summary="x",
        code=code,
        raw_output="",
        prompt="",
        usage=TokenUsage(0, 0, "m"),
        parse_ok=True,
        reprompted=False,
        verifier_public=passing_verifier_result() if pub_pass else failing_verifier_result(),
        verifier_hidden=passing_verifier_result(),
    )


def _candidates():
    return [
        _cand(0, "def solution(): return 1", pub_pass=False),
        _cand(1, "def solution(): return 42", pub_pass=True),
    ]


def test_keep_returns_named_candidate_verbatim_and_caps_tokens():
    client = StubClient("KEEP 2")
    res = synthesize(
        make_problem(), _candidates(),
        client=client, model="m", temperature=0.2, max_tokens=4096,
        mode="keep_or_fix", fix_max_tokens=1536,
    )
    assert res.code == "def solution(): return 42"
    assert res.chose_verbatim is True and res.failed is False
    assert client.last_max_tokens == 1536  # output cap applied, not the 4096 default


def test_fix_returns_rewritten_code():
    client = StubClient("### STRATEGY_NAME\nfix\n### STRATEGY_SUMMARY\ny\n### CODE\n```python\ndef solution(): return 99\n```")
    res = synthesize(
        make_problem(), _candidates(),
        client=client, model="m", temperature=0.2, max_tokens=4096,
        mode="keep_or_fix", fix_max_tokens=1536,
    )
    assert res.code == "def solution(): return 99"
    assert res.failed is False


def test_out_of_range_keep_falls_back_to_best_and_flags_failed():
    client = StubClient("KEEP 9")
    res = synthesize(
        make_problem(), _candidates(),
        client=client, model="m", temperature=0.2, max_tokens=4096,
        mode="keep_or_fix",
    )
    assert res.code == "def solution(): return 42"  # best public-passing candidate
    assert res.failed is True


def test_garbage_falls_back_to_best_candidate():
    client = StubClient("I am not sure, here are some thoughts...")
    res = synthesize(
        make_problem(), _candidates(),
        client=client, model="m", temperature=0.2, max_tokens=4096,
        mode="keep_or_fix",
    )
    assert res.code == "def solution(): return 42"
    assert res.failed is True


def test_default_mode_unchanged():
    """mode='synthesize' (default) ignores keep-or-fix and parses normally."""
    client = StubClient("### STRATEGY_NAME\na\n### STRATEGY_SUMMARY\nb\n### CODE\n```python\ndef solution(): return 7\n```")
    res = synthesize(
        make_problem(), _candidates(),
        client=client, model="m", temperature=0.2, max_tokens=4096,
    )
    assert res.code == "def solution(): return 7"
    assert client.last_max_tokens == 4096  # full budget in default mode
