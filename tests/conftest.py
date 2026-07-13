from __future__ import annotations

import pytest

from chain_action_search.config import SandboxConfig, SelectorConfig
from chain_action_search.types import (
    BenchmarkProblem,
    TestCase,
    TestSuite,
    TokenUsage,
    VerifierResult,
)


@pytest.fixture
def sandbox_cfg():
    return SandboxConfig(
        wall_timeout_s=5.0,
        cpu_timeout_s=4.0,
        memory_mb=256,
        psutil_poll_ms=100,
    )


@pytest.fixture
def selector_cfg():
    return SelectorConfig(
        model="test-model",
        temperature=0.2,
        max_tokens=1024,
        max_candidates=8,
        best_failing_count=2,
        mode="synthesize",
    )


def make_problem(
    task_id: str = "test/0",
    benchmark: str = "humaneval",
    entry_point: str = "solution",
    public_tests: list[TestCase] | None = None,
    hidden_tests: list[TestCase] | None = None,
    prompt: str = "Write a solution.",
    canonical: str | None = "def solution(): return 42",
) -> BenchmarkProblem:
    return BenchmarkProblem(
        benchmark=benchmark,
        task_id=task_id,
        prompt=prompt,
        entry_point=entry_point,
        tests=TestSuite(
            public=public_tests or [],
            hidden=hidden_tests or [],
        ),
        canonical_solution=canonical,
        raw={},
    )


def passing_verifier_result(total: int = 1) -> VerifierResult:
    return VerifierResult(
        status="pass", passed=total, total=total,
        failures=[], stdout="", stderr="", elapsed_s=0.1,
    )


def failing_verifier_result(passed: int = 0, total: int = 1) -> VerifierResult:
    from chain_action_search.types import TestFailure
    return VerifierResult(
        status="fail", passed=passed, total=total,
        failures=[
            TestFailure(
                test_name="t0", input_repr="f(1)",
                expected_repr=None, actual_repr=None,
                error_type="AssertionError", error_message="wrong",
            )
        ],
        stdout="", stderr="", elapsed_s=0.1,
    )
