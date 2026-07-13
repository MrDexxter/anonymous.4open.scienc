from __future__ import annotations

import json
from typing import Optional

from chain_action_search.config import SandboxConfig
from chain_action_search.runtime.sandbox import SandboxResult, run_python
from chain_action_search.types import TestCase, TestFailure, TestSuite, VerifierResult
from chain_action_search.verifier.driver_template import build_driver

_SENTINEL = "===VERIFIER_RESULTS==="


def verify(
    code: str,
    suite: TestSuite,
    *,
    public_only: bool,
    sandbox_cfg: SandboxConfig,
    entry_point: str = "",
) -> VerifierResult:
    """Run code against test suite. Returns VerifierResult.

    public_only=True  → only suite.public tests run (explorer feedback).
    public_only=False → only suite.hidden tests run (pass@1 measurement).
    """
    test_cases = suite.public if public_only else suite.hidden

    if not test_cases:
        return VerifierResult(
            status="pass",
            passed=0,
            total=0,
            failures=[],
            stdout="",
            stderr="",
            elapsed_s=0.0,
        )

    if not code.strip():
        return _all_fail(test_cases, "EmptyCode", "No code provided", 0.0)

    tc_dicts = [
        {
            "name": tc.name,
            "kind": tc.kind,
            "driver_snippet": tc.driver_snippet,
        }
        for tc in test_cases
    ]

    script = build_driver(
        candidate_code=code,
        setup_code=suite.setup_code,
        test_cases=tc_dicts,
        entry_point=entry_point,
    )

    result = run_python(
        script,
        wall_timeout_s=sandbox_cfg.wall_timeout_s,
        cpu_timeout_s=sandbox_cfg.cpu_timeout_s,
        memory_mb=sandbox_cfg.memory_mb,
        psutil_poll_ms=sandbox_cfg.psutil_poll_ms,
        psutil_include_children=sandbox_cfg.psutil_include_children,
    )

    if result.timed_out or result.killed_oom:
        status = "timeout"
        return VerifierResult(
            status=status,
            passed=0,
            total=len(test_cases),
            failures=[
                TestFailure(
                    test_name=tc.name,
                    input_repr="",
                    expected_repr=None,
                    actual_repr=None,
                    error_type="TimeoutError" if result.timed_out else "MemoryError",
                    error_message="Process killed",
                )
                for tc in test_cases
            ],
            stdout=result.stdout,
            stderr=result.stderr,
            elapsed_s=result.elapsed_s,
        )

    return _parse_driver_output(result, test_cases)


def _parse_driver_output(
    result: SandboxResult,
    test_cases: list[TestCase],
) -> VerifierResult:
    stdout = result.stdout
    sentinel_idx = stdout.find(_SENTINEL)

    if sentinel_idx == -1 or result.returncode != 0:
        # Driver itself crashed before printing results
        return _all_fail(
            test_cases,
            "RuntimeError",
            result.stderr[:400] or "Driver exited non-zero",
            result.elapsed_s,
        )

    json_part = stdout[sentinel_idx + len(_SENTINEL) :].strip()
    try:
        raw_results: list[dict] = json.loads(json_part)
    except json.JSONDecodeError:
        return _all_fail(test_cases, "ParseError", "Could not parse driver output", result.elapsed_s)

    by_name = {r["name"]: r for r in raw_results}
    passed = 0
    failures: list[TestFailure] = []

    for tc in test_cases:
        entry = by_name.get(tc.name)
        if entry is None:
            failures.append(
                TestFailure(
                    test_name=tc.name,
                    input_repr="",
                    expected_repr=None,
                    actual_repr=None,
                    error_type="MissingResult",
                    error_message="Test did not produce output",
                )
            )
            continue
        if entry["status"] == "pass":
            passed += 1
        else:
            failures.append(
                TestFailure(
                    test_name=tc.name,
                    input_repr=tc.driver_snippet[:400],
                    expected_repr=None,
                    actual_repr=None,
                    error_type=entry.get("error_type"),
                    error_message=entry.get("error_message"),
                )
            )

    total = len(test_cases)
    status = "pass" if passed == total else ("fail" if passed > 0 else "fail")
    if passed == total:
        status = "pass"
    elif result.returncode != 0:
        status = "error"
    else:
        status = "fail"

    pre_sentinel = stdout[:sentinel_idx]
    return VerifierResult(
        status=status,
        passed=passed,
        total=total,
        failures=failures,
        stdout=pre_sentinel,
        stderr=result.stderr,
        elapsed_s=result.elapsed_s,
    )


def _all_fail(
    test_cases: list[TestCase],
    error_type: str,
    error_message: str,
    elapsed_s: float,
) -> VerifierResult:
    return VerifierResult(
        status="error",
        passed=0,
        total=len(test_cases),
        failures=[
            TestFailure(
                test_name=tc.name,
                input_repr=tc.driver_snippet[:400],
                expected_repr=None,
                actual_repr=None,
                error_type=error_type,
                error_message=error_message,
            )
            for tc in test_cases
        ],
        stdout="",
        stderr=error_message,
        elapsed_s=elapsed_s,
    )
