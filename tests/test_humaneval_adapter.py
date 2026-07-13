from __future__ import annotations

import pytest

from chain_action_search.benchmarks.humaneval import (
    HumanEvalAdapter,
    _extract_check_asserts,
    _extract_smoke_tests,
)


EXAMPLE_TEST_CODE = """\
def check(candidate):
    assert candidate([1, 3, 2, 4, 5]) == [1, 2, 3, 4, 5]
    assert candidate([]) == []
    assert candidate([5]) == [5]
"""

EXAMPLE_PROMPT = '''\
def sort_list(lst: list) -> list:
    """Sort the list in ascending order.

    >>> sort_list([3, 1, 2])
    [1, 2, 3]
    >>> sort_list([])
    []
    """
'''


def test_extract_check_asserts():
    cases = _extract_check_asserts(EXAMPLE_TEST_CODE, "sort_list")
    assert len(cases) >= 2
    for c in cases:
        assert c.is_public is False
        assert c.kind == "function_check"
    # assert → candidate( replacement
    assert any("candidate(" in c.driver_snippet for c in cases)


def test_extract_smoke_tests():
    cases = _extract_smoke_tests(EXAMPLE_PROMPT, "sort_list")
    assert len(cases) == 2
    for c in cases:
        assert c.is_public is True
        assert c.kind == "smoke"
        assert "sort_list(" in c.driver_snippet


def test_extract_smoke_no_docstring():
    prompt = "def foo(x): pass\n"
    cases = _extract_smoke_tests(prompt, "foo")
    assert cases == []


def test_normalize_produces_both_suites(tmp_path):
    """Integration: normalized problem has public smoke + hidden function_check."""
    row = {
        "task_id": "HumanEval/0",
        "prompt": EXAMPLE_PROMPT,
        "entry_point": "sort_list",
        "test": EXAMPLE_TEST_CODE,
        "canonical_solution": "    return sorted(lst)",
    }
    adapter = HumanEvalAdapter()
    problem = adapter._normalize(row)

    assert problem.benchmark == "humaneval"
    assert problem.entry_point == "sort_list"
    assert len(problem.tests.public) > 0
    assert all(tc.is_public for tc in problem.tests.public)
    assert len(problem.tests.hidden) > 0
    assert all(not tc.is_public for tc in problem.tests.hidden)
    assert all(tc.kind == "smoke" for tc in problem.tests.public)
    assert all(tc.kind == "function_check" for tc in problem.tests.hidden)
