from __future__ import annotations

import pytest

from chain_action_search.benchmarks.mbpp import MBPPAdapter, _infer_entry_point


def test_infer_entry_point_simple():
    assert _infer_entry_point("assert sort_list([3,1]) == [1,3]") == "sort_list"


def test_infer_entry_point_fallback():
    ep = _infer_entry_point("x = 1")
    assert ep == "solution"


def test_normalize_public_hidden_split():
    row = {
        "task_id": 2,
        "text": "Write a function to find the minimum element in a list.",
        "test_list": [
            "assert min_element([1, 2, 3]) == 1",
            "assert min_element([5, 2, 8]) == 2",
            "assert min_element([100]) == 100",
        ],
        "code": "def min_element(lst): return min(lst)",
    }
    adapter = MBPPAdapter()
    problem = adapter._normalize(row)

    assert problem.task_id == "2"
    assert problem.benchmark == "mbpp"
    assert len(problem.tests.public) == 1
    assert problem.tests.public[0].is_public is True
    assert len(problem.tests.hidden) == 2
    assert all(not tc.is_public for tc in problem.tests.hidden)
    assert all(tc.kind == "assert" for tc in problem.tests.public + problem.tests.hidden)


def test_normalize_prompt_contains_public_test():
    row = {
        "task_id": 3,
        "text": "Write a function.",
        "test_list": ["assert foo(1) == 2"],
        "code": "def foo(x): return x+1",
    }
    adapter = MBPPAdapter()
    problem = adapter._normalize(row)
    assert "assert foo(1) == 2" in problem.prompt


def test_normalize_sanitized_schema_prompt_and_imports():
    """Sanitized MBPP uses 'prompt' (not 'text') and ships 'test_imports'."""
    row = {
        "task_id": 11,
        "prompt": "Write a function to count set bits in a number.",
        "test_imports": ["import math"],
        "test_list": [
            "assert count_bits(0) == 0",
            "assert count_bits(7) == 3",
        ],
        "code": "def count_bits(n): return bin(n).count('1')",
    }
    adapter = MBPPAdapter()
    problem = adapter._normalize(row)
    assert problem.task_id == "11"
    assert "count set bits" in problem.prompt
    assert problem.tests.setup_code == "import math"
    assert problem.entry_point == "count_bits"
    assert len(problem.tests.public) == 1 and len(problem.tests.hidden) == 1


def test_normalize_missing_prompt_and_text_raises():
    with pytest.raises(KeyError):
        MBPPAdapter()._normalize({"task_id": 9, "test_list": ["assert f(1)==1"], "code": "x"})


def test_normalize_entry_point_inferred():
    row = {
        "task_id": 4,
        "text": "Write a function to add two numbers.",
        "test_list": ["assert add(1, 2) == 3", "assert add(0, 0) == 0"],
        "code": "def add(a, b): return a + b",
    }
    adapter = MBPPAdapter()
    problem = adapter._normalize(row)
    assert problem.entry_point == "add"
