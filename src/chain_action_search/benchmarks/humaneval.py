from __future__ import annotations

import ast
import re
from pathlib import Path
from typing import Iterator, Optional

from chain_action_search.benchmarks.base import BenchmarkAdapter
from chain_action_search.benchmarks.snapshot import load_snapshot, save_snapshot, snapshot_exists
from chain_action_search.types import BenchmarkProblem, TestCase, TestSuite


class HumanEvalAdapter(BenchmarkAdapter):
    """Loads openai_humaneval and normalises into BenchmarkProblem.

    Hidden tests: individual assert statements extracted from check(candidate).
    Public tests: smoke invocations from docstring >>> examples (no output compare).
    """

    name = "humaneval"

    def __init__(self) -> None:
        self._problems: list[BenchmarkProblem] = []
        self._by_id: dict[str, BenchmarkProblem] = {}
        self._revision: Optional[str] = None

    def load(self, snapshot_dir: str, revision: Optional[str] = None) -> None:
        if not snapshot_exists(snapshot_dir):
            rev = save_snapshot(
                "openai/openai_humaneval",
                split="test",
                snapshot_dir=snapshot_dir,
                revision=revision,
            )
            self._revision = rev
        ds, rev = load_snapshot(snapshot_dir)
        self._revision = rev
        self._problems = [self._normalize(row) for row in ds]
        self._by_id = {p.task_id: p for p in self._problems}

    def __len__(self) -> int:
        return len(self._problems)

    def __iter__(self) -> Iterator[BenchmarkProblem]:
        return iter(self._problems)

    def get_by_id(self, task_id: str) -> BenchmarkProblem:
        return self._by_id[task_id]

    def revision(self) -> Optional[str]:
        return self._revision

    def _normalize(self, row: dict) -> BenchmarkProblem:
        task_id: str = row["task_id"]
        prompt: str = row["prompt"]
        entry_point: str = row["entry_point"]
        test_code: str = row["test"]
        canonical: Optional[str] = row.get("canonical_solution")

        hidden = _extract_check_asserts(test_code, entry_point)
        public = _extract_smoke_tests(prompt, entry_point)

        return BenchmarkProblem(
            benchmark="humaneval",
            task_id=task_id,
            prompt=prompt,
            entry_point=entry_point,
            tests=TestSuite(public=public, hidden=hidden, setup_code=""),
            canonical_solution=canonical,
            raw=dict(row),
        )


# ── Hidden test extraction ─────────────────────────────────────────────────────

def _extract_check_asserts(test_code: str, entry_point: str) -> list[TestCase]:
    """Walk the check(candidate) function body and emit one TestCase per assert."""
    try:
        tree = ast.parse(test_code)
    except SyntaxError:
        return [_raw_function_check(test_code, entry_point, 0)]

    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "check":
            cases = []
            for i, stmt in enumerate(ast.walk(node)):
                if isinstance(stmt, ast.Assert):
                    snippet = ast.unparse(stmt)
                    # Replace bare function name with candidate() call pattern
                    snippet = snippet.replace(f"{entry_point}(", f"candidate(")
                    cases.append(
                        TestCase(
                            name=f"hidden_{i}",
                            kind="function_check",
                            driver_snippet=snippet,
                            is_public=False,
                        )
                    )
            if cases:
                return cases

    return [_raw_function_check(test_code, entry_point, 0)]


def _raw_function_check(test_code: str, entry_point: str, idx: int) -> TestCase:
    return TestCase(
        name=f"hidden_{idx}",
        kind="function_check",
        driver_snippet=test_code,
        is_public=False,
    )


# ── Public smoke test extraction ───────────────────────────────────────────────

_DOCSTRING_RE = re.compile(r'"""(.*?)"""', re.DOTALL)
_EXAMPLE_RE = re.compile(r">>>\s*(\w+\s*\(.*?\))", re.DOTALL)


def _extract_smoke_tests(prompt: str, entry_point: str) -> list[TestCase]:
    """Parse >>> foo(args) lines from docstring into smoke TestCases."""
    docstring_match = _DOCSTRING_RE.search(prompt)
    if not docstring_match:
        return []

    docstring = docstring_match.group(1)
    cases = []
    for i, m in enumerate(_EXAMPLE_RE.finditer(docstring)):
        expr = m.group(1).strip()
        if not expr.startswith(entry_point):
            continue
        # The driver_snippet is the call expression — runner will invoke it
        cases.append(
            TestCase(
                name=f"smoke_{i}",
                kind="smoke",
                driver_snippet=expr,
                is_public=True,
            )
        )
    return cases
