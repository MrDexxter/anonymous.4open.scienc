from __future__ import annotations

import ast
import re
from pathlib import Path
from typing import Iterator, Optional

from chain_action_search.benchmarks.base import BenchmarkAdapter
from chain_action_search.benchmarks.snapshot import load_snapshot, save_snapshot, snapshot_exists
from chain_action_search.types import BenchmarkProblem, TestCase, TestSuite


class MBPPAdapter(BenchmarkAdapter):
    """Loads google-research-datasets/mbpp (sanitized) and normalises into BenchmarkProblem.

    test_list[0] is public (shown to explorer loop as feedback).
    test_list[1:] are hidden (used only for pass@1 measurement).
    """

    name = "mbpp"

    def __init__(self) -> None:
        self._problems: list[BenchmarkProblem] = []
        self._by_id: dict[str, BenchmarkProblem] = {}
        self._revision: Optional[str] = None

    def load(self, snapshot_dir: str, revision: Optional[str] = None) -> None:
        if not snapshot_exists(snapshot_dir):
            rev = save_snapshot(
                "google-research-datasets/mbpp",
                split="test",
                snapshot_dir=snapshot_dir,
                config_name="sanitized",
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
        task_id = str(row["task_id"])
        # Sanitized MBPP names the NL description "prompt"; full MBPP names it "text".
        # Accept either (format normalization only, not value inference).
        text = row.get("prompt") if row.get("prompt") is not None else row.get("text")
        if text is None:
            raise KeyError(
                f"MBPP row {task_id} has neither 'prompt' nor 'text'; columns={list(row)}"
            )
        test_list: list[str] = list(row["test_list"])
        canonical: Optional[str] = row.get("code")
        # Imports the test asserts (and often the solution) depend on must run first.
        setup_code = "\n".join(row.get("test_imports", []) or [])

        public_tests = []
        hidden_tests = []

        for i, assert_str in enumerate(test_list):
            tc = TestCase(
                name=f"assert_{i}",
                kind="assert",
                driver_snippet=assert_str.strip(),
                is_public=(i == 0),
            )
            if i == 0:
                public_tests.append(tc)
            else:
                hidden_tests.append(tc)

        entry_point = _infer_entry_point(test_list[0]) if test_list else ""
        prompt = f"{text}\n\nYour code must satisfy:\n{test_list[0]}\n" if test_list else text

        return BenchmarkProblem(
            benchmark="mbpp",
            task_id=task_id,
            prompt=prompt,
            entry_point=entry_point,
            tests=TestSuite(public=public_tests, hidden=hidden_tests, setup_code=setup_code),
            canonical_solution=canonical,
            raw=dict(row),
        )


# ── Entry point inference ──────────────────────────────────────────────────────

_CALL_RE = re.compile(r"\b([a-zA-Z_]\w*)\s*\(")


def _infer_entry_point(assert_str: str) -> str:
    """Extract the first function name called in an assert statement."""
    try:
        tree = ast.parse(assert_str.strip())
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name):
                    return node.func.id
                if isinstance(node.func, ast.Attribute):
                    return node.func.attr
    except SyntaxError:
        pass
    m = _CALL_RE.search(assert_str)
    return m.group(1) if m else "solution"
