from __future__ import annotations

import pytest

from chain_action_search.runtime.sandbox import run_python


def test_basic_execution():
    result = run_python(
        "print('hello')",
        wall_timeout_s=5.0, cpu_timeout_s=4.0, memory_mb=256, psutil_poll_ms=100,
    )
    assert result.returncode == 0
    assert "hello" in result.stdout


def test_timeout():
    result = run_python(
        "import time; time.sleep(30)",
        wall_timeout_s=0.5, cpu_timeout_s=10.0, memory_mb=256, psutil_poll_ms=50,
    )
    assert result.timed_out is True


def test_syntax_error_nonzero_returncode():
    result = run_python(
        "def (:",
        wall_timeout_s=5.0, cpu_timeout_s=4.0, memory_mb=256, psutil_poll_ms=100,
    )
    assert result.returncode != 0


def test_memory_enforcement():
    result = run_python(
        "x = [0]*10**9",
        wall_timeout_s=10.0, cpu_timeout_s=8.0, memory_mb=50, psutil_poll_ms=50,
    )
    assert result.killed_oom or result.timed_out or result.returncode != 0


def test_elapsed_recorded():
    result = run_python(
        "pass",
        wall_timeout_s=5.0, cpu_timeout_s=4.0, memory_mb=256, psutil_poll_ms=100,
    )
    assert result.elapsed_s >= 0
