from __future__ import annotations

import pytest

from chain_action_search.config import SandboxConfig
from chain_action_search.types import TestCase, TestSuite
from chain_action_search.verifier.runner import verify


@pytest.fixture
def cfg():
    return SandboxConfig(wall_timeout_s=5.0, cpu_timeout_s=4.0, memory_mb=256, psutil_poll_ms=100)


def _suite(public: list[TestCase], hidden: list[TestCase]) -> TestSuite:
    return TestSuite(public=public, hidden=hidden)


def _assert_tc(name: str, snippet: str, is_public: bool) -> TestCase:
    return TestCase(name=name, kind="assert", driver_snippet=snippet, is_public=is_public)


def _smoke_tc(name: str, snippet: str) -> TestCase:
    return TestCase(name=name, kind="smoke", driver_snippet=snippet, is_public=True)


def _fc_tc(name: str, snippet: str) -> TestCase:
    return TestCase(name=name, kind="function_check", driver_snippet=snippet, is_public=False)


# ── assert kind ────────────────────────────────────────────────────────────────

def test_assert_pass(cfg):
    code = "def add(a, b):\n    return a + b"
    suite = _suite(
        public=[_assert_tc("t0", "assert add(1, 2) == 3", True)],
        hidden=[],
    )
    vr = verify(code, suite, public_only=True, sandbox_cfg=cfg, entry_point="add")
    assert vr.status == "pass"
    assert vr.passed == 1


def test_assert_fail(cfg):
    code = "def add(a, b):\n    return a - b"
    suite = _suite(
        public=[_assert_tc("t0", "assert add(1, 2) == 3", True)],
        hidden=[],
    )
    vr = verify(code, suite, public_only=True, sandbox_cfg=cfg, entry_point="add")
    assert vr.passed == 0
    assert len(vr.failures) == 1


# ── smoke kind ─────────────────────────────────────────────────────────────────

def test_smoke_pass_even_wrong_output(cfg):
    """Smoke tests only check for exceptions, not output correctness."""
    code = "def foo(x):\n    return x * 999"
    suite = _suite(
        public=[_smoke_tc("s0", "foo(42)")],
        hidden=[],
    )
    vr = verify(code, suite, public_only=True, sandbox_cfg=cfg, entry_point="foo")
    assert vr.status == "pass"


def test_smoke_fail_on_exception(cfg):
    code = "def foo(x):\n    raise ValueError('boom')"
    suite = _suite(
        public=[_smoke_tc("s0", "foo(1)")],
        hidden=[],
    )
    vr = verify(code, suite, public_only=True, sandbox_cfg=cfg, entry_point="foo")
    assert vr.passed == 0
    assert vr.failures[0].error_type == "ValueError"


# ── function_check kind ────────────────────────────────────────────────────────

def test_function_check_pass(cfg):
    code = "def sort_list(lst):\n    return sorted(lst)"
    snippet = "assert candidate([3, 1, 2]) == [1, 2, 3]"
    suite = _suite(public=[], hidden=[_fc_tc("h0", snippet)])
    vr = verify(code, suite, public_only=False, sandbox_cfg=cfg, entry_point="sort_list")
    assert vr.status == "pass"


def test_function_check_fail(cfg):
    code = "def sort_list(lst):\n    return lst"
    snippet = "assert candidate([3, 1, 2]) == [1, 2, 3]"
    suite = _suite(public=[], hidden=[_fc_tc("h0", snippet)])
    vr = verify(code, suite, public_only=False, sandbox_cfg=cfg, entry_point="sort_list")
    assert vr.passed == 0


# ── edge cases ─────────────────────────────────────────────────────────────────

def test_empty_code_auto_fails(cfg):
    suite = _suite(public=[_assert_tc("t0", "assert True", True)], hidden=[])
    vr = verify("", suite, public_only=True, sandbox_cfg=cfg)
    assert vr.passed == 0


def test_timeout(cfg):
    code = "import time\ntime.sleep(100)\ndef foo(): pass"
    suite = _suite(public=[_smoke_tc("s0", "foo()")], hidden=[])
    cfg2 = SandboxConfig(wall_timeout_s=1.0, cpu_timeout_s=1.0, memory_mb=256, psutil_poll_ms=100)
    vr = verify(code, suite, public_only=True, sandbox_cfg=cfg2, entry_point="foo")
    assert vr.status == "timeout"


def test_memory_kill(cfg):
    code = "x = [0] * 10**9\ndef foo(): pass"
    suite = _suite(public=[_smoke_tc("s0", "foo()")], hidden=[])
    cfg2 = SandboxConfig(wall_timeout_s=5.0, cpu_timeout_s=4.0, memory_mb=50, psutil_poll_ms=50)
    vr = verify(code, suite, public_only=True, sandbox_cfg=cfg2, entry_point="foo")
    assert vr.status in ("timeout", "error")


def test_public_only_does_not_run_hidden(cfg):
    """Running public_only=True must not touch hidden tests."""
    code = "def f(): return 1"
    suite = _suite(
        public=[_assert_tc("p0", "assert f() == 1", True)],
        hidden=[_assert_tc("h0", "assert False", False)],
    )
    vr = verify(code, suite, public_only=True, sandbox_cfg=cfg, entry_point="f")
    assert vr.total == 1
    assert vr.passed == 1
