from __future__ import annotations

import pytest

from chain_action_search.config import (
    BaselineModelConfig,
    BenchmarkCfg,
    BenchmarksConfig,
    Config,
    ExplorerConfig,
    PromptsConfig,
    RunConfig,
    SandboxConfig,
    SelectorConfig,
    SLMOnlySynthesizerConfig,
)
from chain_action_search.llm.fake_client import FakeLLMClient
from chain_action_search.pipelines.baseline import BaselinePipeline
from chain_action_search.pipelines.pipeline import BigModelLoopPipeline, MainPipeline, SLMOnlyPipeline
from chain_action_search.types import BenchmarkProblem, TestCase, TestSuite


def _make_cfg() -> Config:
    return Config(
        pipeline="pipeline",
        run=RunConfig(output_dir="/tmp/cas_test", sqlite_path="/tmp/cas_test/index.sqlite"),
        llm=Config.model_fields["llm"].default,
        explorer=ExplorerConfig(model="fake-slm", temperature=0.8, max_tokens=512, max_attempts=3),
        selector=SelectorConfig(model="fake-big", temperature=0.2, max_tokens=512,
                                max_candidates=4, best_failing_count=2, mode="synthesize"),
        slm_only_synthesizer=SLMOnlySynthesizerConfig(model="fake-slm", temperature=0.2, max_tokens=512),
        baseline=BaselineModelConfig(model="fake-big", temperature=0.2, max_tokens=512),
        strategies=["greedy", "dp", "recursion"],
        prompts=PromptsConfig(),
        sandbox=SandboxConfig(wall_timeout_s=5.0, cpu_timeout_s=4.0, memory_mb=256, psutil_poll_ms=100),
        benchmarks=BenchmarksConfig(
            humaneval=BenchmarkCfg(dataset="openai_humaneval", snapshot_dir="/tmp/he"),
            mbpp=BenchmarkCfg(dataset="mbpp", snapshot_dir="/tmp/mbpp"),
        ),
        api_key="fake",
        base_url="http://fake",
        pricing={},
        pricing_strict=False,
    )


def _make_problem(task_id: str = "HumanEval/0") -> BenchmarkProblem:
    code = "def add(a, b):\n    return a + b"
    return BenchmarkProblem(
        benchmark="humaneval",
        task_id=task_id,
        prompt="def add(a, b):\n    \"\"\"Add two numbers.\n\n    >>> add(1, 2)\n    3\n    \"\"\"\n",
        entry_point="add",
        tests=TestSuite(
            public=[TestCase(name="smoke_0", kind="smoke", driver_snippet="add(1, 2)", is_public=True)],
            hidden=[TestCase(name="h0", kind="assert", driver_snippet="assert add(1, 2) == 3", is_public=False)],
        ),
        canonical_solution=code,
        raw={},
    )


@pytest.fixture
def cfg():
    return _make_cfg()


@pytest.fixture
def problem():
    return _make_problem()


@pytest.fixture
def fake_client(problem):
    client = FakeLLMClient({problem.task_id: problem.canonical_solution})
    return client


# ── baseline ───────────────────────────────────────────────────────────────────

def test_baseline_produces_record(cfg, problem, fake_client):
    pipeline = BaselinePipeline(run_id="test-run", client=fake_client, cfg=cfg, seed_base=1337)
    record = pipeline.run(problem, problem_index=0)

    assert record.run_id == "test-run"
    assert record.pipeline == "baseline"
    assert record.task_id == problem.task_id
    assert len(record.attempts) == 1
    assert record.final_code != ""
    assert record.selector_usage is None


# ── slm_only ───────────────────────────────────────────────────────────────────

def test_slm_only_produces_record(cfg, problem, fake_client):
    cfg2 = cfg.model_copy(update={"pipeline": "slm_only"})
    pipeline = SLMOnlyPipeline(run_id="test-run-slm", client=fake_client, cfg=cfg2, seed_base=1337)
    record = pipeline.run(problem, problem_index=0)

    assert record.pipeline == "slm_only"
    assert len(record.attempts) == cfg2.explorer.max_attempts
    assert record.selector_usage is not None
    assert record.first_hidden_pass_index is None or record.first_hidden_pass_index in range(cfg2.explorer.max_attempts)
    # Each attempt has both verifier results
    for c in record.attempts:
        assert c.verifier_public is not None
        assert c.verifier_hidden is not None


# ── pipeline ───────────────────────────────────────────────────────────────────

def test_pipeline_produces_record(cfg, problem, fake_client):
    pipeline = MainPipeline(
        run_id="test-run-pipe",
        explorer_client=fake_client,
        selector_client=fake_client,
        cfg=cfg,
        seed_base=1337,
    )
    record = pipeline.run(problem, problem_index=0)

    assert record.pipeline == "pipeline"
    assert len(record.attempts) == cfg.explorer.max_attempts
    assert record.selector_usage is not None
    assert record.num_selected >= 1


# ── big_model_loop ─────────────────────────────────────────────────────────────

def test_big_model_loop_produces_record(cfg, problem, fake_client):
    """big_model_loop reuses the MainPipeline flow (explore() unchanged) but labels its
    records 'big_model_loop' so reporting groups it as a distinct strategy."""
    cfg2 = cfg.model_copy(update={"pipeline": "big_model_loop"})
    pipeline = BigModelLoopPipeline(
        run_id="test-run-bml",
        explorer_client=fake_client,
        selector_client=fake_client,
        cfg=cfg2,
        seed_base=1337,
    )
    record = pipeline.run(problem, problem_index=0)

    assert record.pipeline == "big_model_loop"
    assert len(record.attempts) == cfg2.explorer.max_attempts  # same loop as `pipeline`
    assert record.selector_usage is not None  # it has a synthesizer, unlike a bare loop
    assert record.num_selected >= 1


def test_big_model_loop_label_does_not_leak_into_pipeline(cfg, problem, fake_client):
    """MainPipeline must keep labeling 'pipeline' after the subclass overrides the label."""
    main = MainPipeline(
        run_id="r", explorer_client=fake_client, selector_client=fake_client,
        cfg=cfg, seed_base=1337,
    )
    assert main.run(problem, problem_index=0).pipeline == "pipeline"


# ── first_hidden_pass_index tracking ──────────────────────────────────────────

def test_first_hidden_pass_index_inline(cfg, problem, fake_client):
    """first_hidden_pass_index must be set if any attempt passed hidden tests."""
    pipeline = SLMOnlyPipeline(run_id="r", client=fake_client, cfg=cfg, seed_base=1337)
    record = pipeline.run(problem, problem_index=0)
    # Fake client returns canonical solution, so hidden tests should pass
    hidden_passes = [c for c in record.attempts if c.verifier_hidden.status == "pass"]
    if hidden_passes:
        assert record.first_hidden_pass_index == hidden_passes[0].attempt_index
