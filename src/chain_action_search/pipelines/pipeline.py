from __future__ import annotations

from datetime import datetime, timezone
from typing import ClassVar, Optional, Union

from chain_action_search.config import Config, compute_cost
from chain_action_search.exploration.loop import ExploreResult, explore
from chain_action_search.llm.client import LLMClient
from chain_action_search.llm.fake_client import FakeLLMClient
from chain_action_search.pipelines.base import Pipeline
from chain_action_search.selector.ranker import select_topk
from chain_action_search.selector.synthesizer import synthesize
from chain_action_search.types import BenchmarkProblem, Candidate, ProblemRecord, TokenUsage
from chain_action_search.verifier.runner import verify


class MainPipeline(Pipeline):
    """SLM explorer + big-model synthesizer."""

    name: ClassVar[str] = "pipeline"
    # Label written to ProblemRecord.pipeline. Subclasses (e.g. big_model_loop) override
    # this so the leaderboard/SQLite group the run under its own strategy name while the
    # control flow — and crucially exploration/loop.py:explore() — stays byte-identical.
    _pipeline_label: ClassVar[str] = "pipeline"

    def __init__(
        self,
        *,
        run_id: str,
        explorer_client: Union[LLMClient, FakeLLMClient],
        selector_client: Union[LLMClient, FakeLLMClient],
        cfg: Config,
        seed_base: int,
    ) -> None:
        self._run_id = run_id
        self._explorer_client = explorer_client
        self._selector_client = selector_client
        self._cfg = cfg
        self._seed_base = seed_base

    def run(self, problem: BenchmarkProblem, problem_index: int = 0) -> ProblemRecord:
        started_at = datetime.now(timezone.utc).isoformat()

        explore_result = explore(
            problem,
            client=self._explorer_client,
            model_cfg=self._cfg.explorer,
            max_attempts=self._cfg.explorer.max_attempts,
            strategy_list=self._cfg.strategies,
            prompts_cfg=self._cfg.prompts,
            sandbox_cfg=self._cfg.sandbox,
            seed_base=self._seed_base,
            problem_index=problem_index,
        )
        candidates = explore_result.candidates

        selected = select_topk(candidates, self._cfg.selector)
        selector_input_ids = [c.attempt_index for c in selected]

        scfg = self._cfg.selector
        synthesis = synthesize(
            problem,
            selected,
            client=self._selector_client,
            model=scfg.model,
            temperature=scfg.temperature,
            max_tokens=scfg.max_tokens,
            mode=scfg.mode,
            fix_max_tokens=scfg.fix_max_tokens,
        )

        final_vr = verify(
            synthesis.code,
            problem.tests,
            public_only=False,
            sandbox_cfg=self._cfg.sandbox,
            entry_point=problem.entry_point,
        )

        record = _build_record(
            run_id=self._run_id,
            pipeline=self._pipeline_label,
            problem=problem,
            seed_base=self._seed_base,
            candidates=candidates,
            selected=selected,
            selector_input_ids=selector_input_ids,
            synthesis_code=synthesis.code,
            selector_usage=synthesis.usage,
            selector_chose_verbatim=synthesis.chose_verbatim,
            selector_failed=synthesis.failed,
            final_vr=final_vr,
            cfg=self._cfg,
            started_at=started_at,
            slm_gave_up=explore_result.slm_gave_up,
            slm_gave_up_at=explore_result.slm_gave_up_at,
        )
        return record


class BigModelLoopPipeline(MainPipeline):
    """Ablation: same iterative-feedback exploration loop as `pipeline`, but with the big
    model in the explorer slot (its model id comes from cfg.explorer.model in the
    big_model_loop config) followed by the big-model synthesizer.

    This isolates *iteration gain* from *cheap-SLM-explorer gain*: if big_model_loop ≈
    pipeline, the win comes from the iterative loop and the 3B explorer is a free lunch;
    if big_model_loop ≫ pipeline, the SLM explorer is leaving accuracy on the table.

    It reuses MainPipeline.run() (and therefore exploration/loop.py:explore()) unchanged —
    invariant #3 — overriding only the strategy label so reporting groups it separately.
    """

    name: ClassVar[str] = "big_model_loop"
    _pipeline_label: ClassVar[str] = "big_model_loop"


class SLMOnlyPipeline(Pipeline):
    """SLM explorer + SLM synthesizer (no big model)."""

    name: ClassVar[str] = "slm_only"

    def __init__(
        self,
        *,
        run_id: str,
        client: Union[LLMClient, FakeLLMClient],
        cfg: Config,
        seed_base: int,
    ) -> None:
        self._run_id = run_id
        self._client = client
        self._cfg = cfg
        self._seed_base = seed_base

    def run(self, problem: BenchmarkProblem, problem_index: int = 0) -> ProblemRecord:
        started_at = datetime.now(timezone.utc).isoformat()

        explore_result = explore(
            problem,
            client=self._client,
            model_cfg=self._cfg.explorer,
            max_attempts=self._cfg.explorer.max_attempts,
            strategy_list=self._cfg.strategies,
            prompts_cfg=self._cfg.prompts,
            sandbox_cfg=self._cfg.sandbox,
            seed_base=self._seed_base,
            problem_index=problem_index,
        )
        candidates = explore_result.candidates

        selected = select_topk(candidates, self._cfg.selector)
        selector_input_ids = [c.attempt_index for c in selected]

        syn_cfg = self._cfg.slm_only_synthesizer
        synthesis = synthesize(
            problem,
            selected,
            client=self._client,
            model=syn_cfg.model,
            temperature=syn_cfg.temperature,
            max_tokens=syn_cfg.max_tokens,
        )

        final_vr = verify(
            synthesis.code,
            problem.tests,
            public_only=False,
            sandbox_cfg=self._cfg.sandbox,
            entry_point=problem.entry_point,
        )

        record = _build_record(
            run_id=self._run_id,
            pipeline="slm_only",
            problem=problem,
            seed_base=self._seed_base,
            candidates=candidates,
            selected=selected,
            selector_input_ids=selector_input_ids,
            synthesis_code=synthesis.code,
            selector_usage=synthesis.usage,
            selector_chose_verbatim=synthesis.chose_verbatim,
            selector_failed=synthesis.failed,
            final_vr=final_vr,
            cfg=self._cfg,
            started_at=started_at,
            slm_gave_up=explore_result.slm_gave_up,
            slm_gave_up_at=explore_result.slm_gave_up_at,
        )
        return record


# ── Shared record builder ──────────────────────────────────────────────────────

def _build_record(
    *,
    run_id: str,
    pipeline: str,
    problem: BenchmarkProblem,
    seed_base: int,
    candidates: list[Candidate],
    selected: list[Candidate],
    selector_input_ids: list[int],
    synthesis_code: str,
    selector_usage: TokenUsage,
    selector_chose_verbatim: bool,
    selector_failed: bool,
    final_vr,
    cfg: Config,
    started_at: str,
    slm_gave_up: bool = False,
    slm_gave_up_at: Optional[int] = None,
) -> ProblemRecord:
    from chain_action_search.types import VerifierResult

    first_pass_index: Optional[int] = None
    first_hidden_pass_index: Optional[int] = None
    num_passing = 0

    for c in candidates:
        if c.verifier_public.status == "pass" and first_pass_index is None:
            first_pass_index = c.attempt_index
        if c.verifier_hidden.status == "pass":
            num_passing += 1
            if first_hidden_pass_index is None:
                first_hidden_pass_index = c.attempt_index

    # Aggregate token usage
    total_prompt = sum(c.usage.prompt_tokens for c in candidates)
    total_completion = sum(c.usage.completion_tokens for c in candidates)
    if selector_usage:
        total_prompt += selector_usage.prompt_tokens
        total_completion += selector_usage.completion_tokens

    # Cost: fail if any model is unpriced
    explorer_model = cfg.explorer.model
    selector_model = selector_usage.model if selector_usage else ""

    explorer_cost = compute_cost(
        sum(c.usage.prompt_tokens for c in candidates),
        sum(c.usage.completion_tokens for c in candidates),
        explorer_model,
        cfg.pricing,
        cfg.pricing_strict,
    )
    sel_cost = None
    if selector_usage:
        sel_cost = compute_cost(
            selector_usage.prompt_tokens,
            selector_usage.completion_tokens,
            selector_model,
            cfg.pricing,
            cfg.pricing_strict,
        )

    if explorer_cost is None or (selector_usage and sel_cost is None):
        total_cost: Optional[float] = None
    else:
        total_cost = (explorer_cost or 0.0) + (sel_cost or 0.0)

    ended_at = datetime.now(timezone.utc).isoformat()

    return ProblemRecord(
        run_id=run_id,
        pipeline=pipeline,
        benchmark=problem.benchmark,
        task_id=problem.task_id,
        seed_base=seed_base,
        attempts=candidates,
        selector_input_ids=selector_input_ids,
        selector_usage=selector_usage,
        selector_chose_verbatim=selector_chose_verbatim,
        selector_failed=selector_failed,
        num_selected=len(selected),
        num_passing=num_passing,
        final_code=synthesis_code,
        final_verifier_hidden=final_vr,
        first_pass_index=first_pass_index,
        first_hidden_pass_index=first_hidden_pass_index,
        total_prompt_tokens=total_prompt,
        total_completion_tokens=total_completion,
        total_cost_usd=total_cost,
        started_at=started_at,
        ended_at=ended_at,
        slm_gave_up=slm_gave_up,
        slm_gave_up_at=slm_gave_up_at,
    )
