from __future__ import annotations

from datetime import datetime, timezone
from typing import ClassVar, Union

from chain_action_search.config import BaselineModelConfig, Config, SandboxConfig, compute_cost
from chain_action_search.llm.client import LLMClient
from chain_action_search.llm.fake_client import FakeLLMClient
from chain_action_search.llm.parsing import parse_output
from chain_action_search.pipelines.base import Pipeline
from chain_action_search.types import (
    BenchmarkProblem,
    Candidate,
    ProblemRecord,
    TokenUsage,
    VerifierResult,
)
from chain_action_search.verifier.runner import verify

_SYSTEM = (
    "You are an expert Python programmer. "
    "Solve the given coding problem. "
    "Output ONLY the solution in this format:\n\n"
    "### STRATEGY_NAME\n<name>\n"
    "### STRATEGY_SUMMARY\n<one sentence>\n"
    "### CODE\n```python\n<complete solution>\n```"
)


class BaselinePipeline(Pipeline):
    name: ClassVar[str] = "baseline"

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
        bcfg = self._cfg.baseline
        seed = self._seed_base * 100_000 + problem_index

        messages = [
            {"role": "system", "content": _SYSTEM},
            {"role": "user", "content": problem.prompt},
        ]

        raw_output, usage = self._client.complete(
            model=bcfg.model,
            messages=messages,
            temperature=bcfg.temperature,
            max_tokens=bcfg.max_tokens,
            seed=seed,
        )

        parsed = parse_output(raw_output)

        vr_hidden = verify(
            parsed.code,
            problem.tests,
            public_only=False,
            sandbox_cfg=self._cfg.sandbox,
            entry_point=problem.entry_point,
        )

        cost = compute_cost(
            usage.prompt_tokens,
            usage.completion_tokens,
            bcfg.model,
            self._cfg.pricing,
            self._cfg.pricing_strict,
        )

        ended_at = datetime.now(timezone.utc).isoformat()

        # Baseline has no exploration loop, represent as single "attempt"
        candidate = Candidate(
            attempt_index=0,
            requested_strategy="direct",
            strategy_name=parsed.strategy_name,
            strategy_summary=parsed.strategy_summary,
            code=parsed.code,
            raw_output=raw_output,
            prompt=problem.prompt,
            usage=usage,
            parse_ok=parsed.parse_ok,
            reprompted=False,
            verifier_public=VerifierResult(
                status="pass", passed=0, total=0, failures=[],
                stdout="", stderr="", elapsed_s=0.0
            ),
            verifier_hidden=vr_hidden,
        )

        return ProblemRecord(
            run_id=self._run_id,
            pipeline="baseline",
            benchmark=problem.benchmark,
            task_id=problem.task_id,
            seed_base=self._seed_base,
            attempts=[candidate],
            selector_input_ids=[],
            selector_usage=None,
            selector_chose_verbatim=None,
            selector_failed=None,
            num_selected=0,
            num_passing=0,
            final_code=parsed.code,
            final_verifier_hidden=vr_hidden,
            first_pass_index=None,
            first_hidden_pass_index=0 if vr_hidden.status == "pass" else None,
            total_prompt_tokens=usage.prompt_tokens,
            total_completion_tokens=usage.completion_tokens,
            total_cost_usd=cost,
            started_at=started_at,
            ended_at=ended_at,
        )
