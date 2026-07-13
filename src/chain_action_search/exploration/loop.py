from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Union

from chain_action_search.config import ExplorerConfig, PromptsConfig, SandboxConfig
from chain_action_search.exploration.prompts import build_followup_messages, build_initial_messages
from chain_action_search.exploration.strategies import required_strategy_for_attempt
from chain_action_search.llm.client import LLMClient
from chain_action_search.llm.fake_client import FakeLLMClient
from chain_action_search.llm.parsing import build_reprompt_messages, is_none_signal, parse_output
from chain_action_search.types import (
    BenchmarkProblem,
    Candidate,
    TokenUsage,
    VerifierResult,
)
from chain_action_search.verifier.runner import verify


@dataclass
class ExploreResult:
    candidates: list[Candidate]
    slm_gave_up: bool
    slm_gave_up_at: Optional[int]  # attempt_index where None was returned


def explore(
    problem: BenchmarkProblem,
    *,
    client: Union[LLMClient, FakeLLMClient],
    model_cfg: ExplorerConfig,
    max_attempts: int,
    strategy_list: list[str],
    prompts_cfg: PromptsConfig,
    sandbox_cfg: SandboxConfig,
    seed_base: int,
    problem_index: int,
) -> ExploreResult:
    """Run the exploration loop for a single problem.

    Each attempt:
    1. Build prompt (initial or follow-up with feedback from prior candidates).
    2. Call LLM → parse output (with optional salvage re-prompt).
       - On follow-up attempts, if the SLM replies 'None', stop early.
    3. verify(public_only=True) → verifier_public.
    4. verify(public_only=False) → verifier_hidden (inline, not exposed in feedback).
    5. Append Candidate to list.
    """
    candidates: list[Candidate] = []
    past_strategy_names: list[str] = []

    for attempt_index in range(max_attempts):
        requested_strategy = required_strategy_for_attempt(
            attempt_index, past_strategy_names, strategy_list
        )
        seed = _attempt_seed(seed_base, problem_index, attempt_index)

        if attempt_index == 0 or not candidates:
            messages = build_initial_messages(
                problem.prompt, problem.task_id, requested_strategy
            )
        else:
            messages = build_followup_messages(
                problem.prompt,
                problem.task_id,
                requested_strategy,
                candidates,
                prompts_cfg,
            )

        raw_output, usage = client.complete(
            model=model_cfg.model,
            messages=messages,
            temperature=model_cfg.temperature,
            max_tokens=model_cfg.max_tokens,
            seed=seed,
        )

        # SLM signaled it has no new idea — stop exploration early.
        if attempt_index > 0 and is_none_signal(raw_output):
            return ExploreResult(candidates=candidates, slm_gave_up=True, slm_gave_up_at=attempt_index)

        parsed = parse_output(raw_output)
        reprompted = False

        if not parsed.parse_ok and prompts_cfg.reprompt_on_parse_fail:
            reprompt_messages = build_reprompt_messages(messages, raw_output)
            reprompt_output, reprompt_usage = client.complete(
                model=model_cfg.model,
                messages=reprompt_messages,
                temperature=model_cfg.temperature,
                max_tokens=model_cfg.max_tokens,
                seed=seed,
            )
            usage = usage + reprompt_usage
            reprompted = True
            reparsed = parse_output(reprompt_output)
            if reparsed.parse_ok or reparsed.code:
                parsed = reparsed
                raw_output = reprompt_output

        vr_public = verify(
            parsed.code,
            problem.tests,
            public_only=True,
            sandbox_cfg=sandbox_cfg,
            entry_point=problem.entry_point,
        )

        vr_hidden = verify(
            parsed.code,
            problem.tests,
            public_only=False,
            sandbox_cfg=sandbox_cfg,
            entry_point=problem.entry_point,
        )

        candidate = Candidate(
            attempt_index=attempt_index,
            requested_strategy=requested_strategy,
            strategy_name=parsed.strategy_name,
            strategy_summary=parsed.strategy_summary,
            code=parsed.code,
            raw_output=raw_output,
            prompt=messages[1]["content"] if len(messages) > 1 else "",
            usage=usage,
            parse_ok=parsed.parse_ok,
            reprompted=reprompted,
            verifier_public=vr_public,
            verifier_hidden=vr_hidden,
        )
        candidates.append(candidate)
        past_strategy_names.append(parsed.strategy_name)

    return ExploreResult(candidates=candidates, slm_gave_up=False, slm_gave_up_at=None)


def _attempt_seed(seed_base: int, problem_index: int, attempt_index: int) -> int:
    """Deterministic seed for a specific (seed_base, problem, attempt) triple."""
    return seed_base * 100_000 + problem_index * 100 + attempt_index
