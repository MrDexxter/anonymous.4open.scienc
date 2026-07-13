from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional, Union

from chain_action_search.llm.client import LLMClient
from chain_action_search.llm.fake_client import FakeLLMClient
from chain_action_search.llm.parsing import build_reprompt_messages, parse_output
from chain_action_search.types import BenchmarkProblem, Candidate, TokenUsage


@dataclass
class SynthesisResult:
    code: str
    usage: TokenUsage
    chose_verbatim: bool
    failed: bool  # true iff parse failed even after one re-prompt


def synthesize(
    problem: BenchmarkProblem,
    selected: list[Candidate],
    *,
    client: Union[LLMClient, FakeLLMClient],
    model: str,
    temperature: float,
    max_tokens: int,
    mode: str = "synthesize",
    fix_max_tokens: Optional[int] = None,
) -> SynthesisResult:
    """Given top-k candidates, call the synthesizer model for a final solution.

    mode="synthesize" (default): always (re)write a final solution.
    mode="keep_or_fix": the model may instead confirm a fully-correct candidate
        ("KEEP n", ~3 output tokens) and only rewrite ("FIX") when needed; the FIX
        branch is capped at ``fix_max_tokens`` to curb verbose rewrites. This avoids
        the always-rewrite synthesizer destroying already-correct candidates.

    Fallback chain on parse failure:
    1. Re-prompt once (synthesize mode).
    2. If still bad → return highest-public-pass-rate candidate verbatim, failed=True.
    """
    if not selected:
        return SynthesisResult(
            code="",
            usage=TokenUsage(0, 0, model),
            chose_verbatim=False,
            failed=True,
        )

    if mode == "keep_or_fix":
        return _synthesize_keep_or_fix(
            problem,
            selected,
            client=client,
            model=model,
            temperature=temperature,
            max_tokens=fix_max_tokens or max_tokens,
        )

    messages = _build_synthesis_messages(problem, selected)

    raw_output, usage = client.complete(
        model=model,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
    )

    parsed = parse_output(raw_output)
    if not parsed.parse_ok or not parsed.code.strip():
        # Re-prompt once
        reprompt = build_reprompt_messages(messages, raw_output)
        raw2, usage2 = client.complete(
            model=model,
            messages=reprompt,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        usage = usage + usage2
        parsed = parse_output(raw2)

    if not parsed.code.strip():
        # Fallback: best-passing candidate verbatim
        best = _best_verbatim(selected)
        return SynthesisResult(
            code=best.code,
            usage=usage,
            chose_verbatim=True,
            failed=True,
        )

    chose_verbatim = any(c.code.strip() == parsed.code.strip() for c in selected)
    return SynthesisResult(
        code=parsed.code,
        usage=usage,
        chose_verbatim=chose_verbatim,
        failed=False,
    )


_KEEP_RE = re.compile(r"^\s*KEEP\s+(\d+)", re.IGNORECASE)

_KEEPFIX_SYSTEM = (
    "You are an expert Python programmer. You are given a coding problem and several "
    "candidate solutions. Decide whether any candidate is COMPLETELY correct for ALL "
    "valid inputs (not merely the docstring examples).\n\n"
    "If candidate N is completely correct, reply with EXACTLY one line:\n"
    "KEEP N\n\n"
    "Otherwise, write a corrected complete solution in EXACTLY this format:\n"
    "### STRATEGY_NAME\n<name>\n"
    "### STRATEGY_SUMMARY\n<one sentence>\n"
    "### CODE\n```python\n<complete corrected solution>\n```\n\n"
    "Prefer KEEP when a candidate is already correct; only rewrite when necessary."
)


def _synthesize_keep_or_fix(
    problem: BenchmarkProblem,
    selected: list[Candidate],
    *,
    client: Union[LLMClient, FakeLLMClient],
    model: str,
    temperature: float,
    max_tokens: int,
) -> SynthesisResult:
    """Confirm a correct candidate (KEEP n) or rewrite (FIX, capped at max_tokens)."""
    messages = _build_keepfix_messages(problem, selected)
    raw_output, usage = client.complete(
        model=model,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
    )

    m = _KEEP_RE.match(raw_output.strip())
    if m:
        idx = int(m.group(1)) - 1
        if 0 <= idx < len(selected):
            return SynthesisResult(
                code=selected[idx].code,
                usage=usage,
                chose_verbatim=True,
                failed=False,
            )
        # Out-of-range KEEP → safest available candidate, flag as failed.
        best = _best_verbatim(selected)
        return SynthesisResult(code=best.code, usage=usage, chose_verbatim=True, failed=True)

    parsed = parse_output(raw_output)
    if parsed.code.strip():
        chose_verbatim = any(c.code.strip() == parsed.code.strip() for c in selected)
        return SynthesisResult(code=parsed.code, usage=usage, chose_verbatim=chose_verbatim, failed=False)

    # No KEEP and no parseable code → fall back to best candidate verbatim.
    best = _best_verbatim(selected)
    return SynthesisResult(code=best.code, usage=usage, chose_verbatim=True, failed=True)


def _build_keepfix_messages(problem: BenchmarkProblem, selected: list[Candidate]) -> list[dict]:
    blocks = []
    for i, c in enumerate(selected):
        vr = c.verifier_public
        blocks.append(
            f"### Candidate {i + 1} (strategy: {c.strategy_name}, "
            f"public {vr.passed}/{vr.total})\n```python\n{c.code}\n```"
        )
    user = f"Problem:\n{problem.prompt}\n\n" + "\n\n".join(blocks)
    return [{"role": "system", "content": _KEEPFIX_SYSTEM}, {"role": "user", "content": user}]


def _best_verbatim(selected: list[Candidate]) -> Candidate:
    """Return the candidate with the highest public pass-rate (earliest index as tie-break)."""
    return min(
        selected,
        key=lambda c: (-c.verifier_public.pass_rate, c.attempt_index),
    )


def _build_synthesis_messages(
    problem: BenchmarkProblem,
    selected: list[Candidate],
) -> list[dict]:
    system = (
        "You are an expert Python programmer. "
        "You will be given a coding problem and several candidate solutions. "
        "Produce the best final solution in EXACTLY this format:\n\n"
        "### STRATEGY_NAME\n<name>\n"
        "### STRATEGY_SUMMARY\n<one sentence>\n"
        "### CODE\n```python\n<complete solution>\n```\n\n"
        "You may copy the best candidate verbatim, combine ideas, or rewrite entirely."
    )

    candidate_blocks = []
    for i, c in enumerate(selected):
        vr = c.verifier_public
        block = (
            f"### Candidate {i + 1} — strategy: {c.strategy_name}\n"
            f"Summary: {c.strategy_summary}\n"
            f"Public tests: {vr.passed}/{vr.total} passed\n"
        )
        if vr.failures:
            f0 = vr.failures[0]
            block += f"Failing input: {f0.input_repr[:300]}\n"
            if f0.error_message:
                block += f"Error: {f0.error_type}: {f0.error_message[:200]}\n"
        block += f"```python\n{c.code}\n```"
        candidate_blocks.append(block)

    user = (
        f"Problem:\n{problem.prompt}\n\n"
        + "\n\n".join(candidate_blocks)
        + "\n\nProduce the final best solution."
    )

    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
