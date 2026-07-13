from __future__ import annotations

from typing import Optional

from chain_action_search.config import PromptsConfig
from chain_action_search.types import Candidate, VerifierResult


_SYSTEM_PROMPT = """\
You are an expert Python programmer solving coding problems.
For each problem, produce a solution in the following EXACT format:

### STRATEGY_NAME
<one-line name for your approach>
### STRATEGY_SUMMARY
<one-sentence description of the approach>
### CODE
```python
<complete Python solution>
```

Do not include anything outside this format. The solution must be a complete, runnable Python function."""


def build_initial_messages(
    problem_prompt: str,
    task_id: str,
    strategy: str,
) -> list[dict]:
    user_content = (
        f"Problem ID: {task_id}\n\n"
        f"{problem_prompt}\n\n"
        f"Use the following strategy: **{strategy}**"
    )
    return [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


def build_followup_messages(
    problem_prompt: str,
    task_id: str,
    strategy: str,
    prior_candidates: list[Candidate],
    cfg: PromptsConfig,
) -> list[dict]:
    feedback_block = _build_feedback_block(prior_candidates, cfg)
    user_content = (
        f"Problem ID: {task_id}\n\n"
        f"{problem_prompt}\n\n"
        f"Previous attempts and their results:\n{feedback_block}\n\n"
        f"Now use a different strategy: **{strategy}**\n\n"
        f"If you have genuinely exhausted all new approaches, reply with exactly: None"
    )
    return [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


def _build_feedback_block(candidates: list[Candidate], cfg: PromptsConfig) -> str:
    lines: list[str] = []
    total_chars = 0
    max_total = cfg.feedback_total_token_cap * 4  # rough chars-per-token

    for c in candidates:
        vr: VerifierResult = c.verifier_public
        header = (
            f"Attempt {c.attempt_index + 1} — strategy: {c.strategy_name}\n"
            f"  Summary: {c.strategy_summary}\n"
            f"  Tests: {vr.passed}/{vr.total} passed"
        )
        failure_lines: list[str] = []
        for f in vr.failures[:2]:
            if vr.failures[0].error_type == "MissingResult":
                break
            snippet = f.input_repr[: cfg.feedback_max_chars_per_test]
            if f.error_type:
                failure_lines.append(
                    f"  - input: {snippet}\n"
                    f"    error: {f.error_type}: {(f.error_message or '')[:cfg.feedback_max_chars_per_test]}"
                )
            else:
                failure_lines.append(f"  - input: {snippet}")

        entry = header
        if failure_lines:
            entry += "\n" + "\n".join(failure_lines)

        total_chars += len(entry)
        if total_chars > max_total:
            break
        lines.append(entry)

    return "\n\n".join(lines) if lines else "(no prior attempts)"
