from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any, Literal, Optional


@dataclass
class TestCase:
    name: str
    kind: Literal["assert", "function_check", "smoke"]
    driver_snippet: str
    is_public: bool


@dataclass
class TestSuite:
    public: list[TestCase]
    hidden: list[TestCase]
    setup_code: str = ""


@dataclass
class BenchmarkProblem:
    benchmark: str       # "humaneval" | "mbpp"
    task_id: str
    prompt: str          # exactly what is shown to the model
    entry_point: str
    tests: TestSuite
    canonical_solution: Optional[str]
    raw: dict


@dataclass
class TokenUsage:
    prompt_tokens: int
    completion_tokens: int
    model: str
    seed: Optional[int] = None
    cached_tokens: int = 0   # prompt tokens served from a cache (0 if provider reports none)

    def __add__(self, other: "TokenUsage") -> "TokenUsage":
        return TokenUsage(
            prompt_tokens=self.prompt_tokens + other.prompt_tokens,
            completion_tokens=self.completion_tokens + other.completion_tokens,
            model=self.model,
            seed=self.seed,
            cached_tokens=self.cached_tokens + other.cached_tokens,
        )

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


@dataclass
class TestFailure:
    test_name: str
    input_repr: str
    expected_repr: Optional[str]   # None for smoke tests
    actual_repr: Optional[str]
    error_type: Optional[str]
    error_message: Optional[str]


@dataclass
class VerifierResult:
    status: Literal["pass", "fail", "error", "timeout"]
    passed: int
    total: int
    failures: list[TestFailure]
    stdout: str
    stderr: str
    elapsed_s: float

    @property
    def pass_rate(self) -> float:
        if self.total == 0:
            return 0.0
        return self.passed / self.total


@dataclass
class Candidate:
    attempt_index: int
    requested_strategy: str        # what the loop asked for
    strategy_name: str             # what the model emitted
    strategy_summary: str
    code: str
    raw_output: str
    prompt: str
    usage: TokenUsage              # aggregate of initial + reprompt calls
    parse_ok: bool
    reprompted: bool               # true iff a salvage re-prompt was triggered
    verifier_public: VerifierResult
    verifier_hidden: VerifierResult


@dataclass
class ProblemRecord:
    run_id: str
    pipeline: str
    benchmark: str
    task_id: str
    seed_base: int
    attempts: list[Candidate]
    selector_input_ids: list[int]
    selector_usage: Optional[TokenUsage]
    selector_chose_verbatim: Optional[bool]
    selector_failed: Optional[bool]  # true iff selector output unparseable after re-prompt
    num_selected: int
    num_passing: int
    final_code: str
    final_verifier_hidden: VerifierResult
    first_pass_index: Optional[int]          # public-test first pass
    first_hidden_pass_index: Optional[int]   # hidden-test first pass (inline-computed)
    total_prompt_tokens: int
    total_completion_tokens: int
    total_cost_usd: Optional[float]          # None iff any model lacked a pricing entry
    started_at: str
    ended_at: str
    slm_gave_up: bool = False                # True iff SLM replied None before max_attempts
    slm_gave_up_at: Optional[int] = None    # attempt_index of the None reply
    notes: str = ""


@dataclass
class RunManifest:
    run_id: str
    git_sha: str
    seed_base: int
    config_snapshot: dict          # secrets redacted
    pipeline: str
    benchmark: str
    problem_count: int
    skipped_task_ids: list[str]
    explorer_model: str
    selector_model: Optional[str]  # None for baseline
    dataset_revisions: dict        # {benchmark: hf_commit_hash}
    platform: str
    started_at: str


# ── Serialization helpers ──────────────────────────────────────────────────────

def _to_dict(obj: Any) -> Any:
    if isinstance(obj, (str, int, float, bool, type(None))):
        return obj
    if isinstance(obj, list):
        return [_to_dict(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _to_dict(v) for k, v in obj.items()}
    if hasattr(obj, "__dataclass_fields__"):
        return {k: _to_dict(v) for k, v in asdict(obj).items()}
    return obj


def record_to_dict(record: ProblemRecord) -> dict:
    return _to_dict(record)


def manifest_to_dict(manifest: RunManifest) -> dict:
    return _to_dict(manifest)
