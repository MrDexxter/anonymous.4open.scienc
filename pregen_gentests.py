"""Pre-generate test-writer assert pools for the writer-scaling experiment (API phase only).

Caches each writer's asserts to runs/gentests/<model>/ so that
`gentest_router.py --testgen-model <model>` afterwards runs purely locally
(sandbox replay), without competing with live benchmark runs for Nscale bandwidth.

Run: uv run python pregen_gentests.py
"""
from __future__ import annotations

from gentest_router import load_pipeline_records, generate_tests
from chain_action_search.benchmarks.humaneval import HumanEvalAdapter
from chain_action_search.config import load_config
from chain_action_search.llm.client import LLMClient

WRITERS = [
    "Qwen/Qwen2.5-Coder-32B-Instruct",  # within-family scaling point (3B -> 7B -> 32B)
    "openai/gpt-oss-20b",               # cheap cross-family writer
    "openai/gpt-oss-120b",              # the big model: verification-first division of labor
]


def main() -> None:
    cfg = load_config("configs/experiments/pipeline.yaml")
    client = LLMClient(cfg.base_url, cfg.api_key, timeout_s=180.0, max_concurrency=8)
    adapter = HumanEvalAdapter()
    adapter.load(cfg.benchmarks.humaneval.snapshot_dir)
    problems = {p.task_id: p for p in adapter}
    task_ids = sorted({r["task_id"] for r in load_pipeline_records()})
    print(f"problems with logged pipeline candidates: {len(task_ids)}")
    for writer in WRITERS:
        gen = generate_tests({t: problems[t] for t in task_ids}, client, writer, 15, False)
        counts = [len(v) for v in gen.values()]
        n_empty = sum(1 for c in counts if c == 0)
        print(
            f"{writer}: asserts/problem mean={sum(counts) / len(counts):.1f} "
            f"min={min(counts)} max={max(counts)} empty={n_empty}"
        )


if __name__ == "__main__":
    main()
