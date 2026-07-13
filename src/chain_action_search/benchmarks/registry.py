from __future__ import annotations

from chain_action_search.benchmarks.base import BenchmarkAdapter
from chain_action_search.benchmarks.humaneval import HumanEvalAdapter
from chain_action_search.benchmarks.mbpp import MBPPAdapter
from chain_action_search.config import BenchmarksConfig


def get_adapter(benchmark: str) -> BenchmarkAdapter:
    if benchmark == "humaneval":
        return HumanEvalAdapter()
    if benchmark == "mbpp":
        return MBPPAdapter()
    raise ValueError(f"Unknown benchmark: {benchmark!r}")


def load_adapter(benchmark: str, cfg: BenchmarksConfig) -> BenchmarkAdapter:
    adapter = get_adapter(benchmark)
    bench_cfg = getattr(cfg, benchmark)
    adapter.load(bench_cfg.snapshot_dir, bench_cfg.revision)
    return adapter
