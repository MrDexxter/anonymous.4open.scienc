# chain-action-search — reviewer artifact (anonymized)

Companion artifact for "Verifier-Grounded Inference Cascades for Code
Generation". Contains the framework, every logged run record, and the offline
analysis scripts that recompute every number in the paper from raw token logs.

Layout:
  src/, configs/, tests/    framework (pipelines, shared loop, verifier/sandbox)
  runs/<run_id>/            manifest.json + problems.jsonl per completed run
  runs/gentests*/           cached spec-only assert suites per test-writer
  reports/                  recomputed ledgers (JSON), per-instance VF outcomes
                            (JSONL), writer-scaling logs, figures, and the
                            preregistration document vf_7b_prediction.md

Key entry points (all offline, no API keys needed):
  uv sync
  uv run pytest -q                          # framework test suite
  uv run python final_results.py            # core ledger + McNemar (Tables 2-4)
  uv run python enhanced_stats.py           # clustered CIs / GEE / mid-p (Tables 2-4)
  uv run python break_even.py               # x*, tau* + Fig 5
  uv run python paper_revision_stats.py     # gates, latency, boundary (Tables 7, 12, 13)
  uv run python mutation_quality.py         # mutation adequacy (Table 11)
  uv run python evalplus_eval.py            # EvalPlus re-scoring (Table 14)
  uv run python evalplus_mcnemar.py         # plus-oracle significance (Table 14)
  uv run python vf_live_pipeline.py --stats-only --benchmark humaneval
  uv run python run_writer_scaling.py       # writer ladder replay (Table 9)

Benchmark data: not redistributed here; `uv run cas snapshot-datasets` fetches
HumanEval and MBPP-sanitized at the exact revisions pinned in
configs/default.yaml.

Preregistration: reports/vf_7b_prediction.md was written and committed before
either 7B verification-first arm was run (Section 7.3 of the paper).
