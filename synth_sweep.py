"""Synthesizer-model sweep (Tier-2 lever): the ONLY lever that attacks the dominant
big-model cost (77.4%, of which 48.3% is OUTPUT) without skipping the model.

Efficient design: we do NOT re-run exploration. We REPLAY the already-logged
candidate sets (seed 1337, 163 instances) through the real synthesis prompt with a
DIFFERENT synthesizer model, then re-verify on hidden tests. This isolates exactly
one variable -- the synthesizer model -- against the gpt-oss-120b anchor (0.9305).

For each model we report: pass@1, big OUTPUT tokens, and cost (using configs/pricing.yaml;
models without a price report cost=None but tokens are always captured -> recomputable).

Run: uv run python synth_sweep.py
     uv run python synth_sweep.py --models openai/gpt-oss-20b Qwen/Qwen2.5-Coder-32B-Instruct
"""
from __future__ import annotations

import argparse
import glob
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from chain_action_search.benchmarks.humaneval import HumanEvalAdapter
from chain_action_search.config import compute_cost, load_config
from chain_action_search.llm.client import LLMClient
from chain_action_search.llm.parsing import parse_output
from chain_action_search.verifier.runner import verify

DEFAULT_MODELS = [
    "openai/gpt-oss-120b",                       # anchor (control re-run)
    "openai/gpt-oss-20b",                        # same family, cheaper
    "Qwen/Qwen2.5-Coder-32B-Instruct",           # code-specialised mid-tier
    "Qwen/Qwen2.5-Coder-7B-Instruct",            # cheap code model
    "Qwen/Qwen3-32B",                            # general mid-tier
    "meta-llama/Llama-3.3-70B-Instruct",         # large general
    "deepseek-ai/DeepSeek-R1-Distill-Qwen-32B",  # reasoning/distilled
    "Qwen/Qwen2.5-Coder-3B-Instruct",            # = slm_only synth control
]

SYNTH_SYS = (
    "You are an expert Python programmer. "
    "You will be given a coding problem and several candidate solutions. "
    "Produce the best final solution in EXACTLY this format:\n\n"
    "### STRATEGY_NAME\n<name>\n"
    "### STRATEGY_SUMMARY\n<one sentence>\n"
    "### CODE\n```python\n<complete solution>\n```\n\n"
    "You may copy the best candidate verbatim, combine ideas, or rewrite entirely."
)


def is_pass(v) -> bool:
    return bool(v) and v.get("status") == "pass" and v.get("passed") == v.get("total") and (v.get("total") or 0) > 0


def load_seed(seed: int) -> list[dict]:
    for f in sorted(glob.glob(f"runs/pipeline-*-s{seed}/problems.jsonl")):
        lines = Path(f).read_text().splitlines()
        if len(lines) == 163:
            return [json.loads(ln) for ln in lines]
    raise SystemExit(f"no 163-line pipeline run for seed {seed}")


def selected_candidates(rec: dict) -> list[dict]:
    by_idx = {a["attempt_index"]: a for a in rec["attempts"]}
    sel = [by_idx[i] for i in rec.get("selector_input_ids", []) if i in by_idx]
    return sel or rec["attempts"][:1]


def build_synth_messages(problem_prompt: str, selected: list[dict]) -> list[dict]:
    """Replicates selector/synthesizer.py:_build_synthesis_messages from logged dicts."""
    blocks = []
    for i, c in enumerate(selected):
        vr = c["verifier_public"]
        block = (
            f"### Candidate {i + 1} — strategy: {c['strategy_name']}\n"
            f"Summary: {c['strategy_summary']}\n"
            f"Public tests: {vr['passed']}/{vr['total']} passed\n"
        )
        if vr.get("failures"):
            f0 = vr["failures"][0]
            block += f"Failing input: {str(f0.get('input_repr',''))[:300]}\n"
            if f0.get("error_message"):
                block += f"Error: {f0.get('error_type')}: {str(f0.get('error_message'))[:200]}\n"
        block += f"```python\n{c['code']}\n```"
        blocks.append(block)
    user = f"Problem:\n{problem_prompt}\n\n" + "\n\n".join(blocks) + "\n\nProduce the final best solution."
    return [{"role": "system", "content": SYNTH_SYS}, {"role": "user", "content": user}]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[1337])
    ap.add_argument("--models", nargs="*", default=DEFAULT_MODELS)
    args = ap.parse_args()

    cfg = load_config("configs/experiments/pipeline.yaml")
    client = LLMClient(cfg.base_url, cfg.api_key, timeout_s=180.0, max_concurrency=8)

    adapter = HumanEvalAdapter()
    adapter.load(cfg.benchmarks.humaneval.snapshot_dir)
    problems = {p.task_id: p for p in adapter}

    n_seeds = len(args.seeds)
    recs = []
    for s in args.seeds:
        recs += load_seed(s)
    N = len(recs)
    anchor_logged = sum(is_pass(r["final_verifier_hidden"]) for r in recs) / N
    print(f"seeds {args.seeds}: {N} instances ({n_seeds} runs) | "
          f"logged gpt-oss-120b anchor pass@1={anchor_logged:.4f}  (cost/run = total/{n_seeds})\n")

    # Pre-build the (problem, selected) work items once.
    work = [(r["task_id"], build_synth_messages(problems[r["task_id"]].prompt, selected_candidates(r)))
            for r in recs]

    results = []
    for model in args.models:
        def run_one(item):
            task_id, msgs = item
            p = problems[task_id]
            try:
                content, usage = client.complete(model=model, messages=msgs, temperature=0.2,
                                                 max_tokens=4096, seed=20260602)
            except Exception as e:
                return {"ok": False, "in": 0, "out": 0, "err": f"{type(e).__name__}"}
            code = parse_output(content).code
            vr = verify(code, p.tests, public_only=False, sandbox_cfg=cfg.sandbox, entry_point=p.entry_point)
            ok = vr.status == "pass" and vr.passed == vr.total and vr.total > 0
            return {"ok": ok, "in": usage.prompt_tokens, "out": usage.completion_tokens, "err": None}

        with ThreadPoolExecutor(max_workers=8) as ex:
            rs = list(ex.map(run_one, work))
        acc = sum(r["ok"] for r in rs) / N
        tin = sum(r["in"] for r in rs)
        tout = sum(r["out"] for r in rs)
        errs = sum(1 for r in rs if r["err"])
        cost_total = compute_cost(tin, tout, model, cfg.pricing, strict=False)
        cost_run = cost_total / n_seeds if cost_total is not None else None
        cost_str = f"${cost_run:.4f}" if cost_run is not None else "n/a (no price)"
        results.append({"model": model, "acc": acc, "in_tok": tin, "out_tok": tout,
                        "cost_run": cost_run, "errors": errs})
        print(f"  {model:<42} pass@1={acc:.4f}  out_tok={tout:>7,}  in_tok={tin:>8,}  "
              f"cost/run={cost_str}  errs={errs}")

    Path("reports/synth_sweep_summary.json").write_text(json.dumps(
        {"seeds": args.seeds, "anchor": anchor_logged, "results": results}, indent=2))
    print("\nwrote reports/synth_sweep_summary.json")


if __name__ == "__main__":
    main()
