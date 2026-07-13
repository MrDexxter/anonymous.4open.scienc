"""Verification-first cascade — LIVE end-to-end run (the §6.5 extension).

The §6.5 result was a post-hoc REPLAY: big-model-authored asserts re-ranked candidates
that the SLM had generated under the weak output-blind smoke-test feedback. The honest
open question (THESIS §6.5 "Scope and limits") is whether using those asserts as the
exploration loop's *feedback signal* — replacing the smoke tests — changes the outcome.

This script runs the loop LIVE with that change, reusing the real modules
(invariant #3: exploration/loop.py:explore() is called unchanged):

  1. Reuse / author big-model spec-only asserts (HumanEval reuses the pregen cache;
     MBPP authors them live from the NL description — making the method benchmark-independent).
  2. Build a VF problem whose tests.public = those asserts (drives loop feedback + routing)
     and tests.hidden = the ORIGINAL hidden tests (scoring only — never shown to any model).
  3. explore() with the real explorer config → candidates iterating against real output checks.
  4. Route: accept the top authored-assert-passing candidate verbatim (no big-model call)
     iff it passes ALL authored asserts; else escalate to big-model synthesis.
  5. Score on the original hidden tests.

Leakage discipline (invariants #1/#2): authored asserts are label-free (written from the
prompt alone) and NEVER touch scoring; hidden tests measure pass@1 only.

Run: uv run python vf_live_pipeline.py --benchmark humaneval            # seeds 1337/1338/1339
     uv run python vf_live_pipeline.py --benchmark mbpp                 # external-validity arm
     uv run python vf_live_pipeline.py --benchmark humaneval --limit 6  # smoke test
"""
from __future__ import annotations

import argparse
import glob
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

from chain_action_search.benchmarks.humaneval import HumanEvalAdapter
from chain_action_search.benchmarks.mbpp import MBPPAdapter
from chain_action_search.config import load_config
from chain_action_search.exploration.loop import explore
from chain_action_search.llm.client import LLMClient
from chain_action_search.selector.ranker import select_topk
from chain_action_search.selector.synthesizer import synthesize
from chain_action_search.types import TestCase, TestSuite
from chain_action_search.verifier.runner import verify

from final_results import _binom_two_sided_p
from gentest_router import TESTGEN_SYS, parse_asserts, testgen_user

PRICE = {
    "Qwen/Qwen2.5-Coder-3B-Instruct": {"in": 0.01 / 1e6, "out": 0.03 / 1e6},
    "Qwen/Qwen2.5-Coder-7B-Instruct": {"in": 0.01 / 1e6, "out": 0.03 / 1e6},
    "openai/gpt-oss-120b": {"in": 0.10 / 1e6, "out": 0.40 / 1e6},
}
WRITER = "openai/gpt-oss-120b"
N_LINES = {"humaneval": 163, "mbpp": 257}
EXPLORER_TAG = {  # output-file suffix per explorer; default 3B keeps the legacy untagged names
    "Qwen/Qwen2.5-Coder-3B-Instruct": "",
    "Qwen/Qwen2.5-Coder-7B-Instruct": "_7b",
}


def isp(vr) -> bool:
    return vr.status == "pass" and vr.passed == vr.total and vr.total > 0


def cost_of(usage) -> float:
    p = PRICE.get(usage.model)
    return 0.0 if not p else usage.prompt_tokens * p["in"] + usage.completion_tokens * p["out"]


def authored_asserts(problems, bench, client, regen: bool) -> tuple[dict, float]:
    """Return {task_id: [asserts]} authored by WRITER, cached per (writer, bench).

    HumanEval reuses the existing pregen cache (runs/gentests/<writer>/); MBPP authors live
    into a bench-tagged dir. Returns (asserts, authoring_cost_per_run).
    """
    if bench == "humaneval":
        subdir = Path("runs/gentests") / WRITER.replace("/", "_")
    else:
        subdir = Path("runs/gentests_vf") / f"{WRITER.replace('/', '_')}_{bench}"
    subdir.mkdir(parents=True, exist_ok=True)

    out, total_cost = {}, 0.0

    def gen_one(problem):
        path = subdir / f"{problem.task_id.replace('/', '_')}.json"
        if path.exists() and not regen:
            d = json.loads(path.read_text())
            if d["asserts"]:
                return problem.task_id, d["asserts"], d.get("prompt_tokens", 0), d.get("completion_tokens", 0)
        content, usage = client.complete(
            model=WRITER,
            messages=[{"role": "system", "content": TESTGEN_SYS},
                      {"role": "user", "content": testgen_user(problem, 15)}],
            temperature=0.4, max_tokens=8192, seed=20260602)
        asl = parse_asserts(content, problem.entry_point)
        path.write_text(json.dumps({"task_id": problem.task_id, "asserts": asl, "raw": content,
                                    "prompt_tokens": usage.prompt_tokens,
                                    "completion_tokens": usage.completion_tokens}, indent=2))
        return problem.task_id, asl, usage.prompt_tokens, usage.completion_tokens

    with ThreadPoolExecutor(max_workers=8) as ex:
        for tid, asl, pt, ct in ex.map(gen_one, problems):
            out[tid] = asl
            total_cost += pt * PRICE[WRITER]["in"] + ct * PRICE[WRITER]["out"]
    return out, total_cost / 3.0  # per-run amortized over the 3 seeds it serves


def vf_problem(problem, asserts: list[str]):
    public = [TestCase(name=f"vf_{i}", kind="assert", driver_snippet=a, is_public=True)
              for i, a in enumerate(asserts)]
    return replace(problem, tests=TestSuite(public=public, hidden=problem.tests.hidden,
                                            setup_code=problem.tests.setup_code))


def logged_hidden_map(glob_pat: str, n_expected: int, explorer: str | None = None) -> dict:
    """Map (task_id, seed) -> hidden pass for complete logged runs.

    `explorer` filters runs by manifest explorer_model — the pipeline-* globs match both
    the 3B and 7B MBPP runs, and without the filter the later-sorting (7B) runs silently
    overwrite the 3B entries. Duplicate same-explorer runs: latest (sorted last) wins.
    """
    out = {}
    for f in sorted(glob.glob(glob_pat)):
        if explorer is not None:
            man = Path(f).parent / "manifest.json"
            if man.exists() and json.loads(man.read_text()).get("explorer_model") != explorer:
                continue
        lines = Path(f).read_text().splitlines()
        if len(lines) != n_expected:
            continue
        seed = int(Path(f).parent.name.rsplit("-s", 1)[1])
        for ln in lines:
            r = json.loads(ln)
            out[(r["task_id"], seed)] = (r["final_verifier_hidden"]["status"] == "pass")
    return out


def mcnemar(a_map, b_map) -> dict:
    keys = a_map.keys() & b_map.keys()
    b = sum(1 for k in keys if a_map[k] and not b_map[k])
    c = sum(1 for k in keys if not a_map[k] and b_map[k])
    return {"n": len(keys), "a_only": b, "b_only": c, "net": b - c,
            "p": _binom_two_sided_p(min(b, c), b + c)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", choices=["humaneval", "mbpp"], default="humaneval")
    ap.add_argument("--seeds", type=int, nargs="+", default=[1337, 1338, 1339])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--regen-tests", action="store_true")
    ap.add_argument("--author-only", action="store_true",
                    help="author + cache the test suites via API, then exit (no sandbox/exploration); "
                         "lets the API authoring overlap a sandbox-heavy job without contention")
    ap.add_argument("--config", default="configs/experiments/pipeline.yaml",
                    help="experiment config; use pipeline_7b_explorer.yaml for the 7B-explorer arm")
    ap.add_argument("--stats-only", action="store_true",
                    help="recompute summary + McNemar from the saved instances JSONL (no API, no sandbox)")
    args = ap.parse_args()
    bench = args.benchmark

    cfg = load_config(args.config)
    explorer_model = cfg.explorer.model
    if explorer_model not in PRICE:
        raise SystemExit(f"no price entry for explorer {explorer_model!r} — add it to PRICE")
    tag = EXPLORER_TAG.get(explorer_model, "_" + explorer_model.split("/")[-1].replace("-", "_").lower())
    client = LLMClient(cfg.base_url, cfg.api_key, timeout_s=180.0, max_concurrency=args.workers)

    adapter = HumanEvalAdapter() if bench == "humaneval" else MBPPAdapter()
    bcfg = getattr(cfg.benchmarks, bench)
    adapter.load(bcfg.snapshot_dir)
    problems = [p for p in adapter if p.task_id not in set(bcfg.skip_task_ids)]
    problems.sort(key=lambda p: p.task_id)
    if args.limit:
        problems = problems[: args.limit]

    print(f"VF-LIVE [{bench}]: authoring/loading {WRITER} asserts for {len(problems)} problems ...")
    asserts, authoring_cost_run = authored_asserts(problems, bench, client, args.regen_tests)
    have = sum(1 for p in problems if asserts.get(p.task_id))
    print(f"VF-LIVE [{bench}]: {len(problems)} problems × {len(args.seeds)} seeds; "
          f"asserts for {have}/{len(problems)}; authoring ${authoring_cost_run:.4f}/run")

    if args.author_only:
        print(f"--author-only: cached {have}/{len(problems)} suites; exiting before exploration.")
        return

    instances = []

    def run_one(seed, idx, problem):
        a = asserts.get(problem.task_id, [])
        res = explore(vf_problem(problem, a), client=client, model_cfg=cfg.explorer,
                      max_attempts=cfg.explorer.max_attempts, strategy_list=cfg.strategies,
                      prompts_cfg=cfg.prompts, sandbox_cfg=cfg.sandbox,
                      seed_base=seed, problem_index=idx)
        cands = res.candidates
        oracle = any(isp(c.verifier_hidden) for c in cands)
        explore_cost = sum(cost_of(c.usage) for c in cands)
        ranked = sorted(cands, key=lambda c: (-c.verifier_public.pass_rate, c.attempt_index,
                                              0 if c.parse_ok else 1))
        top = ranked[0] if ranked else None
        accept = top is not None and isp(top.verifier_public)
        if accept:
            final_hidden = isp(top.verifier_hidden)
            synth_cost, big_call, false_accept = 0.0, False, not final_hidden
        else:
            selected = select_topk(cands, cfg.selector)
            syn = synthesize(problem, selected, client=client, model=cfg.selector.model,
                             temperature=cfg.selector.temperature, max_tokens=cfg.selector.max_tokens,
                             mode=cfg.selector.mode, fix_max_tokens=cfg.selector.fix_max_tokens)
            fvr = verify(syn.code, problem.tests, public_only=False,
                         sandbox_cfg=cfg.sandbox, entry_point=problem.entry_point)
            final_hidden, synth_cost, big_call, false_accept = isp(fvr), cost_of(syn.usage), True, False
        return {"task_id": problem.task_id, "seed": seed, "hidden_pass": final_hidden,
                "oracle": oracle, "accepted": accept, "big_call": big_call,
                "false_accept": false_accept, "slm_gave_up": res.slm_gave_up,
                "n_authored_asserts": len(a), "n_candidates": len(cands),
                "explore_cost": explore_cost, "synth_cost": synth_cost,
                "cost": explore_cost + synth_cost}

    inst_path = Path(f"reports/vf_live_{bench}{tag}_instances.jsonl")
    if args.stats_only:
        instances = [json.loads(ln) for ln in inst_path.read_text().splitlines()]
    else:
        jobs = [(s, i, p) for s in args.seeds for i, p in enumerate(problems)]
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            instances = list(ex.map(lambda t: run_one(*t), jobs))
        inst_path.write_text("\n".join(json.dumps(r) for r in instances) + "\n")

    N = len(instances)
    seeds = sorted({r["seed"] for r in instances})
    by_seed = {s: [r for r in instances if r["seed"] == s] for s in seeds}
    accs = [sum(r["hidden_pass"] for r in v) / len(v) for v in by_seed.values()]
    oracles = [sum(r["oracle"] for r in v) / len(v) for v in by_seed.values()]
    mean = lambda xs: sum(xs) / len(xs)
    se = lambda xs: (sum((x - mean(xs)) ** 2 for x in xs) / (len(xs) - 1)) ** 0.5 / len(xs) ** 0.5 if len(xs) > 1 else 0.0

    acc = sum(r["hidden_pass"] for r in instances) / N
    oracle = sum(r["oracle"] for r in instances) / N
    big = sum(r["big_call"] for r in instances) / N
    cost_run = sum(r["cost"] for r in instances) / len(seeds)
    full_cost_run = cost_run + authoring_cost_run
    n_accept = sum(r["accepted"] for r in instances)
    fa = sum(r["false_accept"] for r in instances)

    print("\n" + "=" * 80)
    print(f"VERIFICATION-FIRST LIVE PIPELINE [{bench}] — big-model-authored asserts as feedback")
    print(f"  explorer = {explorer_model}   (config {args.config})")
    print("=" * 80)
    print(f"  pass@1          = {acc:.4f} ± {se(accs):.4f}   per-seed {[round(a,4) for a in accs]}")
    print(f"  explorer ORACLE = {oracle:.4f} ± {se(oracles):.4f}   per-seed {[round(o,4) for o in oracles]}")
    print(f"  big-model calls = {big*100:.1f}%   accepted {n_accept}/{N}, escalated {N-n_accept}/{N}")
    print(f"  cost/run        = ${cost_run:.4f} (loop+synth) + ${authoring_cost_run:.4f} (authoring) "
          f"= ${full_cost_run:.4f} full")
    print(f"  acceptance precision = {(n_accept-fa)/max(1,n_accept):.4f}  false-accepts={fa}/{n_accept}")

    vf_map = {(r["task_id"], r["seed"]): r["hidden_pass"] for r in instances}
    comps = [("baseline", logged_hidden_map(f"runs/baseline-{bench}-*-s*/problems.jsonl", N_LINES[bench]))]
    for label, exp in [("pipeline-3B(always-synth)", "Qwen/Qwen2.5-Coder-3B-Instruct"),
                       ("pipeline-7B(always-synth)", "Qwen/Qwen2.5-Coder-7B-Instruct")]:
        m = logged_hidden_map(f"runs/pipeline-{bench}-*-s*/problems.jsonl", N_LINES[bench], explorer=exp)
        if m:
            comps.append((label, m))
    print("\n  per-instance McNemar (exact):")
    res_mc = {}
    for name, m in comps:
        d = mcnemar(vf_map, m)
        res_mc[name] = d
        print(f"    VF-live vs {name:<28} n={d['n']} vf_only={d['a_only']} other_only={d['b_only']} "
              f"net={d['net']:+d} p={d['p']:.4f} [{'SIGNIFICANT' if d['p']<0.05 else 'n.s.'}]")

    out = {"benchmark": bench, "explorer_model": explorer_model, "n_instances": N, "seeds": seeds,
           "pass_at_1": acc, "pass_at_1_se": se(accs), "per_seed_acc": accs,
           "oracle": oracle, "oracle_se": se(oracles), "per_seed_oracle": oracles,
           "big_call_frac": big, "cost_run_loop_synth": cost_run,
           "authoring_cost_run": authoring_cost_run, "cost_run_full": full_cost_run,
           "n_accept": n_accept, "false_accepts": fa,
           "acceptance_precision": (n_accept - fa) / max(1, n_accept),
           "mcnemar_vs_baseline": res_mc.get("baseline"),
           "mcnemar_vs_pipeline_3b": res_mc.get("pipeline-3B(always-synth)"),
           "mcnemar_vs_pipeline_7b": res_mc.get("pipeline-7B(always-synth)")}
    Path(f"reports/vf_live_{bench}{tag}_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nwrote reports/vf_live_{bench}{tag}_results.json + {inst_path}")


if __name__ == "__main__":
    main()
