"""Verification ensembles as a precision dial (novel extension of §6.5).

§6.5 found that wrong authored asserts "fail closed": a wrong assert makes a CORRECT
candidate fail it, causing a false ESCALATION (costs money) rather than a false ACCEPT
(costs accuracy). That asymmetry implies a clean, previously-unmeasured dial: require a
candidate to pass the asserts of SEVERAL independent test-writers to be accepted. Because
acceptance is an AND across suites, adding a writer can only REMOVE accepts — monotonically
trading higher escalation (cost) for higher acceptance precision (safety). This script
measures that dial, entirely offline, from the already-cached writer assert pools.

For each logged `pipeline` HumanEval candidate and each writer in
{3B, 7B, 32B, gpt-oss-20b, gpt-oss-120b}, compute whether it passes ALL of that writer's
RAW (unfiltered, deployable) asserts. An ensemble S accepts a candidate iff every writer in
S accepts it. Router: rank candidates by (#writers-in-S accepting desc, attempt asc); accept
the top iff all of S accept it, else escalate to the logged synthesized final. Report, per
ensemble: acceptance precision P(hidden pass | accepted), accept/escalation rates, final
pass@1, and cost — as the ensemble grows and for cheap+strong mixtures.

Run: uv run python vf_ensemble.py            # all ensembles, 489 instances
"""
from __future__ import annotations

import glob
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path

from chain_action_search.benchmarks.humaneval import HumanEvalAdapter
from chain_action_search.config import load_config

from gentest_router import GENTEST_DIR, PRICE, is_pass, run_against

WRITERS = [
    ("Qwen/Qwen2.5-Coder-3B-Instruct", "3B"),
    ("Qwen/Qwen2.5-Coder-7B-Instruct", "7B"),
    ("Qwen/Qwen2.5-Coder-32B-Instruct", "32B"),
    ("openai/gpt-oss-20b", "20b"),
    ("openai/gpt-oss-120b", "120b"),
]


def load_pipeline_records() -> list[dict]:
    recs = []
    for f in sorted(glob.glob("runs/pipeline-humaneval-*-s133*/problems.jsonl")):
        lines = Path(f).read_text().splitlines()
        if len(lines) == 163:
            recs.extend(json.loads(ln) for ln in lines)
    return recs


def load_asserts(writer: str) -> dict[str, list[str]]:
    subdir = GENTEST_DIR / writer.replace("/", "_")
    out = {}
    for f in subdir.glob("*.json"):
        d = json.loads(f.read_text())
        out[d["task_id"]] = d["asserts"]
    return out


def selector_cost(r) -> float:
    u = r.get("selector_usage")
    return 0.0 if not u else u["prompt_tokens"] * PRICE[u["model"]]["in"] + u["completion_tokens"] * PRICE[u["model"]]["out"]


def explore_cost(r) -> float:
    return sum(a["usage"]["prompt_tokens"] * PRICE[a["usage"]["model"]]["in"]
               + a["usage"]["completion_tokens"] * PRICE[a["usage"]["model"]]["out"]
               for a in r["attempts"])


def main():
    cfg = load_config("configs/experiments/pipeline.yaml")
    adapter = HumanEvalAdapter()
    adapter.load(cfg.benchmarks.humaneval.snapshot_dir)
    problems = {p.task_id: p for p in adapter}
    recs = load_pipeline_records()
    N = len(recs)
    n_seeds = max(1, N // 163)
    print(f"instances={N} ({n_seeds} seeds)")

    asserts = {tag: load_asserts(model) for model, tag in WRITERS}

    # For each (task, code) and each writer: does the candidate pass ALL of that writer's raw asserts?
    # accepts[(task, code_hash)][tag] = bool
    accepts: dict[tuple, dict[str, bool]] = {}
    uniq = {}
    for r in recs:
        for a in r["attempts"]:
            uniq[(r["task_id"], a["code"])] = (r["task_id"], a["code"])

    def eval_cand(kv):
        task_id, code = kv
        key = (task_id, hashlib.md5(code.encode()).hexdigest())
        d = {}
        for model, tag in WRITERS:
            asl = asserts[tag].get(task_id, [])
            if not asl:
                d[tag] = False  # no asserts → cannot accept (safe)
                continue
            passes = run_against(code, asl, cfg.sandbox, problems[task_id].entry_point)
            d[tag] = len(passes) > 0 and all(passes)
        accepts[key] = d

    print(f"evaluating {len(uniq)} unique candidates × {len(WRITERS)} writers ...")
    with ThreadPoolExecutor(max_workers=8) as ex:
        list(ex.map(eval_cand, uniq.values()))

    anchor = sum(is_pass(r["final_verifier_hidden"]) for r in recs) / N

    def simulate(ensemble: tuple[str, ...]):
        """Accept top candidate iff ALL writers in `ensemble` accept it; else synthesize (logged)."""
        correct = big = 0
        tp = fp = 0   # accept precision: tp=accepted&hidden-pass, fp=accepted&hidden-fail
        tot_cost = 0.0
        for r in recs:
            # rank by (#ensemble-writers accepting desc, attempt asc)
            scored = []
            for a in r["attempts"]:
                key = (r["task_id"], hashlib.md5(a["code"].encode()).hexdigest())
                d = accepts[key]
                n_acc = sum(d[t] for t in ensemble)
                scored.append((-n_acc, a["attempt_index"], a, n_acc))
            scored.sort(key=lambda x: (x[0], x[1]))
            _, _, top, n_acc = scored[0]
            accept = n_acc == len(ensemble)  # all writers accept
            c = explore_cost(r)
            if accept:
                ok = is_pass(top.get("verifier_hidden"))
                correct += ok
                tp += ok
                fp += (not ok)
            else:
                big += 1
                c += selector_cost(r)
                correct += is_pass(r["final_verifier_hidden"])
            tot_cost += c
        acc = correct / N
        prec = tp / (tp + fp) if (tp + fp) else float("nan")
        return {"acc": acc, "prec": prec, "accept_n": tp + fp, "fp": fp,
                "big_frac": big / N, "cost_run": tot_cost / n_seeds}

    print(f"\nanchor (always-synth) pass@1 = {anchor:.4f}\n")
    print(f"{'ensemble':<26}{'pass@1':<9}{'accept-prec':<13}{'#acc':<7}{'false-acc':<11}{'big%':<7}{'cost/run'}")
    print("-" * 88)

    rows = {}
    # singletons (writer-scaling, for reference)
    for _model, tag in WRITERS:
        r = simulate((tag,))
        rows[tag] = r
        print(f"{tag:<26}{r['acc']:<9.4f}{r['prec']:<13.3f}{r['accept_n']:<7}{r['fp']:<11}{r['big_frac']*100:<7.1f}${r['cost_run']:.4f}")

    print("  -- growing ensembles (cheap→strong) --")
    chains = [("3B",), ("3B", "7B"), ("3B", "7B", "32B"), ("3B", "7B", "32B", "20b"),
              ("3B", "7B", "32B", "20b", "120b")]
    for ens in chains[1:]:
        r = simulate(ens)
        rows["+".join(ens)] = r
        print(f"{'+'.join(ens):<26}{r['acc']:<9.4f}{r['prec']:<13.3f}{r['accept_n']:<7}{r['fp']:<11}{r['big_frac']*100:<7.1f}${r['cost_run']:.4f}")

    print("  -- cheap+strong mixtures (precision at low authoring cost) --")
    for ens in [("3B", "120b"), ("3B", "20b"), ("7B", "120b"), ("32B", "120b")]:
        r = simulate(ens)
        rows["+".join(ens)] = r
        print(f"{'+'.join(ens):<26}{r['acc']:<9.4f}{r['prec']:<13.3f}{r['accept_n']:<7}{r['fp']:<11}{r['big_frac']*100:<7.1f}${r['cost_run']:.4f}")

    Path("reports/vf_ensemble_summary.json").write_text(json.dumps(
        {"anchor": anchor, "n": N, "n_seeds": n_seeds, "ensembles": rows}, indent=2))
    print("\nwrote reports/vf_ensemble_summary.json")


if __name__ == "__main__":
    main()
