"""Per-instance significance for the verification-first (big-writer) generated-test router.

Recomputes the deployable RAW-pool router outcome per (task_id, seed) instance for a given
test-writer (asserts already cached in runs/gentests/<writer>/ — no API calls), then runs
paired exact McNemar tests against the baseline / pipeline / big_model_loop per-instance
hidden outcomes. Run selection is identical to final_results.discover(), so the pairing
matches the ledger exactly.

Router rule (identical to gentest_router.simulate, raw pool, require_all=True):
  rank candidates by (#raw-asserts passed desc, attempt_index asc); SKIP synthesis and
  accept the top candidate iff it passes ALL raw asserts (and, for the consensus variant,
  >= min_consensus candidates pass all); otherwise use the logged synthesized final.

Run: uv run python vf_router_stats.py                                   # gpt-oss-120b writer
     uv run python vf_router_stats.py --writer openai/gpt-oss-20b --min-consensus 2
"""
from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from chain_action_search.benchmarks.humaneval import HumanEvalAdapter
from chain_action_search.config import load_config

from final_results import _binom_two_sided_p, _pass_map, discover
from gentest_router import GENTEST_DIR, is_pass, run_against


def load_asserts(writer: str) -> dict[str, list[str]]:
    subdir = GENTEST_DIR / writer.replace("/", "_")
    out = {}
    for f in subdir.glob("*.json"):
        d = json.loads(f.read_text())
        out[d["task_id"]] = d["asserts"]
    return out


def mcnemar_maps(pa: dict, pb: dict) -> dict:
    keys = pa.keys() & pb.keys()
    b = sum(1 for k in keys if pa[k] and not pb[k])
    c = sum(1 for k in keys if not pa[k] and pb[k])
    return {"n_paired": len(keys), "a_only": b, "b_only": c,
            "net": b - c, "p_value": _binom_two_sided_p(min(b, c), b + c)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--writer", default="openai/gpt-oss-120b")
    ap.add_argument("--min-consensus", type=int, default=1)
    args = ap.parse_args()

    cfg = load_config("configs/experiments/pipeline.yaml")
    adapter = HumanEvalAdapter()
    adapter.load(cfg.benchmarks.humaneval.snapshot_dir)
    problems = {p.task_id: p for p in adapter}
    gen = load_asserts(args.writer)

    groups = discover()
    pipe = groups[("humaneval", "pipeline", "Qwen/Qwen2.5-Coder-3B-Instruct")]
    others = {}
    for (bench, pl, _exp), seed_recs in groups.items():
        if bench == "humaneval" and pl in ("baseline", "big_model_loop"):
            others[pl] = seed_recs
    print(f"writer={args.writer}  pipeline seeds={sorted(pipe)}  "
          f"comparators={ {k: sorted(v) for k, v in others.items()} }")

    # evaluate every unique (task, code) against the writer's raw asserts (sandboxed)
    cache: dict[tuple, list[bool]] = {}
    uniq = {}
    for s, recs in pipe.items():
        for r in recs:
            for a in r["attempts"]:
                uniq[(r["task_id"], hashlib.md5(a["code"].encode()).hexdigest())] = (r["task_id"], a["code"])

    def eval_one(kv):
        (task_id, code) = kv
        key = (task_id, hashlib.md5(code.encode()).hexdigest())
        cache[key] = run_against(code, gen.get(task_id, []), cfg.sandbox, problems[task_id].entry_point)

    print(f"evaluating {len(uniq)} unique candidates against raw {args.writer} asserts ...")
    with ThreadPoolExecutor(max_workers=8) as ex:
        list(ex.map(eval_one, uniq.values()))

    # simulate the router per instance (identical rule to gentest_router.simulate)
    router_map: dict[tuple, bool] = {}
    skips = {"good": 0, "bad": 0, "routed": 0}
    for s, recs in pipe.items():
        for r in recs:
            scored = []
            for a in r["attempts"]:
                v = cache[(r["task_id"], hashlib.md5(a["code"].encode()).hexdigest())]
                scored.append((-sum(v), a["attempt_index"], a, sum(v), len(v)))
            scored.sort(key=lambda x: (x[0], x[1]))
            _, _, top_a, top_pass, top_tot = scored[0]
            n_pass_all = sum(1 for x in scored if x[4] > 0 and x[3] == x[4])
            confident = top_tot > 0 and top_pass == top_tot and n_pass_all >= args.min_consensus
            if confident:
                ok = is_pass(top_a.get("verifier_hidden"))
                skips["good" if ok else "bad"] += 1
            else:
                ok = is_pass(r["final_verifier_hidden"])
                skips["routed"] += 1
            router_map[(r["task_id"], s)] = ok

    n = len(router_map)
    acc = sum(router_map.values()) / n
    print(f"\nVF router (raw pool, skip if top passes ALL, consensus>={args.min_consensus}): "
          f"acc={acc:.4f}  n={n}  skips good={skips['good']} bad={skips['bad']} routed={skips['routed']} "
          f"(big-call {skips['routed']/n*100:.1f}%)")

    results = {"writer": args.writer, "min_consensus": args.min_consensus,
               "router_acc": acc, "n": n, "skips": skips, "mcnemar": {}}
    pipe_map = _pass_map(pipe)
    contrasts = [("pipeline(always-synth)", pipe_map)] + [
        (name, _pass_map(seed_recs)) for name, seed_recs in sorted(others.items())
    ]
    for name, pmap in contrasts:
        m = mcnemar_maps(router_map, pmap)
        verdict = "SIGNIFICANT" if m["p_value"] < 0.05 else "n.s."
        print(f"  router vs {name:<22} n={m['n_paired']}  router_only={m['a_only']}  "
              f"other_only={m['b_only']}  net={m['net']:+d}  p={m['p_value']:.4f}  [{verdict}]")
        results["mcnemar"][name] = m

    out = Path(f"reports/vf_router_stats_{args.writer.replace('/', '_')}.json")
    out.write_text(json.dumps(results, indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
