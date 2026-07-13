#!/usr/bin/env python3
"""Single deterministic source of truth for every headline number in the thesis.

Auto-discovers all FULL runs under runs/ (HumanEval=163, MBPP=257), groups them by
(benchmark, pipeline, explorer_model) — so the 3B and 7B explorer conditions never get
pooled and `big_model_loop` is picked up automatically once its runs land — and recomputes,
straight from the per-call token logs:

  * core leaderboard: per-seed pass@1, mean±SE, cost/run, cost/problem
  * cost decomposition of `pipeline` (the four token streams + synthesis share)
  * "synthesizer generates, not selects": oracle / fixed / broke / verbatim
  * routing signal: P(passes hidden | passes public) and select-only ceiling

Every number recomputes from raw prompt/completion token counts via configs/pricing.yaml,
so a wrong pricing constant can never invalidate a completed run (invariant #6).

    uv run python final_results.py            # human-readable report
    uv run python final_results.py --json      # also write reports/final_results.json
"""
from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from pathlib import Path

from chain_action_search.config import _load_pricing, compute_cost

PRICING = _load_pricing(Path("configs/pricing.yaml"), strict=True)
FULL = {"humaneval": 163, "mbpp": 257}
RUNS = Path("runs")


def _se(xs: list[float]) -> float:
    n = len(xs)
    if n < 2:
        return 0.0
    m = sum(xs) / n
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (n * (n - 1)))


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else float("nan")


def _usage_cost(u: dict) -> float:
    c = compute_cost(u["prompt_tokens"], u["completion_tokens"], u["model"], PRICING, strict=False)
    return c or 0.0


def _record_cost(rec: dict) -> float:
    cost = sum(_usage_cost(a["usage"]) for a in rec["attempts"])
    if rec.get("selector_usage"):
        cost += _usage_cost(rec["selector_usage"])
    return cost


def _passed(vr: dict) -> bool:
    """Hidden/final pass: a suite passes iff its status is 'pass' (all asserts passed).
    Matches reporting.summary.compute_summary, against which these numbers are validated."""
    return vr["status"] == "pass"


def _pub_ok(att: dict) -> bool:
    """STRICT public-pass, matching router_eval.py / mbpp_router.py: the candidate parsed
    AND its public suite has real tests it all passed (total>0 and passed==total). This
    matters only for HumanEval smoke tests, where status can be 'pass' vacuously with
    total==0 — those must NOT count as a routable public signal."""
    if not att.get("parse_ok"):
        return False
    v = att["verifier_public"]
    return v["status"] == "pass" and v.get("total", 0) > 0 and v.get("passed") == v.get("total")


def discover() -> dict:
    """{(benchmark, pipeline, explorer): {seed: [records...]}} for FULL runs only."""
    groups: dict[tuple, dict[int, list]] = defaultdict(lambda: defaultdict(list))
    for d in sorted(RUNS.iterdir()):
        man, jl = d / "manifest.json", d / "problems.jsonl"
        if not (man.exists() and jl.exists()):
            continue
        m = json.loads(man.read_text())
        bench = m.get("benchmark")
        if bench not in FULL or m.get("problem_count", 0) != FULL[bench]:
            continue
        recs = [json.loads(line) for line in jl.read_text().splitlines() if line.strip()]
        if len(recs) != FULL[bench]:
            continue
        key = (bench, m["pipeline"], m.get("explorer_model"))
        groups[key][m.get("seed_base")] = recs
    return groups


def condition_label(pipeline: str, explorer: str | None) -> str:
    short = (explorer or "?").split("/")[-1]
    if pipeline == "pipeline" and short != "Qwen2.5-Coder-3B-Instruct":
        return f"pipeline ({short} explorer)"
    return pipeline


def summarize_condition(seed_recs: dict[int, list]) -> dict:
    seeds = sorted(seed_recs)
    per_seed_pass, per_seed_cost = {}, {}
    # pooled instance-level tallies across seeds
    n = oracle = fixed = broke = verbatim = 0
    pub_pass = pub_pass_and_hidden = 0
    selectonly_pass = 0
    streams = defaultdict(int)  # token streams (pipeline only meaningful)
    for s in seeds:
        recs = seed_recs[s]
        per_seed_pass[s] = sum(_passed(r["final_verifier_hidden"]) for r in recs) / len(recs)
        per_seed_cost[s] = sum(_record_cost(r) for r in recs)
        for r in recs:
            n += 1
            final_ok = _passed(r["final_verifier_hidden"])
            any_hidden = any(_passed(a["verifier_hidden"]) for a in r["attempts"])
            oracle += any_hidden
            fixed += final_ok and not any_hidden
            broke += any_hidden and not final_ok
            verbatim += bool(r.get("selector_chose_verbatim"))
            # routing signal over candidates: P(passes hidden | strictly passes public)
            for a in r["attempts"]:
                if _pub_ok(a):
                    pub_pass += 1
                    pub_pass_and_hidden += _passed(a["verifier_hidden"])
            # select-only ceiling: earliest strictly-public-passing candidate, verbatim.
            # Problems with NO such candidate count as fail (no big model to fall back on).
            pubp = sorted((a for a in r["attempts"] if _pub_ok(a)), key=lambda a: a["attempt_index"])
            if pubp:
                selectonly_pass += _passed(pubp[0]["verifier_hidden"])
            # token streams
            for a in r["attempts"]:
                streams["explorer_in"] += a["usage"]["prompt_tokens"]
                streams["explorer_out"] += a["usage"]["completion_tokens"]
            if r.get("selector_usage"):
                streams["selector_in"] += r["selector_usage"]["prompt_tokens"]
                streams["selector_out"] += r["selector_usage"]["completion_tokens"]
    pass_vals = [per_seed_pass[s] for s in seeds]
    cost_vals = [per_seed_cost[s] for s in seeds]
    nproblems = len(seed_recs[seeds[0]])
    return {
        "seeds": seeds,
        "per_seed_pass": per_seed_pass,
        "pass_mean": _mean(pass_vals),
        "pass_se": _se(pass_vals),
        "cost_mean": _mean(cost_vals),
        "cost_se": _se(cost_vals),
        "cost_per_problem": _mean(cost_vals) / nproblems,
        "n_instances": n,
        "oracle": oracle / n,
        "fixed": fixed,
        "broke": broke,
        "verbatim": verbatim,
        "signal_precision": (pub_pass_and_hidden / pub_pass) if pub_pass else float("nan"),
        "selectonly_acc": selectonly_pass / n,
        "streams": dict(streams),
    }


def _pass_map(seed_recs: dict[int, list]) -> dict[tuple, bool]:
    """{(task_id, seed): final hidden pass} across all seeds of one condition."""
    out = {}
    for s, recs in seed_recs.items():
        for r in recs:
            out[(r["task_id"], s)] = _passed(r["final_verifier_hidden"])
    return out


def _binom_two_sided_p(k: int, n: int) -> float:
    """Exact two-sided binomial p-value for k successes in n trials at p=0.5 (McNemar exact)."""
    if n == 0:
        return 1.0
    from math import comb
    probs = [comb(n, i) * 0.5 ** n for i in range(n + 1)]
    thresh = probs[k] * (1 + 1e-9)
    return min(1.0, sum(p for p in probs if p <= thresh))


def mcnemar(a_recs: dict[int, list], b_recs: dict[int, list]) -> dict:
    """Paired per-instance McNemar test of condition A vs B (same benchmark).

    b = A passes, B fails; c = A fails, B passes. Tests whether the discordant split
    departs from 50/50. This is the per-INSTANCE test (489/771 paired points) — far more
    powerful than the 3-seed-mean t-test the small seed count otherwise forces."""
    pa, pb = _pass_map(a_recs), _pass_map(b_recs)
    keys = pa.keys() & pb.keys()
    b = sum(1 for k in keys if pa[k] and not pb[k])
    c = sum(1 for k in keys if not pa[k] and pb[k])
    return {"n_paired": len(keys), "a_only": b, "b_only": c,
            "net": b - c, "p_value": _binom_two_sided_p(min(b, c), b + c)}


def main() -> None:
    groups = discover()
    out: dict = {"conditions": {}}
    by_bench: dict[str, list] = defaultdict(list)
    for (bench, pipeline, explorer), seed_recs in groups.items():
        label = condition_label(pipeline, explorer)
        summ = summarize_condition(seed_recs)
        summ.update({"benchmark": bench, "pipeline": pipeline, "explorer": explorer, "label": label})
        out["conditions"][f"{bench}::{label}"] = summ
        by_bench[bench].append((label, summ))

    for bench in sorted(by_bench):
        print(f"\n{'='*92}\n{bench.upper()}  (full = {FULL[bench]} problems)\n{'='*92}")
        rows = sorted(by_bench[bench], key=lambda kv: -kv[1]["pass_mean"])
        print(f"{'condition':<34}{'pass@1 (mean±SE)':<22}{'cost/run':<20}{'$/prob':<11}seeds")
        for label, s in rows:
            ps = " ".join(f"{s['per_seed_pass'][sd]:.3f}" for sd in s["seeds"])
            print(f"{label:<34}{s['pass_mean']:.4f} ± {s['pass_se']:.4f}      "
                  f"${s['cost_mean']:.4f} ± ${s['cost_se']:.5f}   ${s['cost_per_problem']:.6f}  [{ps}]")
        print(f"\n  {'condition':<34}{'oracle':<9}{'fixed':<7}{'broke':<7}{'verbatim':<10}"
              f"{'sig.prec':<10}{'select-only':<12}")
        for label, s in rows:
            print(f"  {label:<34}{s['oracle']:.4f}   {s['fixed']:<6} {s['broke']:<6} "
                  f"{s['verbatim']:<9} {s['signal_precision']:.4f}    {s['selectonly_acc']:.4f}")

    # cost decomposition for canonical pipeline on humaneval
    key = "humaneval::pipeline"
    if key in out["conditions"]:
        st = out["conditions"][key]["streams"]
        rate = {"explorer_in": ("Qwen/Qwen2.5-Coder-3B-Instruct", "input_per_1m"),
                "explorer_out": ("Qwen/Qwen2.5-Coder-3B-Instruct", "output_per_1m"),
                "selector_in": ("openai/gpt-oss-120b", "input_per_1m"),
                "selector_out": ("openai/gpt-oss-120b", "output_per_1m")}
        comp = {}
        for stream, (model, fld) in rate.items():
            comp[stream] = st.get(stream, 0) * getattr(PRICING[model], fld) / 1_000_000
        total = sum(comp.values())
        out["pipeline_humaneval_cost_decomposition"] = {
            "tokens": st, "cost": comp, "total": total,
            "synthesis_share": (comp["selector_in"] + comp["selector_out"]) / total,
            "big_output_share": comp["selector_out"] / total,
        }
        print(f"\n{'='*92}\nPIPELINE / HumanEval — cost decomposition (3 seeds pooled)\n{'='*92}")
        for stream in ["selector_out", "selector_in", "explorer_out", "explorer_in"]:
            print(f"  {stream:<14}{st[stream]:>12,} tok   ${comp[stream]:.6f}   {comp[stream]/total*100:5.1f}%")
        print(f"  {'TOTAL':<14}{'':>12}       ${total:.6f}")
        print(f"  synthesis (big-model) share: {out['pipeline_humaneval_cost_decomposition']['synthesis_share']*100:.1f}%"
              f"   big-output share: {out['pipeline_humaneval_cost_decomposition']['big_output_share']*100:.1f}%")

    # Paired per-instance significance (McNemar) — the test that actually has power at n=3 seeds.
    print(f"\n{'='*92}\nPAIRED PER-INSTANCE SIGNIFICANCE (McNemar exact, hidden pass/fail)\n{'='*92}")
    out["significance"] = {}
    for bench in sorted(by_bench):
        canon = {(p, e): sr for (b2, p, e), sr in groups.items() if b2 == bench}
        base = next((sr for (p, e), sr in canon.items() if p == "baseline"), None)
        pipe = next((sr for (p, e), sr in canon.items()
                     if p == "pipeline" and "3B" in (e or "")), None)
        if base is None:
            continue
        slm = next((sr for (p, e), sr in canon.items() if p == "slm_only"), None)
        pairs = []
        if pipe is not None:
            pairs.append(("pipeline vs baseline", pipe, base))
        if slm is not None:
            pairs.append(("slm_only vs baseline", slm, base))
        bml = next((sr for (p, e), sr in canon.items() if p == "big_model_loop"), None)
        if bml is not None:
            pairs.append(("big_model_loop vs baseline", bml, base))
            if pipe is not None:
                pairs.append(("big_model_loop vs pipeline", bml, pipe))
        for label, a, b in pairs:
            m = mcnemar(a, b)
            sig = "SIGNIFICANT" if m["p_value"] < 0.05 else "n.s."
            out["significance"][f"{bench}::{label}"] = m
            print(f"  {bench:<10}{label:<32}n={m['n_paired']:<5} A_only={m['a_only']:<4} "
                  f"B_only={m['b_only']:<4} net={m['net']:+d}  p={m['p_value']:.4f}  [{sig}]")

    if "--json" in sys.argv:
        Path("reports/final_results.json").write_text(json.dumps(out, indent=2, default=str))
        print("\n[wrote reports/final_results.json]")


if __name__ == "__main__":
    main()
