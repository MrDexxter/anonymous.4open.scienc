"""MBPP public-assert routing replay (milestone: does a stronger explorer unlock
cheap routing on MBPP?).

MBPP public tests are REAL asserts, so we can route on the logged verifier_public
WITHOUT any new model calls. A router SKIPS the synthesizer when a candidate passes
the public assert (accept it, judged on hidden), else synthesizes (logged result).

Verdict target (baseline MBPP): accuracy 0.9170 @ cost/run $0.0568.

The 3B and 7B explorer MBPP runs share the `pipeline-mbpp-*` prefix and the same seed
suffixes, so a glob alone pools them. We therefore filter loaded runs by the explorer
model recorded in each run, defaulting to the canonical 3B, and write an explorer-tagged
summary so the two conditions never overwrite each other.

Run: uv run python mbpp_router.py                                            # 3B explorer (default) -> 0.9001
     uv run python mbpp_router.py --explorer Qwen/Qwen2.5-Coder-7B-Instruct  # 7B explorer -> 0.9209
     uv run python mbpp_router.py --glob 'runs/<pattern>/problems.jsonl' --explorer <model>
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

from chain_action_search.benchmarks.mbpp import MBPPAdapter
from chain_action_search.config import load_config

PRICE = {
    "Qwen/Qwen2.5-Coder-3B-Instruct": {"in": 0.01 / 1e6, "out": 0.03 / 1e6},
    "Qwen/Qwen2.5-Coder-7B-Instruct": {"in": 0.01 / 1e6, "out": 0.03 / 1e6},
    "Qwen/Qwen2.5-Coder-32B-Instruct": {"in": 0.06 / 1e6, "out": 0.20 / 1e6},
    "openai/gpt-oss-20b": {"in": 0.05 / 1e6, "out": 0.20 / 1e6},
    "openai/gpt-oss-120b": {"in": 0.10 / 1e6, "out": 0.40 / 1e6},
}
BASELINE_ACC = 0.9170
BASELINE_COST = 0.0568


def isp(v) -> bool:
    return bool(v) and v.get("status") == "pass" and v.get("passed") == v.get("total") and (v.get("total") or 0) > 0


def cost(u) -> float:
    return 0.0 if not u else u["prompt_tokens"] * PRICE[u["model"]]["in"] + u["completion_tokens"] * PRICE[u["model"]]["out"]


def explore_cost(r) -> float:
    return sum(cost(a["usage"]) for a in r["attempts"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--glob", default=None, help="explicit JSONL glob")
    ap.add_argument("--runs", default="runs/pipeline-mbpp-*", help="run-dir glob (no /problems.jsonl)")
    ap.add_argument("--explorer", default="Qwen/Qwen2.5-Coder-3B-Instruct",
                    help="keep only runs whose explorer is this model (3B and 7B share the pipeline-mbpp prefix)")
    ap.add_argument("--label", default=None)
    args = ap.parse_args()

    pattern = args.glob or f"{args.runs}/problems.jsonl"
    candidates = [f for f in sorted(glob.glob(pattern)) if len(Path(f).read_text().splitlines()) == 257]
    # Filter by explorer model so the 3B and 7B conditions are never pooled (they share the glob).
    files = []
    for f in candidates:
        first = json.loads(next(open(f)))
        if first["attempts"] and first["attempts"][0]["usage"]["model"] == args.explorer:
            files.append(f)
    if not files:
        raise SystemExit(f"no 257-line MBPP runs with explorer={args.explorer} matched {pattern}")
    n_seeds = len(files)
    recs = []
    for f in files:
        recs += [json.loads(l) for l in open(f)]
    N = len(recs)
    explorer = recs[0]["attempts"][0]["usage"]["model"] if recs[0]["attempts"] else "?"
    label = args.label or explorer
    print(f"== MBPP routing :: {label} ==")
    print(f"runs={n_seeds} ({', '.join(Path(f).parent.name for f in files)})  instances={N}  explorer={explorer}\n")

    anchor = sum(isp(r["final_verifier_hidden"]) for r in recs) / N
    oracle = sum(any(isp(a.get("verifier_hidden")) for a in r["attempts"]) for r in recs) / N
    fixed = sum(1 for r in recs if isp(r["final_verifier_hidden"]) and not any(isp(a.get("verifier_hidden")) for a in r["attempts"]))
    broke = sum(1 for r in recs if not isp(r["final_verifier_hidden"]) and any(isp(a.get("verifier_hidden")) for a in r["attempts"]))
    both = sum(1 for r in recs if isp(r["final_verifier_hidden"]) and any(isp(a.get("verifier_hidden")) for a in r["attempts"]))
    union = (both + fixed + broke) / N
    print(f"anchor(always-synth) pass@1 = {anchor:.4f}")
    print(f"selection oracle (any candidate passes hidden) = {oracle:.4f}")
    print(f"synthesizer fixed (no candidate passed) = {fixed} | broke = {broke}")
    print(f"perfect-router ceiling (skip-if-correct else synth) = {union:.4f} "
          f"@ {(1-oracle)*100:.1f}% big (must synth where no candidate is correct)\n")

    # signal quality
    tp = fp = fn = 0
    for r in recs:
        for a in r["attempts"]:
            pred, act = isp(a.get("verifier_public")), isp(a.get("verifier_hidden"))
            tp += pred and act; fp += pred and not act; fn += (not pred) and act
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    print(f"signal (candidate passes public assert -> passes hidden): precision={prec:.3f} recall={rec:.3f}\n")

    def best_pub(r):
        pp = [a for a in r["attempts"] if isp(a.get("verifier_public"))]
        return max(pp, key=lambda a: (a["verifier_public"]["passed"], -a["attempt_index"])) if pp else None

    def n_pub_passers(r):
        return sum(1 for a in r["attempts"] if isp(a.get("verifier_public")))

    print(f"{'router rule':<42}{'pass@1':<9}{'big%':<7}{'cost/run':<11}{'vs baseline'}")
    print("-" * 90)

    def simulate(rule_name, skip_pred):
        correct = big = 0
        tot = 0.0
        good = bad = 0
        for r in recs:
            b = best_pub(r)
            c = explore_cost(r)
            if b is not None and skip_pred(r, b):
                ok = isp(b.get("verifier_hidden"))
                correct += ok; good += ok; bad += not ok
            else:
                big += 1
                c += cost(r.get("selector_usage"))
                correct += isp(r["final_verifier_hidden"])
            tot += c
        acc = correct / N
        cr = tot / n_seeds
        beats = "BEATS" if (acc >= BASELINE_ACC and cr <= BASELINE_COST) else \
                ("cheaper,-acc" if cr <= BASELINE_COST else "pricier")
        print(f"{rule_name:<42}{acc:<9.4f}{big/N*100:<7.1f}${cr:<10.4f}{beats}  (skip good={good} bad={bad})")
        return acc, cr, big / N

    res = {}
    res["any_pub"] = simulate("skip if any candidate passes public", lambda r, b: True)
    res["consensus2"] = simulate("skip if >=2 candidates pass public", lambda r, b: n_pub_passers(r) >= 2)
    res["consensus3"] = simulate("skip if >=3 candidates pass public", lambda r, b: n_pub_passers(r) >= 3)

    print(f"\nbaseline MBPP target: acc>={BASELINE_ACC} AND cost/run<=${BASELINE_COST}")
    print(f"pipeline anchor: acc={anchor:.4f} @ cost/run depends on synth (always 100% big)")

    tag = "7b" if "7B" in explorer else ("3b" if "3B" in explorer else explorer.split("/")[-1])
    Path(f"reports/mbpp_router_{tag}_summary.json").write_text(json.dumps({
        "label": label, "explorer": explorer, "n_seeds": n_seeds, "instances": N,
        "anchor": anchor, "oracle": oracle, "fixed": fixed, "broke": broke,
        "ceiling": union, "signal_precision": prec, "signal_recall": rec,
        "routers": {k: {"acc": v[0], "cost_run": v[1], "big_frac": v[2]} for k, v in res.items()},
        "baseline_acc": BASELINE_ACC, "baseline_cost": BASELINE_COST,
    }, indent=2))
    print(f"\nwrote reports/mbpp_router_{tag}_summary.json")


if __name__ == "__main__":
    main()
