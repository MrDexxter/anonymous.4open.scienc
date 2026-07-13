#!/usr/bin/env python3
"""Strengthened statistical analysis for the chain-action-search thesis.

The original writeup leaned on (a) an underpowered 3-seed t-test and (b) a per-instance
McNemar exact test. This module keeps McNemar (the right paired test) but adds the
machinery a thesis committee expects and that turns "directional but not significant"
into a defensible, quantified statement:

  * McNemar exact p AND mid-p, with an EFFECT SIZE: discordant odds ratio b/c + 95% CI,
    and the paired risk difference + 95% CI (Newcombe/Wald on discordant pairs).
  * Cluster bootstrap (resample PROBLEMS, keep all seeds) 95% CI of the pass@1 difference —
    the variance source that actually matters with 3 seeds.
  * GEE logistic regression (binomial, exchangeable working correlation, clustered by
    problem) giving a robust p-value for the condition effect while pooling seeds correctly,
    plus a CROSS-BENCHMARK pooled model (benchmark as covariate) that combines HumanEval+MBPP
    for power.
  * Monte-Carlo power / minimum-detectable-effect: achieved power at the observed effect, and
    the number of paired instances needed for 80% power — quantifying exactly how underpowered
    the saturated benchmark is and how much EvalPlus de-saturation helps.

It runs every contrast on THREE verdict sources: the original project-hidden tests, EvalPlus
base, and EvalPlus PLUS (de-saturated). Comparing McNemar across sources is the headline:
harder hidden tests create more discordant pairs -> more power.

    uv run python enhanced_stats.py            # human-readable + writes reports/enhanced_stats.json
"""
from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from final_results import _passed, discover, condition_label  # noqa: E402

RNG_SEED = 20260609  # fixed for reproducibility (no Date/random nondeterminism)


# ----------------------------- verdict sources -----------------------------
def project_passmaps() -> dict:
    """{bench: {label: {(task, seed): pass_bool}}} from raw runs (project hidden tests)."""
    groups = discover()
    out: dict = defaultdict(lambda: defaultdict(dict))
    for (bench, pipeline, explorer), seed_recs in groups.items():
        label = condition_label(pipeline, explorer)
        for s, recs in seed_recs.items():
            for r in recs:
                out[bench][label][(r["task_id"], s)] = _passed(r["final_verifier_hidden"])
    return out


def evalplus_passmaps() -> tuple[dict, dict]:
    """(plus, base) -> each {bench: {label: {(task, seed): pass_bool}}}, in_plus rows only."""
    plus: dict = defaultdict(lambda: defaultdict(dict))
    base: dict = defaultdict(lambda: defaultdict(dict))
    p = Path("reports/evalplus_instances.jsonl")
    if not p.exists():
        return {}, {}
    for line in p.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if not r.get("in_plus") or r.get("plus_pass") is None:
            continue
        key = (r["task_id"], r["seed"])
        plus[r["benchmark"]][r["label"]][key] = bool(r["plus_pass"])
        base[r["benchmark"]][r["label"]][key] = bool(r["base_pass"])
    return plus, base


# ----------------------------- core statistics -----------------------------
def _binom_two_sided_p(k: int, n: int) -> float:
    """Two-sided exact binomial p at p=0.5 (McNemar). Normal-approx for large n to avoid
    overflow in the power search (exact comb() overflows float around n~1000)."""
    if n == 0:
        return 1.0
    if n > 1000:  # normal approximation with continuity correction
        mu = n / 2.0
        sd = math.sqrt(n) / 2.0
        z = (abs(k - mu) - 0.5) / sd if sd > 0 else 0.0
        return min(1.0, 2.0 * 0.5 * math.erfc(z / math.sqrt(2)))
    from math import comb
    probs = [comb(n, i) * 0.5 ** n for i in range(n + 1)]
    thresh = probs[k] * (1 + 1e-9)
    return min(1.0, sum(pr for pr in probs if pr <= thresh))


def _binom_cdf(k: int, n: int, p: float = 0.5) -> float:
    from math import comb
    return sum(comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(0, k + 1))


def mcnemar(a: dict, b: dict) -> dict:
    """Paired McNemar of A vs B over shared keys. b=A-only wins, c=B-only wins."""
    keys = a.keys() & b.keys()
    bb = sum(1 for k in keys if a[k] and not b[k])
    cc = sum(1 for k in keys if not a[k] and b[k])
    nd = bb + cc
    n = len(keys)
    exact_p = _binom_two_sided_p(min(bb, cc), nd)
    # mid-p (less conservative): exact_p - P(exactly min) ; two-sided mid-p
    from math import comb
    if nd:
        p_eq = comb(nd, min(bb, cc)) * 0.5 ** nd
        midp = min(1.0, exact_p - p_eq)
    else:
        midp = 1.0
    # discordant odds ratio b/c with 95% CI via log-OR (Haldane-Anscombe 0.5 correction)
    b_, c_ = bb + 0.5, cc + 0.5
    orr = b_ / c_
    se_log = math.sqrt(1 / b_ + 1 / c_)
    lo, hi = math.exp(math.log(orr) - 1.96 * se_log), math.exp(math.log(orr) + 1.96 * se_log)
    # paired risk difference (b - c)/n with Wald CI
    rd = (bb - cc) / n if n else 0.0
    se_rd = math.sqrt((bb + cc) - (bb - cc) ** 2 / n) / n if n else 0.0
    return {
        "n_paired": n, "a_only": bb, "b_only": cc, "discordant": nd, "net": bb - cc,
        "exact_p": exact_p, "mid_p": midp,
        "odds_ratio": orr, "or_ci95": [lo, hi],
        "acc_a": sum(a[k] for k in keys) / n if n else float("nan"),
        "acc_b": sum(b[k] for k in keys) / n if n else float("nan"),
        "risk_diff": rd, "risk_diff_ci95": [rd - 1.96 * se_rd, rd + 1.96 * se_rd],
    }


def _lcg(seed: int):
    state = seed & 0xFFFFFFFF
    while True:
        state = (1103515245 * state + 12345) & 0x7FFFFFFF
        yield state / 0x7FFFFFFF


def cluster_bootstrap_diff(a: dict, b: dict, reps: int = 2000) -> dict:
    """95% CI of mean(A) - mean(B), resampling PROBLEMS (clusters) with replacement,
    keeping all seeds of a resampled problem. The dominant variance source at 3 seeds."""
    keys = sorted(a.keys() & b.keys())
    if not keys:
        return {"diff": float("nan"), "ci95": [float("nan"), float("nan")], "p_two_sided": float("nan")}
    by_task: dict = defaultdict(list)
    for k in keys:  # key = (..., task, seed); cluster = everything but the seed
        by_task[k[:-1]].append(k)
    tasks = sorted(by_task)
    point = (sum(a[k] for k in keys) - sum(b[k] for k in keys)) / len(keys)
    rng = _lcg(RNG_SEED)
    diffs = []
    n_tasks = len(tasks)
    for _ in range(reps):
        da = db = m = 0
        for _t in range(n_tasks):
            task = tasks[int(next(rng) * n_tasks) % n_tasks]
            for k in by_task[task]:
                da += a[k]; db += b[k]; m += 1
        diffs.append((da - db) / m)
    diffs.sort()
    lo = diffs[int(0.025 * reps)]
    hi = diffs[int(0.975 * reps)]
    # bootstrap two-sided p: 2*min(frac<=0, frac>=0)
    frac_le0 = sum(1 for d in diffs if d <= 0) / reps
    frac_ge0 = sum(1 for d in diffs if d >= 0) / reps
    p = min(1.0, 2 * min(frac_le0, frac_ge0))
    return {"diff": point, "ci95": [lo, hi], "p_two_sided": p, "n_clusters": n_tasks}


def mcnemar_power(bb: int, cc: int, alpha: float = 0.05, target_power: float = 0.8,
                  reps: int = 4000) -> dict:
    """Monte-Carlo achieved power at the OBSERVED effect, and paired-N needed for target power.
    Model: discordant count is fixed; each discordant pair is 'A wins' w.p. p=b/(b+c).
    Scale n_discordant to find the count giving target_power; convert to total instances using
    the observed discordant rate."""
    nd = bb + cc
    if nd == 0:
        return {"achieved_power": 0.0, "discordant_for_target": None, "instances_for_target": None}
    p_hat = bb / nd
    rng = _lcg(RNG_SEED + 7)

    def power_at(nd_sim: int) -> float:
        hits = 0
        for _ in range(reps):
            wins = sum(1 for _ in range(nd_sim) if next(rng) < p_hat)
            if _binom_two_sided_p(min(wins, nd_sim - wins), nd_sim) < alpha:
                hits += 1
        return hits / reps

    achieved = power_at(nd)
    # search smallest nd_sim (geometric scan) achieving target power
    need_nd = None
    if p_hat != 0.5:
        cur = nd
        for _ in range(20):
            if power_at(cur) >= target_power:
                need_nd = cur
                break
            cur = int(cur * 1.6) + 1
            if cur > 200000:
                break
        # refine downward
        if need_nd:
            lo, hi = max(1, need_nd // 2), need_nd
            while lo < hi:
                mid = (lo + hi) // 2
                if power_at(mid) >= target_power:
                    hi = mid
                else:
                    lo = mid + 1
            need_nd = lo
    # discordant rate among all paired instances is unknown here; caller supplies n_paired
    return {"achieved_power": achieved, "discordant_for_target": need_nd, "p_win": p_hat}


def gee_logit(a: dict, b: dict, extra_group: str = "") -> dict:
    """GEE logistic regression: outcome ~ condition, binomial family, exchangeable working
    correlation, clustered by problem. Robust p-value for the condition effect; pools seeds."""
    try:
        import numpy as np
        import pandas as pd
        import statsmodels.api as sm
        import statsmodels.formula.api as smf
    except Exception as e:  # noqa
        return {"available": False, "error": str(e)[:120]}
    keys = sorted(a.keys() & b.keys())
    if len(keys) < 10:
        return {"available": False, "error": "too few keys"}
    rows = []
    for k in keys:  # key = (..., task, seed); cluster = everything but the seed
        gid = f"{extra_group}:{k[:-1]}"
        rows.append({"y": int(b[k]), "cond": 0, "task": gid})
        rows.append({"y": int(a[k]), "cond": 1, "task": gid})
    df = pd.DataFrame(rows)
    try:
        model = smf.gee("y ~ cond", groups="task", data=df,
                        family=sm.families.Binomial(), cov_struct=sm.cov_struct.Exchangeable())
        res = model.fit()
        coef = float(res.params["cond"])
        se = float(res.bse["cond"])
        p = float(res.pvalues["cond"])
        return {"available": True, "coef": coef, "se": se, "p": p,
                "odds_ratio": math.exp(coef), "or_ci95": [math.exp(coef - 1.96 * se), math.exp(coef + 1.96 * se)],
                "n_obs": len(df), "n_clusters": df["task"].nunique()}
    except Exception as e:  # noqa
        return {"available": False, "error": str(e)[:160]}


# ----------------------------- driver -----------------------------
HE_CONTRASTS = [
    ("pipeline", "baseline"),
    ("slm_only", "baseline"),
    ("big_model_loop", "baseline"),
    ("big_model_loop", "pipeline"),
]
MBPP_CONTRASTS = [
    ("pipeline", "baseline"),
    ("slm_only", "baseline"),
    ("big_model_loop", "baseline"),
    ("big_model_loop", "pipeline"),
    ("pipeline (Qwen2.5-Coder-7B-Instruct explorer)", "baseline"),
    ("pipeline (Qwen2.5-Coder-7B-Instruct explorer)", "pipeline"),
]


def run_source(name: str, pm: dict, out: dict) -> None:
    out[name] = {}
    for bench, contrasts in (("humaneval", HE_CONTRASTS), ("mbpp", MBPP_CONTRASTS)):
        if bench not in pm:
            continue
        labels = pm[bench]
        for (al, bl) in contrasts:
            if al not in labels or bl not in labels:
                continue
            a, b = labels[al], labels[bl]
            m = mcnemar(a, b)
            boot = cluster_bootstrap_diff(a, b)
            power = mcnemar_power(m["a_only"], m["b_only"])
            if power.get("discordant_for_target") and m["discordant"]:
                disc_rate = m["discordant"] / m["n_paired"]
                power["instances_for_target"] = int(math.ceil(power["discordant_for_target"] / disc_rate))
            gee = gee_logit(a, b, extra_group=bench)
            out[name][f"{bench}::{al} vs {bl}"] = {
                "mcnemar": m, "bootstrap": boot, "power": power, "gee": gee,
            }
    # cross-benchmark pooled (pipeline vs baseline, slm vs baseline)
    for (al, bl) in [("pipeline", "baseline"), ("slm_only", "baseline")]:
        a_pool, b_pool = {}, {}
        ok = True
        for bench in ("humaneval", "mbpp"):
            if bench not in pm or al not in pm[bench] or bl not in pm[bench]:
                ok = False
                break
            for k, v in pm[bench][al].items():
                a_pool[(bench, *k)] = v
            for k, v in pm[bench][bl].items():
                b_pool[(bench, *k)] = v
        if not ok:
            continue
        m = mcnemar(a_pool, b_pool)
        boot = cluster_bootstrap_diff(a_pool, b_pool)
        power = mcnemar_power(m["a_only"], m["b_only"])
        if power.get("discordant_for_target") and m["discordant"]:
            disc_rate = m["discordant"] / m["n_paired"]
            power["instances_for_target"] = int(math.ceil(power["discordant_for_target"] / disc_rate))
        gee = gee_logit(a_pool, b_pool, extra_group="pool")
        out[name][f"POOLED::{al} vs {bl}"] = {
            "mcnemar": m, "bootstrap": boot, "power": power, "gee": gee,
        }


def main() -> None:
    proj = project_passmaps()
    plus, base = evalplus_passmaps()
    out: dict = {}
    run_source("project_hidden", proj, out)
    if base:
        run_source("evalplus_base", base, out)
    if plus:
        run_source("evalplus_plus", plus, out)
    else:
        print("[warn] reports/evalplus_instances.jsonl not found — run evalplus_eval.py first; "
              "only project_hidden stats computed.")

    Path("reports/enhanced_stats.json").write_text(json.dumps(out, indent=2, default=str))

    for src in out:
        print(f"\n{'='*104}\nSOURCE: {src}\n{'='*104}")
        print(f"{'contrast':<48}{'n':<6}{'A':<5}{'B':<5}{'net':<6}{'McN p':<9}{'OR[95CI]':<20}"
              f"{'Δacc[boot95]':<22}{'GEE p':<9}{'power':<7}{'N@80%'}")
        for k, v in out[src].items():
            m, boot, pw, gee = v["mcnemar"], v["bootstrap"], v["power"], v["gee"]
            orr = f"{m['odds_ratio']:.2f}[{m['or_ci95'][0]:.2f},{m['or_ci95'][1]:.2f}]"
            dacc = f"{boot['diff']*100:+.2f}[{boot['ci95'][0]*100:+.1f},{boot['ci95'][1]*100:+.1f}]"
            gp = f"{gee['p']:.4f}" if gee.get("available") else "n/a"
            nneed = pw.get("instances_for_target") or "-"
            sig = "*" if m["exact_p"] < 0.05 else " "
            print(f"{k:<48}{m['n_paired']:<6}{m['a_only']:<5}{m['b_only']:<5}{m['net']:<+6}"
                  f"{m['exact_p']:.4f}{sig} {orr:<20}{dacc:<22}{gp:<9}{pw['achieved_power']:.2f}   {nneed}")
    print("\n[wrote reports/enhanced_stats.json]")


if __name__ == "__main__":
    main()
