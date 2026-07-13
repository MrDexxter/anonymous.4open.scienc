#!/usr/bin/env python3
"""Supplementary statistics for the journal-revision pass (offline, $0).

Computes, purely from logged artifacts:
  1. Per-condition problem-clustered bootstrap 95% CIs for pass@1 (Tables 2-3).
  2. Gate-error decomposition for every routed arm: false accepts vs false
     escalations, acceptance precision with Wilson CIs, escalated-subset
     synthesis accuracy s (the mixture-identity term).
  3. The signal x explorer figure inputs under ONE consistent definition
     (per-problem gate acceptance precision), plus the derived routable-region
     boundary constants (A_base, sbar, tau*).
  4. Request-level serving latency per condition (median/p95 wall-clock per
     problem, with the hidden-test scoring time subtracted out, since hidden
     verification exists only for offline measurement).
  5. Verifier execution overhead (public in-loop vs hidden scoring elapsed).
  6. Explorer failure-mode counts from public-verification errors.
  7. Writer-scaling assert totals (exact denominators for wrong-assert CIs).

Writes reports/paper_revision_stats.json.

    uv run python paper_revision_stats.py
"""
from __future__ import annotations

import glob
import json
import math
import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from final_results import FULL, _passed, _pub_ok, _usage_cost, discover

RNG_SEED = 20260712
BOOT_REPS = 4000


def _lcg(seed: int):
    state = seed & 0xFFFFFFFF
    while True:
        state = (1103515245 * state + 12345) & 0x7FFFFFFF
        yield state / 0x7FFFFFFF


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)


def cluster_boot_ci(pass_by_task: dict[str, list[int]], reps: int = BOOT_REPS) -> tuple[float, float]:
    """Percentile 95% CI of mean pass, resampling problems (keeping all seeds)."""
    tasks = sorted(pass_by_task)
    n = len(tasks)
    rng = _lcg(RNG_SEED)
    means = []
    for _ in range(reps):
        s = m = 0
        for _t in range(n):
            vals = pass_by_task[tasks[int(next(rng) * n) % n]]
            s += sum(vals)
            m += len(vals)
        means.append(s / m)
    means.sort()
    return (means[int(0.025 * reps)], means[int(0.975 * reps)])


# ---------------------------------------------------------------- 1. condition CIs
def condition_cis(groups) -> dict:
    out = {}
    for (bench, pipeline, explorer), seed_recs in groups.items():
        by_task = defaultdict(list)
        n = ok = 0
        for _s, recs in seed_recs.items():
            for r in recs:
                v = int(_passed(r["final_verifier_hidden"]))
                by_task[r["task_id"]].append(v)
                n += 1
                ok += v
        lo, hi = cluster_boot_ci(by_task)
        key = f"{bench}::{pipeline}" + (f"::{explorer}" if pipeline == "pipeline" else "")
        out[key] = {"pass_pooled": ok / n, "n_instances": n, "ci95": [lo, hi]}
    return out


# ---------------------------------------------------------------- 2/3. gates
def _gate_ok(att) -> bool:
    """EXACTLY mbpp_router.py / break_even.py's accept test (no parse_ok clause),
    so the gate rows reproduce the published router numbers."""
    v = att.get("verifier_public") or {}
    return v.get("status") == "pass" and (v.get("total") or 0) > 0 and v.get("passed") == v.get("total")


def best_public_passer(rec):
    pub = [a for a in rec["attempts"] if _gate_ok(a)]
    if not pub:
        return None
    return max(pub, key=lambda a: (a["verifier_public"]["passed"], -a["attempt_index"]))


def native_gate(seed_recs) -> dict:
    N = accepts = fa = esc = fe = 0
    acc_total = esc_ok = 0
    cand_pub = cand_pub_hid = 0          # per-candidate (raw) precision
    oracle_n = 0
    esc_synth_cost = 0.0
    for _s, recs in seed_recs.items():
        for r in recs:
            N += 1
            pool_correct = any(_passed(a["verifier_hidden"]) for a in r["attempts"])
            oracle_n += pool_correct
            for a in r["attempts"]:
                if _gate_ok(a):
                    cand_pub += 1
                    cand_pub_hid += _passed(a["verifier_hidden"])
            b = best_public_passer(r)
            if b is not None:
                accepts += 1
                ok = _passed(b["verifier_hidden"])
                acc_total += ok
                fa += not ok
            else:
                esc += 1
                fe += pool_correct
                ok = _passed(r["final_verifier_hidden"])
                acc_total += ok
                esc_ok += ok
                if r.get("selector_usage"):
                    esc_synth_cost += _usage_cost(r["selector_usage"])
    n_seeds = len(seed_recs)
    return {
        "n": N, "oracle": oracle_n / N,
        "accept_rate": accepts / N, "accepts": accepts,
        "accept_precision": (accepts - fa) / accepts if accepts else float("nan"),
        "accept_precision_ci95": list(wilson(accepts - fa, accepts)),
        "false_accepts": fa, "false_accept_rate_of_accepts": fa / accepts if accepts else float("nan"),
        "escalations": esc, "escalation_rate": esc / N,
        "false_escalations": fe,
        "false_escalation_share_of_esc": fe / esc if esc else float("nan"),
        "false_escalation_ci95": list(wilson(fe, esc)) if esc else [float("nan")] * 2,
        "esc_subset_synth_acc": esc_ok / esc if esc else float("nan"),
        "router_acc": acc_total / N,
        "router_acc_ci95": list(wilson(acc_total, N)),
        "candidate_raw_precision": cand_pub_hid / cand_pub if cand_pub else float("nan"),
        "wasted_synth_dollars_per_run": esc_synth_cost / n_seeds * (fe / esc) if esc else 0.0,
    }


def vf_gate(bench: str, tag: str) -> dict | None:
    p = Path(f"reports/vf_live_{bench}{tag}_instances.jsonl")
    if not p.exists() and bench == "humaneval" and tag == "":
        p = Path("reports/vf_live_instances.jsonl")
    if not p.exists():
        return None
    rows = [json.loads(ln) for ln in p.read_text().splitlines()]
    N = len(rows)
    n_seeds = len({r["seed"] for r in rows})
    acc = [r for r in rows if r["accepted"]]
    esc = [r for r in rows if r["big_call"]]
    fa = sum(r["false_accept"] for r in rows)
    fe = sum(1 for r in esc if r["oracle"])
    return {
        "n": N, "oracle": sum(r["oracle"] for r in rows) / N,
        "accept_rate": len(acc) / N, "accepts": len(acc),
        "accept_precision": (len(acc) - fa) / len(acc) if acc else float("nan"),
        "accept_precision_ci95": list(wilson(len(acc) - fa, len(acc))),
        "false_accepts": fa, "false_accept_rate_of_accepts": fa / len(acc) if acc else float("nan"),
        "escalations": len(esc), "escalation_rate": len(esc) / N,
        "false_escalations": fe,
        "false_escalation_share_of_esc": fe / len(esc) if esc else float("nan"),
        "false_escalation_ci95": list(wilson(fe, len(esc))) if esc else [float("nan")] * 2,
        "esc_subset_synth_acc": sum(r["hidden_pass"] for r in esc) / len(esc) if esc else float("nan"),
        "router_acc": sum(r["hidden_pass"] for r in rows) / N,
        "router_acc_ci95": list(wilson(sum(r["hidden_pass"] for r in rows), N)),
        "wasted_synth_dollars_per_run": sum(r["synth_cost"] for r in esc if r["oracle"]) / n_seeds,
    }


# ---------------------------------------------------------------- 4/5. latency + verifier
def _iso(ts: str) -> datetime:
    return datetime.fromisoformat(ts.replace("Z", "+00:00"))


def _pct(sorted_vals, q):
    if not sorted_vals:
        return float("nan")
    i = min(len(sorted_vals) - 1, int(q * len(sorted_vals)))
    return sorted_vals[i]


def latency_and_verifier(groups) -> dict:
    out = {}
    for (bench, pipeline, explorer), seed_recs in groups.items():
        wall, serve, pub_v, hid_v, fin_v = [], [], [], [], []
        for _s, recs in seed_recs.items():
            for r in recs:
                try:
                    w = (_iso(r["ended_at"]) - _iso(r["started_at"])).total_seconds()
                except Exception:
                    continue
                pv = sum((a.get("verifier_public") or {}).get("elapsed_s", 0.0) for a in r["attempts"])
                hv = sum((a.get("verifier_hidden") or {}).get("elapsed_s", 0.0) for a in r["attempts"])
                fv = (r.get("final_verifier_hidden") or {}).get("elapsed_s", 0.0)
                wall.append(w)
                serve.append(max(0.0, w - hv - fv))  # hidden verification is offline scoring only
                pub_v.append(pv)
                hid_v.append(hv + fv)
        for lst in (wall, serve, pub_v, hid_v):
            lst.sort()
        key = f"{bench}::{pipeline}" + (f"::{explorer}" if pipeline == "pipeline" else "")
        mean = lambda v: sum(v) / len(v) if v else float("nan")
        out[key] = {
            "wall_median_s": _pct(wall, 0.5), "wall_p95_s": _pct(wall, 0.95), "wall_mean_s": mean(wall),
            "serving_median_s": _pct(serve, 0.5), "serving_p95_s": _pct(serve, 0.95), "serving_mean_s": mean(serve),
            "public_verify_mean_s": mean(pub_v),
            "hidden_scoring_mean_s": mean(hid_v),
            "public_verify_share_of_serving": mean(pub_v) / mean(serve) if serve else float("nan"),
        }
    # concurrency note from one manifest
    m = sorted(glob.glob("runs/pipeline-humaneval-*-s1337/manifest.json"))
    workers = None
    if m:
        snap = json.loads(Path(m[0]).read_text()).get("config_snapshot", {})
        txt = json.dumps(snap)
        mt = re.search(r'"(?:workers|max_workers|concurrency|parallel[^"]*)":\s*(\d+)', txt)
        workers = int(mt.group(1)) if mt else None
    out["_workers_per_run"] = workers
    return out


# ---------------------------------------------------------------- 6. failure modes
def _mode(f: dict) -> str:
    """Taxonomy over the driver's faithful (error_type, error_message) pairs.
    A RuntimeError whose message is a traceback is the runner's whole-script
    crash path (the candidate failed at definition time), not a raised
    RuntimeError inside a test."""
    et = f.get("error_type") or "AssertionError"
    msg = f.get("error_message") or ""
    if et == "EmptyCode":
        return "no parseable code"
    if et in ("Timeout", "TimeoutError"):
        return "timeout"
    if et == "RuntimeError" and msg.lstrip().startswith("Traceback"):
        return "definition-time crash"
    if et == "AssertionError":
        return "wrong output (assert)"
    return et


def failure_modes(groups) -> dict:
    out = {}
    for (bench, pipeline, explorer), seed_recs in groups.items():
        if pipeline == "baseline":
            continue
        per_problem, corpus = [], Counter()
        for _s, recs in seed_recs.items():
            for r in recs:
                kinds = set()
                for a in r["attempts"]:
                    vp = a.get("verifier_public") or {}
                    attempt_kinds = {_mode(f) for f in vp.get("failures") or []}
                    kinds |= attempt_kinds
                    corpus.update(attempt_kinds)  # one count per failing attempt-mode
                if kinds:
                    per_problem.append(len(kinds))
        key = f"{bench}::{pipeline}" + (f"::{explorer}" if pipeline == "pipeline" else "")
        out[key] = {
            "problems_with_failures": len(per_problem),
            "mean_distinct_error_types": sum(per_problem) / len(per_problem) if per_problem else 0.0,
            "max_distinct_error_types": max(per_problem) if per_problem else 0,
            "top_error_types": corpus.most_common(8),
        }
    return out


# ---------------------------------------------------------------- 7. writer asserts
def writer_asserts() -> dict:
    tags = {"3b": "Qwen_Qwen2.5-Coder-3B-Instruct", "7b": "Qwen_Qwen2.5-Coder-7B-Instruct",
            "32b": "Qwen_Qwen2.5-Coder-32B-Instruct", "oss20b": "openai_gpt-oss-20b",
            "oss120b": "openai_gpt-oss-120b"}
    out = {}
    for tag, sub in tags.items():
        files = sorted(Path(f"runs/gentests/{sub}").glob("*.json"))
        total = sum(len(json.loads(f.read_text())["asserts"]) for f in files)
        log = Path(f"reports/gentest_router_{tag}.log").read_text()
        dropped = int(re.search(r"dropped (\d+) wrong asserts", log).group(1))
        acc = float(re.search(
            r"RAW \(no filter\), skip if top passes ALL\s+acc=([\d.]+)", log).group(1))
        out[tag] = {
            "total_asserts": total, "wrong_asserts": dropped,
            "wrong_rate": dropped / total, "wrong_rate_ci95": list(wilson(dropped, total)),
            "router_acc": acc, "router_acc_ci95": list(wilson(round(acc * 489), 489)),
        }
    return out


def main() -> None:
    groups = discover()
    res: dict = {}
    print("[1/6] per-condition cluster-bootstrap CIs ...")
    res["condition_ci"] = condition_cis(groups)
    for k, v in sorted(res["condition_ci"].items()):
        print(f"  {k:<60} {v['pass_pooled']:.4f}  CI[{v['ci95'][0]:.4f},{v['ci95'][1]:.4f}]")

    print("[2/6] gate-error decomposition ...")
    gates = {}
    for exp, lab in [("Qwen/Qwen2.5-Coder-3B-Instruct", "native 3B (MBPP)"),
                     ("Qwen/Qwen2.5-Coder-7B-Instruct", "native 7B (MBPP)")]:
        sr = next((sr for (b, p, e), sr in groups.items()
                   if b == "mbpp" and p == "pipeline" and e == exp), None)
        if sr:
            gates[lab] = native_gate(sr)
    # HumanEval native gate (the smoke-signal failure case, for the figure)
    sr_he = next((sr for (b, p, e), sr in groups.items()
                  if b == "humaneval" and p == "pipeline"), None)
    if sr_he:
        gates["native 3B (HumanEval)"] = native_gate(sr_he)
    for bench, tag, lab in [("humaneval", "", "VF 3B (HumanEval)"),
                            ("humaneval", "_7b", "VF 7B (HumanEval)"),
                            ("mbpp", "", "VF 3B (MBPP)"),
                            ("mbpp", "_7b", "VF 7B (MBPP)")]:
        g = vf_gate(bench, tag)
        if g and g["n"] == FULL[bench] * 3:
            gates[lab] = g
    res["gates"] = gates
    for k, g in gates.items():
        print(f"  {k:<24} acc={g['router_acc']:.4f} accept={g['accept_rate']*100:5.1f}% "
              f"prec={g['accept_precision']:.4f} FA={g['false_accepts']:<3d} "
              f"esc={g['escalation_rate']*100:5.1f}% FE={g['false_escalations']:<3d} "
              f"s_esc={g['esc_subset_synth_acc']:.4f}")

    print("[3/6] signal x explorer boundary constants ...")
    be = json.loads(Path("reports/break_even.json").read_text())
    n3, n7 = gates["native 3B (MBPP)"], gates["native 7B (MBPP)"]
    sbar = (n3["esc_subset_synth_acc"] * n3["escalations"] + n7["esc_subset_synth_acc"] * n7["escalations"]) / (
        n3["escalations"] + n7["escalations"])
    tau_star = (be["arms"]["native router, 3B (MBPP)"]["tau_star"] + be["arms"]["native router, 7B (MBPP)"]["tau_star"]) / 2
    kappa = ((n3["accept_rate"] / n3["oracle"]) + (n7["accept_rate"] / n7["oracle"])) / 2
    res["boundary"] = {
        "A_base_mbpp": be["baselines"]["mbpp"]["acc"], "A_base_humaneval": be["baselines"]["humaneval"]["acc"],
        "sbar_escalated_synth_acc": sbar, "tau_star_mean": tau_star, "kappa_accept_over_oracle": kappa,
        "points": {
            "HumanEval 3B": {"oracle": gates["native 3B (HumanEval)"]["oracle"],
                             "gate_precision": gates["native 3B (HumanEval)"]["accept_precision"],
                             "raw_candidate_precision": gates["native 3B (HumanEval)"]["candidate_raw_precision"]},
            "MBPP 3B": {"oracle": n3["oracle"], "gate_precision": n3["accept_precision"],
                        "raw_candidate_precision": n3["candidate_raw_precision"]},
            "MBPP 7B": {"oracle": n7["oracle"], "gate_precision": n7["accept_precision"],
                        "raw_candidate_precision": n7["candidate_raw_precision"]},
        },
    }
    print(f"  A_base(mbpp)={res['boundary']['A_base_mbpp']:.4f} sbar={sbar:.4f} "
          f"tau*={tau_star:.4f} kappa={kappa:.3f}")

    print("[4/6] latency + verifier overhead ...")
    res["latency"] = latency_and_verifier(groups)
    for k, v in sorted(res["latency"].items()):
        if k.startswith("_"):
            continue
        print(f"  {k:<60} wall med={v['wall_median_s']:6.2f}s p95={v['wall_p95_s']:7.2f}s | "
              f"serve med={v['serving_median_s']:6.2f}s | pubV={v['public_verify_mean_s']:5.2f}s "
              f"hidV={v['hidden_scoring_mean_s']:5.2f}s")
    print(f"  workers/run: {res['latency'].get('_workers_per_run')}")

    print("[5/6] failure modes ...")
    res["failure_modes"] = failure_modes(groups)
    for k, v in sorted(res["failure_modes"].items()):
        print(f"  {k:<60} mean distinct={v['mean_distinct_error_types']:.2f} "
              f"top={v['top_error_types'][:3]}")

    print("[6/6] writer assert denominators ...")
    res["writer_asserts"] = writer_asserts()
    for k, v in res["writer_asserts"].items():
        print(f"  {k:<8} wrong {v['wrong_asserts']}/{v['total_asserts']} = {100*v['wrong_rate']:.1f}% "
              f"CI[{100*v['wrong_rate_ci95'][0]:.1f},{100*v['wrong_rate_ci95'][1]:.1f}]")

    Path("reports/paper_revision_stats.json").write_text(json.dumps(res, indent=2))
    print("\n[wrote reports/paper_revision_stats.json]")


if __name__ == "__main__":
    main()
