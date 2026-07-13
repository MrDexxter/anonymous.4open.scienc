#!/usr/bin/env python3
"""Offline EvalPlus (HumanEval+/MBPP+) re-evaluation of already-generated programs.

The thesis's #1 stated next experiment (§9) is EvalPlus: harder hidden tests that
de-saturate the benchmark and restore statistical power. Because every run logs the
final program AND every candidate's code (`final_code`, `attempts[i].code`), we can run
this experiment *entirely offline* — no Nscale credit — by re-scoring the stored
programs against EvalPlus's expanded test oracle.

This is a MEASUREMENT-ONLY intervention: the pipelines already made all their decisions
at run time using the (unchanged) public signal. We only swap the *hidden* oracle used to
measure pass@1, exactly the counterfactual "would the cascade still match baseline under a
stronger hidden-test oracle?". We use EvalPlus's own `check_correctness` so the resulting
HumanEval+/MBPP+ numbers are directly comparable to the published literature.

Outputs:
  reports/evalplus_results.json      — per-condition base/plus pass@1 (per-seed + mean±SE),
                                        plus-oracle, fixed/broke under plus, coverage.
  reports/evalplus_instances.jsonl   — one row per (bench, condition, seed, task): the
                                        base/plus/project-hidden pass flags. Feeds the stats layer.

    uv run python evalplus_eval.py            # full re-eval (writes both files)
    uv run python evalplus_eval.py --no-candidates   # skip candidate/oracle eval (faster)
"""
from __future__ import annotations

import json
import math
import os
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

# Ensure EvalPlus's dataset downloader can verify TLS on macOS framework Python.
try:
    import certifi
    os.environ.setdefault("SSL_CERT_FILE", certifi.where())
    os.environ.setdefault("REQUESTS_CA_BUNDLE", certifi.where())
except Exception:
    pass

import multiprocessing

from evalplus.data import (
    get_human_eval_plus,
    get_human_eval_plus_hash,
    get_mbpp_plus,
    get_mbpp_plus_hash,
)
from evalplus.eval import PASS
from evalplus.evaluate import (
    MBPP_OUTPUT_NOT_NONE_TASKS,
    check_correctness,
    get_groundtruth,
)

sys.path.insert(0, str(Path(__file__).parent))
from final_results import FULL, condition_label, discover  # noqa: E402


def _se(xs: list[float]) -> float:
    n = len(xs)
    if n < 2:
        return 0.0
    m = sum(xs) / n
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (n * (n - 1)))


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else float("nan")


def load_dataset(bench: str):
    if bench == "humaneval":
        problems = get_human_eval_plus()
        h = get_human_eval_plus_hash()
        expected = get_groundtruth(problems, h, [])
    elif bench == "mbpp":
        problems = get_mbpp_plus()
        h = get_mbpp_plus_hash()
        expected = get_groundtruth(problems, h, MBPP_OUTPUT_NOT_NONE_TASKS)
    else:
        raise ValueError(bench)
    return problems, expected


def ep_task_id(bench: str, task_id: str) -> str:
    """Map a project task_id to the EvalPlus task_id."""
    if bench == "humaneval":
        return task_id  # already 'HumanEval/0'
    return f"Mbpp/{task_id}"  # sanitized id -> 'Mbpp/12'


def _status_pass(ret_side) -> bool:
    """check_correctness returns {'base': (status, details), 'plus': (...)}; pass iff status==PASS."""
    return bool(ret_side) and ret_side[0] == PASS


# ---- Worker-process state: load each benchmark's heavy dataset + groundtruth ONCE per worker,
#      so each task only ships (bench, task_id, code) across the pool boundary (not the 999-input
#      problem dict). This is the difference between minutes and a stuck submission queue. ----
_WORKER: dict = {}


def _init_worker(benches: list[str]) -> None:
    try:
        import certifi
        os.environ.setdefault("SSL_CERT_FILE", certifi.where())
        os.environ.setdefault("REQUESTS_CA_BUNDLE", certifi.where())
    except Exception:
        pass
    for b in benches:
        _WORKER[b] = load_dataset(b)


def _check_one(args):
    """args = (bench, ep_tid, code, wid) -> (wid, base_pass, plus_pass)."""
    bench, ep_tid, code, wid = args
    problems, expected = _WORKER[bench]
    try:
        ret = check_correctness(
            bench, 0, problems[ep_tid], code, expected[ep_tid],
            False, True, wid, 1.0, 4.0,
        )
        return wid, _status_pass(ret.get("base")), _status_pass(ret.get("plus"))
    except Exception:
        return wid, False, False


def main() -> None:
    no_candidates = "--no-candidates" in sys.argv
    groups = discover()  # {(bench, pipeline, explorer): {seed: [records]}}

    # Cache datasets/groundtruth per benchmark.
    datasets: dict[str, tuple] = {}
    for (bench, _p, _e) in groups:
        if bench not in datasets:
            print(f"[load] {bench} EvalPlus dataset + groundtruth ...", flush=True)
            datasets[bench] = load_dataset(bench)

    # ---- Build the work list (dedup identical code per (bench, task) to save compute) ----
    # work item id -> (bench, task_id_ep, code). We submit one check per unique code/task.
    uniq: dict[tuple, str] = {}          # (bench, ep_tid, code) -> work_id
    work: dict[str, tuple] = {}          # work_id -> (bench, ep_tid, code)
    # references back: each (condition_key, seed, project_task) needs final + candidate work_ids
    finals: list[tuple] = []             # (ckey, seed, project_task, ep_tid, in_plus, work_id, project_hidden_pass)
    cands: dict[tuple, list[str]] = defaultdict(list)  # (ckey, seed, project_task) -> [work_id,...]

    def register(bench: str, ep_tid: str, code: str) -> str:
        key = (bench, ep_tid, code)
        if key in uniq:
            return uniq[key]
        wid = f"w{len(work)}"
        uniq[key] = wid
        work[wid] = (bench, ep_tid, code)
        return wid

    for (bench, pipeline, explorer), seed_recs in groups.items():
        ckey = (bench, pipeline, explorer)
        problems, _exp = datasets[bench]
        for seed, recs in seed_recs.items():
            for r in recs:
                ptid = r["task_id"]
                ep_tid = ep_task_id(bench, ptid)
                in_plus = ep_tid in problems
                proj_hidden = (r.get("final_verifier_hidden") or {}).get("status") == "pass"
                if in_plus:
                    wid = register(bench, ep_tid, r.get("final_code") or "")
                else:
                    wid = None
                finals.append((ckey, seed, ptid, ep_tid, in_plus, wid, proj_hidden))
                if not no_candidates and in_plus:
                    for a in r.get("attempts", []):
                        cwid = register(bench, ep_tid, a.get("code") or "")
                        cands[(ckey, seed, ptid)].append(cwid)

    print(f"[work] {len(work)} unique (task, code) checks across {len(finals)} final instances", flush=True)

    # ---- Run all unique checks via ProcessPoolExecutor with a per-worker dataset initializer ----
    # Checks are dominated by grandchild process spawn (macOS spawn re-imports), so they are
    # IO/spawn-bound, not CPU-bound. Override worker count via env.
    #
    # HARDENING (the prior ex.map(chunksize=8) version stalled at ~1500/20780): EvalPlus's
    # check_correctness spawns its OWN timed subprocess, but on macOS a pathological program
    # (tight infinite loop, signal-swallowing C extension) can leave a worker wedged. With the
    # ORDERED ex.map iterator, one wedged check blocks every later result from being collected —
    # progress freezes even though most checks finished. Fix: submit individual futures and drain
    # with as_completed under a GLOBAL DEADLINE; any future not done by the deadline is recorded
    # as (False, False) so aggregation always completes. A wedged worker costs that one check, not
    # the whole run. Per-check time limits (the 1.0/4.0 args in _check_one) still bound the common case.
    from concurrent.futures import as_completed

    _cpu = multiprocessing.cpu_count() or 4
    n_workers = int(os.environ.get("CAS_EVAL_WORKERS", min(12, max(2, _cpu - 2))))
    deadline_s = float(os.environ.get("CAS_EVAL_DEADLINE_S", 1800))  # global wall budget for all checks
    verdict: dict[str, dict] = {}  # work_id -> {"base": bool, "plus": bool}
    benches = sorted(datasets)
    tasks = [(work[wid][0], work[wid][1], work[wid][2], wid) for wid in work]  # (bench, ep_tid, code, wid)

    done = 0
    total = len(tasks)
    import time as _time
    t0 = _time.monotonic()
    ex = ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker, initargs=(benches,))
    try:
        fut_to_wid = {ex.submit(_check_one, t): t[3] for t in tasks}
        pending = set(fut_to_wid)
        try:
            for fut in as_completed(fut_to_wid, timeout=deadline_s):
                wid = fut_to_wid[fut]
                pending.discard(fut)
                try:
                    _wid, base_pass, plus_pass = fut.result(timeout=0)
                    verdict[wid] = {"base": bool(base_pass), "plus": bool(plus_pass)}
                except Exception:
                    verdict[wid] = {"base": False, "plus": False}
                done += 1
                if done % 500 == 0 or done == total:
                    print(f"  [{done}/{total}] checks done ({_time.monotonic()-t0:.0f}s)", flush=True)
        except TimeoutError:
            pass
        # Anything still unfinished at the deadline → conservative fail, so aggregation completes.
        n_timed_out = 0
        for fut in pending:
            wid = fut_to_wid[fut]
            if wid not in verdict:
                verdict[wid] = {"base": False, "plus": False}
                n_timed_out += 1
        if n_timed_out:
            print(f"  [warn] {n_timed_out}/{total} checks unfinished at {deadline_s:.0f}s deadline "
                  f"→ recorded as fail (conservative)", flush=True)
    finally:
        # Do not wait on wedged workers — kill the pool hard so the script can exit.
        ex.shutdown(wait=False, cancel_futures=True)

    # ---- Aggregate per condition ----
    # condition -> seed -> list of instance rows
    per: dict[tuple, dict[int, list]] = defaultdict(lambda: defaultdict(list))
    instances_out = []
    for (ckey, seed, ptid, ep_tid, in_plus, wid, proj_hidden) in finals:
        bench, pipeline, explorer = ckey
        row = {
            "benchmark": bench,
            "pipeline": pipeline,
            "explorer": explorer,
            "label": condition_label(pipeline, explorer),
            "seed": seed,
            "task_id": ptid,
            "in_plus": in_plus,
            "project_hidden_pass": bool(proj_hidden),
        }
        if in_plus and wid in verdict:
            row["base_pass"] = verdict[wid]["base"]
            row["plus_pass"] = verdict[wid]["plus"]
        else:
            row["base_pass"] = None
            row["plus_pass"] = None
        # candidate oracle under plus / base
        ck = (ckey, seed, ptid)
        if not no_candidates and ck in cands:
            cwids = cands[ck]
            row["oracle_plus"] = any(verdict.get(w, {}).get("plus") for w in cwids)
            row["oracle_base"] = any(verdict.get(w, {}).get("base") for w in cwids)
        per[ckey][seed].append(row)
        instances_out.append(row)

    results: dict = {"conditions": {}, "pass_constant": PASS}
    for ckey, seed_rows in per.items():
        bench, pipeline, explorer = ckey
        label = condition_label(pipeline, explorer)
        seeds = sorted(seed_rows)
        plus_by_seed, base_by_seed = {}, {}
        cov = 0
        n_total = 0
        fixed_plus = broke_plus = oracle_plus_n = 0
        proj_vs_plus_drop = 0  # project_hidden pass but plus fail
        for s in seeds:
            rows = seed_rows[s]
            covered = [r for r in rows if r["in_plus"] and r["plus_pass"] is not None]
            cov += len(covered)
            n_total += len(rows)
            if covered:
                plus_by_seed[s] = sum(r["plus_pass"] for r in covered) / len(covered)
                base_by_seed[s] = sum(r["base_pass"] for r in covered) / len(covered)
            for r in covered:
                if "oracle_plus" in r:
                    oracle_plus_n += int(r["oracle_plus"])
                    fixed_plus += int(r["plus_pass"] and not r["oracle_plus"])
                    broke_plus += int(r["oracle_plus"] and not r["plus_pass"])
                proj_vs_plus_drop += int(r["project_hidden_pass"] and not r["plus_pass"])
        plus_vals = [plus_by_seed[s] for s in seeds if s in plus_by_seed]
        base_vals = [base_by_seed[s] for s in seeds if s in base_by_seed]
        results["conditions"][f"{bench}::{label}"] = {
            "benchmark": bench,
            "pipeline": pipeline,
            "explorer": explorer,
            "label": label,
            "seeds": seeds,
            "coverage_per_seed": cov // max(1, len(seeds)),
            "n_problems_total": n_total // max(1, len(seeds)),
            "plus_pass_per_seed": plus_by_seed,
            "base_pass_per_seed": base_by_seed,
            "plus_pass_mean": _mean(plus_vals),
            "plus_pass_se": _se(plus_vals),
            "base_pass_mean": _mean(base_vals),
            "base_pass_se": _se(base_vals),
            "oracle_plus": oracle_plus_n / max(1, cov) if not no_candidates else None,
            "fixed_plus": fixed_plus if not no_candidates else None,
            "broke_plus": broke_plus if not no_candidates else None,
            "project_hidden_pass_but_plus_fail": proj_vs_plus_drop,
        }

    Path("reports/evalplus_results.json").write_text(json.dumps(results, indent=2, default=str))
    with open("reports/evalplus_instances.jsonl", "w") as f:
        for row in instances_out:
            f.write(json.dumps(row, default=str) + "\n")

    # ---- Human-readable summary ----
    by_bench = defaultdict(list)
    for k, v in results["conditions"].items():
        by_bench[v["benchmark"]].append(v)
    for bench in sorted(by_bench):
        print(f"\n{'='*96}\n{bench.upper()}  — EvalPlus re-evaluation (coverage shown)\n{'='*96}")
        print(f"{'condition':<34}{'base+ pass@1':<18}{'PLUS pass@1':<18}{'oracle+':<10}{'fix+':<6}{'broke+':<7}cover")
        for v in sorted(by_bench[bench], key=lambda d: -d["plus_pass_mean"]):
            o = f"{v['oracle_plus']:.3f}" if v["oracle_plus"] is not None else "  -  "
            fx = v["fixed_plus"] if v["fixed_plus"] is not None else "-"
            bk = v["broke_plus"] if v["broke_plus"] is not None else "-"
            print(f"{v['label']:<34}{v['base_pass_mean']:.4f}±{v['base_pass_se']:.4f}    "
                  f"{v['plus_pass_mean']:.4f}±{v['plus_pass_se']:.4f}    {o:<8}{str(fx):<6}{str(bk):<7}"
                  f"{v['coverage_per_seed']}/{v['n_problems_total']}")
    print("\n[wrote reports/evalplus_results.json and reports/evalplus_instances.jsonl]")


if __name__ == "__main__":
    main()
