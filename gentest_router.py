"""Offline generated-test routing replay (validates the memo's central R1 claim).

Question: on HumanEval, the logged public tests are output-blind smoke checks, so
routing on them fails (-3.3pp). If instead the SLM GENERATES assert-style tests
(with expected outputs), how discriminative is that signal, and what
accuracy/cost does a "skip the big model when confident" router achieve?

Anchors (verified from JSONL):
  always-synthesize (current pipeline) = 0.9305 @ 100% big-model calls
  selection oracle (best candidate hidden) = 0.8998
  ROUTER ceiling (skip-if-candidate-hidden-correct else synth) = 0.953 @ ~10% big
  naive smoke-test router = 0.8978 @ 58% big

This script:
  1. SLM-generates ~15 asserts per unique task_id (cached to runs/gentests/).
  2. Validates them against the canonical solution -> "validated" test pool
     (upper bound on generated-test quality). Also keeps "raw" pool (deployable).
  3. Runs every logged candidate against both pools (sandboxed).
  4. Measures signal quality (does "passes all generated tests" predict hidden pass?)
     and simulates router variants -> accuracy, big-call %, total cost vs anchor/baseline.

Run: uv run python gentest_router.py
     uv run python gentest_router.py --regen     # re-generate tests
     uv run python gentest_router.py --k 20       # request 20 tests/problem
"""
from __future__ import annotations

import argparse
import ast
import glob
import hashlib
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from chain_action_search.benchmarks.humaneval import HumanEvalAdapter
from chain_action_search.config import load_config
from chain_action_search.llm.client import LLMClient
from chain_action_search.types import TestCase, TestSuite
from chain_action_search.verifier.runner import verify

GENTEST_DIR = Path("runs/gentests")
PRICE = {
    "Qwen/Qwen2.5-Coder-3B-Instruct": {"in": 0.01 / 1e6, "out": 0.03 / 1e6},
    "Qwen/Qwen2.5-Coder-7B-Instruct": {"in": 0.01 / 1e6, "out": 0.03 / 1e6},
    "Qwen/Qwen2.5-Coder-32B-Instruct": {"in": 0.06 / 1e6, "out": 0.20 / 1e6},
    "openai/gpt-oss-20b": {"in": 0.05 / 1e6, "out": 0.20 / 1e6},
    "openai/gpt-oss-120b": {"in": 0.10 / 1e6, "out": 0.40 / 1e6},
}


# ---------------------------------------------------------------- data loading
def load_pipeline_records() -> list[dict]:
    recs = []
    for f in sorted(glob.glob("runs/pipeline-*-s133*/problems.jsonl")):
        lines = Path(f).read_text().splitlines()
        if len(lines) != 163:
            continue
        recs.extend(json.loads(ln) for ln in lines)
    return recs


def is_pass(v) -> bool:
    return bool(v) and v.get("status") == "pass" and v.get("passed") == v.get("total") and (v.get("total") or 0) > 0


# ---------------------------------------------------------------- test generation
TESTGEN_SYS = (
    "You are a meticulous Python testing expert. Given a function specification, "
    "you write diverse, CORRECT input/output examples as Python assert statements."
)


def testgen_user(problem, k: int) -> str:
    return (
        f"{problem.prompt}\n\n"
        f"Write {k} diverse, correct test cases for the function "
        f"`{problem.entry_point}` as Python assert statements of EXACTLY the form:\n"
        f"assert {problem.entry_point}(<args>) == <expected_output>\n\n"
        f"Cover normal cases and edge cases. Each assert must be on its own line and "
        f"must be a concrete value you are confident is correct. Output ONLY the assert "
        f"statements inside a single ```python code block. Do NOT redefine the function."
    )


_ASSERT_LINE = re.compile(r"^\s*assert\s+.+", re.MULTILINE)


def parse_asserts(text: str, entry_point: str) -> list[str]:
    block = text
    m = re.search(r"```(?:python)?\n(.*?)```", text, re.DOTALL)
    if m:
        block = m.group(1)
    out, seen = [], set()
    for line in block.splitlines():
        line = line.strip()
        if not line.startswith("assert"):
            continue
        # must syntactically parse and mention the entry point
        try:
            ast.parse(line)
        except SyntaxError:
            continue
        if entry_point not in line:
            continue
        if line not in seen:
            seen.add(line)
            out.append(line)
    return out


def generate_tests(problems: dict, client: LLMClient, slm: str, k: int, regen: bool) -> dict[str, list[str]]:
    subdir = GENTEST_DIR / slm.replace("/", "_")
    subdir.mkdir(parents=True, exist_ok=True)
    result: dict[str, list[str]] = {}

    def gen_one(task_id: str):
        safe = task_id.replace("/", "_")
        path = subdir / f"{safe}.json"
        if path.exists() and not regen:
            cached = json.loads(path.read_text())["asserts"]
            if cached:
                return task_id, cached
            # empty cache = truncated generation (reasoning ate the token cap) -> regenerate
        problem = problems[task_id]
        content, usage = client.complete(
            model=slm,
            messages=[
                {"role": "system", "content": TESTGEN_SYS},
                {"role": "user", "content": testgen_user(problem, k)},
            ],
            temperature=0.4,
            max_tokens=8192,  # reasoning writers (gpt-oss-*) spend tokens thinking before the asserts
            seed=20260602,
        )
        asserts = parse_asserts(content, problem.entry_point)
        path.write_text(json.dumps({
            "task_id": task_id,
            "asserts": asserts,
            "raw": content,
            "prompt_tokens": usage.prompt_tokens,
            "completion_tokens": usage.completion_tokens,
        }, indent=2))
        return task_id, asserts

    task_ids = sorted(problems.keys())
    with ThreadPoolExecutor(max_workers=8) as ex:
        for task_id, asserts in ex.map(gen_one, task_ids):
            result[task_id] = asserts
    return result


# ---------------------------------------------------------------- verification
def suite_from_asserts(asserts: list[str]) -> TestSuite:
    cases = [TestCase(name=f"gen_{i}", kind="assert", driver_snippet=a, is_public=False)
             for i, a in enumerate(asserts)]
    return TestSuite(public=[], hidden=cases, setup_code="")


def run_against(code: str, asserts: list[str], sandbox_cfg, entry_point: str) -> list[bool]:
    """Return per-assert pass booleans for `code` against `asserts`."""
    if not asserts or not code.strip():
        return [False] * len(asserts)
    suite = suite_from_asserts(asserts)
    res = verify(code, suite, public_only=False, sandbox_cfg=sandbox_cfg, entry_point=entry_point)
    by = {f.test_name for f in res.failures}
    return [f"gen_{i}" not in by for i in range(len(asserts))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--regen", action="store_true")
    ap.add_argument("--k", type=int, default=15)
    ap.add_argument("--testgen-model", default=None,
                    help="model that WRITES the tests (default: explorer 3B). "
                         "Use a stronger cheap model to test the deployable correctness gap.")
    args = ap.parse_args()

    cfg = load_config("configs/experiments/pipeline.yaml")
    client = LLMClient(cfg.base_url, cfg.api_key, timeout_s=120.0, max_concurrency=8)
    slm = args.testgen_model or cfg.explorer.model

    adapter = HumanEvalAdapter()
    adapter.load(cfg.benchmarks.humaneval.snapshot_dir)
    problems = {p.task_id: p for p in adapter}

    recs = load_pipeline_records()
    task_ids_used = sorted({r["task_id"] for r in recs})
    print(f"pipeline instances: {len(recs)}  unique problems: {len(task_ids_used)}")

    # 1. generate tests
    print(f"\n[1/4] generating ~{args.k} asserts per problem (SLM={slm}) ...")
    gen = generate_tests({t: problems[t] for t in task_ids_used}, client, slm, args.k, args.regen)
    n_asserts = [len(v) for v in gen.values()]
    testgen_cost = 0.0
    gen_subdir = GENTEST_DIR / slm.replace("/", "_")
    pr = PRICE.get(slm, {"in": 0.0, "out": 0.0})
    for t in task_ids_used:
        d = json.loads((gen_subdir / f"{t.replace('/', '_')}.json").read_text())
        testgen_cost += d["prompt_tokens"] * pr["in"] + d["completion_tokens"] * pr["out"]
    print(f"      asserts/problem: mean={sum(n_asserts)/len(n_asserts):.1f} "
          f"min={min(n_asserts)} max={max(n_asserts)}  testgen_cost(489-equiv)=${testgen_cost*3:.4f}")

    # 2. validate against canonical -> validated pool
    print("[2/4] validating generated tests against canonical solution ...")
    validated: dict[str, list[str]] = {}
    for t in task_ids_used:
        p = problems[t]
        canon_code = (p.prompt + (p.canonical_solution or ""))
        passes = run_against(canon_code, gen[t], cfg.sandbox, p.entry_point)
        validated[t] = [a for a, ok in zip(gen[t], passes) if ok]
    n_valid = [len(v) for v in validated.values()]
    n_dropped = sum(len(gen[t]) for t in task_ids_used) - sum(n_valid)
    print(f"      validated asserts/problem: mean={sum(n_valid)/len(n_valid):.1f} "
          f"min={min(n_valid)} max={max(n_valid)}  dropped {n_dropped} wrong asserts "
          f"({n_dropped/max(1,sum(len(gen[t]) for t in task_ids_used))*100:.1f}%)")

    # 3. run every logged candidate against raw + validated pools (cached by code hash)
    print("[3/4] running logged candidates against generated tests ...")
    cache: dict[tuple, tuple] = {}

    def eval_candidate(task_id: str, code: str):
        key = (task_id, hashlib.md5(code.encode()).hexdigest())
        if key in cache:
            return cache[key]
        p = problems[task_id]
        raw_pass = run_against(code, gen[task_id], cfg.sandbox, p.entry_point)
        val_pass = run_against(code, validated[task_id], cfg.sandbox, p.entry_point)
        cache[key] = (raw_pass, val_pass)
        return cache[key]

    # pre-warm cache in parallel over unique (task_id, code)
    uniq = {}
    for r in recs:
        for a in r["attempts"]:
            uniq[(r["task_id"], a["code"])] = (r["task_id"], a["code"])
    with ThreadPoolExecutor(max_workers=8) as ex:
        list(ex.map(lambda kv: eval_candidate(kv[0], kv[1]), uniq.values()))

    # 4. build per-instance signal and simulate routers
    print("[4/4] simulating routers ...\n")

    # selector cost per instance (logged)
    def selector_cost(r) -> float:
        u = r.get("selector_usage")
        if not u:
            return 0.0
        return u["prompt_tokens"] * PRICE[u["model"]]["in"] + u["completion_tokens"] * PRICE[u["model"]]["out"]

    def explore_cost(r) -> float:
        c = 0.0
        for a in r["attempts"]:
            u = a["usage"]
            c += u["prompt_tokens"] * PRICE[u["model"]]["in"] + u["completion_tokens"] * PRICE[u["model"]]["out"]
        return c

    N = len(recs)
    anchor_pass = sum(1 for r in recs if is_pass(r["final_verifier_hidden"]))
    oracle = sum(1 for r in recs if any(is_pass(a.get("verifier_hidden")) for a in r["attempts"]))
    testgen_per_inst = testgen_cost / len(task_ids_used)  # amortize gen once/problem across its instances

    # ---- signal quality: does "passes all validated gen tests" predict hidden pass? ----
    tp = fp = fn = tn = 0
    for r in recs:
        for a in r["attempts"]:
            _, valp = eval_candidate(r["task_id"], a["code"])
            predicted_correct = len(valp) > 0 and all(valp)   # passes ALL validated gen tests
            actually_correct = is_pass(a.get("verifier_hidden"))
            if predicted_correct and actually_correct:
                tp += 1
            elif predicted_correct and not actually_correct:
                fp += 1
            elif not predicted_correct and actually_correct:
                fn += 1
            else:
                tn += 1
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    print("SIGNAL QUALITY — predictor: candidate passes ALL canonical-validated generated tests")
    print(f"  precision={prec:.3f} (of candidates flagged correct, {prec*100:.1f}% truly pass hidden) "
          f"<- false-confidence = {(1-prec)*100:.1f}%")
    print(f"  recall={rec:.3f}   tp={tp} fp={fp} fn={fn} tn={tn}\n")

    # ---- router simulation ----
    def consensus_kept(r):
        """DEPLOYABLE filter (no canonical): keep a raw generated test only if a
        majority of this problem's candidates satisfy it -> proxy for 'the SLM's
        expected value is correct' (CodeT-style cross-candidate agreement)."""
        vecs = [eval_candidate(r["task_id"], a["code"])[0] for a in r["attempts"]]
        n = len(vecs)
        L = len(gen[r["task_id"]])
        thr = max(2, (n + 1) // 2)
        return [i for i in range(L) if sum(1 for v in vecs if i < len(v) and v[i]) >= thr]

    def rank(r, pool: str):
        """Rank candidates by (gen-tests passed desc, attempt_index asc)."""
        kept = consensus_kept(r) if pool == "consensus" else None
        scored = []
        for a in r["attempts"]:
            rawp, valp = eval_candidate(r["task_id"], a["code"])
            if pool == "validated":
                v = valp
            elif pool == "consensus":
                v = [rawp[i] for i in kept] if kept else []
            else:
                v = rawp
            n_pass = sum(v)
            n_tot = len(v)
            scored.append((-(n_pass), a["attempt_index"], a, n_pass, n_tot))
        scored.sort(key=lambda x: (x[0], x[1]))
        return scored

    def simulate(pool: str, require_all: bool, min_consensus: int, label: str):
        correct = 0
        big_calls = 0
        total_cost = 0.0
        good_skip = bad_skip = 0
        for r in recs:
            scored = rank(r, pool)
            top = scored[0]
            _, _, top_a, top_pass, top_tot = top
            # consensus: how many candidates pass ALL gen tests in this pool
            n_pass_all = sum(1 for s in scored if s[4] > 0 and s[3] == s[4])
            confident = (top_tot > 0 and (top_pass == top_tot if require_all else True)
                         and n_pass_all >= min_consensus)
            cost = explore_cost(r) + testgen_per_inst
            if confident:
                # SKIP big model: accept top candidate, judged on its hidden result
                ok = is_pass(top_a.get("verifier_hidden"))
                correct += int(ok)
                good_skip += int(ok)
                bad_skip += int(not ok)
            else:
                big_calls += 1
                cost += selector_cost(r)
                correct += int(is_pass(r["final_verifier_hidden"]))
            total_cost += cost
        acc = correct / N
        bigf = big_calls / N
        print(f"  {label:<46} acc={acc:.4f} ({(acc-anchor_pass/N)*100:+.2f}pp) "
              f"big={bigf*100:4.1f}%  cost/run=${total_cost/3:.4f}  "
              f"skips: good={good_skip} bad={bad_skip}")
        return acc, bigf, total_cost

    print("ROUTER VARIANTS  (anchor always-synth acc=%.4f cost/run=$%.4f | baseline acc=0.9120 cost/run=$0.0387)"
          % (anchor_pass / N, (sum(explore_cost(r) + selector_cost(r) for r in recs) + testgen_cost * 0) / 3))
    print(f"  [oracle ceiling skip-if-hidden-correct ≈ 0.953 @ ~10% big | selection-oracle={oracle/N:.4f}]\n")
    print("  -- canonical-validated pool (UPPER BOUND; needs reference solution) --")
    simulate("validated", True, 1, "validated, skip if top passes ALL")
    simulate("validated", True, 2, "validated, skip if >=2 pass ALL")
    simulate("validated", True, 3, "validated, skip if >=3 pass ALL")
    print("  -- consensus-filtered pool (DEPLOYABLE; no reference solution) --")
    simulate("consensus", True, 1, "consensus-filtered, skip if top passes ALL")
    simulate("consensus", True, 2, "consensus-filtered, skip if >=2 pass ALL")
    print("  -- raw pool (DEPLOYABLE, no filter) --")
    simulate("raw", True, 1, "RAW (no filter), skip if top passes ALL")
    simulate("raw", True, 2, "RAW (no filter), skip if >=2 pass ALL")

    # save machine-readable summary
    out = {
        "n_instances": N,
        "anchor_acc": anchor_pass / N,
        "selection_oracle": oracle / N,
        "signal_precision": prec,
        "signal_recall": rec,
        "testgen_cost_run": testgen_cost,
        "asserts_per_problem_mean": sum(n_asserts) / len(n_asserts),
        "validated_per_problem_mean": sum(n_valid) / len(n_valid),
    }
    Path("reports/gentest_router_summary.json").write_text(json.dumps(out, indent=2))
    print("\nwrote reports/gentest_router_summary.json")


if __name__ == "__main__":
    main()
