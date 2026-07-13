#!/usr/bin/env python3
"""Test-suite quality via mutation analysis (offline, $0, sandboxed execution only).

For every benchmark problem we mutate the canonical solution with single-edit
mutation operators (arithmetic/comparison/boolean operator swaps, integer
constant perturbation, boolean flips), then execute each mutant against every
test source for that problem in ONE sandbox run:

  HumanEval : smoke (public), hidden, and the five spec-only writer suites
              (Qwen 3B/7B/32B, gpt-oss-20b, gpt-oss-120b)
  MBPP      : public (first assert), hidden (rest), gpt-oss-120b VF suite

The canonical solution is executed first against the same combined suite; an
assert that fails the canonical is a WRONG assert and is excluded from the
"validated" scores (it would kill every mutant and the canonical alike).

Reported per (benchmark, source):
  * mutation score (validated): share of mutants killed by >=1 valid assert
  * mutation score (raw): same over all asserts including wrong ones
  * redundancy: share of valid asserts with zero marginal kill contribution
    (their kill set is covered by the union of the other asserts' kill sets)
  * greedy-minimal suite fraction: |greedy set cover of the suite kill set| / |suite|
  * unique failure signatures: distinct kill-set patterns per problem (mean)

Mutants that time out or crash the whole driver kill every source that has at
least one valid assert (the harness detects them); they are counted separately.

    uv run python mutation_quality.py [--limit N] [--mutants-per-problem K]

Writes reports/mutation_quality.json.
"""
from __future__ import annotations

import argparse
import ast
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

from chain_action_search.benchmarks.humaneval import HumanEvalAdapter
from chain_action_search.benchmarks.mbpp import MBPPAdapter
from chain_action_search.config import load_config
from chain_action_search.types import TestCase, TestSuite
from chain_action_search.verifier.runner import verify

RNG_SEED = 20260712

WRITERS_HE = {
    "vf_3b": "Qwen_Qwen2.5-Coder-3B-Instruct",
    "vf_7b": "Qwen_Qwen2.5-Coder-7B-Instruct",
    "vf_32b": "Qwen_Qwen2.5-Coder-32B-Instruct",
    "vf_oss20b": "openai_gpt-oss-20b",
    "vf_oss120b": "openai_gpt-oss-120b",
}


def _lcg(seed: int):
    state = seed & 0xFFFFFFFF
    while True:
        state = (1103515245 * state + 12345) & 0x7FFFFFFF
        yield state / 0x7FFFFFFF


# ---------------------------------------------------------------- mutants
_BINOP = {ast.Add: ast.Sub, ast.Sub: ast.Add, ast.Mult: ast.FloorDiv,
          ast.FloorDiv: ast.Mult, ast.Mod: ast.FloorDiv}
_CMP = {ast.Lt: ast.LtE, ast.LtE: ast.Lt, ast.Gt: ast.GtE, ast.GtE: ast.Gt,
        ast.Eq: ast.NotEq, ast.NotEq: ast.Eq}
_BOOL = {ast.And: ast.Or, ast.Or: ast.And}


def _sites(tree: ast.AST) -> list[tuple[int, str]]:
    out = []
    for i, node in enumerate(ast.walk(tree)):
        if isinstance(node, ast.BinOp) and type(node.op) in _BINOP:
            out.append((i, "binop"))
        elif isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in _CMP:
            out.append((i, "cmp"))
        elif isinstance(node, ast.BoolOp) and type(node.op) in _BOOL:
            out.append((i, "bool"))
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            out.append((i, "not"))
        elif isinstance(node, ast.Constant) and type(node.value) is int:
            out.append((i, "int"))
        elif isinstance(node, ast.Constant) and type(node.value) is bool:
            out.append((i, "boolconst"))
    return out


def _apply(tree: ast.AST, site_idx: int, kind: str) -> ast.AST | None:
    for i, node in enumerate(ast.walk(tree)):
        if i != site_idx:
            continue
        if kind == "binop":
            node.op = _BINOP[type(node.op)]()
        elif kind == "cmp":
            node.ops = [_CMP[type(node.ops[0])]()]
        elif kind == "bool":
            node.op = _BOOL[type(node.op)]()
        elif kind == "not":
            return None if not isinstance(node, ast.UnaryOp) else _strip_not(tree, i)
        elif kind == "int":
            node.value = node.value + 1
        elif kind == "boolconst":
            node.value = not node.value
        return tree
    return None


def _strip_not(tree: ast.AST, site_idx: int) -> ast.AST:
    target = list(ast.walk(tree))[site_idx]

    class S(ast.NodeTransformer):
        def visit_UnaryOp(self, node):
            self.generic_visit(node)
            return node.operand if node is target else node

    return S().visit(tree)


def make_mutants(src: str, cap: int, rng) -> list[str]:
    try:
        base = ast.parse(src)
    except SyntaxError:
        return []
    sites = _sites(base)
    order = sorted(range(len(sites)), key=lambda _i: next(rng))
    out, seen = [], {src.strip()}
    for oi in order:
        if len(out) >= cap:
            break
        site_idx, kind = sites[oi]
        tree = ast.parse(src)
        try:
            mut = _apply(tree, site_idx, kind)
            if mut is None:
                continue
            code = ast.unparse(ast.fix_missing_locations(mut))
            compile(code, "<mut>", "exec")
        except Exception:
            continue
        if code.strip() in seen:
            continue
        seen.add(code.strip())
        out.append(code)
    return out


# ---------------------------------------------------------------- suites
def load_vf_asserts(bench: str, task_id: str) -> dict[str, list[str]]:
    out = {}
    if bench == "humaneval":
        for tag, sub in WRITERS_HE.items():
            f = Path(f"runs/gentests/{sub}/{task_id.replace('/', '_')}.json")
            if f.exists():
                out[tag] = json.loads(f.read_text())["asserts"]
    else:
        f = Path(f"runs/gentests_vf/openai_gpt-oss-120b_mbpp/{task_id.replace('/', '_')}.json")
        if f.exists():
            out["vf_oss120b"] = json.loads(f.read_text())["asserts"]
    return out


def combined_suite(problem, vf: dict[str, list[str]]) -> tuple[TestSuite, dict[str, list[str]]]:
    cases, names = [], defaultdict(list)
    for i, tc in enumerate(problem.tests.public):
        name = f"public::{i}"
        cases.append(replace(tc, name=name, is_public=True))
        names["public"].append(name)
    for i, tc in enumerate(problem.tests.hidden):
        name = f"hidden::{i}"
        cases.append(replace(tc, name=name, is_public=True))
        names["hidden"].append(name)
    for tag, asserts in vf.items():
        for i, a in enumerate(asserts):
            name = f"{tag}::{i}"
            cases.append(TestCase(name=name, kind="assert", driver_snippet=a, is_public=True))
            names[tag].append(name)
    return TestSuite(public=cases, hidden=[], setup_code=problem.tests.setup_code), dict(names)


def run_case_map(code: str, suite: TestSuite, sandbox_cfg, entry_point: str) -> tuple[str, set[str]]:
    """-> (status, set of FAILED case names). On whole-script crash/timeout the
    runner reports every case failed, which is the right kill semantics."""
    r = verify(code, suite, public_only=True, sandbox_cfg=sandbox_cfg, entry_point=entry_point)
    return r.status, {f.test_name for f in r.failures}


# ---------------------------------------------------------------- scoring
def greedy_cover(kill_sets: list[set[int]]) -> int:
    remaining = set().union(*kill_sets) if kill_sets else set()
    n = 0
    sets = [set(s) for s in kill_sets]
    while remaining:
        best = max(sets, key=lambda s: len(s & remaining))
        if not best & remaining:
            break
        remaining -= best
        n += 1
    return n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--mutants-per-problem", type=int, default=10)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    cfg = load_config("configs/default.yaml")
    sandbox = cfg.sandbox

    agg = {}
    for bench, Adapter in [("humaneval", HumanEvalAdapter), ("mbpp", MBPPAdapter)]:
        bcfg = getattr(cfg.benchmarks, bench)
        adapter = Adapter()
        adapter.load(bcfg.snapshot_dir)
        skip = set(bcfg.skip_task_ids)
        problems = [p for p in adapter if p.task_id not in skip]
        problems.sort(key=lambda p: p.task_id)
        if args.limit:
            problems = problems[: args.limit]

        src_stats = defaultdict(lambda: {
            "n_mutants": 0, "killed_valid": 0, "killed_raw": 0,
            "asserts_total": 0, "asserts_wrong": 0,
            "redundant_asserts": 0, "valid_asserts_considered": 0,
            "greedy_sizes": [], "suite_sizes": [], "sig_counts": [],
        })
        timeouts = crashes = 0
        skipped_bad_canonical = 0

        def work(problem):
            import zlib
            rng = _lcg(RNG_SEED ^ zlib.crc32(problem.task_id.encode()))
            canonical = problem.canonical_solution or ""
            src = (problem.prompt + canonical) if bench == "humaneval" else canonical
            try:
                compile(src, "<canon>", "exec")
            except Exception:
                return None
            vf = load_vf_asserts(bench, problem.task_id)
            suite, names = combined_suite(problem, vf)
            if not suite.public:
                return None
            mutants = make_mutants(src, args.mutants_per_problem, rng)
            if not mutants:
                return None
            canon_status, canon_fail = run_case_map(src, suite, sandbox, problem.entry_point)
            # hidden suite must accept the canonical, else the row is unusable
            if any(n in canon_fail for n in names.get("hidden", [])) or canon_status in ("timeout", "error"):
                return ("bad_canonical", problem.task_id)
            runs = []
            for m in mutants:
                st, failed = run_case_map(m, suite, sandbox, problem.entry_point)
                runs.append((st, failed))
            return (problem.task_id, names, canon_fail, runs)

        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            results = list(ex.map(work, problems))

        for res in results:
            if res is None:
                continue
            if res[0] == "bad_canonical":
                skipped_bad_canonical += 1
                continue
            _tid, names, canon_fail, runs = res
            for st, _f in runs:
                if st == "timeout":
                    timeouts += 1
                elif st == "error":
                    crashes += 1
            for source, case_names in names.items():
                valid = [n for n in case_names if n not in canon_fail]
                st_ = src_stats[source]
                st_["asserts_total"] += len(case_names)
                st_["asserts_wrong"] += len(case_names) - len(valid)
                kills_per_assert = {n: set() for n in valid}
                killed_v = killed_r = 0
                sigs = set()
                for mi, (mst, failed) in enumerate(runs):
                    fv = [n for n in valid if n in failed]
                    if fv:
                        killed_v += 1
                        for n in fv:
                            kills_per_assert[n].add(mi)
                    if any(n in failed for n in case_names):
                        killed_r += 1
                    sigs.add(frozenset(fv))
                st_["n_mutants"] += len(runs)
                st_["killed_valid"] += killed_v
                st_["killed_raw"] += killed_r
                st_["sig_counts"].append(len({s for s in sigs if s}))
                if valid:
                    ks = [kills_per_assert[n] for n in valid]
                    union_all = set().union(*ks)
                    for i, n in enumerate(valid):
                        others = set().union(*(ks[:i] + ks[i + 1:])) if len(ks) > 1 else set()
                        if kills_per_assert[n] <= others:
                            st_["redundant_asserts"] += 1
                    st_["valid_asserts_considered"] += len(valid)
                    if union_all:
                        st_["greedy_sizes"].append(greedy_cover(ks))
                        st_["suite_sizes"].append(len(valid))

        out = {}
        for source, s in sorted(src_stats.items()):
            n = s["n_mutants"]
            out[source] = {
                "n_mutants": n,
                "mutation_score_valid": s["killed_valid"] / n if n else None,
                "mutation_score_raw": s["killed_raw"] / n if n else None,
                "asserts_total": s["asserts_total"], "asserts_wrong": s["asserts_wrong"],
                "wrong_assert_rate": s["asserts_wrong"] / s["asserts_total"] if s["asserts_total"] else None,
                "redundancy": s["redundant_asserts"] / s["valid_asserts_considered"]
                if s["valid_asserts_considered"] else None,
                "greedy_minimal_fraction": (sum(s["greedy_sizes"]) / sum(s["suite_sizes"]))
                if s["suite_sizes"] else None,
                "mean_unique_failure_signatures": (sum(s["sig_counts"]) / len(s["sig_counts"]))
                if s["sig_counts"] else None,
            }
        agg[bench] = {
            "sources": out,
            "mutant_timeouts": timeouts, "mutant_driver_crashes": crashes,
            "skipped_bad_canonical": skipped_bad_canonical,
            "n_problems_used": sum(1 for r in results if r and r[0] != "bad_canonical"),
        }
        print(f"[{bench}] problems={agg[bench]['n_problems_used']} "
              f"(bad canonical skipped: {skipped_bad_canonical}) timeouts={timeouts} crashes={crashes}")
        fmt = lambda v, d=3: (f"{v:.{d}f}" if isinstance(v, float) else "—")
        for source, o in out.items():
            print(f"  {source:<12} mutants={o['n_mutants']:<5} score(valid)={fmt(o['mutation_score_valid'])} "
                  f"raw={fmt(o['mutation_score_raw'])} wrong={o['asserts_wrong']}/{o['asserts_total']} "
                  f"redundancy={fmt(o['redundancy'])} minimal={fmt(o['greedy_minimal_fraction'])} "
                  f"uniq_sigs={fmt(o['mean_unique_failure_signatures'], 2)}")

    Path("reports/mutation_quality.json").write_text(json.dumps(agg, indent=2))
    print("[wrote reports/mutation_quality.json]")


if __name__ == "__main__":
    main()
