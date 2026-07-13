"""Patch-mode (R3) replay: can the big model CUT OUTPUT COST by confirming a
correct candidate ("KEEP n", ~3 tokens) instead of always rewriting a fresh
~590-token solution -- while preserving the +3.07pp generative gain?

Current synthesizer ALWAYS rewrites (selector_chose_verbatim=0/489, ~590 out tok).
This "keep-or-fix" mode lets the big model either confirm a fully-correct candidate
(cheap) or rewrite (full cost) only when needed. We measure on ONE seed (1337):
  - accuracy vs logged full-synthesis anchor (recomputed on these 163 instances)
  - big-model OUTPUT tokens (the 48.3% cost stream) and total selector cost
  - behaviour on the 26-fixed / 11-broke subsets (does anchoring lose generative fixes?)

Run: uv run python patchmode_replay.py            # seed 1337, 163 instances
     uv run python patchmode_replay.py --seed 1338
"""
from __future__ import annotations

import argparse
import glob
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from chain_action_search.benchmarks.humaneval import HumanEvalAdapter
from chain_action_search.config import load_config
from chain_action_search.llm.client import LLMClient
from chain_action_search.llm.parsing import parse_output
from chain_action_search.verifier.runner import verify

PRICE = {
    "Qwen/Qwen2.5-Coder-3B-Instruct": {"in": 0.01 / 1e6, "out": 0.03 / 1e6},
    "openai/gpt-oss-120b": {"in": 0.10 / 1e6, "out": 0.40 / 1e6},
}

KEEPFIX_SYS = (
    "You are an expert Python programmer. You are given a coding problem and several "
    "candidate solutions produced by a weaker model. Decide whether any candidate is "
    "COMPLETELY correct for ALL valid inputs (not merely the docstring examples).\n\n"
    "If candidate N is completely correct, reply with EXACTLY one line:\n"
    "KEEP N\n\n"
    "Otherwise, write a corrected complete solution in EXACTLY this format:\n"
    "### CODE\n```python\n<complete corrected solution>\n```\n\n"
    "Prefer KEEP when a candidate is already correct; only rewrite when necessary."
)

_KEEP_RE = re.compile(r"^\s*KEEP\s+(\d+)", re.IGNORECASE)


def is_pass(v) -> bool:
    return bool(v) and v.get("status") == "pass" and v.get("passed") == v.get("total") and (v.get("total") or 0) > 0


def load_seed(seed: int) -> list[dict]:
    for f in sorted(glob.glob(f"runs/pipeline-*-s{seed}/problems.jsonl")):
        lines = Path(f).read_text().splitlines()
        if len(lines) == 163:
            return [json.loads(ln) for ln in lines]
    raise SystemExit(f"no 163-line pipeline run for seed {seed}")


def selected_candidates(rec: dict) -> list[dict]:
    by_idx = {a["attempt_index"]: a for a in rec["attempts"]}
    sel = [by_idx[i] for i in rec.get("selector_input_ids", []) if i in by_idx]
    return sel or rec["attempts"][:1]


def build_keepfix_messages(problem_prompt: str, selected: list[dict]) -> list[dict]:
    blocks = []
    for i, c in enumerate(selected):
        vr = c["verifier_public"]
        blocks.append(
            f"### Candidate {i + 1} (strategy: {c['strategy_name']}, "
            f"public {vr['passed']}/{vr['total']})\n```python\n{c['code']}\n```"
        )
    user = f"Problem:\n{problem_prompt}\n\n" + "\n\n".join(blocks)
    return [{"role": "system", "content": KEEPFIX_SYS}, {"role": "user", "content": user}]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()

    cfg = load_config("configs/experiments/pipeline.yaml")
    client = LLMClient(cfg.base_url, cfg.api_key, timeout_s=120.0, max_concurrency=8)
    big = cfg.selector.model

    adapter = HumanEvalAdapter()
    adapter.load(cfg.benchmarks.humaneval.snapshot_dir)
    problems = {p.task_id: p for p in adapter}

    recs = load_seed(args.seed)
    print(f"seed {args.seed}: {len(recs)} instances  big-model={big}\n")

    def run_one(rec: dict):
        p = problems[rec["task_id"]]
        selected = selected_candidates(rec)
        msgs = build_keepfix_messages(p.prompt, selected)
        content, usage = client.complete(model=big, messages=msgs, temperature=0.2,
                                         max_tokens=4096, seed=20260602)
        m = _KEEP_RE.match(content.strip())
        if m:
            idx = int(m.group(1)) - 1
            kept = 0 <= idx < len(selected)
            code = selected[idx]["code"] if kept else selected[0]["code"]
            mode = "KEEP" if kept else "KEEP_BAD"
        else:
            code = parse_output(content).code
            mode = "FIX"
        vr = verify(code, p.tests, public_only=False, sandbox_cfg=cfg.sandbox, entry_point=p.entry_point)
        ok = vr.status == "pass" and vr.passed == vr.total and vr.total > 0
        return {
            "task_id": rec["task_id"], "mode": mode, "ok": ok,
            "out_tok": usage.completion_tokens, "in_tok": usage.prompt_tokens,
            "cost": usage.prompt_tokens * PRICE[big]["in"] + usage.completion_tokens * PRICE[big]["out"],
            # anchors from the logged full-synth run:
            "full_ok": is_pass(rec["final_verifier_hidden"]),
            "any_cand_hidden": any(is_pass(a.get("verifier_hidden")) for a in rec["attempts"]),
            "full_sel_usage": rec.get("selector_usage"),
        }

    with ThreadPoolExecutor(max_workers=8) as ex:
        out = list(ex.map(run_one, recs))

    N = len(out)
    pm_acc = sum(r["ok"] for r in out) / N
    full_acc = sum(r["full_ok"] for r in out) / N
    pm_out = sum(r["out_tok"] for r in out)
    full_out = sum((r["full_sel_usage"] or {}).get("completion_tokens", 0) for r in out)
    pm_cost = sum(r["cost"] for r in out)
    full_cost = sum(
        (r["full_sel_usage"] or {}).get("prompt_tokens", 0) * PRICE[big]["in"]
        + (r["full_sel_usage"] or {}).get("completion_tokens", 0) * PRICE[big]["out"]
        for r in out
    )
    modes = {}
    for r in out:
        modes[r["mode"]] = modes.get(r["mode"], 0) + 1

    # subsets defined on THIS seed
    fixed = [r for r in out if r["full_ok"] and not r["any_cand_hidden"]]   # generative fixes
    broke = [r for r in out if not r["full_ok"] and r["any_cand_hidden"]]

    print("=" * 64)
    print(f"PATCH-MODE (keep-or-fix) vs FULL-SYNTHESIS  — seed {args.seed}, N={N}")
    print("=" * 64)
    print(f"  mode breakdown: {modes}")
    print(f"  accuracy:   patch={pm_acc:.4f}   full-synth={full_acc:.4f}   ({(pm_acc-full_acc)*100:+.2f}pp)")
    print(f"  big OUTPUT tokens: patch={pm_out:,}   full={full_out:,}   ({(pm_out-full_out)/max(1,full_out)*100:+.1f}%)")
    print(f"  selector cost:     patch=${pm_cost:.4f}  full=${full_cost:.4f}  ({(pm_cost-full_cost)/max(1e-9,full_cost)*100:+.1f}%)")
    print(f"\n  generative-fix subset (full fixed, no candidate passed): n={len(fixed)}  "
          f"patch recovered={sum(r['ok'] for r in fixed)}/{len(fixed)}")
    print(f"  broke subset (full broke a passing candidate):           n={len(broke)}  "
          f"patch correct={sum(r['ok'] for r in broke)}/{len(broke)}")
    print(f"\n  KEEP_BAD (model kept an out-of-range idx): {modes.get('KEEP_BAD',0)}")

    Path("reports/patchmode_summary.json").write_text(json.dumps({
        "seed": args.seed, "n": N, "patch_acc": pm_acc, "full_acc": full_acc,
        "patch_out_tokens": pm_out, "full_out_tokens": full_out,
        "patch_cost": pm_cost, "full_cost": full_cost, "modes": modes,
        "fixed_n": len(fixed), "fixed_recovered": sum(r["ok"] for r in fixed),
        "broke_n": len(broke), "broke_correct": sum(r["ok"] for r in broke),
    }, indent=2))
    print("\nwrote reports/patchmode_summary.json")


if __name__ == "__main__":
    main()
