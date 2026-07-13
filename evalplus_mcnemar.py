"""Paired per-instance McNemar on the EvalPlus+ (harder hidden) outcomes.

evalplus_eval.py records, per (condition, seed, task), whether the FINAL program passes
the EvalPlus base and plus oracles. The thesis's §9 question is whether the cascade's
advantage over baseline SURVIVES de-saturation (harder hidden tests → more discordant
pairs → real statistical power), and whether any ordering REVERSES. This computes the
paired exact McNemar test on the plus outcomes for the key contrasts on both benchmarks.

Run: uv run python evalplus_mcnemar.py
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from final_results import _binom_two_sided_p

ROWS = [json.loads(l) for l in Path("reports/evalplus_instances.jsonl").read_text().splitlines() if l.strip()]

# {(benchmark, label): {(task, seed): plus_pass}}
maps: dict[tuple, dict] = defaultdict(dict)
for r in ROWS:
    if not r.get("in_plus") or r.get("plus_pass") is None:
        continue
    maps[(r["benchmark"], r["label"])][(r["task_id"], r["seed"])] = bool(r["plus_pass"])


def acc(bench, label):
    m = maps[(bench, label)]
    return sum(m.values()) / len(m) if m else float("nan")


def mcnemar(bench, a_label, b_label):
    a, b = maps[(bench, a_label)], maps[(bench, b_label)]
    keys = a.keys() & b.keys()
    ao = sum(1 for k in keys if a[k] and not b[k])
    bo = sum(1 for k in keys if not a[k] and b[k])
    p = _binom_two_sided_p(min(ao, bo), ao + bo)
    return len(keys), ao, bo, ao - bo, p


CONTRASTS = {
    "humaneval": [
        ("pipeline", "baseline"),
        ("big_model_loop", "baseline"),
        ("big_model_loop", "pipeline"),
    ],
    "mbpp": [
        ("pipeline", "baseline"),
        ("pipeline (Qwen2.5-Coder-7B-Instruct explorer)", "baseline"),
        ("big_model_loop", "baseline"),
        ("big_model_loop", "pipeline"),
    ],
}

out = {"plus_pass_at_1": {}, "mcnemar_plus": {}}
for bench in ("humaneval", "mbpp"):
    print(f"\n{'='*78}\n{bench.upper()}+  (EvalPlus plus oracle, paired per-instance McNemar)\n{'='*78}")
    labels = sorted({lab for (bm, lab) in maps if bm == bench})
    for lab in labels:
        a = acc(bench, lab)
        out["plus_pass_at_1"][f"{bench}::{lab}"] = a
        print(f"  plus pass@1  {lab:<46} = {a:.4f}")
    print()
    for a_label, b_label in CONTRASTS[bench]:
        if (bench, a_label) not in maps or (bench, b_label) not in maps:
            continue
        n, ao, bo, net, p = mcnemar(bench, a_label, b_label)
        verdict = "SIGNIFICANT" if p < 0.05 else "n.s."
        arrow = "" if net == 0 else ("  ⟵ REVERSAL vs project-hidden" if (a_label == "big_model_loop" and b_label == "baseline" and net < 0 and bench == "mbpp") else "")
        print(f"  {a_label:<44} vs {b_label:<20} n={n} a_only={ao} b_only={bo} net={net:+d} p={p:.4f} [{verdict}]{arrow}")
        out["mcnemar_plus"][f"{bench}::{a_label}__vs__{b_label}"] = {
            "n": n, "a_only": ao, "b_only": bo, "net": net, "p": p}

Path("reports/evalplus_mcnemar.json").write_text(json.dumps(out, indent=2))
print("\nwrote reports/evalplus_mcnemar.json")
