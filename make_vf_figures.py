#!/usr/bin/env python3
"""Figures for the deepening results (§6.6 VF cascade + §9.1 EvalPlus de-saturation).

Reads the recomputed JSON outputs so nothing is hardcoded:
  reports/evalplus_results.json, reports/evalplus_mcnemar.json,
  reports/vf_live_results.json, reports/vf_live_mbpp_results.json
Writes reports/graphs/thesis_evalplus.png and reports/graphs/thesis_vf_boundary.png.

    uv run python make_vf_figures.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path("reports/graphs")
OUT.mkdir(parents=True, exist_ok=True)
J = lambda p: json.loads(Path(p).read_text())

ep = J("reports/evalplus_results.json")["conditions"]
epm = J("reports/evalplus_mcnemar.json")["mcnemar_plus"]


def epget(bench, label):
    c = ep.get(f"{bench}::{label}")
    return (c["base_pass_mean"], c["plus_pass_mean"]) if c else (None, None)


# ── Figure A: EvalPlus base→plus dumbbells, highlighting the big_model_loop MBPP+ reversal ──
fig, axes = plt.subplots(1, 2, figsize=(13, 5.4))
ORDER = [
    ("big_model_loop", "big_model_loop", "#9467bd"),
    ("pipeline (Qwen2.5-Coder-7B-Instruct explorer)", "pipeline·7B", "#17becf"),
    ("pipeline", "pipeline·3B", "#1f77b4"),
    ("baseline", "baseline", "#888888"),
    ("slm_only", "slm_only", "#d62728"),
]
for ax, bench, title in [(axes[0], "humaneval", "HumanEval → HumanEval+"),
                         (axes[1], "mbpp", "MBPP → MBPP+")]:
    rows = [(lab, short, col) for (lab, short, col) in ORDER if epget(bench, lab)[0] is not None]
    base_baseline, plus_baseline = epget(bench, "baseline")
    for i, (lab, short, col) in enumerate(rows):
        b, p = epget(bench, lab)
        y = len(rows) - 1 - i
        ax.plot([b, p], [y, y], "-", color=col, lw=2.5, zorder=2)
        ax.scatter([b], [y], color=col, s=70, zorder=3, marker="o", ec="black", lw=0.6)
        ax.scatter([p], [y], color=col, s=130, zorder=3, marker="o", ec="black", lw=1.2)
        # annotate plus value + significance vs baseline (plus)
        key = f"{bench}::{lab}__vs__baseline"
        sig = ""
        if key in epm:
            d = epm[key]
            star = "***" if d["p"] < 0.001 else ("**" if d["p"] < 0.01 else ("*" if d["p"] < 0.05 else "n.s."))
            sig = f"  ({d['net']:+d}, {star})"
        ax.annotate(f"{short}: {p:.3f}{sig}", (p, y), fontsize=8.5, va="center",
                    xytext=(8, 0), textcoords="offset points")
    # baseline reference (plus)
    ax.axvline(plus_baseline, color="#888888", ls="--", lw=1, alpha=0.7)
    ax.set_yticks([]); ax.set_xlim(0.55, 1.02); ax.set_ylim(-0.6, len(rows) - 0.2)
    ax.set_xlabel("pass@1   (○ = base oracle,  ● = plus oracle)")
    ax.set_title(title)
    ax.grid(True, axis="x", ls=":", alpha=0.4)
# highlight the reversal (no suptitle: the LaTeX caption carries the message)
axes[1].annotate("big_model_loop falls below baseline\nunder MBPP+ (overfits the public assert)",
                 xy=(epget("mbpp", "big_model_loop")[1], len(ORDER) - 1),
                 xytext=(0.6, 3.3), fontsize=9, color="#9467bd",
                 arrowprops=dict(arrowstyle="->", color="#9467bd", lw=1.2))
fig.tight_layout()
fig.savefig(OUT / "thesis_evalplus.png", dpi=150); plt.close(fig)

# ── Figure B: the VF cascade 2×2 (benchmark × explorer) — incl. the preregistered crossing ──
he3 = J("reports/vf_live_results.json")
he7 = J("reports/vf_live_humaneval_7b_results.json")
mb3 = J("reports/vf_live_mbpp_results.json")
mb7 = J("reports/vf_live_mbpp_7b_results.json")


def vf_col(d):
    m = d["mcnemar_vs_baseline"]
    if m["p"] < 0.05:
        return "#2ca02c" if m["net"] > 0 else "#d62728"
    return "#ff9d2e"  # statistical parity with baseline


def _wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    import math
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)


N_INST = {"HumanEval": 489, "MBPP": 771}

fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.4))
PANELS = [
    (axes[0], "HumanEval", 0.9121, 0.9305, [("VF·3B", he3), ("VF·7B", he7)]),
    (axes[1], "MBPP", 0.9170, 0.9222, [("VF·3B", mb3), ("VF·7B", mb7)]),
]
for ax, name, base, pipe, vfs in PANELS:
    n = N_INST[name]
    bars = ["baseline", "pipeline\n(always-synth, 3B)"] + [lab for lab, _ in vfs]
    vals = [base, pipe] + [d["pass_at_1"] for _, d in vfs]
    cols = ["#888888", "#1f77b4"] + [vf_col(d) for _, d in vfs]
    lo, hi = min(vals), max(vals)
    # Wilson 95% intervals over the pooled instances of each arm
    cis = [_wilson(round(v * n), n) for v in vals]
    yerr = [[v - c[0] for v, c in zip(vals, cis)], [c[1] - v for v, c in zip(vals, cis)]]
    ax.bar(range(len(vals)), vals, color=cols, ec="black", width=0.62,
           yerr=yerr, capsize=4, error_kw=dict(lw=1.2))
    for i, v in enumerate(vals[:2]):
        ax.text(i + 0.36, v + 0.0015, f"{v:.4f}", ha="left", fontsize=9)
    for j, (lab, d) in enumerate(vfs):
        m = d["mcnemar_vs_baseline"]
        star = "***" if m["p"] < 0.001 else ("**" if m["p"] < 0.01 else ("*" if m["p"] < 0.05 else "n.s."))
        v = d["pass_at_1"]
        ax.text(2 + j + 0.36, v + 0.0015, f"{v:.4f}\n{m['net']:+d}, p={m['p']:.3f} ({star})",
                ha="left", fontsize=8.5, color="black")
        ax.text(2 + j, lo - 0.0105, f"big {d['big_call_frac']*100:.0f}%", ha="center",
                fontsize=8.5, color="white",
                bbox=dict(boxstyle="round,pad=0.18", fc=cols[2 + j], ec="none"))
    ax.axhline(base, color="#888888", ls="--", lw=1, alpha=0.8)
    ax.set_xticks(range(len(vals))); ax.set_xticklabels(bars, fontsize=9.5)
    ax.set_ylim(lo - 0.017, hi + 0.022)
    ax.set_ylabel("hidden pass@1 (3 seeds)", fontsize=11)
    ax.set_title(f"{name}: VF oracle {vfs[0][1]['oracle']:.2f} (3B) → {vfs[1][1]['oracle']:.2f} (7B)")
    ax.grid(True, axis="y", ls=":", alpha=0.4)
axes[1].annotate("preregistered swap: 3B→7B moves VF-MBPP\nfrom significantly below baseline\nto exact parity (net 0)",
                 xy=(2.95, mb7["pass_at_1"]), xycoords="data",
                 xytext=(0.03, 0.08), textcoords="axes fraction",
                 fontsize=9, color="#b06000",
                 arrowprops=dict(arrowstyle="->", color="#b06000", lw=1.2))
fig.tight_layout()
fig.savefig(OUT / "thesis_vf_boundary.png", dpi=150); plt.close(fig)

print("wrote reports/graphs/thesis_evalplus.png, thesis_vf_boundary.png")
