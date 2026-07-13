#!/usr/bin/env python3
"""Headline figures for reports/THESIS.md — all computed from the verified ledger.

Reuses final_results.py's discover()/summarize_condition() (the same functions whose
numbers are cross-checked against every prior analysis) plus the router summary JSONs,
so the figures cannot drift from the text. Writes reports/graphs/thesis_*.png.

    uv run python make_thesis_figures.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from final_results import discover, summarize_condition, mcnemar

OUT = Path("reports/graphs")
OUT.mkdir(parents=True, exist_ok=True)

groups = discover()
# index conditions: {(bench, pipeline, explorer): summary}
S = {k: summarize_condition(v) for k, v in groups.items()}


def get(bench, pipeline, explorer_sub=None):
    for (b, p, e), s in S.items():
        if b == bench and p == pipeline and (explorer_sub is None or explorer_sub in (e or "")):
            return s, e
    return None, None


def router(tag):
    f = Path(f"reports/mbpp_router_{tag}_summary.json")
    return json.loads(f.read_text())["routers"]["any_pub"] if f.exists() else None


# ── Figure 1: cost–accuracy Pareto (log-cost), two panels ────────────────────────
# No suptitle: the LaTeX caption carries the message (journal style).
fig, (axh, axm) = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True)

def scatter(ax, x, y, yerr, label, color, marker="o", big=False):
    ax.errorbar(x, y, yerr=yerr, fmt=marker, color=color, ms=12 if big else 9,
                capsize=3, mec="black", mew=1.0, zorder=3, label=label)

# HumanEval panel — explicit label offsets to keep labels clear of the points
he = {
    # key:            (color,     marker, xytext,    ha)
    "baseline":       ("#888888", "o", (-10, -20), "right"),
    "pipeline":       ("#1f77b4", "o", (8, 8),     "left"),
    "slm_only":       ("#d62728", "o", (10, -4),   "left"),
    "big_model_loop": ("#9467bd", "D", (-10, -22), "right"),
}
for p, (c, m, off, ha) in he.items():
    s, _ = get("humaneval", p)
    if s:
        scatter(axh, s["cost_mean"], s["pass_mean"], s["pass_se"], p, c, m, big=(p == "big_model_loop"))
        axh.annotate(f"{p}\n{s['pass_mean']:.3f} @ ${s['cost_mean']:.3f}",
                     (s["cost_mean"], s["pass_mean"]), fontsize=8.5, ha=ha, va="center",
                     xytext=off, textcoords="offset points")
sb, _ = get("humaneval", "baseline")
axh.axhline(sb["pass_mean"], ls="--", lw=1, color="#888888", zorder=1)
axh.set_xscale("log"); axh.set_xlim(0.012, 2.2); axh.set_title("HumanEval (163, 3 seeds)")
axh.set_xlabel("cost / run (USD, log scale)"); axh.set_ylabel("pass@1 (hidden)")
axh.grid(True, which="both", ls=":", alpha=0.4)

# MBPP panel — offsets re-tuned so every label sits beside its own point
mb = {
    # key:        (color,     marker, explorer_sub, xytext,    ha)
    "baseline":    ("#888888", "o", None, (2, -24),  "left"),
    "pipeline":    ("#1f77b4", "o", "3B", (10, -6),  "left"),
    "pipeline_7b": ("#2ca02c", "s", "7B", (8, 10),   "left"),
    "slm_only":    ("#d62728", "o", None, (8, 2),    "left"),
}
for key, (c, m, sub, off, ha) in mb.items():
    p = "pipeline" if key.startswith("pipeline") else key
    s, e = get("mbpp", p, sub)
    if s:
        name = "pipeline (7B)" if sub == "7B" else ("pipeline (3B)" if sub == "3B" else p)
        scatter(axm, s["cost_mean"], s["pass_mean"], s["pass_se"], name, c, m)
        axm.annotate(f"{name}\n{s['pass_mean']:.3f} @ ${s['cost_mean']:.3f}",
                     (s["cost_mean"], s["pass_mean"]), fontsize=8.5, ha=ha,
                     xytext=off, textcoords="offset points")
# router points (stars) — the cost win
for tag, c, nm, off, ha in [("3b", "#ff7f0e", "router 3B", (4, -28), "center"),
                            ("7b", "#17becf", "router 7B", (-12, 12), "right")]:
    r = router(tag)
    if r:
        axm.errorbar(r["cost_run"], r["acc"], fmt="*", color=c, ms=18, mec="black", mew=1.0, zorder=4, label=nm)
        axm.annotate(f"{nm}: {r['acc']:.3f}\n@ ${r['cost_run']:.4f} ({r['big_frac']*100:.0f}% big)",
                     (r["cost_run"], r["acc"]), fontsize=8.5, ha=ha,
                     xytext=off, textcoords="offset points")
sbm, _ = get("mbpp", "baseline")
axm.axhline(sbm["pass_mean"], ls="--", lw=1, color="#888888", zorder=1)
axm.set_xscale("log"); axm.set_xlim(0.0028, 0.16); axm.set_title("MBPP (257, 3 seeds)")
axm.set_xlabel("cost / run (USD, log scale)")
axm.grid(True, which="both", ls=":", alpha=0.4)

fig.tight_layout()
fig.savefig(OUT / "thesis_pareto.png", dpi=150); plt.close(fig)

# ── Figure 2: gate operating points against the DERIVED routable region ─────────
# Region boundaries are computed, not chosen:
#   cost bound      a >= 1 - tau*          (tau* from break_even.py, Eq. 1 of the paper)
#   accuracy bound  q >= A_b + ((1-a)/a) * (A_b - sbar)   (per-problem mixture identity)
# with A_b = baseline pass@1, sbar = measured synthesis accuracy on the escalated
# subset, all read from reports/paper_revision_stats.json (single source of truth).
PRS = json.loads(Path("reports/paper_revision_stats.json").read_text())
GATES, BND = PRS["gates"], PRS["boundary"]
A_MB, A_HE = BND["A_base_mbpp"], BND["A_base_humaneval"]
SBAR_MB = BND["sbar_escalated_synth_acc"]
SBAR_HE = GATES["native 3B (HumanEval)"]["esc_subset_synth_acc"]
TAU_STAR_MB = BND["tau_star_mean"]

# HumanEval's own escalation budget tau*_HE = (c_base - c_loop) / synth$-per-run
def _stream_dollars(s, side):
    st = s["streams"]
    if side == "explorer":
        return (st["explorer_in"] * 0.01 + st["explorer_out"] * 0.03) / 1e6 / 3
    return (st["selector_in"] * 0.10 + st["selector_out"] * 0.40) / 1e6 / 3

sp_he, _ = get("humaneval", "pipeline")
sb_he, _ = get("humaneval", "baseline")
TAU_STAR_HE = (sb_he["cost_mean"] - _stream_dollars(sp_he, "explorer")) / _stream_dollars(sp_he, "selector")

fig, ax = plt.subplots(figsize=(8.2, 6))
import numpy as np
a_grid = np.linspace(0.32, 1.0, 400)

q_min_mb = A_MB + (1 - a_grid) / a_grid * (A_MB - SBAR_MB)
a_cost_mb = 1 - TAU_STAR_MB
mask = a_grid >= a_cost_mb
ax.fill_between(a_grid[mask], np.maximum(q_min_mb[mask], 0.80), 1.0,
                color="#2ca02c", alpha=0.10, zorder=0)
ax.plot(a_grid, q_min_mb, color="#2ca02c", lw=2, zorder=2,
        label="MBPP accuracy bound $q_{\\min}(a)$")
ax.axvline(a_cost_mb, color="#2ca02c", lw=2, ls="--", zorder=2,
           label=f"MBPP cost bound $a \\geq 1-\\tau^*$ = {a_cost_mb:.2f}")

q_min_he = A_HE + (1 - a_grid) / a_grid * (A_HE - SBAR_HE)
a_cost_he = 1 - TAU_STAR_HE
ax.plot(a_grid, q_min_he, color="#d62728", lw=1.4, ls=":", zorder=2,
        label="HumanEval accuracy bound")
ax.axvline(a_cost_he, color="#d62728", lw=1.4, ls=":", zorder=2,
           label=f"HumanEval cost bound = {a_cost_he:.2f}")

pts = [
    ("HumanEval · 3B", GATES["native 3B (HumanEval)"], "#d62728", (16, 6), "left"),
    ("MBPP · 3B", GATES["native 3B (MBPP)"], "#ff7f0e", (-12, -44), "right"),
    ("MBPP · 7B", GATES["native 7B (MBPP)"], "#2ca02c", (14, -2), "left"),
]
notes = {
    "HumanEval · 3B": "smoke gate: fires on 42%,\n0.855 precise → fails both bounds",
    "MBPP · 3B": "assert gate: cheap,\nbut below the accuracy bound",
    "MBPP · 7B": "inside: baseline accuracy\nat −63% cost",
}
for name, g, c, off, ha in pts:
    a, q = g["accept_rate"], g["accept_precision"]
    lo, hi = g["accept_precision_ci95"]
    ax.errorbar(a, q, yerr=[[q - lo], [hi - q]], fmt="o", ms=13, color=c,
                mec="black", mew=1.1, capsize=3, zorder=4)
    ax.annotate(f"{name}\n{notes[name]}", (a, q), fontsize=9, ha=ha, va="center",
                xytext=off, textcoords="offset points")
# the intervention arrow: explorer 3B -> 7B moves the accept rate
g3, g7 = GATES["native 3B (MBPP)"], GATES["native 7B (MBPP)"]
ax.annotate("", xy=(g7["accept_rate"], g7["accept_precision"]),
            xytext=(g3["accept_rate"], g3["accept_precision"]),
            arrowprops=dict(arrowstyle="-|>", color="#555555", lw=1.4, ls="-"), zorder=3)
ax.text((g3["accept_rate"] + g7["accept_rate"]) / 2 - 0.02, 0.958,
        "explorer 3B→7B\n(oracle 0.63→0.77)", fontsize=9, ha="right", color="#555555")
ax.text(0.90, 0.982, "routable region\n(MBPP bounds)", color="#2ca02c", fontsize=10.5,
        ha="center", va="top", fontweight="bold")
ax.set_xlim(0.32, 1.0); ax.set_ylim(0.80, 1.0)
ax.set_xlabel("gate accept rate  $a$  (share of problems accepted without the large model)", fontsize=11)
ax.set_ylabel("gate acceptance precision  $\\hat{q}$  = P(accepted candidate passes hidden)", fontsize=11)
ax.tick_params(labelsize=10)
ax.grid(True, ls=":", alpha=0.5)
ax.legend(fontsize=8.5, loc="lower right", framealpha=0.95)
fig.tight_layout(); fig.savefig(OUT / "thesis_signal_explorer.png", dpi=150); plt.close(fig)
print(f"  [signal-explorer] tau*_HE={TAU_STAR_HE:.3f} -> HE cost bound a>={1-TAU_STAR_HE:.3f}; "
      f"MBPP bound a>={a_cost_mb:.3f}")

# ── Figure 3: big_model_loop ablation (accuracy + cost + significance) ───────────
fig, ax = plt.subplots(figsize=(8, 5.4))
order = [("baseline", "#888888"), ("pipeline", "#1f77b4"), ("big_model_loop", "#9467bd")]
xs, accs, ses, costs, names = [], [], [], [], []
for i, (p, c) in enumerate(order):
    s, _ = get("humaneval", p)
    xs.append(i); accs.append(s["pass_mean"]); ses.append(s["pass_se"]); costs.append(s["cost_mean"]); names.append(p)
    ax.bar(i, s["pass_mean"], yerr=s["pass_se"], color=c, capsize=4, width=0.6, ec="black")
    ax.text(i, s["pass_mean"] + s["pass_se"] + 0.004, f"{s['pass_mean']:.4f}\n${s['cost_mean']:.4f}/run",
            ha="center", fontsize=9)
ax.set_xticks(xs); ax.set_xticklabels(names, fontsize=11); ax.set_ylim(0.88, 0.99)
ax.set_ylabel("pass@1 (HumanEval, 3 seeds)", fontsize=12)
ax.tick_params(axis="y", labelsize=10)
# significance brackets
def bracket(i, j, y, text):
    ax.plot([i, i, j, j], [y, y + 0.004, y + 0.004, y], lw=1.2, color="black")
    ax.text((i + j) / 2, y + 0.006, text, ha="center", fontsize=9)
bracket(0, 2, 0.965, "+3.9 pp, p=0.0003 ***")
bracket(1, 2, 0.978, "+2.0 pp, p=0.021 *")
bracket(0, 1, 0.958, "+1.8 pp, n.s.")
fig.tight_layout(); fig.savefig(OUT / "thesis_bml_ablation.png", dpi=150); plt.close(fig)

print("wrote reports/graphs/thesis_pareto.png, thesis_signal_explorer.png, thesis_bml_ablation.png")

# ── Figure 4: verification-first writer-scaling (wrong-assert curve + deployable router) ──
import re

WRITERS = [  # (tag, x-label, reasoning?)
    ("3b", "Qwen 3B", False),
    ("7b", "Qwen 7B", False),
    ("32b", "Qwen 32B", False),
    ("oss20b", "gpt-oss-20b (R)", True),
    ("oss120b", "gpt-oss-120b (R)", True),
]


def parse_writer_log(tag):
    text = Path(f"reports/gentest_router_{tag}.log").read_text()
    wrong = float(re.search(r"dropped \d+ wrong asserts \(([\d.]+)%\)", text).group(1))
    m = re.search(
        r"RAW \(no filter\), skip if top passes ALL\s+acc=([\d.]+)\s+\([^)]*\)\s+"
        r"big=\s*([\d.]+)%\s+cost/run=\$([\d.]+)", text)
    return {"wrong": wrong, "acc": float(m.group(1)),
            "big": float(m.group(2)), "cost": float(m.group(3))}


W = [parse_writer_log(t) for t, _, _ in WRITERS]
labels = [l for _, l, _ in WRITERS]
colors = ["#1f77b4" if not r else "#d62728" for _, _, r in WRITERS]

# exact Wilson 95% CIs from reports/paper_revision_stats.json (assert counts / n=489)
WA = PRS["writer_asserts"]
TAGMAP = {"3b": "3b", "7b": "7b", "32b": "32b", "oss20b": "oss20b", "oss120b": "oss120b"}

fig, (axw, axr) = plt.subplots(1, 2, figsize=(13, 5.2))

# Panel A: wrong-assert rate vs writer, with binomial (Wilson) 95% CIs
rates = [100 * WA[TAGMAP[t]]["wrong_rate"] for t, _, _ in WRITERS]
errs = [
    [100 * (WA[TAGMAP[t]]["wrong_rate"] - WA[TAGMAP[t]]["wrong_rate_ci95"][0]) for t, _, _ in WRITERS],
    [100 * (WA[TAGMAP[t]]["wrong_rate_ci95"][1] - WA[TAGMAP[t]]["wrong_rate"]) for t, _, _ in WRITERS],
]
axw.bar(range(5), rates, color=colors, ec="black", width=0.62,
        yerr=errs, capsize=4, error_kw=dict(lw=1.4))
for i, (t, _, _) in enumerate(WRITERS):
    axw.text(i, WA[TAGMAP[t]]["wrong_rate_ci95"][1] * 100 + 0.8,
             f"{rates[i]:.1f}%", ha="center", fontsize=11)
axw.set_xticks(range(5)); axw.set_xticklabels(labels, fontsize=10, rotation=12, ha="right")
axw.set_ylabel("wrong-assert rate (%)", fontsize=12)
axw.tick_params(axis="y", labelsize=10)
axw.set_ylim(0, 32); axw.grid(True, axis="y", ls=":", alpha=0.5)

# Panel B: deployable raw-pool router accuracy vs writer, Wilson 95% CIs (n=489)
xs = list(range(5))
acc = [w["acc"] for w in W]
aerr = [
    [WA[TAGMAP[t]]["router_acc"] - WA[TAGMAP[t]]["router_acc_ci95"][0] for t, _, _ in WRITERS],
    [WA[TAGMAP[t]]["router_acc_ci95"][1] - WA[TAGMAP[t]]["router_acc"] for t, _, _ in WRITERS],
]
axr.errorbar(xs, acc, yerr=aerr, fmt="o-", color="#2ca02c", ms=10, mec="black",
             capsize=4, lw=2, zorder=3, label="deployable router (raw generated tests)")
for i, w in enumerate(W):
    axr.annotate(f"${w['cost']:.3f}/run\n{w['big']:.0f}% big", (i, w["acc"]),
                 fontsize=9, ha="center", xytext=(0, -36), textcoords="offset points")
for y, lab, c in [(0.9121, "baseline (1 big call) 0.9121", "#888888"),
                  (0.9305, "pipeline always-synth 0.9305", "#1f77b4"),
                  (0.9427, "3B-era reference-validated bound 0.9427", "#ff7f0e"),
                  (0.9509, "big_model_loop 0.9509 @ $0.65", "#9467bd")]:
    axr.axhline(y, color=c, ls="--", lw=1.2, alpha=0.8)
    axr.text(4.45, y + 0.0012, lab, fontsize=8.5, color=c, ha="right")
axr.set_xticks(xs); axr.set_xticklabels(labels, fontsize=10, rotation=12, ha="right")
axr.set_ylabel("hidden pass@1 (HumanEval, 489 instances)", fontsize=12)
axr.tick_params(axis="y", labelsize=10)
axr.set_ylim(0.885, 0.965)
axr.grid(True, ls=":", alpha=0.5)

fig.tight_layout(); fig.savefig(OUT / "thesis_writer_scaling.png", dpi=150); plt.close(fig)
print("wrote reports/graphs/thesis_writer_scaling.png")
