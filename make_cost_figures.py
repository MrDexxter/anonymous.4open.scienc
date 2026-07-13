"""Generate cost-analysis figures for analysis.md, matching the house graph style.
Computes everything from the full-run JSONL (reproducible). Writes to reports/graphs/cost_*.png.

Run: uv run python make_cost_figures.py
"""
import json, glob
from collections import defaultdict
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

# ── house palette (reporting/graphs.py) ─────────────────────────────────
C = {"baseline": "#4878CF", "slm_only": "#6ACC65", "pipeline": "#D65F5F"}
STREAM_C = {  # token-stream colors (big = warm/dark, slm = cool/light)
    "big_out": "#8C1D1D", "big_in": "#D65F5F",
    "slm_out": "#2E7D32", "slm_in": "#A5D6A7",
}
PRICE = {"Qwen/Qwen2.5-Coder-3B-Instruct": (0.01, 0.03),
         "openai/gpt-oss-120b": (0.10, 0.40)}
BIG = "openai/gpt-oss-120b"
NSEED = 3

def full_runs(prefix):
    return [p for p in sorted(glob.glob(f"runs/{prefix}-*-s133*/problems.jsonl"))
            if sum(1 for _ in open(p)) == 163]

def load(paths):
    recs = []
    for p in paths:
        recs += [json.loads(l) for l in open(p)]
    return recs

def vr_pass(vr):
    return bool(vr) and vr["status"] == "pass" and vr["passed"] == vr["total"] and vr["total"] > 0
def pub_full(vr):
    return bool(vr) and vr["total"] > 0 and vr["passed"] == vr["total"]

PIPE = load(full_runs("pipeline"))
BASE = load(full_runs("baseline"))
SLM  = load(full_runs("slm_only"))
print(f"loaded pipeline={len(PIPE)} baseline={len(BASE)} slm_only={len(SLM)}")

# ── cost-stream accounting ──────────────────────────────────────────────
def streams(recs):
    s = defaultdict(float)  # dollars
    for r in recs:
        calls = list(r.get("attempts", []))
        if r.get("selector_usage"):
            calls.append({"usage": r["selector_usage"]})
        for c in calls:
            u = c["usage"]; m = u["model"]
            pin, pout = PRICE[m]
            side = "big" if m == BIG else "slm"
            s[f"{side}_in"]  += u["prompt_tokens"]     * pin  / 1e6
            s[f"{side}_out"] += u["completion_tokens"] * pout / 1e6
    return s

# ════════════════════════════════════════════════════════════════════════
# FIG 1 — cost composition (stacked, per-run $) across the 3 pipelines
# ════════════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(8, 4.6))
pipes = ["baseline", "slm_only", "pipeline"]
recs_by = {"baseline": BASE, "slm_only": SLM, "pipeline": PIPE}
order = ["slm_in", "slm_out", "big_in", "big_out"]
labels = {"slm_in": "SLM input", "slm_out": "SLM output",
          "big_in": "Big-model input", "big_out": "Big-model output"}
x = np.arange(len(pipes))
bottoms = np.zeros(len(pipes))
per_run = {p: {k: streams(recs_by[p])[k] / NSEED for k in order} for p in pipes}
for k in order:
    vals = np.array([per_run[p][k] for p in pipes])
    ax.bar(x, vals, bottom=bottoms, width=0.55, color=STREAM_C[k], label=labels[k],
           edgecolor="white", linewidth=0.6)
    bottoms += vals
totals = [sum(per_run[p].values()) for p in pipes]
for xi, tot in zip(x, totals):
    ax.text(xi, tot + max(totals) * 0.015, f"${tot:.4f}", ha="center", va="bottom",
            fontsize=12, fontweight="bold")
# No in-figure title or callout: the caption carries the message (journal style),
# and the 48.3% big-output share is stated in the caption/text.
ax.set_xticks(x); ax.set_xticklabels(
    ["Baseline", "SLM-only", "Pipeline"], fontsize=13)
ax.set_ylabel("Cost per run (USD, 163 problems)", fontsize=13)
ax.tick_params(axis="y", labelsize=11)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(fontsize=11, loc="upper left", frameon=False)
ax.set_ylim(0, max(totals) * 1.18)
fig.tight_layout(); fig.savefig("reports/graphs/cost_composition.png", dpi=150); plt.close(fig)

# ════════════════════════════════════════════════════════════════════════
# FIG 2 — synthesizer marginal value: it GENERATES beyond the candidate pool
# ════════════════════════════════════════════════════════════════════════
n = len(PIPE)
best_pub_verbatim = oracle = final = 0
for r in PIPE:
    hid = [vr_pass(a["verifier_hidden"]) for a in r["attempts"]]
    pub = [pub_full(a["verifier_public"]) for a in r["attempts"]]
    final += vr_pass(r["final_verifier_hidden"])
    oracle += any(hid)
    pidx = [i for i, p in enumerate(pub) if p]
    best_pub_verbatim += hid[pidx[0]] if pidx else 0
vals = [best_pub_verbatim / n, oracle / n, final / n]
names = ["Best public-passing\ncandidate (no big model)",
         "Exploration oracle\n(any candidate, hidden)",
         "Pipeline final\n(big-model synthesis)"]
cols = ["#9E9E9E", "#6ACC65", "#D65F5F"]
fig, ax = plt.subplots(figsize=(7, 4.4))
bars = ax.bar(np.arange(3), vals, width=0.55, color=cols)
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width()/2, v + 0.012, f"{v:.3f}",
            ha="center", va="bottom", fontsize=12, fontweight="bold")
ax.axhline(final/n, color="#D65F5F", ls="--", lw=1, alpha=0.6)
# No in-figure title or callout arrow: the caption states the +3.1 pp margin.
ax.set_xticks(np.arange(3)); ax.set_xticklabels(names, fontsize=11)
ax.set_ylabel("pass@1 (hidden tests)", fontsize=13)
ax.tick_params(axis="y", labelsize=11)
ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1.0))
ax.set_ylim(0, 1.05)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig("reports/graphs/cost_synth_value.png", dpi=150); plt.close(fig)

# ════════════════════════════════════════════════════════════════════════
# FIG 3 — router trade-off: accuracy vs cost saved (no router does both)
# ════════════════════════════════════════════════════════════════════════
BIG_SHARE = streams(PIPE)["big_in"] + streams(PIPE)["big_out"]
TOT = sum(streams(PIPE).values())
big_share = BIG_SHARE / TOT  # ~0.774

def router_eval(easy_pick):
    """easy_pick(record)->(is_easy, hidden_bool_if_easy). big call iff not easy."""
    acc = big_calls = 0
    for r in PIPE:
        easy, hid_easy = easy_pick(r)
        if easy:
            acc += hid_easy
        else:
            acc += vr_pass(r["final_verifier_hidden"]); big_calls += 1
    return acc / len(PIPE), big_calls / len(PIPE)

def naive(r):
    pub = [pub_full(a["verifier_public"]) for a in r["attempts"]]
    pidx = [i for i, p in enumerate(pub) if p]
    if pidx:
        return True, vr_pass(r["attempts"][pidx[0]]["verifier_hidden"])
    return False, None

def first_try(r):
    a0 = r["attempts"][0]
    if pub_full(a0["verifier_public"]):
        return True, vr_pass(a0["verifier_hidden"])
    return False, None

def consensus(k):
    def f(r):
        codes = defaultdict(list)
        for a in r["attempts"]:
            codes[a["code"]].append(a)
        for code, group in codes.items():
            if len(group) >= k and pub_full(group[0]["verifier_public"]):
                return True, vr_pass(group[0]["verifier_hidden"])
        return False, None
    return f

# (label dx, dy) in points, and ha, tuned to avoid collisions
anchor_acc = sum(vr_pass(r["final_verifier_hidden"]) for r in PIPE)/len(PIPE)
vr_pass_anchor = anchor_acc
variants = [
    ("Current — always synthesize\n(anchor: 0.930, 0% saved)", 0.0, anchor_acc, "#D65F5F", "*", (10, -24), "left"),
]
specs = [
    ("R2 consensus k=2\n(only safe one)", consensus(2), (12,   9), "left"),
    ("R3 first-try (attempt 0)",          first_try,    (12,  10), "left"),
    ("R1 naive (any public pass)",        naive,        (12, -18), "left"),
]
for name, fn, off, ha in specs:
    acc, frac = router_eval(fn)
    saving = big_share * (1 - frac)
    variants.append((name, saving, acc, "#4878CF", "o", off, ha))

fig, ax = plt.subplots(figsize=(7.6, 4.8))
FLOOR = 0.928
ax.axhspan(0, FLOOR, color="#FFE0E0", alpha=0.6, zorder=0)
ax.axhline(FLOOR, color="#D65F5F", ls="--", lw=1)
ax.text(0.36, FLOOR - 0.004, "accuracy floor 0.928 (−0.3 pp)", color="#D65F5F",
        fontsize=8, va="top", ha="right")
for name, saving, acc, col, mk, off, ha in variants:
    ax.scatter(saving, acc, s=170 if mk == "*" else 90, color=col, marker=mk,
               zorder=3, edgecolor="white", linewidth=1)
    ax.annotate(name, (saving, acc), textcoords="offset points",
                xytext=off, ha=ha, fontsize=8, fontweight="bold")
ax.set_xlabel("Estimated total cost saved (fraction)")
ax.set_ylabel("pass@1 (hidden tests)")
ax.xaxis.set_major_formatter(mticker.PercentFormatter(xmax=1.0))
ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1.0))
ax.set_title("Figure 3 — Big-model-skip routers on HumanEval\n"
             "The routers that save cost fall below the accuracy floor; "
             "the safe one saves ~nothing", fontsize=10)
ax.set_ylim(0.86, 0.95); ax.set_xlim(-0.03, 0.46)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig("reports/graphs/cost_router_tradeoff.png", dpi=150); plt.close(fig)

# ════════════════════════════════════════════════════════════════════════
# FIG 4 — per-attempt SLM token profile (input grows, output flat)
# ════════════════════════════════════════════════════════════════════════
ins = defaultdict(list); outs = defaultdict(list)
for r in PIPE:
    for a in r["attempts"]:
        ins[a["attempt_index"]].append(a["usage"]["prompt_tokens"])
        outs[a["attempt_index"]].append(a["usage"]["completion_tokens"])
ks = sorted(ins)
mean_in = [np.mean(ins[k]) for k in ks]
mean_out = [np.mean(outs[k]) for k in ks]
fig, ax = plt.subplots(figsize=(7, 4.2))
ax.plot(ks, mean_in, marker="o", color="#A5D6A7", lw=2, label="SLM input (prompt) tokens")
ax.plot(ks, mean_out, marker="s", color="#2E7D32", lw=2, label="SLM output (completion) tokens")
ax.fill_between(ks, mean_in, color="#A5D6A7", alpha=0.15)
ax.annotate("input grows with accumulated\nfeedback → cache-friendly prefix",
            xy=(ks[-1], mean_in[-1]), xytext=(3.1, mean_in[-1] + 60), fontsize=8,
            color="#2E7D32", arrowprops=dict(arrowstyle="->", color="#2E7D32", lw=1))
ax.set_xlabel("Exploration attempt index")
ax.set_ylabel("Mean tokens per call")
ax.set_title("Figure 4 — SLM token profile across the 8 attempts\n"
             "Output is flat (~200–360); input grows 256→780 as feedback accumulates", fontsize=10)
ax.set_xticks(ks)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(fontsize=8, frameon=False)
ax.set_ylim(0, max(mean_in) * 1.2)
fig.tight_layout(); fig.savefig("reports/graphs/cost_token_profile.png", dpi=150); plt.close(fig)

print("wrote reports/graphs/cost_composition.png, cost_synth_value.png, "
      "cost_router_tradeoff.png, cost_token_profile.png")
print(f"sanity: big_share={big_share:.3f}  anchor_acc={vr_pass_anchor:.4f}  "
      f"oracle={oracle/n:.4f}  best_pub={best_pub_verbatim/n:.4f}")
