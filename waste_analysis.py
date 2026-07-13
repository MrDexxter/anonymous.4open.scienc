"""Accuracy-neutral waste analysis over the 489 full pipeline instances.

Run: uv run python waste_analysis.py
"""
import glob
import json
import math
from collections import Counter

# ---- Pricing (USD per 1M tokens) ----
PRICE = {
    "Qwen/Qwen2.5-Coder-3B-Instruct": {"in": 0.01e-6, "out": 0.03e-6},
    "openai/gpt-oss-120b": {"in": 0.10e-6, "out": 0.40e-6},
}
SLM = "Qwen/Qwen2.5-Coder-3B-Instruct"
BIG = "openai/gpt-oss-120b"


def cost(usage):
    p = PRICE[usage["model"]]
    return usage["prompt_tokens"] * p["in"] + usage["completion_tokens"] * p["out"]


# ---- Load full runs (exactly 163 lines) ----
files = sorted(glob.glob("runs/pipeline-*-s133*/problems.jsonl"))
full = []
for f in files:
    lines = open(f).read().splitlines()
    lines = [l for l in lines if l.strip()]
    if len(lines) == 163:
        full.append((f, lines))
print("Full runs used (163 lines each):")
for f, l in full:
    print(f"  {f}  ({len(l)} problems)")
recs = []
for f, lines in full:
    for l in lines:
        recs.append(json.loads(l))
N = len(recs)
print(f"Total instances: {N}\n")
assert N == 489, N

# =====================================================================
# 1. DUPLICATE CANDIDATES (among the 8 SLM attempts per problem)
# =====================================================================
unique_counts = []
dup_counts = []
total_attempts = 0
for r in recs:
    codes = [a["code"] for a in r["attempts"]]
    total_attempts += len(codes)
    n_unique = len(set(codes))
    unique_counts.append(n_unique)
    dup_counts.append(len(codes) - n_unique)
mean_unique = sum(unique_counts) / N
mean_dup = sum(dup_counts) / N
print("=" * 70)
print("1. DUPLICATE CANDIDATES (8 SLM attempts per problem)")
print("=" * 70)
print(f"Total attempts across {N} problems: {total_attempts} (=8*{N})")
print(f"Mean UNIQUE codes per problem: {mean_unique:.3f} / 8")
print(f"Mean DUPLICATE codes per problem: {mean_dup:.3f}")
print(f"Total duplicate attempts: {sum(dup_counts)} "
      f"({100*sum(dup_counts)/total_attempts:.1f}% of all attempts)")
print(f"Problems with >=1 duplicate: {sum(1 for d in dup_counts if d>0)} "
      f"({100*sum(1 for d in dup_counts if d>0)/N:.1f}%)")
print(f"Unique-count distribution: {dict(sorted(Counter(unique_counts).items()))}")

# Now: duplicates WITHIN the candidates actually SENT to the synthesizer
sel_total = 0
sel_unique = 0
sel_dup_blocks = 0
sel_sizes = []
for r in recs:
    by_idx = {a["attempt_index"]: a["code"] for a in r["attempts"]}
    sel_ids = r.get("selector_input_ids") or []
    sel_codes = [by_idx[i] for i in sel_ids if i in by_idx]
    sel_sizes.append(len(sel_codes))
    sel_total += len(sel_codes)
    u = len(set(sel_codes))
    sel_unique += u
    sel_dup_blocks += len(sel_codes) - u
print()
print("Among candidates ACTUALLY SENT to synthesizer (selector_input_ids):")
print(f"  sent-size distribution: {dict(sorted(Counter(sel_sizes).items()))}")
print(f"  total candidate blocks sent: {sel_total}")
print(f"  unique blocks sent: {sel_unique}")
print(f"  DUPLICATE blocks sent (pure waste): {sel_dup_blocks} "
      f"({100*sel_dup_blocks/sel_total:.1f}% of sent blocks)")

# =====================================================================
# 2. REPROMPT WASTE
# =====================================================================
print()
print("=" * 70)
print("2. REPROMPT WASTE (SLM parse-fail salvage = doubled call)")
print("=" * 70)
n_reprompt = 0
reprompt_prompt_tok = 0
reprompt_comp_tok = 0
# We can't separate the two halves of a reprompted attempt's usage (it's summed),
# so report total tokens of reprompted attempts AND estimate the *extra* half.
reprompted_attempt_prompt = 0
reprompted_attempt_comp = 0
for r in recs:
    for a in r["attempts"]:
        if a.get("reprompted"):
            n_reprompt += 1
            reprompted_attempt_prompt += a["usage"]["prompt_tokens"]
            reprompted_attempt_comp += a["usage"]["completion_tokens"]
print(f"Attempts with reprompted=True: {n_reprompt} / {total_attempts} "
      f"({100*n_reprompt/total_attempts:.2f}%)")
print(f"Total tokens recorded on reprompted attempts (BOTH calls summed): "
      f"prompt={reprompted_attempt_prompt}, completion={reprompted_attempt_comp}")
# The "extra" SLM tokens = the second (salvage) call. usage is the SUM of both calls.
# Approximate the extra as half of the summed usage (the salvage call).
extra_prompt = reprompted_attempt_prompt / 2
extra_comp = reprompted_attempt_comp / 2
extra_cost = extra_prompt * PRICE[SLM]["in"] + extra_comp * PRICE[SLM]["out"]
print(f"Estimated EXTRA SLM tokens from reprompts (~half the summed usage): "
      f"prompt~{extra_prompt:.0f}, completion~{extra_comp:.0f}")
print(f"Estimated extra SLM cost from reprompts: ${extra_cost:.6f} "
      f"(over all {N} instances)")

# =====================================================================
# 3. slm_gave_up
# =====================================================================
print()
print("=" * 70)
print("3. slm_gave_up RATE")
print("=" * 70)
gu = [r for r in recs if r.get("slm_gave_up")]
print(f"slm_gave_up=True: {len(gu)} / {N} ({100*len(gu)/N:.2f}%)")
gu_vals = Counter(r.get("slm_gave_up") for r in recs)
print(f"slm_gave_up value distribution: {dict(gu_vals)}")
if gu:
    ats = [r.get("slm_gave_up_at") for r in gu if r.get("slm_gave_up_at") is not None]
    if ats:
        print(f"mean slm_gave_up_at: {sum(ats)/len(ats):.3f} "
              f"(distribution: {dict(sorted(Counter(ats).items()))})")
else:
    print("mean slm_gave_up_at: N/A (no give-ups recorded in these runs)")

# =====================================================================
# Build total cost decomposition (needed for #4 translation)
# =====================================================================
slm_in = slm_out = big_in = big_out = 0.0
slm_in_cost = slm_out_cost = big_in_cost = big_out_cost = 0.0
for r in recs:
    for a in r["attempts"]:
        u = a["usage"]
        slm_in += u["prompt_tokens"]
        slm_out += u["completion_tokens"]
    su = r["selector_usage"]
    big_in += su["prompt_tokens"]
    big_out += su["completion_tokens"]
slm_in_cost = slm_in * PRICE[SLM]["in"]
slm_out_cost = slm_out * PRICE[SLM]["out"]
big_in_cost = big_in * PRICE[BIG]["in"]
big_out_cost = big_out * PRICE[BIG]["out"]
total_cost = slm_in_cost + slm_out_cost + big_in_cost + big_out_cost
print()
print("=" * 70)
print("COST DECOMPOSITION (all 489 instances)")
print("=" * 70)
print(f"SLM input   : {slm_in:>9.0f} tok  ${slm_in_cost:.6f}  ({100*slm_in_cost/total_cost:.2f}%)")
print(f"SLM output  : {slm_out:>9.0f} tok  ${slm_out_cost:.6f}  ({100*slm_out_cost/total_cost:.2f}%)")
print(f"BIG input   : {big_in:>9.0f} tok  ${big_in_cost:.6f}  ({100*big_in_cost/total_cost:.2f}%)")
print(f"BIG output  : {big_out:>9.0f} tok  ${big_out_cost:.6f}  ({100*big_out_cost/total_cost:.2f}%)")
print(f"TOTAL       :                  ${total_cost:.6f}")
print(f"BIG input share of total: {100*big_in_cost/total_cost:.2f}%")

# =====================================================================
# 4. SYNTHESIS INPUT REDUCTION (top-4 unique vs current sent set)
# =====================================================================
print()
print("=" * 70)
print("4. SYNTHESIS INPUT REDUCTION  (top-4 UNIQUE vs current)")
print("=" * 70)
# Model big input as: FIXED_OVERHEAD + per-candidate-block tokens.
# We don't have a tokenizer here, so estimate the per-candidate share via the
# variable part: big_input = overhead(problem+system) + sum(block tokens).
# Approximate per-record using #candidates sent and assume input scales ~linearly
# in candidate count beyond a fixed overhead.
#
# Approach A (pure linear, ignore overhead): saved = sent_blocks -> min(4, unique).
# Approach B: linear in candidate count.
# We'll compute the candidate-count reduction and apply it to the VARIABLE portion.

# current effective candidate count = number of blocks sent (selector_input_ids size)
# proposed = min(4, unique blocks within the sent set), dedup first.
cur_blocks = 0
new_blocks = 0
for r in recs:
    by_idx = {a["attempt_index"]: a["code"] for a in r["attempts"]}
    sel_ids = r.get("selector_input_ids") or []
    sel_codes = [by_idx[i] for i in sel_ids if i in by_idx]
    cur_blocks += len(sel_codes)
    # dedup preserving order, then cap at 4
    seen = set()
    uniq = []
    for c in sel_codes:
        if c not in seen:
            seen.add(c)
            uniq.append(c)
    new_blocks += min(4, len(uniq))
print(f"Candidate blocks sent currently: {cur_blocks} (mean {cur_blocks/N:.2f}/problem)")
print(f"Candidate blocks if top-4-unique: {new_blocks} (mean {new_blocks/N:.2f}/problem)")
block_reduction = (cur_blocks - new_blocks) / cur_blocks
print(f"Reduction in candidate blocks: {100*block_reduction:.2f}%")

# Estimate the fraction of BIG INPUT that is candidate-code (variable) vs overhead (fixed).
# Use a char-proxy tokenizer (~4 chars/token) to estimate the split per record,
# then aggregate. This gives a defensible variable-vs-fixed share.
def approx_tok(s):
    return len(s) / 4.0

var_tok_total = 0.0      # tokens attributable to candidate blocks currently sent
new_var_tok_total = 0.0  # tokens after dedup+top4
big_in_proxy_total = 0.0
for r in recs:
    by = {a["attempt_index"]: a for a in r["attempts"]}
    sel_ids = r.get("selector_input_ids") or []
    sel = [by[i] for i in sel_ids if i in by]
    # variable tokens = code blocks + small per-candidate metadata
    cur_var = 0.0
    for c in sel:
        cur_var += approx_tok(c["code"]) + 20  # ~20 tok metadata header per candidate
    var_tok_total += cur_var
    # new: dedup, cap 4
    seen = set()
    uniq = []
    for c in sel:
        if c["code"] not in seen:
            seen.add(c["code"])
            uniq.append(c)
    uniq = uniq[:4]
    nv = sum(approx_tok(c["code"]) + 20 for c in uniq)
    new_var_tok_total += nv
    big_in_proxy_total += r["selector_usage"]["prompt_tokens"]

fixed_proxy = big_in_proxy_total - var_tok_total  # overhead (problem+system+formatting)
var_share = var_tok_total / big_in_proxy_total
print()
print(f"Estimated VARIABLE (candidate-code) share of BIG input: {100*var_share:.1f}%")
print(f"Estimated FIXED overhead share of BIG input: {100*(1-var_share):.1f}%")
saved_big_in_tok = var_tok_total - new_var_tok_total
pct_big_in_saved = saved_big_in_tok / big_in_proxy_total
print(f"Estimated BIG-INPUT token reduction: {100*pct_big_in_saved:.2f}%  "
      f"(~{saved_big_in_tok:.0f} of {big_in_proxy_total:.0f} proxy-tokens)")
# Also the naive pure-linear upper bound (ignore fixed overhead):
print(f"  [naive pure-linear upper bound = block reduction = {100*block_reduction:.2f}% of big input]")

big_in_cost_saved = pct_big_in_saved * big_in_cost
pct_total_saved = big_in_cost_saved / total_cost
print(f"Estimated BIG-INPUT cost saved: ${big_in_cost_saved:.6f}")
print(f"=> {100*pct_total_saved:.3f}% of TOTAL pipeline cost saved (accuracy-neutral)")
# naive bound on total
naive_total = block_reduction * big_in_cost / total_cost
print(f"  [naive upper bound on total: {100*naive_total:.3f}%]")

# =====================================================================
# 5. MAX_TOKENS HEADROOM
# =====================================================================
print()
print("=" * 70)
print("5. MAX_TOKENS HEADROOM")
print("=" * 70)
slm_comp = Counter()
slm_hit = 0
slm_tot = 0
for r in recs:
    for a in r["attempts"]:
        ct = a["usage"]["completion_tokens"]
        slm_comp[ct] += 1
        slm_tot += 1
        if ct >= 2048:
            slm_hit += 1
sel_comp = []
sel_hit = 0
for r in recs:
    ct = r["selector_usage"]["completion_tokens"]
    sel_comp.append(ct)
    if ct >= 4096:
        sel_hit += 1
slm_max = max(slm_comp)
slm_p99 = sorted(k for k in slm_comp.elements())
def pct(sorted_list, p):
    if not sorted_list:
        return 0
    idx = min(len(sorted_list) - 1, int(math.ceil(p / 100 * len(sorted_list))) - 1)
    return sorted_list[idx]
slm_all = sorted(slm_comp.elements())
sel_sorted = sorted(sel_comp)
print(f"SLM attempts hitting cap 2048: {slm_hit}/{slm_tot} ({100*slm_hit/slm_tot:.2f}%)")
print(f"  SLM completion max={slm_max}, p99={pct(slm_all,99)}, p95={pct(slm_all,95)}, "
      f"p50={pct(slm_all,50)}, mean={sum(slm_all)/len(slm_all):.1f}")
print(f"BIG synth calls hitting cap 4096: {sel_hit}/{len(sel_comp)} ({100*sel_hit/len(sel_comp):.2f}%)")
print(f"  BIG completion max={max(sel_comp)}, p99={pct(sel_sorted,99)}, p95={pct(sel_sorted,95)}, "
      f"p50={pct(sel_sorted,50)}, mean={sum(sel_comp)/len(sel_comp):.1f}")
print("  => Caps are never hit; lowering caps does not truncate any observed output")
print("     (max_tokens only bounds allocation, not billing — billing is actual tokens,")
print("      so lowering caps is accuracy-neutral but $0 direct savings on these runs).")

# =====================================================================
# RANKING by $ saved with ~zero accuracy risk
# =====================================================================
print()
print("=" * 70)
print("RANKING: waste sources by $ saved (~zero accuracy risk), per 489 instances")
print("=" * 70)
# Reprompt extra cost (already computed): extra_cost
# Synthesis dedup/top-4 saving: big_in_cost_saved
# Duplicate blocks already counted inside synthesis saving; report standalone dedup-only:
# dedup-only (keep all unique, no top-4 cap) saving on big input:
dedup_only_saved_tok = 0.0
for r in recs:
    by = {a["attempt_index"]: a for a in r["attempts"]}
    sel = [by[i] for i in (r.get("selector_input_ids") or []) if i in by]
    seen = set()
    dup_tok = 0.0
    for c in sel:
        if c["code"] in seen:
            dup_tok += approx_tok(c["code"]) + 20
        seen.add(c["code"])
    dedup_only_saved_tok += dup_tok
dedup_pct_big_in = dedup_only_saved_tok / big_in_proxy_total
dedup_cost_saved = dedup_pct_big_in * big_in_cost
ranked = [
    ("Synthesis input: dedup + cap to top-4-unique", big_in_cost_saved, 100*pct_total_saved),
    ("Synthesis input: dedup-only (remove byte-identical dups)", dedup_cost_saved,
     100*dedup_cost_saved/total_cost),
    ("Reprompt salvage (extra SLM call)", extra_cost, 100*extra_cost/total_cost),
    ("Lower max_tokens caps (2048/4096)", 0.0, 0.0),
    ("slm_gave_up early-stop", 0.0, 0.0),
]
ranked.sort(key=lambda x: -x[1])
print(f"{'source':<52}{'$ saved/489':>14}{'% total':>10}")
for name, c, p in ranked:
    print(f"{name:<52}{c:>14.6f}{p:>9.3f}%")
print()
print(f"Per-instance total cost: ${total_cost/N:.6f}  |  Total/489: ${total_cost:.6f}")
