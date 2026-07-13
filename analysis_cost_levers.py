"""Ad-hoc cost-lever analysis. Reads the full pipeline JSONL runs and computes:
  (1) the actual token/cost breakdown (SLM explore vs big-model synth, in vs out),
  (2) per-attempt output-token distribution (where the SLM spend goes),
  (3) counterfactual accuracy + cost for several cost-reduction levers, using the
      already-logged per-candidate hidden verifier results — NO new tokens spent.

Run: uv run python analysis_cost_levers.py
"""
import json, glob, statistics as st

# Nscale pricing, USD per 1M tokens (configs/pricing.yaml)
PRICE = {
    "Qwen/Qwen2.5-Coder-3B-Instruct": (0.01, 0.03),
    "openai/gpt-oss-120b": (0.10, 0.40),
}
def cost(model, pin, pout):
    i, o = PRICE[model]
    return pin * i / 1e6 + pout * o / 1e6

PIPE = sorted(glob.glob("runs/pipeline-*-s133*/problems.jsonl"))
PIPE = [p for p in PIPE if sum(1 for _ in open(p)) == 163]   # full runs only

def vr_pass(vr):
    return vr and vr["status"] == "pass" and vr["passed"] == vr["total"] and vr["total"] > 0
def pub_full_pass(vr):
    return vr and vr["total"] > 0 and vr["passed"] == vr["total"]

def load(path):
    return [json.loads(l) for l in open(path)]

# ── aggregate accumulators ──────────────────────────────────────────────
slm_in = slm_out = big_in = big_out = 0
attempt_out = {}          # attempt_index -> list of completion_tokens
n_problems = 0
n_seeds = len(PIPE)

# counterfactual counters (summed across all problems & seeds)
final_pass = 0            # current pipeline hidden pass
oracle_pass = 0          # ANY candidate passes hidden (exploration ceiling)
bestpub_pass = 0         # best public-passing candidate passes hidden (no big model)
verbatim = 0             # selector just copied a candidate
big_added_value = 0      # final passed but best-public-passing candidate did NOT
big_destroyed = 0        # best-public-passing candidate passed but final did NOT
has_pub_passer = 0       # at least one candidate passes all public tests
routed_pass = 0          # router: easy->best-pub-candidate, hard->big-model final
routed_big_calls = 0     # how many big-model calls the router would make
# early-stop-after-first-public-pass + buffer B: does a hidden-passer survive truncation?
EARLY_BUF = 1
early_attempts_used = 0  # total SLM attempts under adaptive early stop
early_hidden_survives = 0

for path in PIPE:
    for rec in load(path):
        n_problems += 1
        attempts = rec["attempts"]
        # token tallies
        for a in attempts:
            u = a["usage"]
            slm_in += u["prompt_tokens"]; slm_out += u["completion_tokens"]
            attempt_out.setdefault(a["attempt_index"], []).append(u["completion_tokens"])
        su = rec.get("selector_usage")
        if su:
            big_in += su["prompt_tokens"]; big_out += su["completion_tokens"]

        # candidate-level hidden/public outcomes
        hid = [vr_pass(a["verifier_hidden"]) for a in attempts]
        pub = [pub_full_pass(a["verifier_public"]) for a in attempts]
        fin = vr_pass(rec["final_verifier_hidden"])
        final_pass += fin
        any_hidden = any(hid)
        oracle_pass += any_hidden

        # best public-passing candidate (ranker order: pub desc, attempt asc) -> its hidden
        pub_idx = [i for i, p in enumerate(pub) if p]
        if pub_idx:
            has_pub_passer += 1
            best_i = pub_idx[0]                    # earliest public-passer
            bp_hidden = hid[best_i]
        else:
            best_i = None
            bp_hidden = False
        bestpub_pass += bp_hidden
        verbatim += 1 if rec.get("selector_chose_verbatim") else 0
        if fin and not bp_hidden: big_added_value += 1
        if bp_hidden and not fin: big_destroyed += 1

        # ROUTER: if a candidate passes all public tests -> take it verbatim (no big model);
        # else escalate to big-model synthesis (use the logged final result).
        if pub_idx:
            routed_pass += bp_hidden
        else:
            routed_pass += fin
            routed_big_calls += 1

        # ADAPTIVE EARLY STOP: stop EARLY_BUF attempts after the first public pass.
        if pub_idx:
            stop_at = min(len(attempts) - 1, pub_idx[0] + EARLY_BUF)
        else:
            stop_at = len(attempts) - 1
        early_attempts_used += (stop_at + 1)
        early_hidden_survives += any(hid[: stop_at + 1])

tot = n_problems
print(f"Full pipeline runs: {n_seeds} seeds x {tot//n_seeds} problems = {tot} problem-instances\n")

# ── 1. cost breakdown ───────────────────────────────────────────────────
slm_cost = cost("Qwen/Qwen2.5-Coder-3B-Instruct", slm_in, slm_out)
big_cost = cost("openai/gpt-oss-120b", big_in, big_out)
slm_in_c  = cost("Qwen/Qwen2.5-Coder-3B-Instruct", slm_in, 0)
slm_out_c = cost("Qwen/Qwen2.5-Coder-3B-Instruct", 0, slm_out)
big_in_c  = cost("openai/gpt-oss-120b", big_in, 0)
big_out_c = cost("openai/gpt-oss-120b", 0, big_out)
total = slm_cost + big_cost
print("=== 1. ACTUAL COST BREAKDOWN (summed over all problem-instances) ===")
print(f"  SLM explore : in {slm_in:>9,} tok (${slm_in_c:.4f})  out {slm_out:>9,} tok (${slm_out_c:.4f})  => ${slm_cost:.4f}  ({100*slm_cost/total:.0f}%)")
print(f"  big synth   : in {big_in:>9,} tok (${big_in_c:.4f})  out {big_out:>9,} tok (${big_out_c:.4f})  => ${big_cost:.4f}  ({100*big_cost/total:.0f}%)")
print(f"  TOTAL ${total:.4f}   per-problem ${total/tot:.6f}   per-run(163) ${total/n_seeds:.4f}")
print(f"  cost split: big-model OUT ${big_out_c:.4f} | SLM OUT ${slm_out_c:.4f} | big IN ${big_in_c:.4f} | SLM IN ${slm_in_c:.4f}")
print(f"  --> OUTPUT tokens are {100*(slm_out_c+big_out_c)/total:.0f}% of all cost; INPUT only {100*(slm_in_c+big_in_c)/total:.0f}%\n")

# ── 2. per-attempt output-token distribution ────────────────────────────
print("=== 2. SLM OUTPUT TOKENS BY ATTEMPT INDEX (mean per call) ===")
for k in sorted(attempt_out):
    vals = attempt_out[k]
    print(f"  attempt {k}: n={len(vals):4d}  mean_out={st.mean(vals):7.1f}  median={st.median(vals):6.0f}")
print()

# ── 3. counterfactual levers ────────────────────────────────────────────
print("=== 3. COUNTERFACTUAL ACCURACY (fraction of problem-instances) ===")
print(f"  current pipeline final pass@1      : {final_pass/tot:.4f}")
print(f"  oracle (any candidate passes hidden): {oracle_pass/tot:.4f}   <- exploration ceiling")
print(f"  best public-passing cand verbatim   : {bestpub_pass/tot:.4f}   <- NO big model at all")
print(f"  ROUTER (easy=verbatim, hard=big)    : {routed_pass/tot:.4f}")
print()
print("=== 4. BIG-MODEL MARGINAL VALUE ===")
print(f"  selector chose verbatim            : {verbatim}/{tot} = {100*verbatim/tot:.1f}% of calls just copied a candidate")
print(f"  >=1 candidate passes all public    : {has_pub_passer}/{tot} = {100*has_pub_passer/tot:.1f}%")
print(f"  big model ADDED value (fixed a loss): {big_added_value}/{tot} = {100*big_added_value/tot:.1f}%")
print(f"  big model DESTROYED value (broke win): {big_destroyed}/{tot} = {100*big_destroyed/tot:.1f}%")
print()
print("=== 5. ROUTER COST ===")
big_per_call = big_cost / tot          # avg big-model cost per problem (all problems call it now)
router_big_cost = big_per_call * routed_big_calls
print(f"  big-model calls now    : {tot}  (every problem)")
print(f"  big-model calls (router): {routed_big_calls}  ({100*routed_big_calls/tot:.0f}% of problems)")
print(f"  big-model cost now     : ${big_cost:.4f}")
print(f"  big-model cost (router): ${router_big_cost:.4f}   saving ${big_cost-router_big_cost:.4f} ({100*(big_cost-router_big_cost)/total:.0f}% of TOTAL)")
print(f"  router total cost      : ${slm_cost+router_big_cost:.4f}  vs current ${total:.4f}  (-{100*(total-(slm_cost+router_big_cost))/total:.0f}%)")
print()
print("=== 6. ADAPTIVE EARLY-STOP (stop {} attempts after first public pass) ===".format(EARLY_BUF))
print(f"  mean SLM attempts/problem now      : 8.00")
print(f"  mean SLM attempts/problem (early)  : {early_attempts_used/tot:.2f}")
print(f"  hidden-passer still in truncated set: {early_hidden_survives/tot:.4f}  (vs oracle {oracle_pass/tot:.4f})")
print(f"  attempts saved                     : {100*(8*tot-early_attempts_used)/(8*tot):.0f}% of SLM calls")
