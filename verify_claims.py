import json, glob

# Pricing USD per 1M tokens
PRICE = {
    "Qwen/Qwen2.5-Coder-3B-Instruct": {"in": 0.01 / 1e6, "out": 0.03 / 1e6},
    "openai/gpt-oss-120b": {"in": 0.10 / 1e6, "out": 0.40 / 1e6},
}

def cost(usage):
    if not usage:
        return 0.0, 0.0
    m = usage["model"]
    p = PRICE[m]
    return usage["prompt_tokens"] * p["in"], usage["completion_tokens"] * p["out"]

def load_163(pattern):
    recs = []
    for f in sorted(glob.glob(pattern)):
        with open(f) as fh:
            lines = fh.readlines()
        if len(lines) != 163:
            continue
        for ln in lines:
            recs.append(json.loads(ln))
    return recs

def is_pass(v):
    return bool(v) and v.get("status") == "pass" and v.get("passed") == v.get("total") and (v.get("total") or 0) > 0

pipe = load_163("runs/pipeline-*-s133*/problems.jsonl")
base = load_163("runs/baseline-*-s133*/problems.jsonl")
print(f"pipeline instances: {len(pipe)}")
print(f"baseline instances: {len(base)}")

# ---- C1 / C2: cost decomposition over all pipeline instances ----
slm_in = slm_out = big_in = big_out = 0.0
sel_total = 0.0  # selector (big synthesis) total
attempts_total = 0.0  # SLM exploration total
for r in pipe:
    # attempts = SLM exploration
    for a in r["attempts"]:
        ci, co = cost(a["usage"])
        attempts_total += ci + co
        m = a["usage"]["model"]
        if m == "Qwen/Qwen2.5-Coder-3B-Instruct":
            slm_in += ci; slm_out += co
        else:
            big_in += ci; big_out += co
    # selector = big synthesis call
    ci, co = cost(r.get("selector_usage"))
    sel_total += ci + co
    big_in += ci; big_out += co

total = slm_in + slm_out + big_in + big_out
print("\n==== C1/C2 cost decomposition (pipeline, all instances) ====")
print(f"total $        = {total:.6f}")
print(f"selector(big synth) total $ = {sel_total:.6f}  ({sel_total/total*100:.2f}%)")
print(f"attempts(SLM expl) total $  = {attempts_total:.6f}  ({attempts_total/total*100:.2f}%)")
print(f"  big_in  = {big_in:.6f} ({big_in/total*100:.2f}%)")
print(f"  big_out = {big_out:.6f} ({big_out/total*100:.2f}%)")
print(f"  slm_in  = {slm_in:.6f} ({slm_in/total*100:.2f}%)")
print(f"  slm_out = {slm_out:.6f} ({slm_out/total*100:.2f}%)")
# sanity: sel_total should == big from selector only; attempts may include big? check
# attempts_total vs slm-only sum
print(f"check: attempts_total == slm_in+slm_out ? {attempts_total:.6f} vs {slm_in+slm_out:.6f}")

# ---- C3: selector $/163 vs baseline total $/163 ----
print("\n==== C3 selector per-run vs baseline per-run ====")
sel_per163 = sel_total / 489 * 163  # = sel_total/3 since 489=163*3
sel_per163_alt = sel_total / len(pipe) * 163
base_total = 0.0
for r in base:
    for a in r["attempts"]:
        ci, co = cost(a["usage"])
        base_total += ci + co
    ci, co = cost(r.get("selector_usage"))
    base_total += ci + co
base_per163 = base_total / len(base) * 163
print(f"pipeline selector total $ over {len(pipe)} inst = {sel_total:.6f}")
print(f"pipeline selector $ per 163 (per-seed) = {sel_per163:.6f}")
print(f"baseline total $ over {len(base)} inst = {base_total:.6f}")
print(f"baseline $ per 163 (per-seed) = {base_per163:.6f}")
print(f"selector > baseline? {sel_per163 > base_per163}")

# ---- C4: final pass@1 vs exploration oracle ----
print("\n==== C4 final pass@1 vs exploration oracle ====")
final_pass = sum(1 for r in pipe if is_pass(r["final_verifier_hidden"]))
oracle = sum(1 for r in pipe if any(is_pass(a.get("verifier_hidden")) for a in r["attempts"]))
n = len(pipe)
print(f"final pass@1 = {final_pass}/{n} = {final_pass/n:.4f}")
print(f"exploration oracle (any attempt hidden-pass) = {oracle}/{n} = {oracle/n:.4f}")
print(f"final EXCEEDS oracle? {final_pass/n > oracle/n}  (diff = {(final_pass-oracle)/n*100:+.2f}pp)")

# ---- C5: naive router ----
# best public-passing candidate verbatim when one exists, else big-model final
print("\n==== C5 naive router ====")
router_correct = 0
used_big = 0
for r in pipe:
    # find candidate(s) that pass public tests
    pub_passers = [a for a in r["attempts"] if is_pass(a.get("verifier_public"))]
    if pub_passers:
        # "best" public-passing candidate: take first by attempt order (best = first that passes)
        # tie-break: highest public passed, then earliest attempt_index
        chosen = max(pub_passers, key=lambda a: (a["verifier_public"]["passed"], -a["attempt_index"]))
        # but "best ... when one exists" — take it verbatim, judge on hidden
        if is_pass(chosen.get("verifier_hidden")):
            router_correct += 1
    else:
        used_big += 1
        if is_pass(r["final_verifier_hidden"]):
            router_correct += 1
n = len(pipe)
print(f"router accuracy = {router_correct}/{n} = {router_correct/n:.4f}")
print(f"used big model on {used_big}/{n} = {used_big/n:.4f}")
print(f"delta vs final pass@1 = {(router_correct-final_pass)/n*100:+.2f}pp")

# C5 variant: 'best' = earliest public-passing candidate (first in attempt order)
router_correct2 = 0
for r in pipe:
    pub_passers = sorted([a for a in r["attempts"] if is_pass(a.get("verifier_public"))], key=lambda a: a["attempt_index"])
    if pub_passers:
        chosen = pub_passers[0]
        if is_pass(chosen.get("verifier_hidden")):
            router_correct2 += 1
    else:
        if is_pass(r["final_verifier_hidden"]):
            router_correct2 += 1
print(f"[variant earliest-public] router accuracy = {router_correct2}/{n} = {router_correct2/n:.4f}")

# ---- C6: best public-passing candidate verbatim ALONE (no big model ever) ----
print("\n==== C6 best public-passing verbatim, no big model ====")
# When no candidate passes public, no answer -> counts as fail
c6_correct = 0
c6_have = 0
for r in pipe:
    pub_passers = [a for a in r["attempts"] if is_pass(a.get("verifier_public"))]
    if pub_passers:
        c6_have += 1
        chosen = max(pub_passers, key=lambda a: (a["verifier_public"]["passed"], -a["attempt_index"]))
        if is_pass(chosen.get("verifier_hidden")):
            c6_correct += 1
print(f"best-public-verbatim hidden pass@1 = {c6_correct}/{n} = {c6_correct/n:.4f}")
print(f"(problems with a public-passing candidate: {c6_have}/{n} = {c6_have/n:.4f})")
# variant: earliest
c6b = 0
for r in pipe:
    pub_passers = sorted([a for a in r["attempts"] if is_pass(a.get("verifier_public"))], key=lambda a: a["attempt_index"])
    if pub_passers and is_pass(pub_passers[0].get("verifier_hidden")):
        c6b += 1
print(f"[variant earliest-public] = {c6b}/{n} = {c6b/n:.4f}")
