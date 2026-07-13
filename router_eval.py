"""Evaluate big-model-skip router variants on the 489 pipeline instances.

Each variant decides, per problem, "easy" (skip big model, take a cheap SLM-side
answer) or "hard" (use the logged big-model final_verifier_hidden).

Accuracy is mean hidden pass@1 over all 489 instances.
big_calls_frac is the fraction of problems routed "hard" (still calling big model).

Cost model: the big-model synthesis call is ~77% of total cost and scales with
big_calls_frac; the SLM cost (~23%) is essentially unchanged (we always run the 8
SLM attempts regardless of routing). So:
    est_total_cost_saving = 0.77 * (1 - big_calls_frac)   [as a fraction of total]
We also compute the ACTUAL big-model share from the logged token counts as a
cross-check on the 77% assumption.
"""
import glob
import json
from collections import Counter

PIPELINE_GLOB = "runs/pipeline-*-s133*/problems.jsonl"

# Pricing (USD per 1M tokens)
PRICE = {
    "Qwen/Qwen2.5-Coder-3B-Instruct": {"in": 0.01, "out": 0.03},
    "openai/gpt-oss-120b": {"in": 0.10, "out": 0.40},
}


def is_pass(v):
    """A verifier result counts as PASS iff status==pass and passed==total and total>0."""
    if not v:
        return False
    return v.get("status") == "pass" and v.get("total", 0) > 0 and v.get("passed") == v.get("total")


def usage_cost(u):
    if not u:
        return 0.0
    p = PRICE.get(u.get("model"))
    if not p:
        return 0.0
    return (u.get("prompt_tokens", 0) * p["in"] + u.get("completion_tokens", 0) * p["out"]) / 1_000_000.0


def load_records():
    files = []
    for path in sorted(glob.glob(PIPELINE_GLOB)):
        with open(path) as f:
            lines = f.readlines()
        if len(lines) != 163:
            continue
        files.append(path)
        for line in lines:
            yield json.loads(line)


def candidate_passes_public(att):
    return att.get("parse_ok") and is_pass(att.get("verifier_public"))


# ---- router variants ----------------------------------------------------
# Each returns (is_easy: bool, easy_hidden_pass: bool|None)
# easy_hidden_pass is the hidden outcome of the cheap SLM-side answer the router
# would take. None means the variant produced no easy answer (=> treated as hard).

def pick_best_public_passing(atts):
    """The 'best public-passing candidate': earliest attempt (lowest index) that
    parses and passes all public tests. Returns its hidden-pass bool, or None."""
    for att in sorted(atts, key=lambda a: a.get("attempt_index", 0)):
        if candidate_passes_public(att):
            return is_pass(att.get("verifier_hidden"))
    return None


def r1_naive(rec):
    atts = rec["attempts"]
    hidden = pick_best_public_passing(atts)
    if hidden is None:
        return False, None
    return True, hidden


def r3_first_try(rec):
    atts = rec["attempts"]
    a0 = next((a for a in atts if a.get("attempt_index") == 0), None)
    if a0 is not None and candidate_passes_public(a0):
        return True, is_pass(a0.get("verifier_hidden"))
    return False, None


def _consensus_groups(atts):
    """Group parsed candidates by byte-identical code; return list of
    (code, count, members) sorted by count desc, then earliest index."""
    by_code = {}
    for att in atts:
        if not att.get("parse_ok"):
            continue
        code = att.get("code")
        if code is None:
            continue
        by_code.setdefault(code, []).append(att)
    groups = []
    for code, members in by_code.items():
        earliest = min(m.get("attempt_index", 0) for m in members)
        groups.append((code, len(members), earliest, members))
    groups.sort(key=lambda g: (-g[1], g[2]))
    return groups


def make_r2_consensus_k(k):
    def variant(rec):
        atts = rec["attempts"]
        for code, count, earliest, members in _consensus_groups(atts):
            if count >= k:
                # that code must pass public tests; verifier_public is identical
                # across byte-identical code, so check any member.
                rep = members[0]
                if is_pass(rep.get("verifier_public")):
                    # route to that consensus code's hidden result
                    return True, is_pass(rep.get("verifier_hidden"))
                # most-common group passing public failed -> fall through to
                # smaller groups that still meet >=k AND pass public
            # if this group has count<k, all following also <k -> stop
            if count < k:
                break
        return False, None
    return variant


def r4_strong_consensus(rec):
    """Easy iff the MOST COMMON code string among candidates appears >=3 times
    AND passes public; route to that code's hidden result. Else hard."""
    atts = rec["attempts"]
    groups = _consensus_groups(atts)
    if not groups:
        return False, None
    code, count, earliest, members = groups[0]  # most common
    if count >= 3 and is_pass(members[0].get("verifier_public")):
        return True, is_pass(members[0].get("verifier_hidden"))
    return False, None


def r5_always_hard(rec):
    return False, None


VARIANTS = [
    ("R1_naive", "easy iff >=1 candidate passes all public tests; take earliest public-passing candidate's hidden result", r1_naive),
    ("R2_consensus_k2", "easy iff >=2 byte-identical candidates AND that code passes public; route to consensus hidden", make_r2_consensus_k(2)),
    ("R2_consensus_k3", "easy iff >=3 byte-identical candidates AND that code passes public; route to consensus hidden", make_r2_consensus_k(3)),
    ("R2_consensus_k4", "easy iff >=4 byte-identical candidates AND that code passes public; route to consensus hidden", make_r2_consensus_k(4)),
    ("R3_first_try", "easy iff attempt 0 passes all public tests; take attempt 0 hidden result", r3_first_try),
    ("R4_strong_consensus", "easy iff most-common code appears >=3 times AND passes public; route to it; else hard", r4_strong_consensus),
    ("R5_always_hard", "never skip big model (current pipeline anchor)", r5_always_hard),
]


def main():
    records = list(load_records())
    n = len(records)
    assert n == 489, f"expected 489 instances, got {n}"

    # actual big-model cost share cross-check
    total_slm = 0.0
    total_big = 0.0
    baseline_big_correct = 0  # current pipeline accuracy
    for rec in records:
        for att in rec["attempts"]:
            total_slm += usage_cost(att.get("usage"))
        total_big += usage_cost(rec.get("selector_usage"))
        if is_pass(rec.get("final_verifier_hidden")):
            baseline_big_correct += 1
    actual_big_share = total_big / (total_slm + total_big)
    current_acc = baseline_big_correct / n

    print(f"Instances: {n} (3 seeds x 163)")
    print(f"Current pipeline accuracy (final_verifier_hidden): {current_acc:.4f}")
    print(f"Actual big-model cost share (from logged tokens): {actual_big_share:.4f}")
    print(f"  total SLM cost ${total_slm:.4f} | total big cost ${total_big:.4f}")
    print()

    BIG_SHARE = 0.77  # per task spec

    rows = []
    for name, rule, fn in VARIANTS:
        correct = 0
        big_calls = 0
        for rec in records:
            easy, easy_hidden = fn(rec)
            if easy:
                # take cheap SLM-side answer
                correct += 1 if easy_hidden else 0
            else:
                big_calls += 1
                correct += 1 if is_pass(rec.get("final_verifier_hidden")) else 0
        acc = correct / n
        bcf = big_calls / n
        saving_spec = BIG_SHARE * (1 - bcf)
        saving_actual = actual_big_share * (1 - bcf)
        rows.append((name, rule, acc, bcf, saving_spec, saving_actual))

    hdr = f"{'variant':22} {'acc':>7} {'dAcc(pp)':>9} {'big_frac':>9} {'save%(.77)':>11} {'save%(act)':>11}"
    print(hdr)
    print("-" * len(hdr))
    for name, rule, acc, bcf, ss, sa in rows:
        dpp = (acc - current_acc) * 100
        print(f"{name:22} {acc:7.4f} {dpp:+9.2f} {bcf:9.4f} {ss*100:10.1f}% {sa*100:10.1f}%")

    print()
    # Which keep acc >= 0.928, ranked by most big-model calls cut?
    THRESH = 0.928
    ok = [(name, acc, bcf, ss) for (name, rule, acc, bcf, ss, sa) in rows
          if acc >= THRESH and name != "R5_always_hard"]
    ok.sort(key=lambda r: r[2])  # lowest big_frac first = most cut
    print(f"Variants keeping acc >= {THRESH} (excluding always-hard anchor):")
    if ok:
        for name, acc, bcf, ss in ok:
            print(f"  {name}: acc={acc:.4f}, big_frac={bcf:.4f}, est saving={ss*100:.1f}%")
    else:
        print("  NONE. On HumanEval the big model cannot be safely skipped by these routers.")

    # machine-readable dump for the structured output
    print()
    print("JSON_DUMP_START")
    out = []
    for name, rule, acc, bcf, ss, sa in rows:
        out.append({
            "name": name, "rule": rule, "accuracy": round(acc, 4),
            "big_calls_frac": round(bcf, 4),
            "save_pct_spec": round(ss * 100, 1),
            "save_pct_actual": round(sa * 100, 1),
        })
    print(json.dumps({"current_acc": round(current_acc, 4),
                      "actual_big_share": round(actual_big_share, 4),
                      "rows": out}, indent=2))
    print("JSON_DUMP_END")


if __name__ == "__main__":
    main()
