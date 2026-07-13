import json, glob, statistics
from collections import defaultdict

def load(prefix):
    files = sorted(glob.glob(f'runs/{prefix}-*-s133*/problems.jsonl'))
    files = [f for f in files if sum(1 for _ in open(f)) == 163]
    recs = []
    for f in files:
        for line in open(f):
            recs.append(json.loads(line))
    return files, recs

def is_pass(v):
    return bool(v) and v.get('status') == 'pass' and v.get('passed') == v.get('total') and (v.get('total') or 0) > 0

pfiles, pipe = load('pipeline')
bfiles, base = load('baseline')
print(f"pipeline files: {len(pfiles)}  instances: {len(pipe)}")
print(f"baseline files: {len(bfiles)}  instances: {len(base)}")
print()

# ---- Q1: per-attempt-index completion tokens ----
print("="*70)
print("Q1: Per-attempt-index SLM completion (output) tokens (n=489 instances)")
print("="*70)
by_idx = defaultdict(list)
by_idx_in = defaultdict(list)
for r in pipe:
    for a in r['attempts']:
        idx = a['attempt_index']
        by_idx[idx].append(a['usage']['completion_tokens'])
        by_idx_in[idx].append(a['usage']['prompt_tokens'])
print(f"{'idx':>3} {'n':>5} {'mean_out':>9} {'median_out':>11} {'mean_in':>9} {'median_in':>10}")
for idx in sorted(by_idx):
    o = by_idx[idx]; i = by_idx_in[idx]
    print(f"{idx:>3} {len(o):>5} {statistics.mean(o):>9.1f} {statistics.median(o):>11.1f} {statistics.mean(i):>9.1f} {statistics.median(i):>10.1f}")
all_out = [x for v in by_idx.values() for x in v]
all_in = [x for v in by_idx_in.values() for x in v]
print(f"\nOverall SLM out: mean={statistics.mean(all_out):.1f} median={statistics.median(all_out):.1f} sum={sum(all_out)}")
print(f"Overall SLM in : mean={statistics.mean(all_in):.1f} median={statistics.median(all_in):.1f} sum={sum(all_in)}")

# ---- Q2: synthesis (selector) input/output tokens ----
print()
print("="*70)
print("Q2: Big-model synthesis (selector) tokens per call")
print("="*70)
sel_in = []; sel_out = []
nsel = 0; nsel_null = 0
for r in pipe:
    su = r.get('selector_usage')
    if su is None:
        nsel_null += 1
        continue
    nsel += 1
    sel_in.append(su['prompt_tokens'])
    sel_out.append(su['completion_tokens'])
print(f"synthesis calls present: {nsel}  (null selector_usage: {nsel_null})")
print(f"selector INPUT : mean={statistics.mean(sel_in):.1f} median={statistics.median(sel_in):.1f} sum={sum(sel_in)}")
print(f"selector OUTPUT: mean={statistics.mean(sel_out):.1f} median={statistics.median(sel_out):.1f} sum={sum(sel_out)}")

# baseline big-model prompt size (problem statement only, single big call)
base_prompt = [r['attempts'][0]['usage']['prompt_tokens'] for r in base]
base_out = [r['attempts'][0]['usage']['completion_tokens'] for r in base]
print(f"\nbaseline big-model INPUT  (problem stmt only): mean={statistics.mean(base_prompt):.1f} median={statistics.median(base_prompt):.1f}")
print(f"baseline big-model OUTPUT: mean={statistics.mean(base_out):.1f} median={statistics.median(base_out):.1f}")

# per-task comparison: synthesis input vs baseline input for SAME task_id
# baseline prompt ~ problem statement framing; synthesis prompt = problem + K candidate code blocks
base_by_task = defaultdict(list)
for r in base:
    base_by_task[r['task_id']].append(r['attempts'][0]['usage']['prompt_tokens'])
base_avg_by_task = {t: statistics.mean(v) for t,v in base_by_task.items()}

diffs = []
for r in pipe:
    su = r.get('selector_usage')
    if su is None: continue
    bt = base_avg_by_task.get(r['task_id'])
    if bt is None: continue
    diffs.append((su['prompt_tokens'], bt, su['prompt_tokens']-bt))
syn = statistics.mean([d[0] for d in diffs])
bse = statistics.mean([d[1] for d in diffs])
extra = statistics.mean([d[2] for d in diffs])
print(f"\nPer-matched-task: synthesis_in mean={syn:.1f}  baseline_in mean={bse:.1f}  extra(candidates)={extra:.1f}")
print(f"=> candidate-code portion of synthesis prompt ~ {extra/syn*100:.1f}%   problem-statement portion ~ {bse/syn*100:.1f}%")

# ---- Q3: big model added / destroyed wins ----
print()
print("="*70)
print("Q3: Big-model ADDED vs DESTROYED hidden-test wins (n=489)")
print("="*70)
added = 0; destroyed = 0; both_pass=0; both_fail=0
added_tasks=[]; destroyed_tasks=[]
final_pass=0; any_cand_pass_count=0
for r in pipe:
    final = is_pass(r.get('final_verifier_hidden'))
    any_cand = any(is_pass(a.get('verifier_hidden')) for a in r['attempts'])
    if final: final_pass+=1
    if any_cand: any_cand_pass_count+=1
    if final and not any_cand:
        added += 1; added_tasks.append((r['task_id'], r['seed_base']))
    elif (not final) and any_cand:
        destroyed += 1; destroyed_tasks.append((r['task_id'], r['seed_base']))
    elif final and any_cand:
        both_pass += 1
    else:
        both_fail += 1
print(f"final hidden PASS instances: {final_pass}/489 ({final_pass/489*100:.1f}%)")
print(f"instances with >=1 candidate hidden PASS: {any_cand_pass_count}/489 ({any_cand_pass_count/489*100:.1f}%)")
print(f"ADDED  (final pass, no candidate passed): {added}")
print(f"DESTROYED (candidate passed, final fail): {destroyed}")
print(f"both pass: {both_pass}   both fail: {both_fail}")
print(f"net big-model contribution = added - destroyed = {added-destroyed}")
print(f"ADDED tasks: {added_tasks}")
print(f"DESTROYED tasks: {destroyed_tasks}")

# ---- Q4: verbatim rate ----
print()
print("="*70)
print("Q4: selector_chose_verbatim rate")
print("="*70)
vb = [bool(r.get('selector_chose_verbatim')) for r in pipe]
print(f"verbatim: {sum(vb)}/{len(vb)} = {sum(vb)/len(vb)*100:.1f}%")

# ---- Cost decomposition (4 token streams) ----
print()
print("="*70)
print("COST DECOMPOSITION (USD per 1M: Qwen 0.01in/0.03out ; 120b 0.10in/0.40out)")
print("="*70)
slm_in_tok = sum(all_in)
slm_out_tok = sum(all_out)
big_in_tok = sum(sel_in)
big_out_tok = sum(sel_out)
c_slm_in  = slm_in_tok /1e6*0.01
c_slm_out = slm_out_tok/1e6*0.03
c_big_in  = big_in_tok /1e6*0.10
c_big_out = big_out_tok/1e6*0.40
total = c_slm_in+c_slm_out+c_big_in+c_big_out
print(f"{'stream':<10} {'tokens':>12} {'$/1M':>8} {'cost_usd':>12} {'pct':>7}")
for name, tok, cost in [('slm_in',slm_in_tok,c_slm_in),('slm_out',slm_out_tok,c_slm_out),
                        ('big_in',big_in_tok,c_big_in),('big_out',big_out_tok,c_big_out)]:
    print(f"{name:<10} {tok:>12} {'':>8} {cost:>12.5f} {cost/total*100:>6.1f}%")
print(f"{'TOTAL':<10} {slm_in_tok+slm_out_tok+big_in_tok+big_out_tok:>12} {'':>8} {total:>12.5f} {100.0:>6.1f}%")
print(f"\nper-instance total cost: ${total/489:.6f}")
