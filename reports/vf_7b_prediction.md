# Preregistered predictions — VF-live with a 7B explorer (written BEFORE running)

**Date:** 2026-06-12, before any `vf_live_pipeline.py --config configs/experiments/pipeline_7b_explorer.yaml` run.
**Purpose:** §6.6 found the verification-first cascade *loses* on MBPP with the 3B explorer (0.8949, significantly below baseline, p = 0.027) and explained it via the signal × explorer account: MBPP is the strong-synthesizer / weak-explorer corner, so accepting a verified candidate caps each problem below what synthesis would generate. So far that account is **descriptive**. This experiment tests it **predictively**: strengthen *only* the explorer (3B → 7B, the same single-variable change that moved the native-assert router from below-baseline to cost-dominant in §6), keep the writer (gpt-oss-120b asserts, cached), the loop, and the synthesizer fixed, and see whether the MBPP boundary moves the way the account says it must.

Inputs held fixed: same cached 120b assert suites (authoring already paid), same `explore()` loop, same selector (gpt-oss-120b, same config — `pipeline_7b_explorer.yaml` overlays only `explorer.model`), same seeds {1337, 1338, 1339}, same scoring (original hidden tests only).

## Predictions — MBPP, 7B explorer (the load-bearing arm)

Reference points: VF-3B-MBPP = 0.8949 ± 0.0022, oracle 0.62, accepts 339/771 (44.0%), precision 0.9705, big calls 56.0%; baseline 0.9170; pipeline-7B always-synth 0.9390; native-assert 7B router 0.9209 @ 19.8% big calls.

- **P1 (primary).** The significant deficit vs `baseline` disappears: VF-7B-MBPP pass@1 ≥ 0.91 and the McNemar contrast vs baseline is no longer significantly negative (either n.s. or positive). Point prediction: 0.915–0.935.
- **P2.** Explorer oracle rises to ≥ 0.70 (3B live: 0.62; 7B under native-assert feedback: 0.77; assert feedback may narrow exploration as on HumanEval, but from a higher base).
- **P3.** Acceptance rate rises above 50% (3B: 44.0%) and big-model calls fall below 50% (3B: 56.0%).
- **P4.** Acceptance precision stays ≥ 0.95 (precision is a property of the *signal* — the 120b asserts — not the explorer; 3B: 0.9705).
- **P5.** Loop+synth cost/run falls below the 3B arm's $0.0526 (same explorer token price, fewer escalations), so full cost falls below $0.1103.

## Predictions — HumanEval, 7B explorer (the confirmatory arm)

Reference points: VF-3B-HumanEval = 0.9427 ± 0.0054, oracle 0.7178, accepts 291/489 (59.5%), precision 0.969, big calls 40.5%.

- **P6.** Pass@1 stays significantly above baseline (≥ 0.94 region).
- **P7.** Oracle rises above the 3B live value (≥ 0.75).
- **P8.** Big-model calls fall below 40.5% (more candidates pass all asserts).

## What would falsify the account

If VF-7B-MBPP remains **significantly below baseline** despite the oracle rising materially (P2 holding), then explorer strength does *not* move the acceptance/synthesis trade-off the way the signal × explorer account claims — the synthesizer-dominance term would be the binding constraint independent of explorer strength, and §6.6's boundary-condition explanation would need to be revised from "weak explorer" to "strong synthesizer" as the primary cause. We commit to reporting that outcome in full if it occurs.

*(Results to be appended below after the runs, unedited above this line.)*

---

## Results (appended 2026-06-13 after the runs; nothing above this line was edited)

**MBPP, 7B explorer** (`reports/vf_live_mbpp_7b_results.json`, 771 instances):

| prediction | predicted | observed | verdict |
|---|---|---|---|
| P1 pass@1 / vs baseline | ≥ 0.91, deficit gone (0.915–0.935) | **0.9170 ± 0.0052** — equal to baseline 0.9170 to 4 decimals; McNemar net **+0** (21/21), p = 1.0 | **✓** |
| P2 oracle | ≥ 0.70 | **0.7536** | **✓** |
| P3 accepts > 50%, big < 50% | — | accepts 51.1% (394/771), big **48.9%** | **✓** |
| P4 precision ≥ 0.95 | — | **0.9772** (9 false-accepts/394) | **✓** |
| P5 loop+synth < $0.0526 | — | **$0.0474** (full $0.1052 < $0.1103) | **✓** |

**HumanEval, 7B explorer** (`reports/vf_live_humaneval_7b_results.json`, 489 instances):

| prediction | predicted | observed | verdict |
|---|---|---|---|
| P6 ≥ 0.94, stays significant vs baseline | — | **0.9407 ± 0.0020**, net +14 (25/11), **p = 0.0288** | **✓** |
| P7 oracle ≥ 0.75 | — | **0.7996** | **✓** |
| P8 big calls < 40.5% | — | **34.2%** | **✓** |

**8/8 predictions confirmed.** The single-variable explorer swap moved VF-MBPP from significantly below baseline (−17, p = 0.027) to *exact* baseline parity (net 0) — the boundary crossed as the signal × explorer account predicted. Residual (also as the account implies): VF-MBPP-7B remains significantly below the always-synthesize 7B pipeline (−17, p = 0.0046) — acceptance still caps problems below a strongly-dominating synthesizer; the explorer upgrade moved the cascade to the boundary, not past it. On HumanEval the upgrade acted as a cost lever (big calls 40.5%→34.2%) rather than an accuracy lever (0.9427→0.9407, overlapping seeds), consistent with the signal — already repaired by the 120b writer — being the binding constraint there, with synthesis-rescue covering pool gaps in both cases.
