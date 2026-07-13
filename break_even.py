#!/usr/bin/env python3
"""Analytical cost model + break-even analysis for every routed cascade (offline, $0).

The thesis's dollar conclusions are measured at one price point (Nscale, 2026-06).
This script turns them into a *model* so they generalize:

  Expected cascade cost   C(x) = c_loop + x * B1
  Baseline cost           C_b(x) = x * c_base1
where x scales the big model's current price (SLM price held fixed) and
B1 = escalated-synthesis dollars + (VF only) test-authoring dollars at x=1.

  * Break-even price scale  x* = c_loop / (c_base1 - B1): the cascade is cheaper than
    one big-model call for every x > x*. Expressed also as the minimum big:SLM input-price
    ratio r* = 10 * x* (current ratio is 10x input / 13.3x output).
  * Break-even escalation   tau* = (c_base1 - c_loop - c_author1) / sbar: the highest
    escalation rate at which the cascade still undercuts the baseline at current prices
    (sbar = mean synthesis cost per escalated problem).
  * RouterBench-style reference points for the native MBPP routers (closed-form, no RNG):
    random deferral at the same escalation rate (accuracy of routing without the signal)
    and the selection-oracle ceiling (skip exactly when a correct candidate exists).

Native-router rows replay the logged pipeline runs with mbpp_router.py's exact policy
(skip synthesis iff any candidate STRICTLY passes the public assert; accept the best
public-passer; charge the logged synthesis cost on escalation). VF rows read the
vf_live_*_instances.jsonl files, which carry per-instance explore/synth dollars.

    uv run python break_even.py          # table + reports/break_even.json + figure
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from final_results import FULL, PRICING, _passed, _record_cost, _usage_cost, discover

WRITER = "openai/gpt-oss-120b"
CUR_IN_RATIO = PRICING["openai/gpt-oss-120b"].input_per_1m / PRICING["Qwen/Qwen2.5-Coder-3B-Instruct"].input_per_1m


def isp(v) -> bool:
    return bool(v) and v.get("status") == "pass" and v.get("passed") == v.get("total") and (v.get("total") or 0) > 0


def explore_cost(rec) -> float:
    return sum(_usage_cost(a["usage"]) for a in rec["attempts"])


def top1(rec):
    """The ranker's first candidate: public pass-rate desc, attempt asc, parse_ok first."""
    def pr(a):
        v = a.get("verifier_public") or {}
        return (v.get("passed") or 0) / (v.get("total") or 1) if v.get("total") else 0.0
    cands = sorted(rec["attempts"], key=lambda a: (-pr(a), a["attempt_index"], 0 if a.get("parse_ok") else 1))
    return cands[0] if cands else None


def native_router(seed_recs: dict[int, list]) -> dict:
    """Replay mbpp_router.py's any_pub policy; decompose dollars; add oracle/random refs."""
    n_seeds = len(seed_recs)
    N = corr = esc = 0
    loop_tot = esc_synth_tot = 0.0
    top1_ok = pool_oracle = anchor_ok = 0
    esc_synth_costs = []
    oracle_esc_synth = 0.0
    oracle_esc = oracle_corr = 0
    for recs in seed_recs.values():
        for r in recs:
            N += 1
            loop_tot += explore_cost(r)
            anchor = isp(r["final_verifier_hidden"])
            anchor_ok += anchor
            pool_correct = any(isp(a.get("verifier_hidden")) for a in r["attempts"])
            pool_oracle += pool_correct
            t1 = top1(r)
            top1_ok += bool(t1) and isp(t1.get("verifier_hidden"))
            pub = [a for a in r["attempts"] if isp(a.get("verifier_public"))]
            if pub:
                best = max(pub, key=lambda a: (a["verifier_public"]["passed"], -a["attempt_index"]))
                corr += isp(best.get("verifier_hidden"))
            else:
                esc += 1
                sc = _usage_cost(r["selector_usage"]) if r.get("selector_usage") else 0.0
                esc_synth_tot += sc
                esc_synth_costs.append(sc)
                corr += anchor
            # selection-oracle ceiling: skip iff a hidden-correct candidate exists, else synth
            if pool_correct:
                oracle_corr += 1
            else:
                oracle_esc += 1
                oracle_corr += anchor
                oracle_esc_synth += _usage_cost(r["selector_usage"]) if r.get("selector_usage") else 0.0
    tau = esc / N
    sbar = (esc_synth_tot / esc) if esc else 0.0
    out = {
        "n": N, "acc": corr / N, "tau": tau,
        "c_loop_run": loop_tot / n_seeds,
        "esc_synth_run": esc_synth_tot / n_seeds,
        "c_author_run": 0.0,
        "cost_run": (loop_tot + esc_synth_tot) / n_seeds,
        "sbar_per_escalation": sbar,
        "anchor_acc": anchor_ok / N,
        "top1_acc_all": top1_ok / N,
        "pool_oracle": pool_oracle / N,
        # closed-form random deferral at the same tau (expectation over uniform accept sets)
        "random_acc_same_tau": (1 - tau) * (top1_ok / N) + tau * (anchor_ok / N),
        "oracle_ceiling_acc": oracle_corr / N,
        "oracle_tau": oracle_esc / N,
        "oracle_cost_run": (loop_tot + oracle_esc_synth) / n_seeds,
    }
    return out


def authoring_cost_run(bench: str) -> float:
    sub = (Path("runs/gentests") / WRITER.replace("/", "_")) if bench == "humaneval" \
        else (Path("runs/gentests_vf") / f"{WRITER.replace('/', '_')}_{bench}")
    p = PRICING[WRITER]
    tot = 0.0
    for f in sub.glob("*.json"):
        d = json.loads(f.read_text())
        tot += d.get("prompt_tokens", 0) * p.input_per_1m / 1e6 + d.get("completion_tokens", 0) * p.output_per_1m / 1e6
    return tot / 3.0  # amortized over the 3 seeds it serves (matches vf_live_pipeline.py)


def vf_arm(bench: str, tag: str) -> dict | None:
    inst = Path(f"reports/vf_live_{bench}{tag}_instances.jsonl")
    if not inst.exists() and bench == "humaneval" and tag == "":
        inst = Path("reports/vf_live_instances.jsonl")  # legacy pre-bench-suffix name
    if not inst.exists():
        return None
    rows = [json.loads(ln) for ln in inst.read_text().splitlines()]
    seeds = sorted({r["seed"] for r in rows})
    n_seeds = len(seeds)
    N = len(rows)
    esc = sum(r["big_call"] for r in rows)
    author = authoring_cost_run(bench)
    return {
        "n": N, "acc": sum(r["hidden_pass"] for r in rows) / N,
        "tau": esc / N,
        "c_loop_run": sum(r["explore_cost"] for r in rows) / n_seeds,
        "esc_synth_run": sum(r["synth_cost"] for r in rows) / n_seeds,
        "c_author_run": author,
        "cost_run": (sum(r["cost"] for r in rows)) / n_seeds + author,
        "sbar_per_escalation": (sum(r["synth_cost"] for r in rows) / esc) if esc else 0.0,
    }


def break_even(cfg: dict, c_base_run: float) -> dict:
    B1 = cfg["esc_synth_run"] + cfg["c_author_run"]
    denom = c_base_run - B1
    x_star = (cfg["c_loop_run"] / denom) if denom > 0 else math.inf
    # Escalation budget at current prices: synthesis dollars scale linearly with tau
    # (esc_synth_run was measured at tau_obs), loop + authoring do not.
    headroom = c_base_run - cfg["c_loop_run"] - cfg["c_author_run"]
    if cfg["esc_synth_run"] > 0 and cfg["tau"] > 0:
        tau_star = cfg["tau"] * headroom / cfg["esc_synth_run"]
        tau_star = max(0.0, min(tau_star, 1.0))
    else:
        tau_star = math.inf if headroom > 0 else 0.0
    return {"big_dollars_run": B1, "x_star": x_star, "ratio_star_input": CUR_IN_RATIO * x_star,
            "tau_star": tau_star,
            "cheaper_at_current_prices": cfg["cost_run"] < c_base_run}


def main() -> None:
    groups = discover()

    def base_cost(bench: str) -> float:
        sr = next(sr for (b, p, e), sr in groups.items() if b == bench and p == "baseline")
        return sum(sum(_record_cost(r) for r in recs) for recs in sr.values()) / len(sr)

    def base_acc(bench: str) -> float:
        sr = next(sr for (b, p, e), sr in groups.items() if b == bench and p == "baseline")
        rows = [r for recs in sr.values() for r in recs]
        return sum(_passed(r["final_verifier_hidden"]) for r in rows) / len(rows)

    arms: list[tuple[str, str, dict]] = []  # (label, bench, cfg)
    for exp, lab in [("Qwen/Qwen2.5-Coder-3B-Instruct", "native router, 3B (MBPP)"),
                     ("Qwen/Qwen2.5-Coder-7B-Instruct", "native router, 7B (MBPP)")]:
        sr = next((sr for (b, p, e), sr in groups.items() if b == "mbpp" and p == "pipeline" and e == exp), None)
        if sr:
            arms.append((lab, "mbpp", native_router(sr)))
    for bench, tag, lab in [("humaneval", "", "VF-live, 3B (HumanEval)"),
                            ("humaneval", "_7b", "VF-live, 7B (HumanEval)"),
                            ("mbpp", "", "VF-live, 3B (MBPP)"),
                            ("mbpp", "_7b", "VF-live, 7B (MBPP)")]:
        cfg = vf_arm(bench, tag)
        if cfg and cfg["n"] == FULL[bench] * 3:
            arms.append((lab, bench, cfg))

    out = {"current_input_ratio": CUR_IN_RATIO, "baselines": {}, "arms": {}}
    print(f"{'arm':<28}{'acc':<8}{'tau':<7}{'c_loop':<9}{'big$/run':<10}{'cost/run':<10}"
          f"{'x*':<7}{'ratio*':<8}{'tau*':<7}")
    print("-" * 96)
    for label, bench, cfg in arms:
        cb, ab = base_cost(bench), base_acc(bench)
        out["baselines"][bench] = {"cost_run": cb, "acc": ab}
        be = break_even(cfg, cb)
        row = {**cfg, **be, "benchmark": bench, "baseline_cost_run": cb, "baseline_acc": ab}
        out["arms"][label] = row
        fmt = lambda v, w: (f"{v:<{w}.3f}" if math.isfinite(v) else f"{'—':<{w}}")
        print(f"{label:<28}{cfg['acc']:<8.4f}{cfg['tau']:<7.3f}${cfg['c_loop_run']:<8.4f}"
              f"${be['big_dollars_run']:<9.4f}${cfg['cost_run']:<9.4f}"
              f"{fmt(be['x_star'], 7)}{fmt(be['ratio_star_input'], 8)}{fmt(be['tau_star'], 7)}")
        if "random_acc_same_tau" in cfg:
            print(f"{'':<28}refs: random-defer@tau acc={cfg['random_acc_same_tau']:.4f}  "
                  f"oracle ceiling={cfg['oracle_ceiling_acc']:.4f}@tau={cfg['oracle_tau']:.3f}"
                  f"(${cfg['oracle_cost_run']:.4f})  top1(all)={cfg['top1_acc_all']:.4f}")
        if cfg["c_author_run"] > 0:
            # authored tests are a per-problem artifact: over repeated traffic the authoring
            # term amortizes toward 0, leaving loop + escalated synthesis
            cfg_a = {**cfg, "c_author_run": 0.0, "cost_run": cfg["cost_run"] - cfg["c_author_run"]}
            be_a = break_even(cfg_a, cb)
            row["amortized"] = {**be_a, "cost_run": cfg_a["cost_run"]}
            print(f"{'':<28}amortized (authoring→0): cost/run=${cfg_a['cost_run']:.4f}  "
                  f"x*={fmt(be_a['x_star'], 6)} ratio*={fmt(be_a['ratio_star_input'], 6)} "
                  f"tau*={fmt(be_a['tau_star'], 6)}")

    print("\nReading: x* = fraction of the CURRENT big-model price at which the cascade stops being"
          "\ncheaper than one big-model call (SLM price fixed); ratio* = the implied minimum big:SLM"
          "\ninput-price ratio (current = 10). tau* = max escalation rate that stays cheaper at x=1.")

    Path("reports/break_even.json").write_text(json.dumps(out, indent=2))
    print("\n[wrote reports/break_even.json]")

    # ---- figure: cost vs big-model price scale ----
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=False)
    xs = [v / 100 for v in range(2, 301)]
    for ax, bench, title in [(axes[0], "humaneval", "HumanEval"), (axes[1], "mbpp", "MBPP")]:
        if bench not in out["baselines"]:
            continue
        cb = out["baselines"][bench]["cost_run"]
        ax.plot(xs, [x * cb for x in xs], "k--", lw=1.6, label="baseline (1 big call)")
        for label, row in out["arms"].items():
            if row["benchmark"] != bench:
                continue
            ys = [row["c_loop_run"] + x * row["big_dollars_run"] for x in xs]
            xstar_lab = f"x*={row['x_star']:.3f}" if math.isfinite(row["x_star"]) else "never cheaper"
            (ln,) = ax.plot(xs, ys, lw=1.8, label=f"{label.split(' (')[0]}  ({xstar_lab})")
            if math.isfinite(row["x_star"]) and 0.02 <= row["x_star"] <= 3:
                ax.plot(row["x_star"], row["x_star"] * cb, "o", ms=6, color=ln.get_color())
        ax.axvline(1.0, color="gray", lw=0.8, ls=":")
        ax.text(1.0, ax.get_ylim()[1] * 0.02, " current price", fontsize=8, color="gray")
        ax.set_xscale("log")
        ax.set_xlabel("big-model price scale x (SLM price fixed)", fontsize=11)
        ax.set_ylabel("cost per run (USD)", fontsize=11)
        ax.set_title(title)
        ax.legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig("reports/graphs/thesis_break_even.png", dpi=160)
    print("[wrote reports/graphs/thesis_break_even.png]")


if __name__ == "__main__":
    main()
