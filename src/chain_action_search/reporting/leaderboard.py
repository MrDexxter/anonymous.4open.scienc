from __future__ import annotations

import math
from pathlib import Path
from typing import Optional

from chain_action_search.config import ModelPricing, _load_pricing, _load_yaml
from chain_action_search.reporting.cost import recompute_cost_from_jsonl
from chain_action_search.reporting.summary import compute_summary
from chain_action_search.storage.manifest_writer import read_manifest


def _se(vals: list[float]) -> float:
    n = len(vals)
    if n < 2:
        return 0.0
    mean = sum(vals) / n
    return math.sqrt(sum((x - mean) ** 2 for x in vals) / (n * (n - 1)))


def _mean(vals: list[float]) -> float:
    return sum(vals) / len(vals)


def collect_results(
    runs_dir: str | Path,
    benchmark: str,
    pricing: dict[str, ModelPricing],
    min_problems: int = 100,
    canonical_explorer: Optional[str] = None,
) -> dict[str, dict]:
    """Scan runs_dir for all completed runs matching benchmark.

    Returns {key: {pass: [per_seed], cost: [per_seed], curves: [per_seed], ...}}

    A pipeline label is normally the key. But the same `pipeline` name can be reused for
    runs that differ only in the explorer model (e.g. the MBPP 3B vs 7B explorer-sweep runs
    are all labeled `pipeline`). Pooling those would silently average two distinct
    experimental conditions. So when a pipeline has runs with >1 explorer model, the runs
    whose explorer matches `canonical_explorer` (configs/default.yaml's explorer by default)
    keep the bare pipeline name; the others are split into `{pipeline}·{explorer}` keys.
    Single-explorer pipelines (baseline, big_model_loop, the canonical pipeline) are
    unaffected.
    """
    runs_dir = Path(runs_dir)
    if canonical_explorer is None:
        try:
            canonical_explorer = (_load_yaml("configs/default.yaml") or {}).get("explorer", {}).get("model")
        except Exception:
            canonical_explorer = None

    # First pass: gather every qualifying run with its explorer model.
    raw: list[tuple] = []
    for run_dir in sorted(runs_dir.iterdir()):
        manifest_path = run_dir / "manifest.json"
        jsonl_path = run_dir / "problems.jsonl"
        if not manifest_path.exists() or not jsonl_path.exists():
            continue
        try:
            manifest = read_manifest(run_dir)
        except Exception:
            continue
        if manifest.get("benchmark") != benchmark:
            continue
        if manifest.get("problem_count", 0) < min_problems:
            continue  # skip pilot / limit runs

        summary = compute_summary(str(jsonl_path))
        cost = recompute_cost_from_jsonl(str(jsonl_path), pricing, strict=False) or 0.0
        raw.append((manifest["pipeline"], manifest.get("explorer_model"), summary, cost, manifest.get("seed_base")))

    explorers_by_pipeline: dict[str, set] = {}
    for pipeline, explorer_model, *_ in raw:
        explorers_by_pipeline.setdefault(pipeline, set()).add(explorer_model)

    collected: dict[str, dict] = {}
    for pipeline, explorer_model, summary, cost, seed in raw:
        key = pipeline
        if len(explorers_by_pipeline[pipeline]) > 1 and explorer_model != canonical_explorer:
            key = f"{pipeline}·{(explorer_model or '?').split('/')[-1]}"
        if key not in collected:
            collected[key] = {"pass": [], "cost": [], "curves": [], "seeds": [], "explorer": explorer_model}
        collected[key]["pass"].append(summary["pass_at_1"])
        collected[key]["cost"].append(cost)
        collected[key]["curves"].append(summary.get("early_stop_curve", {}))
        collected[key]["seeds"].append(seed)

    return collected


def build_leaderboard_md(
    data: dict[str, dict],
    benchmark: str,
    n_problems: int,
    out_path: str | Path,
    graph_dir: str = "reports/graphs",
) -> None:
    out_path = Path(out_path)
    order = ["pipeline", "big_model_loop", "baseline", "slm_only"]

    lines = [
        f"# chain-action-search — Leaderboard",
        f"",
        f"**Benchmark:** {benchmark}  |  **Problems:** {n_problems}  |  **Seeds:** N=3 (1337, 1338, 1339)",
        f"",
        f"## Results",
        f"",
        f"| Rank | Pipeline | pass@1 (mean ± SE) | Cost/run (mean ± SE) | Cost/problem | Big-model calls |",
        f"|------|----------|--------------------|----------------------|--------------|-----------------|",
    ]

    rows = []
    for p in order:
        if p not in data:
            continue
        d = data[p]
        mp = _mean(d["pass"])
        sp = _se(d["pass"])
        mc = _mean(d["cost"])
        sc = _se(d["cost"])
        big = {
            "baseline":       "1 per problem",
            "slm_only":       "0",
            "pipeline":       "1 per problem (synthesis only)",
            "big_model_loop": "up to 9 per problem (8 explore + 1 synth)",
        }.get(p, "?")
        rows.append((mp, p, sp, mc, sc, big))

    rows.sort(reverse=True)
    for rank, (mp, p, sp, mc, sc, big) in enumerate(rows, 1):
        medal = {1: "🥇", 2: "🥈", 3: "🥉"}.get(rank, "  ")
        lines.append(
            f"| {medal} {rank} | `{p}` | {mp:.3f} ± {sp:.4f} | ${mc:.4f} ± ${sc:.5f} | ${mc/n_problems:.6f} | {big} |"
        )

    lines += [
        "",
        "## Per-seed breakdown",
        "",
        "| Pipeline | Seed 1337 | Seed 1338 | Seed 1339 |",
        "|----------|-----------|-----------|-----------|",
    ]
    for p in order:
        if p not in data:
            continue
        d = data[p]
        seed_vals = sorted(zip(d["seeds"], d["pass"]))
        cells = " | ".join(f"{v:.3f}" for _, v in seed_vals)
        lines.append(f"| `{p}` | {cells} |")

    lines += [
        "",
        "## Key findings",
        "",
    ]

    if "pipeline" in data and "baseline" in data:
        dp = _mean(data["pipeline"]["pass"]) - _mean(data["baseline"]["pass"])
        dc = _mean(data["pipeline"]["cost"]) - _mean(data["baseline"]["cost"])
        pct = (_mean(data["pipeline"]["cost"]) / _mean(data["baseline"]["cost"]) - 1) * 100
        lines.append(f"- **`pipeline` vs `baseline`:** Δpass@1 = {dp:+.3f}, Δcost = {dc:+.4f} ({pct:+.0f}%)")

    if "slm_only" in data and "baseline" in data:
        dp = _mean(data["slm_only"]["pass"]) - _mean(data["baseline"]["pass"])
        dc = _mean(data["slm_only"]["cost"]) - _mean(data["baseline"]["cost"])
        pct = (_mean(data["slm_only"]["cost"]) / _mean(data["baseline"]["cost"]) - 1) * 100
        lines.append(f"- **`slm_only` vs `baseline`:** Δpass@1 = {dp:+.3f}, Δcost = {dc:+.4f} ({pct:+.0f}%)")

    if "pipeline" in data and "slm_only" in data:
        for p in ["pipeline", "slm_only"]:
            curves = data[p]["curves"]
            if curves and curves[0]:
                k4 = _mean([c.get(4, 0) for c in curves])
                k8 = _mean([c.get(8, 0) for c in curves])
                lines.append(f"- **`{p}` early-stop k=4:** pass@1 = {k4:.3f} (vs k=8: {k8:.3f}) — "
                              f"{'could save ~50% SLM cost' if k4 >= k8 - 0.01 else 'some benefit to full 8 attempts'}")

    lines += [
        "",
        "## Graphs",
        "",
        f"![pass@1 comparison]({graph_dir}/pass_at_1.png)",
        f"![cost comparison]({graph_dir}/cost.png)",
        f"![pareto frontier]({graph_dir}/pareto.png)",
        f"![early-stop curve]({graph_dir}/early_stop.png)",
        f"![per-seed breakdown]({graph_dir}/per_seed.png)",
        "",
        "---",
        "*Generated by `cas leaderboard`. Costs recomputed from raw token counts using `configs/pricing.yaml`.*",
    ]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines))
