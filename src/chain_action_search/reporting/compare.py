from __future__ import annotations

import csv
import io
from pathlib import Path
from typing import Optional

from chain_action_search.reporting.summary import aggregate_seeds, compute_summary
from chain_action_search.storage.manifest_writer import read_manifest


def compare_runs(
    run_ids: list[str],
    output_dir: str,
    benchmark: Optional[str] = None,
    csv_path: Optional[str] = None,
) -> list[dict]:
    """Build a comparison table across run_ids.

    Groups runs by (pipeline, benchmark, seed_base) and computes
    mean ± SE across seeds when multiple seeds exist.
    """
    output_dir = Path(output_dir)
    rows = []

    for run_id in run_ids:
        run_dir = output_dir / run_id
        try:
            manifest = read_manifest(run_dir)
        except FileNotFoundError:
            continue

        if benchmark and manifest.get("benchmark") != benchmark:
            continue

        jsonl_path = run_dir / "problems.jsonl"
        if not jsonl_path.exists():
            continue

        summary = compute_summary(str(jsonl_path))
        rows.append(
            {
                "run_id": run_id,
                "pipeline": manifest.get("pipeline"),
                "benchmark": manifest.get("benchmark"),
                "seed_base": manifest.get("seed_base"),
                **summary,
            }
        )

    if csv_path:
        _write_csv(rows, csv_path)

    return rows


def _write_csv(rows: list[dict], path: str) -> None:
    if not rows:
        return
    keys = list(rows[0].keys())
    flat_keys = [k for k in keys if k != "early_stop_curve" and k != "per_seed"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=flat_keys, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def format_table(rows: list[dict]) -> str:
    """Return a human-readable comparison table string."""
    if not rows:
        return "(no runs found)"

    header = f"{'RUN_ID':<45} {'PIPELINE':<12} {'BENCH':<10} {'SEED':<6} {'PASS@1':<8} {'COST_USD':<12}"
    lines = [header, "-" * len(header)]
    for r in rows:
        cost = r.get("total_cost_usd")
        cost_str = f"{cost:.4f}" if cost is not None else "N/A"
        lines.append(
            f"{r['run_id']:<45} "
            f"{str(r.get('pipeline','')):<12} "
            f"{str(r.get('benchmark','')):<10} "
            f"{str(r.get('seed_base','')):<6} "
            f"{r.get('pass_at_1', 0):<8.3f} "
            f"{cost_str:<12}"
        )
    return "\n".join(lines)
