from __future__ import annotations

import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Optional

import typer
from rich.console import Console
from rich.table import Table

app = typer.Typer(help="chain-action-search — inference-time search framework", add_completion=False)
console = Console()


def _get_git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL
        ).decode().strip()
    except Exception:
        return "nogit"


def _make_run_id(pipeline: str, benchmark: str, seed_base: int) -> str:
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    sha = _get_git_sha()
    return f"{pipeline}-{benchmark}-{ts}-{sha}-s{seed_base}"


# ── ping ───────────────────────────────────────────────────────────────────────

@app.command()
def ping(
    model: str = typer.Option(..., help="Model name to ping"),
    config: str = typer.Option("configs/default.yaml", help="Config file"),
) -> None:
    """Send a 1-token request to verify Nscale connectivity."""
    from chain_action_search.config import load_config
    from chain_action_search.llm.client import LLMClient

    cfg = load_config(config)
    client = LLMClient(base_url=cfg.base_url, api_key=cfg.api_key, timeout_s=cfg.llm.timeout_s)

    content, usage = client.complete(
        model=model,
        messages=[{"role": "user", "content": "Reply with exactly: pong"}],
        temperature=0.0,
        max_tokens=5,
    )
    console.print(f"[green]OK[/green] model={model} content={content!r} tokens={usage.total_tokens}")


# ── snapshot-datasets ──────────────────────────────────────────────────────────

@app.command(name="snapshot-datasets")
def snapshot_datasets(
    config: str = typer.Option("configs/default.yaml", help="Config file"),
    benchmark: Optional[str] = typer.Option(None, help="Only snapshot this benchmark"),
) -> None:
    """Download HuggingFace datasets to local disk."""
    from chain_action_search.benchmarks.registry import get_adapter
    from chain_action_search.config import load_config

    cfg = load_config(config)
    benchmarks_to_snap = [benchmark] if benchmark else ["humaneval", "mbpp"]

    for bench in benchmarks_to_snap:
        bench_cfg = getattr(cfg.benchmarks, bench)
        console.print(f"Snapshotting [bold]{bench}[/bold] → {bench_cfg.snapshot_dir}")
        adapter = get_adapter(bench)
        adapter.load(bench_cfg.snapshot_dir, bench_cfg.revision)
        console.print(f"  revision={adapter.revision()} problems={len(adapter)}")


# ── show-problem ───────────────────────────────────────────────────────────────

@app.command(name="show-problem")
def show_problem(
    benchmark: str = typer.Argument(...),
    task_id: str = typer.Argument(...),
    config: str = typer.Option("configs/default.yaml", help="Config file"),
) -> None:
    """Display a normalized problem (prompt + test suite)."""
    from chain_action_search.benchmarks.registry import get_adapter
    from chain_action_search.config import load_config

    cfg = load_config(config)
    bench_cfg = getattr(cfg.benchmarks, benchmark)
    adapter = get_adapter(benchmark)
    adapter.load(bench_cfg.snapshot_dir, bench_cfg.revision)

    problem = adapter.get_by_id(task_id)
    console.print(f"[bold]{problem.task_id}[/bold] — {problem.benchmark}")
    console.print(f"Entry point: {problem.entry_point}")
    console.print("\n[bold]Prompt:[/bold]")
    console.print(problem.prompt)
    console.print(f"\n[bold]Public tests[/bold] ({len(problem.tests.public)}):")
    for tc in problem.tests.public:
        console.print(f"  [{tc.kind}] {tc.name}: {tc.driver_snippet[:80]}")
    console.print(f"\n[bold]Hidden tests[/bold] ({len(problem.tests.hidden)}):")
    for tc in problem.tests.hidden[:5]:
        console.print(f"  [{tc.kind}] {tc.name}: {tc.driver_snippet[:80]}")
    if len(problem.tests.hidden) > 5:
        console.print(f"  ... and {len(problem.tests.hidden) - 5} more")


# ── verify ─────────────────────────────────────────────────────────────────────

@app.command()
def verify(
    benchmark: str = typer.Option(...),
    task_id: str = typer.Option(...),
    code_file: Path = typer.Option(...),
    config: str = typer.Option("configs/default.yaml", help="Config file"),
) -> None:
    """Verify a code file against a benchmark problem's test suite."""
    from chain_action_search.benchmarks.registry import get_adapter
    from chain_action_search.config import load_config
    from chain_action_search.verifier.runner import verify as run_verify

    cfg = load_config(config)
    bench_cfg = getattr(cfg.benchmarks, benchmark)
    adapter = get_adapter(benchmark)
    adapter.load(bench_cfg.snapshot_dir, bench_cfg.revision)

    problem = adapter.get_by_id(task_id)
    code = code_file.read_text()

    vr_pub = run_verify(code, problem.tests, public_only=True, sandbox_cfg=cfg.sandbox, entry_point=problem.entry_point)
    vr_hid = run_verify(code, problem.tests, public_only=False, sandbox_cfg=cfg.sandbox, entry_point=problem.entry_point)

    console.print(f"Public  ({len(problem.tests.public)} tests): {vr_pub.status} — {vr_pub.passed}/{vr_pub.total} passed")
    console.print(f"Hidden  ({len(problem.tests.hidden)} tests): {vr_hid.status} — {vr_hid.passed}/{vr_hid.total} passed")
    if vr_hid.failures:
        console.print("[red]Failures:[/red]")
        for f in vr_hid.failures[:3]:
            console.print(f"  {f.test_name}: {f.error_type}: {f.error_message}")


# ── run ────────────────────────────────────────────────────────────────────────

@app.command()
def run(
    config: str = typer.Option(..., help="Experiment config file (e.g. configs/experiments/pipeline.yaml)"),
    benchmark: str = typer.Option(..., help="humaneval | mbpp"),
    seed_base: Optional[int] = typer.Option(None, help="Override seed_base (default: all from config)"),
    limit: Optional[int] = typer.Option(None, help="Cap number of problems"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Use FakeLLMClient — no tokens spent"),
    output_dir: Optional[str] = typer.Option(None, help="Override output directory"),
) -> None:
    """Run a pipeline on a benchmark."""
    import warnings
    from chain_action_search.config import load_config, validate_pricing, redact_config
    from chain_action_search.benchmarks.registry import get_adapter

    cfg = load_config(config)
    if output_dir:
        cfg = cfg.model_copy(update={"run": cfg.run.model_copy(update={"output_dir": output_dir})})

    pipeline_name = cfg.pipeline
    if not pipeline_name:
        console.print("[red]Error:[/red] config must specify pipeline (baseline|pipeline|slm_only)")
        raise typer.Exit(1)

    # Pricing validation
    missing = validate_pricing(cfg)
    if missing and cfg.pricing_strict:
        console.print(f"[yellow]Warning:[/yellow] No pricing for: {missing} — cost_usd will be None")

    # Load benchmark
    bench_cfg = getattr(cfg.benchmarks, benchmark)
    adapter = get_adapter(benchmark)
    adapter.load(bench_cfg.snapshot_dir, bench_cfg.revision)

    skip_ids = set(bench_cfg.skip_task_ids)
    all_problems = [p for p in adapter if p.task_id not in skip_ids]
    if limit:
        all_problems = all_problems[:limit]

    seed_bases = [seed_base] if seed_base is not None else cfg.run.seed_bases

    for sb in seed_bases:
        _run_single(
            pipeline_name=pipeline_name,
            benchmark=benchmark,
            problems=all_problems,
            skip_ids=list(skip_ids),
            seed_base=sb,
            cfg=cfg,
            dry_run=dry_run,
            dataset_revision=adapter.revision(),
        )


def _run_single(
    *,
    pipeline_name: str,
    benchmark: str,
    problems: list,
    skip_ids: list[str],
    seed_base: int,
    cfg,
    dry_run: bool,
    dataset_revision: Optional[str],
) -> None:
    import json
    from chain_action_search.config import redact_config
    from chain_action_search.llm.client import LLMClient
    from chain_action_search.llm.fake_client import FakeLLMClient
    from chain_action_search.storage.jsonl_writer import JSONLWriter
    from chain_action_search.storage.manifest_writer import write_manifest
    from chain_action_search.storage.sqlite_index import SQLiteIndex
    from chain_action_search.types import RunManifest

    run_id = _make_run_id(pipeline_name, benchmark, seed_base)
    run_dir = Path(cfg.run.output_dir) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    console.print(f"\n[bold]Run:[/bold] {run_id}")
    console.print(f"  pipeline={pipeline_name} benchmark={benchmark} seed_base={seed_base} problems={len(problems)} dry_run={dry_run}")

    if dry_run:
        canonical = {p.task_id: p.canonical_solution or "" for p in problems}
        client_a = FakeLLMClient(canonical)
        client_b = client_a
    else:
        client_a = LLMClient(base_url=cfg.base_url, api_key=cfg.api_key, timeout_s=cfg.llm.timeout_s)
        client_b = client_a

    pipeline = _build_pipeline(pipeline_name, run_id=run_id, client_a=client_a, client_b=client_b, cfg=cfg, seed_base=seed_base)

    # Pre-flight check
    _preflight(pipeline, problems[0] if problems else None, cfg)

    # Write manifest
    explorer_model = cfg.explorer.model if pipeline_name != "baseline" else cfg.baseline.model
    selector_model = cfg.selector.model if pipeline_name in ("pipeline", "big_model_loop") else (
        cfg.slm_only_synthesizer.model if pipeline_name == "slm_only" else None
    )
    manifest = RunManifest(
        run_id=run_id,
        git_sha=_get_git_sha(),
        seed_base=seed_base,
        config_snapshot=redact_config(cfg),
        pipeline=pipeline_name,
        benchmark=benchmark,
        problem_count=len(problems),
        skipped_task_ids=skip_ids,
        explorer_model=explorer_model,
        selector_model=selector_model,
        dataset_revisions={benchmark: dataset_revision},
        platform=platform.platform(),
        started_at=datetime.now(timezone.utc).isoformat(),
    )
    write_manifest(run_dir, manifest)

    db = SQLiteIndex(cfg.run.sqlite_path)
    db.upsert_run(manifest, skipped_count=len(skip_ids))

    jsonl_path = run_dir / "problems.jsonl"
    completed = 0

    with JSONLWriter(jsonl_path) as writer:
        def on_result(record):
            nonlocal completed
            writer.write(record)
            db.upsert_problem(record)
            completed += 1
            status = record.final_verifier_hidden.status
            color = "green" if status == "pass" else "red"
            console.print(f"  [{color}]{status}[/{color}] {record.task_id} ({completed}/{len(problems)})")

        pipeline.run_all(
            problems,
            max_workers=cfg.run.problems_in_parallel,
            on_result=on_result,
        )

    console.print(f"\n[bold]Done.[/bold] JSONL: {jsonl_path}  SQLite: {cfg.run.sqlite_path}")


def _build_pipeline(pipeline_name: str, *, run_id: str, client_a, client_b, cfg, seed_base: int):
    from chain_action_search.pipelines.baseline import BaselinePipeline
    from chain_action_search.pipelines.pipeline import BigModelLoopPipeline, MainPipeline, SLMOnlyPipeline

    if pipeline_name == "baseline":
        return BaselinePipeline(run_id=run_id, client=client_a, cfg=cfg, seed_base=seed_base)
    if pipeline_name == "pipeline":
        return MainPipeline(run_id=run_id, explorer_client=client_a, selector_client=client_b, cfg=cfg, seed_base=seed_base)
    if pipeline_name == "big_model_loop":
        # Same explorer loop as `pipeline`; the big model occupies the explorer slot via
        # cfg.explorer.model. explore() is reused unchanged (invariant #3).
        return BigModelLoopPipeline(run_id=run_id, explorer_client=client_a, selector_client=client_b, cfg=cfg, seed_base=seed_base)
    if pipeline_name == "slm_only":
        return SLMOnlyPipeline(run_id=run_id, client=client_a, cfg=cfg, seed_base=seed_base)
    raise ValueError(f"Unknown pipeline: {pipeline_name!r}")


def _preflight(pipeline, sample_problem, cfg) -> None:
    """Minimal pre-flight: run one problem end-to-end, fail fast on misconfig."""
    if sample_problem is None:
        return
    console.print("[dim]Pre-flight check...[/dim]")
    try:
        record = pipeline.run(sample_problem, problem_index=0)
        assert record.run_id, "run_id missing"
        assert record.final_code is not None, "final_code missing"
        console.print("[dim]Pre-flight OK[/dim]")
    except Exception as e:
        console.print(f"[red]Pre-flight FAILED:[/red] {e}")
        raise typer.Exit(1)


# ── report ─────────────────────────────────────────────────────────────────────

@app.command()
def report(
    run_id: str = typer.Argument(...),
    output_dir: str = typer.Option("./runs", help="Runs directory"),
) -> None:
    """Print a summary report for a single run."""
    from chain_action_search.reporting.summary import compute_summary
    from chain_action_search.storage.manifest_writer import read_manifest

    run_dir = Path(output_dir) / run_id
    try:
        manifest = read_manifest(run_dir)
    except FileNotFoundError:
        console.print(f"[red]Run not found:[/red] {run_dir}")
        raise typer.Exit(1)

    jsonl_path = run_dir / "problems.jsonl"
    summary = compute_summary(str(jsonl_path))

    console.print(f"\n[bold]Run:[/bold] {run_id}")
    console.print(f"  pipeline={manifest.get('pipeline')} benchmark={manifest.get('benchmark')} seed={manifest.get('seed_base')}")
    console.print(f"  pass@1 = {summary['pass_at_1']:.3f} ({summary['passed']}/{summary['total_problems']})")
    cost = summary.get("total_cost_usd")
    console.print(f"  cost_usd = {cost:.4f}" if cost is not None else "  cost_usd = N/A")
    console.print(f"  tokens  = {summary['total_prompt_tokens']}p + {summary['total_completion_tokens']}c")

    curve = summary.get("early_stop_curve", {})
    if curve:
        console.print("\n  Early-stop curve (hidden pass@1 if stopped at attempt k):")
        for k, rate in sorted(curve.items()):
            console.print(f"    k={k}: {rate:.3f}")


# ── compare ────────────────────────────────────────────────────────────────────

@app.command()
def compare(
    runs: Annotated[list[str], typer.Argument(help="Run IDs to compare (space-separated)")],
    benchmark: Optional[str] = typer.Option(None, help="Filter by benchmark"),
    output_dir: str = typer.Option("./runs", help="Runs directory"),
    csv: Optional[str] = typer.Option(None, help="Write CSV to this path"),
) -> None:
    """Compare multiple runs in a table.

    Example: cas compare baseline-... slm_only-... pipeline-...
    """
    from chain_action_search.reporting.compare import compare_runs, format_table

    rows = compare_runs(runs, output_dir, benchmark=benchmark, csv_path=csv)
    console.print(format_table(rows))
    if csv:
        console.print(f"\nCSV written to: {csv}")


# ── leaderboard ────────────────────────────────────────────────────────────────

@app.command()
def leaderboard(
    benchmark: str = typer.Option("humaneval", help="humaneval | mbpp"),
    output_dir: str = typer.Option("./runs", help="Runs directory"),
    reports_dir: str = typer.Option("./reports", help="Output directory for leaderboard + graphs"),
    min_problems: int = typer.Option(100, help="Minimum problem count to include a run"),
) -> None:
    """Generate leaderboard.md and graphs from all completed full runs."""
    from chain_action_search.config import load_config, _load_pricing
    from chain_action_search.reporting.leaderboard import collect_results, build_leaderboard_md
    from chain_action_search.reporting.graphs import (
        plot_pass_at_1, plot_cost, plot_pareto, plot_early_stop, plot_per_seed,
    )
    from pathlib import Path

    cfg = load_config("configs/default.yaml")
    pricing = cfg.pricing

    console.print(f"Scanning [bold]{output_dir}[/bold] for {benchmark} runs with ≥{min_problems} problems...")
    data = collect_results(output_dir, benchmark, pricing, min_problems=min_problems)

    if not data:
        console.print("[red]No qualifying runs found.[/red]")
        raise typer.Exit(1)

    for p, d in data.items():
        console.print(f"  {p}: {len(d['pass'])} seeds, pass@1 = {[f'{v:.3f}' for v in d['pass']]}")

    # Detect actual problem count from first qualifying JSONL
    import json as _json
    n_problems = min_problems
    for run_dir in sorted(Path(output_dir).iterdir()):
        manifest_path = run_dir / "manifest.json"
        jsonl_path = run_dir / "problems.jsonl"
        if not manifest_path.exists() or not jsonl_path.exists():
            continue
        try:
            m = _json.loads(manifest_path.read_text())
        except Exception:
            continue
        if m.get("benchmark") == benchmark and m.get("problem_count", 0) >= min_problems:
            n_problems = m["problem_count"]
            break

    graphs_dir = Path(reports_dir) / "graphs"
    graphs_dir.mkdir(parents=True, exist_ok=True)

    console.print("Generating graphs...")
    plot_pass_at_1(data, graphs_dir / "pass_at_1.png",
                   title=f"pass@1 by Pipeline — {benchmark} ({n_problems} problems, N=3 seeds)")
    plot_cost(data, graphs_dir / "cost.png",
              title=f"Cost per Run by Pipeline — {benchmark} ({n_problems} problems, N=3 seeds)")
    plot_pareto(data, graphs_dir / "pareto.png",
                title=f"Accuracy vs Cost — {benchmark} Pareto Frontier")
    plot_early_stop(
        {p: d["curves"] for p, d in data.items()},
        graphs_dir / "early_stop.png",
        title=f"Early-Stop Curve — {benchmark} ({n_problems} problems, N=3 seeds)",
    )
    plot_per_seed(data, graphs_dir / "per_seed.png",
                  title=f"pass@1 per Seed — {benchmark} ({n_problems} problems)")

    leaderboard_path = Path(reports_dir) / "leaderboard.md"
    console.print("Writing leaderboard.md...")
    build_leaderboard_md(data, benchmark, n_problems, leaderboard_path, graph_dir="graphs")

    console.print(f"\n[bold green]Done.[/bold green]")
    console.print(f"  Leaderboard: {leaderboard_path}")
    console.print(f"  Graphs:      {graphs_dir}/")


if __name__ == "__main__":
    app()
