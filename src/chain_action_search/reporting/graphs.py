from __future__ import annotations

import math
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

PIPELINE_COLORS = {
    "baseline": "#4878CF",
    "slm_only":  "#6ACC65",
    "pipeline":  "#D65F5F",
}
PIPELINE_LABELS = {
    "baseline": "Baseline (1 big-model call)",
    "slm_only":  "SLM-only (explorer + SLM synthesizer)",
    "pipeline":  "Pipeline (explorer + big-model synthesizer)",
}
ORDER = ["baseline", "slm_only", "pipeline"]


def _se(vals: list[float]) -> float:
    n = len(vals)
    if n < 2:
        return 0.0
    mean = sum(vals) / n
    return math.sqrt(sum((x - mean) ** 2 for x in vals) / (n * (n - 1)))


def _mean(vals: list[float]) -> float:
    return sum(vals) / len(vals)


def plot_pass_at_1(
    data: dict[str, dict],  # {pipeline: {pass: [...], cost: [...]}}
    out_path: str | Path,
    title: str = "pass@1 by Pipeline (mean ± SE, N=3 seeds)",
) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    names = [p for p in ORDER if p in data]
    means = [_mean(data[p]["pass"]) for p in names]
    errs  = [_se(data[p]["pass"]) for p in names]
    colors = [PIPELINE_COLORS[p] for p in names]
    labels = [PIPELINE_LABELS[p] for p in names]

    x = np.arange(len(names))
    bars = ax.bar(x, means, yerr=errs, capsize=6, color=colors, width=0.5,
                  error_kw={"linewidth": 1.5})

    for bar, mean, err in zip(bars, means, errs):
        ax.text(bar.get_x() + bar.get_width() / 2, mean + err + 0.003,
                f"{mean:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("pass@1")
    ax.set_ylim(0, 1.12)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1.0))
    ax.set_title(title, fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    ax.axhline(1.0, color="gray", linewidth=0.5, linestyle="--")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_cost(
    data: dict[str, dict],
    out_path: str | Path,
    title: str = "Cost per Run by Pipeline (mean ± SE, N=3 seeds)",
) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    names = [p for p in ORDER if p in data]
    means = [_mean(data[p]["cost"]) for p in names]
    errs  = [_se(data[p]["cost"]) for p in names]
    colors = [PIPELINE_COLORS[p] for p in names]
    labels = [PIPELINE_LABELS[p] for p in names]

    x = np.arange(len(names))
    bars = ax.bar(x, means, yerr=errs, capsize=6, color=colors, width=0.5,
                  error_kw={"linewidth": 1.5})

    for bar, mean, err in zip(bars, means, errs):
        ax.text(bar.get_x() + bar.get_width() / 2, mean + err + max(means)*0.01,
                f"${mean:.4f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("Total cost (USD)")
    ax.set_title(title, fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_pareto(
    data: dict[str, dict],
    out_path: str | Path,
    title: str = "Accuracy vs Cost — Pareto Frontier",
) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))

    for p in ORDER:
        if p not in data:
            continue
        mc = _mean(data[p]["cost"])
        mp = _mean(data[p]["pass"])
        sc = _se(data[p]["cost"])
        sp = _se(data[p]["pass"])
        ax.errorbar(mc, mp, xerr=sc, yerr=sp,
                    fmt="o", color=PIPELINE_COLORS[p], markersize=9,
                    capsize=5, label=PIPELINE_LABELS[p], linewidth=1.5)
        ax.annotate(p, (mc, mp), textcoords="offset points", xytext=(8, 4),
                    fontsize=9, color=PIPELINE_COLORS[p], fontweight="bold")

    ax.set_xlabel("Cost per run (USD)")
    ax.set_ylabel("pass@1")
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1.0))
    ax.set_title(title, fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_early_stop(
    curves: dict[str, list[dict[int, float]]],  # {pipeline: [curve_seed1, ...]}
    out_path: str | Path,
    title: str = "Early-Stop Curve: hidden pass@1 if stopped at attempt k",
) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))

    for p in ORDER:
        if p not in curves or p == "baseline":
            continue
        seed_curves = curves[p]
        max_k = max(max(c.keys()) for c in seed_curves)
        ks = list(range(1, max_k + 1))
        per_k = [[c.get(k, 0.0) for c in seed_curves] for k in ks]
        means = [_mean(vals) for vals in per_k]
        errs  = [_se(vals)   for vals in per_k]
        ax.errorbar(ks, means, yerr=errs, label=PIPELINE_LABELS[p],
                    color=PIPELINE_COLORS[p], marker="o", markersize=5,
                    capsize=4, linewidth=1.8)

    # Baseline horizontal reference
    if "baseline" in curves:
        bl_vals = [list(c.values())[0] if c else 0 for c in curves["baseline"]]
        ax.axhline(_mean(bl_vals), color=PIPELINE_COLORS["baseline"],
                   linestyle="--", linewidth=1.2, label=f"Baseline ({_mean(bl_vals):.3f})")

    ax.set_xlabel("Max attempts k")
    ax.set_ylabel("pass@1 (hidden tests)")
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1.0))
    ax.set_title(title, fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=7)
    ax.set_ylim(0, 1.05)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_per_seed(
    data: dict[str, dict],
    out_path: str | Path,
    seeds: list[int] = [1337, 1338, 1339],
    title: str = "pass@1 per Seed by Pipeline",
) -> None:
    fig, ax = plt.subplots(figsize=(8, 4))
    names = [p for p in ORDER if p in data]
    n_pipes = len(names)
    width = 0.22
    x = np.arange(len(seeds))

    for i, p in enumerate(names):
        vals = data[p]["pass"]
        offset = (i - n_pipes / 2 + 0.5) * width
        bars = ax.bar(x + offset, vals, width=width,
                      color=PIPELINE_COLORS[p], label=PIPELINE_LABELS[p], alpha=0.85)

    ax.set_xticks(x)
    ax.set_xticklabels([f"seed {s}" for s in seeds])
    ax.set_ylabel("pass@1")
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1.0))
    ax.set_ylim(0, 1.12)
    ax.set_title(title, fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
