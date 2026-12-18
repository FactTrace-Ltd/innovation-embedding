"""Figures for the product-subspace audit. Numpy and matplotlib only.

    python3 experiments/factual_geometry/semantic_audit/plot_audit.py --input-dir experiments/factual_geometry/results/semantic_audit
"""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

SLICES = (
    "all",
    "surface",
    "context",
    "matched_min",
    "matched_ctx",
    "surface_vs_ctx",
    "context_vs_min",
    "Number",
    "Direction",
    "Significance",
    "Scope",
    "Causal wording",
    "Certainty",
    "Attribution",
    "cos>0.99",
    "cos>0.97",
)
METHODS = (
    ("prompted", "cosine/1024", "continuous", "cosine"),
    ("prompted", "product/linf/r4", "continuous", "r4"),
    ("prompted", "product/linf/r4", "4bit_uniform", "r4 4-bit"),
    ("prompted", "product/linf/r8", "continuous", "r8"),
    ("raw", "product/linf/r4", "continuous", "raw r4"),
)


def _read(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def _num(value: str | None) -> float:
    try:
        return float(value) if value not in (None, "") else math.nan
    except ValueError:
        return math.nan


def plot_scorecard(rows: list[dict[str, str]], out: Path) -> None:
    fig, ax = plt.subplots(figsize=(12.5, 5.2))
    x = np.arange(len(SLICES))
    width = 0.15
    for i, (enc, method, mode, label) in enumerate(METHODS):
        vals = []
        for sl in SLICES:
            hit = next((r for r in rows if r["encoder"] == enc and r["method"] == method and r["mode"] == mode and r["slice"] == sl), None)
            vals.append(_num(hit["auc_mean"]) if hit else math.nan)
        ax.bar(x + (i - 2) * width, vals, width, label=label)
    ax.axhline(0.5, color="0.5", lw=0.8, ls="--")
    ax.set_xticks(x, [s.replace("_", "\n") for s in SLICES], fontsize=7)
    ax.set_ylim(0, 1)
    ax.set_ylabel("OOF ROC-AUC")
    ax.set_title("product/linf scorecard")
    ax.legend(fontsize=8, ncol=5, loc="lower right")
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)


def plot_lexical(rows: list[dict[str, str]], out: Path) -> None:
    slices = []
    for row in rows:
        if row["subset"] == "trigger_absent" and row["slice"] not in slices:
            slices.append(row["slice"])
    if not slices:
        return
    methods = ("tfidf_diff", "linear_axis", "product/linf/r4")
    labels = ("TF-IDF", "linear axis", "product r4")
    fig, ax = plt.subplots(figsize=(11.5, 4.8))
    x = np.arange(len(slices))
    width = 0.25
    for i, (method, label) in enumerate(zip(methods, labels)):
        vals = []
        for sl in slices:
            hit = next((r for r in rows if r["slice"] == sl and r["subset"] == "trigger_absent" and r["method"] == method), None)
            vals.append(_num(hit["roc_auc"]) if hit else math.nan)
        ax.bar(x + (i - 1) * width, vals, width, label=label)
    ax.axhline(0.5, color="0.5", lw=0.8, ls="--")
    ax.set_xticks(x, [s.replace("_", "\n") for s in slices], fontsize=8)
    ax.set_ylim(0, 1)
    ax.set_ylabel("ROC-AUC")
    ax.set_title("Trigger-absent pairs")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)


def plot_neighbors(rows: list[dict[str, str]], out: Path) -> None:
    buckets: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        buckets[row["label"]].append(_num(row["distance"]))
    if not buckets:
        return
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    order = [k for k in ("consensus", "conflict", "same_paper", "cross_paper") if k in buckets]
    data = [np.asarray(buckets[k], dtype=np.float64) for k in order]
    data = [d[np.isfinite(d)] for d in data]
    ax.violinplot(data, showmedians=True)
    ax.set_xticks(range(1, len(order) + 1), order, fontsize=8)
    ax.set_ylabel("product/linf/r4 distance")
    ax.set_title("Pilot pairs vs real near neighbors")
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--input-dir", type=Path, required=True)
    ns = p.parse_args()
    plot_scorecard(_read(ns.input_dir / "scorecard.csv"), ns.input_dir / "product_linf_full_scorecard.png")
    plot_lexical(_read(ns.input_dir / "lexical_auc.csv"), ns.input_dir / "lexical_vs_linear_auc.png")
    plot_neighbors(_read(ns.input_dir / "neighbor_distances.csv"), ns.input_dir / "neighbor_score_distributions.png")
    for name in ("product_linf_full_scorecard.png", "lexical_vs_linear_auc.png", "neighbor_score_distributions.png"):
        print(ns.input_dir / name)


if __name__ == "__main__":
    main()
