"""Figures for ``eval_fof_benchmark.py`` outputs.

Reads ``pilot_metrics.csv``, ``collisions.csv`` and ``run_manifest.json`` and needs only numpy and
matplotlib, so it runs under any Python with matplotlib (the repo ``.venv`` has none)::

    python3 experiments/factual_geometry/fof/plot_fof_comparison.py \\
        --input-dir experiments/factual_geometry/results/fof_eval
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

CONFLICT_TYPES = ("Number", "Direction", "Significance", "Scope", "Causal wording", "Certainty", "Attribution")
TAG_COLORS = {"trivial": "#2b8a3e", "numeric": "#c92a2a", "entity_swap": "#e67700"}


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def _value(rows, cond, slice_type, slice_name, key) -> float:
    for r in rows:
        if r["condition"] == cond and r["slice_type"] == slice_type and r["slice"] == slice_name:
            try:
                return float(r.get(key) or "nan")
            except ValueError:
                return math.nan
    return math.nan


def plot_separability_auc(metrics, conditions, labels, out: Path) -> Path:
    slices = [("subset", "all"), ("subset", "surface"), ("subset", "context")] + [("conflict_type", c) for c in CONFLICT_TYPES]
    names = [s[1] for s in slices]
    x = np.arange(len(slices))
    width = 0.8 / max(len(conditions), 1)
    fig, axes = plt.subplots(2, 1, figsize=(13, 7.5), sharex=True)
    for ax, key, title in ((axes[0], "separable_rate", "Separability  Pr(r* > r_in)"), (axes[1], "roc_auc", "ROC-AUC  cos(A,P) vs cos(A,N)")):
        for i, cond in enumerate(conditions):
            vals = [_value(metrics, cond, st, sn, key) for st, sn in slices]
            ax.bar(x + (i - (len(conditions) - 1) / 2) * width, vals, width, label=labels.get(cond, cond))
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_ylim(0, 1)
        ax.grid(axis="y", alpha=0.3)
        ax.axvline(2.5, color="grey", lw=0.8, ls=":")
    axes[1].axhline(0.5, color="grey", lw=0.8, ls="--")
    axes[1].set_xticks(x, names, rotation=20)
    handles, leg_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, leg_labels, ncol=len(conditions), fontsize=8, loc="upper right")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_collisions(collisions, conditions, labels, out: Path) -> Path:
    conds = [c for c in conditions if f"{c}_cosine" in collisions[0]]
    fig, axes = plt.subplots(1, len(conds), figsize=(4.6 * len(conds), 4.2))
    axes = np.atleast_1d(axes)
    for ax, cond in zip(axes, conds):
        rows = sorted(collisions, key=lambda r: -float(r[f"{cond}_cosine"]))
        ys = [float(r[f"{cond}_cosine"]) for r in rows]
        ax.scatter(range(len(rows)), ys, c=[TAG_COLORS.get(r["tag"], "black") for r in rows], s=60, zorder=3)
        for i, r in enumerate(rows):
            ax.annotate(r["pair"], (i, ys[i]), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8)
        ax.set_title(labels.get(cond, cond), fontsize=10)
        ax.set_xticks([])
        ax.set_xlabel("pairs, most to least similar")
        ax.grid(axis="y", alpha=0.3)
        pad = (max(ys) - min(ys)) * 0.15 or 0.001
        ax.set_ylim(min(ys) - pad, max(ys) + pad)
    axes[0].set_ylabel("cosine(A, B)")
    handles = [plt.Line2D([], [], marker="o", ls="", color=c, label=t.replace("_", " ")) for t, c in TAG_COLORS.items()]
    fig.legend(handles=handles, loc="upper right", fontsize=8, ncol=3)
    fig.suptitle("Nine exact-collision pairs: trivial rewording should rank above numeric/entity changes", x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input-dir", default=str(Path(__file__).resolve().parents[1] / "results" / "fof_eval"))
    p.add_argument("--output-dir", default=None, help="Defaults to --input-dir.")
    ns = p.parse_args()
    inp = Path(ns.input_dir)
    out = Path(ns.output_dir or inp)
    out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((inp / "run_manifest.json").read_text())
    primary = manifest["args"]["primary_norm"]
    labels = {c["name"]: c["label"] for c in manifest["conditions"]}
    available = {c["name"] for c in manifest["conditions"] if c["available"]}
    headline = [n for n in ("harrier_raw", "harrier_contradiction_sensitive", f"base_{primary}", f"fof_{primary}") if n in available]
    written = [plot_separability_auc(_read_csv(inp / "pilot_metrics.csv"), headline, labels, out / "fof_separability_auc.png")]
    if (inp / "collisions.csv").exists() and (inp / "collisions.csv").stat().st_size:
        collisions = _read_csv(inp / "collisions.csv")
        written.append(plot_collisions(collisions, ["harrier_raw", f"base_{primary}", f"fof_{primary}"], labels, out / "fof_collisions.png"))
    for w in written:
        print(w)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
