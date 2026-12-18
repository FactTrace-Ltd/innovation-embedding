"""Figures for the frozen-Harrier semantic-geometry run.

Reads the CSVs from ``eval_semantic_geometry.py``. Uses only numpy and matplotlib::

    python3 experiments/factual_geometry/semantic_geometry/plot_semantic.py
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent.parent
CONFLICTS = ("Number", "Direction", "Significance", "Scope", "Causal wording", "Certainty", "Attribution")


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


def plot_snr_and_rank(native: list[dict[str, str]], spectrum: list[dict[str, str]], out: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    for enc, color in (("raw", "#2f6fb0"), ("prompted", "#c8553d")):
        snr, expl = [], []
        for ct in CONFLICTS:
            vals = [_num(r["snr"]) for r in native if r["encoder"] == enc and r["conflict"] == ct and r["reference"] == "combined"]
            snr.append(max(vals) if vals else math.nan)
            hit = [r for r in spectrum if r["encoder"] == enc and r["conflict"] == ct and r["k"] == "4"]
            expl.append(_num(hit[0]["explained"]) if hit else math.nan)
        x = np.arange(len(CONFLICTS))
        axes[0].plot(x, snr, marker="o", color=color, label=enc)
        axes[1].plot(x, expl, marker="o", color=color, label=enc)
    for ax, title, ylab in zip(axes, ("Best native-coordinate SNR", "Energy in the top 4 edit singular vectors"), ("SNR", "explained energy")):
        ax.set_xticks(np.arange(len(CONFLICTS)), CONFLICTS, rotation=30, ha="right")
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_ylabel(ylab)
        ax.grid(alpha=0.25)
        ax.legend(frameon=False)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    fig.suptitle("Where factual edits sit in frozen Harrier coordinates", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_tradeoff(summary: list[dict[str, str]], out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    wanted = [r for r in summary if r["band"] == "full" and r["family"] in ("erase_cos", "erase_l2", "concept_cos", "concept_l2", "cosine")]
    look = {(r["encoder"], r["method"], r["slice"]): r for r in wanted}
    for enc, color in (("raw", "#2f6fb0"), ("prompted", "#c8553d")):
        xs, ys, labels = [], [], []
        methods = sorted({m for (e, m, _s) in look if e == enc})
        for method in methods:
            x = look.get((enc, method, "context_vs_min"))
            y = look.get((enc, method, "matched_min"))
            if not x or not y:
                continue
            xs.append(_num(x["auc_mean"]))
            ys.append(_num(y["auc_mean"]))
            labels.append(method)
        ax.scatter(xs, ys, c=color, label=enc, s=36)
        for x, y, label in zip(xs, ys, labels):
            if label in ("cosine/1024", "erase_cos/k16", "concept_cos/m2"):
                ax.annotate(label, (x, y), fontsize=7, textcoords="offset points", xytext=(4, 4))
    ax.set_xlabel("context vs min  (AUC)")
    ax.set_ylabel("matched min  (AUC)")
    ax.set_title("Style erasure: context-vs-min gain against matched-min", loc="left")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_dim_curve(summary: list[dict[str, str]], out: Path) -> Path:
    series = (
        ("pca/d{d}", "PCA"),
        ("cpca/balanced/d{d}", "cPCA balanced"),
        ("fisher/balanced/cons_style/d{d}", "Fisher + style"),
        ("fisher/pooled/cons/d{d}", "Fisher pooled"),
    )
    dims = (8, 16, 32, 64, 128, 256)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), sharey=True)
    for ax, enc in zip(axes, ("raw", "prompted")):
        look = {(r["method"], r["slice"]): r for r in summary if r["encoder"] == enc and r["band"] == "full"}
        for stem, label in series:
            ax.plot(dims, [_num(look.get((stem.format(d=d), "all"), {}).get("auc_mean")) for d in dims], marker="o", label=label)
        base = look.get(("cosine/1024", "all"), {})
        if base:
            ax.axhline(_num(base.get("auc_mean")), color="#888", ls="--", lw=1, label="1024-d cosine")
        ax.set_title(enc, loc="left")
        ax.set_xlabel("dimension")
        ax.set_ylabel("out-of-fold AUC, all pairs")
        ax.grid(alpha=0.25)
        ax.legend(frameon=False, fontsize=8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    fig.suptitle("Semantic projections versus PCA at matched dimension", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_heatmap(summary: list[dict[str, str]], out: Path) -> Path:
    methods = [
        "cosine/1024",
        "erase_cos/k16",
        "concept_cos/m2",
        "pca/d256",
        "cpca/balanced/d64",
        "fisher/balanced/cons_style/d64",
        "product/l2/r4",
        "product/linf/r4",
    ]
    cols = [("all", "all")] + [(ct, ct) for ct in CONFLICTS] + [("context_vs_min", "ctx vs min")]
    fig, axes = plt.subplots(2, 1, figsize=(12.5, 7.2), sharex=True)
    for ax, enc in zip(axes, ("raw", "prompted")):
        look = {(r["method"], r["slice"]): r for r in summary if r["encoder"] == enc and r["band"] == "full"}
        grid = np.array([[_num(look.get((m, sl), {}).get("auc_mean")) for sl, _lab in cols] for m in methods])
        im = ax.imshow(grid, cmap="Blues", vmin=0.4, vmax=0.9, aspect="auto")
        for i in range(grid.shape[0]):
            for j in range(grid.shape[1]):
                if math.isfinite(grid[i, j]):
                    ax.text(j, i, f"{grid[i, j]:.2f}", ha="center", va="center", fontsize=8, color="white" if grid[i, j] > 0.72 else "#1b1f24")
        ax.set_yticks(range(len(methods)), methods, fontsize=8)
        ax.set_title(enc, loc="left")
        fig.colorbar(im, ax=ax, fraction=0.02, pad=0.01)
        for side in ax.spines.values():
            side.set_visible(False)
    axes[1].set_xticks(range(len(cols)), [lab for _sl, lab in cols], rotation=30, ha="right")
    fig.suptitle("Out-of-fold AUC by conflict type (full band)", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", default=str(HERE / "results" / "semantic_geometry"))
    ns = parser.parse_args()
    src = Path(ns.input_dir)
    summary = _read(src / "summary_metrics.csv")
    made = [
        plot_snr_and_rank(_read(src / "native_scan.csv"), _read(src / "rank_spectrum.csv"), src / "preferred_direction_snr_and_rank.png"),
        plot_tradeoff(summary, src / "style_erasure_tradeoff.png"),
        plot_dim_curve(summary, src / "semantic_pca_dim_curve.png"),
        plot_heatmap(summary, src / "conflict_heatmap_linear_geom.png"),
    ]
    for path in made:
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
