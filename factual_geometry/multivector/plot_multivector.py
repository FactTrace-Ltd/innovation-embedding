"""Figures for the late-interaction sweep. Numpy and matplotlib only.

    python3 experiments/factual_geometry/multivector/plot_multivector.py \
        --input-dir experiments/factual_geometry/results/multivector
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

LAYERS = (0, 13, 20, 24, 27)
AGGS = ("mean", "min", "p5", "softmin")


def _read(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _num(value: str | None) -> float:
    try:
        return float(value) if value not in (None, "") else math.nan
    except ValueError:
        return math.nan


def _match(row: dict[str, str], **wanted: str) -> bool:
    return all(str(row.get(key)) == value for key, value in wanted.items())


def plot_sweep(sweep: list[dict[str, str]], fof: list[dict[str, str]], out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4))
    for ax, title, rows, slice_name in (
        (axes[0], "Pilot context vs min", sweep, "context_vs_min"),
        (axes[1], "FOF-Bench AUC", fof, "all"),
    ):
        x = np.arange(len(LAYERS))
        width = 0.18
        for i, agg in enumerate(AGGS):
            vals = []
            for layer in LAYERS:
                if slice_name == "all":
                    hit = next(
                        (
                            row
                            for row in rows
                            if _match(
                                row,
                                encoder="prompted",
                                layer=str(layer),
                                token_set="content",
                                grain="word",
                                direction="shorter_to_longer",
                                agg=agg,
                                center="0",
                                source="all",
                            )
                        ),
                        None,
                    )
                else:
                    hit = next(
                        (
                            row
                            for row in rows
                            if _match(
                                row,
                                encoder="prompted",
                                layer=str(layer),
                                token_set="content",
                                grain="word",
                                direction="shorter_to_longer",
                                agg=agg,
                                center="0",
                                slice=slice_name,
                            )
                        ),
                        None,
                    )
                vals.append(_num(hit["roc_auc"]) if hit else math.nan)
            ax.bar(x + (i - 1.5) * width, vals, width, label=agg)
        ax.set_xticks(x, [str(layer) for layer in LAYERS])
        ax.set_ylim(0, 1)
        ax.set_xlabel("layer")
        ax.set_ylabel("ROC-AUC")
        ax.set_title(title)
        ax.axhline(0.5, color="0.6", lw=0.8, ls="--")
    axes[1].legend(fontsize=8, ncol=4, loc="upper right")
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)


def plot_trigger(rows: list[dict[str, str]], out: Path) -> None:
    slices = ["Number", "Direction", "Significance", "Scope", "Causal wording", "Certainty", "Attribution"]
    methods = (
        ("prompted", "layer27/p5", "mv p5"),
        ("prompted", "cosine", "prompted cos"),
        ("audit", "product/linf/r4", "product r4"),
        ("audit", "tfidf_diff", "tf-idf"),
    )
    fig, ax = plt.subplots(figsize=(11.2, 4.4))
    x = np.arange(len(slices))
    width = 0.18
    for i, (encoder, method, label) in enumerate(methods):
        vals = []
        for sl in slices:
            hit = next(
                (
                    row
                    for row in rows
                    if _match(row, encoder=encoder, method=method, slice=sl, subset="trigger_absent")
                    and (encoder != "prompted" or method == "cosine" or row.get("grain") == "word")
                ),
                None,
            )
            vals.append(_num(hit["roc_auc"]) if hit else math.nan)
        ax.bar(x + (i - 1.5) * width, vals, width, label=label)
    ax.set_xticks(x, [item.replace(" ", "\n") for item in slices], fontsize=8)
    ax.set_ylim(0, 1)
    ax.set_ylabel("trigger-absent ROC-AUC")
    ax.set_title("Trigger-absent conflicts")
    ax.legend(fontsize=8, ncol=4)
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)


def plot_tails(collisions: list[dict[str, str]], neighbors: list[dict[str, str]], out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4))
    rows = [
        row
        for row in collisions
        if _match(
            row,
            encoder="prompted",
            layer="27",
            token_set="content",
            grain="word",
            direction="shorter_to_longer",
            agg="p5",
            center="0",
        )
    ]
    rows = sorted(rows, key=lambda row: int(float(row["pair"])))
    if rows:
        axes[0].bar([int(float(row["pair"])) for row in rows], [_num(row["distance"]) for row in rows], color="#3d6f8a")
    axes[0].set_xlabel("collision pair")
    axes[0].set_ylabel("distance")
    axes[0].set_title("Nine collisions, prompted p5")
    labels, values = [], []
    for split in ("same_paper", "cross_paper"):
        hit = next(
            (
                row
                for row in neighbors
                if _match(
                    row,
                    encoder="prompted",
                    split=split,
                    layer="27",
                    agg="p5",
                    token_set="content",
                    grain="word",
                )
            ),
            None,
        )
        labels.append(split.replace("_", "\n"))
        values.append(_num(hit["frac_ge_t80"]) if hit else math.nan)
    axes[1].bar(labels, values, color="#8a5a3d")
    axes[1].axhline(0.85, color="0.4", ls="--", lw=0.8, label="product r4 same-paper")
    axes[1].set_ylim(0, 1)
    axes[1].set_ylabel("fraction ≥ 80% conflict recall")
    axes[1].set_title("claims.csv neighbors")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    args = parser.parse_args()
    folder = args.input_dir
    plot_sweep(_read(folder / "sweep.csv"), _read(folder / "fof.csv"), folder / "layer_and_pooling_sweep.png")
    plot_trigger(_read(folder / "trigger.csv"), folder / "multivector_conflict_and_trigger_audit.png")
    plot_tails(
        _read(folder / "collisions.csv"),
        _read(folder / "neighbors.csv"),
        folder / "multivector_collisions_and_neighbors.png",
    )


if __name__ == "__main__":
    main()
