"""Figures for the Step-2 hybrid benchmark and, once it exists, the WiSE-FT Pareto table.

Reads the CSVs written by ``eval_step2_hybrid.py`` (and ``eval_wise_ft.py``) and needs only
numpy and matplotlib, so it runs under any Python with matplotlib (the repo ``.venv`` has none)::

    python3 experiments/factual_geometry/step2/plot_step2.py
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
CONFLICT_TYPES = ("Number", "Direction", "Significance", "Scope", "Causal wording", "Certainty", "Attribution")
COLUMNS = [("subset", "all"), ("subset", "surface"), ("subset", "context")] + [("conflict_type", c) for c in CONFLICT_TYPES]
FAMILY_LABEL = {"single": "single signal", "zero_param": "zero-parameter combiner", "oof_lr": "out-of-fold logistic regression"}
FAMILY_COLOR = {"single": "#8a8f98", "zero_param": "#2f6fb0", "oof_lr": "#c8553d"}
SYM_COLOR, ASYM_COLOR = "#b8bcc4", "#2f6fb0"


def _read(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def _num(x: str | None) -> float:
    try:
        return float(x) if x not in (None, "") else math.nan
    except ValueError:
        return math.nan


def _methods(rows: list[dict[str, str]]) -> list[tuple[str, str]]:
    return list(dict.fromkeys((r["method"], r["family"]) for r in rows))


def plot_heatmap(rows: list[dict[str, str]], out: Path) -> Path:
    """Method x slice heatmaps of separability and ROC-AUC (mean over the 5 CV folds)."""
    methods = _methods(rows)
    look = {(r["method"], r["slice_type"], r["slice"]): r for r in rows}
    fig, axes = plt.subplots(1, 2, figsize=(17, 0.42 * len(methods) + 2.4), sharey=True)
    panels = (
        ("separable_rate_fold_mean", "Separability: source claims whose every paraphrase outscores every contradiction (%)", 100.0, 0, 100, "{:.0f}"),
        ("roc_auc_fold_mean", "ROC-AUC: paraphrase scores vs contradiction scores", 1.0, 0.0, 1.0, "{:.2f}"),
    )
    for ax, (key, title, scale, lo, hi, fmt) in zip(axes, panels):
        grid = np.array([[scale * _num(look.get((m, st, sn), {}).get(key)) for st, sn in COLUMNS] for m, _fam in methods])
        im = ax.imshow(grid, cmap="Blues", vmin=lo, vmax=hi, aspect="auto")
        for i in range(grid.shape[0]):
            for j in range(grid.shape[1]):
                v = grid[i, j]
                if math.isfinite(v):
                    ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=8, color="white" if (v - lo) / (hi - lo) > 0.6 else "#1b1f24")
        ax.set_xticks(range(len(COLUMNS)), [c[1] for c in COLUMNS], rotation=35, ha="right", fontsize=9)
        ax.axvline(2.5, color="white", lw=3)
        ax.set_title(title, loc="left", fontsize=10)
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
    axes[0].set_yticks(range(len(methods)), [m for m, _fam in methods], fontsize=9)
    for tick, (_m, fam) in zip(axes[0].get_yticklabels(), methods):
        tick.set_color(FAMILY_COLOR[fam])
    # Separators between the three method families.
    fams = [fam for _m, fam in methods]
    for ax in axes:
        for i in range(1, len(fams)):
            if fams[i] != fams[i - 1]:
                ax.axhline(i - 0.5, color="white", lw=3)
    fig.suptitle("Step-2 scorers by paraphrase style and conflict type (out-of-fold, grouped by paper)", x=0.01, ha="left", fontsize=12)
    fig.text(0.01, 0.005, "Row label colour: " + "   ".join(f"{FAMILY_LABEL[f]}" for f in FAMILY_LABEL), fontsize=8, color="#555")
    fig.tight_layout(rect=(0, 0.02, 1, 0.96))
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_headline(rows: list[dict[str, str]], out: Path) -> Path:
    """Separability on all / surface / context per method, with the fold standard deviation."""
    methods = _methods(rows)
    look = {(r["method"], r["slice"]): r for r in rows if r["slice_type"] == "subset"}
    fig, axes = plt.subplots(1, 3, figsize=(15, 0.36 * len(methods) + 1.8), sharey=True)
    y = np.arange(len(methods))[::-1]
    for ax, subset in zip(axes, ("all", "surface", "context")):
        mean = np.array([100 * _num(look[(m, subset)]["separable_rate_fold_mean"]) for m, _f in methods])
        std = np.array([100 * _num(look[(m, subset)]["separable_rate_fold_std"]) for m, _f in methods])
        ax.barh(y, mean, xerr=std, color=[FAMILY_COLOR[f] for _m, f in methods], height=0.7, error_kw={"lw": 1, "ecolor": "#1b1f24"})
        for yi, m_, s_ in zip(y, mean, std):
            ax.text(m_ + s_ + 1.5, yi, f"{m_:.1f}", va="center", fontsize=8)
        ax.set_title(f"{subset} paraphrases", loc="left", fontsize=10)
        ax.set_xlim(0, 108)
        ax.set_xlabel("separability (%), mean ± sd over 5 folds", fontsize=9)
        ax.grid(axis="x", alpha=0.25)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_yticks(y, [m for m, _f in methods], fontsize=9)
    handles = [plt.Rectangle((0, 0), 1, 1, color=FAMILY_COLOR[f]) for f in FAMILY_LABEL]
    fig.legend(handles, list(FAMILY_LABEL.values()), ncol=3, fontsize=9, loc="upper right", frameon=False)
    fig.suptitle("Step-2 separability by paraphrase style", x=0.01, ha="left", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_flag_rates(rows: list[dict[str, str]], out: Path) -> Path:
    """How often the symmetric and asymmetric numeric flags fire, per slice."""
    datasets = list(dict.fromkeys(r["dataset"] for r in rows))
    fig, axes = plt.subplots(1, len(datasets), figsize=(7.5 * len(datasets), 5.2), squeeze=False)
    for ax, ds in zip(axes[0], datasets):
        sub = [r for r in rows if r["dataset"] == ds and not r["slice"].startswith("all conflicts")]
        sub.sort(key=lambda r: (r["label"] != "paraphrase", -_num(r["num_flag_asym"])))
        y = np.arange(len(sub))[::-1]
        sym = np.array([100 * _num(r["num_flag_sym"]) for r in sub])
        asym = np.array([100 * _num(r["num_flag_asym"]) for r in sub])
        ax.barh(y + 0.2, sym, height=0.38, color=SYM_COLOR, label="symmetric: any quantity differs in either claim")
        ax.barh(y - 0.2, asym, height=0.38, color=ASYM_COLOR, label="asymmetric: a source quantity is changed or missing")
        for yi, s_, a_ in zip(y, sym, asym):
            ax.text(s_ + 1, yi + 0.2, f"{s_:.1f}", va="center", fontsize=8, color="#555")
            ax.text(a_ + 1, yi - 0.2, f"{a_:.1f}", va="center", fontsize=8)
        ax.set_yticks(y, [f"{r['slice']}" for r in sub], fontsize=9)
        n_para = sum(r["label"] == "paraphrase" for r in sub)
        if 0 < n_para < len(sub):
            ax.axhline(len(sub) - n_para - 0.5, color="#1b1f24", lw=0.8)
            ax.text(104, len(sub) - 0.6, "valid paraphrases\n(a flag is a false positive)", ha="right", va="top", fontsize=8, color="#555")
            ax.text(104, len(sub) - n_para - 0.7, "contradictions\n(a flag is a detection)", ha="right", va="top", fontsize=8, color="#555")
        ax.set_xlim(0, 105)
        ax.set_xlabel("pairs flagged (%)", fontsize=9)
        ax.set_title(ds, loc="left", fontsize=10)
        ax.grid(axis="x", alpha=0.25)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=2, fontsize=9, loc="lower center", frameon=False)
    fig.suptitle("Numeric mismatch flag: false positives on paraphrases vs detections on contradictions", x=0.01, ha="left", fontsize=12)
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_pareto(rows: list[dict[str, str]], out: Path) -> Path:
    """WiSE-FT: validation objective against each regression gate as λ moves from frozen to tuned."""
    lam = np.array([_num(r["lambda"]) for r in rows])
    gates = [(k, label) for k, label in (
        ("fof_bench_triplet_accuracy", "FOF-Bench triplet accuracy"),
        ("diagnostic_recall_at_1000_if_used_for_step1", "Recall@1000 if used for Step 1 (diagnostic)"),
        ("top_pc_variance", "variance in top 256 PCs"),
        ("cos_p50", "median cosine of random pairs"),
    ) if k in rows[0]]
    fig, axes = plt.subplots(1, 1 + len(gates), figsize=(4.2 * (1 + len(gates)), 3.8))
    axes = np.atleast_1d(axes)
    obj = np.array([_num(r["val_objective"]) for r in rows])
    axes[0].plot(lam, obj, marker="o", color=ASYM_COLOR)
    axes[0].set_title("balanced validation objective", loc="left", fontsize=10)
    for ax, (key, label) in zip(axes[1:], gates):
        ax.plot(lam, [_num(r[key]) for r in rows], marker="o", color=FAMILY_COLOR["oof_lr"])
        ax.set_title(label, loc="left", fontsize=10)
    star = [value for value, r in zip(lam, rows) if r.get("selected") == "True"]
    for ax in axes:
        ax.set_xlabel("λ (0 = frozen, 1 = tuned)", fontsize=9)
        ax.grid(alpha=0.25)
        for s in star:
            ax.axvline(s, color="#1b1f24", lw=0.8, ls="--")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    fig.suptitle("WiSE-FT interpolation (dashed line: λ* chosen on validation)", x=0.01, ha="left", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input-dir", default=str(HERE / "results" / "step2_hybrid"))
    p.add_argument("--pareto", default=str(HERE / "results" / "regularized_adaptation" / "wise_ft" / "wise_ft_pareto.csv"))
    ns = p.parse_args()
    src = Path(ns.input_dir)
    metrics = _read(src / "step2_metrics.csv")
    made = [
        plot_heatmap(metrics, src / "step2_conflict_heatmap.png"),
        plot_headline(metrics, src / "step2_separability_by_style.png"),
        plot_flag_rates(_read(src / "numeric_flag_rates.csv"), src / "numeric_flag_rates.png"),
    ]
    pareto = Path(ns.pareto)
    if pareto.exists():
        made.append(plot_pareto(_read(pareto), pareto.with_suffix(".png")))
    for path in made:
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
