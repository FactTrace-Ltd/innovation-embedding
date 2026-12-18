"""Frozen product-subspace scores on the Stage-1 FOF-Bench scientific slice.

No FOF-Bench row is used to fit a basis. A higher channel distance means a
more contradictory pair, so a correct triplet has ``d(anchor, positive) < d(anchor, negative)``.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from ..metrics import roc_auc
from .quantize import aggregate_linf, channel_l2


def orientation_holds(d_pos: np.ndarray, d_neg: np.ndarray) -> bool:
    """Similarity ``-d`` ranks a triplet the same way as 'smaller distance is the paraphrase'."""
    same = (d_pos < d_neg) == ((-d_pos) > (-d_neg))
    ties = (d_pos == d_neg) == ((-d_pos) == (-d_neg))
    return bool(np.all(same & ties))


def triplet_metrics(d_pos: np.ndarray, d_neg: np.ndarray) -> dict[str, float]:
    if not orientation_holds(d_pos, d_neg):
        raise AssertionError("Triplet score orientation flipped: higher distance must be the contradiction.")
    correct = d_pos < d_neg
    return {
        "n_triplets": int(d_pos.size),
        "triplet_accuracy": float(np.mean(correct)) if d_pos.size else math.nan,
        "tie_rate": float(np.mean(d_pos == d_neg)) if d_pos.size else math.nan,
        "roc_auc": float(roc_auc(-d_pos, -d_neg)),
        "mean_margin": float(np.mean(d_neg - d_pos)) if d_pos.size else math.nan,
    }


def project_channel_distances(vectors: np.ndarray, ia: np.ndarray, ib: np.ndarray, basis: np.ndarray, slices: Sequence[tuple[int, int]]) -> np.ndarray:
    z = np.asarray(vectors, dtype=np.float64) @ np.asarray(basis, dtype=np.float64)
    return channel_l2(z[ia], z[ib], slices)


def subspace_distance(vectors: np.ndarray, ia: np.ndarray, ib: np.ndarray, basis: np.ndarray) -> np.ndarray:
    z = np.asarray(vectors, dtype=np.float64) @ np.asarray(basis, dtype=np.float64)
    return np.linalg.norm(z[ia] - z[ib], axis=1)


def firing_rate(channel_distances: np.ndarray) -> np.ndarray:
    """Fraction of rows whose L∞ winner is each channel."""
    d = np.asarray(channel_distances, dtype=np.float64)
    if d.size == 0 or d.shape[1] == 0:
        return np.zeros(0)
    win = np.argmax(d, axis=1)
    return np.array([(win == c).mean() for c in range(d.shape[1])], dtype=np.float64)


def channel_auc(d_pos: np.ndarray, d_neg: np.ndarray) -> np.ndarray:
    """Per-channel ROC-AUC with similarity ``-distance``."""
    out = np.full(d_pos.shape[1], math.nan)
    for c in range(d_pos.shape[1]):
        out[c] = roc_auc(-d_pos[:, c], -d_neg[:, c])
    return out


def whitespace_tokens(text: str) -> int:
    return len(text.split())


def example_rows(triplets: Sequence[dict], d_pos: np.ndarray, d_neg: np.ndarray, ch_pos: np.ndarray, ch_neg: np.ndarray, names: Sequence[str], *, n: int = 5) -> list[dict]:
    """Five widest correct margins and five widest errors, using mean fold distances."""
    margin = d_neg - d_pos
    correct = np.flatnonzero(d_pos < d_neg)
    wrong = np.flatnonzero(d_pos > d_neg)
    success = correct[np.argsort(-margin[correct])][:n]
    errors = wrong[np.argsort(-margin[wrong])][:n] if wrong.size else wrong
    rows = []
    for kind, idxs in (("success", success), ("error", errors)):
        for i in idxs:
            win = int(np.argmax(ch_neg[i])) if ch_neg.shape[1] else -1
            row = {
                "kind": kind,
                "source": triplets[i].get("source", ""),
                "margin": float(margin[i]),
                "d_positive": float(d_pos[i]),
                "d_negative": float(d_neg[i]),
                "winning_channel": names[win] if win >= 0 else "",
                "anchor_tokens": whitespace_tokens(triplets[i]["anchor"]),
                "positive_tokens": whitespace_tokens(triplets[i]["positive"]),
                "negative_tokens": whitespace_tokens(triplets[i]["negative"]),
                "anchor": triplets[i]["anchor"],
                "positive": triplets[i]["positive"],
                "negative": triplets[i]["negative"],
            }
            for c, name in enumerate(names):
                row[f"pos_{name}"] = float(ch_pos[i, c])
                row[f"neg_{name}"] = float(ch_neg[i, c])
            rows.append(row)
    return rows
