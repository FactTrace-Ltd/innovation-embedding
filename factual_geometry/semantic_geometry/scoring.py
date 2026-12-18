"""Slice separability and ROC-AUC for symmetric pair scores.

A higher score means "more likely the same fact". Separability is the fraction
of groups whose lowest paraphrase score still beats every contradiction score.
ROC-AUC ranks paraphrase scores against contradiction scores (ties count 0.5),
matching :func:`experiments.factual_geometry.metrics.roc_auc`.
"""

from __future__ import annotations

import math
from typing import Mapping, Sequence

import numpy as np
from scipy.stats import rankdata

from ..loaders import CANONICAL_CONFLICT_TYPES
from ..metrics import roc_auc

CONFLICT_TYPES: tuple[str, ...] = CANONICAL_CONFLICT_TYPES


def column_auc(scores: np.ndarray, positive: np.ndarray) -> np.ndarray:
    """Per-column ROC-AUC. ``positive`` marks the class that should rank higher."""
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(positive, dtype=bool)
    if s.ndim == 1:
        s = s[:, None]
    n_pos = int(y.sum())
    n_neg = int(y.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return np.full(s.shape[1], math.nan)
    ranks = rankdata(s, axis=0, method="average")
    u = ranks[y].sum(axis=0) - n_pos * (n_pos + 1) / 2.0
    return u / float(n_pos * n_neg)


def column_cohens_d(scores: np.ndarray, group_a: np.ndarray) -> np.ndarray:
    """Per-column Cohen's d of ``group_a`` minus the complement."""
    s = np.asarray(scores, dtype=np.float64)
    a = np.asarray(group_a, dtype=bool)
    if s.ndim == 1:
        s = s[:, None]
    b = ~a
    if int(a.sum()) < 2 or int(b.sum()) < 2:
        return np.full(s.shape[1], math.nan)
    ma, mb = s[a].mean(axis=0), s[b].mean(axis=0)
    va, vb = s[a].var(axis=0, ddof=1), s[b].var(axis=0, ddof=1)
    na, nb = float(a.sum()), float(b.sum())
    pooled = np.sqrt(((na - 1.0) * va + (nb - 1.0) * vb) / (na + nb - 2.0))
    out = np.full(s.shape[1], math.nan)
    ok = pooled > 0.0
    out[ok] = (ma[ok] - mb[ok]) / pooled[ok]
    return out


def column_snr(delta: np.ndarray, conflict: np.ndarray, consensus: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """``E_conflict[Δ_j²] / (E_consensus[Δ_j²] + ε)``."""
    d2 = np.asarray(delta, dtype=np.float64) ** 2
    if d2.ndim == 1:
        d2 = d2[:, None]
    num = d2[conflict].mean(axis=0) if int(np.asarray(conflict).sum()) else np.zeros(d2.shape[1])
    den = d2[consensus].mean(axis=0) if int(np.asarray(consensus).sum()) else np.zeros(d2.shape[1])
    return num / (den + eps)


def slice_masks(y: np.ndarray, kind: np.ndarray, version: np.ndarray) -> dict[str, np.ndarray]:
    """Boolean row masks for the evaluation matrix. No test-time style lookup beyond the pair table."""
    y = np.asarray(y)
    kind = np.asarray(kind)
    version = np.asarray(version)
    pos = y == 1
    neg = y == 0
    masks = {
        "all": np.ones(y.shape[0], dtype=bool),
        "surface": (pos & (kind == "surface")) | neg,
        "context": (pos & (kind == "context")) | neg,
        "matched_min": (pos & (kind == "surface")) | (neg & (version == "min")),
        "matched_ctx": (pos & (kind == "context")) | (neg & (version == "ctx")),
        "surface_vs_ctx": (pos & (kind == "surface")) | (neg & (version == "ctx")),
        "context_vs_min": (pos & (kind == "context")) | (neg & (version == "min")),
    }
    for ct in CONFLICT_TYPES:
        masks[ct] = pos | (neg & (kind == ct))
    return masks


def group_separability(group_idx: np.ndarray, scores: np.ndarray, y: np.ndarray) -> tuple[float, int]:
    """Fraction of groups with ``min(score_paraphrase) > max(score_contradiction)``."""
    g = np.asarray(group_idx)
    s = np.asarray(scores, dtype=np.float64)
    yy = np.asarray(y)
    if g.size == 0:
        return math.nan, 0
    order = np.argsort(g, kind="mergesort")
    g, s, yy = g[order], s[order], yy[order]
    change = np.flatnonzero(g[1:] != g[:-1]) + 1
    starts = np.concatenate((np.array([0], dtype=np.int64), change))
    ends = np.concatenate((change, np.array([g.size], dtype=np.int64)))
    ok = 0
    n = 0
    for a, b in zip(starts, ends):
        ys = yy[a:b]
        ss = s[a:b]
        pos = ys == 1
        neg = ~pos
        if not pos.any() or not neg.any():
            continue
        n += 1
        ok += int(ss[pos].min() > ss[neg].max())
    if n == 0:
        return math.nan, 0
    return ok / float(n), n


def both_class_rows(group_idx: np.ndarray, y: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Keep rows whose group has at least one paraphrase and one contradiction under ``mask``.

    One-sided groups never enter the ROC, matching the group-level factual gap (a group with
    no surface paraphrase is not part of the surface slice).
    """
    m = np.asarray(mask, dtype=bool)
    if not m.any():
        return m
    g = np.asarray(group_idx)[m]
    yy = np.asarray(y)[m]
    pos_g = np.unique(g[yy == 1])
    neg_g = np.unique(g[yy == 0])
    both = np.intersect1d(pos_g, neg_g, assume_unique=False)
    if both.size == 0:
        return np.zeros(m.shape, dtype=bool)
    return m & np.isin(np.asarray(group_idx), both)


def mask_metrics(group_idx: np.ndarray, scores: np.ndarray, y: np.ndarray, mask: np.ndarray) -> dict[str, float | int]:
    """Separability, ROC-AUC, and pair/group counts on one row mask."""
    m = np.asarray(mask, dtype=bool)
    yy = np.asarray(y)
    s = np.asarray(scores, dtype=np.float64)
    scored = both_class_rows(group_idx, yy, m)
    pos = scored & (yy == 1)
    neg = scored & (yy == 0)
    sep, n_groups = group_separability(group_idx[m], s[m], yy[m])
    return {
        "n_pairs": int(scored.sum()),
        "n_pairs_raw": int(m.sum()),
        "n_pos": int(pos.sum()),
        "n_neg": int(neg.sum()),
        "n_groups": int(n_groups),
        "separable_rate": float(sep),
        "roc_auc": float(roc_auc(s[pos], s[neg])),
    }


def mean_std(values: Sequence[float]) -> tuple[float, float]:
    arr = np.array([v for v in values if v is not None and math.isfinite(float(v))], dtype=np.float64)
    if arr.size == 0:
        return math.nan, math.nan
    if arr.size == 1:
        return float(arr[0]), 0.0
    return float(arr.mean()), float(arr.std(ddof=1))


def collision_separation(dist_by_pair: Mapping[int, float]) -> dict[str, float | int]:
    """``X/6`` non-trivial pairs farther than every trivial pair, and the Pair-6 margin.

    Distances are larger-is-more-separated. Margin is ``min(non-trivial) - dist(pair 6)``;
    positive means the closest numeric/entity collision is still farther than Pair 6.
    """
    trivial = (6, 8, 9)
    nontrivial = (1, 2, 3, 4, 5, 7)
    triv = [float(dist_by_pair[i]) for i in trivial]
    non = [float(dist_by_pair[i]) for i in nontrivial]
    ceiling = max(triv)
    x = int(sum(d > ceiling for d in non))
    return {
        "x_of_6": x,
        "pair6_margin": float(min(non) - float(dist_by_pair[6])),
        "trivial_max": float(ceiling),
        "nontrivial_min": float(min(non)),
    }
