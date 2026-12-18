"""Order-invariant lexical baselines and trigger-word splits.

Features are ``|tf(a) - tf(b)|`` times a train-only idf. The logistic regression,
its ``C``, and the top trigger n-grams are fit on the outer train fold only.
"""

from __future__ import annotations

import math
import re
from typing import Sequence

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression

from ..semantic_geometry.linear import train_row_mask
from ..semantic_geometry.scoring import mask_metrics

_TOKEN = re.compile(r"\S+")
C_GRID: tuple[float, ...] = (0.03, 0.3, 3.0)


def abs_count_diff(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """``|tf(a) - tf(b)|``. Swapping the two rows does not change the result."""
    return np.abs(np.asarray(left, dtype=np.float64) - np.asarray(right, dtype=np.float64))


def abs_tfidf_diff(counts_a: sparse.spmatrix, counts_b: sparse.spmatrix, idf: np.ndarray) -> sparse.csr_matrix:
    """Sparse ``idf * |tf(a) - tf(b)|`` with no per-document L2 normalisation."""
    diff = (counts_a - counts_b).tocsr()
    diff.data = np.abs(diff.data)
    diff.eliminate_zeros()
    return diff.multiply(np.asarray(idf, dtype=np.float64)).tocsr()


def smooth_idf(df: np.ndarray, n_docs: int) -> np.ndarray:
    """Sklearn's smooth idf, ``log((1+n)/(1+df)) + 1``."""
    return np.log((1.0 + n_docs) / (1.0 + np.asarray(df, dtype=np.float64))) + 1.0


def trigger_present(diff: sparse.spmatrix, trigger_idx: Sequence[int]) -> np.ndarray:
    """True when any selected n-gram has a non-zero absolute count difference."""
    idx = np.asarray(list(trigger_idx), dtype=np.int64)
    if idx.size == 0 or diff.shape[0] == 0:
        return np.zeros(diff.shape[0], dtype=bool)
    sub = diff[:, idx]
    return np.asarray(sub.sum(axis=1)).ravel() > 0


def eligible_train(cv_fold: np.ndarray, fit_ok: np.ndarray, held_out_fold: int) -> np.ndarray:
    """Train rows for one outer fold. ``fit_excluded`` papers are never included."""
    return train_row_mask(cv_fold, fit_ok, held_out_fold)


def _edit(a: str, b: str, cap: int = 120) -> int:
    aa, bb = a[:cap], b[:cap]
    if len(aa) < len(bb):
        aa, bb = bb, aa
    prev = np.arange(len(bb) + 1, dtype=np.int32)
    for i, ca in enumerate(aa, start=1):
        cur = np.empty(len(bb) + 1, dtype=np.int32)
        cur[0] = i
        for j, cb in enumerate(bb, start=1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb))
        prev = cur
    return int(prev[-1])


def surface_features(text_a: Sequence[str], text_b: Sequence[str]) -> np.ndarray:
    """Length ratio, normalised length gap, Jaccard distance, normalised edit distance."""
    rows = np.zeros((len(text_a), 4), dtype=np.float64)
    for i, (a, b) in enumerate(zip(text_a, text_b)):
        la, lb = max(len(a), 1), max(len(b), 1)
        ta, tb = set(_TOKEN.findall(a.lower())), set(_TOKEN.findall(b.lower()))
        union = len(ta | tb) or 1
        rows[i, 0] = min(la, lb) / max(la, lb)
        rows[i, 1] = abs(la - lb) / max(la, lb)
        rows[i, 2] = 1.0 - (len(ta & tb) / union)
        aa, bb = a.lower()[:120], b.lower()[:120]
        rows[i, 3] = _edit(aa, bb) / max(len(aa), len(bb), 1)
    return rows


def _vectorizer(min_df: int, max_features: int, ngram_range: tuple[int, int]) -> CountVectorizer:
    return CountVectorizer(
        lowercase=True,
        token_pattern=r"(?u)\b\w+\b",
        ngram_range=ngram_range,
        min_df=min_df,
        max_features=max_features,
    )


def probe_scores(
    text_a: Sequence[str],
    text_b: Sequence[str],
    y: np.ndarray,
    train_mask: np.ndarray,
    *,
    C: float,
    min_df: int = 5,
    max_features: int = 20000,
    ngram_range: tuple[int, int] = (1, 2),
) -> dict:
    """Fit on ``train_mask`` and score every pair. Higher means more paraphrase-like."""
    train_idx = np.flatnonzero(train_mask)
    train_texts = [text_a[i] for i in train_idx] + [text_b[i] for i in train_idx]
    vectorizer = _vectorizer(min_df, max_features, ngram_range)
    if len(train_texts) < 4:
        return {"scores": np.full(len(text_a), math.nan), "names": np.array([]), "coef": np.zeros(0), "diff": None, "C": C}
    try:
        vectorizer.fit(train_texts)
    except ValueError:
        return {"scores": np.full(len(text_a), math.nan), "names": np.array([]), "coef": np.zeros(0), "diff": None, "C": C}
    train_counts = vectorizer.transform(train_texts)
    df = np.asarray((train_counts > 0).sum(axis=0)).ravel()
    idf = smooth_idf(df, max(len(train_texts), 1))
    counts_a = vectorizer.transform(list(text_a)).tocsr()
    counts_b = vectorizer.transform(list(text_b)).tocsr()
    diff = abs_tfidf_diff(counts_a, counts_b, idf)
    clf = LogisticRegression(C=C, solver="liblinear", max_iter=200)
    yy = np.asarray(y)[train_mask]
    if len(np.unique(yy)) < 2:
        scores = np.full(len(text_a), math.nan)
        coef = np.zeros(diff.shape[1])
    else:
        clf.fit(diff[train_mask], yy)
        scores = clf.predict_proba(diff)[:, 1]
        coef = np.asarray(clf.coef_).ravel()
    return {
        "scores": scores,
        "names": np.array(vectorizer.get_feature_names_out()),
        "coef": coef,
        "diff": diff,
        "C": C,
    }


def choose_C(
    text_a: Sequence[str],
    text_b: Sequence[str],
    y: np.ndarray,
    group_idx: np.ndarray,
    group_key: np.ndarray,
    train_mask: np.ndarray,
    *,
    seed: int,
    min_df: int = 5,
    max_features: int = 20000,
) -> float:
    """Three DOI-grouped inner folds. The objective is ROC-AUC on the inner validation pairs."""
    from ..semantic_geometry.eval_semantic_geometry import N_INNER, paper_folds

    labels = paper_folds(group_key, train_mask, N_INNER, seed)
    best_c, best_val = C_GRID[0], -math.inf
    for C in C_GRID:
        aucs = []
        for j in range(N_INNER):
            inner_tr = train_mask & (labels != j)
            inner_va = train_mask & (labels == j)
            if int(inner_tr.sum()) < 20 or int(inner_va.sum()) < 10:
                continue
            fitted = probe_scores(text_a, text_b, y, inner_tr, C=C, min_df=min_df, max_features=max_features)
            met = mask_metrics(group_idx, fitted["scores"], y, inner_va)
            if math.isfinite(met["roc_auc"]):
                aucs.append(met["roc_auc"])
        val = float(np.mean(aucs)) if aucs else math.nan
        if math.isfinite(val) and val > best_val:
            best_c, best_val = C, val
    return float(best_c)


def top_ngrams(names: np.ndarray, coef: np.ndarray, k: int) -> list[tuple[str, float]]:
    if names.size == 0 or coef.size == 0:
        return []
    order = np.argsort(-np.abs(coef))[:k]
    return [(str(names[i]), float(coef[i])) for i in order if abs(float(coef[i])) > 0]


def correlated_ngrams(diff: sparse.spmatrix, target: np.ndarray, names: np.ndarray, row_mask: np.ndarray, k: int) -> list[tuple[str, float]]:
    """N-grams whose ``|tf(a)-tf(b)|`` correlates most with ``target`` on ``row_mask``."""
    if diff is None or names.size == 0 or int(row_mask.sum()) < 8:
        return []
    block = diff[row_mask]
    y = np.asarray(target, dtype=np.float64)[row_mask]
    yc = y - y.mean()
    y_std = float(yc.std())
    if y_std == 0.0:
        return []
    numer = np.asarray(block.T @ yc).ravel()
    mean = np.asarray(block.mean(axis=0)).ravel()
    second = np.asarray(block.multiply(block).mean(axis=0)).ravel()
    var = np.maximum(second - mean * mean, 0.0)
    std = np.sqrt(var) * y_std
    corr = np.divide(numer / block.shape[0], std, out=np.zeros_like(numer), where=std > 0)
    order = np.argsort(-np.abs(corr))[:k]
    return [(str(names[i]), float(corr[i])) for i in order if abs(float(corr[i])) > 0]


def surface_scores(features: np.ndarray, y: np.ndarray, train_mask: np.ndarray, C: float) -> np.ndarray:
    """Logistic regression on the four surface features. Higher means more paraphrase-like."""
    clf = LogisticRegression(C=C, solver="liblinear", max_iter=200)
    yy = np.asarray(y)[train_mask]
    if len(np.unique(yy)) < 2:
        return np.full(features.shape[0], math.nan)
    clf.fit(features[train_mask], yy)
    return clf.predict_proba(features)[:, 1]
