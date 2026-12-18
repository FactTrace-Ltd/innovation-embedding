"""Refit the published product subspace and the two discriminant baselines.

Every moment, scale, and ``α`` / ``γ`` choice uses the train side of a v1 fold.
``fit_excluded`` papers stay out of the fit. Product directions are the same
uncentered geneig map at ``γ = 0.1`` that the geometry run aggregated with L∞.
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from ..semantic_geometry.eval_semantic_geometry import (
    N_INNER,
    SELECTION_RANK,
    _better,
    moment_bundle,
    objective,
    paper_folds,
)
from ..semantic_geometry.linear import (
    ALPHAS,
    GAMMAS,
    PRODUCT_RS,
    RANK_GRID,
    channel_scale,
    consensus_eigh,
    cpca_basis,
    fisher_basis,
    geneig_basis,
    train_row_mask,
    whitened_bases,
)

GENEIG_GAMMA = 0.1
from ..semantic_geometry.scoring import CONFLICT_TYPES

# Published prompted product/linf/r4 figures (summary_metrics.csv / quantization.csv).
PARITY = {
    "continuous_all": 0.8663992208180197,
    "continuous_context_vs_min": 0.7535713698500143,
    "fourbit_all": 0.8416919434157684,
    "fourbit_balance_hi": 0.4453655231377745,
    "onebit_all": 0.7241136804372789,
    "onebit_balance_hi": 0.9986004262313507,
}
PARITY_AUC_TOL = 0.005
PARITY_BALANCE_TOL = 0.02

WINNING_AXIS: dict[str, tuple[str, int]] = {
    "Number": ("energy", 32),
    "Direction": ("energy", 16),
    "Significance": ("energy", 16),
    "Scope": ("energy", 16),
    "Causal wording": ("geneig", 1),
    "Certainty": ("geneig", 1),
    "Attribution": ("energy", 2),
}


def select_balanced(pack: Mapping[str, Any], train_mask: np.ndarray, seed: int) -> dict[str, float]:
    """Inner DOI-grouped CV for balanced cPCA ``α`` and balanced-consensus Fisher ``γ``."""
    labels = paper_folds(pack["group_key"], train_mask, N_INNER, seed)
    alpha_scores: dict[float, list[float]] = {a: [] for a in ALPHAS}
    gamma_scores: dict[float, list[float]] = {g: [] for g in GAMMAS}
    delta, y, kind = pack["delta"], pack["y"], pack["kind"]
    empty = np.zeros((0, delta.shape[1]))
    for j in range(N_INNER):
        inner_tr = train_mask & (labels != j)
        inner_va = train_mask & (labels == j)
        if int(inner_tr.sum()) < 8 or int(inner_va.sum()) < 4:
            continue
        bundle = moment_bundle(delta, empty, y, kind, inner_tr, np.zeros(0, dtype=bool))
        if bundle["cons"] is None or bundle["balanced"] is None:
            continue
        for alpha in ALPHAS:
            basis = cpca_basis(bundle["balanced"], bundle["cons"], alpha, SELECTION_RANK)
            scores = -np.linalg.norm(delta @ basis, axis=1)
            alpha_scores[alpha].append(objective(scores, inner_va, y, pack["group_idx"], pack["masks"]))
        evals, vecs = consensus_eigh(bundle["cons"])
        family = whitened_bases(bundle["balanced"], evals, vecs, GAMMAS, SELECTION_RANK)
        for gamma in GAMMAS:
            w = family[float(gamma)][0][:, :SELECTION_RANK]
            scores = -np.linalg.norm(delta @ w, axis=1)
            gamma_scores[gamma].append(objective(scores, inner_va, y, pack["group_idx"], pack["masks"]))
    best_a, best_av = 1.0, -math.inf
    for alpha in ALPHAS:
        val = float(np.nanmean(alpha_scores[alpha])) if alpha_scores[alpha] else math.nan
        if _better(val, alpha, best_av, best_a):
            best_a, best_av = alpha, val
    best_g, best_gv = 0.1, -math.inf
    for gamma in GAMMAS:
        val = float(np.nanmean(gamma_scores[gamma])) if gamma_scores[gamma] else math.nan
        if _better(val, gamma, best_gv, best_g):
            best_g, best_gv = gamma, val
    return {"alpha_balanced": float(best_a), "gamma_balanced_cons": float(best_g)}


def _product_pieces(q: Mapping[str, np.ndarray], delta: np.ndarray, cons_mask: np.ndarray, rank: int) -> list[np.ndarray]:
    cons = delta[cons_mask]
    pieces = []
    for name in CONFLICT_TYPES:
        basis = q[name][:, : min(rank, q[name].shape[1])]
        scale = channel_scale(np.linalg.norm(cons @ basis, axis=1))
        pieces.append(basis / scale)
    return pieces


def fit_fold(pack: Mapping[str, Any], fold: int, *, with_discriminant: bool) -> dict[str, Any]:
    """Geneig product blocks for r in {2, 4, 8}. Discriminant bases only when requested."""
    t0 = time.perf_counter()
    tr = train_row_mask(pack["cv_fold"], pack["fit_ok"], fold)
    delta, y, kind = pack["delta"], pack["y"], pack["kind"]
    empty = np.zeros((0, delta.shape[1]))
    bundle = moment_bundle(delta, empty, y, kind, tr, np.zeros(0, dtype=bool))
    if bundle["cons"] is None:
        raise RuntimeError(f"Fold {fold} has no consensus moment.")
    q: dict[str, np.ndarray] = {}
    for name in CONFLICT_TYPES:
        if name not in bundle["per"]:
            raise RuntimeError(f"Fold {fold} is missing the {name} conflict moment.")
        q[name] = geneig_basis(bundle["per"][name], bundle["cons"], GENEIG_GAMMA, max(RANK_GRID))
    cons_mask = tr & (y == 1)
    pieces = {r: _product_pieces(q, delta, cons_mask, r) for r in PRODUCT_RS}
    train_text = np.unique(np.concatenate([pack["ia"][tr], pack["ib"][tr]])).astype(np.int64)
    chosen = {"alpha_balanced": math.nan, "gamma_balanced_cons": math.nan}
    cpca = np.zeros((delta.shape[1], 0))
    fisher = np.zeros((delta.shape[1], 0))
    if with_discriminant:
        chosen = select_balanced(pack, tr, seed=42 + int(fold))
        cpca = cpca_basis(bundle["balanced"], bundle["cons"], chosen["alpha_balanced"], 32)
        fisher = fisher_basis(bundle["balanced"], bundle["cons"], chosen["gamma_balanced_cons"], 32)
    return {
        "fold": int(fold),
        "encoder": pack["encoder"],
        "q": q,
        "pieces": pieces,
        "train_text": train_text,
        "train_mask": tr,
        "cpca": cpca,
        "fisher": fisher,
        "chosen": chosen,
        "seconds": time.perf_counter() - t0,
    }


def save_fold(path: Path, model: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    names = list(CONFLICT_TYPES)
    payload: dict[str, np.ndarray] = {
        "channel_names": np.array(names),
        "train_text": np.asarray(model["train_text"], dtype=np.int64),
        "alpha": np.array([model["chosen"]["alpha_balanced"]], dtype=np.float64),
        "gamma": np.array([model["chosen"]["gamma_balanced_cons"]], dtype=np.float64),
        "cpca": np.asarray(model["cpca"], dtype=np.float64),
        "fisher": np.asarray(model["fisher"], dtype=np.float64),
    }
    for rank, pieces in model["pieces"].items():
        payload[f"product_r{rank}"] = np.concatenate(pieces, axis=1)
    for i, name in enumerate(names):
        payload[f"q_{i}"] = np.asarray(model["q"][name], dtype=np.float64)
    np.savez(path, **payload)


def load_fold(path: Path, encoder: str, fold: int) -> dict[str, Any]:
    with np.load(path, allow_pickle=False) as blob:
        names = [str(x) for x in blob["channel_names"].tolist()]
        q = {name: np.asarray(blob[f"q_{i}"], dtype=np.float64) for i, name in enumerate(names)}
        pieces = {}
        for rank in PRODUCT_RS:
            stacked = np.asarray(blob[f"product_r{rank}"], dtype=np.float64)
            width = stacked.shape[1] // len(names)
            pieces[rank] = [stacked[:, i * width : (i + 1) * width] for i in range(len(names))]
        return {
            "fold": fold,
            "encoder": encoder,
            "q": q,
            "pieces": pieces,
            "train_text": np.asarray(blob["train_text"], dtype=np.int64),
            "cpca": np.asarray(blob["cpca"], dtype=np.float64),
            "fisher": np.asarray(blob["fisher"], dtype=np.float64),
            "chosen": {
                "alpha_balanced": float(blob["alpha"][0]),
                "gamma_balanced_cons": float(blob["gamma"][0]),
            },
            "seconds": 0.0,
        }


def projection_path(directory: Path, encoder: str, fold: int) -> Path:
    return directory / f"{encoder}_fold{fold}.npz"


def load_or_fit(pack: Mapping[str, Any], folds: Sequence[int], directory: Path, *, with_discriminant: bool, refit: bool) -> list[dict[str, Any]]:
    models = []
    for fold in folds:
        path = projection_path(directory, pack["encoder"], int(fold))
        if path.exists() and not refit:
            models.append(load_fold(path, pack["encoder"], int(fold)))
            continue
        model = fit_fold(pack, int(fold), with_discriminant=with_discriminant)
        save_fold(path, model)
        models.append(model)
    return models


def assert_parity(continuous_all: float, continuous_cvm: float, fourbit_all: float, fourbit_balance: float, onebit_all: float, onebit_balance: float) -> None:
    checks = {
        "continuous all": (continuous_all, PARITY["continuous_all"], PARITY_AUC_TOL),
        "continuous context_vs_min": (continuous_cvm, PARITY["continuous_context_vs_min"], PARITY_AUC_TOL),
        "4-bit all": (fourbit_all, PARITY["fourbit_all"], PARITY_AUC_TOL),
        "4-bit balance hi": (fourbit_balance, PARITY["fourbit_balance_hi"], PARITY_BALANCE_TOL),
        "1-bit all": (onebit_all, PARITY["onebit_all"], PARITY_AUC_TOL),
        "1-bit balance hi": (onebit_balance, PARITY["onebit_balance_hi"], PARITY_BALANCE_TOL),
    }
    bad = []
    for name, (got, target, tol) in checks.items():
        if not math.isfinite(got) or abs(got - target) > tol:
            bad.append(f"{name}: got {got:.6f}, published {target:.6f}, tol {tol}")
    if bad:
        raise AssertionError("Refit does not match the published product/linf/r4 numbers:\n" + "\n".join(bad))
