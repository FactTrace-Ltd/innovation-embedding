"""Semantic-aware linear geometry on frozen Harrier vectors.

Fits every basis on the train side of the v1 DOI-grouped folds (``fit_excluded``
papers never enter a moment, a scale, or a hyperparameter choice). Nested
``α`` / ``γ`` choice uses a second DOI-grouped split of that train side.
High-cosine slices are the pairs with raw Harrier cosine above 0.99 and 0.97,
shared by the raw and prompted runs.

Does not re-encode, does not train neural weights, and does not write the
production PCA-ITQ file. ``--check-retrieval`` is off unless requested.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import shutil
import subprocess
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from ..fof.eval_fof_benchmark import (
    CONTRADICTION_SENSITIVE_PROMPT,
    load_collision_pairs,
    load_harrier_cached_vectors,
    write_csv,
)
from ..loaders import _default_local_dir, load_claim_groups
from ..paths import (
    DOCS_DIR,
    FIXTURES_DIR,
    PROJECT_ROOT,
    SEMANTIC_RESULTS_DIR,
    STEP2_HARRIER_CACHE_DIR,
)
from ..step2.data import build_pair_table, pair_cosine
from ..step2.eval_step2_hybrid import stored_collision_vectors
from ..step2.splits import load_splits
from .linear import (
    ALPHAS,
    CONCEPT_DIMS,
    DIMS,
    GAMMAS,
    NATIVE_KS,
    PRODUCT_RS,
    RANK_GRID,
    STYLE_RANK_GRID,
    aggregate_channels,
    channel_scale,
    concept_directions,
    consensus_eigh,
    cpca_basis,
    equal_energy_mean,
    explained_at,
    fit_itq_rotation,
    geneig_basis,
    max_bin_share,
    mean_abs_pairwise_cosine,
    participation_ratio,
    pca_components,
    principal_angles_deg,
    quantile_codes,
    quantile_edges,
    ridge_direction,
    second_moment,
    sign_bits,
    svd_basis,
    train_row_mask,
    uniform_codes,
    whitened_bases,
)
from .scoring import (
    CONFLICT_TYPES,
    collision_separation,
    column_auc,
    column_cohens_d,
    column_snr,
    mask_metrics,
    mean_std,
    slice_masks,
)

LOG = logging.getLogger("semantic_geometry")

SELECTION_RANK = 32
N_INNER = 3
GENEIG_GAMMA = 0.1
TRIVIAL_PAIRS = (6, 8, 9)
NONTRIVIAL_PAIRS = (1, 2, 3, 4, 5, 7)
SELECTION_SLICES = list(CONFLICT_TYPES) + ["matched_min", "matched_ctx", "surface_vs_ctx", "context_vs_min"]
QUANT_FAMILIES = ("cpca", "fisher", "product")
PRODUCTION_ITQ = PROJECT_ROOT / "services" / "cpu" / "fingerprint" / "pca_itq_params.npz"
FITTED_FAMILIES = {"pca", "cpca", "fisher", "product", "erase_l2", "erase_cos", "concept_l2", "concept_cos", "ridge", "geneig", "energy", "svd_energy", "native", "svd1"}


def _projected_cosine(a: np.ndarray, b: np.ndarray, basis: np.ndarray) -> np.ndarray:
    """Cosine after removing an orthonormal basis. Symmetric in the two claims."""
    def _proj(z: np.ndarray) -> np.ndarray:
        y = z - (z @ basis) @ basis.T
        nrm = np.linalg.norm(y, axis=1, keepdims=True)
        return y / np.maximum(nrm, 1e-12)

    return np.sum(_proj(a) * _proj(b), axis=1)


def column_distance(delta: np.ndarray, basis: np.ndarray) -> np.ndarray:
    """``||BᵀΔ||_2`` with ``basis`` shaped ``(p, r)``."""
    if basis.ndim == 1:
        basis = basis[:, None]
    if basis.shape[1] == 0:
        n = 1 if np.asarray(delta).ndim == 1 else delta.shape[0]
        return np.zeros(n, dtype=np.float64)
    d = np.asarray(delta, dtype=np.float64)
    if d.ndim == 1:
        d = d[None, :]
    return np.linalg.norm(d @ basis, axis=1)


def complement_distance(delta: np.ndarray, basis: np.ndarray, delta_sq: np.ndarray) -> np.ndarray:
    """``||(I − BBᵀ)Δ||_2`` for an orthonormal ``basis``. Pair order does not matter."""
    if basis.ndim == 1:
        basis = basis[:, None]
    if basis.shape[1] == 0:
        return np.sqrt(np.maximum(delta_sq, 0.0))
    proj = delta @ basis
    return np.sqrt(np.maximum(delta_sq - np.sum(proj * proj, axis=1), 0.0))


def _moment(delta: np.ndarray, mask: np.ndarray) -> np.ndarray | None:
    if int(np.asarray(mask).sum()) < 2:
        return None
    return second_moment(delta[mask])


def moment_bundle(delta, style_delta, y, kind, row_mask, style_mask) -> dict[str, Any]:
    """Pooled and class-balanced conflict moments, plus consensus with and without style."""
    per = {}
    for ct in CONFLICT_TYPES:
        s = _moment(delta, row_mask & (y == 0) & (kind == ct))
        if s is not None:
            per[ct] = s
    pooled = _moment(delta, row_mask & (y == 0))
    balanced = equal_energy_mean(list(per.values())) if per else None
    cons = _moment(delta, row_mask & (y == 1))
    sty = _moment(style_delta, style_mask)
    blocks = [b for b in (cons, sty) if b is not None]
    mixed = equal_energy_mean(blocks) if blocks else None
    return {"per": per, "pooled": pooled, "balanced": balanced, "cons": cons, "cons_style": mixed}


def paper_folds(group_key: np.ndarray, eligible: np.ndarray, n_inner: int, seed: int) -> np.ndarray:
    """DOI-grouped inner fold ids. Rows that are not eligible stay at -1."""
    labels = np.full(len(group_key), -1, dtype=np.int64)
    papers = np.unique(np.asarray(group_key)[np.asarray(eligible, dtype=bool)])
    if papers.size == 0:
        return labels
    order = np.array(papers, copy=True)
    np.random.RandomState(seed).shuffle(order)
    mapping = {p: i % n_inner for i, p in enumerate(order.tolist())}
    for i in np.flatnonzero(eligible):
        labels[i] = mapping[group_key[i]]
    return labels


def objective(scores: np.ndarray, row_mask: np.ndarray, y: np.ndarray, group_idx: np.ndarray, masks: Mapping[str, np.ndarray]) -> float:
    """Mean ROC-AUC over conflict types and the four style cells. Inner-val only."""
    aucs = []
    for name in SELECTION_SLICES:
        met = mask_metrics(group_idx, scores, y, row_mask & masks[name])
        aucs.append(met["roc_auc"])
    return float(np.nanmean(np.array(aucs, dtype=np.float64)))


def _better(val: float, param: float, best_val: float, best_param: float) -> bool:
    if not math.isfinite(val):
        return False
    if not math.isfinite(best_val):
        return True
    if val > best_val + 1e-4:
        return True
    return abs(val - best_val) <= 1e-4 and param > best_param


def conflict_mean(scores, row_mask, y, group_idx, masks) -> tuple[float, float]:
    aucs, seps = [], []
    for ct in CONFLICT_TYPES:
        met = mask_metrics(group_idx, scores, y, row_mask & masks[ct])
        aucs.append(met["roc_auc"])
        seps.append(met["separable_rate"])
    return float(np.nanmean(aucs)), float(np.nanmean(seps))


def build_pack(table, vecs: Mapping[str, np.ndarray], groups, encoder: str):
    texts = list(dict.fromkeys(table.texts()))
    index = {t: i for i, t in enumerate(texts)}
    missing = [t for t in texts if t not in vecs]
    if missing:
        raise FileNotFoundError(f"{encoder} cache is missing {len(missing)} pilot texts.")
    x = np.stack([np.asarray(vecs[t], dtype=np.float64) for t in texts])
    ia = np.array([index[t] for t in table.source_text], dtype=np.int64)
    ib = np.array([index[t] for t in table.cand_text], dtype=np.int64)
    delta = x[ib] - x[ia]
    meta: dict[str, tuple[int, bool, str]] = {}
    for i, sid in enumerate(table.seed_id.tolist()):
        if sid not in meta:
            meta[sid] = (int(table.cv_fold[i]), bool(table.fit_ok[i]), str(table.group_key[i]))
    style_rows, cons_rows = [], []
    for g in groups:
        fold, ok, key = meta[g.seed_id]
        surf = next((v.text for v in g.consensus if v.consensus_subtype == "surface"), None)
        ctx = next((v.text for v in g.consensus if v.consensus_subtype == "context"), None)
        if surf and ctx and surf in index and ctx in index:
            style_rows.append((index[ctx], index[surf], fold, ok, key))
        for v in g.consensus:
            if v.text not in index:
                continue
            is_ctx = v.consensus_subtype == "context"
            if v.consensus_subtype in ("surface", "context"):
                cons_rows.append((index[v.text], is_ctx, fold, ok, key))
    if style_rows:
        s_ib = np.array([r[0] for r in style_rows])
        s_ia = np.array([r[1] for r in style_rows])
        style_delta = x[s_ib] - x[s_ia]
        style_fold = np.array([r[2] for r in style_rows])
        style_fit = np.array([r[3] for r in style_rows])
        style_key = np.array([r[4] for r in style_rows], dtype=object)
    else:
        style_delta = np.zeros((0, x.shape[1]))
        style_fold = np.zeros(0, dtype=np.int64)
        style_fit = np.zeros(0, dtype=bool)
        style_key = np.array([], dtype=object)
    return {
        "encoder": encoder,
        "X": x,
        "texts": texts,
        "index": index,
        "ia": ia,
        "ib": ib,
        "delta": delta,
        "delta_sq": np.sum(delta * delta, axis=1),
        "y": table.y,
        "kind": np.asarray(table.kind),
        "version": np.asarray(table.version),
        "group_idx": table.group_idx,
        "group_key": np.asarray(table.group_key),
        "cv_fold": table.cv_fold,
        "fit_ok": table.fit_ok,
        "masks": slice_masks(table.y, table.kind, table.version),
        "cosine": pair_cosine(table, {t: x[i] for i, t in enumerate(texts)}),
        "style_delta": style_delta,
        "style_fold": style_fold,
        "style_fit": style_fit,
        "style_key": style_key,
        "cons_index": np.array([r[0] for r in cons_rows], dtype=np.int64) if cons_rows else np.zeros(0, dtype=np.int64),
        "cons_is_ctx": np.array([r[1] for r in cons_rows], dtype=bool) if cons_rows else np.zeros(0, dtype=bool),
        "cons_fold": np.array([r[2] for r in cons_rows], dtype=np.int64) if cons_rows else np.zeros(0, dtype=np.int64),
        "cons_fit": np.array([r[3] for r in cons_rows], dtype=bool) if cons_rows else np.zeros(0, dtype=bool),
        "cons_key": np.array([r[4] for r in cons_rows], dtype=object) if cons_rows else np.array([], dtype=object),
        "n_style_groups": len(style_rows),
    }


def _score_subspace(delta: np.ndarray, basis: np.ndarray) -> np.ndarray:
    return -column_distance(delta, basis)


def _record(rows: list, pack, name: str, family: str, scores: np.ndarray, fold: int, split: str, band: str, mask_extra: np.ndarray | None):
    y, g = pack["y"], pack["group_idx"]
    base = np.ones(len(y), dtype=bool) if mask_extra is None else mask_extra
    for slice_name, mask in pack["masks"].items():
        met = mask_metrics(g, scores, y, base & mask)
        rows.append({
            "encoder": pack["encoder"], "method": name, "family": family, "band": band, "slice": slice_name,
            "fold": fold, "split": split, **met,
        })


def select_hypers(pack, train_mask, style_train, seed: int) -> dict[str, float]:
    """DOI-grouped inner CV. Returns chosen α per cPCA variant and γ per Fisher variant."""
    labels = paper_folds(pack["group_key"], train_mask, N_INNER, seed)
    mapping = {}
    for i in np.flatnonzero(train_mask):
        mapping[pack["group_key"][i]] = int(labels[i])
    style_lab = np.array([mapping.get(k, -1) for k in pack["style_key"]], dtype=np.int64)
    alpha_scores: dict[tuple[str, float], list[float]] = {(v, a): [] for v in ("pooled", "balanced") for a in ALPHAS}
    gamma_scores: dict[tuple[str, float], list[float]] = {
        (v, g): [] for v in ("pooled/cons", "balanced/cons", "pooled/cons_style", "balanced/cons_style") for g in GAMMAS
    }
    delta, y, kind = pack["delta"], pack["y"], pack["kind"]
    for j in range(N_INNER):
        inner_tr = train_mask & (labels != j)
        inner_va = train_mask & (labels == j)
        if int(inner_tr.sum()) < 8 or int(inner_va.sum()) < 4:
            continue
        style_inner = style_train & (style_lab >= 0) & (style_lab != j)
        bundle = moment_bundle(delta, pack["style_delta"], y, kind, inner_tr, style_inner)
        if bundle["cons"] is None:
            continue
        evals, v = consensus_eigh(bundle["cons"])
        evals_m, v_m = (consensus_eigh(bundle["cons_style"]) if bundle["cons_style"] is not None else (None, None))
        for variant, s_c in (("pooled", bundle["pooled"]), ("balanced", bundle["balanced"])):
            if s_c is None:
                continue
            for alpha in ALPHAS:
                basis = cpca_basis(s_c, bundle["cons"], alpha, SELECTION_RANK)
                scores = _score_subspace(delta, basis)
                alpha_scores[(variant, alpha)].append(objective(scores, inner_va, y, pack["group_idx"], pack["masks"]))
            prepared = [("cons", evals, v)]
            if evals_m is not None:
                prepared.append(("cons_style", evals_m, v_m))
            for cname, ev, vv in prepared:
                family = whitened_bases(s_c, ev, vv, GAMMAS, SELECTION_RANK)
                for gamma, (w, _q) in family.items():
                    scores = _score_subspace(delta, w[:, :SELECTION_RANK])
                    gamma_scores[(f"{variant}/{cname}", gamma)].append(objective(scores, inner_va, y, pack["group_idx"], pack["masks"]))
    chosen: dict[str, float] = {}
    for variant in ("pooled", "balanced"):
        best_a, best_v = 1.0, -math.inf
        for alpha in ALPHAS:
            val = float(np.nanmean(alpha_scores[(variant, alpha)])) if alpha_scores[(variant, alpha)] else math.nan
            if _better(val, alpha, best_v, best_a):
                best_a, best_v = alpha, val
        chosen[f"alpha_{variant}"] = best_a
    for variant in ("pooled/cons", "balanced/cons", "pooled/cons_style", "balanced/cons_style"):
        best_g, best_v = 0.1, -math.inf
        for gamma in GAMMAS:
            vals = gamma_scores[(variant, gamma)]
            val = float(np.nanmean(vals)) if vals else math.nan
            if _better(val, gamma, best_v, best_g):
                best_g, best_v = gamma, val
        chosen[f"gamma_{variant}"] = best_g
    return chosen


def run_fold(pack, fold: int, coll_a: np.ndarray, coll_b: np.ndarray, sample_idx: np.ndarray) -> dict[str, Any]:
    """Fit on the complement of ``fold`` and score every pair. Collision distances are this fold's model."""
    t0 = time.perf_counter()
    tr = train_row_mask(pack["cv_fold"], pack["fit_ok"], fold)
    te = pack["cv_fold"] == fold
    style_tr = pack["style_fit"] & (pack["style_fold"] != fold)
    chosen = select_hypers(pack, tr, style_tr, seed=42 + fold)
    LOG.info("%s fold %d hypers %s (select %.1fs)", pack["encoder"], fold, {k: round(v, 4) for k, v in chosen.items()}, time.perf_counter() - t0)
    delta, y, kind = pack["delta"], pack["y"], pack["kind"]
    bundle = moment_bundle(delta, pack["style_delta"], y, kind, tr, style_tr)
    methods: list[tuple[str, str, np.ndarray]] = [("cosine/1024", "cosine", pack["cosine"])]
    hyper_rows: list[dict[str, Any]] = []
    spectrum: list[dict[str, Any]] = []
    angles: list[dict[str, Any]] = []
    native_sel: list[dict[str, Any]] = []
    coll: dict[str, np.ndarray] = {}
    sample_rows: list[dict[str, Any]] = []
    geneig_q: dict[str, np.ndarray] = {}

    def keep(name: str, family: str, scores: np.ndarray, basis: np.ndarray | None = None):
        methods.append((name, family, scores))
        if basis is not None and coll_a.size:
            coll[name] = column_distance(coll_a - coll_b, basis)

    # --- Exp A: native coordinates, SVD, preferred directions ---
    scan: dict[tuple[str, str], list[np.ndarray]] = {}
    svd_bases: dict[str, np.ndarray] = {}
    for ct in CONFLICT_TYPES:
        conf_tr = tr & (y == 0) & (kind == ct)
        rows = tr & ((y == 1) | ((y == 0) & (kind == ct)))
        if int(conf_tr.sum()) < 2 or int((rows & (y == 1)).sum()) < 2:
            continue
        auc = column_auc(np.abs(delta[rows]), y[rows] == 0)
        order = np.argsort(-np.where(np.isfinite(auc), auc, -np.inf), kind="mergesort")
        for k in NATIVE_KS:
            idx = order[:k]
            native_sel.append({"encoder": pack["encoder"], "fold": fold, "conflict": ct, "k": k, "dims": ",".join(str(int(i)) for i in idx)})
            keep(f"native/{ct}/k{k}", "native", -np.linalg.norm(delta[:, idx], axis=1))
            if coll_a.size:
                coll[f"native/{ct}/k{k}"] = np.linalg.norm((coll_a - coll_b)[:, idx], axis=1)
        basis_svd, energy = svd_basis(delta[conf_tr], max(RANK_GRID))
        svd_bases[ct] = basis_svd
        explained = explained_at(energy, RANK_GRID)
        cos_mean, n_cos = mean_abs_pairwise_cosine(delta[conf_tr], seed=fold)
        for k, frac in explained.items():
            spectrum.append({
                "encoder": pack["encoder"], "fold": fold, "conflict": ct, "k": k, "explained": frac,
                "participation_ratio": participation_ratio(energy), "mean_abs_cos": cos_mean, "n_vectors": int(conf_tr.sum()), "n_cos": n_cos,
            })
        if basis_svd.shape[1]:
            keep(f"svd1/{ct}", "svd1", -np.abs(delta @ basis_svd[:, 0]), basis_svd[:, :1])
            for r in RANK_GRID:
                b_r = basis_svd[:, : min(r, basis_svd.shape[1])]
                keep(f"svd_energy/{ct}/r{r}", "svd_energy", _score_subspace(delta, b_r), b_r)
        if bundle["cons"] is None or ct not in bundle["per"]:
            continue
        q = geneig_basis(bundle["per"][ct], bundle["cons"], GENEIG_GAMMA, max(RANK_GRID))
        geneig_q[ct] = q
        keep(f"geneig/{ct}", "geneig", -np.abs(delta @ q[:, 0]), q[:, :1])
        for r in RANK_GRID:
            keep(f"energy/{ct}/r{r}", "energy", _score_subspace(delta, q[:, : min(r, q.shape[1])]), q[:, : min(r, q.shape[1])])
        direction = ridge_direction(delta[conf_tr], delta[tr & (y == 1)], gamma=1.0)
        keep(f"ridge/{ct}", "ridge", -np.abs(delta @ direction), direction[:, None])
        te_conf = (pack["cv_fold"] == fold) & (y == 0) & (kind == ct)
        for ref, ref_mask in {
            "combined": (pack["cv_fold"] == fold) & (y == 1),
            "surface": (pack["cv_fold"] == fold) & (y == 1) & (kind == "surface"),
            "context": (pack["cv_fold"] == fold) & (y == 1) & (kind == "context"),
        }.items():
            sub = ref_mask | te_conf
            if int(ref_mask.sum()) < 2 or int(te_conf.sum()) < 2:
                continue
            abs_d = np.abs(delta[sub])
            scan[(ct, ref)] = [
                column_auc(abs_d, y[sub] == 0),
                column_cohens_d(abs_d, y[sub] == 0),
                column_snr(delta[sub], y[sub] == 0, y[sub] == 1),
            ]
        if sample_idx.size and q.shape[1]:
            for i in sample_idx:
                if int(pack["cv_fold"][i]) != fold or str(kind[i]) != ct or int(y[i]) != 0:
                    continue
                sample_rows.append({
                    "encoder": pack["encoder"], "fold": fold, "row": int(i), "conflict": ct,
                    "abs_geneig": float(abs(delta[i] @ q[:, 0])),
                    "energy_r4": float(column_distance(delta[i : i + 1], q[:, : min(4, q.shape[1])])[0]),
                })

    # --- Exp B: style subspace ---
    style_basis, style_energy = svd_basis(pack["style_delta"][style_tr], max(STYLE_RANK_GRID)) if int(style_tr.sum()) >= 2 else (np.zeros((delta.shape[1], 0)), np.zeros(0))
    style_explained = explained_at(style_energy, STYLE_RANK_GRID)
    for k, frac in style_explained.items():
        spectrum.append({
            "encoder": pack["encoder"], "fold": fold, "conflict": "style_ctx_minus_min", "k": k, "explained": frac,
            "participation_ratio": participation_ratio(style_energy), "mean_abs_cos": math.nan, "n_vectors": int(style_tr.sum()), "n_cos": 0,
        })
    for ct, b in svd_bases.items():
        if style_basis.shape[1] == 0 or b.shape[1] == 0:
            continue
        for k in STYLE_RANK_GRID:
            kk = min(k, style_basis.shape[1])
            for r in RANK_GRID:
                rr = min(r, b.shape[1])
                ang = principal_angles_deg(style_basis[:, :kk], b[:, :rr])
                angles.append({
                    "encoder": pack["encoder"], "fold": fold, "conflict": ct, "k": k, "r": r,
                    "min_angle_deg": float(ang.min()) if ang.size else math.nan,
                    "median_angle_deg": float(np.median(ang)) if ang.size else math.nan,
                })
    if style_basis.shape[1]:
        for k in STYLE_RANK_GRID:
            b = style_basis[:, : min(k, style_basis.shape[1])]
            keep(f"erase_l2/k{k}", "erase_l2", -complement_distance(delta, b, pack["delta_sq"]))
            y_hat = pack["X"] - (pack["X"] @ b) @ b.T
            nrm = np.linalg.norm(y_hat, axis=1, keepdims=True)
            y_hat = y_hat / np.maximum(nrm, 1e-12)
            cos = np.einsum("ij,ij->i", y_hat[pack["ia"]], y_hat[pack["ib"]])
            keep(f"erase_cos/k{k}", "erase_cos", cos)
            if coll_a.size:
                diff = coll_a - coll_b
                coll[f"erase_l2/k{k}"] = complement_distance(diff, b, np.sum(diff * diff, axis=1))
                coll[f"erase_cos/k{k}"] = 1.0 - _projected_cosine(coll_a, coll_b, b)
    cons_tr = pack["cons_fit"] & (pack["cons_fold"] != fold)
    if int(cons_tr.sum()) >= 4 and int(pack["cons_is_ctx"][cons_tr].sum()) >= 2 and int((~pack["cons_is_ctx"][cons_tr]).sum()) >= 2:
        dirs = concept_directions(pack["X"][pack["cons_index"][cons_tr]], pack["cons_is_ctx"][cons_tr], max(CONCEPT_DIMS))
        for m in CONCEPT_DIMS:
            if dirs.shape[1] < 1:
                break
            b = dirs[:, : min(m, dirs.shape[1])]
            keep(f"concept_l2/m{m}", "concept_l2", -complement_distance(delta, b, pack["delta_sq"]))
            y_hat = pack["X"] - (pack["X"] @ b) @ b.T
            nrm = np.linalg.norm(y_hat, axis=1, keepdims=True)
            y_hat = y_hat / np.maximum(nrm, 1e-12)
            keep(f"concept_cos/m{m}", "concept_cos", np.einsum("ij,ij->i", y_hat[pack["ia"]], y_hat[pack["ib"]]))
            if coll_a.size:
                diff = coll_a - coll_b
                coll[f"concept_l2/m{m}"] = complement_distance(diff, b, np.sum(diff * diff, axis=1))
                coll[f"concept_cos/m{m}"] = 1.0 - _projected_cosine(coll_a, coll_b, b)

    # --- Exp C ---
    text_ids = np.unique(np.concatenate([pack["ia"][tr], pack["ib"][tr]]))
    pca = pca_components(pack["X"][text_ids], max(DIMS))
    saved: dict[str, Any] = {"fold": fold, "train_text": text_ids, "pca": pca, "cpca": {}, "fisher": {}, "product_q": geneig_q, "chosen": chosen}
    if pca.shape[1]:
        for d in DIMS:
            b = pca[:, : min(d, pca.shape[1])]
            scores = _score_subspace(delta, b)
            keep(f"pca/d{d}", "pca", scores, b)
            _grid_row(hyper_rows, pack, fold, "pca", "pca", math.nan, math.nan, d, scores, tr, te)
    if bundle["cons"] is not None:
        for variant, s_c in (("pooled", bundle["pooled"]), ("balanced", bundle["balanced"])):
            if s_c is None:
                continue
            alpha = chosen[f"alpha_{variant}"]
            basis = cpca_basis(s_c, bundle["cons"], alpha, max(DIMS))
            saved["cpca"][variant] = basis
            for d in DIMS:
                b = basis[:, : min(d, basis.shape[1])]
                scores = _score_subspace(delta, b)
                keep(f"cpca/{variant}/d{d}", "cpca", scores, b)
                _grid_row(hyper_rows, pack, fold, "cpca", variant, alpha, math.nan, d, scores, tr, te)
            for alpha_i in ALPHAS:
                if alpha_i == alpha:
                    continue
                b_all = cpca_basis(s_c, bundle["cons"], alpha_i, max(DIMS))
                for d in DIMS:
                    _grid_row(hyper_rows, pack, fold, "cpca", variant, alpha_i, math.nan, d, _score_subspace(delta, b_all[:, : min(d, b_all.shape[1])]), tr, te)
        evals, v = consensus_eigh(bundle["cons"])
        evals_m = v_m = None
        if bundle["cons_style"] is not None:
            evals_m, v_m = consensus_eigh(bundle["cons_style"])
        for variant, s_c in (("pooled", bundle["pooled"]), ("balanced", bundle["balanced"])):
            if s_c is None:
                continue
            for cname, ev, vv in (("cons", evals, v), ("cons_style", evals_m, v_m)):
                if ev is None:
                    continue
                key = f"{variant}/{cname}"
                family = whitened_bases(s_c, ev, vv, GAMMAS, max(DIMS))
                gamma = float(chosen[f"gamma_{key}"])
                nearest = min(family, key=lambda g: abs(g - gamma))
                saved["fisher"][key] = family[nearest][0]
                for g, (w, _q) in family.items():
                    for d in DIMS:
                        scores = _score_subspace(delta, w[:, : min(d, w.shape[1])])
                        if abs(g - nearest) < 1e-12:
                            keep(f"fisher/{key}/d{d}", "fisher", scores, w[:, : min(d, w.shape[1])])
                        _grid_row(hyper_rows, pack, fold, "fisher", key, math.nan, g, d, scores, tr, te)
    saved["product_blocks"] = {}
    if geneig_q and bundle["cons"] is not None:
        cons_delta = delta[tr & (y == 1)]
        for r in PRODUCT_RS:
            cols, pieces = [], []
            for ct, q in geneig_q.items():
                b = q[:, : min(r, q.shape[1])]
                if b.shape[1] == 0 or cons_delta.shape[0] < 2:
                    continue
                scale = channel_scale(column_distance(cons_delta, b))
                pieces.append(b / scale)
                cols.append(column_distance(delta, pieces[-1]))
            if not cols:
                continue
            saved["product_blocks"][r] = pieces
            mat = np.column_stack(cols)
            ch = np.column_stack([column_distance(coll_a - coll_b, b) for b in pieces]) if coll_a.size else None
            for how in ("l2", "linf", "lse"):
                methods.append((f"product/{how}/r{r}", "product", -aggregate_channels(mat, how)))
                if ch is not None:
                    coll[f"product/{how}/r{r}"] = aggregate_channels(ch, how)
    saved["scales_ready"] = True
    fold_rows: list[dict[str, Any]] = []
    high_note = pack.get("highcos", {})
    for name, family, scores in methods:
        if name in coll or coll_a.size == 0:
            pass
        elif name == "cosine/1024" and coll_a.size:
            coll[name] = 1.0 - np.sum(coll_a * coll_b, axis=1)
        _record(fold_rows, pack, name, family, scores, fold, "test", "full", te)
        if family in FITTED_FAMILIES or family == "cosine":
            _record(fold_rows, pack, name, family, scores, fold, "train", "full", tr)
        for band, hc in high_note.items():
            _record(fold_rows, pack, name, family, scores, fold, "test", band, te & hc)
    LOG.info("%s fold %d scored %d methods in %.1fs", pack["encoder"], fold, len(methods), time.perf_counter() - t0)
    return {
        "rows": fold_rows, "hyper": hyper_rows, "spectrum": spectrum, "angles": angles, "native_sel": native_sel,
        "scan": scan, "coll": coll, "sample": sample_rows, "saved": saved, "chosen": chosen,
    }


def _grid_row(rows, pack, fold, family, variant, alpha, gamma, d, scores, tr, te):
    for split, mask in (("train", tr), ("test", te)):
        met = mask_metrics(pack["group_idx"], scores, pack["y"], mask)
        c_auc, c_sep = conflict_mean(scores, mask, pack["y"], pack["group_idx"], pack["masks"])
        rows.append({
            "encoder": pack["encoder"], "family": family, "variant": variant, "alpha": alpha, "gamma": gamma,
            "d": d, "fold": fold, "split": split, "auc": met["roc_auc"], "separable_rate": met["separable_rate"],
            "conflict_auc": c_auc, "conflict_sep": c_sep,
        })


def aggregate(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple, list] = defaultdict(list)
    for r in rows:
        if r.get("split") not in (None, "test"):
            continue
        groups[(r["encoder"], r["method"], r["family"], r["band"], r["slice"])].append(r)
    out = []
    for key, items in groups.items():
        sep_m, sep_s = mean_std([i["separable_rate"] for i in items])
        auc_m, auc_s = mean_std([i["roc_auc"] for i in items])
        out.append({
            "encoder": key[0], "method": key[1], "family": key[2], "band": key[3], "slice": key[4],
            "n_folds": len(items),
            "n_pairs": int(sum(i["n_pairs"] for i in items)),
            "n_pairs_raw": int(sum(i["n_pairs_raw"] for i in items)),
            "n_pos": int(sum(i["n_pos"] for i in items)),
            "n_neg": int(sum(i["n_neg"] for i in items)),
            "n_groups_mean": float(np.mean([i["n_groups"] for i in items])),
            "sep_mean": sep_m, "sep_std": sep_s, "auc_mean": auc_m, "auc_std": auc_s,
        })
    return out


def train_gap(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Train-minus-test AUC on the full band, per method and slice."""
    look = defaultdict(list)
    for r in rows:
        if r["band"] != "full":
            continue
        look[(r["encoder"], r["method"], r["slice"], r["fold"], r["split"])].append(r)
    folds = defaultdict(lambda: {"train": [], "test": []})
    for (enc, method, sl, fold, split), items in look.items():
        folds[(enc, method, sl)][split].append(items[0]["roc_auc"])
    out = []
    for key, splits in folds.items():
        tr = splits["train"]
        te = splits["test"]
        if not tr or not te:
            continue
        tr_m, tr_s = mean_std(tr)
        te_m, te_s = mean_std(te)
        out.append({
            "encoder": key[0], "method": key[1], "slice": key[2],
            "train_auc": tr_m, "train_auc_std": tr_s, "oof_auc": te_m, "oof_auc_std": te_s,
            "gap_auc": tr_m - te_m if math.isfinite(tr_m) and math.isfinite(te_m) else math.nan,
        })
    return out


def quantize_winners(pack, saved_folds: Sequence[Mapping[str, Any]], winners: Sequence[str], coll_a, coll_b, pair_ids) -> tuple[list, list]:
    """Continuous vs 1-bit ITQ vs 2/4-bit codes for the winning semantic maps."""
    metric_rows, coll_rows = [], []
    for name in winners:
        kind, spec, width = _parse_winner(name)
        for saved in saved_folds:
            fold = int(saved["fold"])
            te = pack["cv_fold"] == fold
            built = _winner_matrix(pack, saved, kind, spec, width)
            if built is None:
                continue
            z, channel_slices, how = built
            d_eff = int(z.shape[1])
            modes = _quant_modes(z, saved["train_text"], pack["ia"], pack["ib"], channel_slices, how)
            for mode, scores, blo, bhi, bits in modes:
                met = mask_metrics(pack["group_idx"], scores, pack["y"], te)
                c_auc, c_sep = conflict_mean(scores, te, pack["y"], pack["group_idx"], pack["masks"])
                metric_rows.append({
                    "encoder": pack["encoder"], "method": name, "mode": mode, "fold": fold, "d": d_eff,
                    "bits_per_coord": bits, "total_bits": int(d_eff * bits),
                    "auc": met["roc_auc"], "separable_rate": met["separable_rate"],
                    "conflict_auc": c_auc, "conflict_sep": c_sep,
                    "balance_lo": blo, "balance_hi": bhi,
                })
                if coll_a.size:
                    zc = _project_collisions(coll_a, coll_b, pack, saved, kind, spec, width, mode, z)
                    if zc is not None:
                        for pid, dist in zip(pair_ids, zc):
                            coll_rows.append({
                                "encoder": pack["encoder"], "method": name, "mode": mode, "fold": fold,
                                "pair": int(pid), "distance": float(dist),
                            })
    return metric_rows, coll_rows


def _parse_winner(name: str) -> tuple[str, str, int]:
    parts = name.split("/")
    if parts[0] == "pca":
        return "pca", "pca", int(parts[1][1:])
    if parts[0] == "cpca":
        return "cpca", parts[1], int(parts[2][1:])
    if parts[0] == "fisher":
        return "fisher", f"{parts[1]}/{parts[2]}", int(parts[3][1:])
    if parts[0] == "product":
        return "product", parts[1], int(parts[2][1:])
    raise ValueError(name)


def _basis_of(saved, kind, spec, width) -> np.ndarray | None:
    if kind == "pca":
        b = saved.get("pca")
    elif kind == "cpca":
        b = saved.get("cpca", {}).get(spec)
    elif kind == "fisher":
        b = saved.get("fisher", {}).get(spec)
    elif kind == "product":
        pieces = saved.get("product_blocks", {}).get(width) or []
        return np.concatenate(pieces, axis=1) if pieces else None
    else:
        return None
    if b is None or b.size == 0:
        return None
    return b[:, : min(width, b.shape[1])]


def _winner_matrix(pack, saved, kind, spec, width):
    if kind == "product":
        pieces = saved.get("product_blocks", {}).get(width) or []
        if not pieces:
            return None
        slices, start = [], 0
        for b in pieces:
            slices.append((start, start + b.shape[1]))
            start += b.shape[1]
        basis = np.concatenate(pieces, axis=1)
        return pack["X"] @ basis, slices, spec
    b = _basis_of(saved, kind, spec, width)
    if b is None:
        return None
    return pack["X"] @ b, [(0, b.shape[1])], "l2"


def _quant_modes(z, train_text, ia, ib, slices, how):
    out = []
    # Continuous L2 / aggregated channel L2 is already the published score; quantization is the comparison.
    rot = fit_itq_rotation(z[train_text], seed=0)
    bits = sign_bits(z, rot)
    on = bits[train_text].mean(axis=0)
    out.append(("1bit", -_channel_code_distance(bits.astype(np.float64), ia, ib, slices, how, binary=True), float(on.min()), float(on.max()), 1))
    for bits_w, scheme in ((2, "uniform"), (4, "uniform"), (2, "quantile"), (4, "quantile")):
        if scheme == "uniform":
            lo, hi = z[train_text].min(axis=0), z[train_text].max(axis=0)
            codes = uniform_codes(z, lo, hi, bits_w)
        else:
            codes = quantile_codes(z, quantile_edges(z[train_text], bits_w))
        share = max_bin_share(codes[train_text], bits_w)
        dist = _channel_code_distance(codes.astype(np.float64), ia, ib, slices, how, binary=False)
        out.append((f"{bits_w}bit_{scheme}", -dist, share, share, bits_w))
    return out


def _channel_code_distance(codes, ia, ib, slices, how, binary: bool) -> np.ndarray:
    cols = []
    for a, b in slices:
        block = codes[:, a:b]
        if binary:
            cols.append((block[ia] != block[ib]).sum(axis=1).astype(np.float64))
        else:
            cols.append(np.linalg.norm(block[ia] - block[ib], axis=1))
    mat = np.column_stack(cols)
    if how == "l2" and len(slices) == 1:
        return mat[:, 0]
    return aggregate_channels(mat, how if how in ("l2", "linf", "lse") else "l2")


def _project_collisions(coll_a, coll_b, pack, saved, kind, spec, width, mode, z_pilot):
    built = _winner_matrix(pack, saved, kind, spec, width)
    if built is None:
        return None
    _z, slices, how = built
    basis = _basis_of(saved, kind, spec, width)
    if basis is None:
        return None
    za, zb = coll_a @ basis, coll_b @ basis
    if mode == "1bit":
        rot = fit_itq_rotation(z_pilot[saved["train_text"]], seed=0)
        ba, bb = sign_bits(za, rot), sign_bits(zb, rot)
        return _channel_code_distance_pair(ba.astype(np.float64), bb.astype(np.float64), slices, how, True)
    bits_w = int(mode[0])
    scheme = mode.split("_", 1)[1]
    if scheme == "uniform":
        lo, hi = z_pilot[saved["train_text"]].min(0), z_pilot[saved["train_text"]].max(0)
        ca, cb = uniform_codes(za, lo, hi, bits_w), uniform_codes(zb, lo, hi, bits_w)
    else:
        edges = quantile_edges(z_pilot[saved["train_text"]], bits_w)
        ca, cb = quantile_codes(za, edges), quantile_codes(zb, edges)
    return _channel_code_distance_pair(ca.astype(np.float64), cb.astype(np.float64), slices, how, False)


def _channel_code_distance_pair(ca, cb, slices, how, binary: bool) -> np.ndarray:
    cols = []
    for a, b in slices:
        if binary:
            cols.append((ca[:, a:b] != cb[:, a:b]).sum(axis=1).astype(np.float64))
        else:
            cols.append(np.linalg.norm(ca[:, a:b] - cb[:, a:b], axis=1))
    mat = np.column_stack(cols)
    if how == "l2" and len(slices) == 1:
        return mat[:, 0]
    return aggregate_channels(mat, how if how in ("l2", "linf", "lse") else "l2")


def pick_winners(summary: Sequence[Mapping[str, Any]], encoder: str, k: int = 2) -> list[str]:
    scores: dict[str, list[float]] = defaultdict(list)
    families: dict[str, str] = {}
    for r in summary:
        if r["encoder"] != encoder or r["band"] != "full" or r["family"] not in QUANT_FAMILIES:
            continue
        if r["slice"] in CONFLICT_TYPES:
            scores[r["method"]].append(r["auc_mean"])
            families[r["method"]] = r["family"]
    ranked = sorted(scores, key=lambda m: (-float(np.nanmean(scores[m])), m))
    return ranked[:k]


def load_itq() -> tuple[np.ndarray, np.ndarray]:
    with np.load(PRODUCTION_ITQ) as blob:
        mean = blob["c"] if "c" in blob.files else blob["mean"]
        return np.asarray(mean, dtype=np.float32), np.asarray(blob["W"], dtype=np.float32)


def production_pair_stats(a: np.ndarray, b: np.ndarray, mean: np.ndarray, w: np.ndarray) -> dict[str, float]:
    pa = (np.asarray(a, dtype=np.float32) - mean) @ w
    pb = (np.asarray(b, dtype=np.float32) - mean) @ w
    return {
        "hamming": float(np.sum((pa > 0) != (pb > 0))),
        "median_margin_a": float(np.median(np.abs(pa))),
        "median_margin_b": float(np.median(np.abs(pb))),
        "min_margin_a": float(np.min(np.abs(pa))),
        "min_margin_b": float(np.min(np.abs(pb))),
    }


def collision_vectors(pairs, data_dir: Path, prompted: bool) -> dict[str, np.ndarray]:
    texts = [p[f"text_{side}"] for p in pairs for side in ("a", "b")]
    if not prompted:
        got = stored_collision_vectors(pairs, data_dir)
        if got is None:
            raise FileNotFoundError(f"Raw collision vectors are not in {data_dir / 'embeddings.npy'}.")
        return got
    for cache in (STEP2_HARRIER_CACHE_DIR, data_dir / "harrier_cache"):
        got = load_harrier_cached_vectors(texts, cache, CONTRADICTION_SENSITIVE_PROMPT)
        if got is not None:
            return got
    raise FileNotFoundError("Prompted collision vectors are not in the Stage-1 or pilot Harrier cache.")


def render_report(summary, gaps, hyper_mean, spectrum_mean, angle_mean, coll_summary, quant_mean, masking, config) -> str:
    def cell(enc, method, band, sl, key="auc_mean"):
        for r in summary:
            if r["encoder"] == enc and r["method"] == method and r["band"] == band and r["slice"] == sl:
                return r
        return None

    lines = [
        "# Semantic geometry on frozen Harrier",
        "",
        "Linear probes only: no SGD, no LoRA, no re-encode of the 100k distractor pool. "
        "Every moment is the uncentered `S = (1/n) Σ ΔΔᵀ`, fit on v1 train folds with "
        "`fit_excluded` papers removed. Inner choice of `α` and `γ` is a 3-way split of "
        "that train side, grouped by paper DOI. The `cos>0.99` and `cos>0.97` slices are "
        "the raw-Harrier pairs, so raw and prompted are scored on the same rows.",
        "",
        f"Pilot groups with both a surface and a context consensus rewrite: **{config['n_style_groups']}**. "
        f"Raw pairs with cosine > 0.99: **{config['n_cos99']}** "
        f"({config['n_cos99_pos']} consensus / {config['n_cos99_neg']} conflict). "
        f"Raw pairs with cosine > 0.97: **{config['n_cos97']}**.",
        "",
        "## Verdict",
        "",
        "A slice is **recoverable** when the best linear method's out-of-fold ROC-AUC is at least "
        "0.65 and at least 0.05 above that encoder's 1024-d cosine. It is **flat** when the best "
        "AUC stays under 0.58. Anything between is **partial**. Quantized AUC is the 1-bit ITQ "
        "score of the winning semantic map when that map was one of the two quantized projections; "
        "otherwise the cell is blank.",
        "",
    ]
    lines += _verdict_table(summary, quant_mean)
    lines += ["", "## Experiment A — coordinates and preferred directions", ""]
    lines += _native_blurb(summary, spectrum_mean)
    lines += ["", "## Experiment B — `ctx − min` erasure", ""]
    lines += _style_blurb(summary, spectrum_mean, angle_mean)
    lines += ["", "## Experiment C — semantic projections", ""]
    lines += _semantic_blurb(summary, hyper_mean, gaps, quant_mean)
    lines += ["", "## Exact collisions", "", "Trivial pairs are 6, 8 and 9. `X/6` counts numeric/entity pairs (1–5, 7) whose distance exceeds every trivial pair. The margin is `min(non-trivial) − distance(pair 6)`; positive means Pair 6 is still the closer pair.", ""]
    lines += _collision_blurb(coll_summary)
    lines += ["", "## Quantization masking", ""]
    lines.append(masking or "_No masking rows._")
    lines += ["", "## Train versus out-of-fold", "", "Gaps below are train AUC minus out-of-fold AUC on the slice `all`. Large positive gaps are in-sample shrinkage, not a test result.", ""]
    lines += _gap_blurb(gaps)
    lines += ["", "Caches: raw `" + config["raw_cache"] + "`, prompted `" + config["prompted_cache"] + "`. Collision raw vectors are the stored `embeddings.npy` rows; prompted collision vectors are the Stage-1 cache.", ""]
    return "\n".join(lines) + "\n"


def _fmt(x, digits=3):
    if x is None or not isinstance(x, (int, float)) or not math.isfinite(float(x)):
        return "-"
    return f"{float(x):.{digits}f}"


def _verdict_table(summary, quant_mean) -> list[str]:
    slices = list(CONFLICT_TYPES) + ["context_vs_min", "matched_min", "matched_ctx"]
    bands = [("full", sl, sl) for sl in slices] + [("cos>0.99", "all", "cos>0.99"), ("cos>0.97", "all", "cos>0.97")]
    header = "| encoder | slice | cosine AUC | best linear | best AUC | gain | 1-bit AUC | call |"
    sep = "|---|---|---:|---|---:|---:|---:|---|"
    rows = [header, sep]
    qlook = {}
    for r in quant_mean:
        if r["mode"] == "1bit":
            qlook[(r["encoder"], r["method"])] = r["auc"]
    for enc in ("raw", "prompted"):
        for band, sl, label in bands:
            base = _find(summary, enc, "cosine/1024", band, sl)
            best_name, best = _best_linear(summary, enc, band, sl)
            if base is None and best is None:
                continue
            b_auc = base["auc_mean"] if base else math.nan
            g = best["auc_mean"] - b_auc if best else math.nan
            call = _call(best["auc_mean"] if best else math.nan, g)
            q = qlook.get((enc, best_name), math.nan) if best_name else math.nan
            rows.append(
                f"| {enc} | {label} | {_fmt(b_auc)} | `{best_name or '-'}` | {_fmt(best['auc_mean'] if best else math.nan)} | {_fmt(g)} | {_fmt(q)} | {call} |"
            )
    return rows


def _find(summary, enc, method, band, sl):
    for r in summary:
        if r["encoder"] == enc and r["method"] == method and r["band"] == band and r["slice"] == sl:
            return r
    return None


def _best_linear(summary, enc, band, sl):
    best, name = None, None
    for r in summary:
        if r["encoder"] != enc or r["band"] != band or r["slice"] != sl or r["family"] == "cosine":
            continue
        if best is None or (math.isfinite(r["auc_mean"]) and r["auc_mean"] > best["auc_mean"]):
            best, name = r, r["method"]
    return name, best


def _call(auc, gain) -> str:
    if not math.isfinite(auc):
        return "n/a"
    if auc >= 0.65 and math.isfinite(gain) and gain >= 0.05:
        return "recoverable"
    if auc < 0.58:
        return "flat"
    return "partial"


def _native_blurb(summary, spectrum_mean) -> list[str]:
    lines = ["Out-of-fold AUC of the train-selected native coordinates and of the generalized-eigen direction, versus 1024-d cosine, on each conflict type.", ""]
    lines.append("| encoder | conflict | cosine | native k=16 | geneig | energy r=4 | SVD energy in 4 |")
    lines.append("|---|---|---:|---:|---:|---:|---:|")
    for enc in ("raw", "prompted"):
        for ct in CONFLICT_TYPES:
            def auc(method, _enc=enc, _ct=ct):
                r = _find(summary, _enc, method, "full", _ct)
                return _fmt(r["auc_mean"] if r else math.nan)
            lines.append(f"| {enc} | {ct} | {auc('cosine/1024')} | {auc(f'native/{ct}/k16')} | {auc(f'geneig/{ct}')} | {auc(f'energy/{ct}/r4')} | {auc(f'svd_energy/{ct}/r4')} |")
    lines.append("")
    lines.append("Within-type SVD explained energy (train folds, mean):")
    lines.append("")
    lines.append("| encoder | conflict | rank 1 | rank 4 | rank 16 | participation | mean abs cos |")
    lines.append("|---|---|---:|---:|---:|---:|---:|")
    for r in spectrum_mean:
        if r["conflict"] == "style_ctx_minus_min" or r["k"] != 1:
            continue
        def expl(k, _r=r):
            hit = [x for x in spectrum_mean if x["encoder"] == _r["encoder"] and x["conflict"] == _r["conflict"] and x["k"] == k]
            return _fmt(hit[0]["explained"] if hit else math.nan)
        lines.append(f"| {r['encoder']} | {r['conflict']} | {expl(1)} | {expl(4)} | {expl(16)} | {_fmt(r['participation_ratio'], 1)} | {_fmt(r['mean_abs_cos'])} |")
    return lines


def _style_blurb(summary, spectrum_mean, angle_mean) -> list[str]:
    lines = ["`erase_*` removes the leading `ctx − min` singular vectors. `concept_*` removes iterated balanced LDA directions fit on train embeddings only.", ""]
    lines.append("| encoder | method | context vs min | matched min | matched ctx | Number | Certainty |")
    lines.append("|---|---|---:|---:|---:|---:|---:|")
    methods = ["cosine/1024", "erase_l2/k4", "erase_cos/k4", "erase_l2/k16", "erase_cos/k16", "concept_l2/m2", "concept_cos/m2"]
    for enc in ("raw", "prompted"):
        for method in methods:
            def auc(sl, _e=enc, _m=method):
                r = _find(summary, _e, _m, "full", sl)
                return _fmt(r["auc_mean"] if r else math.nan)
            if _find(summary, enc, method, "full", "all") is None and method != "cosine/1024":
                continue
            lines.append(f"| {enc} | `{method}` | {auc('context_vs_min')} | {auc('matched_min')} | {auc('matched_ctx')} | {auc('Number')} | {auc('Certainty')} |")
    lines.append("")
    lines.append("Smallest principal angle (degrees) between the top-4 style subspace and each conflict type's top-4 SVD subspace:")
    lines.append("")
    for enc in ("raw", "prompted"):
        bits = []
        for ct in CONFLICT_TYPES:
            hit = [r for r in angle_mean if r["encoder"] == enc and r["conflict"] == ct and r["k"] == 4 and r["r"] == 4]
            bits.append(f"{ct} {_fmt(hit[0]['min_angle_deg'], 1) if hit else '-'}")
        lines.append(f"- {enc}: " + "; ".join(bits))
    style_bits = [r for r in spectrum_mean if r["conflict"] == "style_ctx_minus_min" and r["k"] in (1, 4, 16)]
    if style_bits:
        lines.append("")
        lines.append("Style-subspace explained energy:")
        for r in style_bits:
            lines.append(f"- {r['encoder']} top {r['k']}: {_fmt(r['explained'])} (participation {_fmt(r['participation_ratio'], 1)})")
    return lines


def _semantic_blurb(summary, hyper_mean, gaps, quant_mean) -> list[str]:
    lines = ["Matched-dimension AUC on all pairs. cPCA `α` and Fisher `γ` are the inner-CV choices; the grid file has every `(d, α)` and `(d, γ)`.", ""]
    lines.append("| encoder | method | d=32 AUC | d=256 AUC | context vs min |")
    lines.append("|---|---|---:|---:|---:|")
    stems = [
        ("pca/d{d}", "pca"),
        ("cpca/pooled/d{d}", "cpca pooled"),
        ("cpca/balanced/d{d}", "cpca balanced"),
        ("fisher/balanced/cons/d{d}", "fisher balanced"),
        ("fisher/balanced/cons_style/d{d}", "fisher + style"),
        ("product/linf/r4", "product L∞ r=4"),
        ("product/l2/r4", "product L2 r=4"),
    ]
    for enc in ("raw", "prompted"):
        for stem, label in stems:
            if "{d}" in stem:
                a32 = _find(summary, enc, stem.format(d=32), "full", "all")
                a256 = _find(summary, enc, stem.format(d=256), "full", "all")
                ctx = _find(summary, enc, stem.format(d=32), "full", "context_vs_min")
            else:
                a32 = _find(summary, enc, stem, "full", "all")
                a256 = a32
                ctx = _find(summary, enc, stem, "full", "context_vs_min")
            lines.append(f"| {enc} | {label} | {_fmt(a32['auc_mean'] if a32 else math.nan)} | {_fmt(a256['auc_mean'] if a256 else math.nan)} | {_fmt(ctx['auc_mean'] if ctx else math.nan)} |")
    if quant_mean:
        lines += ["", "Quantized winners (mean over folds):", "", "| encoder | method | mode | AUC | conflict AUC | separability | balance hi |", "|---|---|---|---:|---:|---:|---:|"]
        for r in quant_mean:
            lines.append(f"| {r['encoder']} | `{r['method']}` | {r['mode']} | {_fmt(r['auc'])} | {_fmt(r['conflict_auc'])} | {_fmt(r['separable_rate'])} | {_fmt(r['balance_hi'])} |")
    return lines


def _collision_blurb(coll_summary) -> list[str]:
    if not coll_summary:
        return ["_No collision rows._"]
    lines = ["| encoder | method | X/6 | pair-6 margin | pair 1 | pair 4 | pair 5 | pair 6 |", "|---|---|---:|---:|---:|---:|---:|---:|"]

    def _show(method: str) -> bool:
        if method in ("cosine/1024", "pca/d32", "pca/d256"):
            return True
        if method.startswith("geneig/") or method.startswith("product/"):
            return True
        if method.startswith("energy/") and method.endswith("/r4"):
            return True
        if method.startswith(("cpca/", "fisher/")) and method.endswith(("/d32", "/d256")):
            return True
        return False

    for r in coll_summary:
        if r.get("mode") not in (None, "", "continuous") or not _show(r["method"]):
            continue
        lines.append(
            f"| {r['encoder']} | `{r['method']}` | {r['x_of_6']}/6 | {_fmt(r['pair6_margin'])} | {_fmt(r.get('d1'))} | {_fmt(r.get('d4'))} | {_fmt(r.get('d5'))} | {_fmt(r.get('d6'))} |"
        )
    quant = [r for r in coll_summary if r.get("mode") not in (None, "", "continuous")]
    if quant:
        lines += ["", "Quantized collision distances use the same X/6 rule (larger = more separated).", ""]
        lines.append("| encoder | method | mode | X/6 | pair-6 margin |")
        lines.append("|---|---|---|---:|---:|")
        for r in quant:
            lines.append(f"| {r['encoder']} | `{r['method']}` | {r['mode']} | {r['x_of_6']}/6 | {_fmt(r['pair6_margin'])} |")
    return lines


def _gap_blurb(gaps) -> list[str]:
    lines = ["| encoder | method | train AUC | OOF AUC | gap |", "|---|---|---:|---:|---:|"]
    shown = 0
    for r in sorted(gaps, key=lambda x: (x["encoder"], -abs(x["gap_auc"]) if math.isfinite(x["gap_auc"]) else 0)):
        if r["slice"] != "all":
            continue
        if r["method"].startswith("native/") or r["method"].startswith("svd_energy") or r["method"].startswith("energy/"):
            continue
        if shown > 24:
            break
        lines.append(f"| {r['encoder']} | `{r['method']}` | {_fmt(r['train_auc'])} | {_fmt(r['oof_auc'])} | {_fmt(r['gap_auc'])} |")
        shown += 1
    return lines


def _mean_rows(rows: Sequence[Mapping[str, Any]], keys: Sequence[str], fields: Sequence[str]) -> list[dict[str, Any]]:
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in keys)].append(r)
    out = []
    for key, items in groups.items():
        rec = {k: v for k, v in zip(keys, key)}
        rec["n_folds"] = len(items)
        for f in fields:
            m, s = mean_std([i[f] for i in items])
            rec[f] = m
            rec[f"{f}_std"] = s
        out.append(rec)
    return out


def summarize_collisions(per_fold: Sequence[Mapping[str, Any]], pair_ids: Sequence[int]) -> list[dict[str, Any]]:
    groups = defaultdict(list)
    for r in per_fold:
        groups[(r["encoder"], r["method"], r.get("mode", "continuous"), int(r["pair"]))].append(float(r["distance"]))
    by_method = defaultdict(dict)
    for (enc, method, mode, pid), vals in groups.items():
        by_method[(enc, method, mode)][pid] = float(np.mean(vals))
    out = []
    for (enc, method, mode), dist in by_method.items():
        if any(p not in dist for p in TRIVIAL_PAIRS + NONTRIVIAL_PAIRS):
            continue
        stats = collision_separation(dist)
        out.append({
            "encoder": enc, "method": method, "mode": mode, **stats,
            **{f"d{p}": dist[p] for p in pair_ids},
        })
    return out


def _finite(values) -> list[float]:
    out = []
    for v in values:
        if v in ("", None):
            continue
        try:
            x = float(v)
        except (TypeError, ValueError):
            continue
        if math.isfinite(x):
            out.append(x)
    return out


def masking_section(rows: Sequence[Mapping[str, Any]]) -> str:
    if not rows:
        return "_Production PCA-ITQ margins were not computed._"
    lines = [
        "Continuous `|uᵀΔ|` is the out-of-fold generalized-eigen direction of that pair's conflict type "
        "(for an exact collision, the largest of the seven type directions). "
        "Hamming and margins use the production 256-bit PCA-ITQ on raw Harrier only "
        "(`bit = ((x − c) @ W) > 0` in float32). Prompted vectors are not passed through that fit.",
        "",
        "| set | encoder | n | median abs proj | median Hamming | median of median margins |",
        "|---|---|---:|---:|---:|---:|",
    ]
    groups = defaultdict(list)
    for r in rows:
        groups[(r["set"], r["encoder"])].append(r)
    for key, items in groups.items():
        proj = _finite(i.get("abs_geneig") for i in items)
        ham = _finite(i.get("hamming") for i in items)
        margin = _finite(i.get("median_margin_a") for i in items)
        lines.append(
            f"| {key[0]} | {key[1]} | {len(items)} | {_fmt(float(np.median(proj)) if proj else math.nan)} | "
            f"{_fmt(float(np.median(ham)) if ham else math.nan, 1)} | {_fmt(float(np.median(margin)) if margin else math.nan, 4)} |"
        )
    return "\n".join(lines)


def maybe_retrieval(pack, saved_folds, winner: str | None, groups, data_dir: Path) -> list[dict[str, Any]]:
    if not winner or pack["encoder"] != "raw":
        return []
    from ..closeout.eval_closeout import build_pool
    from ..fof.eval_fof_benchmark import recall_rows, true_source_ranks

    kind, spec, width = _parse_winner(winner)
    # Use the fold-0 map as a diagnostic fit that still excludes fold-0 and, for collisions, fit_excluded.
    saved = saved_folds[0]
    built = _winner_matrix(pack, saved, kind, spec, width)
    if built is None:
        return []
    basis_z, _slices, _how = built
    # Recover basis by least squares against the pilot matrix: Z = X @ B, B = pinv(X) @ Z is expensive.
    # The winner matrix was Z = X @ B with B stored. Rebuild B from the saved factors.
    basis = _basis_of(saved, kind, spec, width)
    if basis is None:
        return []
    pool, queries, _raw = build_pool(groups, data_dir, corpus_size=100_000, seed=42)
    q_sets = [q[0] for q in queries]
    # Pilot sources occupy the prefix of the pool, in `dict.fromkeys(source)` order — rebuild to match build_pool.
    sources = list(dict.fromkeys(g.source_text for g in groups))
    n_src = len(sources)
    src_z = np.stack([pack["X"][pack["index"][t]] for t in sources]) @ basis
    dist_z = pool[n_src:] @ basis
    z = np.concatenate([src_z, dist_z]).astype(np.float32, copy=False)
    q = np.stack([pack["X"][pack["index"][q[1]]] @ basis for q in queries]).astype(np.float32, copy=False)
    true_idx = np.array([q[2] for q in queries], dtype=np.int64)
    ranks = true_source_ranks(q, z, true_idx, device="cpu")
    return recall_rows(f"projected:{winner}", q_sets, ranks, len(pool))


def run(ns: argparse.Namespace) -> dict[str, Any]:
    data_dir = Path(ns.data_dir) if ns.data_dir else _default_local_dir()
    out_dir = Path(ns.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    groups = load_claim_groups(data_dir / "pilot_stage", dataset_format="pilot_csv", max_groups=ns.max_groups or None)
    table = build_pair_table(groups, load_splits(ns.splits_dir))
    folds = list(ns.folds) if ns.folds else [0, 1, 2, 3, 4]
    raw_vecs = load_harrier_cached_vectors(table.texts(), data_dir / "harrier_cache", None)
    if raw_vecs is None:
        raise FileNotFoundError(f"Raw Harrier cache missing under {data_dir / 'harrier_cache'}.")
    raw_cos = pair_cosine(table, raw_vecs)
    highcos = {"cos>0.99": raw_cos > 0.99, "cos>0.97": raw_cos > 0.97}
    sample_idx = _highcos_sample(table.y, table.kind, raw_cos)
    pairs = load_collision_pairs(ns.collisions)
    pair_ids = [int(p["pair"]) for p in pairs]
    itq_mean, itq_w = load_itq()
    all_rows, hyper, spectrum, angles, native_sel = [], [], [], [], []
    coll_fold_rows, quant_rows, quant_coll, mask_rows, chosen_rows = [], [], [], [], []
    scan_acc: dict[tuple, list] = {}
    retrieval = []
    config = {
        "n_groups": len(groups), "n_pairs": len(table), "folds": folds,
        "n_cos99": int((raw_cos > 0.99).sum()), "n_cos99_pos": int(((raw_cos > 0.99) & (table.y == 1)).sum()),
        "n_cos99_neg": int(((raw_cos > 0.99) & (table.y == 0)).sum()),
        "n_cos97": int((raw_cos > 0.97).sum()),
        "raw_cache": str(data_dir / "harrier_cache" / "microsoft__harrier-oss-v1-0.6b__e3b0c44298fc.npz"),
        "prompted_cache": str(data_dir / "harrier_cache" / "microsoft__harrier-oss-v1-0.6b__ba57b1f68ed4.npz"),
        "collision_raw": str(data_dir / "embeddings.npy"),
        "collision_prompted": str(STEP2_HARRIER_CACHE_DIR),
        "geneig_gamma": GENEIG_GAMMA, "selection_rank": SELECTION_RANK,
    }
    prompted_cos = None
    for encoder in ns.encoders:
        if encoder == "raw":
            vecs = raw_vecs
        else:
            vecs = load_harrier_cached_vectors(table.texts(), data_dir / "harrier_cache", CONTRADICTION_SENSITIVE_PROMPT)
            if vecs is None:
                raise FileNotFoundError("Prompted Harrier cache does not cover the pilot texts.")
            prompted_cos = pair_cosine(table, vecs)
        pack = build_pack(table, vecs, groups, encoder)
        pack["highcos"] = highcos
        config["n_style_groups"] = pack["n_style_groups"]
        cvecs = collision_vectors(pairs, data_dir, prompted=encoder != "raw")
        coll_a = np.stack([cvecs[p["text_a"]] for p in pairs]).astype(np.float64)
        coll_b = np.stack([cvecs[p["text_b"]] for p in pairs]).astype(np.float64)
        saved_folds = []
        for fold in folds:
            result = run_fold(pack, fold, coll_a, coll_b, sample_idx)
            all_rows.extend(result["rows"])
            hyper.extend(result["hyper"])
            spectrum.extend(result["spectrum"])
            angles.extend(result["angles"])
            native_sel.extend(result["native_sel"])
            saved_folds.append(result["saved"])
            for name, dist in result["coll"].items():
                for pid, d in zip(pair_ids, dist):
                    coll_fold_rows.append({"encoder": encoder, "method": name, "mode": "continuous", "fold": fold, "pair": pid, "distance": float(d)})
            for row in result["sample"]:
                row = dict(row)
                i = row["row"]
                if encoder == "raw":
                    stats = production_pair_stats(pack["X"][pack["ia"][i]], pack["X"][pack["ib"][i]], itq_mean, itq_w)
                    row.update(stats)
                row["set"] = "highcos_conflict"
                row["cosine_raw"] = float(raw_cos[i])
                mask_rows.append(row)
            for key, arrays in result["scan"].items():
                scan_acc.setdefault((encoder,) + key, []).append(arrays)
            chosen_rows.append({"encoder": encoder, "fold": fold, **result["chosen"]})
        summary_now = aggregate(all_rows)
        winners = pick_winners(summary_now, encoder)
        LOG.info("%s winners for quantization: %s", encoder, winners)
        q_metrics, q_coll = quantize_winners(pack, saved_folds, winners, coll_a, coll_b, pair_ids)
        quant_rows.extend(q_metrics)
        for row in q_coll:
            quant_coll.append(row)
        if encoder == "raw":
            for i, p in enumerate(pairs):
                stats = production_pair_stats(coll_a[i], coll_b[i], itq_mean, itq_w)
                mask_rows.append({"set": "exact_collision", "encoder": "raw", "pair": int(p["pair"]), "tag": p["tag"], "change": p["change"], "abs_geneig": "", **stats})
            # Fill collision geneig from the continuous collision distances of geneig/{type} is not one type.
            # The sample rows already carry OOF projections. Collision continuous |u| is recorded as geneig distances.
        if ns.check_retrieval and winners:
            retrieval.extend(maybe_retrieval(pack, saved_folds, winners[0], groups, data_dir))
        del pack
    if prompted_cos is not None:
        config["n_prompted_cos99"] = int((prompted_cos > 0.99).sum())
    # Attach mean geneig distance onto exact-collision masking rows.
    geneig_by_pair = defaultdict(list)
    for r in coll_fold_rows:
        if r["method"].startswith("geneig/"):
            geneig_by_pair[(r["encoder"], r["pair"])].append(r["distance"])
    for row in mask_rows:
        if row.get("set") == "exact_collision" and row.get("abs_geneig") in ("", None):
            vals = []
            for ct in CONFLICT_TYPES:
                vals.extend(geneig_by_pair.get(("raw", row["pair"]), []))
            # Prefer the max over type-specific distances averaged across folds: recompute below.
            row["abs_geneig"] = ""
    for row in mask_rows:
        if row.get("set") != "exact_collision":
            continue
        per_type = []
        for ct in CONFLICT_TYPES:
            vals = [r["distance"] for r in coll_fold_rows if r["encoder"] == "raw" and r["method"] == f"geneig/{ct}" and r["pair"] == row["pair"]]
            if vals:
                per_type.append(float(np.mean(vals)))
        row["abs_geneig"] = float(max(per_type)) if per_type else math.nan
        row["abs_geneig_best_type"] = per_type and CONFLICT_TYPES[int(np.argmax(per_type))]
    summary = aggregate(all_rows)
    gaps = train_gap(all_rows)
    hyper_mean = _mean_rows(hyper, ("encoder", "family", "variant", "alpha", "gamma", "d", "split"), ("auc", "separable_rate", "conflict_auc", "conflict_sep"))
    spectrum_mean = _mean_rows(spectrum, ("encoder", "conflict", "k"), ("explained", "participation_ratio", "mean_abs_cos"))
    angle_mean = _mean_rows(angles, ("encoder", "conflict", "k", "r"), ("min_angle_deg", "median_angle_deg"))
    quant_mean = _mean_rows(quant_rows, ("encoder", "method", "mode", "d", "bits_per_coord", "total_bits"), ("auc", "separable_rate", "conflict_auc", "conflict_sep", "balance_lo", "balance_hi"))
    coll_summary = summarize_collisions(coll_fold_rows + quant_coll, pair_ids)
    native_rows = _scan_table(scan_acc)
    report = render_report(summary, gaps, hyper_mean, spectrum_mean, angle_mean, coll_summary, quant_mean, masking_section(mask_rows), config)
    paths = {
        "summary": write_csv(out_dir / "summary_metrics.csv", summary),
        "folds": write_csv(out_dir / "fold_metrics.csv", all_rows),
        "hyper": write_csv(out_dir / "hyper_grid.csv", hyper_mean),
        "spectrum": write_csv(out_dir / "rank_spectrum.csv", spectrum_mean),
        "angles": write_csv(out_dir / "principal_angles.csv", angle_mean),
        "native": write_csv(out_dir / "native_scan.csv", native_rows),
        "native_selected": write_csv(out_dir / "native_selected.csv", native_sel),
        "gaps": write_csv(out_dir / "train_oof_gap.csv", gaps),
        "chosen": write_csv(out_dir / "selected_hypers.csv", chosen_rows),
        "quant": write_csv(out_dir / "quantization.csv", quant_mean),
        "collisions": write_csv(out_dir / "collisions.csv", coll_summary),
        "masking": write_csv(out_dir / "itq_masking.csv", mask_rows),
        "retrieval": write_csv(out_dir / "retrieval_check.csv", retrieval) if retrieval else None,
    }
    report_path = out_dir / "SEMANTIC_GEOMETRY_REPORT.md"
    report_path.write_text(report)
    full = list(ns.encoders) == ["raw", "prompted"] and folds == [0, 1, 2, 3, 4] and not ns.max_groups
    if full and not ns.no_docs_copy:
        DOCS_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(report_path, DOCS_DIR / "SEMANTIC_GEOMETRY_REPORT.md")
    (out_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    plot = Path(__file__).with_name("plot_semantic.py")
    plotted = subprocess.run(["python3", str(plot), "--input-dir", str(out_dir)], check=False)
    if plotted.returncode != 0:
        LOG.warning("Plot script exited %s", plotted.returncode)
    LOG.info("Wrote %s", report_path)
    return {"report": report_path, "paths": paths, "config": config}


def _highcos_sample(y, kind, raw_cos, per_type: int = 8) -> np.ndarray:
    rng = np.random.RandomState(0)
    picked = []
    for ct in CONFLICT_TYPES:
        idx = np.flatnonzero((np.asarray(y) == 0) & (np.asarray(kind) == ct) & (raw_cos > 0.99))
        rng.shuffle(idx)
        picked.extend(idx[:per_type].tolist())
    return np.array(picked, dtype=np.int64)


def _nanmean_rows(stack: np.ndarray) -> np.ndarray:
    """Column means that stay quiet when a coordinate is NaN in every fold."""
    mask = np.isfinite(stack)
    count = mask.sum(axis=0)
    total = np.where(mask, stack, 0.0).sum(axis=0)
    out = np.full(stack.shape[1], np.nan)
    np.divide(total, count, out=out, where=count > 0)
    return out


def _scan_table(scan_acc) -> list[dict[str, Any]]:
    rows = []
    for (enc, ct, ref), folds in scan_acc.items():
        auc = _nanmean_rows(np.stack([f[0] for f in folds]))
        d = _nanmean_rows(np.stack([f[1] for f in folds]))
        snr = _nanmean_rows(np.stack([f[2] for f in folds]))
        for j in range(auc.size):
            rows.append({"encoder": enc, "conflict": ct, "reference": ref, "dim": j, "auc": float(auc[j]), "cohens_d": float(d[j]), "snr": float(snr[j])})
    return rows


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", default=None)
    p.add_argument("--splits-dir", default=None)
    p.add_argument("--out-dir", default=str(SEMANTIC_RESULTS_DIR))
    p.add_argument("--encoders", nargs="+", default=["raw", "prompted"], choices=["raw", "prompted"])
    p.add_argument("--folds", type=int, nargs="*", default=None)
    p.add_argument("--max-groups", type=int, default=0)
    p.add_argument("--collisions", default=str(FIXTURES_DIR / "collision_pairs.json"))
    p.add_argument("--check-retrieval", action="store_true")
    p.add_argument("--no-docs-copy", action="store_true")
    ns = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run(ns)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
