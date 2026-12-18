"""Order-invariant linear algebra for frozen 1024-d Harrier geometry.

Second moments are uncentered, ``S = (1/n) Σ ΔΔᵀ`` with ``Δ = φ(b) - φ(a)``.
A sign flip of every pair leaves ``S`` unchanged. Every test-time score built
here is symmetric: ``f(a, b) = f(b, a)``.
"""

from __future__ import annotations

import math
import os
from typing import Sequence

os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "4")

import numpy as np

EPS = 1e-12
RANK_GRID: tuple[int, ...] = (1, 2, 4, 8, 16, 32)
STYLE_RANK_GRID: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64)
NATIVE_KS: tuple[int, ...] = (1, 4, 16, 64)
DIMS: tuple[int, ...] = (8, 16, 32, 64, 128, 256)
ALPHAS: tuple[float, ...] = (0.1, 0.5, 1.0, 2.0, 5.0, 10.0)
GAMMAS: tuple[float, ...] = (1e-3, 1e-2, 1e-1, 1.0, 10.0)
PRODUCT_RS: tuple[int, ...] = (1, 2, 4, 8)
CONCEPT_DIMS: tuple[int, ...] = (1, 2, 3, 4)


def train_row_mask(cv_fold: np.ndarray, fit_ok: np.ndarray, held_out_fold: int) -> np.ndarray:
    """Rows a fold may fit on: not the held-out fold, and never ``fit_excluded``."""
    return (np.asarray(cv_fold) != int(held_out_fold)) & np.asarray(fit_ok, dtype=bool)


def second_moment(deltas: np.ndarray) -> np.ndarray:
    """Uncentered ``(1/n) ΔᵀΔ``. Empty input returns a zero matrix of the right width."""
    d = np.asarray(deltas, dtype=np.float64)
    if d.ndim == 1:
        d = d[None, :]
    n, p = d.shape
    if n == 0:
        return np.zeros((p, p), dtype=np.float64)
    return (d.T @ d) / float(n)


def equal_energy_mean(moments: Sequence[np.ndarray]) -> np.ndarray:
    """Average of PSD blocks after scaling each to the mean trace.

    A block with a hundred times more energy (or a conflict type with many more
    pairs and larger deltas) then contributes the same total energy as the others.
    """
    blocks = [np.asarray(s, dtype=np.float64) for s in moments if s is not None]
    if not blocks:
        raise ValueError("equal_energy_mean requires at least one matrix.")
    traces = [float(np.trace(s)) for s in blocks]
    positive = [t for t in traces if t > 0.0]
    target = float(np.mean(positive)) if positive else 1.0
    scaled = []
    for s, tr in zip(blocks, traces):
        scaled.append(s * (target / tr) if tr > 0.0 else s)
    out = scaled[0]
    for s in scaled[1:]:
        out = out + s
    return out / float(len(scaled))


def participation_ratio(eigenvalues: np.ndarray) -> float:
    """``(Σ λ)² / Σ λ²`` on the non-negative part of a spectrum."""
    lam = np.clip(np.asarray(eigenvalues, dtype=np.float64).ravel(), 0.0, None)
    denom = float(lam @ lam)
    if denom <= 0.0:
        return math.nan
    return float((lam.sum() ** 2) / denom)


def explained_at(eigenvalues: np.ndarray, ks: Sequence[int]) -> dict[int, float]:
    """Fraction of non-negative energy captured by the leading ``k`` components."""
    lam = np.clip(np.asarray(eigenvalues, dtype=np.float64).ravel(), 0.0, None)
    total = float(lam.sum())
    if total <= 0.0 or lam.size == 0:
        return {int(k): math.nan for k in ks}
    cume = np.cumsum(lam)
    out = {}
    for k in ks:
        kk = min(int(k), int(lam.size))
        out[int(k)] = float(cume[kk - 1] / total) if kk else math.nan
    return out


def _sym(s: np.ndarray) -> np.ndarray:
    return 0.5 * (s + s.T)


def top_eigh(matrix: np.ndarray, rank: int) -> tuple[np.ndarray, np.ndarray]:
    """Leading ``rank`` eigenpairs of a symmetric matrix, eigenvalues descending."""
    evals, evecs = np.linalg.eigh(_sym(matrix))
    take = np.argsort(evals)[::-1][: int(rank)]
    return evals[take], evecs[:, take]


def svd_basis(deltas: np.ndarray, rank: int) -> tuple[np.ndarray, np.ndarray]:
    """Leading right singular vectors ``(p, rank)`` and the full squared spectrum."""
    d = np.asarray(deltas, dtype=np.float64)
    if d.ndim == 1:
        d = d[None, :]
    if d.shape[0] == 0 or rank <= 0:
        return np.zeros((d.shape[1], 0), dtype=np.float64), np.zeros(0, dtype=np.float64)
    _u, s, vt = np.linalg.svd(d, full_matrices=False)
    energy = s.astype(np.float64) ** 2
    r = min(int(rank), vt.shape[0])
    return vt[:r].T.copy(), energy


def mean_abs_pairwise_cosine(deltas: np.ndarray, cap: int = 1200, seed: int = 0) -> tuple[float, int]:
    """Mean off-diagonal ``|cos|`` of difference vectors (subsampled past ``cap``)."""
    d = np.asarray(deltas, dtype=np.float64)
    if d.ndim == 1 or d.shape[0] < 2:
        return math.nan, int(d.shape[0] if d.ndim == 2 else 0)
    if d.shape[0] > cap:
        rng = np.random.RandomState(seed)
        d = d[rng.choice(d.shape[0], cap, replace=False)]
    nrm = np.linalg.norm(d, axis=1)
    keep = nrm > EPS
    if int(keep.sum()) < 2:
        return math.nan, int(keep.sum())
    u = d[keep] / nrm[keep, None]
    gram = np.abs(u @ u.T)
    iu = np.triu_indices(gram.shape[0], k=1)
    return float(gram[iu].mean()), int(keep.sum())


def match_traces(s_conflict: np.ndarray, s_consensus: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Scale ``S_conflict`` so its trace equals ``tr(S_consensus)`` before applying ``α``."""
    tc = float(np.trace(s_conflict))
    ts = float(np.trace(s_consensus))
    if tc > 0.0 and ts > 0.0:
        return s_conflict * (ts / tc), s_consensus
    return s_conflict, s_consensus


def cpca_basis(s_conflict: np.ndarray, s_consensus: np.ndarray, alpha: float, rank: int) -> np.ndarray:
    """Top algebraic eigenvectors of ``S_conflict(α-scaled) - α S_consensus``."""
    a, b = match_traces(s_conflict, s_consensus)
    _evals, evecs = top_eigh(a - float(alpha) * b, rank)
    return evecs


def consensus_eigh(s_consensus: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Eigenpairs of a consensus moment, ascending as :func:`numpy.linalg.eigh` returns them."""
    evals, v = np.linalg.eigh(_sym(np.asarray(s_consensus, dtype=np.float64)))
    return evals, v


def whitened_bases(
    s_conflict: np.ndarray,
    evals: np.ndarray,
    v: np.ndarray,
    gammas: Sequence[float],
    rank: int,
) -> dict[float, tuple[np.ndarray, np.ndarray]]:
    """For each ridge, ``(W, Q)`` with ``W = (S+γI)^{-1/2} Q``.

    ``Q`` are the original-space eigenvectors of the whitened conflict moment
    (Exp. A). ``W`` is the map whose Euclidean distance is the Fisher score
    (Exp. C). The conflict/consensus product ``Vᵀ S_c V`` is formed once and
    reused across the ridge grid.
    """
    gram = v.T @ _sym(np.asarray(s_conflict, dtype=np.float64)) @ v
    mean_eig = float(np.asarray(evals, dtype=np.float64).sum() / v.shape[0])
    out: dict[float, tuple[np.ndarray, np.ndarray]] = {}
    for gamma in gammas:
        ridge = float(gamma) * mean_eig
        if ridge <= 0.0:
            ridge = EPS * (abs(mean_eig) + 1.0)
        inv_sqrt = 1.0 / np.sqrt(np.maximum(evals, 0.0) + ridge)
        _ev, u = top_eigh(inv_sqrt[:, None] * gram * inv_sqrt[None, :], rank)
        out[float(gamma)] = ((v * inv_sqrt) @ u, v @ u)
    return out


def fisher_basis(s_conflict: np.ndarray, s_consensus: np.ndarray, gamma: float, rank: int) -> np.ndarray:
    """Whitened discriminative basis ``W = (S_cons + γI)^{-1/2} Q``.

    ``γ`` is a multiple of the mean eigenvalue of ``S_consensus``. Euclidean
    distance through ``W`` up-weights high-SNR directions.
    """
    evals, v = consensus_eigh(s_consensus)
    return whitened_bases(s_conflict, evals, v, (gamma,), rank)[float(gamma)][0]


def geneig_basis(s_conflict: np.ndarray, s_consensus: np.ndarray, gamma: float, rank: int) -> np.ndarray:
    """Leading original-space eigenvectors ``Q`` of the whitened conflict moment.

    These are the Exp. A preferred directions. They are not the whitened map
    ``W = M Q`` used by Fisher distance.
    """
    evals, v = consensus_eigh(s_consensus)
    return whitened_bases(s_conflict, evals, v, (gamma,), rank)[float(gamma)][1]


def pca_components(x: np.ndarray, rank: int) -> np.ndarray:
    """Leading principal axes ``(p, rank)`` of claim rows, mean-centered."""
    z = np.asarray(x, dtype=np.float64)
    if z.ndim == 1:
        z = z[None, :]
    if z.shape[0] < 2 or rank <= 0:
        return np.zeros((z.shape[1], 0), dtype=np.float64)
    xc = z - z.mean(axis=0)
    _u, _s, vt = np.linalg.svd(xc, full_matrices=False)
    r = min(int(rank), vt.shape[0])
    return vt[:r].T.copy()


def ridge_direction(deltas_conflict: np.ndarray, deltas_consensus: np.ndarray, gamma: float = 1.0) -> np.ndarray:
    """Oriented regularized direction of ``mean(Δ_conflict) - mean(Δ_consensus)``.

    Fit only. Test-time code must score ``|uᵀΔ|``, which does not use the orientation.
    """
    pos = np.asarray(deltas_conflict, dtype=np.float64)
    neg = np.asarray(deltas_consensus, dtype=np.float64)
    if pos.ndim == 1:
        pos = pos[None, :]
    if neg.ndim == 1:
        neg = neg[None, :]
    p = pos.shape[1]
    if pos.shape[0] == 0 or neg.shape[0] == 0:
        return np.zeros(p, dtype=np.float64)
    stacked = np.vstack([pos, neg])
    moment = second_moment(stacked)
    mean_eig = float(np.trace(moment) / p)
    ridge = float(gamma) * mean_eig + EPS
    target = pos.mean(axis=0) - neg.mean(axis=0)
    direction = np.linalg.solve(_sym(moment) + ridge * np.eye(p), target)
    nrm = float(np.linalg.norm(direction))
    if nrm <= EPS:
        return np.zeros(p, dtype=np.float64)
    return direction / nrm


def concept_directions(x: np.ndarray, is_ctx: np.ndarray, n_dims: int, gamma: float = 1.0) -> np.ndarray:
    """Iterated balanced LDA directions separating two embedding classes.

    Each step fits ``(S_w + γI)^{-1}(μ_1 - μ_0)`` with the two within-class
    moments averaged so the larger class does not set the metric, then deflates
    that direction. Labels are a fit-time argument; nothing here reads them at
    test time.
    """
    z0 = np.asarray(x, dtype=np.float64)
    y = np.asarray(is_ctx, dtype=bool)
    p = z0.shape[1]
    dirs: list[np.ndarray] = []
    residual = z0.copy()
    for _ in range(int(n_dims)):
        if residual[y].shape[0] < 2 or residual[~y].shape[0] < 2:
            break
        mu1 = residual[y].mean(axis=0)
        mu0 = residual[~y].mean(axis=0)
        s1 = second_moment(residual[y] - mu1)
        s0 = second_moment(residual[~y] - mu0)
        sw = 0.5 * (s1 + s0)
        mean_eig = float(np.trace(sw) / p)
        ridge = float(gamma) * mean_eig + EPS
        direction = np.linalg.solve(_sym(sw) + ridge * np.eye(p), mu1 - mu0)
        for prev in dirs:
            direction = direction - prev * float(prev @ direction)
        nrm = float(np.linalg.norm(direction))
        if nrm <= EPS:
            break
        direction = direction / nrm
        dirs.append(direction)
        residual = residual - np.outer(residual @ direction, direction)
    if not dirs:
        return np.zeros((p, 0), dtype=np.float64)
    return np.column_stack(dirs)


def principal_angles_deg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Principal angles in degrees between two orthonormal column-bases."""
    if a.size == 0 or b.size == 0:
        return np.zeros(0, dtype=np.float64)
    singular = np.linalg.svd(np.asarray(a, dtype=np.float64).T @ np.asarray(b, dtype=np.float64), compute_uv=False)
    singular = np.clip(singular, 0.0, 1.0)
    return np.degrees(np.arccos(singular))


def projector_from_basis(basis: np.ndarray) -> np.ndarray:
    """Orthogonal projector onto the complement of orthonormal columns ``basis``."""
    p = basis.shape[0]
    if basis.shape[1] == 0:
        return np.eye(p, dtype=np.float64)
    return np.eye(p, dtype=np.float64) - basis @ basis.T


def abs_projection(delta: np.ndarray, direction: np.ndarray) -> np.ndarray:
    """``|uᵀΔ|`` for one direction or a batch of deltas shaped ``(n, p)``."""
    d = np.asarray(delta, dtype=np.float64)
    u = np.asarray(direction, dtype=np.float64).ravel()
    if d.ndim == 1:
        return np.array([abs(float(u @ d))], dtype=np.float64)
    return np.abs(d @ u)


def subspace_energy(delta: np.ndarray, basis: np.ndarray) -> np.ndarray:
    """``||BᵀΔ||_2``. ``basis`` is ``(p, r)``."""
    d = np.asarray(delta, dtype=np.float64)
    b = np.asarray(basis, dtype=np.float64)
    if b.ndim == 1:
        b = b[:, None]
    if b.shape[1] == 0:
        n = 1 if d.ndim == 1 else d.shape[0]
        return np.zeros(n, dtype=np.float64)
    if d.ndim == 1:
        return np.array([float(np.linalg.norm(b.T @ d))], dtype=np.float64)
    return np.linalg.norm(d @ b, axis=1)


def aggregate_channels(channel_distances: np.ndarray, how: str) -> np.ndarray:
    """Combine per-channel distances. ``lse`` is log-sum-exp (a smooth max)."""
    d = np.asarray(channel_distances, dtype=np.float64)
    if d.ndim == 1:
        d = d[None, :]
    if how == "l2":
        return np.linalg.norm(d, axis=1)
    if how == "linf":
        return d.max(axis=1)
    if how == "lse":
        peak = d.max(axis=1, keepdims=True)
        return (peak[:, 0] + np.log(np.exp(d - peak).sum(axis=1)))
    raise ValueError(f"Unknown aggregation {how!r}.")


def channel_scale(consensus_distances: np.ndarray, quantile: float = 90.0) -> float:
    """Train-only consensus scale. A zero scale becomes ``EPS`` so ratios stay finite."""
    c = np.asarray(consensus_distances, dtype=np.float64).ravel()
    if c.size == 0:
        return 1.0
    return float(np.percentile(c, quantile)) + EPS


def fit_itq_rotation(projected: np.ndarray, *, iters: int = 50, sample: int = 20000, seed: int = 42) -> np.ndarray:
    """Fresh ITQ rotation ``(b, b)`` (Gong & Lazebnik). Not the production fingerprint."""
    rng = np.random.RandomState(seed)
    z = np.asarray(projected, dtype=np.float32)
    if z.ndim == 1:
        z = z[None, :]
    n, b = z.shape
    if n > sample:
        z = z[rng.choice(n, sample, replace=False)]
    q, r = np.linalg.qr(rng.randn(b, b))
    sign = np.sign(np.diag(r))
    sign = np.where(sign == 0, 1.0, sign)
    rotation = (q * sign).astype(np.float32)
    for _ in range(int(iters)):
        binary = np.where(z @ rotation >= 0, 1.0, -1.0).astype(np.float32)
        u, _s, vt = np.linalg.svd(z.T @ binary, full_matrices=False)
        rotation = (u @ vt).astype(np.float32)
    return rotation.astype(np.float64)


def sign_bits(projected: np.ndarray, rotation: np.ndarray) -> np.ndarray:
    """1-bit codes ``(Z R) > 0``."""
    return (np.asarray(projected, dtype=np.float64) @ np.asarray(rotation, dtype=np.float64)) > 0


def uniform_codes(projected: np.ndarray, lo: np.ndarray, hi: np.ndarray, bits: int) -> np.ndarray:
    """Uniform bins fit on ``[lo, hi]`` (train). ``bits`` is the bit width per coordinate."""
    nbins = 2 ** int(bits)
    span = np.maximum(np.asarray(hi, dtype=np.float64) - np.asarray(lo, dtype=np.float64), EPS)
    raw = (np.asarray(projected, dtype=np.float64) - lo) / span * nbins
    return np.clip(np.floor(raw), 0, nbins - 1).astype(np.int16)


def quantile_edges(train_projected: np.ndarray, bits: int) -> np.ndarray:
    """Interior quantile edges ``(nbins - 1, d)`` from train coordinates."""
    nbins = 2 ** int(bits)
    probs = np.linspace(0.0, 1.0, nbins + 1)[1:-1]
    z = np.asarray(train_projected, dtype=np.float64)
    if z.ndim == 1:
        z = z[None, :]
    return np.quantile(z, probs, axis=0)


def quantile_codes(projected: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Bin codes from train quantile ``edges`` shaped ``(n_edges, d)``."""
    z = np.asarray(projected, dtype=np.float64)
    e = np.asarray(edges, dtype=np.float64)
    codes = np.empty(z.shape, dtype=np.int16)
    for j in range(z.shape[1]):
        codes[:, j] = np.searchsorted(e[:, j], z[:, j], side="right")
    return codes


def bit_on_rate(bits: np.ndarray) -> np.ndarray:
    """Fraction of 1s per bit."""
    return np.asarray(bits, dtype=np.float64).mean(axis=0)


def max_bin_share(codes: np.ndarray, bits: int) -> float:
    """Largest per-coordinate bin frequency (``1 / 2^bits`` is uniform)."""
    c = np.asarray(codes)
    nbins = 2 ** int(bits)
    shares = []
    for j in range(c.shape[1]):
        counts = np.bincount(c[:, j].astype(np.int64), minlength=nbins).astype(np.float64)
        shares.append(float(counts.max() / max(counts.sum(), 1.0)))
    return float(max(shares)) if shares else math.nan


def pair_code_distance(codes: np.ndarray, ia: np.ndarray, ib: np.ndarray) -> np.ndarray:
    """Symmetric L2 distance between integer codes of the two claims in each pair."""
    diff = codes[ia].astype(np.float64) - codes[ib].astype(np.float64)
    return np.linalg.norm(diff, axis=1)


def pair_hamming(bits: np.ndarray, ia: np.ndarray, ib: np.ndarray) -> np.ndarray:
    """Symmetric Hamming distance between 0/1 codes."""
    return (bits[ia] != bits[ib]).sum(axis=1).astype(np.float64)
