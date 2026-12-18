"""1-bit ITQ and 4-bit uniform codes for a product subspace.

Centering and clipping are separate. 1-bit compares an uncentered sign split with
mean-centering and median-centering before ITQ. 4-bit uniform compares the raw
train min/max with percentile bounds. Bounds and shifts are fit on train texts only.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
from scipy.stats import skew

from ..semantic_geometry.linear import EPS, fit_itq_rotation, max_bin_share, sign_bits, uniform_codes

CENTERINGS: tuple[str, ...] = ("none", "mean", "median")
CLIPS: tuple[str, ...] = ("none", "p1-p99", "p0.5-p99.5")


def stack_blocks(pieces: Sequence[np.ndarray]) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Concatenate ``(p, r_c)`` blocks and return column slices, one per channel."""
    if not pieces:
        return np.zeros((0, 0), dtype=np.float64), []
    basis = np.concatenate([np.asarray(b, dtype=np.float64) for b in pieces], axis=1)
    slices: list[tuple[int, int]] = []
    start = 0
    for block in pieces:
        width = int(np.asarray(block).shape[1])
        slices.append((start, start + width))
        start += width
    return basis, slices


def channel_l2(left: np.ndarray, right: np.ndarray, slices: Sequence[tuple[int, int]]) -> np.ndarray:
    """Per-channel Euclidean distance. Symmetric in the two claim matrices."""
    cols = [np.linalg.norm(left[:, a:b] - right[:, a:b], axis=1) for a, b in slices]
    if not cols:
        n = left.shape[0]
        return np.zeros((n, 0), dtype=np.float64)
    return np.column_stack(cols)


def pair_channel_l2(z: np.ndarray, ia: np.ndarray, ib: np.ndarray, slices: Sequence[tuple[int, int]]) -> np.ndarray:
    return channel_l2(z[ia], z[ib], slices)


def aggregate_linf(channel_distances: np.ndarray) -> np.ndarray:
    d = np.asarray(channel_distances, dtype=np.float64)
    if d.ndim == 1:
        d = d[None, :]
    if d.shape[1] == 0:
        return np.zeros(d.shape[0], dtype=np.float64)
    return d.max(axis=1)


def center_shift(train: np.ndarray, how: str) -> np.ndarray:
    z = np.asarray(train, dtype=np.float64)
    if how == "none":
        return np.zeros(z.shape[1], dtype=np.float64)
    if how == "mean":
        return z.mean(axis=0)
    if how == "median":
        return np.median(z, axis=0)
    raise ValueError(f"Unknown centering {how!r}.")


def clip_bounds(train: np.ndarray, how: str) -> tuple[np.ndarray, np.ndarray]:
    """Train coordinate bounds. ``none`` is the raw min and max."""
    z = np.asarray(train, dtype=np.float64)
    if how == "none":
        return z.min(axis=0), z.max(axis=0)
    probs = {"p1-p99": (1.0, 99.0), "p0.5-p99.5": (0.5, 99.5)}
    if how not in probs:
        raise ValueError(f"Unknown clip {how!r}.")
    lo_p, hi_p = probs[how]
    lo = np.percentile(z, lo_p, axis=0)
    hi = np.percentile(z, hi_p, axis=0)
    hi = np.maximum(hi, lo + EPS)
    return lo, hi


def apply_shift(z: np.ndarray, shift: np.ndarray) -> np.ndarray:
    return np.asarray(z, dtype=np.float64) - np.asarray(shift, dtype=np.float64)


def sign_on_rate(z: np.ndarray) -> np.ndarray:
    """Fraction of coordinates strictly above zero, per dimension."""
    return (np.asarray(z, dtype=np.float64) > 0.0).mean(axis=0)


def balance_dead(on_rate: np.ndarray, tol: float = 0.02) -> bool:
    """True when any bit is on for almost every row or almost none."""
    rate = np.asarray(on_rate, dtype=np.float64).ravel()
    if rate.size == 0 or not np.isfinite(rate).any():
        return False
    return bool(np.nanmax(rate) >= 1.0 - tol or np.nanmin(rate) <= tol)


def coord_stats(z: np.ndarray) -> list[dict[str, float]]:
    """Per-dimension min / p1 / p50 / p99 / max / mean / skew and raw sign rate."""
    arr = np.asarray(z, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    rows = []
    for j in range(arr.shape[1]):
        col = arr[:, j]
        rows.append({
            "dim": j,
            "min": float(np.min(col)),
            "p1": float(np.percentile(col, 1)),
            "p50": float(np.percentile(col, 50)),
            "p99": float(np.percentile(col, 99)),
            "max": float(np.max(col)),
            "mean": float(np.mean(col)),
            "skew": float(skew(col, bias=False)) if col.size > 2 and float(np.std(col)) > 0 else math.nan,
            "sign_on_rate": float(np.mean(col > 0.0)),
        })
    return rows


def channel_code_distance(codes: np.ndarray, ia: np.ndarray, ib: np.ndarray, slices: Sequence[tuple[int, int]], *, binary: bool) -> np.ndarray:
    """Per-channel Hamming (binary) or L2 (integer codes). Symmetric in the pair."""
    cols = []
    for a, b in slices:
        block = codes[:, a:b]
        if binary:
            cols.append((block[ia] != block[ib]).sum(axis=1).astype(np.float64))
        else:
            cols.append(np.linalg.norm(block[ia].astype(np.float64) - block[ib].astype(np.float64), axis=1))
    if not cols:
        return np.zeros((len(ia), 0), dtype=np.float64)
    return np.column_stack(cols)


def one_bit_itq(z: np.ndarray, train_idx: np.ndarray, ia: np.ndarray, ib: np.ndarray, slices: Sequence[tuple[int, int]], *, center: str, seed: int = 0) -> dict[str, np.ndarray | float]:
    """Fresh ITQ after an optional train-only shift. Score is negative L∞ channel Hamming."""
    shift = center_shift(z[train_idx], center)
    centered = apply_shift(z, shift)
    rotation = fit_itq_rotation(centered[train_idx], seed=seed)
    bits = sign_bits(centered, rotation)
    on = bits[train_idx].mean(axis=0)
    dist = channel_code_distance(bits.astype(np.float64), ia, ib, slices, binary=True)
    return {
        "scores": -aggregate_linf(dist),
        "distance": aggregate_linf(dist),
        "channel_distance": dist,
        "balance_lo": float(on.min()) if on.size else math.nan,
        "balance_hi": float(on.max()) if on.size else math.nan,
        "on_rate": on,
        "shift": shift,
        "rotation": rotation,
        "bits": bits,
    }


def four_bit_uniform(z: np.ndarray, train_idx: np.ndarray, ia: np.ndarray, ib: np.ndarray, slices: Sequence[tuple[int, int]], *, clip: str) -> dict[str, np.ndarray | float]:
    """4-bit uniform bins. ``clip`` chooses the train bounds; coordinates are not recentered."""
    lo, hi = clip_bounds(z[train_idx], clip)
    codes = uniform_codes(z, lo, hi, 4)
    share = max_bin_share(codes[train_idx], 4)
    dist = channel_code_distance(codes.astype(np.float64), ia, ib, slices, binary=False)
    return {
        "scores": -aggregate_linf(dist),
        "distance": aggregate_linf(dist),
        "channel_distance": dist,
        "balance_lo": share,
        "balance_hi": share,
        "lo": lo,
        "hi": hi,
        "codes": codes,
    }


def project_codes_pair(za: np.ndarray, zb: np.ndarray, slices: Sequence[tuple[int, int]], *, mode: str, shift: np.ndarray | None = None, rotation: np.ndarray | None = None, lo: np.ndarray | None = None, hi: np.ndarray | None = None) -> np.ndarray:
    """Channel distances for claim matrices already in the product basis."""
    if mode == "1bit":
        ca = sign_bits(apply_shift(za, shift), rotation)
        cb = sign_bits(apply_shift(zb, shift), rotation)
        cols = [(ca[:, a:b] != cb[:, a:b]).sum(axis=1).astype(np.float64) for a, b in slices]
    elif mode == "4bit":
        ca = uniform_codes(za, lo, hi, 4)
        cb = uniform_codes(zb, lo, hi, 4)
        cols = [np.linalg.norm(ca[:, a:b].astype(np.float64) - cb[:, a:b].astype(np.float64), axis=1) for a, b in slices]
    else:
        raise ValueError(mode)
    return np.column_stack(cols) if cols else np.zeros((za.shape[0], 0))
