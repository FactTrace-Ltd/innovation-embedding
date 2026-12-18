"""Order-invariant late-interaction scores.

Every distance is ``1 - aggregate(maxsim)``. A higher distance is a stronger
contradiction signal. ``f(A, B) == f(B, A)`` for every direction and aggregator.
No label is read here.
"""

from __future__ import annotations

import math

import numpy as np

DIR_MODES: tuple[str, ...] = ("shorter_to_longer", "symmetric_mean", "symmetric_min")
AGGS: tuple[str, ...] = ("mean", "min", "p5", "p10", "softmin")
SOFTMIN_TAU = 0.1

# On an exact token-count tie, shorter_to_longer uses the mean of the two
# directed aggregates. That is the same number as symmetric_mean, and the tie
# rate is logged by the caller.
TIE_RULE = "mean_of_both_directions"


def l2_normalize_rows(matrix: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Row-wise L2 normalize. An empty or all-zero matrix is returned unchanged in shape."""
    arr = np.asarray(matrix, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] == 0:
        return arr.reshape(0, arr.shape[1] if arr.ndim == 2 else 0).astype(np.float32, copy=False)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return np.divide(arr, np.where(norms > eps, norms, 1.0)).astype(np.float32)


def softmin(values: np.ndarray, tau: float = SOFTMIN_TAU) -> float:
    """``-τ log mean exp(-s / τ)``. Stable for large positive and negative inputs."""
    arr = np.asarray(values, dtype=np.float64).ravel()
    if arr.size == 0 or not math.isfinite(tau) or tau <= 0.0:
        return math.nan
    scaled = -arr / tau
    peak = float(np.max(scaled))
    if not math.isfinite(peak):
        return math.nan
    return float(-tau * (peak + math.log(float(np.mean(np.exp(scaled - peak))))))


def aggregate(values: np.ndarray, name: str) -> float:
    """Pool a vector of token similarities. Higher means a closer alignment."""
    arr = np.asarray(values, dtype=np.float64).ravel()
    if arr.size == 0:
        return math.nan
    if name == "mean":
        return float(arr.mean())
    if name == "min":
        return float(arr.min())
    if name == "p5":
        return float(np.percentile(arr, 5))
    if name == "p10":
        return float(np.percentile(arr, 10))
    if name == "softmin":
        return softmin(arr)
    raise KeyError(name)


def _directed(left: np.ndarray, right: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Row-wise MaxSim both ways. Rows of ``left`` and ``right`` are L2-normalized."""
    sim = np.matmul(left.astype(np.float64), right.astype(np.float64).T)
    return sim.max(axis=1), sim.max(axis=0)


BLOCK_KEYS: tuple[tuple[str, str], ...] = tuple((direction, name) for direction in DIR_MODES for name in AGGS)


def distance_block(left: np.ndarray, right: np.ndarray) -> tuple[np.ndarray, bool]:
    """15 distances in :data:`BLOCK_KEYS` order, plus whether the token counts tied."""
    out = np.full(len(BLOCK_KEYS), np.nan, dtype=np.float32)
    a = np.asarray(left, dtype=np.float32)
    b = np.asarray(right, dtype=np.float32)
    if a.ndim != 2 or b.ndim != 2 or a.shape[0] == 0 or b.shape[0] == 0:
        return out, False
    a = l2_normalize_rows(a)
    b = l2_normalize_rows(b)
    a_to_b, b_to_a = _directed(a, b)
    agg_ab = [aggregate(a_to_b, name) for name in AGGS]
    agg_ba = [aggregate(b_to_a, name) for name in AGGS]
    m, n = a.shape[0], b.shape[0]
    tied = m == n
    n_agg = len(AGGS)
    for agg_i, (ab, ba) in enumerate(zip(agg_ab, agg_ba)):
        mean_both = 0.5 * (ab + ba)
        worst = ab if ab <= ba else ba
        if m < n:
            short = ab
        elif n < m:
            short = ba
        else:
            short = mean_both
        for dir_i, value in enumerate((short, mean_both, worst)):
            out[dir_i * n_agg + agg_i] = np.float32(1.0 - value)
    return out, tied


def score_matrices(left: np.ndarray, right: np.ndarray) -> dict[tuple[str, str], float]:
    """All 15 distances for one pair. Empty input yields NaN. Order does not matter."""
    block, _tied = distance_block(left, right)
    return {key: float(block[i]) for i, key in enumerate(BLOCK_KEYS)}


def argmin_alignment(
    left: np.ndarray,
    right: np.ndarray,
    left_labels: list[str],
    right_labels: list[str],
) -> dict[str, float | str | int]:
    """Worst shorter-to-longer token and the long token it matched.

    On a length tie the worse of the two directed minima is reported, which
    matches the ``min`` aggregator. Labels are aligned with the matrix rows.
    """
    a = l2_normalize_rows(np.asarray(left, dtype=np.float32))
    b = l2_normalize_rows(np.asarray(right, dtype=np.float32))
    empty = {"short": "", "long": "", "sim": math.nan, "short_index": -1, "n_short": 0, "tied": 0}
    if a.shape[0] == 0 or b.shape[0] == 0:
        return empty
    sim = np.matmul(a.astype(np.float64), b.astype(np.float64).T)
    if a.shape[0] < b.shape[0]:
        short_sim, short_labels, long_labels = sim.max(axis=1), left_labels, right_labels
        partner = sim.argmax(axis=1)
        worst = int(short_sim.argmin())
        return {
            "short": short_labels[worst],
            "long": long_labels[int(partner[worst])],
            "sim": float(short_sim[worst]),
            "short_index": worst,
            "n_short": int(a.shape[0]),
            "tied": 0,
        }
    if b.shape[0] < a.shape[0]:
        swapped = argmin_alignment(b, a, right_labels, left_labels)
        return swapped
    left_max = sim.max(axis=1)
    right_max = sim.max(axis=0)
    if float(left_max.min()) <= float(right_max.min()):
        worst = int(left_max.argmin())
        partner = int(sim[worst].argmax())
        return {
            "short": left_labels[worst],
            "long": right_labels[partner],
            "sim": float(left_max[worst]),
            "short_index": worst,
            "n_short": int(a.shape[0]),
            "tied": 1,
        }
    worst = int(right_max.argmin())
    partner = int(sim[:, worst].argmax())
    return {
        "short": right_labels[worst],
        "long": left_labels[partner],
        "sim": float(right_max[worst]),
        "short_index": worst,
        "n_short": int(b.shape[0]),
        "tied": 1,
    }


def jaccard_distance(left: set[str], right: set[str]) -> float:
    union = left | right
    if not union:
        return math.nan
    return 1.0 - (len(left & right) / len(union))


def containment_distance(left: set[str], right: set[str]) -> float:
    """``1 - |W_short ∩ W_long| / |W_short|``. Equal sizes average both directions."""
    if not left and not right:
        return math.nan
    if len(left) < len(right):
        short, long = left, right
    elif len(right) < len(left):
        short, long = right, left
    else:
        both = []
        for a, b in ((left, right), (right, left)):
            both.append(1.0 if not a else 1.0 - (len(a & b) / len(a)))
        return float(sum(both) / 2.0)
    if not short:
        return math.nan
    return 1.0 - (len(short & long) / len(short))
