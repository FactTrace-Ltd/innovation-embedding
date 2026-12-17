"""Shared geometric distance, factual-gap, and stratification metrics.

Core definitions for a target claim ``t`` with factual equivalence class ``E(t)``
(valid paraphrases / Consensus variants) and factual contradictions ``x not in E(t)``
(Conflict mutations) under distance metric ``d(x, t)``:

- Cohesion radius: ``r_in(t) = max_{x in E(t)} d(x, t)``
- Separation radius: ``r*(t) = min_{x not in E(t)} d(x, t)``
- Factual gap: ``g(t) = r*(t) - r_in(t)``
  - ``g(t) > 0``: metric separability exists.
  - ``g(t) < 0``: factual overlap (at least one contradiction lies closer than a valid paraphrase).

Robust percentile variants (default 90th percentile of ``d_in`` and 10th percentile of
``d_out``) complement the exact worst-case extrema so single outliers do not mask
distributional trends.
"""

from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass
from typing import Iterable, Mapping, Sequence

import numpy as np

_TOKEN_RE = re.compile(r"\S+")

# Length buckets aligned with the research design (short vs. multi-slot 40-80 token claims).
LENGTH_BUCKETS: tuple[tuple[str, int, int | None], ...] = (
    ("short (<25)", 0, 24),
    ("medium (25-39)", 25, 39),
    ("multi_slot (40-80)", 40, 80),
    ("long (>80)", 81, None),
)


def token_count(text: str) -> int:
    """Whitespace token count used for deterministic claim-length stratification."""
    return len(_TOKEN_RE.findall(text or ""))


def length_bucket(n_tokens: int) -> str:
    """Map a token count into a canonical claim-length stratum."""
    for label, lo, hi in LENGTH_BUCKETS:
        if n_tokens >= lo and (hi is None or n_tokens <= hi):
            return label
    return "long (>80)"


def _to_2d_float64(arr: np.ndarray | Sequence[float]) -> tuple[np.ndarray, bool]:
    mat = np.asarray(arr, dtype=np.float64)
    if mat.ndim == 1:
        return mat[None, :], True
    if mat.ndim == 2:
        return mat, False
    raise ValueError(f"Expected 1-D or 2-D array, got shape {mat.shape}")


def cosine_distance(
    a: np.ndarray | Sequence[float],
    b: np.ndarray | Sequence[float],
    *,
    eps: float = 1e-12,
) -> np.ndarray | float:
    """Compute exact cosine distance ``1 - cos(a, b)`` in ``float64``.

    Supports:
    - 1-D vs 1-D -> returns ``float`` in ``[0, 2]``
    - 2-D ``(n, d)`` vs 1-D ``(d,)`` -> returns 1-D ``(n,)`` distances to ``b``
    - 1-D ``(d,)`` vs 2-D ``(m, d)`` -> returns 1-D ``(m,)`` distances from ``a``
    - 2-D ``(n, d)`` vs 2-D ``(m, d)`` -> returns 2-D ``(n, m)`` pairwise distances

    Zero-norm vectors yield distance ``1.0`` (orthogonal convention) instead of ``NaN``.
    """
    A, a_1d = _to_2d_float64(a)
    B, b_1d = _to_2d_float64(b)
    if A.shape[1] != B.shape[1]:
        raise ValueError(f"Dimension mismatch: {A.shape[1]} vs {B.shape[1]}")

    a_norm = np.linalg.norm(A, axis=1, keepdims=True)
    b_norm = np.linalg.norm(B, axis=1, keepdims=True)
    a_zero = a_norm[:, 0] <= eps
    b_zero = b_norm[:, 0] <= eps

    A_unit = np.divide(A, np.where(a_norm > eps, a_norm, 1.0))
    B_unit = np.divide(B, np.where(b_norm > eps, b_norm, 1.0))

    cos_sim = A_unit @ B_unit.T
    if a_zero.any():
        cos_sim[a_zero, :] = 0.0
    if b_zero.any():
        cos_sim[:, b_zero] = 0.0

    dist = np.clip(1.0 - cos_sim, 0.0, 2.0)

    if a_1d and b_1d:
        return float(dist[0, 0])
    if a_1d:
        return dist[0]
    if b_1d:
        return dist[:, 0]
    return dist


def hamming_distance(
    bits_a: np.ndarray | Sequence[int | bool],
    bits_b: np.ndarray | Sequence[int | bool],
    *,
    normalized: bool = True,
    bit_slice: slice | None = None,
) -> np.ndarray | float:
    """Compute Hamming distance between binary/boolean bit vectors.

    Parameters
    ----------
    bits_a, bits_b:
        1-D ``(B,)`` or 2-D ``(n, B)`` boolean / 0-1 arrays.
    normalized:
        If ``True``, divide mismatch count by active bit width ``B`` (result in ``[0, 1]``).
        If ``False``, return raw mismatch counts (as ``float`` / ``float64`` array).
    bit_slice:
        Optional slice along the bit axis (e.g., ``slice(0, 128)`` for retrieval bits or
        ``slice(128, 256)`` for factual-identity bits in dual-subspace codes).
    """
    A_raw = np.asarray(bits_a)
    B_raw = np.asarray(bits_b)
    a_1d = A_raw.ndim == 1
    b_1d = B_raw.ndim == 1
    if A_raw.ndim == 1:
        A_raw = A_raw[None, :]
    if B_raw.ndim == 1:
        B_raw = B_raw[None, :]
    if A_raw.ndim != 2 or B_raw.ndim != 2:
        raise ValueError(f"Expected 1-D or 2-D bit arrays, got {A_raw.shape} and {B_raw.shape}")
    if A_raw.shape[1] != B_raw.shape[1]:
        raise ValueError(f"Bit-width mismatch: {A_raw.shape[1]} vs {B_raw.shape[1]}")

    A = (A_raw[:, bit_slice] if bit_slice is not None else A_raw).astype(np.bool_)
    B = (B_raw[:, bit_slice] if bit_slice is not None else B_raw).astype(np.bool_)
    n_bits = A.shape[1]
    if n_bits == 0:
        raise ValueError("Cannot compute Hamming distance on 0-bit vectors")

    # XOR across pairs -> (n, m) mismatch counts.
    diff = np.logical_xor(A[:, None, :], B[None, :, :]).sum(axis=2, dtype=np.float64)
    if normalized:
        diff = diff / float(n_bits)

    if a_1d and b_1d:
        return float(diff[0, 0])
    if a_1d:
        return diff[0]
    if b_1d:
        return diff[:, 0]
    return diff


@dataclass(frozen=True)
class FactualGapResult:
    """Exact and robust percentile factual-gap diagnostics for one target claim."""

    n_in: int
    n_out: int
    r_in: float
    r_star: float
    gap: float
    r_in_p90: float
    r_star_p10: float
    robust_gap: float
    mean_d_in: float
    mean_d_out: float
    median_d_in: float
    median_d_out: float
    mean_gap: float
    overlap_rate: float
    p_in: float = 90.0
    p_out: float = 10.0

    @property
    def separable(self) -> bool:
        return math.isfinite(self.gap) and self.gap > 0.0

    def to_dict(self) -> dict[str, float | int | bool]:
        data = asdict(self)
        data["separable"] = self.separable
        return data


def compute_factual_gap(
    d_in: Sequence[float] | np.ndarray,
    d_out: Sequence[float] | np.ndarray,
    *,
    p_in: float = 90.0,
    p_out: float = 10.0,
) -> FactualGapResult:
    """Compute exact and robust factual-gap statistics from intra- and inter-class distances.

    Parameters
    ----------
    d_in:
        Distances ``d(x, t)`` for valid paraphrases ``x in E(t)``.
    d_out:
        Distances ``d(x, t)`` for factual contradictions ``x not in E(t)``.
    p_in:
        Upper percentile of ``d_in`` for robust cohesion radius (default ``90.0``).
    p_out:
        Lower percentile of ``d_out`` for robust separation radius (default ``10.0``).
    """
    arr_in = np.asarray(d_in, dtype=np.float64).ravel()
    arr_out = np.asarray(d_out, dtype=np.float64).ravel()
    n_in = int(arr_in.size)
    n_out = int(arr_out.size)

    if n_in > 0:
        r_in = float(np.max(arr_in))
        r_in_p = float(np.percentile(arr_in, p_in))
        mean_in = float(np.mean(arr_in))
        med_in = float(np.median(arr_in))
    else:
        r_in = r_in_p = mean_in = med_in = math.nan

    if n_out > 0:
        r_star = float(np.min(arr_out))
        r_star_p = float(np.percentile(arr_out, p_out))
        mean_out = float(np.mean(arr_out))
        med_out = float(np.median(arr_out))
    else:
        r_star = r_star_p = mean_out = med_out = math.nan

    if n_in > 0 and n_out > 0:
        gap = r_star - r_in
        robust_gap = r_star_p - r_in_p
        mean_gap = mean_out - mean_in
        # Fraction of (in, out) pairs where a contradiction sits closer than a valid paraphrase.
        overlap_rate = float(np.mean(arr_out[:, None] < arr_in[None, :]))
    else:
        gap = robust_gap = mean_gap = overlap_rate = math.nan

    return FactualGapResult(
        n_in=n_in,
        n_out=n_out,
        r_in=r_in,
        r_star=r_star,
        gap=gap,
        r_in_p90=r_in_p,
        r_star_p10=r_star_p,
        robust_gap=robust_gap,
        mean_d_in=mean_in,
        mean_d_out=mean_out,
        median_d_in=med_in,
        median_d_out=med_out,
        mean_gap=mean_gap,
        overlap_rate=overlap_rate,
        p_in=p_in,
        p_out=p_out,
    )


def classify_failure_mode(
    gap_all: FactualGapResult,
    gap_surface: FactualGapResult | None = None,
    gap_context: FactualGapResult | None = None,
) -> str:
    """Attribute a negative factual gap to its dominant geometric failure mode.

    Returns one of:
    - ``"separable"``: ``gap_all.gap > 0`` (no overlap).
    - ``"cohesion_context_failure"``: surface paraphrases are separable (``gap_surface > 0``),
      but context-enriched rewrites push ``r_in`` past ``r*``.
    - ``"separation_trap_failure"``: even pure surface paraphrases fail to separate from
      minimal contradictions (``gap_surface <= 0``), and context drift does not worsen it much.
    - ``"both_cohesion_and_separation"``: surface paraphrases already overlap contradictions
      AND context rewrites substantially inflate ``r_in`` further.
    - ``"insufficient_data"``: missing consensus or conflict distances.
    """
    if not math.isfinite(gap_all.gap):
        return "insufficient_data"
    if gap_all.gap > 0.0:
        return "separable"

    surf_ok = gap_surface is not None and math.isfinite(gap_surface.gap) and gap_surface.gap > 0.0
    ctx_bad = gap_context is not None and math.isfinite(gap_context.gap) and gap_context.gap <= 0.0

    if surf_ok and ctx_bad:
        return "cohesion_context_failure"
    if gap_surface is not None and math.isfinite(gap_surface.gap) and gap_surface.gap <= 0.0:
        if (
            gap_context is not None
            and math.isfinite(gap_context.r_in)
            and math.isfinite(gap_surface.r_in)
            and gap_context.r_in > gap_surface.r_in * 1.25
        ):
            return "both_cohesion_and_separation"
        return "separation_trap_failure"
    return "separation_trap_failure"


def aggregate_gap_results(results: Iterable[FactualGapResult]) -> dict[str, float | int]:
    """Summarize a collection of per-claim ``FactualGapResult`` objects."""
    valid = [r for r in results if math.isfinite(r.gap)]
    if not valid:
        return {
            "n_claims": 0,
            "separable_rate": math.nan,
            "mean_r_in": math.nan,
            "median_r_in": math.nan,
            "mean_r_star": math.nan,
            "median_r_star": math.nan,
            "mean_gap": math.nan,
            "median_gap": math.nan,
            "mean_robust_gap": math.nan,
            "median_robust_gap": math.nan,
            "mean_overlap_rate": math.nan,
        }

    r_ins = np.array([r.r_in for r in valid], dtype=np.float64)
    r_stars = np.array([r.r_star for r in valid], dtype=np.float64)
    gaps = np.array([r.gap for r in valid], dtype=np.float64)
    rgaps = np.array([r.robust_gap for r in valid], dtype=np.float64)
    overlaps = np.array([r.overlap_rate for r in valid], dtype=np.float64)

    return {
        "n_claims": len(valid),
        "separable_rate": float(np.mean(gaps > 0.0)),
        "mean_r_in": float(np.mean(r_ins)),
        "median_r_in": float(np.median(r_ins)),
        "mean_r_star": float(np.mean(r_stars)),
        "median_r_star": float(np.median(r_stars)),
        "mean_gap": float(np.mean(gaps)),
        "median_gap": float(np.median(gaps)),
        "mean_robust_gap": float(np.mean(rgaps)),
        "median_robust_gap": float(np.median(rgaps)),
        "mean_overlap_rate": float(np.mean(overlaps)),
    }


def vector_angle_degrees(
    u: np.ndarray | Sequence[float],
    v: np.ndarray | Sequence[float],
    *,
    eps: float = 1e-12,
) -> tuple[float, float, float]:
    """Return ``(cosine_similarity, signed_angle_deg, acute_angle_deg)`` between two vectors.

    - ``signed_angle_deg`` lies in ``[0, 180]``.
    - ``acute_angle_deg`` lies in ``[0, 90]`` (treats ``v`` and ``-v`` as the same 1-D direction).
    - Zero-norm inputs return ``(nan, nan, nan)``.
    """
    a = np.asarray(u, dtype=np.float64).ravel()
    b = np.asarray(v, dtype=np.float64).ravel()
    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch: {a.shape} vs {b.shape}")
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= eps or nb <= eps:
        return math.nan, math.nan, math.nan
    cos_val = float(np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0))
    angle_deg = float(np.degrees(np.arccos(cos_val)))
    acute_deg = float(np.degrees(np.arccos(abs(cos_val))))
    return cos_val, angle_deg, acute_deg


def format_float(value: float, digits: int = 4) -> str:
    """Format floats cleanly for Markdown tables, rendering NaN as ``-``."""
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return "-"
    return f"{value:.{digits}f}"


def summarize_by_key(
    rows: Sequence[Mapping[str, object]],
    key: str,
    metric_keys: Sequence[str],
) -> list[dict[str, object]]:
    """Group dict rows by ``key`` and compute mean/count for numeric ``metric_keys``."""
    buckets: dict[str, list[Mapping[str, object]]] = {}
    for row in rows:
        k = str(row.get(key, "unknown"))
        buckets.setdefault(k, []).append(row)

    summary: list[dict[str, object]] = []
    for k in sorted(buckets):
        items = buckets[k]
        rec: dict[str, object] = {key: k, "count": len(items)}
        for mk in metric_keys:
            vals = [
                float(item[mk])
                for item in items
                if item.get(mk) is not None and math.isfinite(float(item[mk]))
            ]
            rec[f"mean_{mk}"] = float(np.mean(vals)) if vals else math.nan
            rec[f"median_{mk}"] = float(np.median(vals)) if vals else math.nan
        summary.append(rec)
    return summary


# Scale-free comparisons across embedding models whose cosine ranges differ (e.g. FOF-80M's
# compressed 0.80-0.98 band vs Harrier). Inputs are similarities, so larger means closer.


def pairwise_preference_rate(
    cos_ap: Sequence[float] | np.ndarray,
    cos_an: Sequence[float] | np.ndarray,
) -> float:
    """Fraction of aligned triplets with ``cos(A, P) > cos(A, N)`` (ties count as failures)."""
    ap = np.asarray(cos_ap, dtype=np.float64).ravel()
    an = np.asarray(cos_an, dtype=np.float64).ravel()
    if ap.shape != an.shape:
        raise ValueError(f"Shape mismatch: {ap.shape} vs {an.shape}")
    if ap.size == 0:
        return math.nan
    return float(np.mean(ap > an))


def margin_shift(
    m_new: Sequence[float] | np.ndarray,
    m_base: Sequence[float] | np.ndarray,
) -> dict[str, float | int]:
    """Summarize per-triplet ``Δm_i = m_i(new) - m_i(base)`` for aligned margins."""
    new = np.asarray(m_new, dtype=np.float64).ravel()
    base = np.asarray(m_base, dtype=np.float64).ravel()
    if new.shape != base.shape:
        raise ValueError(f"Shape mismatch: {new.shape} vs {base.shape}")
    if new.size == 0:
        return {"n": 0, "mean": math.nan, "median": math.nan, "frac_positive": math.nan}
    delta = new - base
    return {
        "n": int(delta.size),
        "mean": float(np.mean(delta)),
        "median": float(np.median(delta)),
        "frac_positive": float(np.mean(delta > 0.0)),
    }


def cohens_d(pos: Sequence[float] | np.ndarray, neg: Sequence[float] | np.ndarray) -> float:
    """Cohen's ``d = (mean(pos) - mean(neg)) / pooled_sd`` with ``ddof=1`` variances."""
    p = np.asarray(pos, dtype=np.float64).ravel()
    n = np.asarray(neg, dtype=np.float64).ravel()
    if p.size < 2 or n.size < 2:
        return math.nan
    pooled = math.sqrt(((p.size - 1) * p.var(ddof=1) + (n.size - 1) * n.var(ddof=1)) / (p.size + n.size - 2))
    if pooled == 0.0:
        return math.nan
    return float((p.mean() - n.mean()) / pooled)


def _average_ranks(values: np.ndarray) -> np.ndarray:
    """1-based ranks with ties assigned their average rank."""
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    upper = np.cumsum(counts)
    return (upper - (counts - 1) / 2.0)[inverse]


def roc_auc(pos: Sequence[float] | np.ndarray, neg: Sequence[float] | np.ndarray) -> float:
    """ROC-AUC of scores ``pos`` vs ``neg`` via the Mann-Whitney U statistic (ties count 0.5)."""
    p = np.asarray(pos, dtype=np.float64).ravel()
    n = np.asarray(neg, dtype=np.float64).ravel()
    if p.size == 0 or n.size == 0:
        return math.nan
    ranks = _average_ranks(np.concatenate([p, n]))
    u = ranks[: p.size].sum() - p.size * (p.size + 1) / 2.0
    return float(u / (p.size * n.size))


def cosine_distribution_stats(values: Sequence[float] | np.ndarray) -> dict[str, float | int]:
    """Mean and p5/p50/p95 of a similarity distribution."""
    arr = np.asarray(values, dtype=np.float64).ravel()
    if arr.size == 0:
        return {"n": 0, "mean": math.nan, "p5": math.nan, "p50": math.nan, "p95": math.nan}
    p5, p50, p95 = np.percentile(arr, [5, 50, 95])
    return {"n": int(arr.size), "mean": float(arr.mean()), "p5": float(p5), "p50": float(p50), "p95": float(p95)}
