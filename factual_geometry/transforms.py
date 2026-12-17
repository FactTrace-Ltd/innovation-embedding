"""Zero-training geometric post-processing baselines & drop-in ``PCAITQ`` ``.npz`` export.

Implements unsupervised linear transforms on frozen ``1024d`` Harrier vectors:
1. **Standard PCA-ITQ** (reference baseline fitted on a given corpus sample).
2. **All-but-the-Top (ABTT)** — mean centering + removing top ``k`` principal components
   (Mu & Viswanath 2018), collapsed into a drop-in ``(c, W)`` projection.
3. **PCA-Whitening** — equalizing variance across principal components via
   ``diag((lambda + eps)^-0.5)`` before ITQ rotation.
4. **ZCA-Whitening** — full-dimensional orientation-preserving whitening
   ``V diag((lambda + eps)^-0.5) V^T`` followed by isotropic projection + ITQ rotation.
5. **Dual-Subspace Projection** — concatenates 128 bits of standard unsupervised PCA-ITQ
   (preserving Step-1 candidate recall) with 128 bits of whitened / fact-sensitive
   projection (improving factual separation), sharing mean vector ``c``.

Every transform exports to the exact ``float32`` ``.npz`` format expected by
:mod:`services.cpu.fingerprint.pca_itq` (``c`` shape ``(1024,)``, ``W`` shape ``(1024, 256)``)
and is verified bit-for-bit against both ``services.cpu.fingerprint.pca_itq.PCAITQ`` and
``shared.libs.claim_matcher.fingerprint.load_fit``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from services.cpu.fingerprint.pca_itq import PARAMS_PATH, PCAITQ, load_params  # noqa: E402
from shared.libs.claim_matcher.fingerprint import load_fit  # noqa: E402

from .encoder import HarrierEncoder, TextEncoder, encode_text_map, l2_normalize  # noqa: E402
from .loaders import (  # noqa: E402
    ClaimGroup,
    collect_unique_texts,
    load_claim_groups,
    load_embedding_matrix,
)
from .metrics import (  # noqa: E402
    aggregate_gap_results,
    compute_factual_gap,
    cosine_distance,
    format_float,
    hamming_distance,
)
from .probe_1_factual_gap import DEFAULT_FIXTURE, STAGE_NAMES, run_probe_1  # noqa: E402
from .probe_3_subspace_diagnostics import FullPCAFit, fit_full_pca  # noqa: E402


def _fit_itq_rotation(
    projected: np.ndarray,
    *,
    iters: int = 50,
    sample: int = 50000,
    seed: int = 42,
) -> np.ndarray:
    """Iterative Quantization (Gong & Lazebnik 2011) orthogonal rotation ``R`` of shape ``(b, b)``."""
    rng = np.random.RandomState(seed)
    n, b = projected.shape
    if n > sample:
        idx = rng.choice(n, sample, replace=False)
        V = np.asarray(projected[idx], dtype=np.float32)
    else:
        V = np.asarray(projected, dtype=np.float32)

    q, r = np.linalg.qr(rng.randn(b, b))
    diag_sign = np.sign(np.diag(r))
    diag_sign = np.where(diag_sign == 0, 1.0, diag_sign)
    R = (q * diag_sign).astype(np.float32)

    for _ in range(iters):
        Z = V @ R
        B = np.where(Z >= 0, 1.0, -1.0).astype(np.float32)
        U, _, Vt = np.linalg.svd(V.T @ B, full_matrices=False)
        R = (U @ Vt).astype(np.float32)
    return R


class BaseLinearTransform:
    """Base interface for unsupervised linear geometric transforms."""

    name: str = "base"

    def __init__(self, *, bits: int = 256, itq_iters: int = 50, itq_sample: int = 50000, seed: int = 42):
        self.bits = bits
        self.itq_iters = itq_iters
        self.itq_sample = itq_sample
        self.seed = seed
        self.c_: np.ndarray | None = None
        self.W_: np.ndarray | None = None
        self.pca_: FullPCAFit | None = None

    def _require_fitted(self) -> tuple[np.ndarray, np.ndarray]:
        if self.c_ is None or self.W_ is None:
            raise RuntimeError(f"{self.__class__.__name__} must be fitted before use.")
        return self.c_, self.W_

    def to_pca_itq_params(self) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(c, W)`` in contiguous ``float32`` compatible with ``PCAITQ``."""
        c, W = self._require_fitted()
        return np.ascontiguousarray(c, dtype=np.float32), np.ascontiguousarray(W, dtype=np.float32)

    def transform_continuous(self, X: np.ndarray) -> np.ndarray:
        """Continuous transformed representation (defaults to ``(X - c) @ W``)."""
        c, W = self._require_fitted()
        return (np.asarray(X, dtype=np.float32) - c) @ W

    def transform_bits(self, X: np.ndarray) -> np.ndarray:
        """Binary fingerprint bits ``((X - c) @ W) > 0`` in exact ``PCAITQ`` float32 arithmetic."""
        c, W = self._require_fitted()
        return ((np.asarray(X, dtype=np.float32) - c) @ W) > 0


class StandardPCAITQTransform(BaseLinearTransform):
    """Standard unsupervised PCA-ITQ (top ``bits`` principal components + ITQ rotation)."""

    name = "pca_itq"

    def fit(self, X: np.ndarray, *, pca: FullPCAFit | None = None) -> "StandardPCAITQTransform":
        X_arr = np.asarray(X, dtype=np.float32)
        fit = pca if pca is not None else fit_full_pca(X_arr)
        self.pca_ = fit
        if self.bits > fit.eigenvectors.shape[1]:
            raise ValueError(f"bits={self.bits} exceeds dimension {fit.eigenvectors.shape[1]}")

        c = fit.mean.astype(np.float32)
        W_pca = fit.eigenvectors[:, : self.bits].astype(np.float32)
        V = (X_arr - c) @ W_pca
        R = _fit_itq_rotation(V, iters=self.itq_iters, sample=self.itq_sample, seed=self.seed)
        self.c_ = np.ascontiguousarray(c, dtype=np.float32)
        self.W_ = np.ascontiguousarray(W_pca @ R, dtype=np.float32)
        return self


class AllButTheTopTransform(BaseLinearTransform):
    """All-but-the-Top (ABTT): center and remove top ``remove_top_k`` principal components."""

    name = "abtt"

    def __init__(
        self,
        *,
        remove_top_k: int = 10,
        bits: int = 256,
        itq_iters: int = 50,
        itq_sample: int = 50000,
        seed: int = 42,
    ):
        super().__init__(bits=bits, itq_iters=itq_iters, itq_sample=itq_sample, seed=seed)
        self.remove_top_k = remove_top_k
        self.name = f"abtt_k{remove_top_k}"
        self.top_components_: np.ndarray | None = None

    def fit(self, X: np.ndarray, *, pca: FullPCAFit | None = None) -> "AllButTheTopTransform":
        X_arr = np.asarray(X, dtype=np.float32)
        fit = pca if pca is not None else fit_full_pca(X_arr)
        self.pca_ = fit
        dim = fit.eigenvectors.shape[1]
        if self.remove_top_k < 0 or self.remove_top_k + self.bits > dim:
            raise ValueError(
                f"remove_top_k={self.remove_top_k} + bits={self.bits} exceeds dimension {dim}"
            )

        c = fit.mean.astype(np.float32)
        self.top_components_ = fit.eigenvectors[:, : self.remove_top_k].astype(np.float32)
        # Principal directions of the ABTT residual are PCs [k : k + bits], strictly orthogonal to top_k.
        W_sub = fit.eigenvectors[:, self.remove_top_k : self.remove_top_k + self.bits].astype(
            np.float32
        )
        V = (X_arr - c) @ W_sub
        R = _fit_itq_rotation(V, iters=self.itq_iters, sample=self.itq_sample, seed=self.seed)

        self.c_ = np.ascontiguousarray(c, dtype=np.float32)
        self.W_ = np.ascontiguousarray(W_sub @ R, dtype=np.float32)
        return self

    def transform_continuous(self, X: np.ndarray) -> np.ndarray:
        """Full-dimensional L2-normalized ABTT vectors ``normalize((X - c) - ((X - c) U) U^T)``."""
        c, _ = self._require_fitted()
        assert self.top_components_ is not None
        Y = np.asarray(X, dtype=np.float32) - c
        if self.remove_top_k > 0:
            Y = Y - (Y @ self.top_components_) @ self.top_components_.T
        return l2_normalize(Y)


class PCAWhiteningTransform(BaseLinearTransform):
    """PCA-Whitening: equalize component variance by ``(lambda + eps)^(-1/2)`` before ITQ."""

    name = "pca_whitening"

    def __init__(
        self,
        *,
        bits: int = 256,
        skip_top_k: int = 0,
        eps: float = 1e-5,
        itq_iters: int = 50,
        itq_sample: int = 50000,
        seed: int = 42,
    ):
        super().__init__(bits=bits, itq_iters=itq_iters, itq_sample=itq_sample, seed=seed)
        self.skip_top_k = skip_top_k
        self.eps = eps
        self.name = f"pca_whiten_k{skip_top_k}" if skip_top_k else "pca_whitening"
        self.M_white_: np.ndarray | None = None

    def fit(self, X: np.ndarray, *, pca: FullPCAFit | None = None) -> "PCAWhiteningTransform":
        X_arr = np.asarray(X, dtype=np.float32)
        fit = pca if pca is not None else fit_full_pca(X_arr)
        self.pca_ = fit
        dim = fit.eigenvectors.shape[1]
        if self.skip_top_k < 0 or self.skip_top_k + self.bits > dim:
            raise ValueError(
                f"skip_top_k={self.skip_top_k} + bits={self.bits} exceeds dimension {dim}"
            )

        sl = slice(self.skip_top_k, self.skip_top_k + self.bits)
        V_sub = fit.eigenvectors[:, sl]
        vals = fit.eigenvalues[sl]
        inv_sqrt = 1.0 / np.sqrt(np.maximum(vals, 0.0) + self.eps)
        M_white = (V_sub * inv_sqrt[None, :]).astype(np.float32)

        c = fit.mean.astype(np.float32)
        Z = (X_arr - c) @ M_white
        R = _fit_itq_rotation(Z, iters=self.itq_iters, sample=self.itq_sample, seed=self.seed)

        self.M_white_ = np.ascontiguousarray(M_white, dtype=np.float32)
        self.c_ = np.ascontiguousarray(c, dtype=np.float32)
        self.W_ = np.ascontiguousarray(M_white @ R, dtype=np.float32)
        return self

    def transform_continuous(self, X: np.ndarray) -> np.ndarray:
        """Continuous ``bits``-dim whitened embeddings ``(X - c) @ M_white``."""
        c, _ = self._require_fitted()
        assert self.M_white_ is not None
        return (np.asarray(X, dtype=np.float32) - c) @ self.M_white_


class ZCAWhiteningTransform(BaseLinearTransform):
    """Full-dimensional ZCA-Whitening ``V diag((lambda + eps)^-0.5) V^T`` + isotropic 256-bit ITQ."""

    name = "zca_whitening"

    def __init__(
        self,
        *,
        bits: int = 256,
        eps: float = 1e-4,
        itq_iters: int = 50,
        itq_sample: int = 50000,
        seed: int = 42,
    ):
        super().__init__(bits=bits, itq_iters=itq_iters, itq_sample=itq_sample, seed=seed)
        self.eps = eps
        self.M_zca_: np.ndarray | None = None

    def fit(self, X: np.ndarray, *, pca: FullPCAFit | None = None) -> "ZCAWhiteningTransform":
        X_arr = np.asarray(X, dtype=np.float32)
        fit = pca if pca is not None else fit_full_pca(X_arr)
        self.pca_ = fit
        dim = fit.eigenvectors.shape[1]
        if self.bits > dim:
            raise ValueError(f"bits={self.bits} exceeds dimension {dim}")

        inv_sqrt = 1.0 / np.sqrt(np.maximum(fit.eigenvalues, 0.0) + self.eps)
        M_zca = (fit.eigenvectors * inv_sqrt[None, :]) @ fit.eigenvectors.T
        M_zca32 = np.ascontiguousarray(M_zca, dtype=np.float32)

        # Isotropic orthonormal D x bits projection over the full ZCA-whitened space so head
        # and tail directions contribute equally to the 256-bit code, followed by ITQ rotation.
        rng = np.random.RandomState(self.seed)
        Q, r = np.linalg.qr(rng.randn(dim, self.bits), mode="reduced")
        diag_sign = np.sign(np.diag(r))
        Q = (Q * np.where(diag_sign == 0, 1.0, diag_sign)).astype(np.float32)

        c = fit.mean.astype(np.float32)
        M_proj = M_zca32 @ Q
        Z = (X_arr - c) @ M_proj
        R = _fit_itq_rotation(Z, iters=self.itq_iters, sample=self.itq_sample, seed=self.seed)

        self.M_zca_ = M_zca32
        self.c_ = np.ascontiguousarray(c, dtype=np.float32)
        self.W_ = np.ascontiguousarray(M_proj @ R, dtype=np.float32)
        return self

    def transform_continuous(self, X: np.ndarray) -> np.ndarray:
        """Full-dimensional ZCA-whitened vectors ``(X - c) @ M_zca``."""
        c, _ = self._require_fitted()
        assert self.M_zca_ is not None
        return (np.asarray(X, dtype=np.float32) - c) @ self.M_zca_


class DualSubspaceTransform(BaseLinearTransform):
    """Dual-Subspace 256-bit Projection: 128 retrieval bits + 128 factual-identity bits.

    Concatenates:
    - Bits ``[0 : retrieval_bits]``: Standard unsupervised PCA-ITQ on top ``retrieval_bits``
      PCs to preserve coarse topical / Step-1 candidate recall.
    - Bits ``[retrieval_bits : retrieval_bits + factual_bits]``: Fact-sensitive subspace
      controlled by ``factual_mode``:
      - ``"whitened_tail"``: PCA-whitened projection over PCs ``[abtt_k : abtt_k + factual_bits]``
        (removing dominant shared topical directions and equalizing mid/tail variance).
      - ``"tail_only"``: PCA-whitened projection starting after ``retrieval_bits``
        (``[retrieval_bits : retrieval_bits + factual_bits]``), strictly orthogonal to the
        retrieval subspace.
      - ``"zca"``: ZCA-whitened isotropic projection over all ``D`` dims.
      - ``"abtt"``: Unwhitened ABTT projection over PCs ``[abtt_k : abtt_k + factual_bits]``.

    Both subspaces share mean vector ``c = mu``, so the concatenated ``W = [W_ret | W_fact]``
    of shape ``(1024, 256)`` is a 100% drop-in ``pca_itq_params.npz`` replacement.
    """

    def __init__(
        self,
        *,
        retrieval_bits: int = 128,
        factual_bits: int = 128,
        factual_mode: str = "whitened_tail",
        abtt_k: int = 10,
        eps: float = 1e-4,
        itq_iters: int = 50,
        itq_sample: int = 50000,
        seed: int = 42,
    ):
        super().__init__(
            bits=retrieval_bits + factual_bits,
            itq_iters=itq_iters,
            itq_sample=itq_sample,
            seed=seed,
        )
        self.retrieval_bits = retrieval_bits
        self.factual_bits = factual_bits
        self.factual_mode = factual_mode
        self.abtt_k = abtt_k
        self.eps = eps
        self.name = f"dual_{retrieval_bits}ret_{factual_bits}{factual_mode}"
        self.W_retrieval_: np.ndarray | None = None
        self.W_factual_: np.ndarray | None = None

    def fit(self, X: np.ndarray, *, pca: FullPCAFit | None = None) -> "DualSubspaceTransform":
        X_arr = np.asarray(X, dtype=np.float32)
        fit = pca if pca is not None else fit_full_pca(X_arr)
        self.pca_ = fit

        # Subspace 1: Standard unsupervised PCA-ITQ for Step-1 retrieval recall
        ret_tf = StandardPCAITQTransform(
            bits=self.retrieval_bits,
            itq_iters=self.itq_iters,
            itq_sample=self.itq_sample,
            seed=self.seed,
        ).fit(X_arr, pca=fit)
        c, W_ret = ret_tf.to_pca_itq_params()

        # Subspace 2: Fact-sensitive projection
        if self.factual_mode == "whitened_tail":
            fact_tf = PCAWhiteningTransform(
                bits=self.factual_bits,
                skip_top_k=self.abtt_k,
                eps=self.eps,
                itq_iters=self.itq_iters,
                itq_sample=self.itq_sample,
                seed=self.seed + 1000,
            ).fit(X_arr, pca=fit)
            _, W_fact = fact_tf.to_pca_itq_params()
        elif self.factual_mode == "tail_only":
            fact_tf = PCAWhiteningTransform(
                bits=self.factual_bits,
                skip_top_k=self.retrieval_bits,
                eps=self.eps,
                itq_iters=self.itq_iters,
                itq_sample=self.itq_sample,
                seed=self.seed + 1000,
            ).fit(X_arr, pca=fit)
            _, W_fact = fact_tf.to_pca_itq_params()
        elif self.factual_mode == "zca":
            fact_tf = ZCAWhiteningTransform(
                bits=self.factual_bits,
                eps=self.eps,
                itq_iters=self.itq_iters,
                itq_sample=self.itq_sample,
                seed=self.seed + 1000,
            ).fit(X_arr, pca=fit)
            _, W_fact = fact_tf.to_pca_itq_params()
        elif self.factual_mode == "abtt":
            fact_tf = AllButTheTopTransform(
                remove_top_k=self.abtt_k,
                bits=self.factual_bits,
                itq_iters=self.itq_iters,
                itq_sample=self.itq_sample,
                seed=self.seed + 1000,
            ).fit(X_arr, pca=fit)
            _, W_fact = fact_tf.to_pca_itq_params()
        else:
            raise ValueError(f"Unsupported factual_mode: {self.factual_mode!r}")

        self.W_retrieval_ = np.ascontiguousarray(W_ret, dtype=np.float32)
        self.W_factual_ = np.ascontiguousarray(W_fact, dtype=np.float32)
        self.c_ = np.ascontiguousarray(c, dtype=np.float32)
        self.W_ = np.ascontiguousarray(np.concatenate([W_ret, W_fact], axis=1), dtype=np.float32)
        return self

    def split_hamming_distances(
        self,
        bits_a: np.ndarray,
        bits_b: np.ndarray,
    ) -> dict[str, np.ndarray | float]:
        """Compute normalized Hamming distances on retrieval, factual, and full bit slices."""
        r = self.retrieval_bits
        total = self.retrieval_bits + self.factual_bits
        return {
            "retrieval_slice": hamming_distance(bits_a, bits_b, normalized=True, bit_slice=slice(0, r)),
            "factual_slice": hamming_distance(bits_a, bits_b, normalized=True, bit_slice=slice(r, total)),
            "full_code": hamming_distance(bits_a, bits_b, normalized=True),
        }


# ── Drop-in .npz export & PCAITQ compatibility verification ──────────────────


def export_pca_itq_npz(
    path: str | Path,
    c: np.ndarray,
    W: np.ndarray,
    *,
    expected_dim: int = 1024,
    expected_bits: int = 256,
) -> str:
    """Save ``(c, W)`` in the exact ``float32`` ``.npz`` format expected by ``pca_itq.py``.

    Validates shapes ``(expected_dim,)`` and ``(expected_dim, expected_bits)``, rejects
    non-finite values, writes keys ``"c"`` and ``"W"`` in ``float32``, and returns the
    16-char SHA-256 ``FIT_ID`` matching :mod:`services.cpu.fingerprint.pca_itq`.
    """
    c_arr = np.ascontiguousarray(np.asarray(c, dtype=np.float32))
    W_arr = np.ascontiguousarray(np.asarray(W, dtype=np.float32))

    if c_arr.shape != (expected_dim,):
        raise ValueError(f"Expected c shape ({expected_dim},), got {c_arr.shape}")
    if W_arr.shape != (expected_dim, expected_bits):
        raise ValueError(
            f"Expected W shape ({expected_dim}, {expected_bits}), got {W_arr.shape}"
        )
    if not np.all(np.isfinite(c_arr)) or not np.all(np.isfinite(W_arr)):
        raise ValueError("Cannot export non-finite values in c or W")

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, c=c_arr, W=W_arr)
    return hashlib.sha256(out.read_bytes()).hexdigest()[:16]


def verify_pca_itq_compatibility(
    npz_path: str | Path,
    sample_embeddings: np.ndarray,
    *,
    hash_size: int = 256,
) -> dict[str, Any]:
    """Verify bit-for-bit compatibility of an exported ``.npz`` with production ``PCAITQ``.

    Checks both:
    - ``services.cpu.fingerprint.pca_itq.load_params`` + ``PCAITQ``
    - ``shared.libs.claim_matcher.fingerprint.load_fit``
    """
    p = Path(npz_path)
    raw_bytes = p.read_bytes()
    c, W = load_params(p)
    X = np.asarray(sample_embeddings, dtype=np.float32)

    prod_fp = PCAITQ(hash_size=hash_size, seed=42, params=(c, W))
    matcher_fp, matcher_fit_id = load_fit(raw_bytes, bits=hash_size)

    expected_bits = ((X - c) @ W) > 0
    prod_bits = prod_fp.bits(X)
    matcher_bits = matcher_fp.bits(X)

    if not np.array_equal(prod_bits, expected_bits):
        raise AssertionError("PCAITQ.bits() does not match ((X - c) @ W) > 0")
    if not np.array_equal(prod_bits, matcher_bits):
        raise AssertionError("services.cpu.fingerprint.PCAITQ and claim_matcher.PCAITQ disagree")

    fp_ints = prod_fp.fp_int(X)
    fp_hexes = prod_fp.fp_hex(X)
    expected_hex_len = hash_size // 4
    if any(len(h) != expected_hex_len for h in fp_hexes):
        raise AssertionError(f"Expected {expected_hex_len}-char hex codes")

    bit_rates = prod_bits.mean(axis=0)
    return {
        "fit_id": matcher_fit_id,
        "c_shape": tuple(c.shape),
        "W_shape": tuple(W.shape),
        "c_dtype": str(c.dtype),
        "W_dtype": str(W.dtype),
        "n_samples_checked": int(X.shape[0]),
        "bit_exact_match": True,
        "min_bit_rate": float(bit_rates.min()),
        "max_bit_rate": float(bit_rates.max()),
        "mean_bit_rate": float(bit_rates.mean()),
        "sample_hex_0": fp_hexes[0] if fp_hexes else "",
        "sample_int_0_bits": int(fp_ints[0]).bit_length() if fp_ints else 0,
    }


# ── Comparative evaluation across baselines (gap + Step-1 recall proxy) ─────


def _step1_recall_at_k(
    groups: Sequence[ClaimGroup],
    vec_map: Mapping[str, np.ndarray],
    c: np.ndarray,
    W: np.ndarray,
    *,
    distractor_vecs: np.ndarray | None = None,
    bit_slice: slice | None = None,
    k: int = 1,
) -> float:
    """Measure Step-1 candidate recall@k for retrieving each variant's true source claim.

    Pool consists of all group source claims plus optional background ``distractor_vecs``.
    Queries are all Consensus and Conflict variants (since Step 1 must retrieve the source
    claim for *both* Consensus paraphrases and Conflict contradictions).
    """
    sl = bit_slice if bit_slice is not None else slice(None)
    source_texts = [g.source_text for g in groups]
    src_mat = np.stack([vec_map[t] for t in source_texts], axis=0).astype(np.float32)
    pool = (
        np.vstack([src_mat, distractor_vecs.astype(np.float32)])
        if distractor_vecs is not None and distractor_vecs.size > 0
        else src_mat
    )
    # Binary codes as float32 so Hamming distance is one matrix product per query chunk:
    # d(a, b) = |a| + |b| - 2 a.b. Exact for <= 2^24 bits, which covers the 256-bit codes.
    pool_bits = (((pool - c) @ W) > 0)[:, sl].astype(np.float32)
    pool_ones = pool_bits.sum(axis=1)

    q_texts: list[str] = []
    q_src: list[int] = []
    for src_idx, group in enumerate(groups):
        for v in list(group.consensus) + list(group.conflicts):
            q_texts.append(v.text)
            q_src.append(src_idx)
    if not q_texts:
        return math.nan

    q_src_arr = np.asarray(q_src, dtype=np.int64)
    q_mat = np.stack([vec_map[t] for t in q_texts], axis=0).astype(np.float32)
    q_bits = (((q_mat - c) @ W) > 0)[:, sl].astype(np.float32)

    hits = 0
    chunk = 2048
    for start in range(0, len(q_texts), chunk):
        qb = q_bits[start : start + chunk]
        dists = qb.sum(axis=1)[:, None] + pool_ones[None, :] - 2.0 * (qb @ pool_bits.T)
        true_d = dists[np.arange(len(qb)), q_src_arr[start : start + chunk]]
        # Rank = 1 + number of candidates strictly closer than the true source (ties resolved
        # in the source's favour, matching the previous implementation).
        ranks = np.sum(dists < true_d[:, None], axis=1) + 1
        hits += int(np.sum(ranks <= k))
    return float(hits / len(q_texts))


@dataclass
class TransformBenchmarkRow:
    """Comparative metrics for one geometric transform baseline."""

    transform_name: str
    cont_sep_rate_all: float
    cont_mean_gap_all: float
    cont_mean_gap_surface: float
    bin_sep_rate_all: float
    bin_mean_gap_all: float
    bin_mean_gap_surface: float
    bin_mean_gap_context: float
    step1_recall_at_1_full: float
    step1_recall_at_1_ret128: float
    factual_slice_mean_gap_all: float


def benchmark_transforms(
    groups: Sequence[ClaimGroup],
    corpus_embeddings: np.ndarray,
    *,
    vectors_by_text: Mapping[str, np.ndarray] | None = None,
    encoder: TextEncoder | None = None,
    prod_params_path: str | Path | None = PARAMS_PATH,
    bits: int = 256,
    abtt_k: int = 10,
    seed: int = 42,
    distractor_vecs: np.ndarray | None = None,
) -> tuple[list[TransformBenchmarkRow], dict[str, BaseLinearTransform]]:
    """Fit and benchmark all zero-training geometric baselines on ``groups``."""
    if vectors_by_text is None:
        enc = encoder if encoder is not None else HarrierEncoder()
        vec_map = encode_text_map(enc, collect_unique_texts(groups))
    else:
        vec_map = {k: np.asarray(v, dtype=np.float32) for k, v in vectors_by_text.items()}

    corpus_mat = np.asarray(corpus_embeddings, dtype=np.float32)
    pca_fit = fit_full_pca(corpus_mat)
    half_bits = bits // 2

    fitted: dict[str, BaseLinearTransform] = {}
    candidates: list[BaseLinearTransform] = [
        StandardPCAITQTransform(bits=bits, seed=seed),
        AllButTheTopTransform(remove_top_k=abtt_k, bits=bits, seed=seed),
        PCAWhiteningTransform(bits=bits, skip_top_k=0, eps=1e-4, seed=seed),
        ZCAWhiteningTransform(bits=bits, eps=1e-4, seed=seed),
        DualSubspaceTransform(
            retrieval_bits=half_bits,
            factual_bits=bits - half_bits,
            factual_mode="whitened_tail",
            abtt_k=abtt_k,
            eps=1e-4,
            seed=seed,
        ),
        DualSubspaceTransform(
            retrieval_bits=half_bits,
            factual_bits=bits - half_bits,
            factual_mode="tail_only",
            eps=1e-4,
            seed=seed,
        ),
    ]

    rows: list[TransformBenchmarkRow] = []

    # Optional shipped production pca_itq_params.npz reference row
    if prod_params_path is not None and Path(prod_params_path).exists():
        c_prod, W_prod = load_params(Path(prod_params_path))
        if c_prod.shape[0] == corpus_mat.shape[1] and W_prod.shape[1] == bits:
            rep = run_probe_1(groups, vectors_by_text=vec_map, params=(c_prod, W_prod))
            r1 = _step1_recall_at_k(groups, vec_map, c_prod, W_prod, distractor_vecs=distractor_vecs, k=1)
            rows.append(
                TransformBenchmarkRow(
                    transform_name="prod_pca_itq_npz",
                    cont_sep_rate_all=float(rep.stage_summary[STAGE_NAMES[1]]["all"]["separable_rate"]),
                    cont_mean_gap_all=float(rep.stage_summary[STAGE_NAMES[1]]["all"]["mean_gap"]),
                    cont_mean_gap_surface=float(rep.stage_summary[STAGE_NAMES[1]]["surface"]["mean_gap"]),
                    bin_sep_rate_all=float(rep.stage_summary[STAGE_NAMES[2]]["all"]["separable_rate"]),
                    bin_mean_gap_all=float(rep.stage_summary[STAGE_NAMES[2]]["all"]["mean_gap"]),
                    bin_mean_gap_surface=float(rep.stage_summary[STAGE_NAMES[2]]["surface"]["mean_gap"]),
                    bin_mean_gap_context=float(rep.stage_summary[STAGE_NAMES[2]]["context"]["mean_gap"]),
                    step1_recall_at_1_full=r1,
                    step1_recall_at_1_ret128=math.nan,
                    factual_slice_mean_gap_all=math.nan,
                )
            )

    for tf in candidates:
        tf.fit(corpus_mat, pca=pca_fit)
        fitted[tf.name] = tf
        c, W = tf.to_pca_itq_params()

        # Evaluate continuous space directly via tf.transform_continuous
        cont_gaps_all = []
        cont_gaps_surf = []
        fact_slice_gaps_all = []
        for g in groups:
            t_c = tf.transform_continuous(vec_map[g.source_text][None, :])[0]
            cons_c = tf.transform_continuous(np.stack([vec_map[v.text] for v in g.consensus], axis=0))
            conf_c = tf.transform_continuous(np.stack([vec_map[v.text] for v in g.conflicts], axis=0))
            d_in = np.asarray(cosine_distance(cons_c, t_c), dtype=np.float64)
            d_out = np.asarray(cosine_distance(conf_c, t_c), dtype=np.float64)
            cont_gaps_all.append(compute_factual_gap(d_in, d_out))
            if g.surface_consensus:
                surf_c = tf.transform_continuous(
                    np.stack([vec_map[v.text] for v in g.surface_consensus], axis=0)
                )
                d_surf = np.asarray(cosine_distance(surf_c, t_c), dtype=np.float64)
                cont_gaps_surf.append(compute_factual_gap(d_surf, d_out))

            if isinstance(tf, DualSubspaceTransform):
                t_b = tf.transform_bits(vec_map[g.source_text][None, :])[0]
                cons_b = tf.transform_bits(np.stack([vec_map[v.text] for v in g.consensus], axis=0))
                conf_b = tf.transform_bits(np.stack([vec_map[v.text] for v in g.conflicts], axis=0))
                sl = slice(tf.retrieval_bits, tf.retrieval_bits + tf.factual_bits)
                df_in = np.asarray(hamming_distance(cons_b, t_b, normalized=True, bit_slice=sl))
                df_out = np.asarray(hamming_distance(conf_b, t_b, normalized=True, bit_slice=sl))
                fact_slice_gaps_all.append(compute_factual_gap(df_in, df_out))

        cont_agg_all = aggregate_gap_results(cont_gaps_all)
        cont_agg_surf = aggregate_gap_results(cont_gaps_surf)
        rep = run_probe_1(groups, vectors_by_text=vec_map, params=(c, W))
        r1_full = _step1_recall_at_k(groups, vec_map, c, W, distractor_vecs=distractor_vecs, k=1)

        if isinstance(tf, DualSubspaceTransform):
            r1_ret = _step1_recall_at_k(
                groups,
                vec_map,
                c,
                W,
                distractor_vecs=distractor_vecs,
                bit_slice=slice(0, tf.retrieval_bits),
                k=1,
            )
            fact_slice_mean = float(aggregate_gap_results(fact_slice_gaps_all)["mean_gap"])
        else:
            r1_ret = math.nan
            fact_slice_mean = math.nan

        rows.append(
            TransformBenchmarkRow(
                transform_name=tf.name,
                cont_sep_rate_all=float(cont_agg_all["separable_rate"]),
                cont_mean_gap_all=float(cont_agg_all["mean_gap"]),
                cont_mean_gap_surface=float(cont_agg_surf["mean_gap"]),
                bin_sep_rate_all=float(rep.stage_summary[STAGE_NAMES[2]]["all"]["separable_rate"]),
                bin_mean_gap_all=float(rep.stage_summary[STAGE_NAMES[2]]["all"]["mean_gap"]),
                bin_mean_gap_surface=float(rep.stage_summary[STAGE_NAMES[2]]["surface"]["mean_gap"]),
                bin_mean_gap_context=float(rep.stage_summary[STAGE_NAMES[2]]["context"]["mean_gap"]),
                step1_recall_at_1_full=r1_full,
                step1_recall_at_1_ret128=r1_ret,
                factual_slice_mean_gap_all=fact_slice_mean,
            )
        )

    return rows, fitted


def render_transforms_markdown(rows: Sequence[TransformBenchmarkRow]) -> str:
    """Render comparative geometric baseline results as Markdown."""
    lines = [
        "# Unsupervised Geometric Baselines & Dual-Subspace Comparison",
        "",
        "| Transform | Cont Sep Rate | Cont Mean g (all) | Cont Mean g (surf) | 256-bit Sep Rate | 256-bit Mean g (all) | 256-bit Mean g (surf) | 256-bit Mean g (ctx) | Step-1 R@1 (full) | Step-1 R@1 (ret128) | Fact-128 Mean g |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        lines.append(
            f"| `{r.transform_name}` | {format_float(r.cont_sep_rate_all, 3)} | "
            f"{format_float(r.cont_mean_gap_all)} | {format_float(r.cont_mean_gap_surface)} | "
            f"{format_float(r.bin_sep_rate_all, 3)} | {format_float(r.bin_mean_gap_all)} | "
            f"{format_float(r.bin_mean_gap_surface)} | {format_float(r.bin_mean_gap_context)} | "
            f"{format_float(r.step1_recall_at_1_full, 3)} | "
            f"{format_float(r.step1_recall_at_1_ret128, 3)} | "
            f"{format_float(r.factual_slice_mean_gap_all)} |"
        )
    lines.append("")
    return "\n".join(lines)


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", default=str(DEFAULT_FIXTURE))
    p.add_argument(
        "--format",
        default="auto",
        choices=("auto", "curated", "pilot_csv", "jsonl", "class4"),
    )
    p.add_argument("--max-groups", type=int, default=None)
    p.add_argument(
        "--corpus-embeddings",
        required=True,
        help="Local or S3 .npy (or EmbedService .json) matrix of corpus Harrier vectors used to fit transforms.",
    )
    p.add_argument("--max-corpus-rows", type=int, default=50000)
    p.add_argument("--abtt-k", type=int, default=10)
    p.add_argument("--export-transform", default=None, help="Optional transform name to export as drop-in .npz.")
    p.add_argument(
        "--export-path",
        default="experiments/factual_geometry/results/transforms/exported_params.npz",
        help="Destination path for exported drop-in .npz (never overwrites production pca_itq_params.npz).",
    )
    p.add_argument("--device", default=None)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--cache-dir", default=None)
    p.add_argument(
        "--output-dir",
        default="experiments/factual_geometry/results/transforms",
    )
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    groups = load_claim_groups(args.dataset, dataset_format=args.format, max_groups=args.max_groups)
    corpus = load_embedding_matrix(args.corpus_embeddings, max_rows=args.max_corpus_rows)
    encoder = HarrierEncoder(
        device=args.device,
        batch_size=args.batch_size,
        cache_dir=args.cache_dir,
    )
    rows, fitted = benchmark_transforms(
        groups,
        corpus,
        encoder=encoder,
        abtt_k=args.abtt_k,
    )

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    csv_path = out / "transforms_benchmark.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        dict_rows = [r.__dict__ for r in rows]
        writer = csv.DictWriter(f, fieldnames=list(dict_rows[0].keys()))
        writer.writeheader()
        writer.writerows(dict_rows)
    md = render_transforms_markdown(rows)
    (out / "transforms_report.md").write_text(md, encoding="utf-8")
    print(md)

    if args.export_transform:
        if args.export_transform not in fitted:
            raise ValueError(
                f"Unknown transform {args.export_transform!r}; available: {sorted(fitted)}"
            )
        if Path(args.export_path).resolve() == PARAMS_PATH.resolve():
            raise ValueError("Refusing to overwrite production pca_itq_params.npz!")
        c, W = fitted[args.export_transform].to_pca_itq_params()
        fit_id = export_pca_itq_npz(args.export_path, c, W)
        check = verify_pca_itq_compatibility(args.export_path, corpus[: min(64, len(corpus))])
        print(f"Exported {args.export_transform} to {args.export_path} (FIT_ID={fit_id}): {check}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
