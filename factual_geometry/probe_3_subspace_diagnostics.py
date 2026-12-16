"""Probe 3: Tail-Variance Energy & Context-vs-Fact Subspace Orthogonality.

Two complementary geometric diagnostics in raw ``1024d`` Harrier space:

1. **Tail-Variance Energy**: Fits a full ``D``-dimensional (1024-dim) PCA eigenbasis on a
   corpus sample of Harrier vectors and decomposes each difference vector
   ``Delta = phi(x') - phi(x)`` into energy captured by PCs ``1..K`` (retained by PCA-ITQ,
   default ``K=256``) versus PCs ``K+1..D`` (discarded tail, default ``257..1024``).
   By Parseval's identity on an orthonormal eigenbasis, ``E_head + E_tail == 1.0`` for
   every nonzero difference vector. Also measures energy inside the orthonormal span of
   the shipped production ``W`` matrix from ``pca_itq_params.npz``.
2. **Context vs. Fact Orthogonality**: For source claims possessing both a context-enriched
   Consensus rewrite (``v_ctx = phi(x_ctx) - phi(t)``) and a minimal Conflict mutation
   (``v_mut = phi(x_mut) - phi(t)``), computes cosine similarity, signed angle ``theta``
   (degrees in ``[0, 180]``), and acute subspace angle (degrees in ``[0, 90]``) to test
   whether Harrier encodes study context and factual changes along separable directions.
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from services.cpu.fingerprint.pca_itq import PARAMS_PATH, load_params  # noqa: E402

from .encoder import HarrierEncoder, TextEncoder, encode_text_map  # noqa: E402
from .loaders import (  # noqa: E402
    CANONICAL_CONFLICT_TYPES,
    ClaimGroup,
    collect_unique_texts,
    load_claim_groups,
    load_embedding_matrix,
)
from .metrics import format_float, vector_angle_degrees  # noqa: E402
from .probe_1_factual_gap import DEFAULT_FIXTURE  # noqa: E402


@dataclass(frozen=True)
class FullPCAFit:
    """Full orthonormal PCA eigenbasis fitted on centered corpus embeddings."""

    mean: np.ndarray  # (D,) float64
    eigenvalues: np.ndarray  # (D,) float64 descending
    eigenvectors: np.ndarray  # (D, D) float64 orthonormal columns
    n_samples: int

    def variance_explained_ratio(self, k: int = 256) -> float:
        total = float(np.sum(np.maximum(self.eigenvalues, 0.0)))
        if total <= 0.0:
            return math.nan
        return float(np.sum(np.maximum(self.eigenvalues[:k], 0.0)) / total)


def fit_full_pca(corpus_embeddings: np.ndarray) -> FullPCAFit:
    """Fit an exact full-rank ``D x D`` orthonormal PCA eigenbasis in ``float64``."""
    X = np.asarray(corpus_embeddings, dtype=np.float64)
    if X.ndim != 2 or X.shape[0] < 2:
        raise ValueError(f"Expected 2-D matrix with >= 2 rows, got shape {X.shape}")
    mean = X.mean(axis=0)
    Xc = X - mean
    cov = (Xc.T @ Xc) / float(X.shape[0])
    # Symmetric eigendecomposition guarantees full orthonormal basis even when n < D.
    vals, vecs = np.linalg.eigh(cov)
    order = np.argsort(vals)[::-1]
    vals = np.maximum(vals[order], 0.0)
    vecs = vecs[:, order]
    return FullPCAFit(mean=mean, eigenvalues=vals, eigenvectors=vecs, n_samples=X.shape[0])


def difference_energy_split(
    deltas: np.ndarray,
    eigenvectors: np.ndarray,
    *,
    head_dims: int = 256,
    eps: float = 1e-18,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-vector ``(total_energy, head_fraction, tail_fraction)`` along PCA eigenbasis.

    Parameters
    ----------
    deltas:
        Array of difference vectors ``(n, D)``.
    eigenvectors:
        Full orthonormal basis ``(D, D)`` ordered by descending eigenvalue.
    head_dims:
        Number of leading principal components retained (default ``256``).
    """
    D_mat = np.asarray(deltas, dtype=np.float64)
    if D_mat.ndim == 1:
        D_mat = D_mat[None, :]
    V = np.asarray(eigenvectors, dtype=np.float64)
    if D_mat.shape[1] != V.shape[0]:
        raise ValueError(f"Dimension mismatch: deltas {D_mat.shape[1]} vs basis {V.shape[0]}")
    if not (0 <= head_dims <= V.shape[1]):
        raise ValueError(f"head_dims={head_dims} out of bounds for D={V.shape[1]}")

    coeffs = D_mat @ V  # (n, D)
    sq = coeffs * coeffs
    total = np.sum(sq, axis=1)
    head = np.sum(sq[:, :head_dims], axis=1)
    tail = np.sum(sq[:, head_dims:], axis=1)

    valid = total > eps
    head_frac = np.where(valid, head / np.where(valid, total, 1.0), np.nan)
    tail_frac = np.where(valid, tail / np.where(valid, total, 1.0), np.nan)
    return total, head_frac, tail_frac


def subspace_energy_fraction(
    deltas: np.ndarray,
    projection_matrix: np.ndarray,
    *,
    eps: float = 1e-18,
) -> np.ndarray:
    """Fraction of ``||Delta||^2`` lying inside the column span of ``projection_matrix``."""
    D_mat = np.asarray(deltas, dtype=np.float64)
    if D_mat.ndim == 1:
        D_mat = D_mat[None, :]
    W = np.asarray(projection_matrix, dtype=np.float64)
    Q, _ = np.linalg.qr(W, mode="reduced")  # Orthonormal basis for col(W)
    proj = D_mat @ Q
    e_sub = np.sum(proj * proj, axis=1)
    e_tot = np.sum(D_mat * D_mat, axis=1)
    valid = e_tot > eps
    return np.where(valid, e_sub / np.where(valid, e_tot, 1.0), np.nan)


@dataclass
class Probe3Report:
    """Structured output of Probe 3."""

    head_dims: int
    embedding_dim: int
    corpus_pca_samples: int
    corpus_head_variance_ratio: float
    energy_rows: list[dict[str, Any]]
    energy_summary: list[dict[str, Any]]
    angle_rows: list[dict[str, Any]]
    angle_summary: list[dict[str, Any]]


def run_probe_3(
    groups: Sequence[ClaimGroup],
    *,
    corpus_embeddings: np.ndarray | None = None,
    encoder: TextEncoder | None = None,
    vectors_by_text: Mapping[str, np.ndarray] | None = None,
    params: tuple[np.ndarray, np.ndarray] | None = None,
    params_path: str | Path | None = PARAMS_PATH,
    head_dims: int = 256,
    prompt: str | None = None,
) -> Probe3Report:
    """Run Probe 3 tail-variance energy and context-vs-fact orthogonality diagnostics."""
    if vectors_by_text is None:
        enc = encoder if encoder is not None else HarrierEncoder()
        vec_map = encode_text_map(enc, collect_unique_texts(groups), prompt=prompt)
    else:
        vec_map = {k: np.asarray(v, dtype=np.float32) for k, v in vectors_by_text.items()}

    if corpus_embeddings is None:
        corpus_mat = np.stack(list(vec_map.values()), axis=0)
    else:
        corpus_mat = np.asarray(corpus_embeddings, dtype=np.float32)

    pca_fit = fit_full_pca(corpus_mat)
    dim = int(pca_fit.eigenvectors.shape[0])
    k = min(head_dims, dim)

    prod_W: np.ndarray | None = None
    if params is not None:
        prod_W = np.asarray(params[1], dtype=np.float64)
    elif params_path is not None and Path(params_path).exists():
        _, w_loaded = load_params(Path(params_path))
        if w_loaded.shape[0] == dim:
            prod_W = np.asarray(w_loaded, dtype=np.float64)

    # 1. Tail-variance energy on Delta = phi(x') - phi(t)
    delta_meta: list[dict[str, Any]] = []
    delta_vecs: list[np.ndarray] = []

    for group in groups:
        t_vec = vec_map[group.source_text].astype(np.float64)
        for v in group.consensus:
            category = f"Consensus ({v.consensus_subtype or 'surface'})"
            delta_meta.append(
                {
                    "seed_id": group.seed_id,
                    "variant_id": v.variant_id,
                    "role": "consensus",
                    "category": category,
                }
            )
            delta_vecs.append(vec_map[v.text].astype(np.float64) - t_vec)
        for v in group.conflicts:
            category = f"Conflict: {v.conflict_type or 'Unknown'}"
            delta_meta.append(
                {
                    "seed_id": group.seed_id,
                    "variant_id": v.variant_id,
                    "role": "conflict",
                    "category": category,
                }
            )
            delta_vecs.append(vec_map[v.text].astype(np.float64) - t_vec)

    energy_rows: list[dict[str, Any]] = []
    if delta_vecs:
        D_mat = np.stack(delta_vecs, axis=0)
        e_tot, e_head, e_tail = difference_energy_split(D_mat, pca_fit.eigenvectors, head_dims=k)
        prod_sub = (
            subspace_energy_fraction(D_mat, prod_W)
            if prod_W is not None
            else np.full((D_mat.shape[0],), np.nan)
        )
        for meta, tot, hf, tf, ps in zip(delta_meta, e_tot, e_head, e_tail, prod_sub):
            energy_rows.append(
                {
                    **meta,
                    "delta_l2_norm": float(math.sqrt(max(float(tot), 0.0))),
                    "head_energy_frac": float(hf),
                    "tail_energy_frac": float(tf),
                    "prod_W_energy_frac": float(ps),
                }
            )

    # Aggregate energy by category in canonical order
    cat_order = [
        "Consensus (surface)",
        "Consensus (context)",
        *[f"Conflict: {ct}" for ct in CANONICAL_CONFLICT_TYPES],
    ]
    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in energy_rows:
        by_cat[str(row["category"])].append(row)

    ordered_cats = [c for c in cat_order if c in by_cat] + [
        c for c in sorted(by_cat) if c not in cat_order
    ]
    energy_summary: list[dict[str, Any]] = []
    for cat in ordered_cats:
        items = by_cat[cat]
        h_vals = [r["head_energy_frac"] for r in items if math.isfinite(r["head_energy_frac"])]
        t_vals = [r["tail_energy_frac"] for r in items if math.isfinite(r["tail_energy_frac"])]
        p_vals = [r["prod_W_energy_frac"] for r in items if math.isfinite(r["prod_W_energy_frac"])]
        n_vals = [r["delta_l2_norm"] for r in items if math.isfinite(r["delta_l2_norm"])]
        energy_summary.append(
            {
                "category": cat,
                "count": len(items),
                "mean_delta_norm": float(np.mean(n_vals)) if n_vals else math.nan,
                "mean_head_energy_pct": float(100.0 * np.mean(h_vals)) if h_vals else math.nan,
                "mean_tail_energy_pct": float(100.0 * np.mean(t_vals)) if t_vals else math.nan,
                "median_tail_energy_pct": float(100.0 * np.median(t_vals)) if t_vals else math.nan,
                "mean_prod_W_energy_pct": float(100.0 * np.mean(p_vals)) if p_vals else math.nan,
            }
        )

    # 2. Context vs. Fact Orthogonality: angle theta between v_ctx and v_mut
    angle_rows: list[dict[str, Any]] = []
    for group in groups:
        if not group.context_consensus or not group.conflicts:
            continue
        t_vec = vec_map[group.source_text].astype(np.float64)
        for ctx_v in group.context_consensus:
            v_ctx = vec_map[ctx_v.text].astype(np.float64) - t_vec
            for mut_v in group.conflicts:
                v_mut = vec_map[mut_v.text].astype(np.float64) - t_vec
                cos_val, angle_deg, acute_deg = vector_angle_degrees(v_ctx, v_mut)
                angle_rows.append(
                    {
                        "seed_id": group.seed_id,
                        "context_variant_id": ctx_v.variant_id,
                        "conflict_variant_id": mut_v.variant_id,
                        "conflict_type": mut_v.conflict_type or "Unknown",
                        "cosine_similarity": cos_val,
                        "angle_deg": angle_deg,
                        "acute_angle_deg": acute_deg,
                    }
                )

    angle_buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in angle_rows:
        angle_buckets["ALL"].append(row)
        angle_buckets[str(row["conflict_type"])].append(row)

    angle_order = ["ALL"] + [t for t in CANONICAL_CONFLICT_TYPES if t in angle_buckets] + [
        t for t in sorted(angle_buckets) if t not in CANONICAL_CONFLICT_TYPES and t != "ALL"
    ]
    angle_summary: list[dict[str, Any]] = []
    for key in angle_order:
        if key not in angle_buckets:
            continue
        items = angle_buckets[key]
        angs = [r["angle_deg"] for r in items if math.isfinite(r["angle_deg"])]
        acutes = [r["acute_angle_deg"] for r in items if math.isfinite(r["acute_angle_deg"])]
        cosines = [r["cosine_similarity"] for r in items if math.isfinite(r["cosine_similarity"])]
        angle_summary.append(
            {
                "conflict_type": key,
                "n_pairs": len(items),
                "mean_cosine": float(np.mean(cosines)) if cosines else math.nan,
                "mean_angle_deg": float(np.mean(angs)) if angs else math.nan,
                "median_angle_deg": float(np.median(angs)) if angs else math.nan,
                "mean_acute_angle_deg": float(np.mean(acutes)) if acutes else math.nan,
            }
        )

    return Probe3Report(
        head_dims=k,
        embedding_dim=dim,
        corpus_pca_samples=pca_fit.n_samples,
        corpus_head_variance_ratio=pca_fit.variance_explained_ratio(k),
        energy_rows=energy_rows,
        energy_summary=energy_summary,
        angle_rows=angle_rows,
        angle_summary=angle_summary,
    )


def render_probe_3_markdown(report: Probe3Report) -> str:
    """Render Probe 3 tail-variance energy and orthogonality summaries as Markdown."""
    lines: list[str] = [
        "# Probe 3: Tail-Variance Energy & Subspace Orthogonality",
        "",
        f"- Corpus PCA fit: **{report.corpus_pca_samples}** vectors, dim **{report.embedding_dim}**, "
        f"top **{report.head_dims}** PCs retain **{100.0 * report.corpus_head_variance_ratio:.2f}%** of corpus variance.",
        "",
        f"## 1. Difference-Vector Energy Split (PCs 1-{report.head_dims} vs. PCs {report.head_dims + 1}-{report.embedding_dim})",
        "",
        f"| Category | N | Mean ||Delta|| | PCs 1-{report.head_dims} (%) | PCs {report.head_dims + 1}-{report.embedding_dim} Tail (%) | Median Tail (%) | Prod W Span (%) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in report.energy_summary:
        lines.append(
            f"| {row['category']} | {row['count']} | "
            f"{format_float(float(row['mean_delta_norm']))} | "
            f"{format_float(float(row['mean_head_energy_pct']), 2)} | "
            f"{format_float(float(row['mean_tail_energy_pct']), 2)} | "
            f"{format_float(float(row['median_tail_energy_pct']), 2)} | "
            f"{format_float(float(row['mean_prod_W_energy_pct']), 2)} |"
        )

    lines += [
        "",
        "## 2. Context Rewrite vs. Factual Mutation Angle (theta in degrees)",
        "",
        "| Conflict Type | Pairs | Mean Cos(v_ctx, v_mut) | Mean Angle (deg) | Median Angle (deg) | Mean Acute Angle (deg) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in report.angle_summary:
        lines.append(
            f"| {row['conflict_type']} | {row['n_pairs']} | "
            f"{format_float(float(row['mean_cosine']))} | "
            f"{format_float(float(row['mean_angle_deg']), 2)} | "
            f"{format_float(float(row['median_angle_deg']), 2)} | "
            f"{format_float(float(row['mean_acute_angle_deg']), 2)} |"
        )
    lines.append("")
    return "\n".join(lines)


def write_probe_3_outputs(report: Probe3Report, out_dir: str | Path) -> dict[str, Path]:
    """Write Probe 3 CSV tables and Markdown summary."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    def _dump_csv(path: Path, rows: list[dict[str, Any]]) -> Path:
        if rows:
            with path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                writer.writeheader()
                writer.writerows(rows)
        return path

    energy_csv = _dump_csv(out / "probe_3_energy_per_variant.csv", report.energy_rows)
    energy_sum_csv = _dump_csv(out / "probe_3_energy_summary.csv", report.energy_summary)
    angle_csv = _dump_csv(out / "probe_3_angles_per_pair.csv", report.angle_rows)
    angle_sum_csv = _dump_csv(out / "probe_3_angles_summary.csv", report.angle_summary)

    md_path = out / "probe_3_report.md"
    md_path.write_text(render_probe_3_markdown(report), encoding="utf-8")
    return {
        "energy_csv": energy_csv,
        "energy_summary_csv": energy_sum_csv,
        "angles_csv": angle_csv,
        "angles_summary_csv": angle_sum_csv,
        "report_md": md_path,
    }


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--dataset",
        default=str(DEFAULT_FIXTURE),
        help="Path or s3:// URI to curated fixture or pilot mutation CSV directory.",
    )
    p.add_argument(
        "--format",
        default="auto",
        choices=("auto", "curated", "pilot_csv", "jsonl", "class4"),
    )
    p.add_argument("--max-groups", type=int, default=None)
    p.add_argument(
        "--corpus-embeddings",
        default=None,
        help="Optional local/S3 .npy or EmbedService .json matrix used to fit the full 1024-dim corpus PCA.",
    )
    p.add_argument("--max-corpus-rows", type=int, default=50000)
    p.add_argument("--head-dims", type=int, default=256)
    p.add_argument("--params", default=str(PARAMS_PATH))
    p.add_argument("--device", default=None)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--cache-dir", default=None)
    p.add_argument(
        "--output-dir",
        default="experiments/factual_geometry/results/probe_3",
    )
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    groups = load_claim_groups(args.dataset, dataset_format=args.format, max_groups=args.max_groups)
    corpus_mat = (
        load_embedding_matrix(args.corpus_embeddings, max_rows=args.max_corpus_rows)
        if args.corpus_embeddings
        else None
    )
    encoder = HarrierEncoder(
        device=args.device,
        batch_size=args.batch_size,
        cache_dir=args.cache_dir,
    )
    report = run_probe_3(
        groups,
        corpus_embeddings=corpus_mat,
        encoder=encoder,
        params_path=args.params,
        head_dims=args.head_dims,
    )
    paths = write_probe_3_outputs(report, args.output_dir)
    print(render_probe_3_markdown(report))
    print(f"Saved Probe 3 artifacts to: {paths['report_md'].parent}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
