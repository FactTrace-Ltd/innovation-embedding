"""Probe 1: Multi-Stage Factual Gap Diagnostic.

Evaluates cohesion radius ``r_in(t)``, separation radius ``r*(t)``, exact factual gap
``g(t) = r*(t) - r_in(t)``, and robust percentile gap (p90/p10) across three stages on the
same claim sets:

1. ``stage1_harrier_1024d``: Raw ``microsoft/harrier-oss-v1-0.6b`` ``1024d`` cosine distance.
2. ``stage2_pca_itq_256d_cont``: Continuous PCA-ITQ projection ``256d`` cosine distance on
   ``(x - c) @ W`` (using the production ``pca_itq_params.npz`` in read-only mode).
3. ``stage3_pca_itq_256bit_bin``: Binarized PCA-ITQ ``256-bit`` normalized Hamming distance
   on ``((x - c) @ W) > 0``.

Stratifies results by:
- Consensus rewrite type: ``all``, ``surface``, ``context``
- Source claim length bucket: ``short (<25)``, ``medium (25-39)``, ``multi_slot (40-80)``, ``long (>80)``
- Conflict mutation type: all 7 canonical types (``Number``, ``Direction``, ``Significance``,
  ``Scope``, ``Causal wording``, ``Certainty``, ``Attribution``)

Outputs per-claim CSV, aggregated CSV, and a structured Markdown diagnostic report.
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter, defaultdict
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
)
from .metrics import (  # noqa: E402
    FactualGapResult,
    aggregate_gap_results,
    classify_failure_mode,
    compute_factual_gap,
    cosine_distance,
    format_float,
    hamming_distance,
)

STAGE_NAMES: tuple[str, str, str] = (
    "stage1_harrier_1024d",
    "stage2_pca_itq_256d_cont",
    "stage3_pca_itq_256bit_bin",
)

DEFAULT_FIXTURE = Path(__file__).with_name("fixtures") / "probe_sanity.json"


@dataclass(frozen=True)
class StageRepresentations:
    """Three-stage representations aligned by row index for a matrix of embeddings."""

    raw_1024: np.ndarray  # (n, 1024) float32
    cont_256: np.ndarray  # (n, 256) float32
    bits_256: np.ndarray  # (n, 256) bool


def project_three_stages(
    embeddings: np.ndarray,
    c: np.ndarray,
    W: np.ndarray,
) -> StageRepresentations:
    """Compute Stage 1 (raw 1024d), Stage 2 (continuous 256d), and Stage 3 (256-bit) views."""
    X = np.asarray(embeddings, dtype=np.float32)
    if X.ndim == 1:
        X = X[None, :]
    c32 = np.asarray(c, dtype=np.float32)
    W32 = np.asarray(W, dtype=np.float32)
    cont = (X - c32) @ W32
    bits = cont > 0
    return StageRepresentations(raw_1024=X, cont_256=cont, bits_256=bits)


def stage_distances_to_target(
    stage_name: str,
    target_vec: np.ndarray,
    cand_vecs: np.ndarray,
    c: np.ndarray,
    W: np.ndarray,
) -> np.ndarray:
    """Compute distances ``d(cand_i, target)`` under the specified stage."""
    if cand_vecs.shape[0] == 0:
        return np.empty((0,), dtype=np.float64)
    tgt = project_three_stages(target_vec[None, :], c, W)
    cnd = project_three_stages(cand_vecs, c, W)

    if stage_name == STAGE_NAMES[0]:
        return np.asarray(cosine_distance(cnd.raw_1024, tgt.raw_1024[0]), dtype=np.float64)
    if stage_name == STAGE_NAMES[1]:
        return np.asarray(cosine_distance(cnd.cont_256, tgt.cont_256[0]), dtype=np.float64)
    if stage_name == STAGE_NAMES[2]:
        return np.asarray(
            hamming_distance(cnd.bits_256, tgt.bits_256[0], normalized=True),
            dtype=np.float64,
        )
    raise ValueError(f"Unknown stage_name: {stage_name!r}")


@dataclass
class Probe1Report:
    """Structured output of Probe 1 across all stages and stratifications."""

    per_claim_rows: list[dict[str, Any]]
    per_conflict_rows: list[dict[str, Any]]
    stage_summary: dict[str, dict[str, dict[str, float | int]]]
    length_summary: dict[str, dict[str, dict[str, float | int]]]
    conflict_summary: dict[str, dict[str, dict[str, float | int]]]
    failure_mode_counts: dict[str, dict[str, int]]
    pca_degradation: dict[str, dict[str, float]]


def run_probe_1(
    groups: Sequence[ClaimGroup],
    *,
    encoder: TextEncoder | None = None,
    vectors_by_text: Mapping[str, np.ndarray] | None = None,
    params: tuple[np.ndarray, np.ndarray] | None = None,
    params_path: str | Path = PARAMS_PATH,
    prompt: str | None = None,
    p_in: float = 90.0,
    p_out: float = 10.0,
) -> Probe1Report:
    """Run Probe 1 across all three stages on ``groups``."""
    if params is None:
        c, W = load_params(Path(params_path))
    else:
        c, W = np.asarray(params[0], dtype=np.float32), np.asarray(params[1], dtype=np.float32)

    if vectors_by_text is None:
        enc = encoder if encoder is not None else HarrierEncoder()
        vec_map = encode_text_map(enc, collect_unique_texts(groups), prompt=prompt)
    else:
        vec_map = {k: np.asarray(v, dtype=np.float32) for k, v in vectors_by_text.items()}

    per_claim_rows: list[dict[str, Any]] = []
    per_conflict_rows: list[dict[str, Any]] = []

    # Buckets for aggregation
    stage_subset_gaps: dict[str, dict[str, list[FactualGapResult]]] = {
        st: {"all": [], "surface": [], "context": []} for st in STAGE_NAMES
    }
    length_gaps: dict[str, dict[str, list[FactualGapResult]]] = {
        st: defaultdict(list) for st in STAGE_NAMES
    }
    conflict_type_gaps: dict[str, dict[str, list[FactualGapResult]]] = {
        st: defaultdict(list) for st in STAGE_NAMES
    }
    failure_modes: dict[str, Counter[str]] = {st: Counter() for st in STAGE_NAMES}

    for group in groups:
        t_vec = vec_map[group.source_text]
        cons_all_vecs = (
            np.stack([vec_map[v.text] for v in group.consensus], axis=0)
            if group.consensus
            else np.empty((0, t_vec.shape[0]), dtype=np.float32)
        )
        cons_surf_vecs = (
            np.stack([vec_map[v.text] for v in group.surface_consensus], axis=0)
            if group.surface_consensus
            else np.empty((0, t_vec.shape[0]), dtype=np.float32)
        )
        cons_ctx_vecs = (
            np.stack([vec_map[v.text] for v in group.context_consensus], axis=0)
            if group.context_consensus
            else np.empty((0, t_vec.shape[0]), dtype=np.float32)
        )
        conf_all_vecs = (
            np.stack([vec_map[v.text] for v in group.conflicts], axis=0)
            if group.conflicts
            else np.empty((0, t_vec.shape[0]), dtype=np.float32)
        )
        conflicts_by_type = group.conflicts_by_type()

        for st in STAGE_NAMES:
            d_in_all = stage_distances_to_target(st, t_vec, cons_all_vecs, c, W)
            d_in_surf = stage_distances_to_target(st, t_vec, cons_surf_vecs, c, W)
            d_in_ctx = stage_distances_to_target(st, t_vec, cons_ctx_vecs, c, W)
            d_out_all = stage_distances_to_target(st, t_vec, conf_all_vecs, c, W)

            gap_all = compute_factual_gap(d_in_all, d_out_all, p_in=p_in, p_out=p_out)
            gap_surf = compute_factual_gap(d_in_surf, d_out_all, p_in=p_in, p_out=p_out)
            gap_ctx = compute_factual_gap(d_in_ctx, d_out_all, p_in=p_in, p_out=p_out)

            fmode = classify_failure_mode(gap_all, gap_surf, gap_ctx)
            failure_modes[st][fmode] += 1

            stage_subset_gaps[st]["all"].append(gap_all)
            if gap_surf.n_in > 0:
                stage_subset_gaps[st]["surface"].append(gap_surf)
            if gap_ctx.n_in > 0:
                stage_subset_gaps[st]["context"].append(gap_ctx)
            length_gaps[st][group.length_bucket].append(gap_all)

            nearest_conflict_type = ""
            if d_out_all.size > 0:
                nearest_idx = int(np.argmin(d_out_all))
                nearest_conflict_type = group.conflicts[nearest_idx].conflict_type or "Unknown"

            per_claim_rows.append(
                {
                    "seed_id": group.seed_id,
                    "stage": st,
                    "token_count": group.token_count,
                    "length_bucket": group.length_bucket,
                    "n_consensus_all": gap_all.n_in,
                    "n_consensus_surface": gap_surf.n_in,
                    "n_consensus_context": gap_ctx.n_in,
                    "n_conflicts": gap_all.n_out,
                    "r_in_all": gap_all.r_in,
                    "r_in_surface": gap_surf.r_in,
                    "r_in_context": gap_ctx.r_in,
                    "r_star": gap_all.r_star,
                    "gap_all": gap_all.gap,
                    "gap_surface": gap_surf.gap,
                    "gap_context": gap_ctx.gap,
                    "robust_gap_all": gap_all.robust_gap,
                    "robust_gap_surface": gap_surf.robust_gap,
                    "robust_gap_context": gap_ctx.robust_gap,
                    "overlap_rate_all": gap_all.overlap_rate,
                    "nearest_conflict_type": nearest_conflict_type,
                    "failure_mode": fmode,
                }
            )

            # Per conflict type breakdown against full and surface equivalence classes
            for ctype, c_variants in conflicts_by_type.items():
                c_vecs = np.stack([vec_map[v.text] for v in c_variants], axis=0)
                d_out_type = stage_distances_to_target(st, t_vec, c_vecs, c, W)
                g_type = compute_factual_gap(d_in_all, d_out_type, p_in=p_in, p_out=p_out)
                g_type_surf = compute_factual_gap(d_in_surf, d_out_type, p_in=p_in, p_out=p_out)
                conflict_type_gaps[st][ctype].append(g_type)
                per_conflict_rows.append(
                    {
                        "seed_id": group.seed_id,
                        "stage": st,
                        "conflict_type": ctype,
                        "r_in_all": g_type.r_in,
                        "r_in_surface": g_type_surf.r_in,
                        "r_star_type": g_type.r_star,
                        "gap_all": g_type.gap,
                        "gap_surface": g_type_surf.gap,
                        "robust_gap_all": g_type.robust_gap,
                    }
                )

    stage_summary = {
        st: {sub: aggregate_gap_results(res) for sub, res in subs.items()}
        for st, subs in stage_subset_gaps.items()
    }
    length_summary = {
        st: {bkt: aggregate_gap_results(res) for bkt, res in sorted(bkts.items())}
        for st, bkts in length_gaps.items()
    }
    conflict_summary: dict[str, dict[str, dict[str, float | int]]] = {}
    for st in STAGE_NAMES:
        ordered_types = [t for t in CANONICAL_CONFLICT_TYPES if t in conflict_type_gaps[st]] + [
            t for t in sorted(conflict_type_gaps[st]) if t not in CANONICAL_CONFLICT_TYPES
        ]
        conflict_summary[st] = {
            ct: aggregate_gap_results(conflict_type_gaps[st][ct]) for ct in ordered_types
        }

    # Quantify whether PCAITQ degrades g(t) relative to raw Harrier (both mean gap & separable rate).
    pca_degradation: dict[str, dict[str, float]] = {}
    for subset in ("all", "surface", "context"):
        s1 = stage_summary[STAGE_NAMES[0]][subset]
        s2 = stage_summary[STAGE_NAMES[1]][subset]
        s3 = stage_summary[STAGE_NAMES[2]][subset]
        pca_degradation[subset] = {
            "delta_gap_s1_to_s2": float(s2["mean_gap"]) - float(s1["mean_gap"]),
            "delta_gap_s2_to_s3": float(s3["mean_gap"]) - float(s2["mean_gap"]),
            "delta_gap_s1_to_s3": float(s3["mean_gap"]) - float(s1["mean_gap"]),
            "delta_sep_rate_s1_to_s2": float(s2["separable_rate"]) - float(s1["separable_rate"]),
            "delta_sep_rate_s1_to_s3": float(s3["separable_rate"]) - float(s1["separable_rate"]),
        }

    return Probe1Report(
        per_claim_rows=per_claim_rows,
        per_conflict_rows=per_conflict_rows,
        stage_summary=stage_summary,
        length_summary=length_summary,
        conflict_summary=conflict_summary,
        failure_mode_counts={st: dict(cnt) for st, cnt in failure_modes.items()},
        pca_degradation=pca_degradation,
    )


def render_probe_1_markdown(report: Probe1Report) -> str:
    """Render Probe 1 diagnostics as a structured Markdown report."""
    lines: list[str] = [
        "# Probe 1: Multi-Stage Factual Gap Diagnostic",
        "",
        "## 1. Stage Summary (All vs. Surface vs. Context Consensus)",
        "",
        "| Stage | Consensus Subset | N | Separable Rate (g>0) | Mean r_in | Mean r* | Mean g(t) | Median g(t) | Mean Robust g(p90/p10) | Mean Overlap |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for st in STAGE_NAMES:
        for subset in ("all", "surface", "context"):
            m = report.stage_summary[st][subset]
            lines.append(
                f"| `{st}` | {subset} | {m['n_claims']} | "
                f"{format_float(float(m['separable_rate']), 3)} | "
                f"{format_float(float(m['mean_r_in']))} | "
                f"{format_float(float(m['mean_r_star']))} | "
                f"{format_float(float(m['mean_gap']))} | "
                f"{format_float(float(m['median_gap']))} | "
                f"{format_float(float(m['mean_robust_gap']))} | "
                f"{format_float(float(m['mean_overlap_rate']), 3)} |"
            )

    lines += [
        "",
        "## 2. PCA-ITQ Degradation Relative to Raw Harrier",
        "",
        "| Consensus Subset | Delta Mean g (S1->S2 Cont) | Delta Mean g (S2->S3 Bin) | Delta Mean g (S1->S3 Total) | Delta Sep Rate (S1->S2) | Delta Sep Rate (S1->S3) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for subset in ("all", "surface", "context"):
        d = report.pca_degradation[subset]
        lines.append(
            f"| {subset} | {format_float(d['delta_gap_s1_to_s2'])} | "
            f"{format_float(d['delta_gap_s2_to_s3'])} | "
            f"{format_float(d['delta_gap_s1_to_s3'])} | "
            f"{format_float(d['delta_sep_rate_s1_to_s2'], 3)} | "
            f"{format_float(d['delta_sep_rate_s1_to_s3'], 3)} |"
        )

    lines += [
        "",
        "## 3. Dominant Failure Modes per Stage",
        "",
        "| Stage | Separable | Cohesion (Context) | Separation (Traps) | Both | Insufficient |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for st in STAGE_NAMES:
        fc = report.failure_mode_counts[st]
        lines.append(
            f"| `{st}` | {fc.get('separable', 0)} | {fc.get('cohesion_context_failure', 0)} | "
            f"{fc.get('separation_trap_failure', 0)} | {fc.get('both_cohesion_and_separation', 0)} | "
            f"{fc.get('insufficient_data', 0)} |"
        )

    lines += [
        "",
        "## 4. Stratification by Claim Length",
        "",
        "| Stage | Length Bucket | N | Separable Rate | Mean r_in | Mean r* | Mean g(t) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for st in STAGE_NAMES:
        for bkt, m in report.length_summary[st].items():
            lines.append(
                f"| `{st}` | {bkt} | {m['n_claims']} | "
                f"{format_float(float(m['separable_rate']), 3)} | "
                f"{format_float(float(m['mean_r_in']))} | "
                f"{format_float(float(m['mean_r_star']))} | "
                f"{format_float(float(m['mean_gap']))} |"
            )

    lines += [
        "",
        "## 5. Stratification by Conflict Mutation Type",
        "",
        "| Stage | Conflict Type | N | Separable Rate | Mean r_in | Mean r* | Mean g(t) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for st in STAGE_NAMES:
        for ct, m in report.conflict_summary[st].items():
            lines.append(
                f"| `{st}` | {ct} | {m['n_claims']} | "
                f"{format_float(float(m['separable_rate']), 3)} | "
                f"{format_float(float(m['mean_r_in']))} | "
                f"{format_float(float(m['mean_r_star']))} | "
                f"{format_float(float(m['mean_gap']))} |"
            )
    lines.append("")
    return "\n".join(lines)


def write_probe_1_outputs(report: Probe1Report, out_dir: str | Path) -> dict[str, Path]:
    """Write per-claim CSV, conflict-stratified CSV, summary CSV, and Markdown report."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    per_claim_path = out / "probe_1_per_claim.csv"
    if report.per_claim_rows:
        with per_claim_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(report.per_claim_rows[0].keys()))
            writer.writeheader()
            writer.writerows(report.per_claim_rows)

    per_conflict_path = out / "probe_1_per_conflict.csv"
    if report.per_conflict_rows:
        with per_conflict_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(report.per_conflict_rows[0].keys()))
            writer.writeheader()
            writer.writerows(report.per_conflict_rows)

    summary_rows: list[dict[str, Any]] = []
    for st in STAGE_NAMES:
        for subset in ("all", "surface", "context"):
            summary_rows.append(
                {"stage": st, "consensus_subset": subset, **report.stage_summary[st][subset]}
            )
    summary_csv_path = out / "probe_1_summary.csv"
    if summary_rows:
        with summary_csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
            writer.writeheader()
            writer.writerows(summary_rows)

    md_path = out / "probe_1_report.md"
    md_path.write_text(render_probe_1_markdown(report), encoding="utf-8")

    return {
        "per_claim_csv": per_claim_path,
        "per_conflict_csv": per_conflict_path,
        "summary_csv": summary_csv_path,
        "report_md": md_path,
    }


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--dataset",
        default=str(DEFAULT_FIXTURE),
        help="Path or s3:// URI to curated JSON/YAML fixture or pilot mutation CSV directory.",
    )
    p.add_argument(
        "--format",
        default="auto",
        choices=("auto", "curated", "pilot_csv", "jsonl", "class4"),
        help="Dataset format (auto-detected by default).",
    )
    p.add_argument("--max-groups", type=int, default=None, help="Optional cap on claim groups.")
    p.add_argument(
        "--params",
        default=str(PARAMS_PATH),
        help="Path to PCA-ITQ .npz parameters (read-only; defaults to production pca_itq_params.npz).",
    )
    p.add_argument("--device", default=None, help="Embedding device (cuda or cpu).")
    p.add_argument("--batch-size", type=int, default=32, help="Harrier encoding batch size.")
    p.add_argument("--cache-dir", default=None, help="Optional local cache dir for Harrier vectors.")
    p.add_argument(
        "--output-dir",
        default="experiments/factual_geometry/results/probe_1",
        help="Output directory for CSVs and Markdown summary.",
    )
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    groups = load_claim_groups(args.dataset, dataset_format=args.format, max_groups=args.max_groups)
    encoder = HarrierEncoder(
        device=args.device,
        batch_size=args.batch_size,
        cache_dir=args.cache_dir,
    )
    report = run_probe_1(groups, encoder=encoder, params_path=args.params)
    paths = write_probe_1_outputs(report, args.output_dir)
    print(render_probe_1_markdown(report))
    print(f"Saved Probe 1 artifacts to: {paths['report_md'].parent}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
