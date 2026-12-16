"""Probe 2: Gradual Mutation Walk / Boundary Probing.

Starts from a multi-slot claim ``s_0`` that diverges on context slots (population,
measurement, time window, comparator) while carrying a locked factual contradiction
against target claim ``t``. Iteratively aligns one context slot per step (``s_0 -> s_K``)
while strictly preserving the locked contradiction, and tracks ``d(s_k, t)`` against
``r_in(t)`` (surface, context, and combined cohesion radii) across all three pipeline
stages to identify the exact step ``k*`` where a factually false claim crosses inside the
equivalence boundary (``d(s_k, t) < r_in(t)``).
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from services.cpu.fingerprint.pca_itq import PARAMS_PATH, load_params  # noqa: E402

from .encoder import HarrierEncoder, TextEncoder, encode_text_map  # noqa: E402
from .loaders import MutationWalkCase, load_mutation_walks  # noqa: E402
from .metrics import format_float  # noqa: E402
from .probe_1_factual_gap import STAGE_NAMES, stage_distances_to_target  # noqa: E402

DEFAULT_WALKS_FIXTURE = Path(__file__).with_name("fixtures") / "mutation_walks.json"


@dataclass
class WalkCrossingSummary:
    """Crossing diagnostics for one walk case at one representation stage."""

    walk_id: str
    stage: str
    locked_contradiction_type: str
    r_in_surface: float
    r_in_context: float
    r_in_all: float
    initial_distance: float
    final_distance: float
    total_distance_drop: float
    crossing_step_surface: int | None
    crossing_slot_surface: str | None
    crossing_step_context: int | None
    crossing_slot_context: str | None
    crossing_step_all: int | None
    crossing_slot_all: str | None
    final_margin_surface: float
    final_margin_all: float


@dataclass
class Probe2Report:
    """Structured output of Probe 2."""

    step_rows: list[dict[str, Any]]
    summaries: list[WalkCrossingSummary]


def _collect_walk_texts(cases: Sequence[MutationWalkCase]) -> list[str]:
    seen: dict[str, None] = {}
    for case in cases:
        seen.setdefault(case.target_text, None)
        for text in case.surface_consensus:
            seen.setdefault(text, None)
        for text in case.context_consensus:
            seen.setdefault(text, None)
        for step in case.steps:
            seen.setdefault(step.text, None)
    return list(seen.keys())


def _first_crossing(
    steps_dist: Sequence[tuple[int, str, float]],
    radius: float,
) -> tuple[int | None, str | None]:
    if not math.isfinite(radius):
        return None, None
    for step_idx, slot, dist in steps_dist:
        if dist < radius:
            return step_idx, slot
    return None, None


def run_probe_2(
    cases: Sequence[MutationWalkCase],
    *,
    encoder: TextEncoder | None = None,
    vectors_by_text: Mapping[str, np.ndarray] | None = None,
    params: tuple[np.ndarray, np.ndarray] | None = None,
    params_path: str | Path = PARAMS_PATH,
    prompt: str | None = None,
) -> Probe2Report:
    """Run Probe 2 gradual boundary walk across all three pipeline stages."""
    if params is None:
        c, W = load_params(Path(params_path))
    else:
        c, W = np.asarray(params[0], dtype=np.float32), np.asarray(params[1], dtype=np.float32)

    if vectors_by_text is None:
        enc = encoder if encoder is not None else HarrierEncoder()
        vec_map = encode_text_map(enc, _collect_walk_texts(cases), prompt=prompt)
    else:
        vec_map = {k: np.asarray(v, dtype=np.float32) for k, v in vectors_by_text.items()}

    step_rows: list[dict[str, Any]] = []
    summaries: list[WalkCrossingSummary] = []

    for case in cases:
        t_vec = vec_map[case.target_text]
        dim = t_vec.shape[0]
        surf_vecs = (
            np.stack([vec_map[s] for s in case.surface_consensus], axis=0)
            if case.surface_consensus
            else np.empty((0, dim), dtype=np.float32)
        )
        ctx_vecs = (
            np.stack([vec_map[s] for s in case.context_consensus], axis=0)
            if case.context_consensus
            else np.empty((0, dim), dtype=np.float32)
        )
        all_cons_vecs = (
            np.stack([vec_map[s] for s in case.all_consensus], axis=0)
            if case.all_consensus
            else np.empty((0, dim), dtype=np.float32)
        )
        ordered_steps = sorted(case.steps, key=lambda s: s.step_index)
        step_vecs = np.stack([vec_map[s.text] for s in ordered_steps], axis=0)

        for st in STAGE_NAMES:
            d_surf = stage_distances_to_target(st, t_vec, surf_vecs, c, W)
            d_ctx = stage_distances_to_target(st, t_vec, ctx_vecs, c, W)
            d_all = stage_distances_to_target(st, t_vec, all_cons_vecs, c, W)
            d_steps = stage_distances_to_target(st, t_vec, step_vecs, c, W)

            r_in_surf = float(np.max(d_surf)) if d_surf.size > 0 else math.nan
            r_in_ctx = float(np.max(d_ctx)) if d_ctx.size > 0 else math.nan
            r_in_all = float(np.max(d_all)) if d_all.size > 0 else math.nan

            triples: list[tuple[int, str, float]] = []
            prev_dist: float | None = None
            for step, dist_val in zip(ordered_steps, d_steps):
                dist = float(dist_val)
                delta = dist - prev_dist if prev_dist is not None else 0.0
                prev_dist = dist
                triples.append((step.step_index, step.aligned_slot, dist))

                crossed_surf = bool(math.isfinite(r_in_surf) and dist < r_in_surf)
                crossed_ctx = bool(math.isfinite(r_in_ctx) and dist < r_in_ctx)
                crossed_all = bool(math.isfinite(r_in_all) and dist < r_in_all)

                step_rows.append(
                    {
                        "walk_id": case.walk_id,
                        "stage": st,
                        "locked_contradiction_type": case.locked_contradiction_type,
                        "step_index": step.step_index,
                        "aligned_slot": step.aligned_slot,
                        "distance_to_target": dist,
                        "delta_from_prev_step": delta,
                        "r_in_surface": r_in_surf,
                        "r_in_context": r_in_ctx,
                        "r_in_all": r_in_all,
                        "margin_surface": dist - r_in_surf if math.isfinite(r_in_surf) else math.nan,
                        "margin_all": dist - r_in_all if math.isfinite(r_in_all) else math.nan,
                        "crossed_surface": crossed_surf,
                        "crossed_context": crossed_ctx,
                        "crossed_all": crossed_all,
                    }
                )

            c_surf_idx, c_surf_slot = _first_crossing(triples, r_in_surf)
            c_ctx_idx, c_ctx_slot = _first_crossing(triples, r_in_ctx)
            c_all_idx, c_all_slot = _first_crossing(triples, r_in_all)

            d0 = triples[0][2]
            dK = triples[-1][2]
            summaries.append(
                WalkCrossingSummary(
                    walk_id=case.walk_id,
                    stage=st,
                    locked_contradiction_type=case.locked_contradiction_type,
                    r_in_surface=r_in_surf,
                    r_in_context=r_in_ctx,
                    r_in_all=r_in_all,
                    initial_distance=d0,
                    final_distance=dK,
                    total_distance_drop=d0 - dK,
                    crossing_step_surface=c_surf_idx,
                    crossing_slot_surface=c_surf_slot,
                    crossing_step_context=c_ctx_idx,
                    crossing_slot_context=c_ctx_slot,
                    crossing_step_all=c_all_idx,
                    crossing_slot_all=c_all_slot,
                    final_margin_surface=dK - r_in_surf if math.isfinite(r_in_surf) else math.nan,
                    final_margin_all=dK - r_in_all if math.isfinite(r_in_all) else math.nan,
                )
            )

    return Probe2Report(step_rows=step_rows, summaries=summaries)


def render_probe_2_markdown(report: Probe2Report) -> str:
    """Render Probe 2 boundary-crossing summaries and step trajectories as Markdown."""
    lines: list[str] = [
        "# Probe 2: Gradual Mutation Walk / Boundary Probing",
        "",
        "## 1. Equivalence-Boundary Crossing Summary",
        "",
        "| Walk | Stage | Locked Trap | r_in (surf) | r_in (all) | d(s_0, t) | d(s_K, t) | First Cross (surf) | First Cross (all) | Final Margin (all) |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- | ---: |",
    ]
    for s in report.summaries:
        csurf = (
            f"k={s.crossing_step_surface} ({s.crossing_slot_surface})"
            if s.crossing_step_surface is not None
            else "never"
        )
        call = (
            f"k={s.crossing_step_all} ({s.crossing_slot_all})"
            if s.crossing_step_all is not None
            else "never"
        )
        lines.append(
            f"| `{s.walk_id}` | `{s.stage}` | {s.locked_contradiction_type} | "
            f"{format_float(s.r_in_surface)} | {format_float(s.r_in_all)} | "
            f"{format_float(s.initial_distance)} | {format_float(s.final_distance)} | "
            f"{csurf} | {call} | {format_float(s.final_margin_all)} |"
        )

    lines += [
        "",
        "## 2. Step-by-Step Walk Trajectories",
        "",
        "| Walk | Stage | k | Aligned Slot | d(s_k, t) | Delta d | Margin vs r_in (all) | Crossed? |",
        "| --- | --- | ---: | --- | ---: | ---: | ---: | --- |",
    ]
    for row in report.step_rows:
        lines.append(
            f"| `{row['walk_id']}` | `{row['stage']}` | {row['step_index']} | "
            f"{row['aligned_slot']} | {format_float(float(row['distance_to_target']))} | "
            f"{format_float(float(row['delta_from_prev_step']))} | "
            f"{format_float(float(row['margin_all']))} | "
            f"{'YES' if row['crossed_all'] else 'no'} |"
        )
    lines.append("")
    return "\n".join(lines)


def write_probe_2_outputs(report: Probe2Report, out_dir: str | Path) -> dict[str, Path]:
    """Write step-level CSV, crossing summary CSV, and Markdown report."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    steps_csv = out / "probe_2_walk_steps.csv"
    if report.step_rows:
        with steps_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(report.step_rows[0].keys()))
            writer.writeheader()
            writer.writerows(report.step_rows)

    summary_csv = out / "probe_2_crossings.csv"
    if report.summaries:
        rows = [s.__dict__ for s in report.summaries]
        with summary_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    md_path = out / "probe_2_report.md"
    md_path.write_text(render_probe_2_markdown(report), encoding="utf-8")
    return {"steps_csv": steps_csv, "crossings_csv": summary_csv, "report_md": md_path}


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--walks",
        default=str(DEFAULT_WALKS_FIXTURE),
        help="Path to JSON/YAML mutation walk scenarios.",
    )
    p.add_argument(
        "--params",
        default=str(PARAMS_PATH),
        help="Path to PCA-ITQ .npz parameters (read-only).",
    )
    p.add_argument("--device", default=None, help="Embedding device (cuda or cpu).")
    p.add_argument("--batch-size", type=int, default=32, help="Harrier encoding batch size.")
    p.add_argument("--cache-dir", default=None, help="Optional local cache dir for Harrier vectors.")
    p.add_argument(
        "--output-dir",
        default="experiments/factual_geometry/results/probe_2",
        help="Output directory for CSVs and Markdown summary.",
    )
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    cases = load_mutation_walks(args.walks)
    encoder = HarrierEncoder(
        device=args.device,
        batch_size=args.batch_size,
        cache_dir=args.cache_dir,
    )
    report = run_probe_2(cases, encoder=encoder, params_path=args.params)
    paths = write_probe_2_outputs(report, args.output_dir)
    print(render_probe_2_markdown(report))
    print(f"Saved Probe 2 artifacts to: {paths['report_md'].parent}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
