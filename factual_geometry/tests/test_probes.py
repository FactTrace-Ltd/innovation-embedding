"""End-to-end synthetic-embedding tests for Probes 1, 2, 3, and 4.

Uses deterministic mocked 1024-dim embeddings so CI runs quickly on CPU without
downloading ``microsoft/harrier-oss-v1-0.6b``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from experiments.factual_geometry.encoder import PrecomputedEncoder
from experiments.factual_geometry.loaders import (
    ClaimGroup,
    ClaimVariant,
    MutationWalkCase,
    MutationWalkStep,
    load_curated_fixture,
)
from experiments.factual_geometry.probes.probe_1_factual_gap import (
    STAGE_NAMES,
    render_probe_1_markdown,
    run_probe_1,
    write_probe_1_outputs,
)
from experiments.factual_geometry.probes.probe_2_mutation_walk import (
    render_probe_2_markdown,
    run_probe_2,
    write_probe_2_outputs,
)
from experiments.factual_geometry.probes.probe_3_subspace_diagnostics import (
    difference_energy_split,
    fit_full_pca,
    render_probe_3_markdown,
    run_probe_3,
    write_probe_3_outputs,
)
from experiments.factual_geometry.probes.probe_4_instruction_ablation import (
    PromptCondition,
    render_probe_4_markdown,
    run_probe_4,
    write_probe_4_outputs,
)
from services.cpu.fingerprint.pca_itq import PARAMS_PATH

DIM = 1024
FIXTURES_DIR = Path(__file__).resolve().parents[1] / "fixtures"


def _synthetic_group_vectors(groups, seed: int = 123) -> dict[str, np.ndarray]:
    """Construct realistic synthetic geometry: surface close, context far, conflicts minimal traps."""
    rng = np.random.RandomState(seed)
    vec_map: dict[str, np.ndarray] = {}
    for g in groups:
        base = rng.randn(DIM).astype(np.float32)
        base /= np.linalg.norm(base)
        vec_map[g.source_text] = base

        for v in g.consensus:
            noise_scale = 0.08 if v.consensus_subtype == "surface" else 0.45
            vec = base + noise_scale * rng.randn(DIM).astype(np.float32)
            vec_map[v.text] = (vec / np.linalg.norm(vec)).astype(np.float32)

        for v in g.conflicts:
            # Minimal factual trap sits closer than context rewrite, farther than surface paraphrase
            vec = base + 0.20 * rng.randn(DIM).astype(np.float32)
            vec_map[v.text] = (vec / np.linalg.norm(vec)).astype(np.float32)
    return vec_map


class TestProbe1:
    def test_three_stage_probe_1_and_outputs(self, tmp_path):
        groups = load_curated_fixture(FIXTURES_DIR / "probe_sanity.json")
        vec_map = _synthetic_group_vectors(groups)

        # Runs against the real read-only production pca_itq_params.npz
        report = run_probe_1(groups, vectors_by_text=vec_map, params_path=PARAMS_PATH)

        assert len(report.per_claim_rows) == len(groups) * 3
        # Under synthetic setup (surface noise 0.08 < conflict 0.20 < context 0.45):
        # surface-only gap should be positive while all-consensus gap is negative (cohesion_context_failure)
        s1_surf = report.stage_summary[STAGE_NAMES[0]]["surface"]
        s1_all = report.stage_summary[STAGE_NAMES[0]]["all"]
        assert s1_surf["mean_gap"] > 0.0
        assert s1_all["mean_gap"] < 0.0
        assert report.failure_mode_counts[STAGE_NAMES[0]].get("cohesion_context_failure", 0) == len(groups)

        paths = write_probe_1_outputs(report, tmp_path)
        assert paths["per_claim_csv"].exists()
        assert paths["per_conflict_csv"].exists()
        assert paths["summary_csv"].exists()
        assert paths["report_md"].exists()
        md = render_probe_1_markdown(report)
        assert "Probe 1: Multi-Stage Factual Gap Diagnostic" in md
        assert "PCA-ITQ Degradation" in md


class TestProbe2:
    def test_mutation_walk_detects_exact_crossing_step(self, tmp_path):
        # Build orthonormal target t and divergent direction u in 1024d.
        t = np.zeros(DIM, dtype=np.float32)
        t[0] = 1.0
        u = np.zeros(DIM, dtype=np.float32)
        u[1] = 1.0
        w = np.zeros(DIM, dtype=np.float32)
        w[2] = 1.0

        def _at_angle(deg: float, ortho: np.ndarray) -> np.ndarray:
            rad = np.radians(deg)
            return (np.cos(rad) * t + np.sin(rad) * ortho).astype(np.float32)

        # Surface consensus at 25 deg, context consensus at 40 deg.
        # Walk steps move monotonically toward t: 60 -> 45 -> 30 -> 20 -> 10 deg.
        # Expect first crossing of context (40 deg) at k=2 (30 deg), surface (25 deg) at k=3 (20 deg).
        case = MutationWalkCase(
            walk_id="SYN-WALK",
            target_text="target",
            locked_contradiction_type="Number",
            locked_contradiction_desc="25% vs 25 percentage points",
            surface_consensus=("surf_cons",),
            context_consensus=("ctx_cons",),
            steps=tuple(
                MutationWalkStep(i, f"slot_{i}", f"step_{i}") for i in range(5)
            ),
        )
        vec_map = {
            "target": t,
            "surf_cons": _at_angle(25.0, w),
            "ctx_cons": _at_angle(40.0, w),
            "step_0": _at_angle(60.0, u),
            "step_1": _at_angle(45.0, u),
            "step_2": _at_angle(30.0, u),
            "step_3": _at_angle(20.0, u),
            "step_4": _at_angle(10.0, u),
        }

        report = run_probe_2([case], vectors_by_text=vec_map, params_path=PARAMS_PATH)
        s1_summary = next(s for s in report.summaries if s.stage == STAGE_NAMES[0])
        assert s1_summary.crossing_step_context == 2
        assert s1_summary.crossing_slot_context == "slot_2"
        assert s1_summary.crossing_step_surface == 3
        assert s1_summary.crossing_slot_surface == "slot_3"
        assert s1_summary.crossing_step_all == 2
        assert s1_summary.final_margin_all < 0.0

        paths = write_probe_2_outputs(report, tmp_path)
        assert paths["steps_csv"].exists()
        assert paths["crossings_csv"].exists()
        assert "SYN-WALK" in render_probe_2_markdown(report)


class TestProbe3:
    def test_pca_energy_conservation_and_head_vs_tail_recovery(self):
        rng = np.random.RandomState(42)
        # Create structured 1024d corpus with decaying variance across coordinates
        scales = np.geomspace(2.0, 0.05, DIM).astype(np.float64)
        corpus = rng.randn(1500, DIM) * scales[None, :]
        pca = fit_full_pca(corpus)

        # Random difference vectors: exact Parseval conservation E_1_256 + E_257_1024 == 1.0
        deltas = rng.randn(50, DIM)
        _, head_frac, tail_frac = difference_energy_split(deltas, pca.eigenvectors, head_dims=256)
        np.testing.assert_allclose(head_frac + tail_frac, np.ones(50), atol=1e-12)

        # Pure head vector (along PC 0) -> 100% head, 0% tail
        pure_head = pca.eigenvectors[:, 0:1].T
        _, h0, t0 = difference_energy_split(pure_head, pca.eigenvectors, head_dims=256)
        assert h0[0] == pytest.approx(1.0, abs=1e-12)
        assert t0[0] == pytest.approx(0.0, abs=1e-12)

        # Pure tail vector (along PC 600) -> 0% head, 100% tail
        pure_tail = pca.eigenvectors[:, 600:601].T
        _, h1, t1 = difference_energy_split(pure_tail, pca.eigenvectors, head_dims=256)
        assert h1[0] == pytest.approx(0.0, abs=1e-12)
        assert t1[0] == pytest.approx(1.0, abs=1e-12)

    def test_context_vs_mutation_orthogonality_and_report(self, tmp_path):
        # Construct exact orthogonal v_ctx (along axis 1) and v_mut (along axis 600)
        t = np.zeros(DIM, dtype=np.float32)
        t[0] = 1.0
        v_ctx = np.zeros(DIM, dtype=np.float32)
        v_ctx[1] = 0.5
        v_mut = np.zeros(DIM, dtype=np.float32)
        v_mut[600] = 0.3

        group = ClaimGroup(
            seed_id="ORTH-1",
            source_text="src",
            consensus=(
                ClaimVariant("c_ctx", "ctx_text", "consensus", consensus_subtype="context"),
            ),
            conflicts=(
                ClaimVariant("x_num", "mut_text", "conflict", conflict_type="Number"),
            ),
        )
        vec_map = {"src": t, "ctx_text": t + v_ctx, "mut_text": t + v_mut}

        # Corpus with dominant variance in first 256 coords so PC 600 lies in the tail
        rng = np.random.RandomState(9)
        corpus = np.zeros((300, DIM), dtype=np.float32)
        corpus[:, :256] = rng.randn(300, 256).astype(np.float32) * 2.0
        corpus[:, 256:] = rng.randn(300, DIM - 256).astype(np.float32) * 0.05

        report = run_probe_3(
            [group],
            corpus_embeddings=corpus,
            vectors_by_text=vec_map,
            params_path=PARAMS_PATH,
            head_dims=256,
        )

        # v_ctx and v_mut are exactly 90 degrees apart
        assert len(report.angle_rows) == 1
        assert report.angle_rows[0]["angle_deg"] == pytest.approx(90.0, abs=1e-5)
        assert report.angle_rows[0]["acute_angle_deg"] == pytest.approx(90.0, abs=1e-5)

        # Energy conservation for every variant row
        for row in report.energy_rows:
            assert row["head_energy_frac"] + row["tail_energy_frac"] == pytest.approx(1.0, abs=1e-10)

        paths = write_probe_3_outputs(report, tmp_path)
        assert paths["energy_summary_csv"].exists()
        assert paths["angles_summary_csv"].exists()
        assert "Tail-Variance Energy" in render_probe_3_markdown(report)


class TestProbe4:
    def test_instruction_prefix_ablation_detects_gap_improvement(self, tmp_path):
        groups = load_curated_fixture(FIXTURES_DIR / "probe_sanity.json")[:3]
        raw_vecs = _synthetic_group_vectors(groups, seed=11)

        # Construct a prompted space where conflicts are pushed farther away (improving g(t))
        rng = np.random.RandomState(99)
        better_vecs: dict[str, np.ndarray] = {}
        for g in groups:
            base = raw_vecs[g.source_text]
            better_vecs[g.source_text] = base
            for v in g.consensus:
                vec = base + 0.08 * rng.randn(DIM).astype(np.float32)
                better_vecs[v.text] = (vec / np.linalg.norm(vec)).astype(np.float32)
            for v in g.conflicts:
                vec = base + 0.65 * rng.randn(DIM).astype(np.float32)
                better_vecs[v.text] = (vec / np.linalg.norm(vec)).astype(np.float32)

        cond_raw = PromptCondition(name="raw_baseline", prompt=None, mode="symmetric")
        cond_imp = PromptCondition(
            name="improved_prompt",
            prompt="Instruct: Verify exact factual equivalence\nQuery: ",
            mode="symmetric",
        )
        cond_asym = PromptCondition(
            name="improved_asym",
            prompt="Instruct: Verify exact factual equivalence\nQuery: ",
            mode="asymmetric",
        )

        encoder = PrecomputedEncoder(
            raw_vecs,
            prompt_vectors={
                None: raw_vecs,
                cond_imp.prompt: better_vecs,
            },
        )
        report = run_probe_4(
            groups,
            encoder=encoder,
            conditions=[cond_raw, cond_imp, cond_asym],
            params_path=PARAMS_PATH,
        )

        raw_s1 = report.reports["raw_baseline"].stage_summary[STAGE_NAMES[0]]["all"]["mean_gap"]
        imp_s1 = report.reports["improved_prompt"].stage_summary[STAGE_NAMES[0]]["all"]["mean_gap"]
        assert imp_s1 > raw_s1

        # Verify delta vs baseline is recorded accurately in comparison_rows
        imp_row = next(
            r
            for r in report.comparison_rows
            if r["condition"] == "improved_prompt"
            and r["stage"] == STAGE_NAMES[0]
            and r["consensus_subset"] == "all"
        )
        assert imp_row["delta_mean_gap_vs_baseline"] == pytest.approx(imp_s1 - raw_s1, abs=1e-9)

        paths = write_probe_4_outputs(report, tmp_path)
        assert paths["comparison_csv"].exists()
        assert "Probe 4: Harrier Instruction-Prefix Ablation" in render_probe_4_markdown(report)
