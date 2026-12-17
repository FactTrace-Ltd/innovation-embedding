"""Unit tests for Component A: metrics, stratification, and dataset/embedding loaders."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import yaml

from experiments.factual_geometry.loaders import (
    CANONICAL_CONFLICT_TYPES,
    load_claim_groups,
    load_curated_fixture,
    load_embedding_matrix,
    load_mutation_walks,
    load_pilot_csv_dataset,
    normalize_conflict_type,
)
from experiments.factual_geometry.metrics import (
    classify_failure_mode,
    compute_factual_gap,
    cosine_distance,
    hamming_distance,
    length_bucket,
    token_count,
    vector_angle_degrees,
)

FIXTURES_DIR = Path(__file__).resolve().parents[1] / "fixtures"


class TestDistanceMetrics:
    def test_cosine_distance_identities_and_zero_norm(self):
        u = np.array([1.0, 0.0, 0.0])
        v = np.array([0.0, 1.0, 0.0])
        neg = np.array([-1.0, 0.0, 0.0])
        zero = np.zeros(3)

        assert cosine_distance(u, u) == pytest.approx(0.0, abs=1e-12)
        assert cosine_distance(u, v) == pytest.approx(1.0, abs=1e-12)
        assert cosine_distance(u, neg) == pytest.approx(2.0, abs=1e-12)
        assert cosine_distance(u, zero) == pytest.approx(1.0, abs=1e-12)

        mat = np.vstack([u, v, neg])
        dists = cosine_distance(mat, u)
        np.testing.assert_allclose(dists, [0.0, 1.0, 2.0], atol=1e-12)

    def test_hamming_distance_normalized_raw_and_sliced(self):
        a = np.array([1, 0, 1, 0, 1, 1, 0, 0], dtype=bool)
        b = np.array([1, 1, 1, 0, 0, 0, 1, 1], dtype=bool)
        # First 4 bits differ in 1 position; last 4 bits differ in 4 positions -> total 5/8
        assert hamming_distance(a, b, normalized=False) == pytest.approx(5.0)
        assert hamming_distance(a, b, normalized=True) == pytest.approx(5.0 / 8.0)
        assert hamming_distance(a, b, normalized=True, bit_slice=slice(0, 4)) == pytest.approx(0.25)
        assert hamming_distance(a, b, normalized=True, bit_slice=slice(4, 8)) == pytest.approx(1.0)

    def test_vector_angle_degrees(self):
        u = np.array([1.0, 0.0, 0.0])
        v = np.array([0.0, 1.0, 0.0])
        assert vector_angle_degrees(u, u) == pytest.approx((1.0, 0.0, 0.0), abs=1e-9)
        assert vector_angle_degrees(u, v) == pytest.approx((0.0, 90.0, 90.0), abs=1e-9)
        assert vector_angle_degrees(u, -u) == pytest.approx((-1.0, 180.0, 0.0), abs=1e-9)


class TestFactualGapMath:
    def test_exact_and_robust_gap_separable(self):
        d_in = [0.05, 0.10, 0.15, 0.20]
        d_out = [0.30, 0.40, 0.50, 0.60]
        res = compute_factual_gap(d_in, d_out, p_in=90.0, p_out=10.0)

        assert res.r_in == pytest.approx(0.20)
        assert res.r_star == pytest.approx(0.30)
        assert res.gap == pytest.approx(0.10)
        assert res.separable is True
        assert res.r_in_p90 == pytest.approx(np.percentile(d_in, 90.0))
        assert res.r_star_p10 == pytest.approx(np.percentile(d_out, 10.0))
        assert res.robust_gap == pytest.approx(res.r_star_p10 - res.r_in_p90)
        assert res.overlap_rate == pytest.approx(0.0)

    def test_exact_gap_overlap_and_failure_mode_classification(self):
        # Surface paraphrases stay close (r_in=0.10), context drifts far (r_in=0.35),
        # while minimal contradiction lands at r*=0.18 -> cohesion_context_failure.
        g_surf = compute_factual_gap([0.08, 0.10], [0.18, 0.25])
        g_ctx = compute_factual_gap([0.35], [0.18, 0.25])
        g_all = compute_factual_gap([0.08, 0.10, 0.35], [0.18, 0.25])

        assert g_all.gap == pytest.approx(-0.17)
        assert g_all.separable is False
        assert g_all.overlap_rate == pytest.approx(2.0 / 6.0)
        assert classify_failure_mode(g_all, g_surf, g_ctx) == "cohesion_context_failure"

        # When even surface paraphrases overlap contradiction at r*=0.05 -> separation trap
        g_surf_bad = compute_factual_gap([0.10], [0.05])
        g_ctx_same = compute_factual_gap([0.11], [0.05])
        g_all_bad = compute_factual_gap([0.10, 0.11], [0.05])
        assert classify_failure_mode(g_all_bad, g_surf_bad, g_ctx_same) == "separation_trap_failure"

        # Empty input yields NaN cleanly
        empty = compute_factual_gap([], [0.2])
        assert math.isnan(empty.gap)
        assert classify_failure_mode(empty) == "insufficient_data"


class TestLoadersAndFixtures:
    def test_curated_sanity_fixture_coverage(self):
        groups = load_curated_fixture(FIXTURES_DIR / "probe_sanity.json")
        assert len(groups) == 8

        # Verify both short (<25) and multi_slot (40-80) claims are present
        buckets = {g.length_bucket for g in groups}
        assert "short (<25)" in buckets
        assert "multi_slot (40-80)" in buckets

        # Every group has surface + context consensus and conflicts
        seen_conflicts = set()
        for g in groups:
            assert len(g.surface_consensus) >= 1
            assert len(g.context_consensus) >= 1
            assert len(g.conflicts) >= 1
            seen_conflicts.update(v.conflict_type for v in g.conflicts)

        assert set(CANONICAL_CONFLICT_TYPES).issubset(seen_conflicts)

    def test_yaml_fixture_roundtrip(self, tmp_path):
        data = json.loads((FIXTURES_DIR / "probe_sanity.json").read_text(encoding="utf-8"))
        yml_path = tmp_path / "probe.yaml"
        yml_path.write_text(yaml.safe_dump(data), encoding="utf-8")

        loaded = load_claim_groups(yml_path)
        assert len(loaded) == 8
        assert loaded[0].seed_id == "FG-01"

    def test_mutation_walks_fixture(self):
        walks = load_mutation_walks(FIXTURES_DIR / "mutation_walks.json")
        assert len(walks) == 3
        for w in walks:
            assert len(w.steps) == 5
            assert [s.step_index for s in w.steps] == [0, 1, 2, 3, 4]
            assert len(w.surface_consensus) >= 1
            assert len(w.context_consensus) >= 1

    def test_pilot_csv_loader_grouping_and_label_normalization(self, tmp_path):
        consensus_csv = (
            "pair_id,seed_id,version,label,reference_text,target_text,reference_doi\n"
            'p1,S01,surface,support,"Dose cut mortality by 25%.","Dose lowered mortality by a quarter.",10.1/a\n'
            'p2,S01,context,support,"Dose cut mortality by 25%.","In the 2024 multicenter inpatient trial across ten European clinics, dose cut mortality by 25%.",10.1/a\n'
        )
        conflict_csv = (
            "pair_id,seed_id,version,label,reference_text,target_text,reference_doi\n"
            'c1,S01,v1,number_mutation,"Dose cut mortality by 25%.","Dose cut mortality by 25 percentage points.",10.1/a\n'
            'c2,S01,v1,causal_mutation,"Dose cut mortality by 25%.","Dose was associated with 25% lower mortality.",10.1/a\n'
            'c3,S01,v1,hedge_mutation,"Dose cut mortality by 25%.","Dose may have cut mortality by 25%.",10.1/a\n'
        )
        (tmp_path / "consensus.csv").write_text(consensus_csv, encoding="utf-8")
        (tmp_path / "conflict.csv").write_text(conflict_csv, encoding="utf-8")

        groups = load_pilot_csv_dataset(tmp_path)
        assert len(groups) == 1
        g = groups[0]
        assert g.seed_id == "S01"
        assert len(g.surface_consensus) == 1
        assert len(g.context_consensus) == 1
        assert {v.conflict_type for v in g.conflicts} == {"Number", "Causal wording", "Certainty"}

    def test_normalize_conflict_type_aliases(self):
        assert normalize_conflict_type("C1") == "Number"
        assert normalize_conflict_type("direction_mutation") == "Direction"
        assert normalize_conflict_type("significance_flip") == "Significance"
        assert normalize_conflict_type("qualifier_dropped") == "Scope"
        assert normalize_conflict_type("causal_escalation") == "Causal wording"
        assert normalize_conflict_type("hedge") == "Certainty"
        assert normalize_conflict_type("C8") == "Attribution"
        assert normalize_conflict_type("support") is None

    def test_load_embedding_matrix_npy_and_embed_service_json(self, tmp_path):
        mat = np.random.RandomState(0).randn(20, 1024).astype(np.float32)
        npy_path = tmp_path / "batch.npy"
        np.save(npy_path, mat)

        loaded = load_embedding_matrix(npy_path, max_rows=10, seed=7)
        assert loaded.shape == (10, 1024)
        assert loaded.dtype == np.float32

        meta_path = tmp_path / "batch.json"
        meta_path.write_text(json.dumps({"embedding_npy_url": str(npy_path)}), encoding="utf-8")
        loaded_meta = load_embedding_matrix(meta_path)
        np.testing.assert_array_equal(loaded_meta, mat)

    def test_token_count_and_length_buckets(self):
        assert length_bucket(token_count("one two three")) == "short (<25)"
        assert length_bucket(30) == "medium (25-39)"
        assert length_bucket(55) == "multi_slot (40-80)"
        assert length_bucket(95) == "long (>80)"


def test_s3_npy_is_downloaded_once_and_memory_mapped(tmp_path):
    from experiments.factual_geometry.loaders import load_embedding_matrix

    src = tmp_path / "remote.npy"
    arr = np.arange(40, dtype=np.float32).reshape(10, 4)
    np.save(src, arr)

    class FakeBlobs:
        downloads = 0

        def download(self, uri, path):
            FakeBlobs.downloads += 1
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            Path(path).write_bytes(src.read_bytes())
            return Path(path)

        def get_npy(self, uri):  # must not be used for S3 .npy (full in-RAM load)
            raise AssertionError("get_npy should not be called for s3 .npy")

    blobs = FakeBlobs()
    local_dir = tmp_path / "cache"
    out = load_embedding_matrix("s3://bucket/key/embeddings.npy", blobs=blobs, local_dir=local_dir)
    again = load_embedding_matrix("s3://bucket/key/embeddings.npy", blobs=blobs, local_dir=local_dir, max_rows=3)
    np.testing.assert_array_equal(out, arr)
    assert again.shape == (3, 4)
    assert FakeBlobs.downloads == 2  # Blobs.download keeps an existing copy; the fake does not, so 2 calls
