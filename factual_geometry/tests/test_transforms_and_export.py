"""Unit tests for Component F: unsupervised geometric transforms & drop-in PCAITQ .npz export."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from experiments.factual_geometry.loaders import load_curated_fixture
from experiments.factual_geometry.transforms import (
    AllButTheTopTransform,
    DualSubspaceTransform,
    PCAWhiteningTransform,
    StandardPCAITQTransform,
    ZCAWhiteningTransform,
    benchmark_transforms,
    export_pca_itq_npz,
    render_transforms_markdown,
    verify_pca_itq_compatibility,
)
from services.cpu.fingerprint.pca_itq import PARAMS_PATH, PCAITQ, load_params

DIM = 1024
BITS = 256
FIXTURES_DIR = Path(__file__).resolve().parents[1] / "fixtures"


def _make_anisotropic_corpus(n: int = 1200, dim: int = DIM, seed: int = 7) -> np.ndarray:
    """Anisotropic Gaussian corpus with strong top-PC variance (mimicking Harrier anisotropy)."""
    rng = np.random.RandomState(seed)
    scales = np.geomspace(3.0, 0.1, dim).astype(np.float32)
    X = rng.randn(n, dim).astype(np.float32) * scales[None, :]
    # Add non-zero mean vector
    X += rng.randn(dim).astype(np.float32) * 0.25
    # L2 normalize like Harrier embeddings
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    return (X / np.maximum(norms, 1e-12)).astype(np.float32)


class TestGeometricTransforms:
    def test_abtt_removes_top_k_components(self):
        X = _make_anisotropic_corpus(n=600, dim=128, seed=1)
        tf = AllButTheTopTransform(remove_top_k=10, bits=32, itq_iters=10, seed=42).fit(X)

        Y = tf.transform_continuous(X)
        assert Y.shape == X.shape
        # Projections of transformed vectors onto removed top-10 PCs should be ~0
        assert tf.top_components_ is not None
        leakage = np.abs(Y @ tf.top_components_).max()
        assert leakage < 1e-5

        # W columns are also strictly orthogonal to the removed top-10 PCs
        _, W = tf.to_pca_itq_params()
        assert np.abs(tf.top_components_.T @ W).max() < 1e-5

    def test_pca_and_zca_whitening_equalize_variance(self):
        X = _make_anisotropic_corpus(n=800, dim=64, seed=2)

        pca_w = PCAWhiteningTransform(bits=32, eps=1e-6, itq_iters=10, seed=42).fit(X)
        Z_pca = pca_w.transform_continuous(X)
        cov_pca = (Z_pca.T @ Z_pca) / len(Z_pca)
        np.testing.assert_allclose(cov_pca, np.eye(32), atol=5e-2)

        zca_w = ZCAWhiteningTransform(bits=32, eps=1e-5, itq_iters=10, seed=42).fit(X)
        assert zca_w.M_zca_ is not None
        np.testing.assert_allclose(zca_w.M_zca_, zca_w.M_zca_.T, atol=1e-4)
        Z_zca = zca_w.transform_continuous(X)
        cov_zca = (Z_zca.T @ Z_zca) / len(Z_zca)
        np.testing.assert_allclose(cov_zca, np.eye(64), atol=1e-1)

    def test_dual_subspace_128_plus_128_structure(self):
        X = _make_anisotropic_corpus(n=600, dim=DIM, seed=3)
        dual = DualSubspaceTransform(
            retrieval_bits=128,
            factual_bits=128,
            factual_mode="tail_only",
            itq_iters=10,
            seed=42,
        ).fit(X)

        c, W = dual.to_pca_itq_params()
        assert c.shape == (DIM,)
        assert W.shape == (DIM, BITS)
        assert dual.W_retrieval_ is not None and dual.W_factual_ is not None
        np.testing.assert_array_equal(W[:, :128], dual.W_retrieval_)
        np.testing.assert_array_equal(W[:, 128:], dual.W_factual_)

        bits = dual.transform_bits(X[:5])
        split = dual.split_hamming_distances(bits[0], bits[1])
        # Full 256-bit normalized Hamming distance must equal average of the two 128-bit halves
        assert split["full_code"] == pytest.approx(
            0.5 * (split["retrieval_slice"] + split["factual_slice"]), abs=1e-12
        )


class TestDropInNpzExportAndPCAITQParity:
    @pytest.mark.parametrize(
        "transform_factory",
        [
            lambda: StandardPCAITQTransform(bits=BITS, itq_iters=10, seed=42),
            lambda: AllButTheTopTransform(remove_top_k=10, bits=BITS, itq_iters=10, seed=42),
            lambda: PCAWhiteningTransform(bits=BITS, eps=1e-4, itq_iters=10, seed=42),
            lambda: ZCAWhiteningTransform(bits=BITS, eps=1e-4, itq_iters=10, seed=42),
            lambda: DualSubspaceTransform(
                retrieval_bits=128,
                factual_bits=128,
                factual_mode="whitened_tail",
                abtt_k=10,
                eps=1e-4,
                itq_iters=10,
                seed=42,
            ),
        ],
    )
    def test_export_roundtrip_bit_for_bit_compatible_with_production_pcaitq(
        self, tmp_path, transform_factory
    ):
        X = _make_anisotropic_corpus(n=500, dim=DIM, seed=5)
        tf = transform_factory().fit(X)
        c, W = tf.to_pca_itq_params()

        npz_path = tmp_path / f"{tf.name}.npz"
        fit_id = export_pca_itq_npz(npz_path, c, W)
        assert len(fit_id) == 16

        # Verify via helper (checks both services.cpu.fingerprint.pca_itq & claim_matcher.fingerprint)
        summary = verify_pca_itq_compatibility(npz_path, X[:32])
        assert summary["bit_exact_match"] is True
        assert summary["fit_id"] == fit_id
        assert summary["c_shape"] == (DIM,)
        assert summary["W_shape"] == (DIM, BITS)
        assert summary["c_dtype"] == "float32"
        assert summary["W_dtype"] == "float32"

        # Independent direct check via production PCAITQ class
        loaded_c, loaded_W = load_params(npz_path)
        prod_fp = PCAITQ(hash_size=BITS, seed=42, params=(loaded_c, loaded_W))
        np.testing.assert_array_equal(prod_fp.bits(X[:32]), tf.transform_bits(X[:32]))
        assert len(prod_fp.fp_hex(X[:32])[0]) == 64

    def test_export_rejects_bad_shapes_and_nans(self, tmp_path):
        with pytest.raises(ValueError, match="Expected c shape"):
            export_pca_itq_npz(tmp_path / "bad.npz", np.zeros(512), np.zeros((1024, 256)))
        with pytest.raises(ValueError, match="Expected W shape"):
            export_pca_itq_npz(tmp_path / "bad.npz", np.zeros(1024), np.zeros((1024, 128)))
        bad_W = np.zeros((1024, 256), dtype=np.float32)
        bad_W[0, 0] = np.nan
        with pytest.raises(ValueError, match="non-finite"):
            export_pca_itq_npz(tmp_path / "bad.npz", np.zeros(1024), bad_W)

    def test_benchmark_transforms_end_to_end_synthetic(self):
        groups = load_curated_fixture(FIXTURES_DIR / "probe_sanity.json")[:4]
        corpus = _make_anisotropic_corpus(n=500, dim=DIM, seed=13)
        rng = np.random.RandomState(21)
        vec_map = {}
        for i, g in enumerate(groups):
            base = corpus[i]
            vec_map[g.source_text] = base
            for v in g.consensus:
                scale = 0.08 if v.consensus_subtype == "surface" else 0.35
                vec = base + scale * rng.randn(DIM).astype(np.float32)
                vec_map[v.text] = (vec / np.linalg.norm(vec)).astype(np.float32)
            for v in g.conflicts:
                vec = base + 0.18 * rng.randn(DIM).astype(np.float32)
                vec_map[v.text] = (vec / np.linalg.norm(vec)).astype(np.float32)

        rows, fitted = benchmark_transforms(
            groups,
            corpus,
            vectors_by_text=vec_map,
            prod_params_path=PARAMS_PATH,
            bits=BITS,
            abtt_k=10,
            distractor_vecs=corpus[50:150],
        )
        names = [r.transform_name for r in rows]
        assert "prod_pca_itq_npz" in names
        assert "abtt_k10" in names
        assert "pca_whitening" in names
        assert "zca_whitening" in names
        assert any(n.startswith("dual_128ret_128") for n in names)
        assert len(fitted) == 6
        assert "Dual-Subspace" in render_transforms_markdown(rows)


def _brute_force_step1_recall(groups, vec_map, c, W, distractor_vecs=None, bit_slice=None, k=1):
    """Reference implementation: explicit per-pair Hamming distances (the pre-vectorized logic)."""
    sl = bit_slice if bit_slice is not None else slice(None)
    src = np.stack([vec_map[g.source_text] for g in groups]).astype(np.float32)
    pool = src if distractor_vecs is None else np.vstack([src, distractor_vecs.astype(np.float32)])
    pool_bits = (((pool - c) @ W) > 0)[:, sl]
    hits = total = 0
    for src_idx, group in enumerate(groups):
        for v in list(group.consensus) + list(group.conflicts):
            q = (((vec_map[v.text].astype(np.float32) - c) @ W) > 0)[sl]
            d = np.sum(q[None, :] != pool_bits, axis=1)
            rank = int(np.sum(d < d[src_idx])) + 1
            hits += int(rank <= k)
            total += 1
    return hits / total


def test_step1_recall_vectorized_matches_bruteforce():
    from experiments.factual_geometry.loaders import ClaimGroup, ClaimVariant
    from experiments.factual_geometry.transforms import _step1_recall_at_k

    rng = np.random.default_rng(0)
    dim, bits = 64, 32
    W = rng.standard_normal((dim, bits)).astype(np.float32)
    c = np.zeros(dim, dtype=np.float32)
    groups, vec_map = [], {}
    for i in range(20):
        src = f"src-{i}"
        vec_map[src] = rng.standard_normal(dim).astype(np.float32)
        cons, conf = [], []
        for j in range(3):
            t = f"cons-{i}-{j}"
            vec_map[t] = vec_map[src] + 0.3 * rng.standard_normal(dim).astype(np.float32)
            cons.append(ClaimVariant(variant_id=t, text=t, role="consensus", consensus_subtype="surface"))
        for j in range(2):
            t = f"conf-{i}-{j}"
            vec_map[t] = vec_map[src] + 0.8 * rng.standard_normal(dim).astype(np.float32)
            conf.append(ClaimVariant(variant_id=t, text=t, role="conflict", conflict_type="Number"))
        groups.append(ClaimGroup(seed_id=f"g{i}", source_text=src, consensus=tuple(cons), conflicts=tuple(conf)))
    distractors = rng.standard_normal((15, dim)).astype(np.float32)

    for sl in (None, slice(0, 16), slice(16, 32)):
        for k in (1, 3):
            fast = _step1_recall_at_k(groups, vec_map, c, W, distractor_vecs=distractors, bit_slice=sl, k=k)
            slow = _brute_force_step1_recall(groups, vec_map, c, W, distractor_vecs=distractors, bit_slice=sl, k=k)
            assert fast == pytest.approx(slow)


def test_pilot_version_min_maps_to_surface_and_ctx_to_context():
    from experiments.factual_geometry.loaders import infer_consensus_subtype

    assert infer_consensus_subtype(version="min") == "surface"
    assert infer_consensus_subtype(version="MIN") == "surface"
    assert infer_consensus_subtype(version="ctx") == "context"
