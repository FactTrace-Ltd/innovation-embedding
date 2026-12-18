"""Synthetic checks for frozen-Harrier linear geometry. No model downloads and no S3."""

from __future__ import annotations

import numpy as np
import pytest

from experiments.factual_geometry.fof.eval_fof_benchmark import default_slices
from experiments.factual_geometry.loaders import CANONICAL_CONFLICT_TYPES, ClaimGroup, ClaimVariant
from experiments.factual_geometry.metrics import roc_auc
from experiments.factual_geometry.semantic_geometry.linear import (
    abs_projection,
    aggregate_channels,
    concept_directions,
    cpca_basis,
    equal_energy_mean,
    fisher_basis,
    pca_components,
    projector_from_basis,
    second_moment,
    subspace_energy,
    train_row_mask,
)
from experiments.factual_geometry.semantic_geometry.scoring import (
    collision_separation,
    column_auc,
    mask_metrics,
    slice_masks,
)
from experiments.factual_geometry.step2.data import build_pair_table, evaluate_scores


def test_second_moment_is_invariant_to_pair_order():
    rng = np.random.RandomState(0)
    delta = rng.normal(size=(30, 12))
    assert np.allclose(second_moment(delta), second_moment(-delta))
    assert np.allclose(second_moment(delta), second_moment(delta[::-1]))


def test_scores_are_symmetric():
    rng = np.random.RandomState(1)
    a = rng.normal(size=16)
    b = rng.normal(size=16)
    direction = rng.normal(size=16)
    direction /= np.linalg.norm(direction)
    basis = np.linalg.qr(rng.normal(size=(16, 4)))[0]
    assert abs_projection(b - a, direction)[0] == pytest.approx(abs_projection(a - b, direction)[0])
    assert subspace_energy(b - a, basis)[0] == pytest.approx(subspace_energy(a - b, basis)[0])
    channels = np.abs(rng.normal(size=(1, 7)))
    assert aggregate_channels(channels, "linf")[0] == pytest.approx(aggregate_channels(channels, "linf")[0])


def test_fit_excluded_and_held_out_fold_never_enter_the_moment():
    cv = np.array([0, 0, 1, 1, 2])
    fit_ok = np.array([True, False, True, True, False])
    mask = train_row_mask(cv, fit_ok, held_out_fold=0)
    assert mask.tolist() == [False, False, True, True, False]
    delta = np.zeros((5, 4))
    delta[1] = 100.0
    delta[4] = 50.0
    assert np.allclose(second_moment(delta[mask]), 0.0)
    assert not np.allclose(second_moment(delta), second_moment(delta[mask]))


def test_equal_energy_mean_balances_a_dominant_block():
    small = np.eye(3)
    large = 100.0 * np.eye(3)
    mixed = equal_energy_mean([small, large])
    assert np.trace(mixed) == pytest.approx(np.trace(equal_energy_mean([large, small])))
    # Each block is scaled to the mean trace before averaging, so neither trace survives unchanged.
    assert np.trace(mixed) == pytest.approx(0.5 * (np.trace(small) + np.trace(large)))


def test_planted_direction_beats_pca_when_cosine_is_above_0_99():
    rng = np.random.RandomState(2)
    p, n = 40, 500
    noise = np.linalg.qr(rng.normal(size=(p, 8)))[0]
    fact = rng.normal(size=p)
    fact = fact - noise @ (noise.T @ fact)
    fact /= np.linalg.norm(fact)
    cons = 0.25 * rng.normal(size=(n, 8)) @ noise.T
    conf = 0.25 * rng.normal(size=(n, 8)) @ noise.T + 2.0 * fact
    base = rng.normal(size=(n, p))
    base /= np.linalg.norm(base, axis=1, keepdims=True)
    step = 0.02 * fact
    moved = base + step
    cosine = np.sum(base * moved, axis=1) / np.linalg.norm(moved, axis=1)
    assert float(np.median(cosine)) > 0.99
    s_c, s_b = second_moment(conf), second_moment(cons)
    wc = cpca_basis(s_c, s_b, 1.0, 1)[:, 0]
    wf = fisher_basis(s_c, s_b, 0.1, 1)[:, 0]
    # Claim variance lives in the noise subspace, so PCA's top axis is not the planted fact.
    cloud = rng.normal(size=(400, 8)) @ noise.T
    wp = pca_components(np.vstack([cloud, cloud + 0.01 * fact]), 1)[:, 0]

    def alignment(w):
        return abs(float(np.dot(w, fact) / np.linalg.norm(w)))

    assert alignment(wc) > 0.85
    assert alignment(wf) > 0.85
    assert alignment(wp) < 0.25

    def sep(w):
        return roc_auc(-np.abs(cons @ w), -np.abs(conf @ w))

    assert sep(wc) > 0.9
    assert sep(wf) > 0.9
    assert sep(wc) > sep(wp) + 0.25
    assert sep(wf) > sep(wp) + 0.25


def test_style_projector_is_idempotent_and_removes_the_planted_shift():
    rng = np.random.RandomState(3)
    basis = np.linalg.qr(rng.normal(size=(20, 2)))[0]
    projector = projector_from_basis(basis)
    assert np.allclose(projector @ projector, projector, atol=1e-8)
    assert np.linalg.norm(projector @ basis[:, 0]) < 1e-8
    x = rng.normal(size=(80, 20))
    y = np.array([False] * 40 + [True] * 40)
    x = x.copy()
    x[y] += 4.0 * basis[:, 0]
    direction = concept_directions(x, y, 2)
    planted = basis[:, 0]
    assert abs(float(direction[:, 0] @ planted)) > 0.9
    removed = projector_from_basis(direction[:, :1])
    assert np.linalg.norm(removed @ planted) < 0.45
    gap_before = abs(float((x[y].mean(0) - x[~y].mean(0)) @ planted))
    x_removed = x @ removed
    gap_after = abs(float((x_removed[y].mean(0) - x_removed[~y].mean(0)) @ planted))
    assert gap_after < 0.25 * gap_before


def test_linf_flags_a_single_channel_spike_that_l2_absorbs():
    consensus = np.ones((1, 7))
    spike = np.zeros((1, 7))
    spike[0, 3] = 2.0
    assert aggregate_channels(spike, "l2")[0] < aggregate_channels(consensus, "l2")[0]
    assert aggregate_channels(spike, "linf")[0] > aggregate_channels(consensus, "linf")[0]
    # Log-sum-exp of seven moderate channels still beats one spike of height 2; L∞ does not average them away.


def test_collision_x_of_6_and_pair6_margin():
    dist = {1: 5.0, 2: 4.0, 3: 3.0, 4: 2.0, 5: 1.5, 7: 0.2, 6: 0.5, 8: 0.4, 9: 0.3}
    stats = collision_separation(dist)
    assert stats["x_of_6"] == 5
    assert stats["pair6_margin"] == pytest.approx(0.2 - 0.5)


def test_column_auc_matches_roc_auc():
    rng = np.random.RandomState(4)
    scores = rng.normal(size=(40, 3))
    positive = np.array([True] * 15 + [False] * 25)
    got = column_auc(scores, positive)
    for j in range(3):
        assert got[j] == pytest.approx(roc_auc(scores[positive, j], scores[~positive, j]))


def _world(n: int = 12):
    groups = []
    for i in range(n):
        ct = CANONICAL_CONFLICT_TYPES[i % len(CANONICAL_CONFLICT_TYPES)]
        sid = f"S{i:03d}"
        src = f"source {sid}"
        groups.append(
            ClaimGroup(
                seed_id=sid,
                source_text=src,
                consensus=(
                    ClaimVariant(f"{sid}-min", f"surface {sid}", "consensus", consensus_subtype="surface", metadata={"version": "min"}),
                    ClaimVariant(f"{sid}-ctx", f"context {sid}", "consensus", consensus_subtype="context", metadata={"version": "ctx"}),
                ),
                conflicts=(
                    ClaimVariant(f"{sid}-c", f"conflict {sid}", "conflict", conflict_type=ct, metadata={"version": "min"}),
                ),
                source_doi=f"10.1000/p{i // 2}",
            )
        )
    return groups


def test_slice_metrics_match_the_probe_definition():
    rng = np.random.RandomState(5)
    table = build_pair_table(_world(), None)
    scores = rng.normal(size=len(table))
    specs = [s for s in default_slices() if (s.slice_type, s.slice_name) in {("subset", "all"), ("subset", "surface"), ("conflict_type", "Number")}]
    probe = {(r["slice_type"], r["slice"]): r for r in evaluate_scores(table, scores, slices=specs)}
    masks = slice_masks(table.y, table.kind, table.version)
    for key, mask_name in {(("subset", "all"), "all"), (("subset", "surface"), "surface"), (("conflict_type", "Number"), "Number")}:
        met = mask_metrics(table.group_idx, scores, table.y, masks[mask_name])
        assert met["roc_auc"] == pytest.approx(probe[key]["roc_auc"])
        assert met["separable_rate"] == pytest.approx(probe[key]["separable_rate"])
        assert met["n_groups"] == probe[key]["n_groups"]
