"""Unit tests for the Stage 2 scaffolding (synthetic vectors on CPU, no models, no downloads)."""

from __future__ import annotations

import json

import numpy as np
import pytest

from experiments.factual_geometry.paths import ADAPTATION_DIR, PROJECT_ROOT
from experiments.factual_geometry.step2.adaptation import (
    BalancedBatchSampler,
    TrainingNotConfirmed,
    build_triplets,
    export_adapter_npz,
    length_distribution,
    overfit_flag,
    require_confirmation,
    safe_output_path,
)
from experiments.factual_geometry.step2.data import pair_cosine, restrict
from experiments.factual_geometry.step2.eval_wise_ft import (
    TEST_MARKER,
    collapse_diagnostics,
    evaluate_test_once,
    interpolate_adapter,
    interpolate_state,
    pareto_row,
    select_lambda,
)
from experiments.factual_geometry.step2.train_linear_adapter import (
    AdapterConfig,
    adapter_pair_scores,
    apply_adapter,
    sweep_alpha,
    train_adapter,
)
from experiments.factual_geometry.step2.train_lora_harrier import (
    eval_steps,
    lora_parameters,
    lr_at_step,
    preflight,
)
from experiments.factual_geometry.tests.test_step2_hybrid import DIM, make_world


@pytest.fixture(scope="module")
def world():
    groups, table, signals, _F = make_world(n_papers=80, seed=1)
    return groups, table, signals["harrier_raw"]


# ---------------------------------------------------------------------------
# Identity init and export
# ---------------------------------------------------------------------------


def test_zero_delta_reproduces_the_base_cosine_exactly(world):
    _groups, table, vecs = world
    zero = np.zeros((DIM, DIM), dtype=np.float32)
    X = np.stack(list(vecs.values()))
    np.testing.assert_array_equal(apply_adapter(X, zero), X)
    np.testing.assert_array_equal(adapter_pair_scores(table, vecs, zero), pair_cosine(table, vecs))


def test_adapter_output_is_unit_norm_and_changes_with_delta(world):
    _groups, _table, vecs = world
    X = np.stack(list(vecs.values()))
    delta = np.random.RandomState(0).normal(scale=0.05, size=(DIM, DIM)).astype(np.float32)
    Z = apply_adapter(X, delta)
    assert Z.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(Z, axis=1), 1.0, atol=1e-5)
    assert not np.allclose(Z, X)
    np.testing.assert_allclose(Z[0], (X[0] + delta @ X[0]) / np.linalg.norm(X[0] + delta @ X[0]), atol=1e-6)


def test_export_shapes_and_dtypes(tmp_path):
    delta = np.random.RandomState(0).normal(size=(1024, 1024))  # float64 in
    c = np.zeros(1024)
    W = np.random.RandomState(1).normal(size=(1024, 256))
    path = export_adapter_npz(tmp_path / "adapter.npz", delta, c=c, W=W, meta={"alpha": 0.01}, root_check=False)
    with np.load(path, allow_pickle=False) as arc:
        assert set(arc.files) == {"delta_W", "c", "W", "meta"}
        assert arc["delta_W"].shape == (1024, 1024) and arc["delta_W"].dtype == np.float32
        assert arc["c"].shape == (1024,) and arc["c"].dtype == np.float32
        assert arc["W"].shape == (1024, 256) and arc["W"].dtype == np.float32
        assert json.loads(str(arc["meta"])) == {"alpha": 0.01}
    only_delta = export_adapter_npz(tmp_path / "delta.npz", delta, root_check=False)
    with np.load(only_delta, allow_pickle=False) as arc:
        assert set(arc.files) == {"delta_W", "meta"}


def test_export_rejects_bad_input(tmp_path):
    with pytest.raises(ValueError, match="square"):
        export_adapter_npz(tmp_path / "a.npz", np.zeros((4, 5)), root_check=False)
    with pytest.raises(ValueError, match="both c and W"):
        export_adapter_npz(tmp_path / "a.npz", np.zeros((4, 4)), c=np.zeros(4), root_check=False)
    with pytest.raises(ValueError, match="do not match"):
        export_adapter_npz(tmp_path / "a.npz", np.zeros((4, 4)), c=np.zeros(4), W=np.zeros((5, 2)), root_check=False)
    with pytest.raises(ValueError, match="non-finite"):
        export_adapter_npz(tmp_path / "a.npz", np.full((4, 4), np.nan), root_check=False)


def test_outputs_cannot_leave_the_adaptation_directory(tmp_path):
    assert safe_output_path(ADAPTATION_DIR / "linear_adapter" / "x.npz").is_relative_to(ADAPTATION_DIR.resolve())
    for bad in (tmp_path / "x.npz", PROJECT_ROOT / "services" / "cpu" / "fingerprint" / "pca_itq_params.npz", ADAPTATION_DIR / ".." / ".." / "x.npz"):
        with pytest.raises(ValueError, match="Refusing to write"):
            safe_output_path(bad)
    with pytest.raises(ValueError, match="Refusing to write"):
        export_adapter_npz(tmp_path / "x.npz", np.zeros((4, 4)))
    assert not (tmp_path / "x.npz").exists()


# ---------------------------------------------------------------------------
# Training is opt-in
# ---------------------------------------------------------------------------


def test_training_needs_explicit_confirmation(world):
    _groups, table, vecs = world
    train = build_triplets(table, "train")
    val_table, _ = restrict(table, (table.split == "val") & table.fit_ok)
    X = np.stack([vecs[t] for t in train.texts])
    with pytest.raises(TrainingNotConfirmed):
        require_confirmation(False, "x")
    with pytest.raises(TrainingNotConfirmed):
        train_adapter(train, X, val_table, vecs, AdapterConfig())
    with pytest.raises(TrainingNotConfirmed):
        sweep_alpha(train, X, val_table, vecs, AdapterConfig())


def test_triplets_respect_the_split_and_the_fit_mask(world):
    _groups, table, _vecs = world
    train = build_triplets(table, "train")
    train_ids = set(table.seed_id[(table.split == "train") & table.fit_ok])
    assert set(train.seed_id) == train_ids
    assert len(train) == 4 * len(train_ids)  # 2 paraphrases x 2 contradictions per claim
    assert not set(train.seed_id) & set(table.seed_id[~table.fit_ok])
    test_all = build_triplets(table, "test", respect_fit_mask=False)
    assert set(table.seed_id[~table.fit_ok]) <= set(test_all.seed_id)
    assert not set(build_triplets(table, "test").seed_id) & set(table.seed_id[~table.fit_ok])


def test_balanced_sampler_is_one_per_claim_and_balanced(world):
    _groups, table, _vecs = world
    train = build_triplets(table, "train")
    sampler = BalancedBatchSampler(train, batch_size=16, seed=0)
    counts: dict[str, int] = {}
    kinds: dict[str, int] = {}
    for _ in range(300):
        idx = sampler.sample()
        assert len(idx) == 16
        assert len(set(train.seed_id[idx])) == len(idx)
        for i in idx:
            counts[train.neg_type[i]] = counts.get(train.neg_type[i], 0) + 1
            kinds[train.pos_kind[i]] = kinds.get(train.pos_kind[i], 0) + 1
    assert len(counts) == 7
    assert max(counts.values()) / min(counts.values()) < 1.3
    assert max(kinds.values()) / min(kinds.values()) < 1.15
    again = BalancedBatchSampler(train, batch_size=16, seed=0)
    np.testing.assert_array_equal(again.sample(), BalancedBatchSampler(train, batch_size=16, seed=0).sample())


def test_length_distribution_reports_every_role(world):
    _groups, table, _vecs = world
    rows = length_distribution(table, "train")
    assert {r["kind"] for r in rows} >= {"surface", "context", "Number"}
    ctx = next(r for r in rows if r["kind"] == "context")
    surf = next(r for r in rows if r["kind"] == "surface")
    assert ctx["cand_to_source_ratio_p50"] > surf["cand_to_source_ratio_p50"]


def test_training_runs_on_synthetic_vectors_and_never_returns_worse_than_identity(world):
    pytest.importorskip("torch")
    _groups, table, vecs = world
    train = build_triplets(table, "train")
    val_table, _ = restrict(table, (table.split == "val") & table.fit_ok)
    X = np.stack([vecs[t] for t in train.texts])
    cfg = AdapterConfig(input_cache="raw", lr=5e-3, batch_size=16, max_epochs=3, evals_per_epoch=2, patience=3, device="cpu", general_mix_ratio=0.2)
    res = train_adapter(train, X, val_table, vecs, cfg, general_vectors=X, confirm_train=True)
    assert res.delta_w.shape == (DIM, DIM) and res.delta_w.dtype == np.float32
    assert res.history[0]["step"] == 0 and len(res.history) > 1
    assert {"train_auc", "val_auc", "overfit_flag", "frobenius", "anchor_loss"} <= set(res.history[1])
    assert res.best_objective["objective"] >= res.baseline_objective["objective"]
    if res.best_step == 0:
        assert not res.delta_w.any()
    best, table_rows = sweep_alpha(train, X, val_table, vecs, cfg, alphas=(1.0, 1e-3), general_vectors=X, confirm_train=True)
    assert [r["alpha"] for r in table_rows] == [1.0, 1e-3]
    assert best.best_objective["objective"] == max(r["val_objective"] for r in table_rows)
    with pytest.raises(ValueError, match="general_vectors"):
        train_adapter(train, X, val_table, vecs, cfg, confirm_train=True)


def test_overfit_flag():
    assert overfit_flag(0.90, 0.84) and not overfit_flag(0.90, 0.86) and not overfit_flag(0.5, 0.9)


# ---------------------------------------------------------------------------
# WiSE-FT
# ---------------------------------------------------------------------------


def test_weight_interpolation():
    base = {"w": np.zeros((2, 2)), "b": np.ones(2)}
    tuned = {"w": np.full((2, 2), 2.0), "b": np.full(2, 3.0)}
    np.testing.assert_array_equal(interpolate_state(base, tuned, 0.0)["w"], base["w"])
    np.testing.assert_array_equal(interpolate_state(base, tuned, 1.0)["b"], tuned["b"])
    np.testing.assert_allclose(interpolate_state(base, tuned, 0.4)["b"], 1.8)
    delta = np.arange(4, dtype=np.float32).reshape(2, 2)
    np.testing.assert_allclose(interpolate_adapter(delta, 0.6), 0.6 * delta)
    with pytest.raises(ValueError, match="different parameters"):
        interpolate_state(base, {"w": tuned["w"]}, 0.5)
    with pytest.raises(ValueError, match="Shape mismatch"):
        interpolate_state(base, {"w": np.zeros((3, 3)), "b": tuned["b"]}, 0.5)


def test_pareto_row_at_lambda_zero_is_the_frozen_model(world):
    _groups, table, vecs = world
    val_table, _ = restrict(table, (table.split == "val") & table.fit_ok)
    delta = np.random.RandomState(0).normal(scale=0.3, size=(DIM, DIM)).astype(np.float32)
    row0, base_rows = pareto_row(0.0, delta, val_table, vecs, None, diag_vectors=np.stack(list(vecs.values())))
    assert row0["val_regression"] == 0.0
    head = next(r for r in base_rows if r["slice"] == "all")
    assert row0["val_roc_auc"] == head["roc_auc"]
    assert {"top_pc_variance", "cos_p5", "cos_p50", "cos_p95"} <= set(row0)
    row1, _ = pareto_row(1.0, delta, val_table, vecs, base_rows)
    assert row1["val_objective"] <= row1["val_mean"]
    assert row1["val_roc_auc"] != row0["val_roc_auc"]


def test_select_lambda_prefers_the_frozen_model_on_ties():
    rows = [{"lambda": 0.0, "val_objective": 0.60}, {"lambda": 0.4, "val_objective": 0.70}, {"lambda": 0.8, "val_objective": 0.70005}, {"lambda": 1.0, "val_objective": 0.65}]
    assert select_lambda(rows) == 0.4
    assert select_lambda([{"lambda": 0.0, "val_objective": 0.6}, {"lambda": 1.0, "val_objective": 0.6}]) == 0.0


def test_collapse_diagnostics_detect_a_collapsed_space():
    rng = np.random.RandomState(0)
    healthy = collapse_diagnostics(rng.normal(size=(600, 32)), head=8)
    collapsed = collapse_diagnostics(rng.normal(size=(600, 32)) * 0.05 + np.ones(32), head=8)
    assert collapsed["cos_p50"] > 0.9 > healthy["cos_p95"]
    assert abs(healthy["cos_p50"]) < 0.1
    assert 0.0 < healthy["itq_bit_balance_min"] <= healthy["itq_bit_balance_max"] < 1.0


def test_test_split_is_scored_once(world, tmp_path):
    _groups, table, vecs = world
    test_table, _ = restrict(table, table.split == "test")
    delta = np.zeros((DIM, DIM), dtype=np.float32)
    rows = evaluate_test_once(tmp_path, 0.4, delta, test_table, vecs)
    assert {r["model"] for r in rows} == {"adapter λ=0.4", "frozen (λ=0)"}
    assert (tmp_path / TEST_MARKER).exists()
    with pytest.raises(RuntimeError, match="already evaluated"):
        evaluate_test_once(tmp_path, 0.4, delta, test_table, vecs)
    assert evaluate_test_once(tmp_path, 0.4, delta, test_table, vecs, force=True)


# ---------------------------------------------------------------------------
# LoRA helpers (the loop itself needs peft and is not run here)
# ---------------------------------------------------------------------------


def test_lr_schedule_warms_up_then_decays():
    lrs = [lr_at_step(s, 100, 1e-4, 0.1) for s in range(100)]
    assert lrs[0] == pytest.approx(1e-5) and lrs[9] == pytest.approx(1e-4)
    assert all(a <= b for a, b in zip(lrs[:10], lrs[1:10]))
    assert all(a >= b for a, b in zip(lrs[10:], lrs[11:]))
    assert lrs[-1] < 1e-6


def test_validation_runs_every_quarter_epoch():
    assert eval_steps(100, 2) == [25, 50, 75, 100, 125, 150, 175, 200]
    assert eval_steps(3, 1) == [1, 2, 3]
    assert eval_steps(10, 1, evals_per_epoch=4)[-1] == 10


def test_lora_parameter_filter():
    named = {"encoder.layer.0.q_proj.weight": 1, "encoder.layer.0.q_proj.lora_A.default.weight": 2, "encoder.layer.0.q_proj.lora_B.default.weight": 3}
    assert sorted(lora_parameters(named).values()) == [2, 3]
    assert sorted(lora_parameters(list(named.items())).values()) == [2, 3]


def test_lora_preflight_reports_missing_packages():
    check = preflight()
    assert set(check) >= {"peft", "torch", "sentence_transformers", "ready"}
    if not check["peft"]:
        assert not check["ready"] and "make lock" in check["action"]
