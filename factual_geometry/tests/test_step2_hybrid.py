"""Unit tests for the Stage 1 hybrid benchmark (synthetic vectors, no models, no downloads)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from experiments.factual_geometry.encoder import l2_normalize
from experiments.factual_geometry.fof.eval_fof_benchmark import (
    compute_group_geometry,
    default_slices,
    slice_metrics,
)
from experiments.factual_geometry.loaders import CANONICAL_CONFLICT_TYPES, ClaimGroup, ClaimVariant
from experiments.factual_geometry.step2 import numeric_features as nf
from experiments.factual_geometry.step2.data import (
    BALANCED_SLICES,
    balanced_objective,
    build_pair_table,
    evaluate_scores,
    restrict,
    version_matched_tables,
)
from experiments.factual_geometry.step2.eval_step2_hybrid import (
    LR_FEATURE_SETS,
    Method,
    build_methods,
    ecdf,
    end_to_end_rows,
    fit_logistic,
    fof_bench_rows,
    fold_summary,
    full_fit,
    numeric_flag_table,
    oof_scores,
    pilot_features,
    render_report,
)
from experiments.factual_geometry.step2.splits import build_splits

DIM = 24


def make_world(n_papers: int = 60, seed: int = 0):
    """Synthetic pilot: each claim has a surface and a context paraphrase and min/ctx contradictions."""
    rng = np.random.RandomState(seed)
    groups, vecs = [], {}
    k = 0
    for paper in range(n_papers):
        for _ in range(1 + paper % 2):
            sid = f"S{k:04d}"
            ct = CANONICAL_CONFLICT_TYPES[k % len(CANONICAL_CONFLICT_TYPES)]
            number = 10 + k
            src = f"claim {sid} measured {number}% in the cohort"
            base = rng.normal(size=DIM)
            texts = {
                "src": (src, 0.0),
                "min": (f"claim {sid} measured {number}% in this cohort", 0.15),
                "ctx": (f"in a study of {300 + k} adults, claim {sid} measured {number}%", 0.6),
                "xmin": (f"claim {sid} measured {number + 7}% in the cohort" if ct == "Number" else f"claim {sid} did not measure {number}% in the cohort", 0.3),
                "xctx": (f"in a study of {300 + k} adults, claim {sid} measured {number + 7}%" if ct == "Number" else f"in a study of {300 + k} adults, claim {sid} did not measure {number}%", 0.7),
            }
            for text, noise in texts.values():
                vecs[text] = l2_normalize(base + noise * rng.normal(size=DIM))[0]
            groups.append(
                ClaimGroup(
                    seed_id=sid,
                    source_text=src,
                    consensus=(
                        ClaimVariant(f"{sid}-min", texts["min"][0], "consensus", consensus_subtype="surface", metadata={"version": "min"}),
                        ClaimVariant(f"{sid}-ctx", texts["ctx"][0], "consensus", consensus_subtype="context", metadata={"version": "ctx"}),
                    ),
                    conflicts=(
                        ClaimVariant(f"{sid}-Xmin", texts["xmin"][0], "conflict", conflict_type=ct, metadata={"version": "min"}),
                        ClaimVariant(f"{sid}-Xctx", texts["xctx"][0], "conflict", conflict_type=ct, metadata={"version": "ctx"}),
                    ),
                    source_doi=f"10.1000/p{paper}",
                )
            )
            k += 1
    splits = {r.seed_id: r for r in build_splits(groups, exclude_keys=["10.1000/p3"])}
    table = build_pair_table(groups, splits)
    signals = {"harrier_raw": vecs, "harrier_prompted": vecs, "fof": {t: l2_normalize(v + 0.2 * rng.normal(size=DIM))[0] for t, v in vecs.items()}}
    return groups, table, signals, pilot_features(table, signals)


@pytest.fixture(scope="module")
def world():
    return make_world()


# ---------------------------------------------------------------------------
# Pair table and metrics
# ---------------------------------------------------------------------------


def test_pair_table_layout(world):
    groups, table, _signals, _F = world
    assert len(table) == 4 * len(groups)
    assert table.y.tolist()[:4] == [1, 1, 0, 0]
    assert set(table.kind[table.y == 1]) == {"surface", "context"}
    assert set(table.version) == {"min", "ctx"}
    assert (~table.fit_ok).sum() == 4 * sum(g.source_doi == "10.1000/p3" for g in groups)
    for rows in table.group_rows():
        assert len(set(table.seed_id[rows])) == 1 and len(set(table.cv_fold[rows])) == 1


def test_cosine_scores_reproduce_the_existing_group_geometry(world):
    groups, table, signals, F = world
    ref = compute_group_geometry(groups, signals["harrier_raw"])
    rows = {(r["slice_type"], r["slice"]): r for r in evaluate_scores(table, F["raw"])}
    for spec in default_slices():
        want = slice_metrics(ref, spec)
        got = rows[(spec.slice_type, spec.slice_name)]
        for key in ("n_groups", "separable_rate", "roc_auc", "pref_rate"):
            assert got[key] == pytest.approx(want[key], nan_ok=True, abs=1e-6)


def test_per_fold_rows_partition_the_groups(world):
    _groups, table, _signals, F = world
    rows = [r for r in evaluate_scores(table, F["raw"], by_fold=True) if r["slice"] == "all"]
    pooled = next(r for r in rows if r["fold"] == "pooled")
    assert sum(r["n_groups"] for r in rows if r["fold"] != "pooled") == pooled["n_groups"]
    summary = fold_summary([{"method": "m", "family": "single", **r} for r in rows])[0]
    folds = [r["separable_rate"] for r in rows if r["fold"] != "pooled"]
    assert summary["separable_rate_fold_mean"] == pytest.approx(np.mean(folds))
    assert summary["separable_rate_fold_std"] == pytest.approx(np.std(folds, ddof=1))


def test_restrict_and_style_matched_views(world):
    _groups, table, _signals, _F = world
    sub, idx = restrict(table, (table.kind == "surface") | (table.y == 0))
    assert len(sub) == 3 * len(sub.groups)
    assert (table.variant_id[idx] == sub.variant_id).all()
    views = version_matched_tables(table)
    assert len(views) == 4
    matched_min, _ = views["matched_min (surface vs min conflicts)"]
    assert set(matched_min.version) == {"min"} and all(len(g.consensus) == 1 and len(g.conflicts) == 1 for g in matched_min.groups)


def test_balanced_objective_penalizes_a_regressing_slice():
    base = [{"slice_type": t, "slice": s, "roc_auc": 0.6} for t, s in BALANCED_SLICES]
    better = [{**r, "roc_auc": 0.7} for r in base]
    lopsided = [{**r, "roc_auc": 0.9 if r["slice"] != "context" else 0.4} for r in base]
    assert balanced_objective(better, base)["objective"] == pytest.approx(0.7)
    out = balanced_objective(lopsided, base)
    assert out["mean"] > 0.7 and out["regression"] == pytest.approx(0.2) and out["worst_slice_drop"] == pytest.approx(0.2)
    assert out["objective"] == pytest.approx(out["mean"] - 0.2)
    assert out["objective"] < balanced_objective(better, base)["objective"]


# ---------------------------------------------------------------------------
# Out-of-fold fitting
# ---------------------------------------------------------------------------


def test_oof_fits_never_see_the_test_fold_or_eval_only_rows(world):
    _groups, table, _signals, F = world
    seen: list[np.ndarray] = []
    F_id = {**F, "row": np.arange(len(table), dtype=np.float64)}

    def fit(Ftr, y, groups):
        seen.append(Ftr["row"].astype(int))
        assert len(y) == len(groups) == len(Ftr["row"])
        return lambda X: X["row"]

    scores = oof_scores(Method("spy", "spy", "single", "nothing", fit), F_id, table.y, table.cv_fold, table.fit_ok, table.group_key)
    assert len(seen) == len(set(table.cv_fold.tolist()))
    assert (scores == np.arange(len(table))).all()
    for k, train_rows in zip(sorted(set(table.cv_fold.tolist())), seen):
        assert not (table.cv_fold[train_rows] == k).any()
        assert table.fit_ok[train_rows].all()
        assert not set(table.group_key[train_rows]) & set(table.group_key[table.cv_fold == k])
        assert len(train_rows) == ((table.cv_fold != k) & table.fit_ok).sum()


def test_scaler_and_logistic_regression_are_fitted_on_train_folds_only(world):
    _groups, table, _signals, F = world
    names = LR_FEATURE_SETS["lr_prompted_fof_numeric"]
    lr = next(m for m in build_methods() if m.name == "lr_prompted_fof_numeric")
    scores = oof_scores(lr, F, table.y, table.cv_fold, table.fit_ok, table.group_key)
    assert np.isfinite(scores).all()
    folds = sorted(set(table.cv_fold.tolist()))
    assert len(lr.info) == len(folds)
    for k, info in zip(folds, lr.info):
        train = (table.cv_fold != k) & table.fit_ok
        assert info["n_train_rows"] == train.sum()
        for n in names:
            assert info["scaler_mean"][n] == pytest.approx(F[n][train].mean())
            if F[n][train].std() > 0:
                assert info["scaler_scale"][n] == pytest.approx(F[n][train].std())

    # Corrupting a fold's own features and labels must leave the model that scores it unchanged.
    k = folds[0]
    test = table.cv_fold == k
    F_bad = {n: v.copy() for n, v in F.items()}
    for n in names:
        F_bad[n][test] = 1e3
    y_bad = table.y.copy()
    y_bad[test] = 1 - y_bad[test]
    lr2 = next(m for m in build_methods() if m.name == "lr_prompted_fof_numeric")
    oof_scores(lr2, F_bad, y_bad, table.cv_fold, table.fit_ok, table.group_key)
    assert lr2.info[0]["coef"] == pytest.approx(lr.info[0]["coef"])
    assert lr2.info[0]["scaler_mean"] == pytest.approx(lr.info[0]["scaler_mean"])
    assert lr2.info[0]["C"] == lr.info[0]["C"]


def test_fit_logistic_picks_c_by_grouped_inner_cv():
    rng = np.random.RandomState(0)
    n = 300
    y = rng.randint(0, 2, n)
    F = {"a": y + rng.normal(scale=0.8, size=n), "b": rng.normal(size=n)}
    groups = np.array([f"g{i // 3}" for i in range(n)], dtype=object)
    scorer, info = fit_logistic(F, y, groups, ("a", "b"))
    assert set(info["inner_auc"]) == {"0.01", "0.1", "1.0", "10.0"}
    assert info["C"] in (0.01, 0.1, 1.0, 10.0)
    assert info["coef"]["a"] > abs(info["coef"]["b"])
    assert scorer(F).shape == (n,)


def test_ecdf_ranks_against_training_values_only():
    rank = ecdf(np.array([0.1, 0.2, 0.3, 0.4]))
    assert rank(np.array([0.0, 0.25, 0.3, 9.0])).tolist() == [0.0, 0.5, 0.625, 1.0]


def test_methods_declare_what_they_fit(world):
    _groups, table, _signals, F = world
    methods = build_methods()
    assert {m.family for m in methods} == {"single", "zero_param", "oof_lr"}
    assert all(len(names) <= 4 for names in LR_FEATURE_SETS.values())
    assert [m.name for m in build_methods(with_fof=False) if "fof" in m.name] == []
    for m in methods:
        scorer = full_fit(m, F, table.y, table.fit_ok, table.group_key)
        assert scorer(F).shape == (len(table),)


def test_numeric_gate_demotes_flagged_pairs(world):
    _groups, table, _signals, F = world
    gate = next(m for m in build_methods() if m.name == "gate_asym_1")
    scores = full_fit(gate, F, table.y, table.fit_ok, table.group_key)(F)
    flagged = F["num_flag_asym"] > 0
    assert flagged.any() and (~flagged).any()
    assert scores[flagged].max() < scores[~flagged].min() + 1e-12
    # Context paraphrases add a sample size: flagged symmetrically, not asymmetrically.
    ctx = table.kind == "context"
    assert (F["num_flag_sym"][ctx] > 0).all() and (F["num_flag_asym"][ctx] == 0).all()
    number = table.kind == "Number"
    assert (F["num_flag_asym"][number] > 0).all()


def test_numeric_flag_table(world):
    _groups, table, _signals, F = world
    rows = {r["slice"]: r for r in numeric_flag_table("pilot", table.kind, table.version, table.y, F)}
    assert rows["surface"]["label"] == "paraphrase" and rows["surface"]["num_flag_asym"] == 0.0
    assert rows["Number"]["label"] == "contradiction" and rows["Number"]["num_flag_asym"] == 1.0
    assert rows["all conflicts (min)"]["n_pairs"] == (table.y == 0).sum() // 2


# ---------------------------------------------------------------------------
# End to end and OOD tables
# ---------------------------------------------------------------------------


def test_end_to_end_joint_separability(world):
    _groups, table, _signals, F = world
    scores = {"m": np.where(table.y == 1, 1.0, 0.0)}  # a perfect Step-2 scorer
    metrics = [{"method": "m", **r} for r in evaluate_scores(table, scores["m"])]
    ranks = np.zeros(len(table), dtype=np.int64)
    perfect = {r["subset"]: r for r in end_to_end_rows(table, ranks, scores, metrics, [100])}
    assert perfect["all"]["joint_sep"] == 1.0 and perfect["all"]["product_recall_x_sep"] == 1.0

    first_group = table.group_rows()[0]
    ranks[first_group[table.kind[first_group] == "context"]] = 500  # Step 1 misses one context paraphrase
    rows = {r["subset"]: r for r in end_to_end_rows(table, ranks, scores, metrics, [100])}
    n = len(table.groups)
    assert rows["all"]["joint_sep"] == pytest.approx((n - 1) / n)
    assert rows["context"]["joint_sep"] == pytest.approx((n - 1) / n)
    assert rows["surface"]["joint_sep"] == 1.0
    assert rows["all"]["recall_paraphrase"] == pytest.approx(1 - 1 / (2 * n))


def test_fof_bench_rows():
    triplets = [{"source": "arxiv"}, {"source": "arxiv"}, {"source": "pubmed"}, {"source": "pubmed"}]
    rows = {(r["method"], r["source"]): r for r in fof_bench_rows(triplets, {"m": np.array([0.9, 0.2, 0.8, 0.5])}, {"m": np.array([0.1, 0.4, 0.3, 0.5])})}
    assert rows[("m", "all")]["triplet_accuracy"] == 0.5
    assert rows[("m", "arxiv")]["triplet_accuracy"] == 0.5
    assert rows[("m", "pubmed")]["tie_rate"] == 0.5
    assert rows[("m", "all")]["n_triplets"] == 4


def test_report_renders(world):
    _groups, table, _signals, F = world
    methods = build_methods()[:3]
    metrics = []
    for m in methods:
        s = oof_scores(m, F, table.y, table.cv_fold, table.fit_ok, table.group_key)
        metrics += [{"method": m.name, "family": m.family, **r} for r in evaluate_scores(table, s, by_fold=True)]
    res = {
        "methods": methods,
        "summary": fold_summary(metrics),
        "flag_rows": numeric_flag_table("pilot", table.kind, table.version, table.y, F),
        "config": {"n_groups": len(table.groups), "n_pairs": len(table), "n_papers": 60, "splits_fingerprint": "x", "n_fit_excluded_pairs": int((~table.fit_ok).sum())},
    }
    text = render_report(res)
    assert "## Separability (%): conflict types" in text and "`harrier_prompted`" in text
    assert not math.isnan(res["summary"][0]["separable_rate_fold_mean"])


def test_undirected_collision_features_are_symmetric():
    a, b = "expression rose 2.1 fold in 48 patients", "expression rose 2.34 fold in 48 patients"
    assert nf.pair_features_undirected(a, b) == nf.pair_features_undirected(b, a)
