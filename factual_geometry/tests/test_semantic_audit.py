"""Synthetic checks for the semantic audit. No model downloads and no S3."""

from __future__ import annotations

import numpy as np
from scipy import sparse

from experiments.factual_geometry.metrics import roc_auc
from experiments.factual_geometry.semantic_audit.lexical import (
    abs_count_diff,
    abs_tfidf_diff,
    eligible_train,
    probe_scores,
    top_ngrams,
    trigger_present,
)
from experiments.factual_geometry.semantic_audit.quantize import (
    apply_shift,
    balance_dead,
    center_shift,
    one_bit_itq,
    sign_on_rate,
)


def test_abs_tf_diff_is_order_invariant():
    left = np.array([1.0, 0.0, 4.0, 2.0])
    right = np.array([0.0, 3.0, 1.0, 2.0])
    assert np.allclose(abs_count_diff(left, right), abs_count_diff(right, left))
    a = sparse.csr_matrix(np.array([[1.0, 0.0, 2.0], [0.0, 4.0, 1.0]]))
    b = sparse.csr_matrix(np.array([[0.0, 2.0, 2.0], [3.0, 1.0, 0.0]]))
    idf = np.array([0.5, 2.0, 1.0])
    forward = abs_tfidf_diff(a, b, idf)
    backward = abs_tfidf_diff(b, a, idf)
    assert np.allclose(forward.toarray(), backward.toarray())


def test_trigger_split_and_fit_exclusion():
    cv = np.array([0, 0, 1, 1, 2])
    fit_ok = np.array([True, False, True, True, True])
    train = eligible_train(cv, fit_ok, held_out_fold=0)
    assert train.tolist() == [False, False, True, True, True]
    assert not train[1]
    diff = sparse.csr_matrix(np.array([
        [1.0, 0.0],
        [0.0, 0.0],
        [0.0, 3.0],
        [2.0, 0.0],
    ]))
    present = trigger_present(diff, [0])
    assert present.tolist() == [True, False, False, True]
    absent = ~present
    assert absent[1] and absent[2]


def test_tfidf_probe_catches_a_planted_trigger_and_not_a_nonlexical_set():
    text_a = ["the cell grew"] * 80
    text_b = (
        ["the cell grew steadily"] * 20
        + ["the cell TRIGGER shrank"] * 20
        + ["the cell grew steadily"] * 10
        + ["the cell TRIGGER shrank"] * 10
        + [f"the cell grew nonce{i}" for i in range(20)]
    )
    y = np.array([1] * 20 + [0] * 20 + [1] * 10 + [0] * 10 + [1] * 10 + [0] * 10)
    train = np.array([True] * 40 + [False] * 40)
    fitted = probe_scores(text_a, text_b, y, train, C=1.0, min_df=1, max_features=50, ngram_range=(1, 1))
    names = top_ngrams(fitted["names"], fitted["coef"], 5)
    assert any(term == "trigger" for term, _w in names)
    lexical = np.zeros(80, dtype=bool)
    lexical[40:60] = True
    nonlexical = np.zeros(80, dtype=bool)
    nonlexical[60:] = True
    lexical_auc = roc_auc(fitted["scores"][lexical & (y == 1)], fitted["scores"][lexical & (y == 0)])
    other_auc = roc_auc(fitted["scores"][nonlexical & (y == 1)], fitted["scores"][nonlexical & (y == 0)])
    assert lexical_auc > 0.9
    assert other_auc < 0.7

    para_a = ["alpha grew"] * 40
    para_b = ["alpha grew well"] * 20 + ["alpha ALPHA shrank"] * 10 + ["alpha BETA shrank"] * 10
    para_y = np.array([1] * 20 + [0] * 10 + [0] * 10)
    para_train = np.array([True] * 30 + [False] * 10)
    para = probe_scores(para_a, para_b, para_y, para_train, C=1.0, min_df=1, max_features=20, ngram_range=(1, 1))
    terms = [term for term, _w in top_ngrams(para["names"], para["coef"], 8)]
    assert "alpha" in terms or "shrank" in terms or "alpha" in " ".join(terms)
    assert "beta" not in terms


def test_quantizer_flags_a_constant_bit_axis():
    rng = np.random.RandomState(0)
    z = rng.normal(size=(500, 4))
    z[:, 0] = 4.0
    on = sign_on_rate(z)
    assert on[0] == 1.0
    assert balance_dead(on)
    centered = apply_shift(z, center_shift(z, "median"))
    centered_on = sign_on_rate(centered)
    assert centered_on[0] == 0.0
    assert balance_dead(centered_on)
    assert 0.3 < centered_on[1] < 0.7
    ia = np.arange(0, 400)
    ib = np.arange(100, 500)
    raw = one_bit_itq(z, np.arange(400), ia, ib, [(0, 4)], center="none")
    med = one_bit_itq(z, np.arange(400), ia, ib, [(0, 4)], center="median")
    assert raw["balance_hi"] > 0.95
    assert med["balance_hi"] < raw["balance_hi"]
