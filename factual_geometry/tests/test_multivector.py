"""Synthetic late-interaction checks. No Hugging Face model and no S3."""

from __future__ import annotations

import math

import numpy as np
import pytest

from experiments.factual_geometry.multivector.align import (
    AGGS,
    containment_distance,
    jaccard_distance,
    score_matrices,
    softmin,
)
from experiments.factual_geometry.multivector.token_align import (
    STOP_WORDS,
    assign_word_ids,
    claim_token_mask,
    content_word_set,
    is_content_word,
    pool_word_vectors,
    word_spans,
)


def test_directions_are_order_invariant_and_ties_use_the_mean():
    rng = np.random.default_rng(0)
    left = rng.normal(size=(5, 8)).astype(np.float32)
    right = rng.normal(size=(7, 8)).astype(np.float32)
    forward = score_matrices(left, right)
    backward = score_matrices(right, left)
    for key, value in forward.items():
        assert math.isfinite(value)
        assert abs(value - backward[key]) < 1e-5
    tied = score_matrices(left, rng.normal(size=(5, 8)).astype(np.float32))
    for name in AGGS:
        assert abs(tied[("shorter_to_longer", name)] - tied[("symmetric_mean", name)]) < 1e-5


def test_tail_alignment_separates_a_paraphrase_from_a_one_token_flip():
    short = np.eye(8, dtype=np.float32)[:4]
    scale = math.sqrt(1.0 - 0.7**2)
    rows = []
    for i in range(4):
        vector = np.zeros(8, dtype=np.float32)
        vector[i] = 0.7
        vector[i + 4] = scale
        rows.append(vector)
    for i in range(4):
        vector = np.zeros(8, dtype=np.float32)
        vector[4 + i] = 1.0
        rows.append(vector)
    expanded = np.stack(rows)
    flipped = np.eye(8, dtype=np.float32)[[0, 1, 2, 4]]
    positive = score_matrices(short, expanded)
    negative = score_matrices(short, flipped)
    assert positive[("shorter_to_longer", "min")] < negative[("shorter_to_longer", "min")]
    assert positive[("shorter_to_longer", "p5")] < negative[("shorter_to_longer", "p5")]
    assert not (positive[("shorter_to_longer", "mean")] < negative[("shorter_to_longer", "mean")])
    assert not (positive[("symmetric_min", "min")] < negative[("symmetric_min", "min")])


def test_prefix_cut_keeps_claim_heads_and_content_words():
    prefix = [10, 11, 12]
    ids = [10, 11, 12, 50, 99]
    offsets = [(0, 3), (3, 6), (6, 9), (8, 14), (0, 0)]
    mask, matched = claim_token_mask(ids, offsets, 9, prefix, {99})
    assert mask.tolist() == [False, False, False, True, False]
    assert matched == 3
    # A symbol that fuses into the prefix: offset mapping still keeps the claim token.
    fused = claim_token_mask([10, 11, 77, 99], [(0, 3), (3, 6), (5, 12), (0, 0)], 9, prefix, {99})
    assert fused[0].tolist() == [False, False, True, False]
    assert fused[1] == 2
    with pytest.raises(AssertionError):
        claim_token_mask([10, 8, 12], [(0, 3), (3, 6), (6, 9)], 9, prefix, set())
    for word in ("not", "no", "may", "must", "<", "≤", "%", "2.34", "increased", "without"):
        assert is_content_word(word)
        assert word.lower() not in STOP_WORDS
    assert not is_content_word("the")
    assert not is_content_word(",")
    surfaces = [surface for _start, _end, surface in word_spans("the value may not be < 2.1 ucqPA.A5–2")]
    assert "ucqPA.A5–2" in surfaces
    assert "2.1" in surfaces
    assert "not" in content_word_set("the value may not be < 2.1")
    assert "the" not in content_word_set("the value may not be < 2.1")
    assert "may" in content_word_set("the value may not be < 2.1")


def test_word_pooling_normalizes_after_the_mean_and_softmin_is_stable():
    vectors = np.array([[3.0, 0.0], [0.0, 4.0], [5.0, 0.0]], dtype=np.float32)
    pooled = pool_word_vectors(vectors, np.array([0, 0, -1], dtype=np.int32))
    assert pooled.shape == (1, 2)
    assert np.allclose(pooled[0], [0.6, 0.8])
    empty = pool_word_vectors(np.zeros((0, 4), dtype=np.float32), np.zeros(0, dtype=np.int32))
    assert empty.shape == (0, 4)
    assert pool_word_vectors(vectors, np.array([-1, -1, -1])).shape == (0, 2)
    ids = assign_word_ids([(0, 3), (3, 8)], [(0, 3, "2.1"), (4, 8, "fold")])
    assert ids.tolist() == [0, 1]
    assert abs(softmin(np.array([0.2, 0.2, 0.2])) - 0.2) < 1e-8
    huge = softmin(np.array([1e6, -1e6, 0.0]))
    assert math.isfinite(huge)
    assert huge < -1e5
    left, right = {"2.1", "fold"}, {"2.1", "fold", "extra"}
    assert jaccard_distance(left, right) == jaccard_distance(right, left)
    assert containment_distance(left, right) == pytest.approx(0.0)
    assert containment_distance(right, left) == pytest.approx(0.0)
