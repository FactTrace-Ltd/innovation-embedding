"""Close-out helpers: Hamming pack/XOR/popcount, tie ranks, bidirectional numeric flags.

No model download, no S3, no production files written.
"""

from __future__ import annotations

import numpy as np
import pytest

from experiments.factual_geometry.closeout.eval_closeout import (
    gate_call,
    hamming_from_bits,
    pack_bits,
    packed_hamming,
    pair_orientations,
    project_itq_bits,
    ranks_from_distances,
    shorter_to_longer_pair,
    unit_label_conflict,
)
from experiments.factual_geometry.step2 import numeric_features as nf


def test_packed_hamming_matches_bruteforce_mean_neq():
    rng = np.random.RandomState(0)
    a = rng.randint(0, 2, 256).astype(bool)
    b = rng.randint(0, 2, 256).astype(bool)
    assert hamming_from_bits(a, b) == int(np.sum(a != b))
    assert hamming_from_bits(a, b) == int(np.mean(a != b) * 256)
    assert hamming_from_bits(a, a) == 0


def test_packed_hamming_batch_matches_bruteforce():
    rng = np.random.RandomState(1)
    queries = rng.randint(0, 2, (5, 256)).astype(bool)
    pool = rng.randint(0, 2, (7, 256)).astype(bool)
    got = packed_hamming(pack_bits(queries), pack_bits(pool))
    expected = (queries[:, None, :] != pool[None, :, :]).sum(axis=-1)
    np.testing.assert_array_equal(got, expected)


def test_exact_hamming_ties_are_counted_on_inclusive_and_pessimistic_ranks():
    # Four codes. Query matches items 0 and 2 exactly (Hamming 0); item 1 is 1 bit off; item 3 is far.
    # Inclusive rank of the true source at index 0 is 0 (nothing strictly closer).
    # Pessimistic rank is 1 (the other exact copy). R@1 inclusive hits; R@1 pessimistic misses.
    codes = np.array(
        [
            [0, 0, 0, 0, 0, 0, 0, 0],
            [1, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0],
            [1, 1, 1, 1, 1, 1, 1, 1],
        ],
        dtype=bool,
    )
    query = pack_bits(codes[0])
    dist = packed_hamming(query, pack_bits(codes))
    np.testing.assert_array_equal(dist[0], [0, 1, 0, 8])
    inc, pes, ties = ranks_from_distances(dist, np.array([0]))
    assert inc[0] == 0 and pes[0] == 1 and ties[0] == 1
    assert inc[0] < 1 and not (pes[0] < 1)
    assert inc[0] < 2 and pes[0] < 2

    inc2, pes2, ties2 = ranks_from_distances(dist, np.array([2]))
    assert inc2[0] == 0 and pes2[0] == 1 and ties2[0] == 1


def test_three_way_tie_pessimistic_rank_is_two():
    bits = np.zeros((3, 16), dtype=bool)
    dist = packed_hamming(pack_bits(bits[0]), pack_bits(bits))
    inc, pes, ties = ranks_from_distances(dist, np.array([1]))
    assert inc[0] == 0 and pes[0] == 2 and ties[0] == 2


def test_itq_projection_casts_to_float32_before_the_sign():
    rng = np.random.RandomState(2)
    X64 = rng.randn(4, 8)
    c64 = rng.randn(8)
    W64 = rng.randn(8, 5)
    bits = project_itq_bits(X64, c64, W64)
    x32 = X64.astype(np.float32)
    c32 = c64.astype(np.float32)
    w32 = W64.astype(np.float32)
    expected = (x32 - c32) @ w32 > 0
    np.testing.assert_array_equal(bits, expected)
    assert bits.dtype == bool and bits.shape == (4, 5)


def test_gate_keys_on_context_and_number_inclusive_r1000():
    def row(name, cos, ham):
        return {
            "query_set": name,
            "exact_1024d_cosine_R@1000": cos,
            "prod_256bit_hamming_inclusive_R@1000": ham,
        }

    keep = gate_call([row("paraphrase_context", 0.996, 0.990), row("conflict_Number", 1.0, 0.995)])
    assert keep["status"] == "KEEP"
    flag = gate_call([row("paraphrase_context", 0.996, 0.980), row("conflict_Number", 1.0, 0.999)])
    assert flag["status"] == "FLAG"
    assert flag["drops_pp"]["paraphrase_context"] == pytest.approx(1.6)


def test_shorter_to_longer_does_not_flag_a_stored_ctx_sample_size_omitted_by_min():
    stored_ctx = "Among the cohort (n = 412), the response rate was 25%."
    incoming_min = "The response rate was 25%."
    o = pair_orientations(incoming_min, stored_ctx)
    assert o["forward_asym"] == 0.0
    assert o["symmetric"] == 1.0
    assert o["reverse_asym"] == 1.0
    short, long = shorter_to_longer_pair(incoming_min, stored_ctx)
    assert short == incoming_min and long == stored_ctx
    assert o["shorter_to_longer_asym"] == 0.0
    assert o["unit_label_conflict"] == 0.0


def test_forward_still_flags_a_number_change_and_unit_label_conflict_agrees():
    src = "up-regulated 2.1 fold in the contrast"
    cand = "up-regulated 2.34 fold in the contrast"
    o = pair_orientations(src, cand)
    assert o["forward_asym"] == 1.0 and o["reverse_asym"] == 1.0
    assert o["shorter_to_longer_asym"] == 1.0
    assert o["unit_label_conflict"] == 1.0
    assert unit_label_conflict("shares ~31% homology", "shares ~49% homology") == 1.0
    assert unit_label_conflict("independent factor (p = 0.003)", "independent factor (p = 0.037)") == 1.0


def test_id_src_mismatch_is_directed():
    src = "QTL ucqPA.A5–2 and ccqPA.A5–5"
    cand = "QTL ucqPA.A5–3 and ccqPA.A5–6"
    fwd = nf.pair_features(src, cand)
    rev = nf.pair_features(cand, src)
    assert fwd["id_src_mismatch"] > 0 and rev["id_src_mismatch"] > 0
    ctx = "miR-21 in the discovery cohort (n = 412)"
    mini = "expression increased"
    o = pair_orientations(mini, ctx)
    assert o["id_src_mismatch_forward"] == 0.0
    assert o["id_src_mismatch_reverse"] == 1.0
