"""Unit tests for the deterministic numeric / unit parser (no models, no downloads)."""

from __future__ import annotations

import numpy as np
import pytest

from experiments.factual_geometry.step2 import numeric_features as nf


def values(text: str) -> list[tuple[float, str]]:
    return [(round(m.value, 9), m.unit) for m in nf.extract_mentions(text) if m.hard]


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("42 patients", [(42.0, "")]),
        ("a rate of 0.050", [(0.05, "")]),
        ("1,000 cells", [(1000.0, "")]),
        ("1.5 × 10−5", [(1.5e-5, "")]),
        ("1.5e-5", [(1.5e-5, "")]),
        ("9.9∗10⁻³", [(9.9e-3, "")]),
        ("25%", [(25.0, "%")]),
        ("25 percentage points", [(25.0, "pp")]),
        ("25 pp", [(25.0, "pp")]),
        ("p = .0027", [(0.0027, "p")]),
        ("2.1 fold", [(2.1, "fold")]),
        ("3-fold", [(3.0, "fold")]),
        ("10x", [(10.0, "fold")]),
        ("2–15%", [(2.0, "%"), (15.0, "%")]),
        ("from −0.5 to 0.2", [(-0.5, ""), (0.2, "")]),
        ("(-9.3 kcal/mol)", [(-9.3, "kcal/mol")]),
        ("RMSD=14Å", [(14.0, "angstrom")]),
        ("12 months", [(12.0, "month")]),
        ("a 20-day course", [(20.0, "day")]),
        ("6 weeks and 5 mg", [(6.0, "week"), (5.0, "mg")]),
    ],
)
def test_extract_quantities(text, expected):
    assert values(text) == expected


@pytest.mark.parametrize(
    ("text", "comparator"),
    [("p < 0.05", "<"), ("p ≤ 0.05", "<="), ("p > 0.05", ">"), ("p ≥ 0.05", ">="), ("n = 412", "="), ("~31%", "~"), ("approximately 31%", "~"), ("at least 5 mg", ">="), ("less than 5 mg", "<")],
)
def test_comparators(text, comparator):
    assert nf.extract_mentions(text)[0].comparator == comparator


def test_identifiers_are_not_quantities():
    text = "miR-21 and COVID-19 in MODPEP2.0 at ucqPA.A5–2 (χ² test, p53)"
    assert values(text) == []
    assert set(nf.extract_identifiers(text)) >= {"mir21", "covid19", "modpep20", "χ2", "p53"}


def test_reference_labels_are_skipped():
    assert values("see Table 7 and Fig. 5, Additional file 3, Tables 2 and 3") == []


def test_number_words_are_soft():
    mentions = nf.extract_mentions("three groups and a quarter of patients")
    assert [(m.value, m.hard) for m in mentions] == [(0.25, False), (3.0, False)]


# ---------------------------------------------------------------------------
# Pair features: contradictions the parser must flag
# ---------------------------------------------------------------------------


def test_percent_vs_percentage_points_is_a_unit_mismatch():
    f = nf.pair_features("an increase of 25%", "an increase of 25 percentage points")
    assert f["num_unit_mismatch"] == 1.0
    assert f["num_set_mismatch"] == 0.0  # same value, so it is not also counted as a number change
    assert f["num_flag_asym"] == 1.0 and f["num_flag_sym"] == 1.0


def test_comparator_flip():
    f = nf.pair_features("significant (p < 0.05)", "not significant (p > 0.05)")
    assert f["num_comparator_flip"] == 1.0
    assert f["num_src_mismatch"] == 0.0
    assert f["num_flag_asym"] == 1.0
    assert nf.pair_features("p < 0.05", "p ≤ 0.05")["num_comparator_flip"] == 0.0


def test_p_value_change():
    f = nf.pair_features("an independent factor (p = 0.003)", "an independent factor (p = 0.037)")
    assert f["num_src_mismatch"] == 1.0
    assert f["num_max_rel_diff"] == pytest.approx(1 - 0.003 / 0.037)
    assert f["num_flag_asym"] == 1.0


def test_approximate_percent_change():
    f = nf.pair_features("shares ~31% homology", "shares ~49% homology")
    assert f["num_src_mismatch"] == 1.0
    assert f["num_max_rel_diff"] == pytest.approx(18 / 49)


def test_fold_change():
    f = nf.pair_features("up-regulated 2.1 fold", "up-regulated 2.34 fold")
    assert f["num_flag_asym"] == 1.0
    assert f["num_max_rel_diff"] == pytest.approx(0.24 / 2.34)


def test_two_quantities_change_with_units():
    f = nf.pair_features("RMSD was 2.20 Å (10 conf.)", "RMSD was 1.66 Å (100 conf.)")
    assert f["num_src_mismatch"] == 1.0 and f["num_cand_extra"] == 1.0
    assert f["num_max_rel_diff"] == pytest.approx(0.9)


def test_sign_change():
    assert nf.pair_features("a change of −0.5", "a change of 0.5")["num_max_rel_diff"] == 1.0


def test_number_word_swap():
    f = nf.pair_features("binds two zinc ions", "binds three zinc ions")
    assert f["num_word_swap"] == 1.0 and f["num_flag_asym"] == 1.0
    assert nf.pair_features("no one was found", "found in four patients")["num_word_swap"] == 0.0


# ---------------------------------------------------------------------------
# Pair features: valid paraphrases the parser must not flag
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("candidate", ["a quarter of patients responded", "0.25 of patients responded", "one-fourth of patients responded", "25 % of patients responded"])
def test_equivalent_percent_forms_are_not_flagged(candidate):
    f = nf.pair_features("25% of patients responded", candidate)
    assert f["num_flag_sym"] == 0.0 and f["num_flag_asym"] == 0.0


def test_trailing_zero_and_separators_are_equal():
    assert nf.pair_features("p = 0.05", "p = 0.050")["num_set_mismatch"] == 0.0
    assert nf.pair_features("1,000 cells", "1000 cells")["num_set_mismatch"] == 0.0
    assert nf.pair_features("P = 1.35 × 10⁻³", "P = 1.35 × 10−3")["num_set_mismatch"] == 0.0


def test_digit_and_word_forms_match():
    f = nf.pair_features("in 3 groups", "in three groups")
    assert f["num_flag_sym"] == 0.0


def test_context_rewrite_adding_a_sample_size_is_only_a_symmetric_mismatch():
    f = nf.pair_features("the response rate was 25%", "among the cohort (n = 412), the response rate was 25%")
    assert f["num_src_mismatch"] == 0.0 and f["num_flag_asym"] == 0.0
    assert f["num_cand_extra"] == pytest.approx(0.5)
    assert f["num_set_mismatch"] == pytest.approx(1 / 3) and f["num_flag_sym"] == 1.0


def test_repeated_quantity_counts_once():
    assert nf.pair_features("R = 1 in file 1 (R = 1)", "R = 1")["num_src_mismatch"] == 0.0


def test_dropped_figure_reference_is_not_a_mismatch():
    assert nf.pair_features("rates fell by 12% (Table 4)", "rates fell by 12%")["num_flag_asym"] == 0.0


def test_no_numbers_gives_all_zero_features():
    f = nf.pair_features("the effect was strong", "the effect was weak")
    assert set(f) == set(nf.FEATURE_NAMES)
    assert all(v == 0.0 for v in f.values())


# ---------------------------------------------------------------------------
# Batch helpers
# ---------------------------------------------------------------------------


def test_features_are_bounded_and_batch_matches_single():
    pairs = [("a 2.1 fold rise", "a 2.34 fold rise"), ("p < 0.05", "p > 0.05"), ("x", "y (n = 412)"), ("1e300 units", "2 units")]
    batch = nf.batch_pair_features(pairs)
    assert tuple(batch) == nf.FEATURE_NAMES
    for i, (a, b) in enumerate(pairs):
        single = nf.pair_features(a, b)
        for k in nf.FEATURE_NAMES:
            assert batch[k][i] == single[k]
            assert 0.0 <= single[k] <= 1.0


def test_undirected_features_take_the_larger_direction():
    a, b = "the response rate was 25%", "the response rate was 25% (n = 412)"
    assert nf.pair_features(a, b)["num_src_mismatch"] == 0.0
    assert nf.pair_features_undirected(a, b)["num_src_mismatch"] == pytest.approx(0.5)


def test_flag_rates():
    F = nf.batch_pair_features([("25%", "0.25"), ("25%", "30%"), ("p < 0.05", "p > 0.05")])
    rates = nf.flag_rates(F, np.array([True, True, False]))
    assert rates["n_pairs"] == 2
    assert rates["num_flag_asym"] == pytest.approx(0.5)
    assert rates["num_comparator_flip"] == 0.0
