"""Unit tests for the FOF-80M / F2LLM-v2-80M benchmark (synthetic data, no model downloads)."""

from __future__ import annotations

import hashlib
import itertools
import json
import math

import numpy as np
import pytest

from experiments.factual_geometry.encoder import HarrierEncoder, l2_normalize
from experiments.factual_geometry.fof.eval_fof_benchmark import (
    Condition,
    assert_params_match,
    bit_balance,
    build_triplets,
    collision_table,
    compute_group_geometry,
    decision_gate,
    default_slices,
    evaluate,
    fit_itq,
    load_harrier_cached_vectors,
    slice_metrics,
    true_source_ranks,
)
from experiments.factual_geometry.fof.fof_encoder import EmbeddingCache, HFEmbeddingEncoder
from experiments.factual_geometry.loaders import ClaimGroup, ClaimVariant
from experiments.factual_geometry.metrics import (
    cohens_d,
    cosine_distribution_stats,
    margin_shift,
    pairwise_preference_rate,
    roc_auc,
)
from experiments.factual_geometry.text_norm import NORM_MODES, normalize_text

DIM = 320


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def test_pairwise_preference_rate_counts_ties_as_failures():
    assert pairwise_preference_rate([0.9, 0.8, 0.5], [0.1, 0.8, 0.7]) == pytest.approx(1 / 3)
    assert math.isnan(pairwise_preference_rate([], []))
    with pytest.raises(ValueError):
        pairwise_preference_rate([0.1], [0.1, 0.2])


def test_margin_shift_summary():
    out = margin_shift([0.3, 0.1, -0.2, 0.0], [0.1, 0.2, -0.4, 0.0])
    assert out["n"] == 4
    assert out["mean"] == pytest.approx(np.mean([0.2, -0.1, 0.2, 0.0]))
    assert out["median"] == pytest.approx(0.1)
    assert out["frac_positive"] == pytest.approx(0.5)


def test_cohens_d_known_value():
    # mean difference 1, both sample SDs 1 -> d = 1
    assert cohens_d([1.0, 2.0, 3.0], [0.0, 1.0, 2.0]) == pytest.approx(1.0)
    assert math.isnan(cohens_d([1.0], [0.0, 1.0]))
    assert math.isnan(cohens_d([1.0, 1.0], [1.0, 1.0]))


def _brute_auc(pos, neg):
    total = 0.0
    for p, n in itertools.product(pos, neg):
        total += 1.0 if p > n else 0.5 if p == n else 0.0
    return total / (len(pos) * len(neg))


def test_roc_auc_matches_bruteforce_with_ties():
    rng = np.random.RandomState(0)
    pos = np.round(rng.rand(40), 1)
    neg = np.round(rng.rand(55) * 0.8, 1)
    assert roc_auc(pos, neg) == pytest.approx(_brute_auc(pos, neg))
    assert roc_auc([0.9, 0.8], [0.1, 0.2]) == 1.0
    assert roc_auc([0.1, 0.2], [0.9, 0.8]) == 0.0
    assert roc_auc([0.5, 0.5], [0.5]) == 0.5
    assert math.isnan(roc_auc([], [0.1]))


def test_cosine_distribution_stats():
    out = cosine_distribution_stats(np.linspace(0.0, 1.0, 101))
    assert out["n"] == 101
    assert out["mean"] == pytest.approx(0.5)
    assert out["p5"] == pytest.approx(0.05)
    assert out["p95"] == pytest.approx(0.95)


# ---------------------------------------------------------------------------
# Normalization
# ---------------------------------------------------------------------------

SCIENTIFIC = "The average Cα RMSD was 2.20 Å; ΔBF rose 22–61% (p ≥ 0.05, n ≤ 10), height (− 2.0SD)."


def test_raw_mode_is_identity():
    text = "  “Quoted”\u200b text\n"
    assert normalize_text(text, "raw") == text


def test_unicode_ws_preserves_scientific_symbols():
    text = f"  {SCIENTIFIC}\n\t“quoted” and ‘single’\u200b  end\x07 "
    out = normalize_text(text, "unicode_ws")
    for sym in ("Cα", "Å", "ΔBF", "–", "≥", "≤", "−"):
        assert sym in out
    assert '"quoted"' in out and "'single'" in out
    assert "\u200b" not in out and "\x07" not in out and "\n" not in out
    assert "  " not in out and out == out.strip()


def test_unicode_ws_composes_with_nfc_not_nfkc():
    assert normalize_text("A\u030a", "unicode_ws") == "\u00c5"
    assert normalize_text("10 cm² and 5 µg", "unicode_ws") == "10 cm² and 5 µg"


def test_fof_paper_ascii_strips_non_ascii_like_model_card():
    out = normalize_text(SCIENTIFIC, "fof_paper_ascii")
    assert all(ord(ch) < 128 for ch in out)
    assert "C RMSD" in out
    assert "2.20 A;" in out
    assert "2261%" in out
    assert "( 2.0SD)" in out
    assert normalize_text("KNHANES (2007–2009)", "fof_paper_ascii") == "KNHANES (20072009)"
    assert normalize_text("“a”\n\nb", "fof_paper_ascii") == '"a" b'


def test_unknown_norm_mode_raises():
    with pytest.raises(ValueError):
        normalize_text("x", "lowercase")
    assert NORM_MODES == ("raw", "unicode_ws", "fof_paper_ascii")


# ---------------------------------------------------------------------------
# Encoder cache
# ---------------------------------------------------------------------------


class FakeBackend:
    instances: list["FakeBackend"] = []

    def __init__(self, path, *, device, dtype, max_seq_length, dim=DIM):
        self.dim = dim
        self.calls: list[list[str]] = []
        FakeBackend.instances.append(self)

    def encode(self, texts, batch_size):
        self.calls.append(list(texts))
        rows = []
        for t in texts:
            seed = int(hashlib.sha256(t.encode()).hexdigest()[:8], 16)
            rows.append(np.random.RandomState(seed).randn(self.dim))
        return l2_normalize(np.array(rows, dtype=np.float32))

    def token_lengths(self, texts):
        return [len(t.split()) + 1 for t in texts]


def _encoder(tmp_path, **kw):
    kw.setdefault("revision", "rev1")
    return HFEmbeddingEncoder("fof", cache_dir=tmp_path, backend_factory=FakeBackend, **kw)


def test_cache_roundtrip_and_reuse(tmp_path):
    FakeBackend.instances.clear()
    texts = ["alpha claim", "beta claim with more words", "alpha claim"]
    first = _encoder(tmp_path).encode(texts)
    assert first.shape == (3, DIM) and first.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(first, axis=1), 1.0, atol=1e-6)
    np.testing.assert_array_equal(first[0], first[2])

    manifest = json.loads((tmp_path / "MaxDevv__FOF-80M" / "raw" / "manifest.json").read_text())
    assert manifest["model_id"] == "MaxDevv/FOF-80M"
    assert manifest["norm_mode"] == "raw" and manifest["pooling"] == "lasttoken"
    assert manifest["dim"] == DIM and manifest["n_vectors"] == 2
    assert manifest["n_truncated"] == 0 and len(manifest["text_hash"]) == 64

    second_enc = _encoder(tmp_path)
    again = second_enc.encode(texts)
    np.testing.assert_array_equal(first, again)
    assert second_enc.last_stats["n_encoded"] == 0
    assert len(FakeBackend.instances) == 1


def test_unload_drops_the_loaded_model_without_touching_the_cache(tmp_path):
    enc = HarrierEncoder(cache_dir=tmp_path)
    enc._model = object()
    enc.unload()
    assert enc._model is None


def test_fof_token_budget_encodes_longest_first_in_small_batches(tmp_path):
    FakeBackend.instances.clear()
    texts = [" ".join(["w"] * n) for n in (3, 40, 5, 20)]
    enc = _encoder(tmp_path, batch_size=8, max_batch_token_sq=1600, checkpoint_every=2)
    out = enc.encode(texts)
    calls = FakeBackend.instances[-1].calls
    assert all(len(batch) <= 8 for batch in calls)
    assert len(calls[0][0].split()) == 40
    assert sum(len(batch) for batch in calls) == 4
    assert out.shape == (4, DIM)
    # Cache reuse does not call the backend again.
    FakeBackend.instances.clear()
    again = _encoder(tmp_path, batch_size=8, max_batch_token_sq=1600).encode(texts)
    np.testing.assert_array_equal(out, again)
    assert FakeBackend.instances == []


def test_cache_encodes_only_missing_texts(tmp_path):
    FakeBackend.instances.clear()
    _encoder(tmp_path).encode(["a b", "c d"])
    enc = _encoder(tmp_path)
    enc.encode(["a b", "e f", "g h"])
    assert enc.last_stats["n_encoded"] == 2
    assert sorted(FakeBackend.instances[-1].calls[0]) == ["e f", "g h"]


def test_cache_invalidated_on_identity_change(tmp_path):
    _encoder(tmp_path).encode(["a b"])
    cache = EmbeddingCache(tmp_path / "MaxDevv__FOF-80M" / "raw", {**_encoder(tmp_path).identity(), "revision": "rev2"})
    assert cache.load() == 0
    enc = _encoder(tmp_path, revision="rev2")
    enc.encode(["a b"])
    assert enc.last_stats["n_encoded"] == 1


def test_norm_mode_uses_separate_cache_and_normalizes(tmp_path):
    FakeBackend.instances.clear()
    enc = _encoder(tmp_path, norm_mode="fof_paper_ascii")
    enc.encode(["Cα RMSD 2.20 Å"])
    assert FakeBackend.instances[-1].calls[0] == ["C RMSD 2.20 A"]
    assert enc.last_stats["n_changed_by_norm"] == 1
    assert (tmp_path / "MaxDevv__FOF-80M" / "fof_paper_ascii" / "manifest.json").exists()


def test_truncation_count_and_guards(tmp_path):
    enc = _encoder(tmp_path, max_seq_length=3)
    enc.encode(["one two", "one two three four five"])
    assert enc.last_stats["n_truncated"] == 1
    with pytest.raises(ValueError):
        enc.encode(["x"], prompt="Instruct: something")
    bad = HFEmbeddingEncoder(
        "base",
        cache_dir=tmp_path,
        revision="r",
        backend_factory=lambda *a, **k: FakeBackend(*a, dim=1024, **k),
    )
    with pytest.raises(ValueError):
        bad.encode(["x"])
    with pytest.raises(ValueError):
        HFEmbeddingEncoder("fof", norm_mode="lower", revision="r", backend_factory=FakeBackend)


# ---------------------------------------------------------------------------
# Fresh 320 -> 256 PCA-ITQ
# ---------------------------------------------------------------------------


def _corpus(n=1500, dim=DIM, seed=3):
    rng = np.random.RandomState(seed)
    X = rng.randn(n, dim).astype(np.float32) * np.geomspace(2.0, 0.05, dim).astype(np.float32)
    return l2_normalize(X + 0.3)


def test_fit_itq_shapes_dtype_and_bit_balance():
    X = _corpus()
    c, W, stats = fit_itq(X, iters=5, sample=1000)
    assert c.shape == (DIM,) and W.shape == (DIM, 256)
    assert c.dtype == np.float32 and W.dtype == np.float32
    assert 0.0 < stats["variance_top_bits"] <= 1.0
    assert 0.0 <= stats["bit_balance_min"] <= stats["bit_balance_mean"] <= stats["bit_balance_max"] <= 1.0
    assert 0.0 <= stats["frac_bits_48_51"] <= 1.0
    bits = ((X - c) @ W) > 0
    assert bit_balance(bits)["mean"] == pytest.approx(stats["bit_balance_mean"])


def test_bit_balance_computation():
    bits = np.array([[1, 0, 1], [1, 1, 0], [0, 1, 1], [1, 0, 0]], dtype=bool)
    out = bit_balance(bits)
    assert out["min"] == pytest.approx(0.5) and out["max"] == pytest.approx(0.75)
    assert out["frac_48_51"] == pytest.approx(2 / 3)


def test_params_dimension_guard_rejects_harrier_fit_on_320d():
    with pytest.raises(ValueError):
        assert_params_match(np.zeros(1024, np.float32), np.zeros((1024, 256), np.float32), DIM)
    assert_params_match(np.zeros(DIM, np.float32), np.zeros((DIM, 256), np.float32), DIM)


# ---------------------------------------------------------------------------
# Triplets, slices, evaluation
# ---------------------------------------------------------------------------


def _unit(angle_deg):
    v = np.zeros(DIM, dtype=np.float32)
    a = math.radians(angle_deg)
    v[0], v[1] = math.cos(a), math.sin(a)
    return v


def _groups_and_vectors():
    g1 = ClaimGroup(
        seed_id="S1",
        source_text="s1",
        consensus=(
            ClaimVariant("p1", "s1 surf", "consensus", consensus_subtype="surface"),
            ClaimVariant("p2", "s1 ctx", "consensus", consensus_subtype="context"),
        ),
        conflicts=(
            ClaimVariant("n1", "s1 num", "conflict", conflict_type="Number"),
            ClaimVariant("n2", "s1 dir", "conflict", conflict_type="Direction"),
        ),
    )
    g2 = ClaimGroup(
        seed_id="S2",
        source_text="s2",
        consensus=(ClaimVariant("p3", "s2 surf", "consensus", consensus_subtype="surface"),),
        conflicts=(ClaimVariant("n3", "s2 num", "conflict", conflict_type="Number"),),
    )
    vecs = {
        "s1": _unit(0),
        "s1 surf": _unit(5),
        "s1 ctx": _unit(40),  # further than the Number conflict -> context cohesion failure
        "s1 num": _unit(20),
        "s1 dir": _unit(60),
        "s2": _unit(90),
        "s2 surf": _unit(120),  # paraphrase further than the conflict -> not separable
        "s2 num": _unit(100),
    }
    return [g1, g2], vecs


def test_build_triplets_and_group_geometry():
    groups, vecs = _groups_and_vectors()
    triplets = build_triplets(groups)
    assert len(triplets) == 5
    assert triplets[0].triplet_id == "S1|p1|n1"
    geo = compute_group_geometry(groups, vecs)
    assert geo["S1"].gap_surface.gap > 0 and geo["S1"].gap_all.gap < 0
    assert geo["S1"].failure_mode == "cohesion_context_failure"
    assert geo["S2"].gap_all.gap < 0


def test_slice_metrics_worst_case_matches_separability():
    groups, vecs = _groups_and_vectors()
    geo = compute_group_geometry(groups, vecs)
    by_name = {(s.slice_type, s.slice_name): s for s in default_slices()}
    allm = slice_metrics(geo, by_name[("subset", "all")])
    assert allm["n_groups"] == 2 and allm["separable_rate"] == 0.0
    assert allm["group_worst_case_pref"] == allm["separable_rate"]
    assert allm["n_triplets"] == 5
    # triplets: (p1,n1) ok, (p1,n2) ok, (p2,n1) no, (p2,n2) ok, (p3,n3) no
    assert allm["pref_rate"] == pytest.approx(3 / 5)
    surf = slice_metrics(geo, by_name[("subset", "surface")])
    assert surf["separable_rate"] == pytest.approx(0.5)
    num = slice_metrics(geo, by_name[("conflict_type", "Number")])
    assert num["n_groups"] == 2 and num["n_neg"] == 2


def test_evaluate_end_to_end_without_models():
    groups, vecs = _groups_and_vectors()
    shifted = {k: l2_normalize(v + 0.01 * np.arange(DIM, dtype=np.float32))[0] for k, v in vecs.items()}
    conds = [
        Condition("harrier_raw", "Harrier (raw)", "harrier", "raw", vecs),
        Condition("harrier_contradiction_sensitive", "Harrier (cs)", "harrier", "raw", None),
        Condition("base_raw", "Base", "base", "raw", vecs),
        Condition("fof_raw", "FOF", "fof", "raw", shifted),
    ]
    res = evaluate(groups, conds, collision_pairs=None, args={"primary_norm": "raw", "norm_modes": ["raw"]})
    ref = [r for r in res.metrics_rows if r["condition"] == "harrier_contradiction_sensitive"]
    assert {r["source"] for r in ref} == {"reference"}
    margin = next(r for r in res.margin_rows if r["new"] == "base_raw" and r["base"] == "harrier_raw" and r["slice"] == "all")
    assert margin["mean"] == pytest.approx(0.0) and margin["frac_positive"] == 0.0
    assert len(res.triplet_margin_rows) == 5
    assert res.counts["n_groups"] == 2 and res.counts["n_triplets"] == 5


# ---------------------------------------------------------------------------
# Collisions, decision gate, retrieval, Harrier cache
# ---------------------------------------------------------------------------


def test_collision_table_flags():
    pairs = [{"pair": p, "tag": t, "change": ""} for p, t in [(1, "numeric"), (2, "numeric"), (3, "numeric"), (4, "entity_swap"), (5, "numeric"), (6, "trivial"), (7, "numeric"), (8, "trivial"), (9, "trivial")]]
    good = {6: 0.99, 8: 0.98, 9: 0.97, 5: 0.90, 3: 0.80, 7: 0.70, 4: 0.85, 1: 0.60, 2: 0.50}
    bad = {**good, 4: 0.995}
    rows, summary = collision_table(pairs, {"good": good, "bad": bad})
    s_good, s_bad = summary
    assert s_good["all_numeric_entity_below_trivial"] and s_good["pair4_below_all_trivial"]
    assert s_good["closest_numeric_entity_pair"] == 5
    assert s_good["margin_pair6_minus_closest"] == pytest.approx(0.09)
    assert not s_bad["all_numeric_entity_below_trivial"] and s_bad["pair4_rank"] == 1
    assert rows[5]["good_rank"] == 1


def _gate_rows(cand_sep, cand_ctx):
    rows = []
    for cond, sep, ctx in (("cand", cand_sep, cand_ctx), ("harrier_contradiction_sensitive", 0.5, 0.3), ("harrier_raw", 0.4, 0.2)):
        for st, sn in (("subset", "surface"), ("conflict_type", "Number"), ("conflict_type", "Direction")):
            rows.append({"condition": cond, "slice_type": st, "slice": sn, "separable_rate": sep, "roc_auc": sep})
        rows.append({"condition": cond, "slice_type": "subset", "slice": "context", "separable_rate": ctx, "roc_auc": ctx})
    return rows


def test_decision_gate_outcomes():
    rec = lambda c, h: [  # noqa: E731
        {"condition": "cand", "query_set": "paraphrase_all", "R@1000": c},
        {"condition": "harrier_raw", "query_set": "paraphrase_all", "R@1000": h},
    ]
    assert decision_gate(_gate_rows(0.6, 0.3), rec(0.995, 1.0), candidate="cand")["outcome"].startswith("1.")
    assert decision_gate(_gate_rows(0.6, 0.1), rec(0.995, 1.0), candidate="cand")["outcome"].startswith("2.")
    assert decision_gate(_gate_rows(0.6, 0.3), rec(0.90, 1.0), candidate="cand")["outcome"].startswith("2.")
    assert "undetermined" in decision_gate(_gate_rows(0.6, 0.3), [], candidate="cand")["outcome"]
    assert decision_gate(_gate_rows(0.45, 0.3), [], candidate="cand")["outcome"].startswith("3.")


def test_true_source_ranks_match_bruteforce():
    rng = np.random.RandomState(1)
    pool = l2_normalize(rng.randn(300, 16).astype(np.float32))
    queries = l2_normalize(rng.randn(40, 16).astype(np.float32))
    idx = rng.randint(0, 300, 40)
    ranks = true_source_ranks(queries, pool, idx, chunk=7, device="cpu")
    scores = queries @ pool.T
    expected = (scores > scores[np.arange(40), idx][:, None]).sum(axis=1)
    np.testing.assert_array_equal(ranks, expected)


def test_load_harrier_cached_vectors(tmp_path):
    enc = HarrierEncoder(cache_dir=tmp_path)
    texts = ["a", "b"]
    keys = np.array([enc._cache_key(t, None) for t in texts])
    vecs = l2_normalize(np.eye(2, 1024, dtype=np.float32))
    np.savez(enc._cache_path(None), keys=keys, vectors=vecs)
    out = load_harrier_cached_vectors(texts, tmp_path, None)
    np.testing.assert_array_equal(out["b"], vecs[1])
    assert load_harrier_cached_vectors(["a", "missing"], tmp_path, None) is None
    assert load_harrier_cached_vectors(texts, tmp_path, "Instruct: other") is None


class _FakeHarrier:
    """Stand-in for the SentenceTransformer: one token per word, vector depends only on the text."""

    def __init__(self):
        self.batches: list[list[str]] = []

    def tokenizer(self, texts, padding=False, truncation=False):
        if isinstance(texts, str):
            return {"input_ids": texts.split()}
        return {"input_ids": [t.split() for t in texts]}

    def encode(self, texts, prompt=None, batch_size=32, **_kwargs):
        self.batches.append(list(texts))
        assert len(texts) <= batch_size
        out = np.zeros((len(texts), 1024), dtype=np.float32)
        for i, t in enumerate(texts):
            out[i, len(t.split()) % 1024] = 1.0
            out[i, 0] += 0.5
        return out


def test_token_budget_shrinks_batches_for_long_texts_and_keeps_input_order(tmp_path):
    texts = [" ".join(["w"] * n) for n in (3, 40, 5, 20, 4, 6)]
    fake = _FakeHarrier()
    enc = HarrierEncoder(cache_dir=tmp_path, batch_size=4, max_batch_token_sq=1600)
    enc._model = fake
    out = enc.encode(texts)

    # Longest first; batch * tokens**2 <= 1600 gives 1 x 40, 4 x 20 (capped by batch_size), then the rest.
    assert [len(b) for b in fake.batches] == [1, 4, 1]
    assert [len(b[0].split()) for b in fake.batches] == [40, 20, 3]
    for row, n in zip(out, (3, 40, 5, 20, 4, 6)):
        assert int(np.argmax(row[1:])) + 1 == n
    np.testing.assert_allclose(np.linalg.norm(out, axis=1), 1.0, atol=1e-6)

    # Everything was cached: a second encoder answers without a model.
    again = HarrierEncoder(cache_dir=tmp_path, max_batch_token_sq=1600)
    np.testing.assert_array_equal(again.encode(texts), out)
    assert again._model is None


def test_token_budget_counts_the_prompt_tokens(tmp_path):
    fake = _FakeHarrier()
    enc = HarrierEncoder(cache_dir=tmp_path, batch_size=8, max_batch_token_sq=400)
    enc._model = fake
    enc.encode([" ".join(["w"] * 10)] * 1 + [" ".join(["v"] * 10)], prompt=" ".join(["p"] * 10))
    assert [len(b) for b in fake.batches] == [1, 1]  # 20 tokens each with the prompt: 400 // 400 = 1
