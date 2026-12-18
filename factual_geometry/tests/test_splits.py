"""Unit tests for the Stage 0 grouped splits (synthetic groups, plus the committed split file)."""

from __future__ import annotations

import json
from collections import Counter

import pytest

from experiments.factual_geometry.loaders import CANONICAL_CONFLICT_TYPES, ClaimGroup, ClaimVariant
from experiments.factual_geometry.paths import FIXTURES_DIR, SPLITS_DIR
from experiments.factual_geometry.step2.splits import (
    N_FOLDS,
    SPLITS_VERSION,
    audit,
    build_splits,
    fingerprint,
    group_key,
    load_collision_fixture,
    load_splits,
    normalize_doi,
    ood_gate_registry,
    write_splits,
)


def make_groups(n_papers: int = 120, seed_offset: int = 0) -> list[ClaimGroup]:
    """Papers with 1 to 4 claims each; a paper's claims share a DOI and may differ in conflict type."""
    groups = []
    k = 0
    for paper in range(n_papers):
        for j in range(1 + paper % 4):
            ct = CANONICAL_CONFLICT_TYPES[(paper + j * (paper % 3)) % len(CANONICAL_CONFLICT_TYPES)]
            sid = f"S{k + seed_offset:05d}"
            groups.append(
                ClaimGroup(
                    seed_id=sid,
                    source_text=f"source claim {sid}",
                    consensus=(ClaimVariant(f"{sid}-min", f"paraphrase of {sid}", "consensus", consensus_subtype="surface"),),
                    conflicts=(ClaimVariant(f"{sid}-X", f"contradiction of {sid}", "conflict", conflict_type=ct),) if k % 5 else (),
                    source_doi=f"10.1000/paper-{paper}",
                )
            )
            k += 1
    return groups


def test_normalize_doi_and_group_key():
    assert normalize_doi(" https://doi.org/10.1186/S12870-018-1268-7 ") == "10.1186/s12870-018-1268-7"
    assert normalize_doi("doi:10.1/AbC") == "10.1/abc"
    g = make_groups(1)[0]
    assert group_key(g) == ("10.1000/paper-0", "doi")


def test_missing_doi_falls_back_to_seed_id():
    g = ClaimGroup("S1", "text", (), (), source_doi=None)
    assert group_key(g) == ("seed:S1", "seed_id")
    rows = build_splits([g, ClaimGroup("S2", "other", (), (), source_doi="")])
    assert {r.group_key_kind for r in rows} == {"seed_id"}


def test_zero_group_overlap_across_cv_folds_and_splits():
    groups = make_groups()
    rows = build_splits(groups)
    folds: dict[str, set[int]] = {}
    splits: dict[str, set[str]] = {}
    for r in rows:
        folds.setdefault(r.group_key, set()).add(r.cv_fold)
        splits.setdefault(r.group_key, set()).add(r.split)
    assert all(len(v) == 1 for v in folds.values())
    assert all(len(v) == 1 for v in splits.values())
    assert {r.cv_fold for r in rows} == set(range(N_FOLDS))
    assert {r.split for r in rows} == {"train", "val", "test"}
    report = audit(rows, groups)
    assert report["group_keys_in_multiple_cv_folds"] == 0
    assert report["group_keys_in_multiple_splits"] == 0
    assert report["texts_in_multiple_cv_folds"] == 0
    assert report["texts_in_multiple_splits"] == 0


def test_folds_and_splits_are_balanced_and_stratified():
    rows = [r for r in build_splits(make_groups(400)) if r.dual]
    per_fold = Counter(r.cv_fold for r in rows)
    assert max(per_fold.values()) - min(per_fold.values()) <= 0.05 * len(rows)
    share = {s: n / len(rows) for s, n in Counter(r.split for r in rows).items()}
    assert share["train"] == pytest.approx(0.70, abs=0.05)
    assert share["val"] == pytest.approx(0.15, abs=0.05)
    assert share["test"] == pytest.approx(0.15, abs=0.05)
    for ct in CANONICAL_CONFLICT_TYPES:
        n = Counter(r.split for r in rows if r.conflict_type == ct)
        assert n["train"] > n["val"] > 0 and n["test"] > 0


def test_assignment_is_deterministic_and_seeded():
    groups = make_groups()
    a = build_splits(groups, seed=42)
    assert fingerprint(a) == fingerprint(build_splits(list(reversed(groups)), seed=42))
    assert fingerprint(a) != fingerprint(build_splits(groups, seed=7))


def test_collision_papers_are_excluded_from_training():
    groups = make_groups()
    doi = "10.1000/paper-7"
    text = next(g for g in groups if g.source_doi == "10.1000/paper-11").conflicts[0].text
    rows = build_splits(groups, exclude_keys=[doi.upper(), "10.9999/not-in-pilot"], exclude_texts=[text])
    excluded = {r.group_key for r in rows if r.fit_excluded}
    assert excluded == {doi, "10.1000/paper-11"}
    for r in rows:
        if r.group_key in excluded:
            assert r.split == "test" and r.fit_excluded
        else:
            assert not r.fit_excluded
    assert audit(rows, groups)["fit_excluded_in_train_or_val"] == 0


def test_write_and_load_round_trip(tmp_path):
    groups = make_groups(40)
    rows = build_splits(groups, exclude_keys=["10.1000/paper-3"])
    pairs = [{"pair": 1, "tag": "numeric", "doi": "10.1000/paper-3", "text_a": "a", "text_b": "b"}, {"pair": 6, "tag": "trivial", "doi": "10.5/x", "text_a": "c", "text_b": "d"}]
    paths = write_splits(rows, groups, tmp_path, seed=42, collision_pairs=pairs)
    loaded = load_splits(tmp_path)
    assert [loaded[r.seed_id] for r in rows] == list(rows)
    manifest = json.loads(paths["manifest"].read_text())
    assert manifest["fingerprint"] == fingerprint(rows)
    assert manifest["audit"]["group_keys_in_multiple_splits"] == 0
    gates = json.loads(paths["gates"].read_text())
    assert [g["name"] for g in gates["gates"]] == ["exact_collision_pairs", "fof_bench_scientific", "step1_retrieval_recall"]
    assert gates["gates"][0]["trivial_pairs"] == [6] and gates["gates"][0]["numeric_entity_pairs"] == [1]
    assert gates["gates"][0]["pilot_papers_fit_excluded"] == ["10.1000/paper-3"]


def test_tampered_split_file_is_rejected(tmp_path):
    groups = make_groups(20)
    paths = write_splits(build_splits(groups), groups, tmp_path, seed=42)
    text = paths["csv"].read_text().replace(",train,", ",val,", 1)
    paths["csv"].write_text(text)
    with pytest.raises(ValueError, match="fingerprint"):
        load_splits(tmp_path)


def test_gate_registry_is_eval_only():
    rows = build_splits(make_groups(20), exclude_keys=["10.1000/paper-2"])
    reg = ood_gate_registry(load_collision_fixture(), rows)
    assert "never used for training" in reg["policy"]
    assert reg["gates"][0]["trivial_pairs"] == [6, 8, 9]
    assert reg["gates"][0]["numeric_entity_pairs"] == [1, 2, 3, 4, 5, 7]
    assert len(reg["gates"][0]["collision_dois"]) == 9


# ---------------------------------------------------------------------------
# The committed split file
# ---------------------------------------------------------------------------

COMMITTED = SPLITS_DIR / f"pilot_splits_{SPLITS_VERSION}.csv"


@pytest.mark.skipif(not COMMITTED.exists(), reason="Stage 0 splits have not been generated")
def test_committed_splits_have_no_leakage():
    rows = list(load_splits(COMMITTED).values())  # also checks the manifest fingerprint
    folds: dict[str, set[int]] = {}
    splits: dict[str, set[str]] = {}
    for r in rows:
        folds.setdefault(r.group_key, set()).add(r.cv_fold)
        splits.setdefault(r.group_key, set()).add(r.split)
    assert all(len(v) == 1 for v in folds.values())
    assert all(len(v) == 1 for v in splits.values())
    assert all(r.group_key_kind == "doi" for r in rows)

    collision_dois = {normalize_doi(p["doi"]) for p in json.loads((FIXTURES_DIR / "collision_pairs.json").read_text())["pairs"]}
    in_pilot = collision_dois & set(folds)
    assert in_pilot, "expected some collision papers among the pilot DOIs"
    for r in rows:
        if r.group_key in collision_dois:
            assert r.fit_excluded and r.split == "test"
    assert not any(r.fit_excluded and r.split in ("train", "val") for r in rows)
