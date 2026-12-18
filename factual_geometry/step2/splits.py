"""Stage 0: leak-free grouped splits and the eval-only OOD gate registry.

Every pilot source claim (``seed_id``) is assigned by its **paper** (``reference_doi``), so two
claims from the same paper never sit on opposite sides of a split. A claim without a DOI falls
back to its own ``seed_id`` as the group key and is counted in the manifest, because same-paper
leakage cannot be ruled out for it.

Two assignments are written per claim:

- ``cv_fold`` (0..4): 5-fold grouped CV for the Stage 1 combiners. Combiner metrics are reported
  out-of-fold only.
- ``split`` (``train`` / ``val`` / ``test``, 70/15/15): locked split reserved for Stage 2.

Both are stratified by the paper's majority conflict type. Papers that also contain one of the
nine exact-collision pairs are flagged ``fit_excluded``: they are forced into ``test`` and are
dropped from every CV training fold, so the collision gate stays eval-only.

Usage (from the FactTrace-Prod repo root)::

    PYTHONPATH=$(pwd) FG_DATA_DIR=/home/ubuntu/data/factual_geometry \\
        .venv/bin/python -m experiments.factual_geometry.step2.splits
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from ..loaders import ClaimGroup, _default_local_dir, load_claim_groups
from ..paths import FIXTURES_DIR, PACKAGE_ROOT, SPLITS_DIR

LOG = logging.getLogger("step2.splits")

SPLITS_VERSION = "v1"
DEFAULT_SEED = 42
N_FOLDS = 5
SPLIT_FRACTIONS: tuple[tuple[str, float], ...] = (("train", 0.70), ("val", 0.15), ("test", 0.15))
NO_CONFLICT_STRATUM = "none"

FOF_BENCH_DATASET = "MaxDevv/FOF-Bench"
FOF_BENCH_REVISION = "fcea43775e1cbb4c7448ef1a8fd14f487bc5152c"
FOF_BENCH_SOURCES = ("arxiv", "pubmed")
FOF_BENCH_PER_SOURCE = 1000
STEP1_CORPUS_SIZE = 100_000
STEP1_KS = (100, 1000)


@dataclass(frozen=True)
class SplitRow:
    """Split assignment of one pilot source claim."""

    seed_id: str
    group_key: str
    group_key_kind: str  # "doi" | "seed_id"
    stratum: str  # the paper's majority conflict type, or "none"
    conflict_type: str  # this claim's own conflict type ("" when it has no conflict variant)
    n_consensus: int
    n_conflicts: int
    dual: bool  # has both consensus and conflict variants (the 5,748 evaluated groups)
    cv_fold: int
    split: str
    fit_excluded: bool  # shares a paper or a text with an eval-only OOD gate; never fitted on


def normalize_doi(doi: str | None) -> str:
    """Lower-case a DOI and strip URL/``doi:`` prefixes so one paper maps to one key."""
    d = (doi or "").strip().lower()
    for prefix in ("https://doi.org/", "http://doi.org/", "https://dx.doi.org/", "http://dx.doi.org/", "doi:"):
        if d.startswith(prefix):
            d = d[len(prefix) :]
    return d.strip()


def group_key(group: ClaimGroup) -> tuple[str, str]:
    """``(key, kind)``: the paper DOI when present, else the claim's own ``seed_id``."""
    doi = normalize_doi(group.source_doi)
    if doi:
        return doi, "doi"
    return f"seed:{group.seed_id}", "seed_id"


def _own_conflict_type(group: ClaimGroup) -> str:
    types = Counter(v.conflict_type or "Unknown" for v in group.conflicts)
    return sorted(types.items(), key=lambda kv: (-kv[1], kv[0]))[0][0] if types else ""


def _texts(group: ClaimGroup) -> list[str]:
    return [group.source_text] + [v.text for v in group.consensus] + [v.text for v in group.conflicts]


def _deal_folds(keys: Sequence[str], weight: Mapping[str, int], n_folds: int, rng: np.random.RandomState, load: np.ndarray) -> dict[str, int]:
    """Greedy balanced assignment: heaviest papers first, each to the currently lightest fold."""
    order = list(keys)
    rng.shuffle(order)
    order.sort(key=lambda k: -weight[k])  # stable, so the shuffle breaks ties
    local = np.zeros(n_folds, dtype=np.int64)
    out: dict[str, int] = {}
    for k in order:
        fold = min(range(n_folds), key=lambda f: (local[f], load[f], f))
        out[k] = fold
        local[fold] += weight[k]
        load[fold] += weight[k]
    return out


def _cut_fractions(keys: Sequence[str], weight: Mapping[str, int], fractions: Sequence[tuple[str, float]], rng: np.random.RandomState) -> dict[str, str]:
    """Shuffle papers and cut the cumulative claim count at the split fractions."""
    order = list(keys)
    rng.shuffle(order)
    total = sum(weight[k] for k in order)
    bounds = np.cumsum([f for _name, f in fractions]) * total
    out: dict[str, str] = {}
    seen = 0.0
    for k in order:
        mid = seen + weight[k] / 2.0  # assign by the paper's midpoint so a large paper is not biased to one side
        idx = int(np.searchsorted(bounds, mid, side="right"))
        out[k] = fractions[min(idx, len(fractions) - 1)][0]
        seen += weight[k]
    return out


def build_splits(
    groups: Sequence[ClaimGroup],
    *,
    seed: int = DEFAULT_SEED,
    n_folds: int = N_FOLDS,
    fractions: Sequence[tuple[str, float]] = SPLIT_FRACTIONS,
    exclude_keys: Iterable[str] = (),
    exclude_texts: Iterable[str] = (),
) -> list[SplitRow]:
    """Assign every group a CV fold and a train/val/test split with zero group-key overlap.

    ``exclude_keys`` (paper DOIs) and ``exclude_texts`` mark eval-only material: any group whose
    key is listed, or that contains a listed text, makes its whole paper ``fit_excluded``.
    """
    if abs(sum(f for _n, f in fractions) - 1.0) > 1e-9:
        raise ValueError(f"Split fractions must sum to 1, got {fractions}")
    seed_ids = [g.seed_id for g in groups]
    if len(set(seed_ids)) != len(seed_ids):
        raise ValueError("Duplicate seed_id in groups")

    key_of: dict[str, tuple[str, str]] = {g.seed_id: group_key(g) for g in groups}
    members: dict[str, list[ClaimGroup]] = defaultdict(list)
    for g in groups:
        members[key_of[g.seed_id][0]].append(g)

    excluded = {normalize_doi(k) for k in exclude_keys} & set(members)
    bad_texts = set(exclude_texts)
    if bad_texts:
        for key, gs in members.items():
            if any(t in bad_texts for g in gs for t in _texts(g)):
                excluded.add(key)

    stratum: dict[str, str] = {}
    n_dual: dict[str, int] = {}
    n_all: dict[str, int] = {}
    for key, gs in members.items():
        types = Counter(t for t in (_own_conflict_type(g) for g in gs) if t)
        stratum[key] = sorted(types.items(), key=lambda kv: (-kv[1], kv[0]))[0][0] if types else NO_CONFLICT_STRATUM
        n_dual[key] = sum(1 for g in gs if g.consensus and g.conflicts)
        n_all[key] = len(gs)

    # Papers with evaluated (dual) claims are balanced on those; the rest are balanced on all claims.
    tiers = (
        ([k for k in sorted(members) if n_dual[k] > 0], n_dual),
        ([k for k in sorted(members) if n_dual[k] == 0], n_all),
    )
    cv_rng = np.random.RandomState(seed)
    split_rng = np.random.RandomState(seed + 1)
    fold_of: dict[str, int] = {}
    split_of: dict[str, str] = {}
    for tier_keys, weight in tiers:
        load = np.zeros(n_folds, dtype=np.int64)
        by_stratum: dict[str, list[str]] = defaultdict(list)
        for k in tier_keys:
            by_stratum[stratum[k]].append(k)
        for s in sorted(by_stratum):
            keys = by_stratum[s]
            fold_of.update(_deal_folds(keys, weight, n_folds, cv_rng, load))
            split_of.update(_cut_fractions([k for k in keys if k not in excluded], weight, fractions, split_rng))
    for k in excluded:
        split_of[k] = "test"

    rows = []
    for g in sorted(groups, key=lambda g: g.seed_id):
        key, kind = key_of[g.seed_id]
        rows.append(
            SplitRow(
                seed_id=g.seed_id,
                group_key=key,
                group_key_kind=kind,
                stratum=stratum[key],
                conflict_type=_own_conflict_type(g),
                n_consensus=len(g.consensus),
                n_conflicts=len(g.conflicts),
                dual=bool(g.consensus and g.conflicts),
                cv_fold=fold_of[key],
                split=split_of[key],
                fit_excluded=key in excluded,
            )
        )
    return rows


def fingerprint(rows: Sequence[SplitRow]) -> str:
    """Stable hash of the assignment, recorded in the manifest and checked on load."""
    lines = sorted(f"{r.seed_id},{r.group_key},{r.cv_fold},{r.split},{int(r.fit_excluded)}" for r in rows)
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()[:16]


def audit(rows: Sequence[SplitRow], groups: Sequence[ClaimGroup]) -> dict[str, Any]:
    """Leakage checks: group keys and texts that appear in more than one fold or split."""
    by_seed = {r.seed_id: r for r in rows}
    key_folds: dict[str, set[int]] = defaultdict(set)
    key_splits: dict[str, set[str]] = defaultdict(set)
    for r in rows:
        key_folds[r.group_key].add(r.cv_fold)
        key_splits[r.group_key].add(r.split)
    text_folds: dict[str, set[int]] = defaultdict(set)
    text_splits: dict[str, set[str]] = defaultdict(set)
    for g in groups:
        r = by_seed[g.seed_id]
        for t in _texts(g):
            text_folds[t].add(r.cv_fold)
            text_splits[t].add(r.split)
    return {
        "group_keys_in_multiple_cv_folds": sum(len(v) > 1 for v in key_folds.values()),
        "group_keys_in_multiple_splits": sum(len(v) > 1 for v in key_splits.values()),
        "texts_in_multiple_cv_folds": sum(len(v) > 1 for v in text_folds.values()),
        "texts_in_multiple_splits": sum(len(v) > 1 for v in text_splits.values()),
        "fit_excluded_in_train_or_val": sum(r.fit_excluded and r.split != "test" for r in rows),
    }


def summarize(rows: Sequence[SplitRow]) -> dict[str, Any]:
    dual = [r for r in rows if r.dual]

    def table(items: Sequence[SplitRow], attr: str) -> dict[str, dict[str, int]]:
        out: dict[str, Counter] = defaultdict(Counter)
        for r in items:
            out[str(getattr(r, attr))][r.conflict_type or NO_CONFLICT_STRATUM] += 1
        return {k: dict(sorted(v.items())) for k, v in sorted(out.items())}

    return {
        "n_claims": len(rows),
        "n_dual_claims": len(dual),
        "n_group_keys": len({r.group_key for r in rows}),
        "n_dual_group_keys": len({r.group_key for r in dual}),
        "group_key_kinds": dict(Counter(r.group_key_kind for r in rows)),
        "n_fit_excluded_claims": sum(r.fit_excluded for r in rows),
        "n_fit_excluded_dual_claims": sum(r.fit_excluded for r in dual),
        "dual_claims_per_cv_fold": dict(sorted(Counter(r.cv_fold for r in dual).items())),
        "dual_claims_per_split": dict(Counter(r.split for r in dual)),
        "dual_group_keys_per_split": {s: len({r.group_key for r in dual if r.split == s}) for s, _f in SPLIT_FRACTIONS},
        "dual_conflict_types_per_cv_fold": table(dual, "cv_fold"),
        "dual_conflict_types_per_split": table(dual, "split"),
    }


def ood_gate_registry(collision_pairs: Sequence[Mapping[str, Any]], rows: Sequence[SplitRow]) -> dict[str, Any]:
    """The three eval-only regression gates. None of them may enter training or CV fitting."""
    excluded = sorted({r.group_key for r in rows if r.fit_excluded})
    return {
        "policy": "eval-only: never used for training, CV fitting, hyperparameter or checkpoint selection",
        "gates": [
            {
                "name": "exact_collision_pairs",
                "fixture": "fixtures/collision_pairs.json",
                "trivial_pairs": [int(p["pair"]) for p in collision_pairs if p.get("tag") == "trivial"],
                "numeric_entity_pairs": [int(p["pair"]) for p in collision_pairs if p.get("tag") != "trivial"],
                "collision_dois": sorted({normalize_doi(p.get("doi")) for p in collision_pairs if p.get("doi")}),
                "pilot_papers_fit_excluded": excluded,
                "pilot_claims_fit_excluded": sorted(r.seed_id for r in rows if r.fit_excluded),
                "pass_rule": "every numeric/entity pair scores below every trivial pair",
            },
            {
                "name": "fof_bench_scientific",
                "dataset": FOF_BENCH_DATASET,
                "revision": FOF_BENCH_REVISION,
                "split": "test",
                "sources": list(FOF_BENCH_SOURCES),
                "triplets_per_source": FOF_BENCH_PER_SOURCE,
                "sample_seed": DEFAULT_SEED,
                "flag": "--run-fof-bench-ood",
                "note": "FOF-80M was trained on this benchmark's train split, so it is in-distribution for FOF-80M and out-of-distribution for everything else.",
            },
            {
                "name": "step1_retrieval_recall",
                "retriever": "frozen raw microsoft/harrier-oss-v1-0.6b, exact cosine",
                "pool": f"pilot sources + {STEP1_CORPUS_SIZE} claims.csv distractors (seed {DEFAULT_SEED})",
                "ks": list(STEP1_KS),
                "pass_rule": "paraphrase Recall@1000 within 1 pp of raw Harrier",
            },
        ],
    }


def write_splits(
    rows: Sequence[SplitRow],
    groups: Sequence[ClaimGroup],
    out_dir: str | Path,
    *,
    seed: int,
    collision_pairs: Sequence[Mapping[str, Any]] = (),
    source: str = "",
) -> dict[str, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    csv_path = out / f"pilot_splits_{SPLITS_VERSION}.csv"
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(SplitRow.__dataclass_fields__))
        w.writeheader()
        for r in rows:
            w.writerow({k: (int(v) if isinstance(v, bool) else v) for k, v in asdict(r).items()})
    manifest = {
        "version": SPLITS_VERSION,
        "seed": seed,
        "n_folds": N_FOLDS,
        "fractions": dict(SPLIT_FRACTIONS),
        "group_key": "reference_doi (normalized); seed_id fallback when the DOI is missing",
        "stratification": "paper's majority conflict type",
        "source": source,
        "fingerprint": fingerprint(rows),
        "summary": summarize(rows),
        "audit": audit(rows, groups),
    }
    manifest_path = out / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    gates_path = out / "ood_gates.json"
    gates_path.write_text(json.dumps(ood_gate_registry(collision_pairs, rows), indent=2) + "\n")
    return {"csv": csv_path, "manifest": manifest_path, "gates": gates_path}


def load_splits(path: str | Path | None = None) -> dict[str, SplitRow]:
    """Read ``pilot_splits_<version>.csv`` (a file or its directory) into ``{seed_id: SplitRow}``."""
    p = Path(path) if path is not None else SPLITS_DIR
    if p.is_dir():
        p = p / f"pilot_splits_{SPLITS_VERSION}.csv"
    out: dict[str, SplitRow] = {}
    with p.open(newline="") as f:
        for r in csv.DictReader(f):
            out[r["seed_id"]] = SplitRow(
                seed_id=r["seed_id"],
                group_key=r["group_key"],
                group_key_kind=r["group_key_kind"],
                stratum=r["stratum"],
                conflict_type=r["conflict_type"],
                n_consensus=int(r["n_consensus"]),
                n_conflicts=int(r["n_conflicts"]),
                dual=bool(int(r["dual"])),
                cv_fold=int(r["cv_fold"]),
                split=r["split"],
                fit_excluded=bool(int(r["fit_excluded"])),
            )
    manifest = p.parent / "manifest.json"
    if manifest.exists():
        want = json.loads(manifest.read_text()).get("fingerprint")
        got = fingerprint(list(out.values()))
        if want and want != got:
            raise ValueError(f"Split file {p} does not match its manifest fingerprint ({got} != {want})")
    return out


def load_collision_fixture(path: str | Path | None = None) -> list[dict[str, Any]]:
    return json.loads(Path(path or FIXTURES_DIR / "collision_pairs.json").read_text())["pairs"]


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", default=str(_default_local_dir()), help="Local data root ($FG_DATA_DIR).")
    p.add_argument("--dataset", default=None, help="Pilot CSV directory (default: <data-dir>/pilot_stage).")
    p.add_argument("--collisions", default=str(FIXTURES_DIR / "collision_pairs.json"))
    p.add_argument("--output-dir", default=str(SPLITS_DIR))
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    ns = _parse_args(argv)
    dataset = ns.dataset or str(Path(ns.data_dir) / "pilot_stage")
    groups = load_claim_groups(dataset, dataset_format="pilot_csv", require_both=False)
    pairs = load_collision_fixture(ns.collisions)
    rows = build_splits(
        groups,
        seed=ns.seed,
        exclude_keys=[p["doi"] for p in pairs if p.get("doi")],
        exclude_texts=[t for p in pairs for t in (p["text_a"], p["text_b"])],
    )
    n_fallback = sum(r.group_key_kind == "seed_id" for r in rows)
    if n_fallback:
        LOG.warning(
            "%d of %d claims have no DOI and are grouped by seed_id; same-paper leakage cannot be ruled out for them.",
            n_fallback,
            len(rows),
        )
    out_dir = Path(ns.output_dir)
    try:
        source = str(Path(dataset).resolve().relative_to(PACKAGE_ROOT))
    except ValueError:
        source = str(dataset)
    paths = write_splits(rows, groups, out_dir, seed=ns.seed, collision_pairs=pairs, source=source)
    manifest = json.loads(paths["manifest"].read_text())
    print(json.dumps({k: manifest[k] for k in ("version", "fingerprint", "summary", "audit")}, indent=2))
    LOG.info("Wrote %s", paths["csv"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
