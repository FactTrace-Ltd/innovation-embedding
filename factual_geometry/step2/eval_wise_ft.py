"""Stage 2, rung 2C: WiSE-FT weight interpolation between the frozen and the tuned scorer.

``θ(λ) = (1 - λ)·θ_base + λ·θ_tuned`` for ``λ`` in {0, 0.2, 0.4, 0.6, 0.8, 1.0}. For the linear
adapter this is ``λ·ΔW``; for LoRA it is the low-rank update scaled by ``λ``. Each ``λ`` gets one
row of a Pareto table: the balanced validation objective against the eval-only regression
gates (FOF-Bench, the collision pairs, retrieval recall) and collapse diagnostics (variance in
the top 256 principal components, the cosine distribution of random pairs, ITQ bit balance).

``λ*`` is chosen on ``val`` only. The locked ``test`` split is scored once, at ``λ*``, with
``--evaluate-test``; a marker file refuses a second look.

Supported today: adapters exported by ``train_linear_adapter.py``. The LoRA path needs the
tuned encoder to re-encode every text at each ``λ`` and is not wired yet (``interpolate_state``
below is the weight arithmetic it will use).

Usage (from the FactTrace-Prod repo root; needs a trained adapter)::

    PYTHONPATH=$(pwd) FG_DATA_DIR=/home/ubuntu/data/factual_geometry \\
        .venv/bin/python -m experiments.factual_geometry.step2.eval_wise_ft \\
        --adapter experiments/factual_geometry/results/regularized_adaptation/linear_adapter/linear_adapter_raw_mix0.2.npz
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from ..encoder import l2_normalize
from ..fof.eval_fof_benchmark import (
    NUMERIC_ENTITY_PAIRS,
    TRIVIAL_PAIRS,
    fit_itq,
    load_collision_pairs,
    load_corpus_slice,
    load_embedding_row_index,
    load_harrier_cached_vectors,
    load_stored_rows,
    recall_rows,
    retrieval_queries,
    true_source_ranks,
    write_csv,
)
from ..loaders import _default_local_dir, collect_unique_texts, load_claim_groups
from ..paths import ADAPTATION_DIR, FIXTURES_DIR, SPLITS_DIR, STEP2_HARRIER_CACHE_DIR
from ..probes.probe_3_subspace_diagnostics import fit_full_pca
from .adaptation import safe_output_path, selection_objective
from .data import PairTable, build_pair_table, restrict
from .eval_step2_hybrid import load_fof_bench, stored_collision_vectors
from .splits import DEFAULT_SEED, FOF_BENCH_PER_SOURCE, load_splits
from .train_linear_adapter import INPUT_CACHES, adapter_pair_scores, apply_adapter

LOG = logging.getLogger("step2.wise_ft")

LAMBDAS = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
TEST_MARKER = "test_evaluated_once.json"


def interpolate_state(base: Mapping[str, np.ndarray], tuned: Mapping[str, np.ndarray], lam: float) -> dict[str, np.ndarray]:
    """``(1 - λ)·θ_base + λ·θ_tuned`` for every weight; the two states must have the same keys and shapes."""
    if set(base) != set(tuned):
        raise ValueError("Base and tuned states have different parameters")
    out = {}
    for name, b in base.items():
        t = np.asarray(tuned[name])
        if t.shape != np.asarray(b).shape:
            raise ValueError(f"Shape mismatch for {name}: {np.asarray(b).shape} vs {t.shape}")
        out[name] = (1.0 - lam) * np.asarray(b) + lam * t
    return out


def interpolate_adapter(delta_w: np.ndarray, lam: float) -> np.ndarray:
    """Linear adapter at ``λ``: the base is ``ΔW = 0``, so the interpolation is ``λ·ΔW``."""
    return interpolate_state({"delta_W": np.zeros_like(delta_w)}, {"delta_W": delta_w}, lam)["delta_W"]


def collapse_diagnostics(vectors: np.ndarray, *, head: int = 256, n_pairs: int = 200_000, itq_iters: int = 20, seed: int = 42) -> dict[str, float]:
    """Signs that a tuned space has collapsed: variance concentration, cosine spread, ITQ bit balance."""
    X = l2_normalize(vectors)
    rng = np.random.RandomState(seed)
    i, j = rng.randint(0, len(X), n_pairs), rng.randint(0, len(X), n_pairs)
    keep = i != j
    cos = np.einsum("ij,ij->i", X[i[keep]].astype(np.float64), X[j[keep]].astype(np.float64))
    out = {
        "top_pc_variance": float(fit_full_pca(X).variance_explained_ratio(min(head, X.shape[1]))),
        "cos_p5": float(np.percentile(cos, 5)),
        "cos_p50": float(np.percentile(cos, 50)),
        "cos_p95": float(np.percentile(cos, 95)),
    }
    if X.shape[1] > head and len(X) > head:
        _c, _W, stats = fit_itq(X, bits=head, iters=itq_iters, sample=min(50_000, len(X)), seed=seed)
        out.update(itq_bit_balance_min=stats["bit_balance_min"], itq_bit_balance_max=stats["bit_balance_max"])
    return out


def collision_gate(pairs: Sequence[Mapping[str, Any]], vec_map: Mapping[str, np.ndarray], delta_w: np.ndarray) -> dict[str, Any]:
    """How many numeric/entity collision pairs score below every trivial pair under the adapter."""
    cos = {}
    for p in pairs:
        a, b = (apply_adapter(vec_map[p[k]][None, :], delta_w)[0].astype(np.float64) for k in ("text_a", "text_b"))
        cos[int(p["pair"])] = float(a @ b)
    floor = min(cos[p] for p in TRIVIAL_PAIRS)
    return {"collision_pairs_below_trivial": int(sum(cos[p] < floor for p in NUMERIC_ENTITY_PAIRS)), "collision_margin": floor - max(cos[p] for p in NUMERIC_ENTITY_PAIRS)}


def pareto_row(
    lam: float,
    delta_w: np.ndarray,
    val_table: PairTable,
    vec_map: Mapping[str, np.ndarray],
    baseline_rows: Sequence[Mapping[str, Any]] | None,
    *,
    diag_vectors: np.ndarray | None = None,
    bench: tuple[Sequence[Mapping[str, str]], Mapping[str, np.ndarray]] | None = None,
    collisions: tuple[Sequence[Mapping[str, Any]], Mapping[str, np.ndarray]] | None = None,
    retrieval: tuple[np.ndarray, np.ndarray, np.ndarray, Sequence[str]] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """One Pareto-table row for the adapter at ``λ``; also returns the validation slice rows."""
    d = interpolate_adapter(delta_w, lam)
    obj, rows = selection_objective(val_table, adapter_pair_scores(val_table, vec_map, d), baseline_rows)
    head = next(r for r in rows if (r["slice_type"], r["slice"]) == ("subset", "all"))
    row: dict[str, Any] = {"lambda": lam, **{f"val_{k}": v for k, v in obj.items()}, "val_separable_rate": head["separable_rate"], "val_roc_auc": head["roc_auc"]}
    if bench is not None:
        triplets, bvecs = bench
        z = {t: apply_adapter(v[None, :], d)[0].astype(np.float64) for t, v in bvecs.items()}
        row["fof_bench_triplet_accuracy"] = float(np.mean([z[t["anchor"]] @ z[t["positive"]] > z[t["anchor"]] @ z[t["negative"]] for t in triplets]))
    if collisions is not None:
        row.update(collision_gate(collisions[0], collisions[1], d))
    if retrieval is not None:
        queries, pool, true_idx, sets = retrieval
        ranks = true_source_ranks(apply_adapter(queries, d), apply_adapter(pool, d), true_idx)
        rec = {r["query_set"]: r for r in recall_rows("adapted", sets, ranks, len(pool))}
        # Diagnostic only: Step 1 stays frozen raw Harrier whatever this number says.
        row["diagnostic_recall_at_1000_if_used_for_step1"] = rec["paraphrase_all"]["R@1000"]
    if diag_vectors is not None:
        row.update(collapse_diagnostics(apply_adapter(diag_vectors, d)))
    return row, rows


def select_lambda(rows: Sequence[Mapping[str, Any]], *, tolerance: float = 1e-4) -> float:
    """``λ*``: best validation objective; within ``tolerance`` the smallest ``λ`` (closest to the frozen model) wins."""
    best = max(r["val_objective"] for r in rows)
    return float(min(r["lambda"] for r in rows if r["val_objective"] >= best - tolerance))


def evaluate_test_once(out_dir: Path, lam: float, delta_w: np.ndarray, test_table: PairTable, vec_map: Mapping[str, np.ndarray], *, force: bool = False) -> list[dict[str, Any]]:
    """Score the locked test split at ``λ*``. A marker file makes a second evaluation an explicit decision."""
    marker = out_dir / TEST_MARKER
    if marker.exists() and not force:
        raise RuntimeError(f"The test split was already evaluated ({marker}). Re-running it turns test into a tuning set; pass --force only if you accept that.")
    _obj, rows = selection_objective(test_table, adapter_pair_scores(test_table, vec_map, interpolate_adapter(delta_w, lam)), None)
    base_obj, base_rows = selection_objective(test_table, adapter_pair_scores(test_table, vec_map, np.zeros_like(delta_w)), None)
    out = [{"model": f"adapter λ={lam:g}", **r} for r in rows] + [{"model": "frozen (λ=0)", **r} for r in base_rows]
    marker.write_text(json.dumps({"lambda": lam, "n_groups": len(test_table.groups)}, indent=2) + "\n")
    return out


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--adapter", required=True, help="Linear adapter .npz from train_linear_adapter.py.")
    p.add_argument("--input-cache", default=None, choices=sorted(INPUT_CACHES), help="Default: read from the adapter's metadata.")
    p.add_argument("--data-dir", default=str(_default_local_dir()))
    p.add_argument("--splits-dir", default=str(SPLITS_DIR))
    p.add_argument("--output-dir", default=str(ADAPTATION_DIR / "wise_ft"))
    p.add_argument("--lambdas", type=float, nargs="+", default=list(LAMBDAS))
    p.add_argument("--corpus-size", type=int, default=20_000, help="Stored corpus vectors for the collapse and retrieval diagnostics (raw input only).")
    p.add_argument("--run-fof-bench-ood", action="store_true", help="Add FOF-Bench accuracy (uses the Harrier vectors cached by eval_step2_hybrid.py).")
    p.add_argument("--evaluate-test", action="store_true", help="Score the locked test split once at λ*.")
    p.add_argument("--force", action="store_true", help="Allow a repeated test evaluation.")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    ns = _parse_args(argv)
    with np.load(ns.adapter, allow_pickle=False) as arc:
        delta_w = np.asarray(arc["delta_W"], dtype=np.float32)
        meta = json.loads(str(arc["meta"])) if "meta" in arc.files else {}
    input_cache = ns.input_cache or meta.get("config", {}).get("input_cache", "prompted")
    prompt = INPUT_CACHES[input_cache]
    data_dir = Path(ns.data_dir)
    groups = load_claim_groups(str(data_dir / "pilot_stage"), dataset_format="pilot_csv")
    table = build_pair_table(groups, load_splits(ns.splits_dir))
    vec_map = load_harrier_cached_vectors(collect_unique_texts(groups), data_dir / "harrier_cache", prompt)
    if vec_map is None:
        raise SystemExit(f"Harrier cache for input cache {input_cache!r} does not cover the pilot texts.")
    val_table, _ = restrict(table, (table.split == "val") & table.fit_ok)

    pairs = load_collision_pairs(FIXTURES_DIR / "collision_pairs.json")
    ctexts = [t for p in pairs for t in (p["text_a"], p["text_b"])]
    cvecs = stored_collision_vectors(pairs, data_dir) if prompt is None else load_harrier_cached_vectors(ctexts, STEP2_HARRIER_CACHE_DIR, prompt)
    bench = None
    if ns.run_fof_bench_ood:
        triplets = load_fof_bench(FOF_BENCH_PER_SOURCE, ns.seed)
        bvecs = load_harrier_cached_vectors([t[k] for t in triplets for k in ("anchor", "positive", "negative")], STEP2_HARRIER_CACHE_DIR, prompt)
        if bvecs is None:
            raise SystemExit("FOF-Bench vectors are not cached: run eval_step2_hybrid.py --run-fof-bench-ood first.")
        bench = (triplets, bvecs)

    diag = retrieval = None
    if prompt is None:
        row_index = load_embedding_row_index(data_dir / "embeddings_ids.csv")
        ids, _texts = load_corpus_slice(data_dir / "claims.csv", size=ns.corpus_size, seed=ns.seed, exclude_texts=set(collect_unique_texts(groups)), allowed_ids=row_index)
        diag = l2_normalize(load_stored_rows(data_dir / "embeddings.npy", row_index, ids))
        sources = list(dict.fromkeys(g.source_text for g in val_table.groups))
        queries = retrieval_queries(val_table.groups, {t: i for i, t in enumerate(sources)})
        retrieval = (
            np.stack([vec_map[q[1]] for q in queries]),
            np.concatenate([np.stack([vec_map[t] for t in sources]), diag]),
            np.array([q[2] for q in queries], dtype=np.int64),
            [q[0] for q in queries],
        )
    else:
        # No prompted corpus vectors are stored, so the collapse diagnostics use the pilot texts instead.
        diag = np.stack(list(vec_map.values()))

    out_dir = safe_output_path(ns.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    baseline_rows = None
    for lam in sorted(ns.lambdas):
        row, slice_rows = pareto_row(lam, delta_w, val_table, vec_map, baseline_rows, diag_vectors=diag, bench=bench, collisions=(pairs, cvecs) if cvecs is not None else None, retrieval=retrieval)
        if lam == 0.0:
            baseline_rows = slice_rows
        rows.append(row)
        LOG.info("λ=%.1f: val objective %.4f", lam, row["val_objective"])
    if not math.isclose(min(ns.lambdas), 0.0):
        LOG.warning("λ=0 is not in the grid, so slices are not penalized against the frozen baseline.")
    lam_star = select_lambda(rows)
    for r in rows:
        r["selected"] = r["lambda"] == lam_star
    write_csv(out_dir / "wise_ft_pareto.csv", rows)
    LOG.info("λ* = %g (chosen on val only)", lam_star)
    if ns.evaluate_test:
        test_table, _ = restrict(table, table.split == "test")
        write_csv(out_dir / "wise_ft_test.csv", evaluate_test_once(out_dir, lam_star, delta_w, test_table, vec_map, force=ns.force))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
