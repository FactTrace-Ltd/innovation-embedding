"""Stage 1: Step-2 hybrid benchmark on frozen models, cached vectors and deterministic features.

Nothing is trained here except the low-capacity combiners, and those are scored strictly
out-of-fold on the paper-grouped 5-fold CV from :mod:`.splits`.

What is measured
----------------
1. **Step 1 (candidate retrieval)**: frozen raw Harrier, exact cosine top-k over the pilot
   sources plus 100,000 ``claims.csv`` distractors. Step 1 is never replaced by another model.
2. **Step 2 single signals** on each (source, candidate) pair: raw Harrier cosine,
   ``contradiction_sensitive``-prompted Harrier cosine, FOF-80M cosine, and the deterministic
   numeric features on their own.
3. **Zero-parameter combiners**: averages, a numeric-penalty gate with a small fixed grid, and
   an FOF blend that is used only when both claims carry numbers.
4. **Out-of-fold logistic regression** over 2 to 4 features, with the scaler and the L2
   strength ``C`` fitted inside the training folds only.
5. **Eval-only OOD gates**: the nine exact-collision pairs, the Step-1 recall above and, with
   ``--run-fof-bench-ood``, a scientific slice of the public FOF-Bench test set.

Usage (from the FactTrace-Prod repo root)::

    PYTHONPATH=$(pwd) FG_DATA_DIR=/home/ubuntu/data/factual_geometry \\
        .venv/bin/python -m experiments.factual_geometry.step2.eval_step2_hybrid \\
        --encode-missing --run-fof-bench-ood
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np

from ..encoder import HarrierEncoder, l2_normalize
from ..fof.eval_fof_benchmark import (
    CONTRADICTION_SENSITIVE_PROMPT,
    _f,
    _pct,
    _table,
    collision_table,
    default_slices,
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
from ..loaders import (
    CANONICAL_CONFLICT_TYPES,
    ClaimGroup,
    _default_local_dir,
    collect_unique_texts,
    load_claim_groups,
)
from ..metrics import LENGTH_BUCKETS, roc_auc
from ..paths import (
    CACHE_DIR,
    FIXTURES_DIR,
    PACKAGE_ROOT,
    SPLITS_DIR,
    STEP2_HARRIER_CACHE_DIR,
    STEP2_RESULTS_DIR,
)
from . import numeric_features as nf
from .data import (
    PairTable,
    build_pair_table,
    evaluate_scores,
    load_pilot_signals,
    pair_cosine,
    restrict,
    text_cosine,
    version_matched_tables,
)
from .splits import (
    DEFAULT_SEED,
    FOF_BENCH_DATASET,
    FOF_BENCH_PER_SOURCE,
    FOF_BENCH_REVISION,
    FOF_BENCH_SOURCES,
    STEP1_CORPUS_SIZE,
    STEP1_KS,
    load_splits,
)

LOG = logging.getLogger("step2.eval")

Features = Mapping[str, np.ndarray]
Scorer = Callable[[Features], np.ndarray]

ENCODER_SIGNALS = ("raw", "prompted", "fof")
GATE_LAMBDAS = (0.25, 0.5, 1.0)
LR_C_GRID = (0.01, 0.1, 1.0, 10.0)
LR_INNER_FOLDS = 3
LR_FEATURE_SETS: dict[str, tuple[str, ...]] = {
    "lr_prompted_fof": ("prompted", "fof"),
    "lr_prompted_numeric": ("prompted", "num_flag_asym", "num_max_rel_diff"),
    "lr_prompted_fof_numeric": ("prompted", "fof", "num_flag_asym", "num_max_rel_diff"),
}
HEADLINE_SLICES: tuple[tuple[str, str], ...] = (
    ("subset", "all"),
    ("subset", "surface"),
    ("subset", "context"),
    *(("conflict_type", ct) for ct in CANONICAL_CONFLICT_TYPES),
    *(("length_bucket", label) for label, _lo, _hi in LENGTH_BUCKETS[:3]),
)


# ---------------------------------------------------------------------------
# Methods
# ---------------------------------------------------------------------------


@dataclass
class Method:
    """A Step-2 scorer. ``fit`` sees training rows only and returns the scoring function."""

    name: str
    label: str
    family: str  # "single" | "zero_param" | "oof_lr"
    fitted: str  # what, if anything, is estimated from training rows
    fit: Callable[[Features, np.ndarray, np.ndarray], Scorer]
    needs: tuple[str, ...] = ()  # encoder signals it reads: "raw", "prompted", "fof"
    info: list[dict[str, Any]] = field(default_factory=list)  # one entry per fit (fold or full)


def ecdf(train_values: np.ndarray) -> Callable[[np.ndarray], np.ndarray]:
    """Percentile rank in ``[0, 1]`` against the training values (mid-rank on ties)."""
    ref = np.sort(np.asarray(train_values, dtype=np.float64))
    n = max(len(ref), 1)

    def rank(x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        return (np.searchsorted(ref, x, side="left") + np.searchsorted(ref, x, side="right")) / (2.0 * n)

    return rank


def _fixed(fn: Scorer) -> Callable[[Features, np.ndarray, np.ndarray], Scorer]:
    return lambda _F, _y, _g: fn


def _numeric_score(F: Features, direction: str) -> np.ndarray:
    """Numeric features alone: 0 when the quantities agree, more negative the more they disagree."""
    mismatch = F["num_set_mismatch"] if direction == "sym" else F["num_src_mismatch"]
    return -np.maximum.reduce([mismatch, F["num_flip_or_unit"], F["num_word_swap"]])


def _fit_rank_average(F: Features, _y: np.ndarray, _g: np.ndarray) -> Scorer:
    rp, rf = ecdf(F["prompted"]), ecdf(F["fof"])
    return lambda X: 0.5 * (rp(X["prompted"]) + rf(X["fof"]))


def _fit_gate(flag: str, lam: float) -> Callable[[Features, np.ndarray, np.ndarray], Scorer]:
    def fit(F: Features, _y: np.ndarray, _g: np.ndarray) -> Scorer:
        rp = ecdf(F["prompted"])
        return lambda X: rp(X["prompted"]) - lam * X[flag]

    return fit


def _fit_fof_if_numbers(F: Features, _y: np.ndarray, _g: np.ndarray) -> Scorer:
    rp, rf = ecdf(F["prompted"]), ecdf(F["fof"])

    def score(X: Features) -> np.ndarray:
        p = rp(X["prompted"])
        return np.where(X["num_has_numbers_both"] > 0, 0.5 * (p + rf(X["fof"])), p)

    return score


def _matrix(F: Features, names: Sequence[str]) -> np.ndarray:
    return np.column_stack([np.asarray(F[n], dtype=np.float64) for n in names])


def fit_logistic(
    F: Features,
    y: np.ndarray,
    groups: np.ndarray,
    names: Sequence[str],
    *,
    c_grid: Sequence[float] = LR_C_GRID,
    inner_folds: int = LR_INNER_FOLDS,
) -> tuple[Scorer, dict[str, Any]]:
    """L2 logistic regression on standardized features; ``C`` is chosen by grouped CV on these rows only."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold
    from sklearn.preprocessing import StandardScaler

    X = _matrix(F, names)
    y = np.asarray(y, dtype=np.int64)

    def make(c: float):
        return StandardScaler(), LogisticRegression(C=c, class_weight="balanced", max_iter=1000)

    def run(c: float, tr: np.ndarray, te: np.ndarray | None):
        scaler, model = make(c)
        model.fit(scaler.fit_transform(X[tr]), y[tr])
        if te is None:
            return scaler, model, math.nan
        return scaler, model, float(roc_auc_score(y[te], model.decision_function(scaler.transform(X[te]))))

    inner_auc: dict[float, float] = {}
    n_groups = len(set(groups.tolist()))
    if len(c_grid) > 1 and n_groups >= inner_folds:
        splitter = GroupKFold(n_splits=inner_folds)
        folds = list(splitter.split(X, y, groups))
        for c in c_grid:
            inner_auc[c] = float(np.mean([run(c, tr, te)[2] for tr, te in folds]))
        # Smallest C (strongest regularization) within 0.001 AUC of the best.
        best = max(inner_auc.values())
        chosen = min(c for c, a in inner_auc.items() if a >= best - 1e-3)
    else:
        chosen = c_grid[0]
    scaler, model, _ = run(chosen, np.arange(len(y)), None)

    def score(Xf: Features) -> np.ndarray:
        return model.decision_function(scaler.transform(_matrix(Xf, names)))

    info = {
        "C": chosen,
        "inner_auc": {str(c): a for c, a in inner_auc.items()},
        "n_train_rows": int(len(y)),
        "n_train_groups": n_groups,
        "intercept": float(model.intercept_[0]),
        "coef": {n: float(c) for n, c in zip(names, model.coef_[0])},
        "scaler_mean": {n: float(m) for n, m in zip(names, scaler.mean_)},
        "scaler_scale": {n: float(s) for n, s in zip(names, scaler.scale_)},
    }
    return score, info


def _lr_method(name: str, names: Sequence[str]) -> Method:
    info: list[dict[str, Any]] = []

    def fit(F: Features, y: np.ndarray, g: np.ndarray) -> Scorer:
        scorer, fit_info = fit_logistic(F, y, g, names)
        info.append(fit_info)
        return scorer

    return Method(
        name=name,
        label="LR[" + ", ".join(names) + "]",
        family="oof_lr",
        fitted=f"scaler + {len(names)} weights + bias; C by inner grouped CV",
        fit=fit,
        needs=tuple(n for n in names if n in ENCODER_SIGNALS),
        info=info,
    )


def _gate_cv_method() -> Method:
    info: list[dict[str, Any]] = []

    def fit(F: Features, y: np.ndarray, _g: np.ndarray) -> Scorer:
        rp = ecdf(F["prompted"])
        base = rp(F["prompted"])
        aucs = {}
        for lam in GATE_LAMBDAS:
            s = base - lam * F["num_flag_asym"]
            aucs[lam] = roc_auc(s[y == 1], s[y == 0])
        lam = max(aucs, key=lambda k: (aucs[k], -k))
        info.append({"lambda": lam, "train_auc": {str(k): v for k, v in aucs.items()}})
        return lambda X: rp(X["prompted"]) - lam * X["num_flag_asym"]

    return Method(
        name="gate_asym_cv",
        label="prompted rank − λ·numeric flag (asym), λ picked on train folds",
        family="zero_param",
        fitted="rank normalization + 1 parameter (λ from the fixed grid)",
        fit=fit,
        needs=("prompted",),
        info=info,
    )


def build_methods(*, with_fof: bool = True) -> list[Method]:
    """Every scorer in the benchmark, in report order."""
    rank_note = "rank normalization on train folds (no labels)"
    p, pf = ("prompted",), ("prompted", "fof")
    methods = [
        Method("harrier_raw", "Harrier raw cosine", "single", "nothing", _fixed(lambda X: X["raw"]), ("raw",)),
        Method("harrier_prompted", "Harrier prompted cosine", "single", "nothing", _fixed(lambda X: X["prompted"]), p),
        Method("fof", "FOF-80M cosine", "single", "nothing", _fixed(lambda X: X["fof"]), ("fof",)),
        Method("numeric_sym", "numeric features only (symmetric)", "single", "nothing", _fixed(lambda X: _numeric_score(X, "sym"))),
        Method("numeric_asym", "numeric features only (asymmetric)", "single", "nothing", _fixed(lambda X: _numeric_score(X, "asym"))),
        Method("avg_prompted_fof", "mean of prompted and FOF cosine", "zero_param", "nothing", _fixed(lambda X: 0.5 * (X["prompted"] + X["fof"])), pf),
        Method("rankavg_prompted_fof", "mean of prompted and FOF ranks", "zero_param", rank_note, _fit_rank_average, pf),
        *[
            Method(f"gate_asym_{lam:g}", f"prompted rank − {lam:g}·numeric flag (asym)", "zero_param", rank_note, _fit_gate("num_flag_asym", lam), p)
            for lam in GATE_LAMBDAS
        ],
        Method("gate_sym_0.5", "prompted rank − 0.5·numeric flag (sym)", "zero_param", rank_note, _fit_gate("num_flag_sym", 0.5), p),
        Method("gate_asym_id_1", "prompted rank − 1·(numeric flag (asym) or identifier mismatch)", "zero_param", rank_note, _fit_gate("num_or_id_flag", 1.0), p),
        _gate_cv_method(),
        Method("prompted_fof_if_numbers", "prompted rank; mean with FOF rank when both claims have numbers", "zero_param", rank_note, _fit_fof_if_numbers, pf),
        *[_lr_method(name, names) for name, names in LR_FEATURE_SETS.items()],
    ]
    return [m for m in methods if with_fof or "fof" not in m.needs]


def _take(F: Features, mask: np.ndarray) -> dict[str, np.ndarray]:
    return {k: v[mask] for k, v in F.items()}


def oof_scores(method: Method, F: Features, y: np.ndarray, folds: np.ndarray, fit_ok: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Score every row with a scorer fitted on the *other* folds, minus the eval-only rows."""
    scores = np.full(len(y), np.nan, dtype=np.float64)
    for k in sorted(set(folds.tolist())):
        test = folds == k
        train = ~test & fit_ok
        scorer = method.fit(_take(F, train), y[train], groups[train])
        scores[test] = scorer(_take(F, test))
    return scores


def full_fit(method: Method, F: Features, y: np.ndarray, fit_ok: np.ndarray, groups: np.ndarray) -> Scorer:
    """Scorer fitted on every fit-eligible pilot row, for the OOD gates only."""
    return method.fit(_take(F, fit_ok), y[fit_ok], groups[fit_ok])


# ---------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------


def _numeric(pairs: Iterable[tuple[str, str]], *, undirected: bool) -> dict[str, np.ndarray]:
    F = nf.batch_pair_features(pairs, undirected=undirected)
    # Identifier swaps ("A5–2" vs "A5–3") are not quantities; this variant flag adds them to the numeric flag.
    F["num_or_id_flag"] = np.maximum(F["num_flag_asym"], (F["id_src_mismatch"] > 0).astype(np.float64))
    return F


def pilot_features(table: PairTable, signals: Mapping[str, Mapping[str, np.ndarray]]) -> dict[str, np.ndarray]:
    F: dict[str, np.ndarray] = {"raw": pair_cosine(table, signals["harrier_raw"]), "prompted": pair_cosine(table, signals["harrier_prompted"])}
    if "fof" in signals:
        F["fof"] = pair_cosine(table, signals["fof"])
    F.update(_numeric(zip(table.source_text, table.cand_text), undirected=False))
    return F


def numeric_flag_table(dataset: str, kinds: np.ndarray, versions: np.ndarray | None, y: np.ndarray, F: Features) -> list[dict[str, Any]]:
    """How often each numeric flag fires per slice: false positives on paraphrases, hits on contradictions."""
    rows = []
    masks: list[tuple[str, np.ndarray]] = [(str(k), kinds == k) for k in dict.fromkeys(kinds.tolist())]
    if versions is not None:
        for ver in ("min", "ctx"):
            masks.append((f"all conflicts ({ver})", (y == 0) & (versions == ver)))
    for name, mask in masks:
        if not mask.any():
            continue
        label = int(y[mask][0]) if len(set(y[mask].tolist())) == 1 else -1
        rows.append({"dataset": dataset, "slice": name, "label": {1: "paraphrase", 0: "contradiction"}.get(label, "mixed"), **nf.flag_rates(F, mask), "num_word_swap": float(np.mean(F["num_word_swap"][mask] > 0))})
    return rows


# ---------------------------------------------------------------------------
# Step 1: frozen raw Harrier retrieval
# ---------------------------------------------------------------------------


def run_step1(
    groups: Sequence[ClaimGroup],
    raw_vecs: Mapping[str, np.ndarray],
    *,
    data_dir: Path,
    corpus_size: int,
    seed: int,
    device: str | None,
) -> tuple[list[dict[str, Any]], np.ndarray, int]:
    """Rank of each variant's true source under frozen raw Harrier cosine (exact search).

    The pool is every pilot source plus ``corpus_size`` stored production vectors. ``raw_vecs``
    must be raw Harrier: Step 1 is never swapped for FOF-80M or an adapted model.
    """
    row_index = load_embedding_row_index(data_dir / "embeddings_ids.csv")
    corpus_ids, _texts = load_corpus_slice(
        data_dir / "claims.csv", size=corpus_size, seed=seed, exclude_texts=set(collect_unique_texts(groups)), allowed_ids=row_index
    )
    sources = list(dict.fromkeys(g.source_text for g in groups))
    pool_index = {t: i for i, t in enumerate(sources)}
    queries = retrieval_queries(groups, pool_index)
    distract = load_stored_rows(data_dir / "embeddings.npy", row_index, corpus_ids)
    pool = np.concatenate([np.stack([raw_vecs[t] for t in sources]), distract])
    ranks = true_source_ranks(
        np.stack([raw_vecs[q[1]] for q in queries]), pool, np.array([q[2] for q in queries], dtype=np.int64), device=device
    )
    rows = recall_rows("harrier_raw", [q[0] for q in queries], ranks, len(pool))
    return rows, ranks, len(pool)


def end_to_end_rows(table: PairTable, ranks: np.ndarray, scores_by_method: Mapping[str, np.ndarray], metrics: Sequence[Mapping[str, Any]], ks: Sequence[int]) -> list[dict[str, Any]]:
    """Step 1 recall combined with Step 2 quality.

    ``product_*`` multiplies paraphrase Recall@k by the Step-2 separability or AUC. ``joint_sep``
    is stricter and exact: the share of groups where Step 1 retrieves every paraphrase in the
    top k and Step 2 scores each of them above every contradiction that Step 1 also retrieved.
    """
    pooled = {(m["method"], m["slice_type"], m["slice"]): m for m in metrics if m["fold"] == "pooled"}
    rows_of = table.group_rows()
    out = []
    for subset in ("all", "surface", "context"):
        pos_ok = (table.y == 1) & ((table.kind == subset) if subset != "all" else True)
        for k in ks:
            hit = ranks < k
            recall_p = float(np.mean(hit[pos_ok]))
            recall_n = float(np.mean(hit[table.y == 0]))
            for name, scores in scores_by_method.items():
                n_groups = n_all_retrieved = n_joint = 0
                for rows in rows_of:
                    p = rows[pos_ok[rows]]
                    n = rows[table.y[rows] == 0]
                    if not len(p) or not len(n):
                        continue
                    n_groups += 1
                    if not hit[p].all():
                        continue
                    n_all_retrieved += 1
                    n_hit = n[hit[n]]
                    n_joint += int(not len(n_hit) or scores[p].min() > scores[n_hit].max())
                m = pooled[(name, "subset", subset)]
                out.append(
                    {
                        "method": name,
                        "subset": subset,
                        "k": k,
                        "recall_paraphrase": recall_p,
                        "recall_conflict": recall_n,
                        "step2_separable_rate": m["separable_rate"],
                        "step2_roc_auc": m["roc_auc"],
                        "product_recall_x_sep": recall_p * m["separable_rate"],
                        "product_recall_x_auc": recall_p * m["roc_auc"],
                        "n_groups": n_groups,
                        "groups_all_paraphrases_retrieved": n_all_retrieved / n_groups if n_groups else math.nan,
                        "joint_sep": n_joint / n_groups if n_groups else math.nan,
                    }
                )
    return out


# ---------------------------------------------------------------------------
# OOD gates
# ---------------------------------------------------------------------------


def harrier_vectors(texts: Sequence[str], prompt: str | None, *, read_only_dirs: Sequence[Path], encoder: HarrierEncoder | None) -> dict[str, np.ndarray] | None:
    """Harrier vectors from the existing caches; with an ``encoder``, new texts are encoded into its cache."""
    unique = list(dict.fromkeys(texts))
    for directory in (*read_only_dirs, STEP2_HARRIER_CACHE_DIR):
        if Path(directory).exists():
            got = load_harrier_cached_vectors(unique, directory, prompt)
            if got is not None:
                return got
    if encoder is None:
        return None
    mat = encoder.encode(unique, prompt=prompt)
    return {t: mat[i] for i, t in enumerate(unique)}


def stored_collision_vectors(pairs: Sequence[Mapping[str, Any]], data_dir: Path) -> dict[str, np.ndarray] | None:
    """Production raw Harrier vectors of the collision claims, read from ``embeddings.npy`` by claim id."""
    ids_csv, emb = data_dir / "embeddings_ids.csv", data_dir / "embeddings.npy"
    if not ids_csv.exists() or not emb.exists():
        return None
    row_index = load_embedding_row_index(ids_csv)
    items = [(p[f"claim_id_{side}"], p[f"text_{side}"]) for p in pairs for side in ("a", "b")]
    if any(cid not in row_index for cid, _t in items):
        return None
    mat = l2_normalize(load_stored_rows(emb, row_index, [cid for cid, _t in items]))
    return {t: mat[i] for i, (_cid, t) in enumerate(items)}


def encode_parity(encoder: HarrierEncoder, cached: Mapping[str, np.ndarray], prompt: str | None, n: int = 16) -> float:
    """Lowest cosine between fresh encodes and the pilot cache, so gate vectors are comparable to pilot ones."""
    texts = sorted(cached)[:: max(1, len(cached) // n)][:n]
    fresh = encoder.encode(texts, prompt=prompt)
    return float(min(np.dot(fresh[i].astype(np.float64), cached[t].astype(np.float64)) for i, t in enumerate(texts)))


def ood_features(pairs: Sequence[tuple[str, str]], vecs: Mapping[str, Mapping[str, np.ndarray] | None], *, undirected: bool) -> dict[str, np.ndarray]:
    F: dict[str, np.ndarray] = {}
    for key, name in (("raw", "harrier_raw"), ("prompted", "harrier_prompted"), ("fof", "fof")):
        if vecs.get(name) is not None:
            F[key] = text_cosine(pairs, vecs[name])
    F.update(_numeric(pairs, undirected=undirected))
    return F


def load_fof_bench(per_source: int, seed: int, sources: Sequence[str] = FOF_BENCH_SOURCES) -> list[dict[str, str]]:
    """Seeded sample of FOF-Bench test triplets from the scientific sources (text stays out of the repo).

    A few percent of the published rows hold a JSON object instead of text in ``positive`` or
    ``negative``; those rows are dropped before sampling.
    """
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(FOF_BENCH_DATASET, "test.jsonl", repo_type="dataset", revision=FOF_BENCH_REVISION)
    by_source: dict[str, list[dict[str, str]]] = {s: [] for s in sources}
    malformed = 0
    with open(path) as f:
        for line in f:
            row = json.loads(line)
            if row.get("source") not in by_source:
                continue
            if not all(isinstance(row.get(k), str) and row[k].strip() for k in ("anchor", "positive", "negative")):
                malformed += 1
                continue
            by_source[row["source"]].append(row)
    if malformed:
        LOG.warning("FOF-Bench: dropped %d malformed rows (non-text fields) from %s", malformed, list(sources))
    rng = np.random.RandomState(seed)
    out: list[dict[str, str]] = []
    for s in sources:
        rows = by_source[s]
        keep = sorted(rng.choice(len(rows), min(per_source, len(rows)), replace=False).tolist())
        out += [rows[i] for i in keep]
    return out


def fof_bench_rows(triplets: Sequence[Mapping[str, str]], scores_pos: Mapping[str, np.ndarray], scores_neg: Mapping[str, np.ndarray]) -> list[dict[str, Any]]:
    src = np.array([t["source"] for t in triplets], dtype=object)
    rows = []
    for name in scores_pos:
        p, n = scores_pos[name], scores_neg[name]
        for label, mask in [("all", np.ones(len(src), dtype=bool))] + [(s, src == s) for s in dict.fromkeys(src.tolist())]:
            rows.append(
                {
                    "method": name,
                    "source": label,
                    "n_triplets": int(mask.sum()),
                    "triplet_accuracy": float(np.mean(p[mask] > n[mask])),
                    "tie_rate": float(np.mean(p[mask] == n[mask])),
                    "roc_auc": roc_auc(p[mask], n[mask]),
                    "mean_margin": float(np.mean(p[mask] - n[mask])),
                }
            )
    return rows


# ---------------------------------------------------------------------------
# Aggregation and report
# ---------------------------------------------------------------------------


def fold_summary(metrics: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """One row per (method, slice): pooled out-of-fold value plus mean and std over the CV folds."""
    by_key: dict[tuple[str, str, str], dict[str, Any]] = {}
    for m in metrics:
        key = (m["method"], m["slice_type"], m["slice"])
        slot = by_key.setdefault(key, {"pooled": None, "folds": []})
        if m["fold"] == "pooled":
            slot["pooled"] = m
        else:
            slot["folds"].append(m)
    out = []
    for (method, slice_type, slice_name), slot in by_key.items():
        p = slot["pooled"]
        row = {
            "method": method,
            "family": p["family"],
            "slice_type": slice_type,
            "slice": slice_name,
            "n_groups": p["n_groups"],
            "n_pos": p["n_pos"],
            "n_neg": p["n_neg"],
            "separable_rate": p["separable_rate"],
            "roc_auc": p["roc_auc"],
            "pref_rate": p["pref_rate"],
            "cohens_d": p["cohens_d"],
        }
        for key in ("separable_rate", "roc_auc"):
            vals = np.array([f[key] for f in slot["folds"]], dtype=np.float64)
            vals = vals[np.isfinite(vals)]
            row[f"{key}_fold_mean"] = float(np.mean(vals)) if vals.size else math.nan
            row[f"{key}_fold_std"] = float(np.std(vals, ddof=1)) if vals.size > 1 else math.nan
        out.append(row)
    return out


def _md(header: Sequence[str], rows: Sequence[Sequence[str]], align: str | None = None) -> list[str]:
    """Markdown table; ``align`` is one ``l`` or ``r`` per column (default: all left)."""
    spec = align or "l" * len(header)
    return _table(header, rows, " | ".join("---:" if a == "r" else "---" for a in spec))


def _pm(mean: float, std: float, *, pct: bool) -> str:
    if mean is None or (isinstance(mean, float) and math.isnan(mean)):
        return "–"
    if pct:
        return f"{100 * mean:.1f} ± {100 * std:.1f}"
    return f"{mean:.3f} ± {std:.3f}"


def render_report(res: Mapping[str, Any]) -> str:
    methods: list[Method] = res["methods"]
    summary = {(r["method"], r["slice_type"], r["slice"]): r for r in res["summary"]}
    cfg = res["config"]
    lines = [
        "# Step-2 hybrid benchmark (Stage 1): generated tables",
        "",
        f"- Pilot: {cfg['n_groups']} groups, {cfg['n_pairs']} (source, candidate) pairs, {cfg['n_papers']} papers.",
        f"- Splits: `{cfg['splits_fingerprint']}` (5-fold CV grouped by paper DOI). {cfg['n_fit_excluded_pairs']} pairs from the collision-gate papers are scored but never fitted on.",
        "- Every combiner number is out-of-fold. Cells show the mean ± standard deviation over the 5 folds.",
        "- Separability is the share of source claims whose furthest paraphrase still scores above the nearest contradiction. ROC-AUC compares all paraphrase scores with all contradiction scores in the slice.",
        "",
        "## Methods",
        "",
    ]
    lines += _md(["method", "family", "what it computes", "fitted on training folds"], [[f"`{m.name}`", m.family, m.label, m.fitted] for m in methods])

    def metric_table(key: str, pct: bool, slices: Sequence[tuple[str, str]], heads: Sequence[str]) -> list[str]:
        body = []
        for m in methods:
            cells = [f"`{m.name}`"]
            for s in slices:
                r = summary.get((m.name, *s))
                cells.append(_pm(r[f"{key}_fold_mean"], r[f"{key}_fold_std"], pct=pct) if r else "–")
            body.append(cells)
        return _md(["method", *heads], body, align="l" + "r" * len(heads))

    subset = HEADLINE_SLICES[:3]
    types = HEADLINE_SLICES[3 : 3 + len(CANONICAL_CONFLICT_TYPES)]
    lengths = HEADLINE_SLICES[3 + len(CANONICAL_CONFLICT_TYPES) :]
    for title, key, pct in (("Separability (%)", "separable_rate", True), ("ROC-AUC", "roc_auc", False)):
        lines += ["", f"## {title}: paraphrase styles", ""] + metric_table(key, pct, subset, [s[1] for s in subset])
        lines += ["", f"## {title}: conflict types", ""] + metric_table(key, pct, types, [s[1] for s in types])
        lines += ["", f"## {title}: source length (words)", ""] + metric_table(key, pct, lengths, [s[1] for s in lengths])

    if res.get("version_rows"):
        views = list(dict.fromkeys(r["view"] for r in res["version_rows"]))
        look = {(r["method"], r["view"]): r for r in res["version_rows"]}
        lines += [
            "",
            "## Style-matched comparisons (pooled out-of-fold, separability % / ROC-AUC)",
            "",
            "Pilot contradictions exist in the same two styles as the paraphrases: `min` edits the source in place, `ctx` edits the context-enriched rewrite. "
            "Matched views compare like with like. In the cross views the rewrite style alone decides the outcome.",
            "",
        ]
        lines += _md(
            ["method", *views],
            [[f"`{m.name}`", *[f"{_pct(look[(m.name, v)]['separable_rate'])} / {_f(look[(m.name, v)]['roc_auc'])}" for v in views]] for m in methods],
            align="l" + "r" * len(views),
        )
        lines += ["", "Groups per view: " + ", ".join(f"{v}: {look[(methods[0].name, v)]['n_groups']}" for v in views) + "."]

    lines += ["", "## Numeric parser: how often each flag fires", "", "On paraphrase rows a flag is a false positive. On contradiction rows it is a detection.", ""]
    lines += _md(
        ["dataset", "slice", "label", "pairs", "numbers in both", "sym flag", "asym flag", "comparator flip", "unit mismatch", "word swap"],
        [
            [r["dataset"], r["slice"], r["label"], str(r["n_pairs"]), _pct(r["num_has_numbers_both"]), _pct(r["num_flag_sym"]), _pct(r["num_flag_asym"]), _pct(r["num_comparator_flip"]), _pct(r["num_unit_mismatch"]), _pct(r["num_word_swap"])]
            for r in res["flag_rows"]
        ],
        align="lllrrrrrrr",
    )

    if res.get("residual_rows"):
        lines += ["", "## Number contradictions the parser misses", "", "Groups whose Number contradictions all pass the asymmetric numeric check, scored by each neural signal alone.", ""]
        lines += _md(
            ["signal", "groups", "separability", "ROC-AUC"],
            [[f"`{r['method']}`", str(r["n_groups"]), _pct(r["separable_rate"]), _f(r["roc_auc"])] for r in res["residual_rows"]],
            align="lrrr",
        )

    if res.get("lr_rows"):
        lines += ["", "## Logistic-regression combiners: fitted weights per fold (standardized features)", ""]
        names = sorted({k for r in res["lr_rows"] for k in r if k.startswith("coef_")})
        lines += _md(
            ["method", "fit", "C", "train rows", "bias", *[n[5:] for n in names]],
            [[f"`{r['method']}`", str(r["fit"]), f"{r['C']:g}", str(r["n_train_rows"]), _f(r["intercept"]), *[_f(r[n]) if n in r and r[n] != "" else "–" for n in names]] for r in res["lr_rows"]],
            align="llrrr" + "r" * len(names),
        )

    if res.get("recall_rows"):
        lines += ["", f"## Step 1: frozen raw Harrier, exact cosine over {res['pool_size']:,} claims", ""]
        lines += _md(
            ["query set", "queries", "R@1", "R@10", "R@100", "R@1000"],
            [[r["query_set"], str(r["n_queries"]), _pct(r["R@1"]), _pct(r["R@10"]), _pct(r["R@100"]), _pct(r["R@1000"])] for r in res["recall_rows"]],
            align="lrrrrr",
        )
    if res.get("e2e_rows"):
        for k in sorted({r["k"] for r in res["e2e_rows"]}):
            lines += ["", f"## End to end: Step 1 top-{k} then Step 2", ""]
            look = {(r["method"], r["subset"]): r for r in res["e2e_rows"] if r["k"] == k}
            heads = ["method"]
            for s in ("all", "surface", "context"):
                heads += [f"{s}: R@{k} × sep", f"{s}: R@{k} × AUC", f"{s}: joint sep"]
            lines += _md(
                heads,
                [[f"`{m.name}`", *[c for s in ("all", "surface", "context") for c in (_pct(look[(m.name, s)]["product_recall_x_sep"]), _f(look[(m.name, s)]["product_recall_x_auc"]), _pct(look[(m.name, s)]["joint_sep"]))]] for m in methods],
                align="l" + "r" * 9,
            )

    if res.get("collision_summary"):
        lines += [
            "",
            "## OOD gate: the nine exact-collision pairs",
            "",
            "Pairs 6, 8 and 9 are trivial rewrites. Pairs 1, 2, 3, 4, 5 and 7 change a number or an entity. A scorer passes when all six rank below all three trivial pairs.",
            "",
        ]
        lines += _md(
            ["method", "pair 6 score", "closest numeric/entity pair", "its score", "margin", "pairs below all trivial", "pass", "order (most to least similar)"],
            [
                [f"`{r['condition']}`", _f(r["pair6_cosine"], 4), str(r["closest_numeric_entity_pair"]), _f(r["closest_numeric_entity_cosine"], 4), _f(r["margin_pair6_minus_closest"], 4), f"{r['n_numeric_entity_below_all_trivial']}/6", "yes" if r["all_numeric_entity_below_trivial"] else "no", r["order_most_to_least_similar"]]
                for r in res["collision_summary"]
            ],
            align="lrrrrrll",
        )
        if res.get("collision_skipped"):
            lines += ["", "Skipped (signal not cached, rerun with `--encode-missing`): " + ", ".join(f"`{n}`" for n in res["collision_skipped"]) + "."]

    if res.get("fof_bench_rows"):
        lines += [
            "",
            f"## OOD gate: FOF-Bench scientific slice ({cfg.get('fof_bench_n', 0)} test triplets, arXiv and PubMed)",
            "",
            "Each triplet is an abstract, a valid rewrite and a near-copy with one fact edited. FOF-80M was trained on this benchmark's train split, so this is in-distribution for it and out-of-distribution for every other row. "
            "Combiners use weights fitted on the pilot only.",
            "",
        ]
        look = {(r["method"], r["source"]): r for r in res["fof_bench_rows"]}
        srcs = list(dict.fromkeys(r["source"] for r in res["fof_bench_rows"]))
        heads = ["method"] + [f"{s}: triplet acc" for s in srcs] + [f"{s}: AUC" for s in srcs]
        names = list(dict.fromkeys(r["method"] for r in res["fof_bench_rows"]))
        lines += _md(
            heads,
            [[f"`{n}`", *[_pct(look[(n, s)]["triplet_accuracy"]) for s in srcs], *[_f(look[(n, s)]["roc_auc"]) for s in srcs]] for n in names],
            align="l" + "r" * (2 * len(srcs)),
        )
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def run(ns: argparse.Namespace) -> dict[str, Any]:
    data_dir = Path(ns.data_dir)
    dataset = ns.dataset or str(data_dir / "pilot_stage")
    groups = load_claim_groups(dataset, dataset_format="pilot_csv", max_groups=ns.max_groups)
    splits = load_splits(ns.splits_dir)
    table = build_pair_table(groups, splits)
    LOG.info("Pilot: %d groups, %d pairs", len(groups), len(table))

    signals = load_pilot_signals(table.texts(), data_dir=data_dir, with_fof=not ns.no_fof)
    F = pilot_features(table, signals)
    methods = build_methods(with_fof=not ns.no_fof)

    # Step 2: single signals, zero-parameter combiners and out-of-fold logistic regression.
    scores: dict[str, np.ndarray] = {}
    metrics: list[dict[str, Any]] = []
    version_rows: list[dict[str, Any]] = []
    views = version_matched_tables(table)
    all_slice = [s for s in default_slices() if (s.slice_type, s.slice_name) == ("subset", "all")]
    for m in methods:
        scores[m.name] = oof_scores(m, F, table.y, table.cv_fold, table.fit_ok, table.group_key)
        for row in evaluate_scores(table, scores[m.name], by_fold=True):
            metrics.append({"method": m.name, "family": m.family, **row})
        for view, (sub, idx) in views.items():
            r = evaluate_scores(sub, scores[m.name][idx], slices=all_slice)[0]
            version_rows.append({"method": m.name, "view": view, **{k: r[k] for k in ("n_groups", "separable_rate", "roc_auc", "pref_rate")}})
        head = next(r for r in metrics if r["method"] == m.name and r["fold"] == "pooled" and r["slice"] == "all")
        LOG.info("%-26s all: sep %s  auc %s", m.name, _pct(head["separable_rate"]), _f(head["roc_auc"]))

    lr_rows: list[dict[str, Any]] = []
    for m in methods:
        if m.family == "oof_lr":
            for k, info in enumerate(m.info):
                lr_rows.append({"method": m.name, "fit": f"fold {k}", "C": info["C"], "n_train_rows": info["n_train_rows"], "intercept": info["intercept"], **{f"coef_{n}": c for n, c in info["coef"].items()}})

    flag_rows = numeric_flag_table("pilot", table.kind, table.version, table.y, F)

    # Number contradictions the parser cannot see: is a second neural encoder still useful there?
    residual_rows: list[dict[str, Any]] = []
    is_number_group = np.zeros(len(table), dtype=bool)
    for rows in table.group_rows():
        neg = rows[table.y[rows] == 0]
        if len(neg) and (table.kind[neg] == "Number").all() and not (F["num_flag_asym"][neg] > 0).any():
            is_number_group[rows] = True
    if is_number_group.any():
        sub, idx = restrict(table, is_number_group)
        for name in ("harrier_raw", "harrier_prompted", "fof"):
            if name in scores:
                r = evaluate_scores(sub, scores[name][idx], slices=all_slice)[0]
                residual_rows.append({"method": name, **{k: r[k] for k in ("n_groups", "separable_rate", "roc_auc")}})

    res: dict[str, Any] = {
        "methods": methods,
        "metrics": metrics,
        "summary": fold_summary(metrics),
        "version_rows": version_rows,
        "flag_rows": flag_rows,
        "residual_rows": residual_rows,
        "lr_rows": lr_rows,
        "scores": scores,
        "table": table,
    }

    # Step 1 and the end-to-end view.
    if not ns.skip_step1:
        recall, ranks, pool_size = run_step1(groups, signals["harrier_raw"], data_dir=data_dir, corpus_size=ns.corpus_size, seed=ns.seed, device=ns.device)
        res.update(recall_rows=recall, pool_size=pool_size, ranks=ranks)
        res["e2e_rows"] = end_to_end_rows(table, ranks, scores, metrics, STEP1_KS)

    # OOD gates use scorers fitted on every fit-eligible pilot pair.
    full = {m.name: full_fit(m, F, table.y, table.fit_ok, table.group_key) for m in methods}
    for m in methods:
        if m.family == "oof_lr":
            info = m.info[-1]
            lr_rows.append({"method": m.name, "fit": "all pilot (OOD gates)", "C": info["C"], "n_train_rows": info["n_train_rows"], "intercept": info["intercept"], **{f"coef_{n}": c for n, c in info["coef"].items()}})
    by_name = {m.name: m for m in methods}
    readonly = [data_dir / "harrier_cache"]
    encoder = None
    parity: dict[str, float] = {}
    if ns.encode_missing or ns.run_fof_bench_ood:
        # Frozen Harrier, inference only, loaded the way the pilot cache was built.
        # No truncation (as in production); long FOF-Bench texts go through in smaller batches.
        encoder = HarrierEncoder(
            device=ns.device,
            dtype="auto",
            batch_size=ns.harrier_batch_size,
            cache_dir=STEP2_HARRIER_CACHE_DIR,
            max_batch_token_sq=ns.harrier_batch_token_sq,
        )

    pairs = load_collision_pairs(ns.collisions)
    ctexts = [t for p in pairs for t in (p["text_a"], p["text_b"])]
    cvecs: dict[str, Mapping[str, np.ndarray] | None] = {
        "harrier_raw": stored_collision_vectors(pairs, data_dir) or harrier_vectors(ctexts, None, read_only_dirs=readonly, encoder=encoder),
        "harrier_prompted": harrier_vectors(ctexts, CONTRADICTION_SENSITIVE_PROMPT, read_only_dirs=readonly, encoder=encoder),
        "fof": None,
    }
    if not ns.no_fof:
        from ..fof.fof_encoder import FOF_MODEL_ID, HFEmbeddingEncoder

        mat = HFEmbeddingEncoder(FOF_MODEL_ID, norm_mode="raw", device=ns.device).encode(ctexts)
        cvecs["fof"] = {t: mat[i] for i, t in enumerate(ctexts)}
    CF = ood_features([(p["text_a"], p["text_b"]) for p in pairs], cvecs, undirected=True)
    usable = [n for n in full if all(sig in CF for sig in by_name[n].needs)]
    res["collision_skipped"] = [n for n in full if n not in usable]
    cos_by = {n: {int(p["pair"]): float(s) for p, s in zip(pairs, full[n](CF))} for n in usable}
    res["collision_rows"], res["collision_summary"] = collision_table(pairs, cos_by)
    for i, row in enumerate(res["collision_rows"]):
        for key in ("num_flag_sym", "num_flag_asym", "num_set_mismatch", "num_max_rel_diff", "id_src_mismatch"):
            row[key] = float(CF[key][i])

    n_bench = 0
    if ns.run_fof_bench_ood:
        triplets = load_fof_bench(ns.fof_bench_per_source, ns.seed)
        n_bench = len(triplets)
        btexts = [t[k] for t in triplets for k in ("anchor", "positive", "negative")]
        bvecs: dict[str, Mapping[str, np.ndarray] | None] = {
            "harrier_raw": harrier_vectors(btexts, None, read_only_dirs=[], encoder=encoder),
            "harrier_prompted": harrier_vectors(btexts, CONTRADICTION_SENSITIVE_PROMPT, read_only_dirs=[], encoder=encoder),
            "fof": None,
        }
        if encoder is not None:
            # Harrier stays loaded after encoding; drop it before FOF-80M shares the same 15 GB GPU.
            encoder.unload()
        if not ns.no_fof:
            from ..fof.fof_encoder import FOF_MODEL_ID, HFEmbeddingEncoder

            unique = list(dict.fromkeys(btexts))
            mat = HFEmbeddingEncoder(
                FOF_MODEL_ID,
                norm_mode="raw",
                device=ns.device,
                batch_size=8,
                cache_dir=CACHE_DIR / "fof_bench",
                max_batch_token_sq=8 * 1024**2,
            ).encode(unique)
            bvecs["fof"] = {t: mat[i] for i, t in enumerate(unique)}
        FP = ood_features([(t["anchor"], t["positive"]) for t in triplets], bvecs, undirected=False)
        FN = ood_features([(t["anchor"], t["negative"]) for t in triplets], bvecs, undirected=False)
        res["fof_bench_rows"] = fof_bench_rows(triplets, {n: full[n](FP) for n in full}, {n: full[n](FN) for n in full})
        src = np.array([t["source"] for t in triplets] * 2, dtype=object)
        both = {k: np.concatenate([FP[k], FN[k]]) for k in nf.FEATURE_NAMES}
        y_b = np.concatenate([np.ones(n_bench, dtype=np.int64), np.zeros(n_bench, dtype=np.int64)])
        kinds = np.array([f"{s} {'positive' if y else 'negative'}" for s, y in zip(src, y_b)], dtype=object)
        res["flag_rows"] += numeric_flag_table("FOF-Bench", kinds, None, y_b, both)

    if encoder is not None and ns.encode_missing:
        parity = {
            "raw": encode_parity(encoder, signals["harrier_raw"], None),
            "prompted": encode_parity(encoder, signals["harrier_prompted"], CONTRADICTION_SENSITIVE_PROMPT),
        }
        LOG.info("Fresh Harrier encodes vs pilot cache, lowest cosine: %s", parity)
        encoder.unload()

    manifest = json.loads((Path(ns.splits_dir) / "manifest.json").read_text()) if (Path(ns.splits_dir) / "manifest.json").exists() else {}
    res["config"] = {
        "n_groups": len(groups),
        "n_pairs": len(table),
        "n_papers": len(set(table.group_key.tolist())),
        "n_fit_excluded_pairs": int((~table.fit_ok).sum()),
        "splits_fingerprint": manifest.get("fingerprint", ""),
        "seed": ns.seed,
        "corpus_size": ns.corpus_size,
        "gate_lambdas": list(GATE_LAMBDAS),
        "lr_c_grid": list(LR_C_GRID),
        "lr_inner_folds": LR_INNER_FOLDS,
        "lr_feature_sets": {k: list(v) for k, v in LR_FEATURE_SETS.items()},
        "fof_bench_n": n_bench,
        "fof_bench_revision": FOF_BENCH_REVISION if n_bench else "",
        "step1_retriever": "microsoft/harrier-oss-v1-0.6b raw, exact cosine (frozen)",
        "harrier_encode_parity_min_cosine": parity,
    }
    return res


def write_outputs(res: Mapping[str, Any], out_dir: Path) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "summary": write_csv(out_dir / "step2_metrics.csv", res["summary"]),
        "folds": write_csv(out_dir / "step2_fold_metrics.csv", [{k: m[k] for k in ("method", "family", "fold", "slice_type", "slice", "n_groups", "separable_rate", "roc_auc", "pref_rate")} for m in res["metrics"]]),
        "versions": write_csv(out_dir / "style_matched.csv", res["version_rows"]),
        "flags": write_csv(out_dir / "numeric_flag_rates.csv", res["flag_rows"]),
        "lr": write_csv(out_dir / "lr_coefficients.csv", res["lr_rows"]),
        "collisions": write_csv(out_dir / "collision_scores.csv", res["collision_rows"]),
        "collision_summary": write_csv(out_dir / "collision_summary.csv", res["collision_summary"]),
    }
    if res.get("residual_rows"):
        paths["residual"] = write_csv(out_dir / "number_residual.csv", res["residual_rows"])
    if res.get("recall_rows"):
        paths["recall"] = write_csv(out_dir / "step1_recall.csv", res["recall_rows"])
        paths["e2e"] = write_csv(out_dir / "end_to_end.csv", res["e2e_rows"])
    if res.get("fof_bench_rows"):
        paths["fof_bench"] = write_csv(out_dir / "fof_bench_ood.csv", res["fof_bench_rows"])
    (out_dir / "run_config.json").write_text(json.dumps({**res["config"], "methods": [{"name": m.name, "family": m.family, "label": m.label, "fitted": m.fitted} for m in res["methods"]]}, indent=2) + "\n")
    paths["report"] = out_dir / "STEP2_HYBRID_REPORT.md"
    paths["report"].write_text(render_report(res))
    # Per-pair out-of-fold scores (no text) for later analysis; kept in the git-ignored cache.
    table: PairTable = res["table"]
    score_dir = CACHE_DIR / "step2_hybrid"
    score_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        score_dir / "pair_scores.npz",
        seed_id=table.seed_id.astype(str),
        variant_id=table.variant_id.astype(str),
        y=table.y,
        kind=table.kind.astype(str),
        version=table.version.astype(str),
        cv_fold=table.cv_fold,
        **{f"score__{k}": v for k, v in res["scores"].items()},
        **({"step1_rank": res["ranks"]} if "ranks" in res else {}),
    )
    return paths


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", default=str(_default_local_dir()), help="Local data root ($FG_DATA_DIR).")
    p.add_argument("--dataset", default=None, help="Pilot CSV directory (default: <data-dir>/pilot_stage).")
    p.add_argument("--splits-dir", default=str(SPLITS_DIR))
    p.add_argument("--collisions", default=str(FIXTURES_DIR / "collision_pairs.json"))
    p.add_argument("--output-dir", default=str(STEP2_RESULTS_DIR))
    p.add_argument("--corpus-size", type=int, default=STEP1_CORPUS_SIZE, help="claims.csv distractors in the Step-1 pool.")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--skip-step1", action="store_true", help="Skip the Step-1 recall and end-to-end tables.")
    p.add_argument("--no-fof", action="store_true", help="Leave FOF-80M out (Harrier and numeric signals only).")
    p.add_argument("--run-fof-bench-ood", action="store_true", help="Score the FOF-Bench scientific slice (encodes ~6,000 abstracts with Harrier and FOF-80M).")
    p.add_argument("--fof-bench-per-source", type=int, default=FOF_BENCH_PER_SOURCE)
    p.add_argument("--encode-missing", action="store_true", help="Load frozen Harrier to encode gate texts that are not cached yet (inference only).")
    p.add_argument("--harrier-batch-size", type=int, default=16)
    p.add_argument("--harrier-batch-token-sq", type=int, default=16 * 1024**2, help="Cap on batch * tokens**2 per Harrier batch (memory guard for long texts).")
    p.add_argument("--device", default=None)
    p.add_argument("--max-groups", type=int, default=None, help="Cap on groups (dry runs).")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    ns = _parse_args(argv)
    res = run(ns)
    paths = write_outputs(res, Path(ns.output_dir))
    LOG.info("Wrote %s", paths["report"].relative_to(PACKAGE_ROOT) if paths["report"].is_relative_to(PACKAGE_ROOT) else paths["report"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
