"""FOF-80M vs F2LLM-v2-80M vs Harrier on the pilot Consensus/Conflict groups.

Conditions compared on the same claim groups (default: the 5,748 pilot groups, 22,532 texts):

- ``harrier_raw`` and ``harrier_contradiction_sensitive``: cached Harrier vectors written by Probes 1 and 4
  (``harrier_cache/``), so Harrier gets the same pairwise metrics as the 80M models. When a cache is missing,
  only the reference separability rates in :data:`HARRIER_REFERENCE` are reported.
- ``base_<norm>`` (``codefuse-ai/F2LLM-v2-80M``) and ``fof_<norm>`` (``MaxDevv/FOF-80M``) for each
  ``--norm-mode`` (``raw``, ``unicode_ws``, ``fof_paper_ascii``).

Per condition and slice (subset, conflict type, length bucket, symbol-heavy vs ASCII-only groups):
separability ``Pr(g > 0)`` with ``g = r* - r_in`` on cosine distance, triplet preference
``Pr(cos(A,P) > cos(A,N))``, group worst-case preference, Cohen's d and ROC-AUC of ``cos(A,P)`` vs ``cos(A,N)``,
cosine distribution stats, and per-triplet margin shifts ``Δm``. FOF compresses cosines into a high band, so
absolute cosines and ``g`` magnitudes are descriptive only.

Optional, off by default: ``--run-retrieval`` (cosine Recall@k over the pilot sources plus a ``claims.csv``
slice) and ``--fit-itq`` (fresh 320 -> 256 PCA-ITQ fits written only under ``results/``, followed by
Probe 1 and Probe 3 on the fitted codes). The production ``pca_itq_params.npz`` is never applied to 320-d vectors.

Usage (from the FactTrace-Prod repo root)::

    PYTHONPATH=$(pwd) FG_DATA_DIR=/home/ubuntu/data/factual_geometry \\
        .venv/bin/python -m experiments.factual_geometry.fof.eval_fof_benchmark --device cuda
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from ..paths import FIXTURES_DIR, PROJECT_ROOT, RESULTS_DIR

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ..encoder import HarrierEncoder, l2_normalize  # noqa: E402
from .fof_encoder import (  # noqa: E402
    BASE_MODEL_ID,
    DEFAULT_CACHE_DIR,
    FOF_MODEL_ID,
    MODEL_ALIASES,
    HFEmbeddingEncoder,
)
from ..loaders import (  # noqa: E402
    CANONICAL_CONFLICT_TYPES,
    ClaimGroup,
    _default_local_dir,
    collect_unique_texts,
    load_claim_groups,
)
from ..metrics import (  # noqa: E402
    LENGTH_BUCKETS,
    FactualGapResult,
    aggregate_gap_results,
    classify_failure_mode,
    cohens_d,
    compute_factual_gap,
    cosine_distance,
    cosine_distribution_stats,
    format_float,
    margin_shift,
    pairwise_preference_rate,
    roc_auc,
)
from ..text_norm import NORM_MODES, has_non_ascii, normalize_text  # noqa: E402

LOG = logging.getLogger("fof_eval")

OUTPUTS_DIR = RESULTS_DIR
DEFAULT_OUTPUT_DIR = RESULTS_DIR / "fof_eval"
DEFAULT_COLLISIONS = FIXTURES_DIR / "collision_pairs.json"
ITQ_PARAM_FILES = {
    FOF_MODEL_ID: RESULTS_DIR / "fof_pca_itq_params.npz",
    BASE_MODEL_ID: RESULTS_DIR / "base_f2llm_pca_itq_params.npz",
}

EXPECTED_PILOT_GROUPS = 5748
EXPECTED_PILOT_TEXTS = 22532

CONTRADICTION_SENSITIVE_PROMPT = (
    "Instruct: Encode the exact factual assertions of this scientific finding so that "
    "valid paraphrases stay close while claims with altered numbers, reversed direction, "
    "changed significance, narrowed scope, escalated causality, or changed certainty are "
    "separated.\nQuery: "
)

# Reference values from RESULTS_REPORT.md (Probe 1 / Probe 4, raw 1024-d stage), used only when the
# Harrier caches are missing.
HARRIER_REFERENCE: dict[str, dict[str, float]] = {
    "harrier_raw": {"all": 0.303, "surface": 0.710, "context": 0.167},
    "harrier_contradiction_sensitive": {"all": 0.436, "surface": 0.867, "context": 0.291},
}
# Probe 1 on Harrier with the production fit, for the ITQ comparison.
HARRIER_ITQ_REFERENCE: dict[str, float] = {
    "stage1_raw": 0.303,
    "stage2_cont_256d": 0.323,
    "stage3_bin_256bit": 0.299,
}
PRODUCTION_ANN_RECALL = {"R@10": 0.917, "R@100": 0.989, "R@1000": 0.999}

# Decision gate thresholds, printed in the report.
GATE_SLICES: tuple[tuple[str, str], ...] = (("subset", "surface"), ("conflict_type", "Number"), ("conflict_type", "Direction"))
GATE_RECALL_TOLERANCE = 0.01
TRIVIAL_PAIRS = (6, 8, 9)
NUMERIC_ENTITY_PAIRS = (1, 2, 3, 4, 5, 7)
CLOSEST_TO_PAIR6 = (5, 3, 7, 4)

PROBE1_STAGE_LABELS = {
    "stage1_harrier_1024d": "stage1_raw_320d",
    "stage2_pca_itq_256d_cont": "stage2_cont_256d",
    "stage3_pca_itq_256bit_bin": "stage3_bin_256bit",
}


# ---------------------------------------------------------------------------
# Conditions and per-group geometry
# ---------------------------------------------------------------------------


@dataclass
class Condition:
    name: str
    label: str
    family: str  # "harrier" | "base" | "fof"
    norm_mode: str
    vec_map: dict[str, np.ndarray] | None
    encoder: HFEmbeddingEncoder | None = None
    notes: str = ""

    @property
    def available(self) -> bool:
        return self.vec_map is not None


@dataclass
class GroupGeometry:
    seed_id: str
    length_bucket: str
    symbol_heavy: bool
    pos: list[tuple[str, str, float]]  # (variant_id, subtype, cos to source)
    neg: list[tuple[str, str, float]]  # (variant_id, conflict_type, cos to source)
    gap_all: FactualGapResult
    gap_surface: FactualGapResult
    gap_context: FactualGapResult
    gap_by_type: dict[str, FactualGapResult]
    failure_mode: str


@dataclass(frozen=True)
class Triplet:
    triplet_id: str
    seed_id: str
    p_id: str
    p_subtype: str
    n_id: str
    n_type: str


@dataclass
class SliceSpec:
    slice_type: str
    slice_name: str
    group_ok: Callable[[GroupGeometry], bool]
    p_ok: Callable[[tuple[str, str, float]], bool]
    n_ok: Callable[[tuple[str, str, float]], bool]
    gap: Callable[[GroupGeometry], FactualGapResult | None]


def group_symbol_heavy(group: ClaimGroup) -> bool:
    texts = [group.source_text] + [v.text for v in group.consensus] + [v.text for v in group.conflicts]
    return any(has_non_ascii(t) for t in texts)


def build_triplets(groups: Sequence[ClaimGroup]) -> list[Triplet]:
    """Every (source, consensus variant, conflict variant) combination within each group."""
    out: list[Triplet] = []
    for g in groups:
        for p in g.consensus:
            for n in g.conflicts:
                out.append(
                    Triplet(
                        triplet_id=f"{g.seed_id}|{p.variant_id}|{n.variant_id}",
                        seed_id=g.seed_id,
                        p_id=p.variant_id,
                        p_subtype=p.consensus_subtype or "surface",
                        n_id=n.variant_id,
                        n_type=n.conflict_type or "Unknown",
                    )
                )
    return out


def build_group_geometry(
    g: ClaimGroup,
    cons_d: np.ndarray,
    conf_d: np.ndarray,
    *,
    cons_sim: Sequence[float] | None = None,
    conf_sim: Sequence[float] | None = None,
) -> GroupGeometry:
    """Gaps and per-variant similarities of one group from its distances to the source.

    ``cons_d`` / ``conf_d`` align with ``g.consensus`` / ``g.conflicts``. Any score where larger
    means "more equivalent" works: pass ``1 - score`` as the distance and the score itself as
    ``cons_sim`` / ``conf_sim`` (default ``1 - distance``).
    """
    cons_s = [1.0 - float(d) for d in cons_d] if cons_sim is None else [float(s) for s in cons_sim]
    conf_s = [1.0 - float(d) for d in conf_d] if conf_sim is None else [float(s) for s in conf_sim]
    subtypes = [v.consensus_subtype for v in g.consensus]
    d_surf = cons_d[[s == "surface" for s in subtypes]] if len(cons_d) else cons_d
    d_ctx = cons_d[[s == "context" for s in subtypes]] if len(cons_d) else cons_d
    gap_all = compute_factual_gap(cons_d, conf_d)
    gap_surf = compute_factual_gap(d_surf, conf_d)
    gap_ctx = compute_factual_gap(d_ctx, conf_d)
    by_type: dict[str, FactualGapResult] = {}
    types = [v.conflict_type or "Unknown" for v in g.conflicts]
    for ct in sorted(set(types)):
        by_type[ct] = compute_factual_gap(cons_d, conf_d[[x == ct for x in types]])
    return GroupGeometry(
        seed_id=g.seed_id,
        length_bucket=g.length_bucket,
        symbol_heavy=group_symbol_heavy(g),
        pos=[(v.variant_id, v.consensus_subtype or "surface", s) for v, s in zip(g.consensus, cons_s)],
        neg=[(v.variant_id, v.conflict_type or "Unknown", s) for v, s in zip(g.conflicts, conf_s)],
        gap_all=gap_all,
        gap_surface=gap_surf,
        gap_context=gap_ctx,
        gap_by_type=by_type,
        failure_mode=classify_failure_mode(gap_all, gap_surf, gap_ctx),
    )


def compute_group_geometry(groups: Sequence[ClaimGroup], vec_map: Mapping[str, np.ndarray]) -> dict[str, GroupGeometry]:
    """Cosine geometry of each group around its source claim (the Probe 1 stage-1 computation)."""
    out: dict[str, GroupGeometry] = {}
    for g in groups:
        t = vec_map[g.source_text]
        cons_d = (
            np.asarray(cosine_distance(np.stack([vec_map[v.text] for v in g.consensus]), t))
            if g.consensus
            else np.empty(0)
        )
        conf_d = (
            np.asarray(cosine_distance(np.stack([vec_map[v.text] for v in g.conflicts]), t))
            if g.conflicts
            else np.empty(0)
        )
        out[g.seed_id] = build_group_geometry(g, cons_d, conf_d)
    return out


def default_slices() -> list[SliceSpec]:
    yes = lambda _x: True  # noqa: E731
    slices = [
        SliceSpec("subset", "all", yes, yes, yes, lambda g: g.gap_all),
        SliceSpec("subset", "surface", lambda g: any(p[1] == "surface" for p in g.pos), lambda p: p[1] == "surface", yes, lambda g: g.gap_surface),
        SliceSpec("subset", "context", lambda g: any(p[1] == "context" for p in g.pos), lambda p: p[1] == "context", yes, lambda g: g.gap_context),
    ]
    for ct in CANONICAL_CONFLICT_TYPES:
        slices.append(
            SliceSpec(
                "conflict_type",
                ct,
                lambda g, ct=ct: ct in g.gap_by_type,
                yes,
                lambda n, ct=ct: n[1] == ct,
                lambda g, ct=ct: g.gap_by_type.get(ct),
            )
        )
    for label, _lo, _hi in LENGTH_BUCKETS:
        slices.append(SliceSpec("length_bucket", label, lambda g, b=label: g.length_bucket == b, yes, yes, lambda g: g.gap_all))
    slices.append(SliceSpec("symbol", "symbol_heavy", lambda g: g.symbol_heavy, yes, yes, lambda g: g.gap_all))
    slices.append(SliceSpec("symbol", "ascii_only", lambda g: not g.symbol_heavy, yes, yes, lambda g: g.gap_all))
    slices.append(
        SliceSpec(
            "symbol",
            "symbol_heavy_Number",
            lambda g: g.symbol_heavy and "Number" in g.gap_by_type,
            yes,
            lambda n: n[1] == "Number",
            lambda g: g.gap_by_type.get("Number"),
        )
    )
    return slices


def slice_metrics(geo: Mapping[str, GroupGeometry], spec: SliceSpec) -> dict[str, Any]:
    gaps: list[FactualGapResult] = []
    pos: list[float] = []
    neg: list[float] = []
    cos_ap: list[float] = []
    cos_an: list[float] = []
    worst_ok = 0
    worst_n = 0
    for g in geo.values():
        if not spec.group_ok(g):
            continue
        gp = spec.gap(g)
        if gp is not None and gp.n_in > 0 and gp.n_out > 0:
            gaps.append(gp)
        ps = [p[2] for p in g.pos if spec.p_ok(p)]
        ns = [n[2] for n in g.neg if spec.n_ok(n)]
        pos.extend(ps)
        neg.extend(ns)
        for a in ps:
            for b in ns:
                cos_ap.append(a)
                cos_an.append(b)
        if ps and ns:
            worst_n += 1
            worst_ok += int(min(ps) > max(ns))
    agg = aggregate_gap_results(gaps)
    pstats = cosine_distribution_stats(pos)
    nstats = cosine_distribution_stats(neg)
    return {
        "slice_type": spec.slice_type,
        "slice": spec.slice_name,
        "n_groups": agg["n_claims"],
        "separable_rate": agg["separable_rate"],
        "group_worst_case_pref": worst_ok / worst_n if worst_n else math.nan,
        "mean_r_in": agg["mean_r_in"],
        "mean_r_star": agg["mean_r_star"],
        "mean_gap": agg["mean_gap"],
        "median_gap": agg["median_gap"],
        "n_triplets": len(cos_ap),
        "pref_rate": pairwise_preference_rate(cos_ap, cos_an),
        "n_pos": len(pos),
        "n_neg": len(neg),
        "cohens_d": cohens_d(pos, neg),
        "roc_auc": roc_auc(pos, neg),
        **{f"cos_pos_{k}": v for k, v in pstats.items() if k != "n"},
        **{f"cos_neg_{k}": v for k, v in nstats.items() if k != "n"},
    }


def triplet_margins(triplets: Sequence[Triplet], geo: Mapping[str, GroupGeometry]) -> np.ndarray:
    cos_lookup: dict[tuple[str, str], float] = {}
    for g in geo.values():
        for vid, _s, c in g.pos:
            cos_lookup[(g.seed_id, vid)] = c
        for vid, _t, c in g.neg:
            cos_lookup[(g.seed_id, vid)] = c
    return np.array(
        [cos_lookup[(t.seed_id, t.p_id)] - cos_lookup[(t.seed_id, t.n_id)] for t in triplets],
        dtype=np.float64,
    )


# ---------------------------------------------------------------------------
# Harrier conditions from cache
# ---------------------------------------------------------------------------


def load_harrier_cached_vectors(
    texts: Sequence[str],
    cache_dir: str | Path,
    prompt: str | None,
) -> dict[str, np.ndarray] | None:
    """Look up cached Harrier vectors for ``texts`` without loading the model; ``None`` if any is missing."""
    enc = HarrierEncoder(cache_dir=cache_dir)
    path = enc._cache_path(prompt)
    if path is None or not path.exists():
        LOG.warning("Harrier cache %s not found (prompt=%r).", path, (prompt or "")[:40])
        return None
    with np.load(path, allow_pickle=False) as arc:
        table = {str(k): i for i, k in enumerate(arc["keys"])}
        vectors = arc["vectors"]
        out: dict[str, np.ndarray] = {}
        missing = 0
        for t in dict.fromkeys(texts):
            i = table.get(enc._cache_key(t, prompt))
            if i is None:
                missing += 1
                continue
            out[t] = np.asarray(vectors[i], dtype=np.float32)
    if missing:
        LOG.warning("Harrier cache %s is missing %d of %d texts.", path.name, missing, len(out) + missing)
        return None
    return out


# ---------------------------------------------------------------------------
# Collision pairs
# ---------------------------------------------------------------------------


def load_collision_pairs(path: str | Path) -> list[dict[str, Any]]:
    return json.loads(Path(path).read_text())["pairs"]


def collision_table(
    pairs: Sequence[Mapping[str, Any]],
    cosines_by_condition: Mapping[str, Mapping[int, float]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Per-pair cosine/rank rows and a per-condition summary of trivial vs numeric/entity ordering."""
    rows: list[dict[str, Any]] = []
    summary: list[dict[str, Any]] = []
    ranks: dict[str, dict[int, int]] = {}
    for cond, cos in cosines_by_condition.items():
        order = sorted(cos, key=lambda p: -cos[p])
        ranks[cond] = {p: i + 1 for i, p in enumerate(order)}
        trivial_min = min(cos[p] for p in TRIVIAL_PAIRS)
        num_ent_max = max(cos[p] for p in NUMERIC_ENTITY_PAIRS)
        closest = max(CLOSEST_TO_PAIR6, key=lambda p: cos[p])
        summary.append(
            {
                "condition": cond,
                "pair6_cosine": cos[6],
                "closest_numeric_entity_pair": closest,
                "closest_numeric_entity_cosine": cos[closest],
                "margin_pair6_minus_closest": cos[6] - cos[closest],
                "all_numeric_entity_below_trivial": bool(num_ent_max < trivial_min),
                "n_numeric_entity_below_all_trivial": int(sum(cos[p] < trivial_min for p in NUMERIC_ENTITY_PAIRS)),
                "pair4_rank": ranks[cond][4],
                "pair4_below_all_trivial": bool(cos[4] < trivial_min),
                "order_most_to_least_similar": " > ".join(str(p) for p in order),
            }
        )
    for pair in pairs:
        p = int(pair["pair"])
        row: dict[str, Any] = {"pair": p, "tag": pair["tag"], "change": pair["change"]}
        for cond, cos in cosines_by_condition.items():
            row[f"{cond}_cosine"] = cos[p]
            row[f"{cond}_rank"] = ranks[cond][p]
        rows.append(row)
    return rows, summary


# ---------------------------------------------------------------------------
# Retrieval (cosine Recall@k)
# ---------------------------------------------------------------------------


def load_corpus_slice(
    claims_csv: str | Path,
    *,
    size: int,
    seed: int,
    exclude_texts: set[str],
    allowed_ids: Mapping[str, int] | None = None,
) -> tuple[list[str], list[str]]:
    """Random ``size`` claims from ``claims.csv`` (claim_id, claim_text), skipping pilot texts and duplicates."""
    csv.field_size_limit(sys.maxsize)
    with open(claims_csv, newline="") as f:
        n_rows = sum(1 for _ in csv.DictReader(f))
    rng = np.random.RandomState(seed)
    want = min(n_rows, int(size * 1.1) + 1000)
    chosen = set(rng.choice(n_rows, want, replace=False).tolist())
    ids: list[str] = []
    texts: list[str] = []
    seen: set[str] = set()
    with open(claims_csv, newline="") as f:
        for i, row in enumerate(csv.DictReader(f)):
            if i not in chosen:
                continue
            text = (row.get("claim_text") or "").strip()
            cid = row.get("claim_id") or ""
            if not text or text in exclude_texts or text in seen:
                continue
            if allowed_ids is not None and cid not in allowed_ids:
                continue
            seen.add(text)
            ids.append(cid)
            texts.append(text)
    if len(ids) > size:
        keep = sorted(rng.choice(len(ids), size, replace=False).tolist())
        ids = [ids[i] for i in keep]
        texts = [texts[i] for i in keep]
    return ids, texts


def load_embedding_row_index(ids_csv: str | Path) -> dict[str, int]:
    with open(ids_csv, newline="") as f:
        return {r["claim_id"]: int(r["row"]) for r in csv.DictReader(f)}


def load_stored_rows(embeddings_npy: str | Path, row_index: Mapping[str, int], claim_ids: Sequence[str]) -> np.ndarray:
    """Stored production vectors for ``claim_ids``, read from the memory-mapped matrix in row order."""
    emb = np.load(embeddings_npy, mmap_mode="r")
    rows = np.array([row_index[cid] for cid in claim_ids], dtype=np.int64)
    order = np.argsort(rows)
    out = np.empty((len(rows), emb.shape[1]), dtype=np.float32)
    out[order] = np.asarray(emb[rows[order]], dtype=np.float32)
    return out


def true_source_ranks(
    queries: np.ndarray,
    pool: np.ndarray,
    true_idx: np.ndarray,
    *,
    chunk: int = 512,
    device: str | None = None,
) -> np.ndarray:
    """Rank (0-based) of each query's true pool item under cosine similarity; ties resolve in its favour."""
    q = l2_normalize(queries)
    p = l2_normalize(pool)
    idx = np.asarray(true_idx, dtype=np.int64)
    try:
        import torch

        dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        pt = torch.from_numpy(p).to(dev)
        out = []
        for s in range(0, len(q), chunk):
            qt = torch.from_numpy(q[s : s + chunk]).to(dev)
            scores = qt @ pt.T
            it = torch.from_numpy(idx[s : s + chunk]).to(dev)
            true = scores.gather(1, it[:, None])
            out.append((scores > true).sum(dim=1).cpu().numpy())
        return np.concatenate(out).astype(np.int64) if out else np.empty(0, dtype=np.int64)
    except ImportError:
        out = []
        for s in range(0, len(q), chunk):
            scores = q[s : s + chunk] @ p.T
            true = scores[np.arange(scores.shape[0]), idx[s : s + chunk]]
            out.append((scores > true[:, None]).sum(axis=1))
        return np.concatenate(out).astype(np.int64) if out else np.empty(0, dtype=np.int64)


def retrieval_queries(groups: Sequence[ClaimGroup], pool_index: Mapping[str, int]) -> list[tuple[str, str, int]]:
    """(query_set, text, true pool index) for every Consensus and Conflict variant."""
    out: list[tuple[str, str, int]] = []
    for g in groups:
        src = pool_index[g.source_text]
        for v in g.consensus:
            out.append((f"paraphrase_{v.consensus_subtype or 'surface'}", v.text, src))
        for v in g.conflicts:
            out.append((f"conflict_{v.conflict_type or 'Unknown'}", v.text, src))
    return out


def recall_rows(condition: str, sets: Sequence[str], ranks: np.ndarray, pool_size: int) -> list[dict[str, Any]]:
    sets_arr = np.asarray(sets)
    groups_of_sets = {
        "paraphrase_all": np.char.startswith(sets_arr, "paraphrase_"),
        "paraphrase_surface": sets_arr == "paraphrase_surface",
        "paraphrase_context": sets_arr == "paraphrase_context",
        "conflict_all": np.char.startswith(sets_arr, "conflict_"),
    }
    for ct in CANONICAL_CONFLICT_TYPES:
        groups_of_sets[f"conflict_{ct}"] = sets_arr == f"conflict_{ct}"
    rows = []
    for name, mask in groups_of_sets.items():
        r = ranks[mask]
        if r.size == 0:
            continue
        rows.append(
            {
                "condition": condition,
                "query_set": name,
                "n_queries": int(r.size),
                "pool_size": pool_size,
                **{f"R@{k}": float(np.mean(r < k)) for k in (1, 10, 100, 1000)},
            }
        )
    return rows


# ---------------------------------------------------------------------------
# Fresh 320 -> 256 PCA-ITQ
# ---------------------------------------------------------------------------


def assert_params_match(c: np.ndarray, W: np.ndarray, dim: int) -> None:
    """Refuse PCA-ITQ parameters fitted for a different embedding dimension."""
    if c.shape != (dim,) or W.ndim != 2 or W.shape[0] != dim:
        raise ValueError(f"PCA-ITQ params (c {c.shape}, W {W.shape}) do not match {dim}-d vectors")


def fit_itq(corpus: np.ndarray, *, bits: int = 256, iters: int = 50, sample: int = 50000, seed: int = 42):
    from ..transforms import StandardPCAITQTransform

    t = StandardPCAITQTransform(bits=bits, itq_iters=iters, itq_sample=sample, seed=seed).fit(corpus)
    c, W = t.to_pca_itq_params()
    assert_params_match(c, W, corpus.shape[1])
    on = t.transform_bits(corpus).mean(axis=0)
    stats = {
        "variance_top_bits": t.pca_.variance_explained_ratio(bits),
        "bit_balance_min": float(on.min()),
        "bit_balance_max": float(on.max()),
        "bit_balance_mean": float(on.mean()),
        "frac_bits_48_51": float(np.mean((on >= 0.48) & (on <= 0.51))),
    }
    return c, W, stats


def bit_balance(bits: np.ndarray) -> dict[str, float]:
    on = np.asarray(bits, dtype=np.float64).mean(axis=0)
    return {"min": float(on.min()), "max": float(on.max()), "mean": float(on.mean()), "frac_48_51": float(np.mean((on >= 0.48) & (on <= 0.51)))}


# ---------------------------------------------------------------------------
# Decision gate
# ---------------------------------------------------------------------------


def _metric(rows: Sequence[Mapping[str, Any]], cond: str, slice_type: str, slice_name: str, key: str) -> float:
    for r in rows:
        if r["condition"] == cond and r["slice_type"] == slice_type and r["slice"] == slice_name:
            return float(r[key])
    return math.nan


def decision_gate(
    metrics_rows: Sequence[Mapping[str, Any]],
    retrieval: Sequence[Mapping[str, Any]],
    *,
    candidate: str,
    prompted: str = "harrier_contradiction_sensitive",
    production: str = "harrier_raw",
) -> dict[str, Any]:
    """Map results for ``candidate`` to the three outcomes in the FOF evaluation brief."""
    checks = []
    beats = True
    for st, sn in GATE_SLICES:
        c_sep = _metric(metrics_rows, candidate, st, sn, "separable_rate")
        h_sep = _metric(metrics_rows, prompted, st, sn, "separable_rate")
        c_auc = _metric(metrics_rows, candidate, st, sn, "roc_auc")
        h_auc = _metric(metrics_rows, prompted, st, sn, "roc_auc")
        ok = c_sep > h_sep and (math.isnan(h_auc) or c_auc > h_auc)
        beats &= ok
        checks.append({"slice": sn, "candidate_sep": c_sep, "prompted_sep": h_sep, "candidate_auc": c_auc, "prompted_auc": h_auc, "beats": ok})
    ctx_c = _metric(metrics_rows, candidate, "subset", "context", "separable_rate")
    ctx_h = _metric(metrics_rows, production, "subset", "context", "separable_rate")
    hurts_ctx = ctx_c < ctx_h

    rec_c = next((r["R@1000"] for r in retrieval if r["condition"] == candidate and r["query_set"] == "paraphrase_all"), None)
    rec_h = next((r["R@1000"] for r in retrieval if r["condition"] == production and r["query_set"] == "paraphrase_all"), None)
    recall_ok = None if rec_c is None or rec_h is None else rec_c >= rec_h - GATE_RECALL_TOLERANCE

    if beats and not hurts_ctx and recall_ok is True:
        outcome = "1. Swap / full 1.23M pilot"
    elif beats and (hurts_ctx or recall_ok is False):
        outcome = "2. Hybrid / Step-2 factual re-ranker"
    elif beats:
        outcome = "1 or 2: undetermined until --run-retrieval measures Recall@1000"
    else:
        outcome = "3. Borrow the recipe, not the 80M weights"
    return {
        "candidate": candidate,
        "checks": checks,
        "context_sep_candidate": ctx_c,
        "context_sep_production": ctx_h,
        "hurts_context": hurts_ctx,
        "recall1000_candidate": rec_c,
        "recall1000_production": rec_h,
        "recall_ok": recall_ok,
        "outcome": outcome,
    }


# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return path
    keys: list[str] = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    return path


def _pct(x: Any) -> str:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return "-"
    return "-" if not math.isfinite(v) else f"{100 * v:.1f}%"


def _f(x: Any, d: int = 3) -> str:
    try:
        return format_float(float(x), d)
    except (TypeError, ValueError):
        return "-"


def _table(header: Sequence[str], rows: Sequence[Sequence[str]], align: str | None = None) -> list[str]:
    align = align or ("---" + " | ---:" * (len(header) - 1))
    return ["| " + " | ".join(header) + " |", "| " + align + " |"] + ["| " + " | ".join(r) + " |" for r in rows]


@dataclass
class EvalResult:
    args: dict[str, Any]
    conditions: list[dict[str, Any]]
    counts: dict[str, Any]
    metrics_rows: list[dict[str, Any]]
    margin_rows: list[dict[str, Any]]
    failure_rows: list[dict[str, Any]]
    norm_rows: list[dict[str, Any]]
    norm_text_rows: list[dict[str, Any]]
    collision_rows: list[dict[str, Any]]
    collision_summary: list[dict[str, Any]]
    retrieval_rows: list[dict[str, Any]] = field(default_factory=list)
    itq_rows: list[dict[str, Any]] = field(default_factory=list)
    itq_probe1_rows: list[dict[str, Any]] = field(default_factory=list)
    itq_probe3_energy: list[dict[str, Any]] = field(default_factory=list)
    itq_probe3_angles: list[dict[str, Any]] = field(default_factory=list)
    gates: list[dict[str, Any]] = field(default_factory=list)
    triplet_margin_rows: list[dict[str, Any]] = field(default_factory=list)


def render_report(res: EvalResult) -> str:
    primary = res.args["primary_norm"]
    names = [c["name"] for c in res.conditions if c["available"]]
    headline = [n for n in ("harrier_raw", "harrier_contradiction_sensitive", f"base_{primary}", f"fof_{primary}") if n in names]
    label = {c["name"]: c["label"] for c in res.conditions}
    rows = res.metrics_rows
    L: list[str] = ["# FOF-80M vs F2LLM-v2-80M vs Harrier: pilot factual-geometry comparison", ""]

    c = res.counts
    L += [
        f"**Data:** {c['n_groups']:,} pilot groups, {c['n_texts']:,} unique texts, {c['n_triplets']:,} (source, consensus, conflict) triplets; "
        f"surface groups {c['n_surface_groups']:,}, context groups {c['n_context_groups']:,}, symbol-heavy groups {c['n_symbol_groups']:,}.",
        f"**Models:** " + "; ".join(f"`{m['model_id']}` @ `{m['revision'][:12]}`" for m in c["models"]) + f" (dtype `{res.args['dtype']}`, last-token pooling, max 1,024 tokens, no instruction prefix).",
        f"**Headline normalization:** `{primary}` (same input text as the Harrier caches). Truncated inputs: "
        + ", ".join(f"{k} {v}" for k, v in c["truncated"].items())
        + ".",
        "**Metrics:** separability `Pr(r* > r_in)` per group on cosine distance; triplet preference `Pr(cos(A,P) > cos(A,N))`; "
        "ROC-AUC and Cohen's d of `cos(A,P)` vs `cos(A,N)`. Cosines and `g` are not comparable across models (FOF compresses cosines).",
        "",
        "## 1. Headline (subset)",
        "",
    ]
    hdr = ["Condition", "Subset", "Groups", "Sep", "Pref", "AUC", "d", "cos(A,P) p50", "cos(A,N) p50"]
    body = []
    for n in headline:
        for sub in ("all", "surface", "context"):
            r = next((x for x in rows if x["condition"] == n and x["slice_type"] == "subset" and x["slice"] == sub), None)
            if r is None:
                continue
            body.append([label[n], sub, f"{r['n_groups']:,}", _pct(r["separable_rate"]), _pct(r["pref_rate"]), _f(r["roc_auc"]), _f(r["cohens_d"], 2), _f(r["cos_pos_p50"]), _f(r["cos_neg_p50"])])
    L += _table(hdr, body, "--- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---:") + [""]

    L += ["## 2. Conflict types (separability / ROC-AUC)", ""]
    hdr = ["Conflict type"] + [label[n] for n in headline]
    body = []
    for ct in CANONICAL_CONFLICT_TYPES:
        line = [ct]
        for n in headline:
            line.append(f"{_pct(_metric(rows, n, 'conflict_type', ct, 'separable_rate'))} / {_f(_metric(rows, n, 'conflict_type', ct, 'roc_auc'))}")
        body.append(line)
    L += _table(hdr, body) + [""]

    L += ["## 3. Margin shift per triplet (`Δm = m(new) - m(base)`, `m = cos(A,P) - cos(A,N)`)", ""]
    hdr = ["New", "Base", "Slice", "Mean Δm", "Median Δm", "% Δm > 0"]
    primary_pair = (f"fof_{primary}", f"base_{primary}")
    body = [
        [label.get(r["new"], r["new"]), label.get(r["base"], r["base"]), r["slice"], _f(r["mean"], 4), _f(r["median"], 4), _pct(r["frac_positive"])]
        for r in res.margin_rows
        if (r["slice"] in ("all", "surface", "context", "Number", "Direction") and (r["new"], r["base"]) == primary_pair)
        or (r["slice"] == "all" and (r["new"], r["base"]) != primary_pair)
    ]
    L += _table(hdr, body, "--- | --- | --- | ---: | ---: | ---:")
    L += ["", "Comparisons against Harrier are scale-dependent (different cosine ranges); FOF vs F2LLM share an architecture.", ""]

    L += ["## 4. Claim length and failure modes", ""]
    hdr = ["Length bucket"] + [label[n] for n in headline]
    body = []
    for b, _lo, _hi in LENGTH_BUCKETS:
        line = [b]
        for n in headline:
            sep = _metric(rows, n, "length_bucket", b, "separable_rate")
            ng = _metric(rows, n, "length_bucket", b, "n_groups")
            line.append(f"{_pct(sep)} (n={int(ng) if math.isfinite(ng) else 0})")
        body.append(line)
    L += _table(hdr, body) + [""]
    hdr = ["Condition", "Separable", "Separation trap", "Cohesion failure (context)", "Both"]
    body = []
    for r in res.failure_rows:
        if r["condition"] in headline:
            body.append([label[r["condition"]], str(r.get("separable", 0)), str(r.get("separation_trap_failure", 0)), str(r.get("cohesion_context_failure", 0)), str(r.get("both_cohesion_and_separation", 0))])
    L += _table(hdr, body) + [""]

    L += ["## 5. Normalization (80M models)", ""]
    hdr = ["Norm mode", "Texts changed", "Non-ASCII texts left"]
    L += _table(hdr, [[r["norm_mode"], f"{r['n_changed']:,}", f"{r['n_non_ascii_after']:,}"] for r in res.norm_text_rows]) + [""]
    hdr = ["Condition", "All sep / AUC", "Number sep / AUC", "Symbol-heavy sep / AUC", "Symbol-heavy Number sep / AUC", "ASCII-only sep / AUC"]
    body = []
    for n in names:
        if not (n.startswith("base_") or n.startswith("fof_")):
            continue
        cells = [label[n]]
        for st, sn in (("subset", "all"), ("conflict_type", "Number"), ("symbol", "symbol_heavy"), ("symbol", "symbol_heavy_Number"), ("symbol", "ascii_only")):
            cells.append(f"{_pct(_metric(rows, n, st, sn, 'separable_rate'))} / {_f(_metric(rows, n, st, sn, 'roc_auc'))}")
        body.append(cells)
    L += _table(hdr, body) + [""]

    L += ["## 6. Nine exact-collision pairs", ""]
    conds = [s["condition"] for s in res.collision_summary if s["condition"] in ("harrier_raw", f"base_{primary}", f"fof_{primary}")]
    hdr = ["Pair", "Tag", "Change"] + [f"{label.get(x, x)} cos (rank)" for x in conds]
    body = []
    for r in res.collision_rows:
        body.append([str(r["pair"]), r["tag"], r["change"]] + [f"{_f(r[f'{x}_cosine'], 4)} ({r[f'{x}_rank']})" for x in conds])
    L += _table(hdr, body, "---: | --- | ---" + " | ---:" * len(conds)) + [""]
    hdr = ["Condition", "Pair 6 cos", "Closest of 5/3/7/4", "Margin 6 - closest", "All numeric/entity below trivial", "# numeric/entity below all trivial", "Pair 4 rank", "Pair 4 below trivial"]
    body = [
        [label.get(s["condition"], s["condition"]), _f(s["pair6_cosine"], 4), f"{s['closest_numeric_entity_pair']} ({_f(s['closest_numeric_entity_cosine'], 4)})", _f(s["margin_pair6_minus_closest"], 4), "yes" if s["all_numeric_entity_below_trivial"] else "no", f"{s['n_numeric_entity_below_all_trivial']}/6", str(s["pair4_rank"]), "yes" if s["pair4_below_all_trivial"] else "no"]
        for s in res.collision_summary
    ]
    L += _table(hdr, body) + ["", "Harrier values are the stored production vectors (`embeddings.npy`). Rank 1 = most similar of the 9. All conditions are in `collisions.csv`.", ""]

    L += ["## 7. Step-1 retrieval (cosine Recall@k)", ""]
    if res.retrieval_rows:
        pool = res.retrieval_rows[0]["pool_size"]
        L += [f"Pool: pilot sources + `claims.csv` distractors = {pool:,} claims. Queries: every Consensus (paraphrase) and Conflict variant; hit = its own source.", ""]
        hdr = ["Condition", "Query set", "N", "R@10", "R@100", "R@1000"]
        body = [
            [label.get(r["condition"], r["condition"]), r["query_set"], f"{r['n_queries']:,}", _pct(r["R@10"]), _pct(r["R@100"]), _pct(r["R@1000"])]
            for r in res.retrieval_rows
            if r["query_set"] in ("paraphrase_all", "paraphrase_surface", "paraphrase_context", "conflict_all", "conflict_Number")
        ]
        L += _table(hdr, body, "--- | --- | ---: | ---: | ---: | ---:")
        L += [
            "",
            f"Production PCA-ITQ recall {PRODUCTION_ANN_RECALL['R@10']}/{PRODUCTION_ANN_RECALL['R@100']}/{PRODUCTION_ANN_RECALL['R@1000']} measures Hamming search vs exact-cosine neighbours (ANN fidelity), not paraphrase recall; the Harrier row above is the like-for-like reference. "
            "Harrier distractors use the stored production vectors and pilot texts the locally re-encoded cache.",
            "",
        ]
    else:
        L += ["Not run (`--run-retrieval` off).", ""]

    L += ["## 8. Fresh 320 -> 256 PCA-ITQ fits", ""]
    if res.itq_rows:
        hdr = ["Model", "Fit rows", "Variance top 256", "Bit balance min-max", "Bits in 48-51%", "Params"]
        body = [[r["label"], f"{r['n_fit']:,}", _pct(r["variance_top_bits"]), f"{_pct(r['bit_balance_min'])}-{_pct(r['bit_balance_max'])}", _pct(r["frac_bits_48_51"]), f"`{r['params_path']}`"] for r in res.itq_rows]
        L += _table(hdr, body, "--- | ---: | ---: | ---: | ---: | ---") + [""]
        hdr = ["Model", "Stage", "All sep", "Surface sep", "Context sep", "Mean g (all)"]
        body = []
        for r in res.itq_probe1_rows:
            if r["subset"] == "all":
                sub = {x["subset"]: x for x in res.itq_probe1_rows if x["label"] == r["label"] and x["stage"] == r["stage"]}
                body.append([r["label"], r["stage"], _pct(r["separable_rate"]), _pct(sub.get("surface", {}).get("separable_rate")), _pct(sub.get("context", {}).get("separable_rate")), _f(r["mean_gap"], 4)])
        body.append(["Harrier (reference)", "stage1 / stage2 / stage3", " / ".join(_pct(v) for v in HARRIER_ITQ_REFERENCE.values()), "-", "-", "-"])
        L += _table(hdr, body, "--- | --- | ---: | ---: | ---: | ---:") + [""]
        hdr = ["Model", "Category", "Head PCs 1-256 %", "Tail PCs 257-320 %"]
        body = [[r["label"], r["category"], _f(r["mean_head_energy_pct"], 1), _f(r["mean_tail_energy_pct"], 1)] for r in res.itq_probe3_energy if r["category"] in ("Consensus (surface)", "Consensus (context)", "Conflict: Number")]
        L += _table(hdr, body, "--- | --- | ---: | ---:") + [""]
        for r in res.itq_probe3_angles:
            if r["conflict_type"] == "ALL":
                L.append(f"- {r['label']}: angle between `v_ctx` and `v_mut` mean {_f(r['mean_angle_deg'], 1)}°, median {_f(r['median_angle_deg'], 1)}° over {r['n_pairs']:,} pairs (Harrier: 49.1° / 37.5°).")
        L += ["", "The 320-d tail is PCs 257-320 (64 dims) vs 257-1024 for Harrier, so tail energy is not directly comparable. Fits use the `claims.csv` slice, not run 523e6c29.", ""]
    else:
        L += ["Not run (`--fit-itq` off).", ""]

    L += ["## Decision Gate Summary", ""]
    L += [
        f"Rules: the candidate *beats prompted Harrier* if its separability and ROC-AUC exceed `harrier_contradiction_sensitive` on "
        + ", ".join(sn for _st, sn in GATE_SLICES)
        + f"; it *hurts ctx* if its context separability is below production Harrier (raw); Recall@1000 is *kept* if paraphrase R@1000 is within {GATE_RECALL_TOLERANCE:.0%} of Harrier on the same pool.",
        "",
    ]
    for g in res.gates:
        checks = ", ".join(f"{x['slice']} {_pct(x['candidate_sep'])} vs {_pct(x['prompted_sep'])} ({'beats' if x['beats'] else 'no'})" for x in g["checks"])
        rec = "not run" if g["recall_ok"] is None else f"{_pct(g['recall1000_candidate'])} vs {_pct(g['recall1000_production'])}"
        L.append(
            f"- **{label.get(g['candidate'], g['candidate'])}: {g['outcome']}.** {checks}. Context sep {_pct(g['context_sep_candidate'])} vs Harrier raw {_pct(g['context_sep_production'])}. Paraphrase R@1000: {rec}."
        )
    L.append("")
    return "\n".join(L)


def write_outputs(res: EvalResult, out_dir: Path) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "pilot_metrics": write_csv(out_dir / "pilot_metrics.csv", res.metrics_rows),
        "margin_shift": write_csv(out_dir / "margin_shift.csv", res.margin_rows),
        "failure_modes": write_csv(out_dir / "failure_modes.csv", res.failure_rows),
        "normalization": write_csv(out_dir / "normalization.csv", res.norm_rows),
        "normalization_texts": write_csv(out_dir / "normalization_texts.csv", res.norm_text_rows),
        "collisions": write_csv(out_dir / "collisions.csv", res.collision_rows),
        "collisions_summary": write_csv(out_dir / "collisions_summary.csv", res.collision_summary),
        "triplet_margins": write_csv(out_dir / "triplet_margins.csv", res.triplet_margin_rows),
    }
    if res.retrieval_rows:
        paths["retrieval"] = write_csv(out_dir / "retrieval.csv", res.retrieval_rows)
    if res.itq_rows:
        paths["itq_fit"] = write_csv(out_dir / "itq_fit.csv", res.itq_rows)
        paths["itq_probe1"] = write_csv(out_dir / "itq_probe1.csv", res.itq_probe1_rows)
        paths["itq_probe3_energy"] = write_csv(out_dir / "itq_probe3_energy.csv", res.itq_probe3_energy)
        paths["itq_probe3_angles"] = write_csv(out_dir / "itq_probe3_angles.csv", res.itq_probe3_angles)
    gate_path = out_dir / "decision_gate.json"
    gate_path.write_text(json.dumps(res.gates, indent=2, default=str))
    paths["decision_gate"] = gate_path
    manifest = out_dir / "run_manifest.json"
    manifest.write_text(json.dumps({"args": res.args, "counts": res.counts, "conditions": res.conditions}, indent=2, default=str))
    paths["manifest"] = manifest
    report = out_dir / "FOF_COMPARISON_REPORT.md"
    report.write_text(render_report(res))
    paths["report"] = report
    return paths


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def evaluate(
    groups: Sequence[ClaimGroup],
    conditions: Sequence[Condition],
    *,
    collision_pairs: Sequence[Mapping[str, Any]] | None,
    args: Mapping[str, Any],
) -> EvalResult:
    primary = args["primary_norm"]
    slices = default_slices()
    triplets = build_triplets(groups)
    metrics_rows: list[dict[str, Any]] = []
    failure_rows: list[dict[str, Any]] = []
    margins: dict[str, np.ndarray] = {}
    geos: dict[str, dict[str, GroupGeometry]] = {}

    for cond in conditions:
        if cond.vec_map is None:
            for sub, val in HARRIER_REFERENCE.get(cond.name, {}).items():
                metrics_rows.append({"condition": cond.name, "model": cond.label, "norm_mode": cond.norm_mode, "slice_type": "subset", "slice": sub, "separable_rate": val, "source": "reference"})
            continue
        geo = compute_group_geometry(groups, cond.vec_map)
        geos[cond.name] = geo
        for spec in slices:
            metrics_rows.append({"condition": cond.name, "model": cond.label, "norm_mode": cond.norm_mode, **slice_metrics(geo, spec), "source": "computed"})
        fm = Counter(g.failure_mode for g in geo.values())
        failure_rows.append({"condition": cond.name, **{k: fm.get(k, 0) for k in ("separable", "separation_trap_failure", "cohesion_context_failure", "both_cohesion_and_separation", "insufficient_data")}})
        margins[cond.name] = triplet_margins(triplets, geo)

    # Margin shifts on aligned triplets.
    comparisons: list[tuple[str, str]] = [(f"fof_{m}", f"base_{m}") for m in args["norm_modes"]]
    comparisons += [(f"base_{primary}", "harrier_raw"), (f"fof_{primary}", "harrier_raw"), (f"fof_{primary}", "harrier_contradiction_sensitive")]
    subtypes = np.array([t.p_subtype for t in triplets])
    ntypes = np.array([t.n_type for t in triplets])
    margin_rows: list[dict[str, Any]] = []
    for new, base in comparisons:
        if new not in margins or base not in margins:
            continue
        masks = {"all": np.ones(len(triplets), dtype=bool), "surface": subtypes == "surface", "context": subtypes == "context"}
        masks.update({ct: ntypes == ct for ct in CANONICAL_CONFLICT_TYPES})
        for sname, mask in masks.items():
            margin_rows.append({"new": new, "base": base, "slice": sname, **margin_shift(margins[new][mask], margins[base][mask])})

    triplet_margin_rows: list[dict[str, Any]] = []
    keep = [n for n in ("harrier_raw", "harrier_contradiction_sensitive", f"base_{primary}", f"fof_{primary}") if n in margins]
    for i, t in enumerate(triplets):
        triplet_margin_rows.append({"triplet_id": t.triplet_id, "p_subtype": t.p_subtype, "n_type": t.n_type, **{f"m_{n}": float(margins[n][i]) for n in keep}})

    # Normalization: text changes and the subset of metrics rows that matter for it.
    texts = collect_unique_texts(groups)
    norm_text_rows = []
    for mode in NORM_MODES:
        normed = [normalize_text(t, mode) for t in texts]
        norm_text_rows.append({"norm_mode": mode, "n_texts": len(texts), "n_changed": sum(a != b for a, b in zip(texts, normed)), "n_non_ascii_after": sum(has_non_ascii(x) for x in normed)})
    norm_rows = [
        r
        for r in metrics_rows
        if r["condition"].startswith(("base_", "fof_"))
        and (r["slice_type"] == "symbol" or (r["slice_type"] == "subset" and r["slice"] == "all") or (r["slice_type"] == "conflict_type" and r["slice"] == "Number"))
    ]

    # Collision pairs.
    collision_rows: list[dict[str, Any]] = []
    collision_summary: list[dict[str, Any]] = []
    if collision_pairs:
        cos_by_cond: dict[str, dict[int, float]] = {"harrier_raw": {int(p["pair"]): float(p["harrier_cosine_stored"]) for p in collision_pairs}}
        for cond in conditions:
            if cond.encoder is None:
                continue
            A = cond.encoder.encode([p["text_a"] for p in collision_pairs])
            B = cond.encoder.encode([p["text_b"] for p in collision_pairs])
            cos_by_cond[cond.name] = {int(p["pair"]): float(np.dot(a, b)) for p, a, b in zip(collision_pairs, A, B)}
        collision_rows, collision_summary = collision_table(collision_pairs, cos_by_cond)

    counts = {
        "n_groups": len(groups),
        "n_texts": len(texts),
        "n_triplets": len(triplets),
        "n_surface_groups": sum(1 for g in groups if g.surface_consensus),
        "n_context_groups": sum(1 for g in groups if g.context_consensus),
        "n_symbol_groups": sum(1 for g in groups if group_symbol_heavy(g)),
        "models": [],
        "truncated": {},
    }
    seen_models = set()
    for cond in conditions:
        if cond.encoder is not None:
            counts["truncated"][cond.name] = cond.encoder.last_stats.get("n_truncated", 0) if cond.encoder.last_stats else 0
            if cond.encoder.model_id not in seen_models:
                seen_models.add(cond.encoder.model_id)
                counts["models"].append({"model_id": cond.encoder.model_id, "revision": cond.encoder.revision or ""})

    return EvalResult(
        args=dict(args),
        conditions=[{"name": c.name, "label": c.label, "family": c.family, "norm_mode": c.norm_mode, "available": c.available, "notes": c.notes} for c in conditions],
        counts=counts,
        metrics_rows=metrics_rows,
        margin_rows=margin_rows,
        failure_rows=failure_rows,
        norm_rows=norm_rows,
        norm_text_rows=norm_text_rows,
        collision_rows=collision_rows,
        collision_summary=collision_summary,
        triplet_margin_rows=triplet_margin_rows,
    )


def run_retrieval_and_itq(
    res: EvalResult,
    groups: Sequence[ClaimGroup],
    conditions: Sequence[Condition],
    *,
    args: Mapping[str, Any],
) -> None:
    """Optional ``--run-retrieval`` / ``--fit-itq`` stages on the primary-normalization conditions."""
    primary = args["primary_norm"]
    data_dir = Path(args["data_dir"])
    row_index = load_embedding_row_index(args["corpus_ids"] or data_dir / "embeddings_ids.csv")
    exclude = set(collect_unique_texts(groups))
    corpus_ids, corpus_texts = load_corpus_slice(
        args["corpus_claims"] or data_dir / "claims.csv",
        size=args["corpus_size"],
        seed=args["seed"],
        exclude_texts=exclude,
        allowed_ids=row_index,
    )
    LOG.info("Corpus slice: %d claims", len(corpus_texts))
    by_name = {c.name: c for c in conditions}
    model_conds = [by_name[n] for n in (f"base_{primary}", f"fof_{primary}") if n in by_name and by_name[n].encoder is not None]
    corpus_vecs: dict[str, np.ndarray] = {}
    for cond in model_conds:
        corpus_vecs[cond.name] = cond.encoder.encode(corpus_texts)

    if args["run_retrieval"]:
        sources = list(dict.fromkeys(g.source_text for g in groups))
        pool_index = {t: i for i, t in enumerate(sources)}
        queries = retrieval_queries(groups, pool_index)
        q_sets = [q[0] for q in queries]
        q_texts = [q[1] for q in queries]
        true_idx = np.array([q[2] for q in queries], dtype=np.int64)
        pool_size = len(sources) + len(corpus_texts)
        for cond in model_conds:
            vm = cond.vec_map
            pool = np.concatenate([np.stack([vm[t] for t in sources]), corpus_vecs[cond.name]])
            ranks = true_source_ranks(np.stack([vm[t] for t in q_texts]), pool, true_idx, device=args["device"])
            res.retrieval_rows += recall_rows(cond.name, q_sets, ranks, pool_size)
        h = by_name.get("harrier_raw")
        if h is not None and h.vec_map is not None:
            distract = load_stored_rows(args["corpus_embeddings"] or data_dir / "embeddings.npy", row_index, corpus_ids)
            pool = np.concatenate([np.stack([h.vec_map[t] for t in sources]), distract])
            ranks = true_source_ranks(np.stack([h.vec_map[t] for t in q_texts]), pool, true_idx, device=args["device"])
            res.retrieval_rows += recall_rows("harrier_raw", q_sets, ranks, pool_size)

    if args["fit_itq"]:
        from ..probes.probe_1_factual_gap import run_probe_1
        from ..probes.probe_3_subspace_diagnostics import run_probe_3
        from ..transforms import export_pca_itq_npz

        for cond in model_conds:
            X = corpus_vecs[cond.name]
            c, W, stats = fit_itq(X, iters=args["itq_iters"], sample=args["itq_sample"], seed=42)
            path = ITQ_PARAM_FILES[cond.encoder.model_id]
            fit_id = export_pca_itq_npz(path, c, W, expected_dim=X.shape[1], expected_bits=256)
            pilot_bits = ((np.stack(list(cond.vec_map.values())) - c) @ W) > 0
            res.itq_rows.append(
                {
                    "condition": cond.name,
                    "label": cond.label,
                    "n_fit": int(X.shape[0]),
                    "itq_sample": args["itq_sample"],
                    "itq_iters": args["itq_iters"],
                    **stats,
                    "pilot_bit_balance_min": bit_balance(pilot_bits)["min"],
                    "pilot_bit_balance_max": bit_balance(pilot_bits)["max"],
                    "fit_id": fit_id,
                    "params_path": str(path.relative_to(PROJECT_ROOT)) if path.is_relative_to(PROJECT_ROOT) else str(path),
                }
            )
            assert_params_match(c, W, next(iter(cond.vec_map.values())).shape[0])
            p1 = run_probe_1(groups, vectors_by_text=cond.vec_map, params=(c, W))
            for stage, subs in p1.stage_summary.items():
                for sub, agg in subs.items():
                    res.itq_probe1_rows.append({"condition": cond.name, "label": cond.label, "stage": PROBE1_STAGE_LABELS.get(stage, stage), "subset": sub, **agg})
            for stage, types in p1.conflict_summary.items():
                for ct, agg in types.items():
                    res.itq_probe1_rows.append({"condition": cond.name, "label": cond.label, "stage": PROBE1_STAGE_LABELS.get(stage, stage), "subset": f"conflict:{ct}", **agg})
            p3 = run_probe_3(groups, corpus_embeddings=X, vectors_by_text=cond.vec_map, params=(c, W), head_dims=256)
            res.itq_probe3_energy += [{"condition": cond.name, "label": cond.label, "corpus_head_variance_ratio": p3.corpus_head_variance_ratio, **r} for r in p3.energy_summary]
            res.itq_probe3_angles += [{"condition": cond.name, "label": cond.label, **r} for r in p3.angle_summary]


def build_conditions(groups: Sequence[ClaimGroup], args: Mapping[str, Any]) -> list[Condition]:
    texts = collect_unique_texts(groups)
    data_dir = Path(args["data_dir"])
    hcache = Path(args["harrier_cache_dir"] or data_dir / "harrier_cache")
    conds = [
        Condition("harrier_raw", "Harrier (raw)", "harrier", "raw", load_harrier_cached_vectors(texts, hcache, None)),
        Condition(
            "harrier_contradiction_sensitive",
            "Harrier (contradiction_sensitive)",
            "harrier",
            "raw",
            load_harrier_cached_vectors(texts, hcache, CONTRADICTION_SENSITIVE_PROMPT),
            notes="hand-written prompt, unvalidated on retrieval",
        ),
    ]
    for alias in args["models"]:
        model_id = MODEL_ALIASES.get(alias, alias)
        family = "fof" if model_id == FOF_MODEL_ID else "base"
        for mode in args["norm_modes"]:
            enc = HFEmbeddingEncoder(
                model_id,
                norm_mode=mode,
                dtype=args["dtype"],
                device=args["device"],
                batch_size=args["batch_size"],
                cache_dir=args["cache_dir"],
            )
            vecs = enc.encode(texts)
            label = f"{enc.label} ({mode})"
            conds.append(Condition(f"{family}_{mode}", label, family, mode, {t: vecs[i] for i, t in enumerate(texts)}, encoder=enc))
    return conds


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    data_dir = _default_local_dir()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", default=str(data_dir), help="Local data root ($FG_DATA_DIR).")
    p.add_argument("--dataset", default=None, help="Pilot CSV directory (default: <data-dir>/pilot_stage).")
    p.add_argument("--format", default="pilot_csv", choices=("auto", "curated", "pilot_csv", "jsonl", "class4"))
    p.add_argument("--max-groups", type=int, default=None, help="Cap on groups (dry runs).")
    p.add_argument("--expect-groups", type=int, default=EXPECTED_PILOT_GROUPS, help="Required group count without --max-groups (0 disables).")
    p.add_argument("--expect-texts", type=int, default=EXPECTED_PILOT_TEXTS, help="Required unique text count without --max-groups (0 disables).")
    p.add_argument("--models", nargs="+", default=["base", "fof"], help="Model aliases (base, fof) or HF ids.")
    p.add_argument("--norm-mode", dest="norm_modes", nargs="+", default=list(NORM_MODES), choices=NORM_MODES)
    p.add_argument("--primary-norm", default="raw", choices=NORM_MODES, help="Normalization used for headline tables, retrieval and ITQ.")
    p.add_argument("--dtype", default="float32", choices=("float32", "auto", "bfloat16", "float16"))
    p.add_argument("--device", default=None)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR))
    p.add_argument("--harrier-cache-dir", default=None, help="Harrier vector cache (default: <data-dir>/harrier_cache).")
    p.add_argument("--collisions", default=str(DEFAULT_COLLISIONS))
    p.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    p.add_argument("--run-retrieval", action="store_true", help="Cosine Recall@k over sources + a claims.csv slice.")
    p.add_argument("--fit-itq", action="store_true", help="Fit fresh 320 -> 256 PCA-ITQ on the claims.csv slice.")
    p.add_argument("--corpus-size", type=int, default=100_000)
    p.add_argument("--corpus-claims", default=None, help="claims.csv (default: <data-dir>/claims.csv).")
    p.add_argument("--corpus-embeddings", default=None, help="Harrier embeddings.npy (default: <data-dir>/embeddings.npy).")
    p.add_argument("--corpus-ids", default=None, help="embeddings_ids.csv (default: <data-dir>/embeddings_ids.csv).")
    p.add_argument("--itq-sample", type=int, default=50_000)
    p.add_argument("--itq-iters", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    ns = p.parse_args(argv)
    if ns.primary_norm not in ns.norm_modes:
        p.error(f"--primary-norm {ns.primary_norm} must be one of --norm-mode {ns.norm_modes}")
    return ns


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    ns = _parse_args(argv)
    args = vars(ns)
    dataset = ns.dataset or str(Path(ns.data_dir) / "pilot_stage")
    args["dataset"] = dataset
    groups = load_claim_groups(dataset, dataset_format=ns.format, max_groups=ns.max_groups)
    n_texts = len(collect_unique_texts(groups))
    LOG.info("Loaded %d groups, %d unique texts", len(groups), n_texts)
    if ns.max_groups is None:
        if ns.expect_groups and len(groups) != ns.expect_groups:
            raise SystemExit(f"Expected {ns.expect_groups} groups, got {len(groups)}")
        if ns.expect_texts and n_texts != ns.expect_texts:
            raise SystemExit(f"Expected {ns.expect_texts} unique texts, got {n_texts}")

    conditions = build_conditions(groups, args)
    pairs = load_collision_pairs(ns.collisions) if ns.collisions else None
    res = evaluate(groups, conditions, collision_pairs=pairs, args=args)
    if ns.run_retrieval or ns.fit_itq:
        run_retrieval_and_itq(res, groups, conditions, args=args)
    candidates = [c.name for c in conditions if c.family == "fof" and c.available]
    res.gates = [decision_gate(res.metrics_rows, res.retrieval_rows, candidate=n) for n in sorted(candidates, key=lambda n: n != f"fof_{ns.primary_norm}")]
    paths = write_outputs(res, Path(ns.output_dir))
    print(paths["report"].read_text())
    LOG.info("Saved outputs to %s", paths["report"].parent)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
