"""Pair table and scoring helpers shared by the Stage 1 benchmark and the Stage 2 trainers.

A *pair* is ``(source claim, candidate claim)`` with label 1 when the candidate is a valid
paraphrase (Consensus) and 0 when it contradicts the source (Conflict). A Step-2 scorer maps a
pair to one number where larger means "more likely the same fact". Every metric is computed
with the existing Probe 1 helpers by treating ``1 - score`` as the distance to the source.
"""

from __future__ import annotations

import dataclasses
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from ..fof.eval_fof_benchmark import (
    CONTRADICTION_SENSITIVE_PROMPT,
    GroupGeometry,
    SliceSpec,
    build_group_geometry,
    default_slices,
    load_harrier_cached_vectors,
    slice_metrics,
)
from ..loaders import CANONICAL_CONFLICT_TYPES, ClaimGroup, collect_unique_texts
from .splits import SplitRow

LOG = logging.getLogger("step2.data")

SUBTYPES = ("surface", "context")
# Slices the balanced Stage 2 objective averages over: both paraphrase styles and every conflict type.
BALANCED_SLICES: tuple[tuple[str, str], ...] = (
    ("subset", "surface"),
    ("subset", "context"),
    *(("conflict_type", ct) for ct in CANONICAL_CONFLICT_TYPES),
)


@dataclass
class PairTable:
    """Flat ``(source, candidate)`` rows; a group's Consensus rows come first, then its Conflict rows."""

    groups: list[ClaimGroup]
    group_idx: np.ndarray  # row -> index into ``groups``
    seed_id: np.ndarray
    variant_id: np.ndarray
    y: np.ndarray  # 1 = valid paraphrase, 0 = contradiction
    kind: np.ndarray  # "surface" | "context" | the conflict type
    version: np.ndarray  # pilot ``version`` column: "min" | "ctx" | ""
    group_key: np.ndarray  # paper DOI (the leak-free grouping key)
    cv_fold: np.ndarray
    split: np.ndarray
    fit_ok: np.ndarray  # False for rows that may never be fitted on (eval-only OOD gate papers)
    source_text: list[str]
    cand_text: list[str]

    def __len__(self) -> int:
        return int(self.y.size)

    def group_rows(self) -> list[np.ndarray]:
        """Row indices of each group, in ``groups`` order."""
        order = np.argsort(self.group_idx, kind="stable")
        bounds = np.searchsorted(self.group_idx[order], np.arange(len(self.groups) + 1))
        return [order[bounds[i] : bounds[i + 1]] for i in range(len(self.groups))]

    def texts(self) -> list[str]:
        return collect_unique_texts(self.groups)


def build_pair_table(groups: Sequence[ClaimGroup], splits: Mapping[str, SplitRow] | None = None) -> PairTable:
    """One row per Consensus and Conflict variant; ``splits`` adds the fold, split and fit mask."""
    cols: dict[str, list[Any]] = {k: [] for k in ("group_idx", "seed_id", "variant_id", "y", "kind", "version", "group_key", "cv_fold", "split", "fit_ok")}
    src: list[str] = []
    cand: list[str] = []
    for gi, g in enumerate(groups):
        row = splits.get(g.seed_id) if splits is not None else None
        if splits is not None and row is None:
            raise KeyError(f"Group {g.seed_id} has no split assignment; rebuild the splits for this dataset.")
        variants = [(v, 1, v.consensus_subtype or "surface") for v in g.consensus]
        variants += [(v, 0, v.conflict_type or "Unknown") for v in g.conflicts]
        for v, label, kind in variants:
            cols["group_idx"].append(gi)
            cols["seed_id"].append(g.seed_id)
            cols["variant_id"].append(v.variant_id)
            cols["y"].append(label)
            cols["kind"].append(kind)
            cols["version"].append(str((v.metadata or {}).get("version") or ""))
            cols["group_key"].append(row.group_key if row else g.seed_id)
            cols["cv_fold"].append(row.cv_fold if row else -1)
            cols["split"].append(row.split if row else "")
            cols["fit_ok"].append(not row.fit_excluded if row else True)
            src.append(g.source_text)
            cand.append(v.text)
    return PairTable(
        groups=list(groups),
        group_idx=np.array(cols["group_idx"], dtype=np.int64),
        seed_id=np.array(cols["seed_id"], dtype=object),
        variant_id=np.array(cols["variant_id"], dtype=object),
        y=np.array(cols["y"], dtype=np.int64),
        kind=np.array(cols["kind"], dtype=object),
        version=np.array(cols["version"], dtype=object),
        group_key=np.array(cols["group_key"], dtype=object),
        cv_fold=np.array(cols["cv_fold"], dtype=np.int64),
        split=np.array(cols["split"], dtype=object),
        fit_ok=np.array(cols["fit_ok"], dtype=bool),
        source_text=src,
        cand_text=cand,
    )


def restrict(table: PairTable, keep: np.ndarray) -> tuple[PairTable, np.ndarray]:
    """Sub-table of the rows in ``keep`` plus their original row indices.

    Groups left without a paraphrase or without a contradiction are dropped.
    """
    keep = np.asarray(keep, dtype=bool)
    rows_of = table.group_rows()
    new_groups: list[ClaimGroup] = []
    new_rows: list[np.ndarray] = []
    for g, rows in zip(table.groups, rows_of):
        sel = rows[keep[rows]]
        ids = set(table.variant_id[sel])
        cons = [v for v in g.consensus if v.variant_id in ids]
        conf = [v for v in g.conflicts if v.variant_id in ids]
        if not cons or not conf:
            continue
        new_groups.append(dataclasses.replace(g, consensus=tuple(cons), conflicts=tuple(conf)))
        new_rows.append(sel)
    idx = np.concatenate(new_rows) if new_rows else np.empty(0, dtype=np.int64)
    gi = np.concatenate([np.full(len(r), i, dtype=np.int64) for i, r in enumerate(new_rows)]) if new_rows else idx
    return PairTable(
        groups=new_groups,
        group_idx=gi,
        seed_id=table.seed_id[idx],
        variant_id=table.variant_id[idx],
        y=table.y[idx],
        kind=table.kind[idx],
        version=table.version[idx],
        group_key=table.group_key[idx],
        cv_fold=table.cv_fold[idx],
        split=table.split[idx],
        fit_ok=table.fit_ok[idx],
        source_text=[table.source_text[i] for i in idx],
        cand_text=[table.cand_text[i] for i in idx],
    ), idx


def pair_cosine(table: PairTable, vec_map: Mapping[str, np.ndarray]) -> np.ndarray:
    """Cosine of every pair from a ``text -> L2-normalized vector`` map."""
    a = np.stack([vec_map[t] for t in table.source_text]).astype(np.float64)
    b = np.stack([vec_map[t] for t in table.cand_text]).astype(np.float64)
    return np.einsum("ij,ij->i", a, b)


def text_cosine(pairs: Sequence[tuple[str, str]], vec_map: Mapping[str, np.ndarray]) -> np.ndarray:
    return np.array([float(np.dot(vec_map[a].astype(np.float64), vec_map[b].astype(np.float64))) for a, b in pairs])


def geometry_from_scores(table: PairTable, scores: np.ndarray) -> dict[str, GroupGeometry]:
    """Per-group factual-gap geometry of a scorer (distance to the source is ``1 - score``)."""
    s = np.asarray(scores, dtype=np.float64)
    out: dict[str, GroupGeometry] = {}
    for g, rows in zip(table.groups, table.group_rows()):
        y = table.y[rows]
        cons, conf = s[rows[y == 1]], s[rows[y == 0]]
        out[g.seed_id] = build_group_geometry(g, 1.0 - cons, 1.0 - conf, cons_sim=cons, conf_sim=conf)
    return out


def evaluate_scores(
    table: PairTable,
    scores: np.ndarray,
    *,
    slices: Sequence[SliceSpec] | None = None,
    by_fold: bool = False,
) -> list[dict[str, Any]]:
    """Slice metrics of a scorer over all groups (``fold = "pooled"``) and, optionally, per CV fold."""
    geo = geometry_from_scores(table, scores)
    specs = list(slices) if slices is not None else default_slices()
    rows = [{"fold": "pooled", **slice_metrics(geo, spec)} for spec in specs]
    if by_fold:
        fold_of = {g.seed_id: int(table.cv_fold[r[0]]) for g, r in zip(table.groups, table.group_rows())}
        for k in sorted(set(fold_of.values())):
            sub = {sid: g for sid, g in geo.items() if fold_of[sid] == k}
            rows += [{"fold": str(k), **slice_metrics(sub, spec)} for spec in specs]
    return rows


def version_matched_tables(table: PairTable) -> dict[str, tuple[PairTable, np.ndarray]]:
    """Sub-tables where the paraphrase and the contradiction were written in the same style.

    Pilot contradictions come in the same two styles as the paraphrases: ``min`` edits the source
    in place, ``ctx`` edits the context-enriched rewrite. A ``ctx`` contradiction carries the same
    added context as a ``context`` paraphrase, so only style-matched comparisons isolate the fact
    change from the rewrite style.
    """
    is_pos = table.y == 1
    views = {
        "matched_min (surface vs min conflicts)": (is_pos & (table.kind == "surface")) | (~is_pos & (table.version == "min")),
        "matched_ctx (context vs ctx conflicts)": (is_pos & (table.kind == "context")) | (~is_pos & (table.version == "ctx")),
        "cross (surface vs ctx conflicts)": (is_pos & (table.kind == "surface")) | (~is_pos & (table.version == "ctx")),
        "cross (context vs min conflicts)": (is_pos & (table.kind == "context")) | (~is_pos & (table.version == "min")),
    }
    return {name: restrict(table, mask) for name, mask in views.items()}


def balanced_objective(
    rows: Sequence[Mapping[str, Any]],
    baseline: Sequence[Mapping[str, Any]] | None = None,
    *,
    key: str = "roc_auc",
    penalty: float = 1.0,
) -> dict[str, float]:
    """Mean ``key`` over :data:`BALANCED_SLICES`, minus ``penalty`` times each slice's drop below baseline.

    Used for early stopping and model selection in Stage 2: a checkpoint cannot buy a higher
    average by sacrificing one paraphrase style or one conflict type.
    """

    def lookup(items: Sequence[Mapping[str, Any]]) -> dict[tuple[str, str], float]:
        return {(r["slice_type"], r["slice"]): float(r[key]) for r in items if r.get("fold", "pooled") == "pooled"}

    cur = lookup(rows)
    vals = np.array([cur.get(s, np.nan) for s in BALANCED_SLICES], dtype=np.float64)
    mean = float(np.nanmean(vals))
    regress = 0.0
    worst = 0.0
    if baseline is not None:
        base = lookup(baseline)
        drops = np.array([max(0.0, base.get(s, np.nan) - cur.get(s, np.nan)) for s in BALANCED_SLICES], dtype=np.float64)
        regress = float(np.nansum(drops))
        worst = float(np.nanmax(drops)) if np.isfinite(drops).any() else 0.0
    return {"mean": mean, "regression": regress, "worst_slice_drop": worst, "objective": mean - penalty * regress}


def load_pilot_signals(
    texts: Sequence[str],
    *,
    data_dir: str | Path,
    harrier_cache_dir: str | Path | None = None,
    fof_cache_dir: str | Path | None = None,
    with_fof: bool = True,
) -> dict[str, dict[str, np.ndarray]]:
    """Cached vectors of the three Step-2 encoders for ``texts`` (no model is loaded when all are cached)."""
    hcache = Path(harrier_cache_dir or Path(data_dir) / "harrier_cache")
    out: dict[str, dict[str, np.ndarray]] = {}
    for name, prompt in (("harrier_raw", None), ("harrier_prompted", CONTRADICTION_SENSITIVE_PROMPT)):
        vecs = load_harrier_cached_vectors(texts, hcache, prompt)
        if vecs is None:
            raise FileNotFoundError(f"Harrier cache in {hcache} does not cover the pilot texts for {name}.")
        out[name] = vecs
    if with_fof:
        from ..fof.fof_encoder import DEFAULT_CACHE_DIR, FOF_MODEL_ID, HFEmbeddingEncoder

        enc = HFEmbeddingEncoder(FOF_MODEL_ID, norm_mode="raw", cache_dir=fof_cache_dir or DEFAULT_CACHE_DIR)
        unique = list(dict.fromkeys(texts))
        mat = enc.encode(unique)
        out["fof"] = {t: mat[i] for i, t in enumerate(unique)}
    return out
