"""Shared Stage 2 recipe: data assembly, balanced sampling, losses, selection objective, export.

Every Stage 2 rung trains a **Step-2 scorer only**. Step-1 candidate retrieval stays frozen raw
Harrier; nothing here is allowed to replace it. The recipe is the same for every rung:

- fit on the paper-grouped ``train`` split, select on ``val``, score ``test`` and the OOD gates once;
- balance each batch across the seven conflict types and across surface and context paraphrases;
- never put two triplets of the same source claim in one batch (its other paraphrase would
  become an in-batch negative);
- optionally mix general corpus claims into each batch and penalize moving them
  (``--general-mix-ratio``), so the adapted space stays anchored to the frozen one;
- stop early on the balanced validation objective from :func:`.data.balanced_objective`.

``torch`` is imported lazily so the helpers that do not need it stay light.
"""

from __future__ import annotations

import json
import logging
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from ..loaders import CANONICAL_CONFLICT_TYPES
from ..metrics import token_count
from ..paths import ADAPTATION_DIR, PROJECT_ROOT
from .data import SUBTYPES, PairTable, balanced_objective, evaluate_scores

LOG = logging.getLogger("step2.adaptation")

TEMPERATURE = 0.05
GENERAL_MIX_RATIOS = (0.0, 0.2, 0.4)
OVERFIT_GAP = 0.05
PRODUCTION_ITQ_PARAMS = PROJECT_ROOT / "services" / "cpu" / "fingerprint" / "pca_itq_params.npz"


class TrainingNotConfirmed(RuntimeError):
    """Raised when a trainer is asked to fit without the explicit ``--confirm-train`` flag."""


def require_confirmation(confirmed: bool, what: str) -> None:
    """Stage 2 never trains on its own: every fit needs an explicit ``--confirm-train``."""
    if not confirmed:
        raise TrainingNotConfirmed(f"{what} was not started: pass --confirm-train to fit. Without it the script only prints its plan.")


# ---------------------------------------------------------------------------
# Triplets and balanced batches
# ---------------------------------------------------------------------------


@dataclass
class TripletSet:
    """(source, paraphrase, contradiction) triplets of one split, as indices into ``texts``."""

    texts: list[str]
    anchor: np.ndarray
    pos: np.ndarray
    neg: np.ndarray
    seed_id: np.ndarray
    pos_kind: np.ndarray  # "surface" | "context"
    neg_type: np.ndarray  # conflict type

    def __len__(self) -> int:
        return int(self.anchor.size)


def build_triplets(table: PairTable, split: str, *, respect_fit_mask: bool = True) -> TripletSet:
    """Every paraphrase x contradiction combination of the groups in ``split``.

    With ``respect_fit_mask`` the eval-only rows (collision-gate papers) are left out, which is
    required for anything that is fitted on.
    """
    index: dict[str, int] = {}

    def tid(text: str) -> int:
        return index.setdefault(text, len(index))

    cols: dict[str, list[Any]] = defaultdict(list)
    for g, rows in zip(table.groups, table.group_rows()):
        rows = rows[table.split[rows] == split]
        if respect_fit_mask:
            rows = rows[table.fit_ok[rows]]
        pos_rows = rows[table.y[rows] == 1]
        neg_rows = rows[table.y[rows] == 0]
        for p in pos_rows:
            for n in neg_rows:
                cols["anchor"].append(tid(g.source_text))
                cols["pos"].append(tid(table.cand_text[p]))
                cols["neg"].append(tid(table.cand_text[n]))
                cols["seed_id"].append(g.seed_id)
                cols["pos_kind"].append(table.kind[p])
                cols["neg_type"].append(table.kind[n])
    return TripletSet(
        texts=list(index),
        anchor=np.array(cols["anchor"], dtype=np.int64),
        pos=np.array(cols["pos"], dtype=np.int64),
        neg=np.array(cols["neg"], dtype=np.int64),
        seed_id=np.array(cols["seed_id"], dtype=object),
        pos_kind=np.array(cols["pos_kind"], dtype=object),
        neg_type=np.array(cols["neg_type"], dtype=object),
    )


class BalancedBatchSampler:
    """Batches of triplet indices, uniform over conflict type x paraphrase style, one per source claim."""

    def __init__(self, triplets: TripletSet, batch_size: int, seed: int = 42) -> None:
        self.triplets = triplets
        self.batch_size = batch_size
        self.rng = np.random.RandomState(seed)
        self.buckets: dict[tuple[str, str], np.ndarray] = {}
        for ct in dict.fromkeys(triplets.neg_type.tolist()):
            for kind in SUBTYPES:
                idx = np.flatnonzero((triplets.neg_type == ct) & (triplets.pos_kind == kind))
                if idx.size:
                    self.buckets[(ct, kind)] = idx
        self.keys = sorted(self.buckets)
        if not self.keys:
            raise ValueError("No triplets to sample from")

    def batches_per_epoch(self) -> int:
        return max(1, len(self.triplets) // self.batch_size)

    def sample(self) -> np.ndarray:
        """One batch; fewer than ``batch_size`` items only when there are not enough distinct source claims."""
        chosen: list[int] = []
        seen: set[str] = set()
        attempts = 0
        while len(chosen) < self.batch_size and attempts < 50 * self.batch_size:
            attempts += 1
            bucket = self.buckets[self.keys[self.rng.randint(len(self.keys))]]
            i = int(bucket[self.rng.randint(bucket.size)])
            sid = self.triplets.seed_id[i]
            if sid in seen:
                continue
            seen.add(sid)
            chosen.append(i)
        return np.array(chosen, dtype=np.int64)


def length_distribution(table: PairTable, split: str) -> list[dict[str, Any]]:
    """Word-count quantiles per role, logged so a length shortcut is visible before training."""
    rows = np.flatnonzero((table.split == split) & table.fit_ok)
    out = []
    kinds = [("paraphrase", k) for k in SUBTYPES] + [("contradiction", ct) for ct in CANONICAL_CONFLICT_TYPES]
    src = np.array([token_count(table.source_text[i]) for i in rows], dtype=np.float64)
    cand = np.array([token_count(table.cand_text[i]) for i in rows], dtype=np.float64)
    for role, kind in kinds:
        m = table.kind[rows] == kind
        if not m.any():
            continue
        ratio = cand[m] / np.maximum(src[m], 1.0)
        out.append(
            {
                "split": split,
                "role": role,
                "kind": kind,
                "n": int(m.sum()),
                "cand_words_p10": float(np.percentile(cand[m], 10)),
                "cand_words_p50": float(np.percentile(cand[m], 50)),
                "cand_words_p90": float(np.percentile(cand[m], 90)),
                "cand_to_source_ratio_p50": float(np.percentile(ratio, 50)),
            }
        )
    return out


# ---------------------------------------------------------------------------
# Losses (torch)
# ---------------------------------------------------------------------------


def mnrl_loss(a, p, n, temperature: float = TEMPERATURE):
    """Multiple-negatives ranking loss with one hard negative per anchor.

    For anchor ``i`` the candidates are every paraphrase and every contradiction in the batch;
    the target is its own paraphrase. Inputs are L2-normalized ``(B, d)`` tensors.
    """
    import torch
    import torch.nn.functional as F

    logits = a @ torch.cat([p, n]).T / temperature
    return F.cross_entropy(logits, torch.arange(a.shape[0], device=a.device))


def triplet_loss(a, p, n, margin: float = 0.1):
    """Cosine triplet loss: the paraphrase must beat the contradiction by ``margin``."""
    import torch

    return torch.relu(margin - (a * p).sum(-1) + (a * n).sum(-1)).mean()


def anchor_loss(adapted, frozen):
    """Mean ``1 - cos`` between adapted and frozen vectors of general corpus claims."""
    return (1.0 - (adapted * frozen).sum(-1)).mean()


# ---------------------------------------------------------------------------
# Selection objective
# ---------------------------------------------------------------------------


def selection_objective(
    table: PairTable,
    scores: np.ndarray,
    baseline_rows: Sequence[Mapping[str, Any]] | None,
    *,
    penalty: float = 1.0,
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    """Balanced validation objective of a scorer on ``table`` (already restricted to ``val``)."""
    rows = evaluate_scores(table, scores)
    return balanced_objective(rows, baseline_rows, penalty=penalty), rows


def overfit_flag(train_auc: float, val_auc: float, gap: float = OVERFIT_GAP) -> bool:
    """True when the train AUC runs ahead of the validation AUC by more than ``gap``."""
    return bool(train_auc - val_auc > gap)


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------


def safe_output_path(path: str | Path) -> Path:
    """Resolve an output path and refuse anything outside ``results/regularized_adaptation``.

    This is what keeps a trainer from ever writing next to, or over, the production
    ``services/cpu/fingerprint/pca_itq_params.npz``.
    """
    out = Path(path).resolve()
    root = ADAPTATION_DIR.resolve()
    if out == PRODUCTION_ITQ_PARAMS.resolve() or not out.is_relative_to(root):
        raise ValueError(f"Refusing to write {out}: Stage 2 artifacts must stay under {root}")
    return out


def export_adapter_npz(
    path: str | Path,
    delta_w: np.ndarray,
    *,
    c: np.ndarray | None = None,
    W: np.ndarray | None = None,
    meta: Mapping[str, Any] | None = None,
    root_check: bool = True,
) -> Path:
    """Write ``delta_W`` (float32, ``d x d``) and, optionally, a fresh ``d -> bits`` PCA-ITQ ``c`` / ``W``.

    The PCA-ITQ pair must have been fitted on *adapted* vectors: fingerprints from the production
    fit are not comparable with an adapted space.
    """
    d = np.ascontiguousarray(np.asarray(delta_w, dtype=np.float32))
    if d.ndim != 2 or d.shape[0] != d.shape[1]:
        raise ValueError(f"delta_W must be square, got {d.shape}")
    if (c is None) != (W is None):
        raise ValueError("Pass both c and W, or neither")
    arrays: dict[str, np.ndarray] = {"delta_W": d}
    if c is not None and W is not None:
        c_arr = np.ascontiguousarray(np.asarray(c, dtype=np.float32))
        w_arr = np.ascontiguousarray(np.asarray(W, dtype=np.float32))
        if c_arr.shape != (d.shape[0],) or w_arr.ndim != 2 or w_arr.shape[0] != d.shape[0]:
            raise ValueError(f"PCA-ITQ params (c {c_arr.shape}, W {w_arr.shape}) do not match delta_W {d.shape}")
        arrays.update(c=c_arr, W=w_arr)
    if not all(np.all(np.isfinite(a)) for a in arrays.values()):
        raise ValueError("Cannot export non-finite values")
    out = safe_output_path(path) if root_check else Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, **arrays, meta=np.array(json.dumps(dict(meta or {}), sort_keys=True)))
    return out
