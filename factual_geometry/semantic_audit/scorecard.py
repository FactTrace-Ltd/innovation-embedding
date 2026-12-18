"""Out-of-fold scorecard rows for one symmetric score vector."""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np

from ..semantic_geometry.scoring import CONFLICT_TYPES, mask_metrics, mean_std

SLICES: tuple[str, ...] = (
    "all",
    "surface",
    "context",
    "matched_min",
    "matched_ctx",
    "surface_vs_ctx",
    "context_vs_min",
    *CONFLICT_TYPES,
    "cos>0.99",
    "cos>0.97",
)


def slice_mask(pack: Mapping, name: str, rows: np.ndarray) -> np.ndarray:
    if name == "cos>0.99":
        return rows & pack["highcos"]["cos>0.99"]
    if name == "cos>0.97":
        return rows & pack["highcos"]["cos>0.97"]
    return rows & pack["masks"][name]


def fold_slice_rows(pack: Mapping, scores: np.ndarray, fold: int, split: str, row_mask: np.ndarray, *, encoder: str, method: str, mode: str) -> list[dict]:
    rows = []
    for name in SLICES:
        met = mask_metrics(pack["group_idx"], scores, pack["y"], slice_mask(pack, name, row_mask))
        rows.append({
            "encoder": encoder,
            "method": method,
            "mode": mode,
            "slice": name,
            "fold": fold,
            "split": split,
            **met,
        })
    return rows


def summarise(rows: Sequence[Mapping]) -> list[dict]:
    groups: dict[tuple, list] = {}
    for row in rows:
        if row.get("split") not in (None, "test"):
            continue
        key = (row["encoder"], row["method"], row["mode"], row["slice"])
        groups.setdefault(key, []).append(row)
    out = []
    for key, items in groups.items():
        sep_m, sep_s = mean_std([i["separable_rate"] for i in items])
        auc_m, auc_s = mean_std([i["roc_auc"] for i in items])
        out.append({
            "encoder": key[0],
            "method": key[1],
            "mode": key[2],
            "slice": key[3],
            "n_folds": len(items),
            "n_pos": int(sum(i["n_pos"] for i in items)),
            "n_neg": int(sum(i["n_neg"] for i in items)),
            "n_groups_mean": float(np.mean([i["n_groups"] for i in items])),
            "sep_mean": sep_m,
            "sep_std": sep_s,
            "auc_mean": auc_m,
            "auc_std": auc_s,
        })
    return out


def gap_table(rows: Sequence[Mapping]) -> list[dict]:
    look: dict[tuple, dict[str, list]] = {}
    for row in rows:
        key = (row["encoder"], row["method"], row["mode"], row["slice"])
        slot = look.setdefault(key, {"train": [], "test": []})
        if row["split"] in slot:
            slot[row["split"]].append(row)
    out = []
    for key, slot in look.items():
        if not slot["train"] or not slot["test"]:
            continue
        tr_auc, _ = mean_std([r["roc_auc"] for r in slot["train"]])
        te_auc, te_auc_s = mean_std([r["roc_auc"] for r in slot["test"]])
        tr_sep, _ = mean_std([r["separable_rate"] for r in slot["train"]])
        te_sep, _ = mean_std([r["separable_rate"] for r in slot["test"]])
        out.append({
            "encoder": key[0],
            "method": key[1],
            "mode": key[2],
            "slice": key[3],
            "train_auc": tr_auc,
            "oof_auc": te_auc,
            "oof_auc_std": te_auc_s,
            "gap_auc": tr_auc - te_auc,
            "train_sep": tr_sep,
            "oof_sep": te_sep,
            "gap_sep": tr_sep - te_sep,
        })
    return out
