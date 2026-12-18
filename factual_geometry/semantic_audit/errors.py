"""Collision channel table and the worst out-of-fold pilot pairs."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from ..semantic_geometry.scoring import collision_separation


def winner_index(channel_distances: np.ndarray) -> np.ndarray:
    d = np.asarray(channel_distances, dtype=np.float64)
    if d.ndim == 1:
        d = d[None, :]
    if d.shape[1] == 0:
        return np.zeros(d.shape[0], dtype=np.int64)
    return np.argmax(d, axis=1)


def collision_rows(pair_ids: Sequence[int], tags: Sequence[str], channel_names: Sequence[str], distances: np.ndarray) -> tuple[list[dict], dict]:
    """One row per pair and channel. ``distances`` is ``(n_pairs, n_channels)``, larger is farther."""
    dist = np.asarray(distances, dtype=np.float64)
    win = winner_index(dist)
    linf = dist.max(axis=1) if dist.shape[1] else np.zeros(dist.shape[0])
    rows = []
    by_pair = {}
    for i, pid in enumerate(pair_ids):
        by_pair[int(pid)] = float(linf[i])
        for c, name in enumerate(channel_names):
            rows.append({
                "pair": int(pid),
                "tag": tags[i],
                "channel": name,
                "distance": float(dist[i, c]),
                "is_winner": int(c == win[i]),
                "linf": float(linf[i]),
            })
    summary = collision_separation(by_pair)
    summary["pair4"] = by_pair.get(4, float("nan"))
    summary["pair6"] = by_pair.get(6, float("nan"))
    summary["winner"] = {int(pair_ids[i]): channel_names[int(win[i])] for i in range(len(pair_ids))}
    return rows, summary


def extreme_pairs(distances: np.ndarray, channel_names: Sequence[str], y: np.ndarray, kind: np.ndarray, version: np.ndarray, cosine: np.ndarray, source: Sequence[str], cand: Sequence[str], *, k: int = 15) -> list[dict]:
    """Largest consensus distances (false positives) and smallest conflict distances (misses)."""
    d = np.asarray(distances, dtype=np.float64)
    win = winner_index(d)
    linf = d.max(axis=1) if d.size else np.zeros(0)
    rows = []
    y = np.asarray(y)
    for label, mask, order in (
        ("consensus_fp", y == 1, np.argsort(-linf)),
        ("conflict_miss", y == 0, np.argsort(linf)),
    ):
        picked = [int(i) for i in order if mask[int(i)]][:k]
        for rank, i in enumerate(picked, start=1):
            channel = channel_names[int(win[i])] if channel_names else ""
            rows.append({
                "kind": label,
                "rank": rank,
                "subset": str(kind[i]),
                "version": str(version[i]),
                "winning_channel": channel,
                "channel_distance": float(d[i, int(win[i])]) if d.shape[1] else float("nan"),
                "linf": float(linf[i]),
                "prompted_cosine": float(cosine[i]),
                "source_text": source[i],
                "candidate_text": cand[i],
            })
    return rows
