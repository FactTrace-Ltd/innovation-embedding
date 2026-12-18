"""Real near-neighbor pairs from ``claims.csv``, joined to stored embeddings by ``claim_id``.

Paper identity is the DOI in ``sentence_id``. Pilot and collision-gate papers are
removed before sampling. Hamming bits are the production PCA-ITQ codes of the
stored raw vectors. The production parameter file is only read.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path
from typing import Sequence

import numpy as np

from ..encoder import HarrierEncoder
from ..fof.eval_fof_benchmark import CONTRADICTION_SENSITIVE_PROMPT, load_embedding_row_index
from ..step2.splits import normalize_doi

_POPCOUNT = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(axis=1).astype(np.uint8)


def paper_of(sentence_id: str) -> str:
    head = (sentence_id or "").split("#", 1)[0]
    return normalize_doi(head)


def pack_bits(bits: np.ndarray) -> np.ndarray:
    arr = np.asarray(bits, dtype=np.uint8)
    pad = (-arr.shape[1]) % 8
    if pad:
        arr = np.pad(arr, ((0, 0), (0, pad)))
    return np.packbits(arr, axis=1)


def hamming_matrix(query: np.ndarray, pool: np.ndarray) -> np.ndarray:
    xor = np.bitwise_xor(query[:, None, :], pool[None, :, :])
    return _POPCOUNT[xor].sum(axis=-1).astype(np.int16)


def project_itq(x: np.ndarray, mean: np.ndarray, w: np.ndarray) -> np.ndarray:
    """``((X - c) @ W) > 0`` in float32. Does not write the parameter file."""
    return (np.asarray(x, dtype=np.float32) - np.asarray(mean, dtype=np.float32).reshape(-1)) @ np.asarray(w, dtype=np.float32) > 0


def load_itq(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with np.load(path) as blob:
        mean = blob["c"] if "c" in blob.files else blob["mean"]
        return np.asarray(mean, dtype=np.float32), np.asarray(blob["W"], dtype=np.float32)


def eligible_index(claims_csv: Path, row_index: dict[str, int], excluded_dois: set[str]) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Embedding rows and DOI codes for claims whose paper is outside the pilot and the collision gate."""
    csv.field_size_limit(sys.maxsize)
    rows: list[int] = []
    codes: list[int] = []
    names: list[str] = []
    code_of: dict[str, int] = {}
    with claims_csv.open(newline="") as handle:
        for rec in csv.DictReader(handle):
            cid = rec.get("claim_id") or ""
            emb = row_index.get(cid)
            if emb is None:
                continue
            doi = paper_of(rec.get("sentence_id") or "")
            if not doi or doi in excluded_dois:
                continue
            code = code_of.get(doi)
            if code is None:
                code = len(names)
                code_of[doi] = code
                names.append(doi)
            rows.append(emb)
            codes.append(code)
    return np.asarray(rows, dtype=np.int64), np.asarray(codes, dtype=np.int32), names


def _group_spans(codes: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    order = np.argsort(codes, kind="mergesort")
    sorted_codes = codes[order]
    change = np.flatnonzero(sorted_codes[1:] != sorted_codes[:-1]) + 1
    starts = np.concatenate(([0], change))
    ends = np.concatenate((change, [len(order)]))
    return order, starts, ends


def _gather_embeddings(path: Path, emb_rows: np.ndarray) -> np.ndarray:
    matrix = np.load(path, mmap_mode="r")
    out = np.empty((len(emb_rows), matrix.shape[1]), dtype=np.float32)
    order = np.argsort(emb_rows, kind="mergesort")
    # Read contiguous runs so the memmap is not walked at random.
    rows = emb_rows[order]
    start = 0
    while start < len(rows):
        stop = start + 1
        while stop < len(rows) and rows[stop] == rows[start] + (stop - start):
            stop += 1
        out[order[start:stop]] = np.asarray(matrix[rows[start] : rows[start] + (stop - start)], dtype=np.float32)
        start = stop
    return out


def _pair_hamming(bits: np.ndarray) -> np.ndarray:
    packed = pack_bits(bits)
    ham = hamming_matrix(packed, packed)
    iu = np.triu_indices(ham.shape[0], k=1)
    return ham[iu], iu


def sample_pairs(
    emb_rows: np.ndarray,
    doi_codes: np.ndarray,
    embeddings_path: Path,
    mean: np.ndarray,
    w: np.ndarray,
    *,
    seed: int = 42,
    n_each: int = 200,
    ham_lo: int = 1,
    ham_hi: int = 60,
    same_paper_cap: int = 40000,
    per_paper: int = 25,
    cross_queries: int = 4000,
    cross_pool: int = 80000,
) -> dict:
    """200 same-paper and 200 cross-paper pairs. In-band pairs are preferred."""
    rng = np.random.RandomState(seed)
    order, starts, ends = _group_spans(doi_codes)
    multi = np.flatnonzero((ends - starts) >= 2)
    rng.shuffle(multi)
    same_rows: list[int] = []
    spans: list[tuple[int, int]] = []
    for gi in multi:
        block = order[starts[gi] : ends[gi]]
        if block.size > per_paper:
            block = rng.choice(block, per_paper, replace=False)
        start = len(same_rows)
        same_rows.extend(int(i) for i in block)
        spans.append((start, len(same_rows)))
        if len(same_rows) >= same_paper_cap:
            break
    same_rows_a = np.asarray(same_rows, dtype=np.int64)
    same_bits = project_itq(_gather_embeddings(embeddings_path, emb_rows[same_rows_a]), mean, w) if same_rows_a.size else np.zeros((0, 256), dtype=bool)
    same_candidates: list[tuple[int, int, int]] = []
    for start, stop in spans:
        if stop - start < 2:
            continue
        ham, iu = _pair_hamming(same_bits[start:stop])
        keep = (ham >= ham_lo) & (ham <= ham_hi)
        local = same_rows_a[start:stop]
        for a, b, h in zip(local[iu[0][keep]], local[iu[1][keep]], ham[keep]):
            same_candidates.append((int(emb_rows[a]), int(emb_rows[b]), int(h)))
    same_sample, same_dist = _draw(same_candidates, n_each, rng)

    # Cross-paper: queries and a disjoint pool, nearest different-DOI neighbour.
    remain = np.ones(len(emb_rows), dtype=bool)
    if same_rows_a.size:
        remain[same_rows_a] = False
    pool_idx = np.flatnonzero(remain)
    rng.shuffle(pool_idx)
    query_idx = pool_idx[:cross_queries]
    pool = pool_idx[cross_queries : cross_queries + cross_pool]
    if query_idx.size == 0 or pool.size == 0:
        return {
            "same": same_sample,
            "same_candidate_hamming": same_dist,
            "cross": [],
            "cross_nearest_fill": [],
            "cross_nn_hamming": np.zeros(0, dtype=np.int16),
            "n_same_candidates": len(same_candidates),
            "n_cross_in_band": 0,
            "n_queries": int(query_idx.size),
            "n_pool": int(pool.size),
        }
    q_bits = pack_bits(project_itq(_gather_embeddings(embeddings_path, emb_rows[query_idx]), mean, w))
    p_bits = pack_bits(project_itq(_gather_embeddings(embeddings_path, emb_rows[pool]), mean, w))
    nn = np.full(len(query_idx), 999, dtype=np.int16)
    nn_j = np.full(len(query_idx), -1, dtype=np.int64)
    in_band: list[tuple[int, int, int]] = []
    q_doi = doi_codes[query_idx]
    p_doi = doi_codes[pool]
    for start in range(0, len(query_idx), 32):
        stop = min(start + 32, len(query_idx))
        ham = hamming_matrix(q_bits[start:stop], p_bits)
        ham[q_doi[start:stop, None] == p_doi[None, :]] = 999
        best = ham.min(axis=1)
        which = ham.argmin(axis=1)
        nn[start:stop] = best
        nn_j[start:stop] = which
        hits = np.argwhere((ham >= ham_lo) & (ham <= ham_hi))
        if hits.shape[0] > 8 * (stop - start):
            hits = hits[rng.choice(hits.shape[0], 8 * (stop - start), replace=False)]
        for qi, pj in hits:
            in_band.append((int(emb_rows[query_idx[start + qi]]), int(emb_rows[pool[pj]]), int(ham[qi, pj])))
        if len(in_band) >= n_each * 20:
            break
    cross_sample, cross_dist = _draw(in_band, n_each, rng)
    nearest = []
    if len(cross_sample) < n_each:
        order_nn = np.argsort(nn)
        for i in order_nn:
            if nn_j[i] < 0 or nn[i] >= 999:
                continue
            if not (ham_lo <= int(nn[i]) <= ham_hi):
                nearest.append((int(emb_rows[query_idx[i]]), int(emb_rows[pool[nn_j[i]]]), int(nn[i])))
            if len(cross_sample) + len(nearest) >= n_each:
                break
    return {
        "same": same_sample,
        "same_candidate_hamming": same_dist,
        "cross": cross_sample,
        "cross_nearest_fill": nearest[: max(0, n_each - len(cross_sample))],
        "cross_nn_hamming": nn[nn < 999],
        "n_same_candidates": len(same_candidates),
        "n_cross_in_band": len(in_band),
        "n_queries": int(len(query_idx)),
        "n_pool": int(len(pool)),
    }


def _draw(candidates: list[tuple[int, int, int]], n: int, rng: np.random.RandomState) -> tuple[list[tuple[int, int, int, str]], np.ndarray]:
    if not candidates:
        return [], np.zeros(0, dtype=np.int16)
    arr = np.array(candidates, dtype=np.int64)
    # Dedup unordered embedding-row pairs.
    lo = np.minimum(arr[:, 0], arr[:, 1])
    hi = np.maximum(arr[:, 0], arr[:, 1])
    _, uniq = np.unique(np.stack([lo, hi], axis=1), axis=0, return_index=True)
    arr = arr[np.sort(uniq)]
    take = arr if len(arr) <= n else arr[rng.choice(len(arr), n, replace=False)]
    sample = [(int(a), int(b), int(h), "in_band") for a, b, h in take]
    return sample, arr[:, 2].astype(np.int16)


def percentiles(values: np.ndarray) -> dict[str, float]:
    v = np.asarray(values, dtype=np.float64).ravel()
    if v.size == 0:
        return {k: float("nan") for k in ("n", "p10", "p50", "p90", "p95", "p99", "min", "max")}
    qs = np.percentile(v, [10, 50, 90, 95, 99])
    return {"n": int(v.size), "p10": float(qs[0]), "p50": float(qs[1]), "p90": float(qs[2]), "p95": float(qs[3]), "p99": float(qs[4]), "min": float(v.min()), "max": float(v.max())}


def texts_for_rows(claims_csv: Path, row_index: dict[str, int], needed: set[int]) -> dict[int, dict[str, str]]:
    """Second pass: claim text and DOI for the sampled embedding rows, joined on ``claim_id``."""
    wanted = {cid: row for cid, row in row_index.items() if row in needed}
    found: dict[int, dict[str, str]] = {}
    csv.field_size_limit(sys.maxsize)
    with claims_csv.open(newline="") as handle:
        for rec in csv.DictReader(handle):
            cid = rec.get("claim_id") or ""
            row = wanted.get(cid)
            if row is None:
                continue
            found[row] = {
                "claim_id": cid,
                "text": (rec.get("claim_text") or "").strip(),
                "doi": paper_of(rec.get("sentence_id") or ""),
                "sentence_id": rec.get("sentence_id") or "",
            }
            if len(found) == len(needed):
                break
    return found


def encode_prompted(texts: Sequence[str], cache_dir: Path, *, device: str = "cuda") -> np.ndarray:
    """bfloat16 Harrier, L2-normalised float32 cache, contradiction-sensitive prompt."""
    encoder = HarrierEncoder(device=device, dtype="bfloat16", batch_size=16, cache_dir=cache_dir)
    return encoder.encode(list(texts), prompt=CONTRADICTION_SENSITIVE_PROMPT)
