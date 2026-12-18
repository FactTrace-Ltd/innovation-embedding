"""Close-out checks for the bi-encoder / PCA-ITQ track.

1. Production 256-bit Hamming vs exact 1024-d cosine retrieval on the Stage 1 pool.
2. Bidirectional false-positive check on ``numeric_features.py`` (parser unchanged).
3. Read-only Step 3/4 handoff notes.

Nothing is trained. Cached Harrier and ``embeddings.npy`` rows are reused; the 100k
distractors are not re-encoded. Production ``pca_itq_params.npz`` is read-only.

Usage (from the FactTrace-Prod repo root)::

    PYTHONPATH=$(pwd) FG_DATA_DIR=/home/ubuntu/data/factual_geometry \\
        .venv/bin/python -m experiments.factual_geometry.closeout.eval_closeout
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from ..fof.eval_fof_benchmark import (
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
from ..metrics import token_count
from ..paths import PROJECT_ROOT, RESULTS_DIR
from ..step2 import numeric_features as nf
from ..step2.data import PairTable, build_pair_table
from ..step2.splits import DEFAULT_SEED, SPLITS_VERSION, STEP1_CORPUS_SIZE, load_splits

LOG = logging.getLogger("closeout")

CLOSEOUT_DIR = RESULTS_DIR / "closeout"
PRODUCTION_ITQ = PROJECT_ROOT / "services" / "cpu" / "fingerprint" / "pca_itq_params.npz"
KS = (1, 10, 100, 1000)
GATE_SLICES = ("paraphrase_context", "conflict_Number")
GATE_TOLERANCE_PP = 1.0
N_ID_FP_SAMPLES = 15
_POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


# ---------------------------------------------------------------------------
# Hamming helpers
# ---------------------------------------------------------------------------


def pack_bits(bits: np.ndarray) -> np.ndarray:
    """Pack a ``(n, n_bits)`` or ``(n_bits,)`` 0/1 array into uint8 bytes, padding the last byte."""
    arr = np.asarray(bits, dtype=bool)
    if arr.ndim == 1:
        arr = arr[None, :]
    pad = (-arr.shape[1]) % 8
    if pad:
        arr = np.pad(arr, ((0, 0), (0, pad)), constant_values=False)
    return np.packbits(arr.astype(np.uint8), axis=1)


def packed_hamming(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Byte-packed XOR + popcount. ``a`` is ``(nq, nbytes)``, ``b`` is ``(np, nbytes)`` → ``(nq, np)``."""
    xor = np.bitwise_xor(a[:, None, :], b[None, :, :])
    return _POPCOUNT[xor].sum(axis=-1).astype(np.int32)


def hamming_from_bits(a: np.ndarray, b: np.ndarray) -> int:
    """Scalar Hamming distance; equals ``int((np.asarray(a) != np.asarray(b)).sum())``."""
    return int(packed_hamming(pack_bits(a), pack_bits(b))[0, 0])


def ranks_from_distances(dist: np.ndarray, true_idx: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Inclusive rank, pessimistic rank, and number of other pool items tied with the true source.

    Distances are smaller-is-better (Hamming). Inclusive rank counts only items *strictly*
    closer than the true source (ties do not push the source down). Pessimistic rank also
    counts every other item at the same distance, so an exact tie at Hamming 0 of size T
    gives inclusive 0 and pessimistic T−1. Source-row order never enters the rank.
    """
    idx = np.asarray(true_idx, dtype=np.int64)
    true = dist[np.arange(len(idx)), idx]
    n_better = (dist < true[:, None]).sum(axis=1)
    n_other_ties = (dist == true[:, None]).sum(axis=1) - 1
    return n_better.astype(np.int64), (n_better + n_other_ties).astype(np.int64), n_other_ties.astype(np.int64)


def project_itq_bits(X: np.ndarray, c: np.ndarray, W: np.ndarray) -> np.ndarray:
    """Production PCA-ITQ bits: ``((X - c) @ W) > 0`` after a float32 cast of X, c and W."""
    x32 = np.asarray(X, dtype=np.float32)
    c32 = np.asarray(c, dtype=np.float32).reshape(-1)
    w32 = np.asarray(W, dtype=np.float32)
    return (x32 - c32) @ w32 > 0


def load_itq_params(path: Path = PRODUCTION_ITQ) -> tuple[np.ndarray, np.ndarray]:
    with np.load(path) as p:
        mean = p["c"] if "c" in p.files else p["mean"]
        return np.asarray(mean, dtype=np.float32), np.asarray(p["W"], dtype=np.float32)


def hamming_ranks(
    query_bits: np.ndarray,
    pool_bits: np.ndarray,
    true_idx: np.ndarray,
    *,
    chunk: int = 64,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Inclusive / pessimistic Hamming ranks of ``true_idx``; chunked so the XOR matrix stays small."""
    q = pack_bits(query_bits)
    p = pack_bits(pool_bits)
    idx = np.asarray(true_idx, dtype=np.int64)
    inc, pes, ties = [], [], []
    for start in range(0, len(q), chunk):
        sl = slice(start, start + chunk)
        dist = packed_hamming(q[sl], p)
        i, e, t = ranks_from_distances(dist, idx[sl])
        inc.append(i)
        pes.append(e)
        ties.append(t)
        if start == 0 or (start // chunk) % 20 == 0:
            LOG.info("Hamming ranks %d / %d queries", start + dist.shape[0], len(q))
    return np.concatenate(inc), np.concatenate(pes), np.concatenate(ties)


# ---------------------------------------------------------------------------
# Numeric orientation
# ---------------------------------------------------------------------------


def n_hard_numbers(text: str) -> int:
    return sum(m.hard for m in nf.extract_mentions(text))


def shorter_to_longer_pair(a: str, b: str) -> tuple[str, str]:
    """Asymmetric check runs from the shorter claim (fewer tokens, then fewer numbers) to the longer."""
    ta, tb = token_count(a), token_count(b)
    if ta != tb:
        return (a, b) if ta < tb else (b, a)
    na, nb = n_hard_numbers(a), n_hard_numbers(b)
    return (a, b) if na <= nb else (b, a)


def unit_label_conflict(a: str, b: str) -> float:
    """Eval-only: 1 iff a known unit/label appears on both sides with different values, or a comparator flips.

    Does not change ``numeric_features.py``. Empty-unit quantities (a bare ``n = 412``) do not count,
    so extra background numbers without a competing labelled value are not a conflict.
    """
    def hard(text: str) -> list[nf.NumericMention]:
        return [m for m in nf.extract_mentions(text) if m.hard]

    ma, mb = hard(a), hard(b)
    for x in ma:
        for y in mb:
            if x.unit and x.unit == y.unit and math.isclose(x.value, y.value, rel_tol=1e-9, abs_tol=1e-12):
                if x.direction and y.direction and x.direction != y.direction:
                    return 1.0
    left: dict[str, set[float]] = defaultdict(set)
    right: dict[str, set[float]] = defaultdict(set)
    for m in ma:
        if m.unit:
            left[m.unit].add(round(m.value, 12))
    for m in mb:
        if m.unit:
            right[m.unit].add(round(m.value, 12))
    for unit, values in left.items():
        other = right.get(unit)
        if other is not None and values != other:
            return 1.0
    return 0.0


def pair_orientations(source: str, candidate: str) -> dict[str, float]:
    """Five flags for one directed (source = stored min/core, candidate = incoming) pair."""
    fwd = nf.pair_features(source, candidate)
    rev = nf.pair_features(candidate, source)
    short, long = shorter_to_longer_pair(source, candidate)
    stl = nf.pair_features(short, long)
    return {
        "symmetric": fwd["num_flag_sym"],
        "forward_asym": fwd["num_flag_asym"],
        "reverse_asym": rev["num_flag_asym"],
        "shorter_to_longer_asym": stl["num_flag_asym"],
        "unit_label_conflict": unit_label_conflict(source, candidate),
        "id_src_mismatch_forward": float(fwd["id_src_mismatch"] > 0),
        "id_src_mismatch_reverse": float(rev["id_src_mismatch"] > 0),
        "id_src_mismatch_forward_value": fwd["id_src_mismatch"],
        "id_src_mismatch_reverse_value": rev["id_src_mismatch"],
    }


# ---------------------------------------------------------------------------
# Retrieval tables
# ---------------------------------------------------------------------------


def recall_from_ranks(sets: Sequence[str], ranks: np.ndarray, pool_size: int, *, condition: str) -> list[dict[str, Any]]:
    rows = recall_rows(condition, sets, ranks, pool_size)
    for row in rows:
        row["rank_rule"] = condition
    return rows


def parity_table(
    sets: Sequence[str],
    cosine_ranks: np.ndarray,
    hamming_inc: np.ndarray,
    hamming_pes: np.ndarray,
    n_ties: np.ndarray,
    pool_size: int,
) -> list[dict[str, Any]]:
    cos = {r["query_set"]: r for r in recall_rows("exact_1024d_cosine", sets, cosine_ranks, pool_size)}
    hin = {r["query_set"]: r for r in recall_rows("prod_256bit_hamming_inclusive", sets, hamming_inc, pool_size)}
    hpe = {r["query_set"]: r for r in recall_rows("prod_256bit_hamming_pessimistic", sets, hamming_pes, pool_size)}
    arr = np.asarray(sets)
    out = []
    for name in cos:
        mask = {
            "paraphrase_all": np.char.startswith(arr, "paraphrase_"),
            "paraphrase_surface": arr == "paraphrase_surface",
            "paraphrase_context": arr == "paraphrase_context",
            "conflict_all": np.char.startswith(arr, "conflict_"),
        }.get(name)
        if mask is None:
            mask = arr == name
        ties = n_ties[mask]
        row_cos, row_in, row_pe = cos[name], hin[name], hpe[name]
        rec = {
            "query_set": name,
            "n_queries": row_cos["n_queries"],
            "pool_size": pool_size,
            "mean_n_other_hamming_ties": float(ties.mean()) if ties.size else math.nan,
            "n_queries_with_hamming_tie": int((ties > 0).sum()),
            "n_queries_pessimistic_rank_ge_1000": int((hamming_pes[mask] >= 1000).sum()),
        }
        for k in KS:
            c = row_cos[f"R@{k}"]
            i = row_in[f"R@{k}"]
            e = row_pe[f"R@{k}"]
            rec[f"exact_1024d_cosine_R@{k}"] = c
            rec[f"prod_256bit_hamming_inclusive_R@{k}"] = i
            rec[f"prod_256bit_hamming_pessimistic_R@{k}"] = e
            rec[f"diff_pp_inclusive_R@{k}"] = 100.0 * (i - c)
            rec[f"diff_pp_pessimistic_R@{k}"] = 100.0 * (e - c)
        out.append(rec)
    return out


def gate_call(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """PASS if inclusive Hamming R@1000 is within 1.0 pp of cosine on context and Number."""
    by = {r["query_set"]: r for r in rows}
    drops = {}
    for slice_name in GATE_SLICES:
        r = by[slice_name]
        drop = 100.0 * (r["exact_1024d_cosine_R@1000"] - r["prod_256bit_hamming_inclusive_R@1000"])
        drops[slice_name] = drop
    worst = max(drops.values())
    status = "KEEP" if worst <= GATE_TOLERANCE_PP else "FLAG"
    return {"status": status, "worst_drop_pp": worst, "drops_pp": drops, "tolerance_pp": GATE_TOLERANCE_PP}


# ---------------------------------------------------------------------------
# Numeric tables
# ---------------------------------------------------------------------------


def pair_slices(table: PairTable) -> list[tuple[str, str, np.ndarray]]:
    y, kind = table.y, table.kind
    out = [
        ("surface", "paraphrase", (y == 1) & (kind == "surface")),
        ("context", "paraphrase", (y == 1) & (kind == "context")),
    ]
    for ct in CANONICAL_CONFLICT_TYPES:
        out.append((ct, "contradiction", (y == 0) & (kind == ct)))
    return out


def numeric_table(table: PairTable, flags: Mapping[str, np.ndarray]) -> list[dict[str, Any]]:
    keys = ("symmetric", "forward_asym", "reverse_asym", "shorter_to_longer_asym", "unit_label_conflict")
    rows = []
    for slice_name, label, mask in pair_slices(table):
        n = int(mask.sum())
        row: dict[str, Any] = {"slice": slice_name, "label": label, "n_pairs": n}
        for k in keys:
            row[k] = float(flags[k][mask].mean()) if n else math.nan
        rows.append(row)
    return rows


def id_mismatch_rows(table: PairTable, flags: Mapping[str, np.ndarray], *, n_samples: int = N_ID_FP_SAMPLES) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """False-positive rates on paraphrases, both directions, plus sample texts and extracted IDs."""
    summary = []
    samples: list[dict[str, Any]] = []
    para = table.y == 1
    for slice_name, _label, mask in pair_slices(table):
        if _label != "paraphrase":
            continue
        m = mask & para
        n = int(m.sum())
        fwd = flags["id_src_mismatch_forward"][m]
        rev = flags["id_src_mismatch_reverse"][m]
        summary.append(
            {
                "slice": slice_name,
                "n_pairs": n,
                "id_src_mismatch_forward_fpr": float(fwd.mean()) if n else math.nan,
                "id_src_mismatch_reverse_fpr": float(rev.mean()) if n else math.nan,
                "id_src_mismatch_either_fpr": float(np.maximum(fwd, rev).mean()) if n else math.nan,
            }
        )
    para_idx = np.flatnonzero(para)
    scored = []
    for i in para_idx:
        fv, rv = flags["id_src_mismatch_forward_value"][i], flags["id_src_mismatch_reverse_value"][i]
        if fv <= 0 and rv <= 0:
            continue
        scored.append((max(fv, rv), fv, rv, int(i)))
    scored.sort(key=lambda t: (-t[0], t[3]))
    for rank, (mx, fv, rv, i) in enumerate(scored[:n_samples], 1):
        src, cand = table.source_text[i], table.cand_text[i]
        samples.append(
            {
                "rank": rank,
                "kind": table.kind[i],
                "version": table.version[i],
                "direction": "forward" if fv >= rv else "reverse",
                "id_src_mismatch_forward": fv,
                "id_src_mismatch_reverse": rv,
                "source_text": src,
                "candidate_text": cand,
                "source_ids": " ".join(nf.extract_identifiers(src)),
                "candidate_ids": " ".join(nf.extract_identifiers(cand)),
            }
        )
    return summary, samples


def numeric_verdict(flag_rows: Sequence[Mapping[str, Any]], id_rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    by = {(r["slice"], r["label"]): r for r in flag_rows}
    ctx_fwd = 100 * by[("context", "paraphrase")]["forward_asym"]
    ctx_rev = 100 * by[("context", "paraphrase")]["reverse_asym"]
    ctx_stl = 100 * by[("context", "paraphrase")]["shorter_to_longer_asym"]
    num_fwd = 100 * by[("Number", "contradiction")]["forward_asym"]
    num_stl = 100 * by[("Number", "contradiction")]["shorter_to_longer_asym"]
    num_ulc = 100 * by[("Number", "contradiction")]["unit_label_conflict"]
    surf_id = next(r for r in id_rows if r["slice"] == "surface")
    ctx_id = next(r for r in id_rows if r["slice"] == "context")
    id_either = max(surf_id["id_src_mismatch_either_fpr"], ctx_id["id_src_mismatch_either_fpr"])

    if ctx_fwd <= 2 and ctx_stl <= 2 and num_fwd >= 90 and num_stl >= 90:
        numeric_status = "READY for Step-4 integration (forward and shorter_to_longer)"
    elif ctx_rev > 2 and ctx_stl <= 2 and num_stl >= 90:
        numeric_status = "READY as shorter_to_longer (reverse FPR too high for a stored-ctx → incoming-min check)"
    elif num_ulc >= 90 and 100 * by[("context", "paraphrase")]["unit_label_conflict"] <= 2:
        numeric_status = "needs conflict-matching fix; unit/label-conflict variant is the usable form"
    else:
        numeric_status = "needs conflict-matching fix"

    id_status = "DROP" if id_either > 0.02 else "KEEP"
    return {
        "numeric_status": numeric_status,
        "id_status": id_status,
        "context_forward_fpr": ctx_fwd,
        "context_reverse_fpr": ctx_rev,
        "context_stl_fpr": ctx_stl,
        "number_forward": num_fwd,
        "number_stl": num_stl,
        "number_unit_label": num_ulc,
        "id_either_fpr": 100 * id_either,
    }


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


def _pct(x: float, digits: int = 1) -> str:
    return f"{100 * x:.{digits}f}%" if math.isfinite(x) else "—"


def _pp(x: float) -> str:
    return f"{x:+.2f}" if math.isfinite(x) else "—"


def render_report(
    *,
    pool_size: int,
    n_queries: int,
    parity: Sequence[Mapping[str, Any]],
    gate: Mapping[str, Any],
    flag_rows: Sequence[Mapping[str, Any]],
    id_summary: Sequence[Mapping[str, Any]],
    id_samples: Sequence[Mapping[str, Any]],
    verdict: Mapping[str, Any],
    splits_fp: str,
) -> str:
    L: list[str] = []
    A = L.append
    A("# Bi-encoder close-out checks")
    A("")
    A("Frozen raw Harrier + production 256-bit PCA-ITQ for Step-1 retrieval. Numeric features are evaluated as **Step-4 verification signals**, not as a Step-1/2 ranking penalty. No model was trained. Cached vectors only.")
    A("")
    A(f"- Pool: {pool_size:,} claims (pilot sources + {STEP1_CORPUS_SIZE:,} `claims.csv` distractors, seed {DEFAULT_SEED}).")
    A(f"- Queries: {n_queries:,} Consensus paraphrases and Conflict variants.")
    A(f"- Splits: `{SPLITS_VERSION}` fingerprint `{splits_fp}`.")
    A(f"- ITQ: read-only `{PRODUCTION_ITQ.name}`, bits `((X - c) @ W) > 0` in float32.")
    A("- Hamming ranks: **inclusive** = items strictly closer than the true source (ties do not inflate R@k); **pessimistic** = inclusive + every other item at the same Hamming distance. Source-row order is not used.")
    A("- The 0.917 / 0.989 / 0.999 figures in `pca_itq.py` are Hamming recall of *exact-cosine neighbours* on the fit hold-out. This check is paraphrase / mutation R@k on the Stage 1 pool.")
    A("")
    A("## Check 1 — 256-bit Hamming vs 1024-d cosine retrieval")
    A("")
    A("| query set | n | cosine R@1 | Hamming incl. R@1 | cosine R@100 | Hamming incl. R@100 | cosine R@1000 | Hamming incl. R@1000 | Δ pp incl. @1000 | Hamming pess. R@1000 | Δ pp pess. @1000 | queries with a Hamming tie |")
    A("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in parity:
        A(
            f"| `{r['query_set']}` | {r['n_queries']} | "
            f"{_pct(r['exact_1024d_cosine_R@1'])} | {_pct(r['prod_256bit_hamming_inclusive_R@1'])} | "
            f"{_pct(r['exact_1024d_cosine_R@100'])} | {_pct(r['prod_256bit_hamming_inclusive_R@100'])} | "
            f"{_pct(r['exact_1024d_cosine_R@1000'])} | {_pct(r['prod_256bit_hamming_inclusive_R@1000'])} | "
            f"{_pp(r['diff_pp_inclusive_R@1000'])} | {_pct(r['prod_256bit_hamming_pessimistic_R@1000'])} | "
            f"{_pp(r['diff_pp_pessimistic_R@1000'])} | {r['n_queries_with_hamming_tie']} |"
        )
    A("")
    drops = ", ".join(f"{k} {v:+.2f} pp" for k, v in gate["drops_pp"].items())
    A(f"**Gate (inclusive R@1000, context and Number, tolerance {gate['tolerance_pp']:.1f} pp):** `{gate['status']}` (worst drop {gate['worst_drop_pp']:+.2f} pp; {drops}).")
    if gate["status"] == "KEEP":
        A("PCA-ITQ stays the Step-1 index. Do not start a 1024-d ANN project on the back of this check.")
    else:
        A("Hamming recall on a wording slice dropped more than 1 pp versus exact cosine. Next evaluation, if any, is direct 1024-d ANN in Milvus (HNSW/SQ8), not a new binary hash.")
    A("")
    A("## Check 2 — bidirectional numeric flags")
    A("")
    A("Forward = stored source (min/core) → incoming candidate. Reverse = stored candidate → incoming source. `shorter_to_longer` always treats the shorter text as the stored claim. `unit_label_conflict` is eval-only (shared known unit/label with a different value, or a comparator flip); the parser itself is unchanged.")
    A("")
    A("| slice | label | n | symmetric | forward_asym | reverse_asym | shorter_to_longer_asym | unit_label_conflict |")
    A("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in flag_rows:
        A(
            f"| {r['slice']} | {r['label']} | {r['n_pairs']} | "
            f"{_pct(r['symmetric'])} | {_pct(r['forward_asym'])} | {_pct(r['reverse_asym'])} | "
            f"{_pct(r['shorter_to_longer_asym'])} | {_pct(r['unit_label_conflict'])} |"
        )
    A("")
    A("On paraphrase rows a flag is a false positive. On contradiction rows it is a detection.")
    A("")
    A("### `id_src_mismatch` (both directions, paraphrases)")
    A("")
    A("| slice | n | forward FPR | reverse FPR | either FPR |")
    A("| --- | ---: | ---: | ---: | ---: |")
    for r in id_summary:
        A(f"| {r['slice']} | {r['n_pairs']} | {_pct(r['id_src_mismatch_forward_fpr'])} | {_pct(r['id_src_mismatch_reverse_fpr'])} | {_pct(r['id_src_mismatch_either_fpr'])} |")
    A("")
    if id_samples:
        A(f"Sample false positives ({len(id_samples)}; texts truncated in this table, full strings in `id_mismatch_false_positives.csv`):")
        A("")
        A("| # | kind | dir | fwd | rev | source IDs | candidate IDs | source (120 chars) | candidate (120 chars) |")
        A("| ---: | --- | --- | ---: | ---: | --- | --- | --- | --- |")
        for s in id_samples:
            A(
                f"| {s['rank']} | {s['kind']} | {s['direction']} | {s['id_src_mismatch_forward']:.2f} | "
                f"{s['id_src_mismatch_reverse']:.2f} | `{s['source_ids'][:40]}` | `{s['candidate_ids'][:40]}` | "
                f"{s['source_text'][:120].replace('|', '/')} | {s['candidate_text'][:120].replace('|', '/')} |"
            )
        A("")
    else:
        A("No paraphrase fired `id_src_mismatch` in either direction.")
        A("")
    A("## Check 4 — Step 3/4 and extraction handoff (read-only)")
    A("")
    A("The production claim matcher is **not** `semantic_match` → reranker → NLI. Link and Label are the FN_final_Exp pair:")
    A("")
    A("1. **Step 4 (`matcher_label`).** `services/cpu/matcher_label/matcher_label_worker.py` calls `shared/libs/claim_matcher/steps.py` `label`. Each matched pair is one Haiku call (`MATCHER_LABEL_MODEL`, adaptive thinking). Inputs: reference claim + sentence/neighbours/section/title/abstract + paper lookup sentences, and the target with its context. Output: `gate` (`same_finding` / `no_match`), `changes[]` (`variable`, `reference`, `target`), `primary` by taxonomy precedence (attribution > direction > significance > causal > hedge > scope > number). **Cleanest place for `numeric_features.py`:** compute `pair_features(reference_text, target_text)` (and `shorter_to_longer` if the stored claim may be the long one) in the label worker and pass the flags into `prompts.label_user` as auxiliary verification, or as a deterministic `number`/`significance` hint after the model returns. Do **not** subtract them in `matcher_search` / fingerprint / Step-1 Hamming.")
    A("2. **Error breakdown on the six unsolved slices.** `python scripts/claim_matcher/run_matcher.py full` on `s3://facttrace-matcher-testset-us-east-1/pilot/` writes `matcher-report/<run_id>/results.jsonl`. Slice by `meta.label` (`certainty_mutation`, `scope_mutation`, `causal_mutation`, `attribution_mutation`, `direction_mutation`) and by `meta.version` (`min` vs `ctx`) for the context-vs-min cell. Scores are `label_accuracy` / `strict_accuracy` / link R@k in `testset.py`. Tests: `tests/test_claim_matcher_lib.py`, `tests/test_claim_matcher_services.py`. Taxonomy: `shared/libs/claim_matcher/TAXONOMY.md`.")
    A("3. **Upstream `respectively` / multi-value splits.** Not in Prod service code. Claims come from the pinned `claim-extraction` wheel (`vendor/claim_workflow/`, `CLAIM_WORKFLOW_COMMIT`, run as `claim-workflow extract --sentences` by `services/cpu/claim_workflow/`). The Haiku claim agent decomposes one evidence unit into several claims and can keep only one of the paired values. Collisions 1, 2, 3, 4, 5, 7 in `docs/collisions_and_near_neighbors.md` are that failure (Pair 1 and 5 mis-assign a value; 2, 4, 7 split two values from one sentence; 3 keeps one of two p-values). The next extraction PR belongs in that package, not in a FactTrace-Prod worker.")
    A("")
    A("## Go / No-Go sign-off")
    A("")
    A(f"1. `PCA-ITQ status`: **{gate['status']}**" + (" — keep production 256-bit Hamming for Step 1." if gate["status"] == "KEEP" else " — FLAG for 1024-d ANN (HNSW/SQ8); do not invent a new hash."))
    A(f"2. `numeric_features.py status`: **{verdict['numeric_status']}**; `id_src_mismatch` **{verdict['id_status']}** (either-direction paraphrase FPR {verdict['id_either_fpr']:.1f}%).")
    A("3. `Recommended next PR`: `shared/libs/claim_matcher/steps.py` / `prompts.label_user` (pass numeric flags into Label as verification, not a retrieval penalty). Parallel extraction work: `respectively` / multi-value decomposition in the pinned `claim-extraction` package (`vendor/claim_workflow/`).")
    A("")
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------


def build_pool(groups: Sequence[ClaimGroup], data_dir: Path, *, corpus_size: int, seed: int) -> tuple[np.ndarray, list[tuple[str, str, int]], dict[str, np.ndarray]]:
    """Pilot-source vectors from the raw Harrier cache; distractors from stored production embeddings."""
    cache = data_dir / "harrier_cache"
    texts = collect_unique_texts(groups)
    raw = load_harrier_cached_vectors(texts, cache, None)
    if raw is None:
        raise FileNotFoundError(f"Raw Harrier cache in {cache} is missing pilot texts; will not re-encode.")
    row_index = load_embedding_row_index(data_dir / "embeddings_ids.csv")
    corpus_ids, _ = load_corpus_slice(
        data_dir / "claims.csv", size=corpus_size, seed=seed, exclude_texts=set(texts), allowed_ids=row_index
    )
    sources = list(dict.fromkeys(g.source_text for g in groups))
    pool_index = {t: i for i, t in enumerate(sources)}
    queries = retrieval_queries(groups, pool_index)
    distract = load_stored_rows(data_dir / "embeddings.npy", row_index, corpus_ids)
    pool = np.concatenate([np.stack([raw[t] for t in sources]), distract]).astype(np.float32, copy=False)
    return pool, queries, raw


def run(ns: argparse.Namespace) -> dict[str, Any]:
    data_dir = Path(ns.data_dir)
    dataset = ns.dataset or str(data_dir / "pilot_stage")
    groups = load_claim_groups(dataset, dataset_format="pilot_csv", max_groups=ns.max_groups or None)
    splits = load_splits(ns.splits_dir)
    table = build_pair_table(groups, splits)
    LOG.info("Pilot: %d groups, %d pairs", len(groups), len(table))

    pool, queries, raw = build_pool(groups, data_dir, corpus_size=ns.corpus_size, seed=ns.seed)
    q_sets = [q[0] for q in queries]
    q_vecs = np.stack([raw[q[1]] for q in queries]).astype(np.float32, copy=False)
    true_idx = np.array([q[2] for q in queries], dtype=np.int64)
    LOG.info("Pool %d x %d, %d queries — cosine ranks", *pool.shape, len(queries))
    cosine_ranks = true_source_ranks(q_vecs, pool, true_idx, device=ns.device)

    c, W = load_itq_params(Path(ns.itq_params))
    LOG.info("Projecting pool and queries through production PCA-ITQ (%s)", ns.itq_params)
    pool_bits = project_itq_bits(pool, c, W)
    query_bits = project_itq_bits(q_vecs, c, W)
    h_inc, h_pes, n_ties = hamming_ranks(query_bits, pool_bits, true_idx, chunk=ns.hamming_chunk)
    parity = parity_table(q_sets, cosine_ranks, h_inc, h_pes, n_ties, len(pool))
    gate = gate_call(parity)
    LOG.info("PCA-ITQ gate: %s (worst drop %+0.2f pp)", gate["status"], gate["worst_drop_pp"])

    LOG.info("Numeric orientations on %d pairs", len(table))
    flags = {k: np.empty(len(table), dtype=np.float64) for k in (
        "symmetric", "forward_asym", "reverse_asym", "shorter_to_longer_asym", "unit_label_conflict",
        "id_src_mismatch_forward", "id_src_mismatch_reverse",
        "id_src_mismatch_forward_value", "id_src_mismatch_reverse_value",
    )}
    for i, (src, cand) in enumerate(zip(table.source_text, table.cand_text)):
        o = pair_orientations(src, cand)
        for k, v in o.items():
            flags[k][i] = v
        if i and i % 4000 == 0:
            LOG.info("numeric pairs %d / %d", i, len(table))
    flag_rows = numeric_table(table, flags)
    id_summary, id_samples = id_mismatch_rows(table, flags)
    verdict = numeric_verdict(flag_rows, id_summary)

    manifest = {}
    man_path = Path(ns.splits_dir) / "manifest.json"
    if man_path.exists():
        manifest = json.loads(man_path.read_text())
    report = render_report(
        pool_size=len(pool),
        n_queries=len(queries),
        parity=parity,
        gate=gate,
        flag_rows=flag_rows,
        id_summary=id_summary,
        id_samples=id_samples,
        verdict=verdict,
        splits_fp=manifest.get("fingerprint", ""),
    )
    return {
        "parity": parity,
        "gate": gate,
        "flag_rows": flag_rows,
        "id_summary": id_summary,
        "id_samples": id_samples,
        "verdict": verdict,
        "report": report,
        "config": {
            "n_groups": len(groups),
            "n_pairs": len(table),
            "n_queries": len(queries),
            "pool_size": len(pool),
            "splits_fingerprint": manifest.get("fingerprint", ""),
            "itq_params": str(ns.itq_params),
            "seed": ns.seed,
            "corpus_size": ns.corpus_size,
            "gate": gate,
            "verdict": verdict,
        },
    }


def write_outputs(res: Mapping[str, Any], out_dir: Path) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "parity": write_csv(out_dir / "retrieval_parity.csv", res["parity"]),
        "numeric": write_csv(out_dir / "numeric_bidirectional.csv", res["flag_rows"]),
        "id_summary": write_csv(out_dir / "id_mismatch_summary.csv", res["id_summary"]),
        "id_fp": write_csv(out_dir / "id_mismatch_false_positives.csv", res["id_samples"]),
        "config": out_dir / "run_config.json",
        "report": out_dir / "CLOSEOUT_CHECKS_REPORT.md",
    }
    paths["config"].write_text(json.dumps(res["config"], indent=2, default=str) + "\n")
    paths["report"].write_text(res["report"])
    LOG.info("Wrote %s", paths["report"])
    return paths


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", default=str(_default_local_dir()))
    p.add_argument("--dataset", default=None, help="Pilot CSV directory (default: <data-dir>/pilot_stage).")
    p.add_argument("--splits-dir", default=str(RESULTS_DIR / "splits"))
    p.add_argument("--output-dir", default=str(CLOSEOUT_DIR))
    p.add_argument("--itq-params", default=str(PRODUCTION_ITQ))
    p.add_argument("--corpus-size", type=int, default=STEP1_CORPUS_SIZE)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--device", default=None)
    p.add_argument("--hamming-chunk", type=int, default=64)
    p.add_argument("--max-groups", type=int, default=0)
    ns = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    res = run(ns)
    write_outputs(res, Path(ns.output_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
