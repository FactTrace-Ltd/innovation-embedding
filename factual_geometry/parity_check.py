"""Parity check: local Harrier encoder + production PCA-ITQ vs stored pilot artifacts.

Run before any experiment. Two independent checks on a random sample of pilot reference claims:

1. **Encoder parity**: re-encode ``claim_text`` from the scalability ``claims.csv`` with the local
   ``HarrierEncoder`` (no prompt, as in production) and compare to the stored row in ``embeddings.npy``
   (row located via ``embeddings_ids.csv``). Reports cosine similarity.
2. **Fingerprint parity**: (a) production ``PCAITQ`` on the *stored* vectors must reproduce the stored
   ``fingerprints.csv`` hex codes; (b) production ``PCAITQ`` on the *re-encoded* vectors should too.
   (a) isolates the fingerprint code path; (b) measures the full encoder + fingerprint chain.

Nothing is written outside ``--output-dir``. The production ``pca_itq_params.npz`` is read only.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from services.cpu.fingerprint.pca_itq import PCAITQ  # noqa: E402

from .encoder import HarrierEncoder  # noqa: E402

# Pass criteria. Chosen before running; both are reported regardless of pass/fail.
MIN_COSINE_P01 = 0.999  # 1st percentile cosine between re-encoded and stored vectors
MIN_FP_EXACT_RATE = 0.99  # share of claims whose 256-bit code matches the stored hex exactly


def _load_ids(path: Path) -> dict[str, int]:
    with path.open(newline="") as f:
        reader = csv.reader(f)
        next(reader)  # header: row,claim_id
        return {row[1]: int(row[0]) for row in reader}


def _sample_claim_rows(path: Path, n: int, seed: int) -> list[dict[str, str]]:
    """Sample ``n`` unique ``(claim_id, claim_text)`` rows from the scalability ``claims.csv``.

    That file is the production claim set whose vectors are in ``embeddings.npy``. The reference
    claims in ``reference_claims.csv`` use a different ID space and do not join to the matrix.
    """
    seen: dict[str, str] = {}
    with path.open(newline="") as f:
        for r in csv.DictReader(f):
            cid, text = r["claim_id"], (r.get("claim_text") or "")
            if text.strip() and cid not in seen:
                seen[cid] = text
    items = sorted(seen.items())
    picked = random.Random(seed).sample(items, min(n, len(items)))
    return [{"claim_id": cid, "claim_text": text} for cid, text in picked]


def _load_fingerprints(path: Path, wanted: set[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    with path.open(newline="") as f:
        for r in csv.DictReader(f):
            if r["claim_id"] in wanted:
                out[r["claim_id"]] = r["fingerprint"]
    return out


def _hamming_hex(a: str, b: str) -> int:
    return int(bin(int(a, 16) ^ int(b, 16)).count("1"))


def run_parity_check(
    *,
    claims: Path,
    embeddings_ids: Path,
    embeddings: Path,
    fingerprints: Path,
    output_dir: Path,
    n: int = 200,
    seed: int = 42,
    device: str | None = None,
    dtype: str = "auto",
    batch_size: int = 32,
    cache_dir: Path | None = None,
    encoder: Any | None = None,
) -> dict[str, Any]:
    sample = _sample_claim_rows(claims, n, seed)
    claim_ids = [r["claim_id"] for r in sample]
    texts = [r["claim_text"] for r in sample]

    id_to_row = _load_ids(embeddings_ids)
    missing = [c for c in claim_ids if c not in id_to_row]
    if missing:
        raise ValueError(f"{len(missing)} sampled claim_ids not in {embeddings_ids}")
    rows = np.asarray([id_to_row[c] for c in claim_ids], dtype=np.int64)

    mm = np.load(embeddings, mmap_mode="r", allow_pickle=False)
    raw_stored = np.asarray(mm[rows], dtype=np.float32)  # exactly what production fingerprinted
    stored = raw_stored / np.maximum(np.linalg.norm(raw_stored, axis=1, keepdims=True), 1e-12)

    stored_fp_map = _load_fingerprints(fingerprints, set(claim_ids))
    stored_fp = [stored_fp_map[c] for c in claim_ids]

    enc = encoder or HarrierEncoder(device=device, dtype=dtype, batch_size=batch_size, cache_dir=cache_dir)
    fresh = np.asarray(enc.encode(texts), dtype=np.float32)

    cos = np.sum(stored * fresh, axis=1)
    pca = PCAITQ(hash_size=256, seed=42)
    fp_stored_vec = pca.fp_hex(raw_stored)
    fp_fresh_vec = pca.fp_hex(fresh)

    stored_path_exact = [a == b for a, b in zip(fp_stored_vec, stored_fp)]
    fresh_exact = [a == b for a, b in zip(fp_fresh_vec, stored_fp)]
    fresh_hamming = [_hamming_hex(a, b) for a, b in zip(fp_fresh_vec, stored_fp)]

    p01 = float(np.percentile(cos, 1))
    fp_exact_rate = float(np.mean(fresh_exact))
    report: dict[str, Any] = {
        "n": len(sample),
        "seed": seed,
        "encoder": {"device": device or "auto", "dtype": dtype, "batch_size": batch_size},
        "cosine": {
            "min": float(cos.min()),
            "p01": p01,
            "median": float(np.median(cos)),
            "max": float(cos.max()),
        },
        "fingerprint_stored_vectors_exact_rate": float(np.mean(stored_path_exact)),
        "fingerprint_reencoded_exact_rate": fp_exact_rate,
        "fingerprint_reencoded_hamming": {
            "mean": float(np.mean(fresh_hamming)),
            "max": int(np.max(fresh_hamming)),
        },
        "criteria": {
            "min_cosine_p01": MIN_COSINE_P01,
            "min_fp_exact_rate": MIN_FP_EXACT_RATE,
        },
        "pass_encoder": p01 >= MIN_COSINE_P01,
        "pass_fingerprint": fp_exact_rate >= MIN_FP_EXACT_RATE,
        "worst_cases": [
            {
                "claim_id": claim_ids[i],
                "cosine": float(cos[i]),
                "hamming_vs_stored": fresh_hamming[i],
                "claim_text": texts[i][:200],
            }
            for i in np.argsort(cos)[:5].tolist()
        ],
    }
    report["pass"] = bool(report["pass_encoder"] and report["pass_fingerprint"] and
                          report["fingerprint_stored_vectors_exact_rate"] >= 0.999)

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "parity.json").write_text(json.dumps(report, indent=2))
    return report


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--claims", type=Path, required=True, help="Scalability claims.csv (claim_id, claim_text)")
    p.add_argument("--embeddings-ids", type=Path, required=True)
    p.add_argument("--embeddings", type=Path, required=True)
    p.add_argument("--fingerprints", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default=None)
    p.add_argument("--dtype", default="auto")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--cache-dir", type=Path, default=None)
    args = p.parse_args(argv)

    report = run_parity_check(
        claims=args.claims,
        embeddings_ids=args.embeddings_ids,
        embeddings=args.embeddings,
        fingerprints=args.fingerprints,
        output_dir=args.output_dir,
        n=args.n,
        seed=args.seed,
        device=args.device,
        dtype=args.dtype,
        batch_size=args.batch_size,
        cache_dir=args.cache_dir,
    )
    print(json.dumps({k: report[k] for k in (
        "n", "cosine", "fingerprint_stored_vectors_exact_rate",
        "fingerprint_reencoded_exact_rate", "fingerprint_reencoded_hamming", "pass")}, indent=2))
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
