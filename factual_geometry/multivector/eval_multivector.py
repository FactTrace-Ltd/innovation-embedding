"""Zero-shot multi-vector alignment on the pilot, FOF-Bench, collisions, and neighbors.

No probe is fit on pilot labels. Distances are order-invariant. Token tensors are
not written to disk. FOF-Bench scores flush every 100 triplets.

Usage (from the FactTrace-Prod repo root)::

    PYTHONPATH=$(pwd) FG_DATA_DIR=/home/ubuntu/data/factual_geometry \\
        .venv/bin/python -m experiments.factual_geometry.multivector.eval_multivector
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "4")

import argparse
import csv
import gc
import json
import logging
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from experiments.factual_geometry.fof.eval_fof_benchmark import (
    CONTRADICTION_SENSITIVE_PROMPT,
    load_collision_pairs,
    load_harrier_cached_vectors,
    write_csv,
)
from experiments.factual_geometry.loaders import _default_local_dir, load_claim_groups
from experiments.factual_geometry.metrics import roc_auc
from experiments.factual_geometry.paths import DOCS_DIR, FIXTURES_DIR, PACKAGE_ROOT, SPLITS_DIR
from experiments.factual_geometry.semantic_audit.lexical import trigger_present
from experiments.factual_geometry.semantic_geometry.scoring import (
    collision_separation,
    mask_metrics,
    mean_std,
    slice_masks,
)
from experiments.factual_geometry.step2.data import build_pair_table, pair_cosine
from experiments.factual_geometry.step2.splits import (
    DEFAULT_SEED,
    FOF_BENCH_DATASET,
    FOF_BENCH_PER_SOURCE,
    FOF_BENCH_REVISION,
    FOF_BENCH_SOURCES,
    load_splits,
)

from .align import containment_distance, jaccard_distance
from .token_align import (
    CONTRADICTION_SENSITIVE_PROMPT as LOCAL_PROMPT,
    LAYERS,
    assert_prefix_probes,
    background_means,
    config_names,
    content_word_set,
    encode_pack,
    encode_records,
    instruction_prefix_ids,
    load_backbone,
    release_model,
    score_record_pair,
    score_text_pairs,
)
from .token_align import anisotropy as anisotropy_rows

LOG = logging.getLogger("multivector.eval")
RESULTS = PACKAGE_ROOT / "results" / "multivector"
AUDIT = PACKAGE_ROOT / "results" / "semantic_audit"
PRIMARY = {
    "encoder": "prompted",
    "layer": 27,
    "token_set": "content",
    "grain": "word",
    "direction": "shorter_to_longer",
    "agg": "p5",
    "center": 0,
}
ENCODERS = {"raw": None, "prompted": LOCAL_PROMPT}
FOLD_SLICES = (
    "all",
    "surface",
    "context",
    "matched_min",
    "matched_ctx",
    "surface_vs_ctx",
    "context_vs_min",
)


def load_fof_bench(per_source: int, seed: int) -> list[dict[str, str]]:
    """Scientific FOF-Bench slice. Malformed non-text rows are dropped before sampling."""
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(FOF_BENCH_DATASET, "test.jsonl", repo_type="dataset", revision=FOF_BENCH_REVISION)
    by_source: dict[str, list[dict[str, str]]] = {source: [] for source in FOF_BENCH_SOURCES}
    malformed = 0
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row.get("source") not in by_source:
                continue
            if not all(isinstance(row.get(key), str) and row[key].strip() for key in ("anchor", "positive", "negative")):
                malformed += 1
                continue
            by_source[row["source"]].append(row)
    if malformed:
        LOG.info("FOF-Bench dropped %d malformed rows", malformed)
    rng = np.random.RandomState(seed)
    out: list[dict[str, str]] = []
    for source in FOF_BENCH_SOURCES:
        rows = by_source[source]
        keep = sorted(rng.choice(len(rows), min(per_source, len(rows)), replace=False).tolist())
        out.extend(rows[i] for i in keep)
    return out


def _subset_fof(rows: Sequence[Mapping[str, str]], limit: int) -> list[dict[str, str]]:
    if limit <= 0 or limit >= len(rows):
        return [dict(row) for row in rows]
    per = max(1, limit // 2)
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["source"])].append(dict(row))
    kept: list[dict[str, str]] = []
    for source in FOF_BENCH_SOURCES:
        kept.extend(grouped[source][:per])
    return kept[:limit]


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _triggers(path: Path) -> dict[tuple[str, int], list[str]]:
    grouped: dict[tuple[str, int], list[tuple[int, str]]] = defaultdict(list)
    for row in _read_csv(path):
        if row.get("source") != "tfidf" or int(row["rank"]) > 10:
            continue
        grouped[(row["slice"], int(row["fold"]))].append((int(row["rank"]), row["ngram"]))
    return {key: [term for _rank, term in sorted(items)] for key, items in grouped.items()}


def _present_mask(text_a: Sequence[str], text_b: Sequence[str], terms: Sequence[str]) -> np.ndarray:
    """Same analyzer and ``trigger_present`` helper as the semantic audit."""
    from sklearn.feature_extraction.text import CountVectorizer

    if not terms:
        return np.zeros(len(text_a), dtype=bool)
    vectorizer = CountVectorizer(
        lowercase=True,
        token_pattern=r"(?u)\b\w+\b",
        ngram_range=(1, 2),
        vocabulary={term: i for i, term in enumerate(dict.fromkeys(terms))},
    )
    diff = (vectorizer.transform(list(text_a)) - vectorizer.transform(list(text_b))).tocsr()
    diff.data = np.abs(diff.data)
    diff.eliminate_zeros()
    return trigger_present(diff, range(len(vectorizer.vocabulary_)))


def _column(names: Sequence[Mapping[str, Any]], **wanted: Any) -> int:
    for index, name in enumerate(names):
        if all(name[key] == value for key, value in wanted.items()):
            return index
    raise KeyError(wanted)


def _finite_metrics(group_idx, sim, y, mask) -> dict[str, float | int]:
    scored = np.asarray(mask, dtype=bool) & np.isfinite(sim)
    return mask_metrics(group_idx, sim, y, scored)


def _fold_auc(group_idx, fold, sim, y, mask) -> tuple[float, float]:
    values = []
    for held in range(5):
        scored = np.asarray(mask, dtype=bool) & np.isfinite(sim) & (fold == held)
        values.append(_finite_metrics(group_idx, sim, y, scored)["roc_auc"])
    return mean_std(values)


def _string_scores(text_a: Sequence[str], text_b: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    jaccard = np.empty(len(text_a), dtype=np.float32)
    contain = np.empty(len(text_a), dtype=np.float32)
    for i, (left, right) in enumerate(zip(text_a, text_b)):
        a, b = content_word_set(left), content_word_set(right)
        jaccard[i] = jaccard_distance(a, b)
        contain[i] = containment_distance(a, b)
    return jaccard, contain


def _vram() -> dict[str, float]:
    try:
        import torch

        if not torch.cuda.is_available():
            return {"peak_mib": 0.0, "free_mib": 0.0}
        free, total = torch.cuda.mem_get_info()
        return {
            "peak_mib": float(torch.cuda.max_memory_allocated() / (1024**2)),
            "free_mib": float(free / (1024**2)),
            "total_mib": float(total / (1024**2)),
        }
    except ImportError:
        return {"peak_mib": 0.0}


def _save_memmap(path: Path, shape: tuple[int, ...]) -> np.ndarray:
    path.parent.mkdir(parents=True, exist_ok=True)
    return np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=shape)


def _open_memmap(path: Path) -> np.ndarray:
    return np.load(path, mmap_mode="r+")


def run_fof(model, tokenizer, triplets, prompt, layers, center_layers, centers, out: Path, encoder: str) -> np.ndarray:
    path = out / f"fof_{encoder}.npy"
    done_path = out / f"fof_done_{encoder}.npy"
    names = config_names(layers, center_layers)
    shape = (len(triplets), len(names), 2)
    if path.exists() and done_path.exists():
        scores = _open_memmap(path)
        done = np.load(done_path)
        if scores.shape != shape or done.shape != (len(triplets),):
            scores = _save_memmap(path, shape)
            done = np.zeros(len(triplets), dtype=bool)
    else:
        scores = _save_memmap(path, shape)
        done = np.zeros(len(triplets), dtype=bool)
    pending = np.flatnonzero(~done)
    LOG.info("FOF %s: %d/%d triplets remaining", encoder, pending.size, len(triplets))
    since = 0
    started = time.perf_counter()
    n_tokens = 0
    for index in pending:
        row = triplets[int(index)]
        texts = [row["anchor"], row["positive"], row["negative"]]
        records, stats = encode_records(model, tokenizer, texts, prompt, layers)
        n_tokens += int(stats["n_tokens"])
        by_text = {text: record for text, record in zip(texts, records)}
        scores[int(index), :, 0] = score_record_pair(by_text[texts[0]], by_text[texts[1]], layers, center_layers, centers)
        scores[int(index), :, 1] = score_record_pair(by_text[texts[0]], by_text[texts[2]], layers, center_layers, centers)
        done[int(index)] = True
        since += 1
        del records
        if since >= 100:
            scores.flush()
            np.save(done_path, done)
            LOG.info("FOF %s flushed %d/%d", encoder, int(done.sum()), len(triplets))
            since = 0
    scores.flush()
    np.save(done_path, done)
    elapsed = max(time.perf_counter() - started, 1e-6)
    LOG.info(
        "FOF %s done in %.1fs, %.0f claim-tokens/s on the resumed pass",
        encoder,
        elapsed,
        n_tokens / elapsed,
    )
    return np.array(scores), {"seconds": elapsed, "tokens": n_tokens, "tokens_per_sec": n_tokens / elapsed}


def _encode_score(model, tokenizer, texts, prompt, layers, ia, ib, center_layers, centers):
    try:
        pack, stats = encode_pack(model, tokenizer, texts, prompt, layers)
        scores, ties = score_text_pairs(pack, ia, ib, center_layers, centers)
        mean_tokens = float(pack.token_counts.mean()) if pack.token_counts.size else 0.0
        del pack
        gc.collect()
        return scores, ties, stats, mean_tokens
    except MemoryError:
        LOG.warning("full pack exceeds RAM headroom; encoding one layer at a time")
    names = config_names(layers, center_layers)
    out = np.empty((len(ia), len(names)), dtype=np.float32)
    ties: dict[tuple[str, str], float] = {}
    stats = {"n_texts": len(texts), "n_tokens": 0, "truncated": 0, "prefix_exact": 0, "seconds": 0.0}
    mean_tokens = 0.0
    for layer in layers:
        pack, part_stats = encode_pack(model, tokenizer, texts, prompt, (layer,))
        part, part_ties = score_text_pairs(pack, ia, ib, center_layers & {layer}, centers)
        cols = [i for i, name in enumerate(names) if int(name["layer"]) == int(layer)]
        out[:, cols] = part
        ties.update(part_ties)
        stats["n_tokens"] = int(part_stats["n_tokens"])
        stats["truncated"] = int(part_stats["truncated"])
        stats["prefix_exact"] = int(part_stats["prefix_exact"])
        stats["seconds"] += float(part_stats["seconds"])
        mean_tokens = float(pack.token_counts.mean())
        del pack
        gc.collect()
    stats["tokens_per_sec"] = stats["n_tokens"] / max(stats["seconds"], 1e-6)
    return out, ties, stats, mean_tokens


def _anisotropy_and_neighbors(model, tokenizer, rows, prompt, layers):
    texts = list(dict.fromkeys([row["text_a"] for row in rows] + [row["text_b"] for row in rows]))
    index = {text: i for i, text in enumerate(texts)}
    ia = np.array([index[row["text_a"]] for row in rows], dtype=np.int64)
    ib = np.array([index[row["text_b"]] for row in rows], dtype=np.int64)
    pack, stats = encode_pack(model, tokenizer, texts, prompt, layers)
    measured = anisotropy_rows(pack)
    center_layers = {int(row["layer"]) for row in measured if math.isfinite(row["p50"]) and row["p50"] > 0.5}
    centers = background_means(pack, sorted(center_layers))
    LOG.info("anisotropy center layers: %s", sorted(center_layers) or "none")
    for row in measured:
        LOG.info("anisotropy layer %s mean %.3f p50 %.3f p95 %.3f", row["layer"], row["mean"], row["p50"], row["p95"])
    started = time.perf_counter()
    scores, _ties = score_text_pairs(pack, ia, ib, center_layers, centers)
    elapsed = time.perf_counter() - started
    del pack
    gc.collect()
    return scores, measured, center_layers, centers, stats, elapsed, texts


def _pair_index(texts: Sequence[str]) -> dict[str, int]:
    return {text: i for i, text in enumerate(texts)}


def run_encoder(encoder, table, neighbor_rows, collisions, triplets, out: Path, data_dir: Path) -> dict[str, Any]:
    prompt = ENCODERS[encoder]
    if LOCAL_PROMPT != CONTRADICTION_SENSITIVE_PROMPT:
        raise RuntimeError("local contradiction prompt drifted from the benchmark prompt")
    import torch

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    model, tokenizer, impl = load_backbone()
    if prompt:
        assert_prefix_probes(tokenizer, instruction_prefix_ids(tokenizer))
    neighbor_scores, aniso, center_layers, centers, neighbor_stats, neighbor_score_s, _texts = _anisotropy_and_neighbors(
        model, tokenizer, neighbor_rows, prompt, LAYERS
    )
    np.save(out / f"neighbors_{encoder}.npy", neighbor_scores)
    write_csv(out / f"anisotropy_{encoder}.csv", [{**row, "encoder": encoder} for row in aniso])
    if centers:
        np.savez(out / f"centers_{encoder}.npz", **{str(key): value for key, value in centers.items()})
    names = config_names(LAYERS, center_layers)
    (out / f"configs_{encoder}.json").write_text(json.dumps(names), encoding="utf-8")
    texts = table.texts()
    lookup = _pair_index(texts)
    ia = np.array([lookup[text] for text in table.source_text], dtype=np.int64)
    ib = np.array([lookup[text] for text in table.cand_text], dtype=np.int64)
    pilot_path = out / f"pilot_{encoder}.npy"
    meta_path = out / f"pilot_meta_{encoder}.json"
    meta = {"n_pairs": len(table), "n_configs": len(names), "center_layers": sorted(center_layers), "encoder": encoder}
    if pilot_path.exists() and meta_path.exists() and json.loads(meta_path.read_text()) == meta:
        LOG.info("reusing pilot scores %s", pilot_path.name)
        pilot_scores = np.load(pilot_path)
        ties, pilot_stats, mean_tokens, score_seconds = {}, {}, 0.0, 0.0
    else:
        started = time.perf_counter()
        pilot_scores, ties, pilot_stats, mean_tokens = _encode_score(
            model, tokenizer, texts, prompt, LAYERS, ia, ib, center_layers, centers
        )
        score_seconds = time.perf_counter() - started
        np.save(pilot_path, pilot_scores)
        meta_path.write_text(json.dumps(meta), encoding="utf-8")
    coll_texts = list(dict.fromkeys([row["text_a"] for row in collisions] + [row["text_b"] for row in collisions]))
    coll_index = _pair_index(coll_texts)
    coll_ia = np.array([coll_index[row["text_a"]] for row in collisions])
    coll_ib = np.array([coll_index[row["text_b"]] for row in collisions])
    coll_scores, _ties, coll_stats, _mean = _encode_score(
        model, tokenizer, coll_texts, prompt, LAYERS, coll_ia, coll_ib, center_layers, centers
    )
    np.save(out / f"collisions_{encoder}.npy", coll_scores)
    fof_scores, fof_stats = run_fof(model, tokenizer, triplets, prompt, LAYERS, center_layers, centers, out, encoder)
    runtime = {
        "encoder": encoder,
        "attn": impl,
        "mean_pilot_tokens": mean_tokens,
        "pilot_tokens_per_sec": float(pilot_stats.get("tokens_per_sec", 0.0)),
        "pilot_truncated": int(pilot_stats.get("truncated", 0)),
        "pilot_prefix_exact": int(pilot_stats.get("prefix_exact", 0)),
        "pilot_score_seconds": score_seconds,
        "pairs_per_1000_seconds": (score_seconds / max(len(table), 1)) * 1000.0,
        "neighbor_tokens_per_sec": float(neighbor_stats.get("tokens_per_sec", 0.0)),
        "neighbor_score_seconds": neighbor_score_s,
        "collision_seconds": float(coll_stats.get("seconds", 0.0)),
        "fof_seconds": fof_stats["seconds"],
        "fof_tokens_per_sec": fof_stats["tokens_per_sec"],
        "tie_content_word": ties.get(("content", "word"), math.nan),
        "tie_all_subword": ties.get(("all", "subword"), math.nan),
        **_vram(),
    }
    (out / f"runtime_{encoder}.json").write_text(json.dumps(runtime), encoding="utf-8")
    (out / f"ties_{encoder}.json").write_text(json.dumps({f"{a}|{b}": rate for (a, b), rate in ties.items()}), encoding="utf-8")
    release_model(model)
    del model
    gc.collect()
    LOG.info("released %s encoder; peak VRAM %.0f MiB", encoder, runtime.get("peak_mib", 0.0))
    return {
        "names": names,
        "pilot": pilot_scores,
        "neighbors": neighbor_scores,
        "collisions": coll_scores,
        "fof": fof_scores,
        "runtime": runtime,
        "aniso": aniso,
        "center_layers": sorted(center_layers),
    }


def _metrics_table(encoder, names, scores, table, masks) -> list[dict[str, Any]]:
    rows = []
    y = table.y
    for index, name in enumerate(names):
        sim = -scores[:, index]
        for sl, mask in masks.items():
            met = _finite_metrics(table.group_idx, sim, y, mask)
            auc_mean, auc_sd = (math.nan, math.nan)
            if sl in FOLD_SLICES:
                auc_mean, auc_sd = _fold_auc(table.group_idx, table.cv_fold, sim, y, mask)
            rows.append(
                {
                    "encoder": encoder,
                    "layer": name["layer"],
                    "token_set": name["token_set"],
                    "grain": name["grain"],
                    "direction": name["direction"],
                    "agg": name["agg"],
                    "center": name["center"],
                    "slice": sl,
                    "roc_auc": met["roc_auc"],
                    "separable_rate": met["separable_rate"],
                    "auc_mean": auc_mean,
                    "auc_sd": auc_sd,
                    "n_pos": met["n_pos"],
                    "n_neg": met["n_neg"],
                    "n_pairs": met["n_pairs"],
                }
            )
    return rows


def _fof_table(encoder, names, scores, sources: Sequence[str]) -> list[dict[str, Any]]:
    rows = []
    src = np.array(sources)
    for index, name in enumerate(names):
        pos, neg = scores[:, index, 0], scores[:, index, 1]
        for label, mask in [("all", np.ones(len(src), dtype=bool))] + [(item, src == item) for item in dict.fromkeys(src.tolist())]:
            if not mask.any():
                continue
            correct = pos[mask] < neg[mask]
            rows.append(
                {
                    "encoder": encoder,
                    **name,
                    "source": label,
                    "n": int(mask.sum()),
                    "accuracy": float(np.mean(correct)),
                    "tie_rate": float(np.mean(pos[mask] == neg[mask])),
                    "roc_auc": roc_auc(-pos[mask], -neg[mask]),
                }
            )
    return rows


def _trigger_rows(encoder, names, scores, table, present, masks, cosine) -> list[dict[str, Any]]:
    rows = []
    for spec in names:
        if spec["token_set"] != "content" or spec["grain"] != "word" or spec["direction"] != "shorter_to_longer":
            continue
        column = _column(
            names,
            **{key: spec[key] for key in ("layer", "token_set", "grain", "direction", "agg", "center")},
        )
        sim = -scores[:, column]
        for sl, base in masks.items():
            if sl not in present:
                continue
            for subset, extra in (
                ("all", base),
                ("trigger_present", base & present[sl]),
                ("trigger_absent", base & ~present[sl]),
            ):
                met = _finite_metrics(table.group_idx, sim, table.y, extra)
                rows.append(
                    {
                        "encoder": encoder,
                        "method": f"layer{spec['layer']}/{spec['agg']}",
                        "slice": sl,
                        "subset": subset,
                        "roc_auc": met["roc_auc"],
                        "n_pos": met["n_pos"],
                        "n_neg": met["n_neg"],
                        **{k: spec[k] for k in ("layer", "token_set", "grain", "direction", "agg", "center")},
                    }
                )
    for sl, base in masks.items():
        if sl not in present or cosine is None:
            continue
        for subset, extra in (
            ("all", base),
            ("trigger_present", base & present[sl]),
            ("trigger_absent", base & ~present[sl]),
        ):
            met = _finite_metrics(table.group_idx, cosine, table.y, extra)
            rows.append(
                {
                    "encoder": encoder,
                    "method": "cosine",
                    "slice": sl,
                    "subset": subset,
                    "roc_auc": met["roc_auc"],
                    "n_pos": met["n_pos"],
                    "n_neg": met["n_neg"],
                    "layer": "",
                    "token_set": "",
                    "grain": "",
                    "direction": "",
                    "agg": "",
                    "center": "",
                }
            )
    return rows


def _audit_trigger_rows() -> list[dict[str, Any]]:
    rows = []
    for row in _read_csv(AUDIT / "lexical_auc.csv"):
        if row["method"] not in ("tfidf_diff", "product/linf/r4"):
            continue
        rows.append(
            {
                "encoder": "audit",
                "method": row["method"],
                "slice": row["slice"],
                "subset": row["subset"],
                "roc_auc": float(row["roc_auc"]),
                "n_pos": int(float(row["n_pos"])),
                "n_neg": int(float(row["n_neg"])),
                "layer": "",
                "token_set": "",
                "grain": "",
                "direction": "",
                "agg": "",
                "center": "",
            }
        )
    return rows


def _collision_table(encoder, names, scores, pairs) -> list[dict[str, Any]]:
    rows = []
    wanted = [
        spec
        for spec in names
        if spec["token_set"] == "content"
        and spec["grain"] == "word"
        and spec["direction"] == "shorter_to_longer"
        and spec["agg"] in ("min", "p5", "p10", "mean")
        and spec["center"] == 0
        and spec["layer"] in LAYERS
    ]
    for spec in wanted:
        column = _column(names, **spec)
        dist = {int(pair["pair"]): float(scores[i, column]) for i, pair in enumerate(pairs)}
        summary = collision_separation(dist)
        for pair in pairs:
            pid = int(pair["pair"])
            rows.append(
                {
                    "encoder": encoder,
                    **spec,
                    "pair": pid,
                    "tag": pair.get("tag", ""),
                    "change": pair.get("change", ""),
                    "distance": dist[pid],
                    "x_of_6": summary["x_of_6"],
                    "pair6_margin": summary["pair6_margin"],
                }
            )
    return rows


def _neighbor_summary(encoder, names, scores, rows, pilot_scores, table) -> list[dict[str, Any]]:
    out = []
    specs = [
        spec
        for spec in names
        if spec["token_set"] == "content"
        and spec["grain"] == "word"
        and spec["direction"] == "shorter_to_longer"
        and spec["agg"] in ("p5", "min")
        and spec["center"] == 0
        and spec["layer"] in (0, 27)
    ]
    conflict = table.y == 0
    for spec in specs:
        column = _column(names, **spec)
        pilot_dist = pilot_scores[:, column]
        conflict_dist = pilot_dist[conflict & np.isfinite(pilot_dist)]
        t80 = float(np.percentile(conflict_dist, 20)) if conflict_dist.size else math.nan
        t90 = float(np.percentile(conflict_dist, 10)) if conflict_dist.size else math.nan
        dist = scores[:, column]
        for split in ("same_paper", "cross_paper"):
            mask = np.array([row["split"] == split for row in rows])
            values = dist[mask]
            qs = np.percentile(values, [50, 90, 95, 99]) if values.size else [math.nan] * 4
            out.append(
                {
                    "encoder": encoder,
                    **spec,
                    "split": split,
                    "n": int(mask.sum()),
                    "p50": float(qs[0]),
                    "p90": float(qs[1]),
                    "p95": float(qs[2]),
                    "p99": float(qs[3]),
                    "frac_ge_t80": float(np.mean(values >= t80)) if values.size else math.nan,
                    "frac_ge_t90": float(np.mean(values >= t90)) if values.size else math.nan,
                    "t80": t80,
                    "t90": t90,
                }
            )
    return out


def _pick(rows: Sequence[Mapping[str, Any]], **wanted):
    hits = [row for row in rows if all(row.get(key) == value for key, value in wanted.items())]
    return hits[0] if hits else None


def _fmt(value, digits=3) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "-"
    if not math.isfinite(number):
        return "-"
    return f"{number:.{digits}f}"


def _failure_mode(fof_rows, aniso) -> str:
    def fof_auc(layer):
        row = _pick(
            fof_rows,
            encoder="prompted",
            layer=layer,
            token_set="content",
            grain="word",
            direction="shorter_to_longer",
            agg="p5",
            center=0,
            source="all",
        )
        return float(row["roc_auc"]) if row else math.nan

    deep = [fof_auc(layer) for layer in (13, 20, 24, 27)]
    final = fof_auc(27)
    layer0 = fof_auc(0)
    mid = np.nanmax([fof_auc(13), fof_auc(20)])
    best_deep = float(np.nanmax(deep)) if deep else math.nan
    aniso_hit = any(float(row["p50"]) > 0.5 for row in aniso if str(row.get("encoder")) == "prompted")
    centered = _pick(
        fof_rows,
        encoder="prompted",
        layer=27,
        token_set="content",
        grain="word",
        direction="shorter_to_longer",
        agg="p5",
        center=1,
        source="all",
    )
    centered_auc = float(centered["roc_auc"]) if centered else math.nan
    if aniso_hit and math.isfinite(centered_auc) and centered_auc > final + 0.05 and final < 0.15:
        return "anisotropy"
    if math.isfinite(layer0) and layer0 + 0.02 >= best_deep and best_deep < 0.20:
        return "static-lexical parity"
    if math.isfinite(final) and (final + 0.05 < mid or (final + 0.05 < layer0 and layer0 >= mid - 1e-9)):
        return "causal blinding"
    return "single-encoder limit"


def _gates(spec_metrics: Mapping[str, float]) -> dict[str, bool]:
    return {
        "fof_above_product": spec_metrics["fof_auc"] > 0.15 and spec_metrics["fof_acc"] > 0.15,
        "context_vs_min": spec_metrics["context_vs_min"] > 0.140,
        "surface_vs_ctx": spec_metrics["surface_vs_ctx"] >= 0.95,
        "trigger_absent": min(
            spec_metrics["number_absent"],
            spec_metrics["scope_absent"],
            spec_metrics["certainty_absent"],
        )
        >= 0.75,
        "collisions": spec_metrics["x_of_6"] >= 5 and spec_metrics["pair6_margin"] > 0,
        "same_paper_fpr": spec_metrics["same_fpr80"] < 0.85,
    }


def _spec_metrics(encoder, spec, sweep, fof_rows, trigger, collisions, neighbors) -> dict[str, float]:
    def sweep_auc(sl):
        row = _pick(sweep, encoder=encoder, slice=sl, **spec)
        return float(row["roc_auc"]) if row else math.nan

    def fof_value(key):
        row = _pick(fof_rows, encoder=encoder, source="all", **spec)
        return float(row[key]) if row else math.nan

    def trigger_auc(sl):
        row = _pick(trigger, encoder=encoder, slice=sl, subset="trigger_absent", **spec)
        return float(row["roc_auc"]) if row else math.nan

    coll = [
        row
        for row in collisions
        if row["encoder"] == encoder and all(row.get(key) == spec[key] for key in spec)
    ]
    neighbor = _pick(neighbors, encoder=encoder, split="same_paper", **spec)
    return {
        "all": sweep_auc("all"),
        "context_vs_min": sweep_auc("context_vs_min"),
        "surface_vs_ctx": sweep_auc("surface_vs_ctx"),
        "fof_auc": fof_value("roc_auc"),
        "fof_acc": fof_value("accuracy"),
        "number_absent": trigger_auc("Number"),
        "scope_absent": trigger_auc("Scope"),
        "certainty_absent": trigger_auc("Certainty"),
        "x_of_6": float(coll[0]["x_of_6"]) if coll else math.nan,
        "pair6_margin": float(coll[0]["pair6_margin"]) if coll else math.nan,
        "same_fpr80": float(neighbor["frac_ge_t80"]) if neighbor else math.nan,
    }


def render_report(summary: Mapping[str, Any]) -> str:
    primary = summary["primary_metrics"]
    winner = summary["winner_metrics"]
    gates = summary["gates"]
    mode = summary["failure_mode"]
    passed = [name for name, ok in gates.items() if ok]
    failed = [name for name, ok in gates.items() if not ok]
    if failed:
        verdict = "NO-GO" if len(passed) <= 1 else "MIXED"
    else:
        verdict = "GO"
    lines = [
        "# Multi-vector alignment",
        "",
        "Frozen Harrier token states, scored with order-invariant late interaction. "
        "No pilot labels enter the score. The pre-registered config is prompted layer 27, "
        "content words, `shorter_to_longer`, aggregator `p5`.",
        "",
        f"Verdict on that config: **{verdict}**. Failure mode considered: **{mode}**.",
        "",
        "## Primary config",
        "",
        f"- Pilot all AUC {_fmt(primary['all'])}, context_vs_min {_fmt(primary['context_vs_min'])}, "
        f"surface_vs_ctx {_fmt(primary['surface_vs_ctx'])}.",
        f"- FOF-Bench accuracy {_fmt(primary['fof_acc'])}, AUC {_fmt(primary['fof_auc'])} "
        "(raw cosine 0.026/0.019, prompted cosine 0.001/0.002, product/linf/r4 0.052/0.071, FOF-80M 0.302/0.324).",
        f"- Trigger-absent AUC Number {_fmt(primary['number_absent'])}, Scope {_fmt(primary['scope_absent'])}, "
        f"Certainty {_fmt(primary['certainty_absent'])}.",
        f"- Collisions {_fmt(primary['x_of_6'], 0)}/6, Pair-6 margin {_fmt(primary['pair6_margin'])}.",
        f"- Same-paper neighbors at or above the pilot 80% conflict-recall threshold: {_fmt(primary['same_fpr80'])} "
        "(product/linf/r4 was 0.850).",
        "",
        "## Gates",
        "",
    ]
    for name, ok in gates.items():
        lines.append(f"- {name}: {'pass' if ok else 'fail'}")
    lines += [
        "",
        f"Best FOF config in the sweep: `{summary['winner_label']}` with FOF AUC {_fmt(winner['fof_auc'])}, "
        f"context_vs_min {_fmt(winner['context_vs_min'])}, same-paper FPR80 {_fmt(winner['same_fpr80'])}.",
        "",
        "## Setup",
        "",
        "Harrier is a causal Qwen3 decoder (28 blocks, SDPA when available). "
        "Layer 0 is the static embedding. Layers 13, 20, 24, and 27 are the halfway block and blocks −8, −4, and −1. "
        "The instruction occupies the first 46 tokens; a boundary-straddling token stays with the claim. "
        "EOS and pad are excluded. Word vectors are mean-pooled on claim-relative offsets and L2-normalized after the mean. "
        "Equal token counts use the mean of both directed aggregates.",
        "",
        f"Anisotropy (prompted neighbor tokens): {summary['aniso_line']}",
        "",
        f"Runtime: {summary['runtime_line']}",
        "",
        "## Read of the gates",
        "",
        summary["narrative"],
        "",
    ]
    if summary.get("examples"):
        lines += ["## FOF examples", ""]
        for row in summary["examples"]:
            lines.append(
                f"- {row['kind']} {row['source']} d(A,P)={_fmt(row['d_pos'])} d(A,N)={_fmt(row['d_neg'])} "
                f"argmin P `{row['short_pos']}`→`{row['long_pos']}` ({_fmt(row['sim_pos'])}), "
                f"N `{row['short_neg']}`→`{row['long_neg']}` ({_fmt(row['sim_neg'])})"
            )
        lines.append("")
    if summary.get("collision_lines"):
        lines += ["## Collision argmin tokens", ""]
        lines.extend(f"- {line}" for line in summary["collision_lines"])
        lines.append("")
    lines += [
        "## Go / No-Go",
        "",
        f"**{verdict}.** " + summary["verdict_text"],
        "",
    ]
    return "\n".join(lines) + "\n"


def _narrative(mode: str, primary: Mapping[str, float]) -> str:
    if mode == "static-lexical parity":
        return (
            "Layer 0 and the content-word containment baseline stay with the deep layers. "
            "The contextual states are not adding a polarity or hedging contrast beyond the token identity match."
        )
    if mode == "causal blinding":
        return (
            "The final block does not beat the middle blocks on FOF-Bench. "
            "Early tokens in this causal decoder never see a later edit, so a tail MaxSim on the last layer "
            "is not a reliable place to read a one-token factual flip."
        )
    if mode == "anisotropy":
        return (
            "Random neighbor-token cosines sit above 0.5 and subtracting the unlabeled background mean moves FOF-Bench. "
            "The raw hidden states are collapsed; the geometry is mostly a shared direction."
        )
    if primary["fof_auc"] > 0.15 and primary["context_vs_min"] > 0.140:
        return (
            "The pre-registered tail alignment clears the pilot context gap and FOF-Bench together. "
            "The remaining question is whether the same fixed config also holds on trigger-absent pairs, "
            "the nine collisions, and same-paper neighbors."
        )
    return (
        "No single frozen Harrier layer turns late interaction into a factual coordinate that transfers. "
        "The sweep does not support compact late-interaction indexing inside Step-1 neighborhoods yet."
    )


def _verdict_text(verdict: str, mode: str) -> str:
    if verdict == "GO":
        return (
            "One fixed zero-shot config clears FOF-Bench well above prompted cosine and product/linf/r4, "
            "beats prompted cosine on context_vs_min, keeps surface_vs_ctx high, holds trigger-absent pairs, "
            "separates the collisions, and fires less often than product/linf/r4 on same-paper neighbors. "
            "A compact late-interaction index inside Step-1 neighborhoods is the next experiment."
        )
    pivot = {
        "causal blinding": "a bidirectional late-interaction or entailment backbone",
        "static-lexical parity": "a bidirectional late-interaction or entailment backbone",
        "anisotropy": "a centering or bidirectional encoder before any index is built",
        "single-encoder limit": "multi-generator contrastive training with a held-out generator as the OOD gate",
    }[mode]
    return (
        f"The frozen causal Harrier token space does not carry a transferable factual alignment. "
        f"The measured failure mode is {mode}. The clean pivot is {pivot}."
    )


def collect_and_write(out: Path, encoder_runs, table, masks, triplets, collisions, neighbor_rows, string_scores, cosine) -> dict:
    sweep = []
    fof_rows = []
    trigger = []
    coll_rows = []
    neighbor_rows_out = []
    aniso = []
    for encoder, run in encoder_runs.items():
        sweep.extend(_metrics_table(encoder, run["names"], run["pilot"], table, masks))
        sources = [row["source"] for row in triplets]
        fof_rows.extend(_fof_table(encoder, run["names"], run["fof"], sources))
        present = encoder_runs[encoder]["present"]
        cos = cosine["prompted"] if encoder == "prompted" else cosine["raw"]
        trigger.extend(_trigger_rows(encoder, run["names"], run["pilot"], table, present, masks, cos))
        coll_rows.extend(_collision_table(encoder, run["names"], run["collisions"], collisions))
        neighbor_rows_out.extend(_neighbor_summary(encoder, run["names"], run["neighbors"], neighbor_rows, run["pilot"], table))
        aniso.extend({**row, "encoder": encoder} for row in run["aniso"])
    jaccard, contain = string_scores
    for method, dist in (("jaccard", jaccard), ("containment", contain)):
        sim = -dist
        for sl, mask in masks.items():
            met = _finite_metrics(table.group_idx, sim, table.y, mask)
            sweep.append(
                {
                    "encoder": "string",
                    "layer": -1,
                    "token_set": "content",
                    "grain": "word",
                    "direction": method,
                    "agg": method,
                    "center": 0,
                    "slice": sl,
                    "roc_auc": met["roc_auc"],
                    "separable_rate": met["separable_rate"],
                    "auc_mean": math.nan,
                    "auc_sd": math.nan,
                    "n_pos": met["n_pos"],
                    "n_neg": met["n_neg"],
                    "n_pairs": met["n_pairs"],
                    "method": method,
                }
            )
    trigger.extend(_audit_trigger_rows())
    write_csv(out / "sweep.csv", sweep)
    write_csv(out / "fof.csv", fof_rows)
    write_csv(out / "trigger.csv", trigger)
    write_csv(out / "collisions.csv", coll_rows)
    write_csv(out / "neighbors.csv", neighbor_rows_out)
    write_csv(out / "anisotropy.csv", aniso)
    return {"sweep": sweep, "fof": fof_rows, "trigger": trigger, "collisions": coll_rows, "neighbors": neighbor_rows_out, "aniso": aniso}


def _winner(fof_rows):
    best, best_auc = None, -math.inf
    for row in fof_rows:
        if row["source"] != "all" or int(row["center"]) != 0:
            continue
        auc = float(row["roc_auc"])
        if math.isfinite(auc) and auc > best_auc:
            best, best_auc = row, auc
    spec = {key: best[key] for key in ("layer", "token_set", "grain", "direction", "agg", "center")}
    spec["layer"] = int(spec["layer"])
    spec["center"] = int(spec["center"])
    return str(best["encoder"]), spec, f"layer {spec['layer']} {spec['token_set']}/{spec['grain']} {spec['direction']} {spec['agg']}"


def diagnose(encoder, spec, triplets, fof_scores, names, collisions, neighbor_rows, neighbor_scores, out: Path) -> dict[str, Any]:
    """Reload one encoder and record argmin tokens for the reported config."""
    prompt = ENCODERS[encoder]
    model, tokenizer, _impl = load_backbone()
    column = _column(names, **spec)
    pos, neg = fof_scores[:, column, 0], fof_scores[:, column, 1]
    margin = neg - pos
    success = [int(i) for i in np.argsort(-margin) if pos[i] < neg[i]][:5]
    failure = [int(i) for i in np.argsort(margin) if not (pos[i] < neg[i])][:5]
    examples = []
    for kind, indices in (("success", success), ("failure", failure)):
        for index in indices:
            row = triplets[index]
            texts = [row["anchor"], row["positive"], row["negative"]]
            records, _stats = encode_records(model, tokenizer, texts, prompt, LAYERS, with_labels=True)
            by_text = {text: record for text, record in zip(texts, records)}
            hit_pos = _argmin_records(by_text[texts[0]], by_text[texts[1]], spec)
            hit_neg = _argmin_records(by_text[texts[0]], by_text[texts[2]], spec)
            examples.append(
                {
                    "encoder": encoder,
                    "kind": kind,
                    "source": row["source"],
                    "d_pos": float(pos[index]),
                    "d_neg": float(neg[index]),
                    "n_anchor": int(by_text[texts[0]]["n_tokens"]),
                    "n_pos": int(by_text[texts[1]]["n_tokens"]),
                    "n_neg": int(by_text[texts[2]]["n_tokens"]),
                    "short_pos": hit_pos["short"],
                    "long_pos": hit_pos["long"],
                    "sim_pos": hit_pos["sim"],
                    "short_neg": hit_neg["short"],
                    "long_neg": hit_neg["long"],
                    "sim_neg": hit_neg["sim"],
                    "anchor": row["anchor"][:240],
                    "positive": row["positive"][:240],
                    "negative": row["negative"][:240],
                }
            )
    coll_lines = []
    coll_rows = []
    texts = list(dict.fromkeys([row["text_a"] for row in collisions] + [row["text_b"] for row in collisions]))
    records, _stats = encode_records(model, tokenizer, texts, prompt, LAYERS, with_labels=True)
    by_text = {text: record for text, record in zip(texts, records)}
    stored = np.load(out / f"collisions_{encoder}.npy")
    for i, pair in enumerate(collisions):
        hit = _argmin_records(by_text[pair["text_a"]], by_text[pair["text_b"]], spec)
        coll_rows.append(
            {
                "pair": int(pair["pair"]),
                "tag": pair.get("tag", ""),
                "short": hit["short"],
                "long": hit["long"],
                "distance": float(stored[i, column]),
                "sim": hit["sim"],
                "short_index": hit["short_index"],
                "n_short": hit["n_short"],
            }
        )
        coll_lines.append(
            f"Pair {pair['pair']} ({pair.get('tag', '')}): `{hit['short']}` → `{hit['long']}` sim {_fmt(hit['sim'])}"
        )
    order = np.argsort(-neighbor_scores[:, column])
    top = []
    for index in order:
        if neighbor_rows[int(index)]["split"] != "same_paper":
            continue
        top.append(int(index))
        if len(top) == 15:
            break
    top_texts = []
    for index in top:
        top_texts.extend([neighbor_rows[index]["text_a"], neighbor_rows[index]["text_b"]])
    top_texts = list(dict.fromkeys(top_texts))
    top_records, _stats = encode_records(model, tokenizer, top_texts, prompt, LAYERS, with_labels=True)
    top_by = {text: record for text, record in zip(top_texts, top_records)}
    neighbor_top = []
    for rank, index in enumerate(top, start=1):
        row = neighbor_rows[index]
        hit = _argmin_records(top_by[row["text_a"]], top_by[row["text_b"]], spec)
        neighbor_top.append(
            {
                "rank": rank,
                "distance": float(neighbor_scores[index, column]),
                "doi_a": row.get("doi_a", ""),
                "doi_b": row.get("doi_b", ""),
                "short": hit["short"],
                "long": hit["long"],
                "sim": hit["sim"],
                "text_a": row["text_a"][:300],
                "text_b": row["text_b"][:300],
            }
        )
    release_model(model)
    write_csv(out / "fof_examples.csv", examples)
    write_csv(out / "collision_argmin.csv", coll_rows)
    write_csv(out / "neighbor_top.csv", neighbor_top)
    return {"examples": examples, "collision_lines": coll_lines}


def _argmin_records(left, right, spec):
    from .align import argmin_alignment
    from .token_align import materialize, view_labels

    center = None
    a = materialize(left["layers"][spec["layer"]], left["word_ids"], left["content"], spec["token_set"], spec["grain"], center)
    b = materialize(right["layers"][spec["layer"]], right["word_ids"], right["content"], spec["token_set"], spec["grain"], center)
    la = view_labels(left["labels"], left["word_ids"], left["content"], spec["token_set"], spec["grain"])
    lb = view_labels(right["labels"], right["word_ids"], right["content"], spec["token_set"], spec["grain"])
    return argmin_alignment(a, b, la, lb)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--splits-dir", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--collisions", type=Path, default=FIXTURES_DIR / "collision_pairs.json")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--fof-limit", type=int, default=0)
    parser.add_argument("--max-groups", type=int, default=0)
    parser.add_argument("--no-docs-copy", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if LOCAL_PROMPT != CONTRADICTION_SENSITIVE_PROMPT:
        raise RuntimeError("prompt constant drifted")
    data_dir = args.data_dir or _default_local_dir()
    out = args.out_dir or (RESULTS / "smoke" if args.smoke else RESULTS)
    out.mkdir(parents=True, exist_ok=True)
    fof_limit = args.fof_limit or (100 if args.smoke else 0)
    max_groups = args.max_groups or (200 if args.smoke else 0)
    groups = load_claim_groups(data_dir / "pilot_stage", dataset_format="pilot_csv", max_groups=max_groups or None)
    table = build_pair_table(groups, load_splits(args.splits_dir or SPLITS_DIR))
    LOG.info("pilot groups %d pairs %d", len(groups), len(table))
    raw_vecs = load_harrier_cached_vectors(table.texts(), data_dir / "harrier_cache", None)
    prompted_vecs = load_harrier_cached_vectors(table.texts(), data_dir / "harrier_cache", CONTRADICTION_SENSITIVE_PROMPT)
    if raw_vecs is None or prompted_vecs is None:
        raise FileNotFoundError("Harrier pilot caches are incomplete")
    raw_cos = pair_cosine(table, raw_vecs)
    prompted_cos = pair_cosine(table, prompted_vecs)
    masks = slice_masks(table.y, table.kind, table.version)
    masks["cos>0.99"] = raw_cos > 0.99
    masks["cos>0.97"] = raw_cos > 0.97
    triplets = _subset_fof(load_fof_bench(FOF_BENCH_PER_SOURCE, DEFAULT_SEED), fof_limit)
    LOG.info("FOF triplets %d", len(triplets))
    collisions = load_collision_pairs(args.collisions)
    neighbor_rows = _read_csv(AUDIT / "neighbors.csv")
    if max_groups:
        LOG.info("smoke keeps the saved 400-pair neighbor sample")
    present = {}
    terms = _triggers(AUDIT / "lexical_ngrams.csv")
    for sl in list(masks):
        if (sl, 0) not in terms:
            continue
        flag = np.zeros(len(table), dtype=bool)
        for fold in range(5):
            key = (sl, fold)
            if key not in terms:
                continue
            hit = _present_mask(table.source_text, table.cand_text, terms[key])
            flag[table.cv_fold == fold] = hit[table.cv_fold == fold]
        present[sl] = flag
    string_path = out / "string_scores.npz"
    if string_path.exists() and not max_groups:
        with np.load(string_path) as arc:
            string_scores = arc["jaccard"], arc["containment"]
    else:
        LOG.info("content-word string baselines")
        string_scores = _string_scores(table.source_text, table.cand_text)
        if not max_groups:
            np.savez(string_path, jaccard=string_scores[0], containment=string_scores[1])
    runs = {}
    for encoder in ("raw", "prompted"):
        LOG.info("encoder %s", encoder)
        run = run_encoder(encoder, table, neighbor_rows, collisions, triplets, out, data_dir)
        run["present"] = present
        runs[encoder] = run
        gc.collect()
    collected = collect_and_write(
        out,
        runs,
        table,
        masks,
        triplets,
        collisions,
        neighbor_rows,
        string_scores,
        {"raw": raw_cos, "prompted": prompted_cos},
    )
    primary_spec = {key: value for key, value in PRIMARY.items() if key != "encoder"}
    primary_metrics = _spec_metrics(
        "prompted", primary_spec, collected["sweep"], collected["fof"], collected["trigger"], collected["collisions"], collected["neighbors"]
    )
    winner_encoder, winner_spec, winner_label = _winner(collected["fof"])
    winner_metrics = _spec_metrics(
        winner_encoder, winner_spec, collected["sweep"], collected["fof"], collected["trigger"], collected["collisions"], collected["neighbors"]
    )
    gates = _gates(primary_metrics)
    mode = _failure_mode(collected["fof"], collected["aniso"])
    diag_encoder = PRIMARY["encoder"]
    diag_spec = primary_spec
    if winner_encoder == "prompted" and winner_spec != primary_spec:
        diag_encoder, diag_spec = winner_encoder, winner_spec
    LOG.info("argmin diagnostics for %s %s", diag_encoder, diag_spec)
    diag = diagnose(
        diag_encoder,
        diag_spec,
        triplets,
        runs[diag_encoder]["fof"],
        runs[diag_encoder]["names"],
        collisions,
        neighbor_rows,
        runs[diag_encoder]["neighbors"],
        out,
    )
    runtimes = [run["runtime"] for run in runs.values()]
    runtime_line = "; ".join(
        f"{row['encoder']} peak {row.get('peak_mib', 0):.0f} MiB, "
        f"pilot {row.get('pilot_tokens_per_sec', 0):.0f} tok/s, "
        f"FOF {row.get('fof_tokens_per_sec', 0):.0f} tok/s, "
        f"{row.get('pairs_per_1000_seconds', 0):.1f}s / 1k pairs"
        for row in runtimes
    )
    aniso_bits = [
        f"L{row['layer']} p50={float(row['p50']):.3f}"
        for row in collected["aniso"]
        if row.get("encoder") == "prompted"
    ]
    summary = {
        "primary_metrics": primary_metrics,
        "winner_metrics": winner_metrics,
        "winner_label": f"{winner_encoder} {winner_label}",
        "gates": gates,
        "failure_mode": mode,
        "aniso_line": ", ".join(aniso_bits) if aniso_bits else "not measured",
        "runtime_line": runtime_line,
        "narrative": _narrative(mode, primary_metrics),
        "verdict_text": "",
        "examples": diag["examples"],
        "collision_lines": diag["collision_lines"],
    }
    failed = [name for name, ok in gates.items() if not ok]
    verdict = "GO" if not failed else ("NO-GO" if len(failed) >= 5 else "MIXED")
    summary["verdict_text"] = _verdict_text(verdict, mode if verdict != "GO" else "single-encoder limit")
    if verdict == "GO":
        summary["verdict_text"] = _verdict_text("GO", mode)
    report = render_report(summary)
    report_path = out / "MULTIVECTOR_ALIGNMENT_REPORT.md"
    report_path.write_text(report, encoding="utf-8")
    import subprocess

    plot = PACKAGE_ROOT / "multivector" / "plot_multivector.py"
    subprocess.run(["python3", str(plot), "--input-dir", str(out)], check=False)
    full = not args.smoke and not max_groups and not fof_limit and not args.no_docs_copy
    if full:
        DOCS_DIR.mkdir(parents=True, exist_ok=True)
        (DOCS_DIR / "MULTIVECTOR_ALIGNMENT_REPORT.md").write_text(report, encoding="utf-8")
        LOG.info("copied report to docs")
    LOG.info("wrote %s", report_path)


if __name__ == "__main__":
    main()
