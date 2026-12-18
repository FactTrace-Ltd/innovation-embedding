"""Stress test and lexical-shortcut audit for prompted product/linf/r4.

Refits the frozen map, checks it against the published AUCs, and writes the
audit under ``results/semantic_audit/``. A full five-fold run also copies the
report to ``docs/SEMANTIC_AUDIT_REPORT.md``.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import shutil
import subprocess
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from ..fof.eval_fof_benchmark import (
    CONTRADICTION_SENSITIVE_PROMPT,
    load_collision_pairs,
    load_harrier_cached_vectors,
    write_csv,
)
from ..loaders import _default_local_dir, load_claim_groups
from ..metrics import roc_auc
from ..paths import DOCS_DIR, FIXTURES_DIR, PACKAGE_ROOT, PROJECT_ROOT, SPLITS_DIR, STEP2_HARRIER_CACHE_DIR
from ..semantic_geometry.eval_semantic_geometry import build_pack, collision_vectors
from ..semantic_geometry.linear import train_row_mask
from ..semantic_geometry.scoring import CONFLICT_TYPES, mask_metrics, mean_std
from ..step2.data import build_pair_table
from ..step2.eval_step2_hybrid import load_fof_bench
from ..step2.splits import load_splits, normalize_doi
from .errors import collision_rows, extreme_pairs
from .fof_ood import (
    channel_auc,
    example_rows,
    firing_rate,
    project_channel_distances,
    subspace_distance,
    triplet_metrics,
    whitespace_tokens,
)
from .lexical import (
    choose_C,
    correlated_ngrams,
    probe_scores,
    surface_features,
    surface_scores,
    top_ngrams,
    trigger_present,
)
from .neighbors import (
    eligible_index,
    encode_prompted,
    load_itq,
    percentiles,
    sample_pairs,
    texts_for_rows,
)
from .quantize import (
    CENTERINGS,
    CLIPS,
    aggregate_linf,
    channel_l2,
    coord_stats,
    four_bit_uniform,
    one_bit_itq,
    pair_channel_l2,
    project_codes_pair,
    stack_blocks,
)
from .refit import WINNING_AXIS, assert_parity, load_or_fit
from .scorecard import fold_slice_rows, gap_table, summarise

LOG = logging.getLogger("semantic_audit")
RESULTS_DIR = PACKAGE_ROOT / "results" / "semantic_audit"
PROJECTION_DIR = RESULTS_DIR / "projections"
PRODUCTION_ITQ = PROJECT_ROOT / "services" / "cpu" / "fingerprint" / "pca_itq_params.npz"
LEX_SLICES = (*CONFLICT_TYPES, "context_vs_min", "surface_vs_ctx")
FOF_REFS = {"prompted_cosine_auc": 0.00183275, "fof80m_auc": 0.3236655, "prompted_cosine_accuracy": 0.001}


def _product(pack, pieces):
    basis, slices = stack_blocks(pieces)
    z = pack["X"] @ basis
    channels = pair_channel_l2(z, pack["ia"], pack["ib"], slices)
    return z, basis, slices, channels, aggregate_linf(channels)


def _axis_distance(delta: np.ndarray, q: Mapping[str, np.ndarray], conflict: str, kind: str, rank: int) -> np.ndarray:
    basis = q[conflict][:, : int(rank)]
    if kind == "geneig":
        return np.abs(delta @ basis[:, 0])
    return np.linalg.norm(delta @ basis, axis=1)


def _mean(rows: Sequence[Mapping], **match) -> float:
    vals = [float(r["roc_auc"]) for r in rows if r.get("split", "test") == "test" and all(r.get(k) == v for k, v in match.items())]
    return float(np.mean(vals)) if vals else math.nan


def _balance_mean(rows: Sequence[Mapping]) -> float:
    return float(np.mean([r["balance_hi"] for r in rows])) if rows else math.nan


def run(ns: argparse.Namespace) -> dict[str, Any]:
    data_dir = Path(ns.data_dir) if ns.data_dir else _default_local_dir()
    out_dir = Path(ns.out_dir)
    proj_dir = out_dir / "projections"
    out_dir.mkdir(parents=True, exist_ok=True)
    folds = list(ns.folds) if ns.folds else [0, 1, 2, 3, 4]
    groups = load_claim_groups(data_dir / "pilot_stage", dataset_format="pilot_csv", max_groups=ns.max_groups or None)
    table = build_pair_table(groups, load_splits(ns.splits_dir))
    LOG.info("Pilot %d groups, %d pairs", len(groups), len(table))
    raw_vecs = load_harrier_cached_vectors(table.texts(), data_dir / "harrier_cache", None)
    prompted_vecs = load_harrier_cached_vectors(table.texts(), data_dir / "harrier_cache", CONTRADICTION_SENSITIVE_PROMPT)
    if raw_vecs is None or prompted_vecs is None:
        raise FileNotFoundError("Pilot Harrier caches are incomplete.")
    raw_pack = build_pack(table, raw_vecs, groups, "raw")
    prompted_pack = build_pack(table, prompted_vecs, groups, "prompted")
    from ..step2.data import pair_cosine

    raw_cos = pair_cosine(table, raw_vecs)
    highcos = {"cos>0.99": raw_cos > 0.99, "cos>0.97": raw_cos > 0.97}
    raw_pack["highcos"] = highcos
    prompted_pack["highcos"] = highcos
    pairs = load_collision_pairs(ns.collisions)
    pair_ids = [int(p["pair"]) for p in pairs]
    tags = [p.get("tag", "") for p in pairs]
    coll_p = collision_vectors(pairs, data_dir, prompted=True)
    coll_a = np.stack([coll_p[p["text_a"]] for p in pairs]).astype(np.float64)
    coll_b = np.stack([coll_p[p["text_b"]] for p in pairs]).astype(np.float64)

    LOG.info("Fitting prompted folds %s", folds)
    prompted_models = load_or_fit(prompted_pack, folds, proj_dir, with_discriminant=True, refit=ns.refit)
    LOG.info("Fitting raw product fold bases")
    raw_models = load_or_fit(raw_pack, folds, proj_dir, with_discriminant=False, refit=ns.refit)
    for model in prompted_models:
        LOG.info(
            "prompted fold %d alpha %.3g gamma %.3g (%.1fs)",
            model["fold"], model["chosen"]["alpha_balanced"], model["chosen"]["gamma_balanced_cons"], model["seconds"],
        )

    fold_rows: list[dict] = []
    quant_rows: list[dict] = []
    stat_rows: list[dict] = []
    study_rows: list[dict] = []
    n = len(table)
    oof_ch = np.full((n, len(CONFLICT_TYPES)), np.nan)
    oof_dist = np.full(n, np.nan)
    oof_sim = np.full(n, np.nan)
    oof_4bit = np.full(n, np.nan)
    parity_1bit: list[dict] = []
    parity_4bit: list[dict] = []
    cont_cvm: list[float] = []
    coll_cont = np.zeros((len(pairs), len(CONFLICT_TYPES)))
    coll_4 = np.zeros_like(coll_cont)
    chosen_rows = []

    def _consume(pack, models, ranks: Sequence[int], *, keep_oof: bool):
        for model in models:
            fold = int(model["fold"])
            tr = train_row_mask(pack["cv_fold"], pack["fit_ok"], fold)
            te = pack["cv_fold"] == fold
            chosen_rows.append({"encoder": pack["encoder"], "fold": fold, **model["chosen"]})
            for rank in ranks:
                z, basis, slices, channels, dist = _product(pack, model["pieces"][rank])
                sim = -dist
                name = f"product/linf/r{rank}"
                fold_rows.extend(fold_slice_rows(pack, sim, fold, "test", te, encoder=pack["encoder"], method=name, mode="continuous"))
                fold_rows.extend(fold_slice_rows(pack, sim, fold, "train", tr, encoder=pack["encoder"], method=name, mode="continuous"))
                q4 = four_bit_uniform(z, model["train_text"], pack["ia"], pack["ib"], slices, clip="none")
                fold_rows.extend(fold_slice_rows(pack, q4["scores"], fold, "test", te, encoder=pack["encoder"], method=name, mode="4bit_uniform"))
                fold_rows.extend(fold_slice_rows(pack, q4["scores"], fold, "train", tr, encoder=pack["encoder"], method=name, mode="4bit_uniform"))
                if keep_oof and rank == 4:
                    oof_ch[te] = channels[te]
                    oof_dist[te] = dist[te]
                    oof_sim[te] = sim[te]
                    oof_4bit[te] = q4["scores"][te]
                    met = mask_metrics(pack["group_idx"], sim, pack["y"], te & pack["masks"]["context_vs_min"])
                    cont_cvm.append(met["roc_auc"])
                    q1 = one_bit_itq(z, model["train_text"], pack["ia"], pack["ib"], slices, center="none")
                    m1 = mask_metrics(pack["group_idx"], q1["scores"], pack["y"], te)
                    m4 = mask_metrics(pack["group_idx"], q4["scores"], pack["y"], te)
                    parity_1bit.append({"roc_auc": m1["roc_auc"], "balance_hi": q1["balance_hi"]})
                    parity_4bit.append({"roc_auc": m4["roc_auc"], "balance_hi": q4["balance_hi"]})
                    za = coll_a @ basis
                    zb = coll_b @ basis
                    coll_cont[:] += channel_l2(za, zb, slices)
                    coded = project_codes_pair(za, zb, slices, mode="4bit", lo=q4["lo"], hi=q4["hi"])
                    coll_4[:] += coded
                    _study(pack, model, z, slices, te, tr, name)
                    _stats(z, model["train_text"], np.unique(np.concatenate([pack["ia"][te], pack["ib"][te]])), name, fold)
                if rank == 8 and pack["encoder"] == "prompted":
                    _study(pack, model, z, slices, te, tr, name)
                    _stats(z, model["train_text"], np.unique(np.concatenate([pack["ia"][te], pack["ib"][te]])), name, fold)

    def _study(pack, model, z, slices, te, tr, name):
        for center in CENTERINGS:
            q1 = one_bit_itq(z, model["train_text"], pack["ia"], pack["ib"], slices, center=center)
            met = mask_metrics(pack["group_idx"], q1["scores"], pack["y"], te)
            hard = mask_metrics(pack["group_idx"], q1["scores"], pack["y"], te & pack["highcos"]["cos>0.99"])
            study_rows.append({
                "encoder": pack["encoder"], "method": name, "fold": model["fold"], "family": "1bit",
                "center": center, "clip": "n/a", "auc": met["roc_auc"], "separable_rate": met["separable_rate"],
                "balance_hi": q1["balance_hi"], "balance_lo": q1["balance_lo"], "cos99_auc": hard["roc_auc"],
                "shift": q1["shift"], "rotation": q1["rotation"], "lo": None, "hi": None, "slices": slices,
            })
        for clip in CLIPS:
            q4 = four_bit_uniform(z, model["train_text"], pack["ia"], pack["ib"], slices, clip=clip)
            met = mask_metrics(pack["group_idx"], q4["scores"], pack["y"], te)
            hard = mask_metrics(pack["group_idx"], q4["scores"], pack["y"], te & pack["highcos"]["cos>0.99"])
            study_rows.append({
                "encoder": pack["encoder"], "method": name, "fold": model["fold"], "family": "4bit",
                "center": "none", "clip": clip, "auc": met["roc_auc"], "separable_rate": met["separable_rate"],
                "balance_hi": q4["balance_hi"], "balance_lo": q4["balance_lo"], "cos99_auc": hard["roc_auc"],
                "shift": None, "rotation": None, "lo": q4["lo"], "hi": q4["hi"], "slices": slices,
            })

    def _stats(z, train_idx, test_idx, name, fold):
        for split, idx in (("train", train_idx), ("test", test_idx)):
            for row in coord_stats(z[idx]):
                stat_rows.append({"method": name, "fold": fold, "split": split, **row})

    _consume(prompted_pack, prompted_models, (2, 4, 8), keep_oof=True)
    # Raw keeps its own collision accumulator off; scorecard only.
    saved_study = study_rows
    study_rows = []
    _consume(raw_pack, raw_models, (4,), keep_oof=False)
    study_rows = saved_study
    for fold in folds:
        te = prompted_pack["cv_fold"] == fold
        tr = train_row_mask(prompted_pack["cv_fold"], prompted_pack["fit_ok"], fold)
        fold_rows.extend(fold_slice_rows(prompted_pack, prompted_pack["cosine"], fold, "test", te, encoder="prompted", method="cosine/1024", mode="continuous"))
        fold_rows.extend(fold_slice_rows(prompted_pack, prompted_pack["cosine"], fold, "train", tr, encoder="prompted", method="cosine/1024", mode="continuous"))

    summary = summarise(fold_rows)
    gaps = gap_table(fold_rows)
    cont_all = _mean(fold_rows, encoder="prompted", method="product/linf/r4", mode="continuous", slice="all")
    if not ns.max_groups and folds == [0, 1, 2, 3, 4]:
        assert_parity(
            cont_all,
            float(np.mean(cont_cvm)),
            _mean_key(parity_4bit, "roc_auc"),
            _mean_key(parity_4bit, "balance_hi"),
            _mean_key(parity_1bit, "roc_auc"),
            _mean_key(parity_1bit, "balance_hi"),
        )
        LOG.info("Parity holds: continuous %.4f, 4-bit %.4f, 1-bit %.4f", cont_all, _mean_key(parity_4bit, "roc_auc"), _mean_key(parity_1bit, "roc_auc"))
    n_models = max(len(prompted_models), 1)
    coll_cont /= n_models
    coll_4 /= n_models
    coll_detail, coll_sum = collision_rows(pair_ids, tags, CONFLICT_TYPES, coll_cont)
    coll_detail_4, coll_sum_4 = collision_rows(pair_ids, tags, CONFLICT_TYPES, coll_4)
    for row in coll_detail:
        row["mode"] = "continuous"
    for row in coll_detail_4:
        row["mode"] = "4bit_uniform"
    mistakes = extreme_pairs(
        oof_ch, CONFLICT_TYPES, table.y, table.kind, table.version, prompted_pack["cosine"], table.source_text, table.cand_text,
    )

    study_flat, coll_study = _flatten_study(study_rows, coll_a, coll_b, prompted_models, pair_ids)
    fof = _fof(prompted_models, ns) if not ns.skip_fof else {"rows": [], "channels": [], "examples": []}
    neighbor = _neighbors(ns, data_dir, table, pairs, prompted_models, prompted_pack, oof_dist) if not ns.skip_neighbors else {"rows": [], "summary": [], "dist_rows": []}
    lexical = _lexical(ns, prompted_pack, prompted_models, oof_sim) if not ns.skip_lexical else {"auc": [], "ngrams": []}

    config = {
        "n_groups": len(groups),
        "n_pairs": len(table),
        "folds": folds,
        "n_style_groups": prompted_pack["n_style_groups"],
        "n_cos99": int(highcos["cos>0.99"].sum()),
        "n_cos97": int(highcos["cos>0.97"].sum()),
        "parity_continuous_all": cont_all,
        "parity_context_vs_min": float(np.mean(cont_cvm)) if cont_cvm else math.nan,
        "parity_4bit_auc": _mean_key(parity_4bit, "roc_auc"),
        "parity_4bit_balance": _mean_key(parity_4bit, "balance_hi"),
        "parity_1bit_auc": _mean_key(parity_1bit, "roc_auc"),
        "parity_1bit_balance": _mean_key(parity_1bit, "balance_hi"),
        "encode_dtype": "bfloat16",
    }
    write_csv(out_dir / "scorecard.csv", summary)
    write_csv(out_dir / "fold_metrics.csv", fold_rows)
    write_csv(out_dir / "train_oof_gap.csv", gaps)
    write_csv(out_dir / "quant_study.csv", study_flat)
    write_csv(out_dir / "coord_stats.csv", stat_rows)
    write_csv(out_dir / "collisions.csv", coll_detail + coll_detail_4)
    write_csv(out_dir / "quant_collisions.csv", coll_study)
    write_csv(out_dir / "errors.csv", mistakes)
    write_csv(out_dir / "selected_hypers.csv", chosen_rows)
    write_csv(out_dir / "fof_ood.csv", fof["rows"])
    write_csv(out_dir / "fof_channels.csv", fof["channels"])
    write_csv(out_dir / "fof_examples.csv", fof["examples"])
    write_csv(out_dir / "neighbors.csv", neighbor["rows"])
    write_csv(out_dir / "neighbor_summary.csv", neighbor["summary"])
    write_csv(out_dir / "neighbor_distances.csv", neighbor["dist_rows"])
    write_csv(out_dir / "lexical_auc.csv", lexical["auc"])
    write_csv(out_dir / "lexical_ngrams.csv", lexical["ngrams"])
    (out_dir / "config.json").write_text(json.dumps(config, indent=2))
    report = render_report(summary, gaps, study_flat, stat_rows, coll_detail, coll_sum, coll_sum_4, mistakes, fof, neighbor, lexical, config)
    path = out_dir / "SEMANTIC_AUDIT_REPORT.md"
    path.write_text(report)
    full = (not ns.max_groups) and folds == [0, 1, 2, 3, 4] and not ns.no_docs_copy
    if full:
        dest = DOCS_DIR / "SEMANTIC_AUDIT_REPORT.md"
        shutil.copyfile(path, dest)
        LOG.info("Copied report to %s", dest)
    subprocess.check_call(["python3", str(Path(__file__).with_name("plot_audit.py")), "--input-dir", str(out_dir)])
    LOG.info("Wrote %s", path)
    return {"report": path, "config": config}


def _mean_key(rows: Sequence[Mapping], key: str) -> float:
    vals = [float(r[key]) for r in rows if math.isfinite(float(r[key]))]
    return float(np.mean(vals)) if vals else math.nan


def _flatten_study(study_rows, coll_a, coll_b, models, pair_ids) -> tuple[list[dict], list[dict]]:
    """Mean the per-fold quant grid and the collision margins of each setting."""
    by_model = {int(m["fold"]): m for m in models}
    grouped: dict[tuple, list] = defaultdict(list)
    for row in study_rows:
        grouped[(row["method"], row["family"], row["center"], row["clip"])].append(row)
    flat, coll_rows = [], []
    for key, items in grouped.items():
        auc_m, auc_s = mean_std([i["auc"] for i in items])
        sep_m, sep_s = mean_std([i["separable_rate"] for i in items])
        bal_m, bal_s = mean_std([i["balance_hi"] for i in items])
        hard_m, _ = mean_std([i["cos99_auc"] for i in items])
        acc = np.zeros((len(pair_ids), len(CONFLICT_TYPES)))
        used = 0
        for item in items:
            model = by_model.get(int(item["fold"]))
            if model is None:
                continue
            rank = int(item["method"].rsplit("r", 1)[1])
            basis, slices = stack_blocks(model["pieces"][rank])
            za, zb = coll_a @ basis, coll_b @ basis
            if item["family"] == "1bit":
                dist = project_codes_pair(za, zb, slices, mode="1bit", shift=item["shift"], rotation=item["rotation"])
            else:
                dist = project_codes_pair(za, zb, slices, mode="4bit", lo=item["lo"], hi=item["hi"])
            acc += dist
            used += 1
        if used:
            acc /= used
            detail, summary = collision_rows(pair_ids, [""] * len(pair_ids), CONFLICT_TYPES, acc)
            for rec in detail:
                if rec["is_winner"] or rec["pair"] in (4, 6):
                    coll_rows.append({**rec, "method": key[0], "family": key[1], "center": key[2], "clip": key[3]})
            x_of_6, margin, pair4 = summary["x_of_6"], summary["pair6_margin"], summary["pair4"]
        else:
            x_of_6, margin, pair4 = math.nan, math.nan, math.nan
        flat.append({
            "method": key[0], "family": key[1], "center": key[2], "clip": key[3],
            "auc": auc_m, "auc_std": auc_s, "separable_rate": sep_m, "sep_std": sep_s,
            "balance_hi": bal_m, "balance_hi_std": bal_s, "cos99_auc": hard_m,
            "x_of_6": x_of_6, "pair6_margin": margin, "pair4": pair4,
        })
    return flat, coll_rows


def cosine_distance(vectors, ia, ib):
    a = np.asarray(vectors, dtype=np.float64)[ia]
    b = np.asarray(vectors, dtype=np.float64)[ib]
    a /= np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)
    b /= np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-12)
    return 1.0 - np.sum(a * b, axis=1)


def _fof(models, ns) -> dict[str, list]:
    triplets = load_fof_bench(1000, 42)
    texts = list(dict.fromkeys(t[k] for t in triplets for k in ("anchor", "positive", "negative")))
    vecs = load_harrier_cached_vectors(texts, STEP2_HARRIER_CACHE_DIR, CONTRADICTION_SENSITIVE_PROMPT)
    if vecs is None:
        raise FileNotFoundError("FOF-Bench prompted vectors are not in the Stage-1 step2 cache. Refusing to re-encode them.")
    index = {t: i for i, t in enumerate(texts)}
    matrix = np.stack([vecs[t] for t in texts]).astype(np.float64)
    ia = np.array([index[t["anchor"]] for t in triplets])
    ip = np.array([index[t["positive"]] for t in triplets])
    inn = np.array([index[t["negative"]] for t in triplets])
    src = np.array([t["source"] for t in triplets])
    specs = [("product/linf/r4", 4, "linf"), ("product/linf/r8", 8, "linf"), ("cpca/balanced/d32", 32, "cpca"), ("fisher/balanced/cons/d32", 32, "fisher"), ("cosine/1024", 0, "cosine")]
    rows, channels = [], []
    mean_pos = mean_neg = mean_ch_pos = mean_ch_neg = None
    for name, rank, kind in specs:
        fold_metrics = []
        acc_pos = np.zeros(len(triplets))
        acc_neg = np.zeros(len(triplets))
        acc_ch_pos = np.zeros((len(triplets), len(CONFLICT_TYPES)))
        acc_ch_neg = np.zeros_like(acc_ch_pos)
        for model in models:
            if kind == "cosine":
                d_pos = cosine_distance(matrix, ia, ip)
                d_neg = cosine_distance(matrix, ia, inn)
                ch_pos = ch_neg = np.zeros((len(triplets), 0))
            elif kind == "linf":
                basis, slices = stack_blocks(model["pieces"][rank])
                ch_pos = project_channel_distances(matrix, ia, ip, basis, slices)
                ch_neg = project_channel_distances(matrix, ia, inn, basis, slices)
                d_pos, d_neg = aggregate_linf(ch_pos), aggregate_linf(ch_neg)
            else:
                basis = model["cpca"] if kind == "cpca" else model["fisher"]
                d_pos = subspace_distance(matrix, ia, ip, basis)
                d_neg = subspace_distance(matrix, ia, inn, basis)
                ch_pos = ch_neg = np.zeros((len(triplets), 0))
            met = triplet_metrics(d_pos, d_neg)
            met.update({"method": name, "fold": model["fold"], "source": "all"})
            fold_metrics.append(met)
            for source in ("arxiv", "pubmed"):
                m = src == source
                part = triplet_metrics(d_pos[m], d_neg[m])
                part.update({"method": name, "fold": model["fold"], "source": source})
                fold_metrics.append(part)
            acc_pos += d_pos
            acc_neg += d_neg
            if ch_pos.shape[1]:
                acc_ch_pos += ch_pos
                acc_ch_neg += ch_neg
                aucs = channel_auc(ch_pos, ch_neg)
                fired = firing_rate(ch_neg)
                for c, cname in enumerate(CONFLICT_TYPES):
                    channels.append({"method": name, "fold": model["fold"], "channel": cname, "auc": float(aucs[c]), "firing_rate_negative": float(fired[c])})
        n_models = len(models)
        acc_pos /= n_models
        acc_neg /= n_models
        if name == "product/linf/r4":
            mean_pos, mean_neg = acc_pos, acc_neg
            mean_ch_pos, mean_ch_neg = acc_ch_pos / n_models, acc_ch_neg / n_models
        for source in ("all", "arxiv", "pubmed"):
            part = [r for r in fold_metrics if r["source"] == source]
            acc_m, acc_s = mean_std([r["triplet_accuracy"] for r in part])
            auc_m, auc_s = mean_std([r["roc_auc"] for r in part])
            rows.append({
                "method": name, "source": source, "n_triplets": part[0]["n_triplets"],
                "triplet_accuracy": acc_m, "accuracy_std": acc_s, "roc_auc": auc_m, "auc_std": auc_s,
            })
    examples = example_rows(triplets, mean_pos, mean_neg, mean_ch_pos, mean_ch_neg, CONFLICT_TYPES) if mean_pos is not None else []
    for row in examples:
        row["anchor_tokens"] = whitespace_tokens(row["anchor"])
    LOG.info("FOF product/linf/r4 accuracy %.3f AUC %.3f", next(r["triplet_accuracy"] for r in rows if r["method"] == "product/linf/r4" and r["source"] == "all"), next(r["roc_auc"] for r in rows if r["method"] == "product/linf/r4" and r["source"] == "all"))
    return {"rows": rows, "channels": channels, "examples": examples}


def _neighbors(ns, data_dir, table, pairs, models, pack, oof_dist) -> dict[str, list]:
    excluded = {normalize_doi(str(k)) for k in np.unique(table.group_key)}
    excluded |= {normalize_doi(p.get("doi", "")) for p in pairs}
    excluded.discard("")
    claims_csv = data_dir / "claims.csv"
    from ..fof.eval_fof_benchmark import load_embedding_row_index

    row_index = load_embedding_row_index(data_dir / "embeddings_ids.csv")
    LOG.info("Indexing claims outside %d excluded papers", len(excluded))
    emb_rows, doi_codes, _names = eligible_index(claims_csv, row_index, excluded)
    LOG.info("Eligible claims %d", len(emb_rows))
    mean, w = load_itq(PRODUCTION_ITQ)
    sampled = sample_pairs(emb_rows, doi_codes, data_dir / "embeddings.npy", mean, w, seed=42)
    cross = list(sampled["cross"]) + [(a, b, h, "nearest") for a, b, h in sampled["cross_nearest_fill"]]
    records = [("same_paper",) + item for item in sampled["same"]] + [("cross_paper",) + item for item in cross]
    needed = {a for _s, a, _b, _h, _band in records} | {b for _s, _a, b, _h, _band in records}
    info = texts_for_rows(claims_csv, row_index, needed)
    pair_rows = []
    texts = []
    text_index: dict[str, int] = {}
    for split, a, b, ham, band in records:
        ta, tb = info.get(a), info.get(b)
        if not ta or not tb or not ta["text"] or not tb["text"]:
            continue
        for rec in (ta, tb):
            if rec["text"] not in text_index:
                text_index[rec["text"]] = len(texts)
                texts.append(rec["text"])
        pair_rows.append({
            "split": split, "band": band, "hamming": int(ham),
            "doi_a": ta["doi"], "doi_b": tb["doi"],
            "claim_id_a": ta["claim_id"], "claim_id_b": tb["claim_id"],
            "text_a": ta["text"], "text_b": tb["text"],
            "ia": text_index[ta["text"]], "ib": text_index[tb["text"]],
        })
    LOG.info(
        "Neighbors same %d (candidates p50 %.1f) cross in-band %d nn p50 %.1f",
        len(sampled["same"]),
        percentiles(sampled["same_candidate_hamming"])["p50"],
        sampled["n_cross_in_band"],
        percentiles(sampled["cross_nn_hamming"])["p50"],
    )
    summary = [
        {"split": "same_paper_candidates", **percentiles(sampled["same_candidate_hamming"])},
        {"split": "same_paper_sampled", **percentiles([r["hamming"] for r in pair_rows if r["split"] == "same_paper"])},
        {"split": "cross_paper_nn", **percentiles(sampled["cross_nn_hamming"])},
        {"split": "cross_paper_sampled", **percentiles([r["hamming"] for r in pair_rows if r["split"] == "cross_paper"])},
    ]
    if not texts:
        return {"rows": pair_rows, "summary": summary, "dist_rows": []}
    cache_dir = PACKAGE_ROOT / "semantic_audit" / "cache"
    got = load_harrier_cached_vectors(texts, cache_dir, CONTRADICTION_SENSITIVE_PROMPT)
    spot = pack["texts"][:8]
    if got is None:
        if not ns.encode_missing:
            LOG.warning("Neighbor prompted vectors are missing. Re-run with --encode-missing.")
            return {"rows": pair_rows, "summary": summary, "dist_rows": []}
        LOG.info("Encoding %d neighbor texts in bfloat16", len(texts))
        encoded = encode_prompted(texts + spot, cache_dir)
        matrix = encoded[: len(texts)]
        cached = load_harrier_cached_vectors(spot, data_dir / "harrier_cache", CONTRADICTION_SENSITIVE_PROMPT)
        if cached is not None:
            ref = np.stack([cached[t] for t in spot])
            LOG.info("bfloat16 spot-check max abs diff vs pilot cache %.5f", float(np.max(np.abs(encoded[len(texts):] - ref))))
    else:
        matrix = np.stack([got[t] for t in texts]).astype(np.float64)
    ia = np.array([r["ia"] for r in pair_rows])
    ib = np.array([r["ib"] for r in pair_rows])
    acc = np.zeros((len(pair_rows), len(CONFLICT_TYPES)))
    acc4 = np.zeros_like(acc)
    for model in models:
        basis, slices = stack_blocks(model["pieces"][4])
        z = matrix @ basis
        acc += channel_l2(z[ia], z[ib], slices)
        q4 = four_bit_uniform(pack["X"] @ basis, model["train_text"], pack["ia"], pack["ib"], slices, clip="none")
        acc4 += project_codes_pair(z[ia], z[ib], slices, mode="4bit", lo=q4["lo"], hi=q4["hi"])
    acc /= len(models)
    acc4 /= len(models)
    dist = aggregate_linf(acc)
    dist4 = aggregate_linf(acc4)
    cos = 1.0 - cosine_distance(matrix, ia, ib)
    conflict = oof_dist[pack["y"] == 0]
    conflict = conflict[np.isfinite(conflict)]
    consensus = oof_dist[pack["y"] == 1]
    consensus = consensus[np.isfinite(consensus)]
    t80 = float(np.percentile(conflict, 20)) if conflict.size else math.nan
    t90 = float(np.percentile(conflict, 10)) if conflict.size else math.nan
    win = np.argmax(acc, axis=1)
    out_rows = []
    for i, rec in enumerate(pair_rows):
        out_rows.append({
            **{k: rec[k] for k in ("split", "band", "hamming", "doi_a", "doi_b", "claim_id_a", "claim_id_b", "text_a", "text_b")},
            "distance": float(dist[i]),
            "distance_4bit": float(dist4[i]),
            "prompted_cosine": float(cos[i]),
            "winning_channel": CONFLICT_TYPES[int(win[i])],
            "channel_distance": float(acc[i, win[i]]),
            **{f"ch_{name}": float(acc[i, c]) for c, name in enumerate(CONFLICT_TYPES)},
        })
    for split in ("same_paper", "cross_paper"):
        mask = np.array([r["split"] == split for r in out_rows])
        if not mask.any():
            continue
        d = dist[mask]
        summary.append({"split": f"{split}_distance", **percentiles(d), "frac_ge_t80": float(np.mean(d >= t80)), "frac_ge_t90": float(np.mean(d >= t90)), "t80": t80, "t90": t90})
        winners = [out_rows[i]["winning_channel"] for i in np.flatnonzero(mask) if dist[i] >= t80]
        for name in CONFLICT_TYPES:
            summary.append({"split": f"{split}_cross_t80", "channel": name, "n": int(sum(w == name for w in winners)), "n_cross": len(winners)})
    summary.append({"split": "pilot_conflict_distance", **percentiles(conflict), "t80": t80, "t90": t90})
    summary.append({"split": "pilot_consensus_distance", **percentiles(consensus)})
    dist_rows = [{"label": "conflict", "distance": float(v)} for v in conflict[:: max(len(conflict) // 4000, 1)]]
    dist_rows += [{"label": "consensus", "distance": float(v)} for v in consensus[:: max(len(consensus) // 4000, 1)]]
    dist_rows += [{"label": r["split"], "distance": r["distance"]} for r in out_rows]
    ranked = sorted(out_rows, key=lambda r: -r["distance"])
    for rank, rec in enumerate(ranked[:20], start=1):
        rec["extreme"] = f"high_{rank}"
    for rank, rec in enumerate(ranked[-20:], start=1):
        rec["extreme"] = f"low_{rank}"
    return {"rows": out_rows, "summary": summary, "dist_rows": dist_rows}


def _lexical(ns, pack, models, oof_product) -> dict[str, list]:
    LOG.info("Surface features on %d pairs", len(pack["y"]))
    text_a, text_b = _pair_texts(pack)
    features = surface_features(text_a, text_b)
    n = len(pack["y"])
    oof_surface = np.full(n, np.nan)
    oof_tfidf = {sl: np.full(n, np.nan) for sl in LEX_SLICES}
    oof_axis = {sl: np.full(n, np.nan) for sl in LEX_SLICES}
    oof_present = {sl: np.zeros(n, dtype=bool) for sl in LEX_SLICES}
    oof_filled = np.zeros(n, dtype=bool)
    ngram_rows = []
    axis_name = {sl: "" for sl in LEX_SLICES}
    for model in models:
        fold = int(model["fold"])
        tr = train_row_mask(pack["cv_fold"], pack["fit_ok"], fold)
        te = pack["cv_fold"] == fold
        oof_filled[te] = True
        LOG.info("Lexical fold %d choosing C", fold)
        C = choose_C(text_a, text_b, pack["y"], pack["group_idx"], pack["group_key"], tr, seed=42 + fold)
        oof_surface[te] = surface_scores(features, pack["y"], tr, C)[te]
        axis_sim = {}
        for conflict, (kind, rank) in WINNING_AXIS.items():
            axis_sim[conflict] = -_axis_distance(pack["delta"], model["q"], conflict, kind, rank)
        for sl in LEX_SLICES:
            train_slice = tr & pack["masks"][sl]
            fitted = probe_scores(text_a, text_b, pack["y"], train_slice, C=C)
            test_slice = te & pack["masks"][sl]
            oof_tfidf[sl][test_slice] = fitted["scores"][test_slice]
            triggers = top_ngrams(fitted["names"], fitted["coef"], 10)
            names = list(fitted["names"])
            idx = [names.index(term) for term, _c in triggers if term in names]
            if fitted["diff"] is not None:
                present = trigger_present(fitted["diff"], idx)
                oof_present[sl][test_slice] = present[test_slice]
            for rank, (term, coef) in enumerate(top_ngrams(fitted["names"], fitted["coef"], 15), start=1):
                ngram_rows.append({"slice": sl, "fold": fold, "source": "tfidf", "rank": rank, "ngram": term, "weight": coef, "C": C})
            if sl in WINNING_AXIS:
                sim = axis_sim[sl]
                axis_name[sl] = f"{WINNING_AXIS[sl][0]}/{sl}/r{WINNING_AXIS[sl][1]}"
            else:
                best_auc, best_sim, best_label = -math.inf, None, ""
                for conflict, (kind, rank) in WINNING_AXIS.items():
                    met = mask_metrics(pack["group_idx"], axis_sim[conflict], pack["y"], train_slice)
                    if math.isfinite(met["roc_auc"]) and met["roc_auc"] > best_auc:
                        best_auc, best_sim, best_label = met["roc_auc"], axis_sim[conflict], f"{kind}/{conflict}/r{rank}"
                sim = best_sim if best_sim is not None else np.full(n, np.nan)
                axis_name[sl] = best_label
            oof_axis[sl][test_slice] = sim[test_slice]
            if fitted["diff"] is not None and sl in WINNING_AXIS:
                kind, rank = WINNING_AXIS[sl]
                target = _axis_distance(pack["delta"], model["q"], sl, kind, rank)
                for rank_i, (term, weight) in enumerate(correlated_ngrams(fitted["diff"], target, fitted["names"], train_slice, 15), start=1):
                    ngram_rows.append({"slice": sl, "fold": fold, "source": "corr_axis", "rank": rank_i, "ngram": term, "weight": weight, "C": C})
        LOG.info("Lexical fold %d C=%.3g", fold, C)
    auc_rows = []
    for sl in LEX_SLICES:
        base = oof_filled & pack["masks"][sl]
        for subset, extra in (("all", base), ("trigger_present", base & oof_present[sl]), ("trigger_absent", base & ~oof_present[sl])):
            for method, scores in (
                ("tfidf_diff", oof_tfidf[sl]),
                ("linear_axis", oof_axis[sl]),
                ("product/linf/r4", oof_product),
                ("surface_diff", oof_surface),
            ):
                met = mask_metrics(pack["group_idx"], scores, pack["y"], extra)
                auc_rows.append({
                    "slice": sl, "subset": subset, "method": method, "axis": axis_name[sl],
                    "n_pos": met["n_pos"], "n_neg": met["n_neg"], "roc_auc": met["roc_auc"], "separable_rate": met["separable_rate"],
                })
    return {"auc": auc_rows, "ngrams": ngram_rows}


def _pair_texts(pack):
    texts = pack["texts"]
    return [texts[i] for i in pack["ia"]], [texts[i] for i in pack["ib"]]


def render_report(summary, gaps, study, stats, coll_detail, coll_sum, coll_sum_4, mistakes, fof, neighbor, lexical, config) -> str:
    def cell(encoder, method, mode, sl, key="auc_mean"):
        for row in summary:
            if row["encoder"] == encoder and row["method"] == method and row["mode"] == mode and row["slice"] == sl:
                return row[key]
        return math.nan

    def f3(x):
        return "-" if not isinstance(x, (int, float)) or not math.isfinite(float(x)) else f"{float(x):.3f}"

    lines = ["# Semantic audit: prompted product/linf/r4", ""]
    lines.append("Frozen Harrier, no SGD. The product bases were refit on the v1 train folds (`fit_excluded` papers left out) and checked against the published geometry run before anything else was scored. A higher continuous score is more paraphrase-like (`-L∞`). On triplets and collisions, a larger distance is the contradiction.")
    lines.append("")
    lines.append(
        f"Parity: continuous all {f3(config['parity_continuous_all'])} (published 0.866), "
        f"context vs min {f3(config['parity_context_vs_min'])} (0.754), "
        f"4-bit {f3(config['parity_4bit_auc'])} / balance {f3(config['parity_4bit_balance'])}, "
        f"1-bit {f3(config['parity_1bit_auc'])} / balance {f3(config['parity_1bit_balance'])}."
    )
    lines.append("")
    lines.append("## Scorecard")
    lines.append("")
    lines.append("| slice | cosine | r4 cont | r4 4-bit | r2 cont | r8 cont | raw r4 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for sl in ("all", "surface", "context", "matched_min", "matched_ctx", "surface_vs_ctx", "context_vs_min", *CONFLICT_TYPES, "cos>0.99", "cos>0.97"):
        vals = [
            cell("prompted", "cosine/1024", "continuous", sl),
            cell("prompted", "product/linf/r4", "continuous", sl),
            cell("prompted", "product/linf/r4", "4bit_uniform", sl),
            cell("prompted", "product/linf/r2", "continuous", sl),
            cell("prompted", "product/linf/r8", "continuous", sl),
            cell("raw", "product/linf/r4", "continuous", sl),
        ]
        lines.append("| " + sl + " | " + " | ".join(f3(v) for v in vals) + " |")
    lines.append("")
    lines.append("Train minus out-of-fold AUC for prompted `product/linf/r4`:")
    lines.append("")
    lines.append("| slice | cont train | cont OOF | gap | 4-bit train | 4-bit OOF | gap |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for sl in ("all", "surface_vs_ctx", "context_vs_min", "Number", "Certainty", "Scope"):
        def gap(mode, field):
            for row in gaps:
                if row["encoder"] == "prompted" and row["method"] == "product/linf/r4" and row["mode"] == mode and row["slice"] == sl:
                    return row[field]
            return math.nan
        lines.append(f"| {sl} | {f3(gap('continuous', 'train_auc'))} | {f3(gap('continuous', 'oof_auc'))} | {f3(gap('continuous', 'gap_auc'))} | {f3(gap('4bit_uniform', 'train_auc'))} | {f3(gap('4bit_uniform', 'oof_auc'))} | {f3(gap('4bit_uniform', 'gap_auc'))} |")
    lines.append("")
    lines.append("## 1-bit balance")
    lines.append("")
    lines.append("1-bit varies the train shift and then runs fresh ITQ. 4-bit varies only the train bin edges. The two factors are not crossed.")
    lines.append("")
    lines.append("| method | family | center | clip | AUC | sep | balance hi | cos>0.99 | X/6 | pair-6 margin | pair 4 |")
    lines.append("|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for row in study:
        if row["method"] not in ("product/linf/r4", "product/linf/r8"):
            continue
        lines.append(
            f"| {row['method']} | {row['family']} | {row['center']} | {row['clip']} | {f3(row['auc'])} | {f3(row['separable_rate'])} | {f3(row['balance_hi'])} | {f3(row['cos99_auc'])} | {row['x_of_6']} | {f3(row['pair6_margin'])} | {f3(row['pair4'])} |"
        )
    lines.append("")
    lines.append(_diagnosis(stats, study))
    lines.append("")
    lines.append("## Collisions")
    lines.append("")
    lines.append(f"Continuous L∞ X/6 = {coll_sum['x_of_6']}/6, pair-6 margin {f3(coll_sum['pair6_margin'])}, pair 4 distance {f3(coll_sum['pair4'])}. 4-bit uniform X/6 = {coll_sum_4['x_of_6']}/6, margin {f3(coll_sum_4['pair6_margin'])}.")
    lines.append("")
    lines.append("| pair | tag | winner | " + " | ".join(CONFLICT_TYPES) + " | L∞ |")
    lines.append("|---:|---|---|" + "---:|" * (len(CONFLICT_TYPES) + 1))
    by_pair: dict[int, list] = defaultdict(list)
    for row in coll_detail:
        by_pair[row["pair"]].append(row)
    for pid in sorted(by_pair):
        items = by_pair[pid]
        winner = next(r["channel"] for r in items if r["is_winner"])
        dists = " | ".join(f3(r["distance"]) for r in items)
        lines.append(f"| {pid} | {items[0]['tag']} | {winner} | {dists} | {f3(items[0]['linf'])} |")
    lines.append("")
    lines.append("Largest consensus distances and smallest conflict distances (out of fold):")
    lines.append("")
    lines.append("| kind | rank | subset | channel | distance | cosine | source | candidate |")
    lines.append("|---|---:|---|---|---:|---:|---|---|")
    for rec in mistakes:
        if rec["rank"] > 8:
            continue
        lines.append(
            f"| {rec['kind']} | {rec['rank']} | {rec['subset']} | {rec['winning_channel']} | {f3(rec['linf'])} | {f3(rec['prompted_cosine'])} | {_clip(rec['source_text'])} | {_clip(rec['candidate_text'])} |"
        )
    lines.append("")
    lines.append("## FOF-Bench")
    lines.append("")
    lines.append(f"Stage-1 references, not refit: prompted cosine AUC {FOF_REFS['prompted_cosine_auc']}, FOF-80M AUC {FOF_REFS['fof80m_auc']}. Correct triplet means `d(anchor, positive) < d(anchor, negative)`.")
    lines.append("")
    lines.append("| method | source | accuracy | AUC |")
    lines.append("|---|---|---:|---:|")
    for row in fof["rows"]:
        lines.append(f"| {row['method']} | {row['source']} | {f3(row['triplet_accuracy'])} | {f3(row['roc_auc'])} |")
    lines.append("")
    if fof["channels"]:
        lines.append("Mean per-channel AUC and how often that channel wins L∞ on the negative:")
        lines.append("")
        lines.append("| channel | AUC | firing |")
        lines.append("|---|---:|---:|")
        for name in CONFLICT_TYPES:
            part = [r for r in fof["channels"] if r["method"] == "product/linf/r4" and r["channel"] == name]
            if not part:
                continue
            lines.append(f"| {name} | {f3(np.mean([r['auc'] for r in part]))} | {f3(np.mean([r['firing_rate_negative'] for r in part]))} |")
        lines.append("")
    for rec in fof["examples"]:
        lines.append(f"- **{rec['kind']}** ({rec['source']}, margin {f3(rec['margin'])}, winner {rec['winning_channel']}, tokens {rec['anchor_tokens']}/{rec['positive_tokens']}/{rec['negative_tokens']}). Positive distances: " + ", ".join(f"{name} {f3(rec.get(f'pos_{name}'))}" for name in CONFLICT_TYPES) + ". Negative: " + ", ".join(f"{name} {f3(rec.get(f'neg_{name}'))}" for name in CONFLICT_TYPES) + f". Anchor: {_clip(rec['anchor'])}")
    lines.append("")
    lines.append("## Real neighbors")
    lines.append("")
    for row in neighbor["summary"]:
        if "p50" in row and "channel" not in row:
            extra = ""
            if "frac_ge_t80" in row:
                extra = f", fraction above the 80% conflict-recall threshold {f3(row['frac_ge_t80'])}, above 90% {f3(row['frac_ge_t90'])}"
            lines.append(f"- `{row['split']}` n={row.get('n', '-')} p10 {f3(row.get('p10'))} p50 {f3(row.get('p50'))} p90 {f3(row.get('p90'))}{extra}")
    lines.append("")
    lines.append("| split | band | Hamming | channel | distance | cosine | doi | text a | text b |")
    lines.append("|---|---|---:|---|---:|---:|---|---|---|")
    for rec in neighbor["rows"]:
        tag = str(rec.get("extreme", ""))
        if not tag:
            continue
        rank = int(tag.split("_")[1])
        if rank > 5:
            continue
        lines.append(f"| {rec['split']} | {rec['band']} | {rec['hamming']} | {rec['winning_channel']} | {f3(rec['distance'])} | {f3(rec['prompted_cosine'])} | {rec['doi_a'][:24]} | {_clip(rec['text_a'])} | {_clip(rec['text_b'])} |")
    lines.append("")
    lines.append("## Lexical shortcuts")
    lines.append("")
    lines.append("TF-IDF uses `|tf(a) − tf(b)|` times a train-only idf. Trigger n-grams are the top 10 coefficients on that outer train fold. Edit distance is capped at 120 characters.")
    lines.append("")
    lines.append("| slice | subset | n_pos | n_neg | TF-IDF | axis | product r4 | surface |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
    for sl in LEX_SLICES:
        for subset in ("all", "trigger_present", "trigger_absent"):
            vals = {}
            counts = None
            for row in lexical["auc"]:
                if row["slice"] == sl and row["subset"] == subset:
                    vals[row["method"]] = row["roc_auc"]
                    counts = (row["n_pos"], row["n_neg"])
            if counts is None:
                continue
            lines.append(
                f"| {sl} | {subset} | {counts[0]} | {counts[1]} | {f3(vals.get('tfidf_diff'))} | {f3(vals.get('linear_axis'))} | {f3(vals.get('product/linf/r4'))} | {f3(vals.get('surface_diff'))} |"
            )
    lines.append("")
    lines.append("Top TF-IDF-diff n-grams (mean |weight| across folds) and the n-grams that track the linear axis:")
    lines.append("")
    for sl in CONFLICT_TYPES:
        coefs = _ngram_rank(lexical["ngrams"], sl, "tfidf")
        corrs = _ngram_rank(lexical["ngrams"], sl, "corr_axis")
        lines.append(f"- **{sl}** TF-IDF: " + ", ".join(f"`{t}` ({f3(w)})" for t, w in coefs[:8]))
        lines.append(f"  axis correlation: " + ", ".join(f"`{t}` ({f3(w)})" for t, w in corrs[:8]))
    lines.append("")
    lines.append("## Go / No-Go")
    lines.append("")
    lines.append(_verdict(summary, fof, neighbor, lexical))
    lines.append("")
    return "\n".join(lines) + "\n"


def _clip(text: str, n: int = 140) -> str:
    flat = " ".join(str(text).split())
    flat = flat.replace("|", "/")
    return flat if len(flat) <= n else flat[: n - 1] + "…"


def _ngram_rank(rows, sl, source):
    acc = defaultdict(list)
    for row in rows:
        if row["slice"] == sl and row["source"] == source:
            acc[row["ngram"]].append(abs(float(row["weight"])))
    ranked = sorted(acc, key=lambda t: -float(np.mean(acc[t])))
    return [(t, float(np.mean(acc[t]))) for t in ranked[:15]]


def _diagnosis(stats, study) -> str:
    train = [r for r in stats if r["method"] == "product/linf/r4" and r["split"] == "train"]
    if not train:
        return "Coordinate stats were not recorded."
    sign = np.array([r["sign_on_rate"] for r in train])
    means = np.array([abs(r["mean"]) for r in train])
    tail = np.array([r["max"] - r["p99"] for r in train])
    body = np.array([r["p99"] - r["p50"] for r in train])
    onebit = {r["center"]: r for r in study if r["method"] == "product/linf/r4" and r["family"] == "1bit"}
    four = {r["clip"]: r for r in study if r["method"] == "product/linf/r4" and r["family"] == "4bit"}
    parts = [
        f"Train coordinates sit off zero: median |mean| {np.median(means):.3f}, median raw sign-on rate {np.median(sign):.3f}, fraction of coordinates with sign-on rate above 0.99 {np.mean(sign > 0.99):.3f}.",
    ]
    if "none" in onebit and "median" in onebit:
        parts.append(
            f"Uncentered 1-bit ITQ balance hi {onebit['none']['balance_hi']:.3f}; mean-center {onebit.get('mean', {}).get('balance_hi', float('nan')):.3f}; median-center {onebit['median']['balance_hi']:.3f}."
        )
        if onebit["none"]["balance_hi"] > 0.95 and onebit["median"]["balance_hi"] < 0.85:
            parts.append("The collapsed bit is the uncentered sign split. Median-centering before ITQ is enough to bring the on-rate back; this is not a bug in the bin helper.")
        elif onebit["median"]["balance_hi"] > 0.95:
            parts.append("Median-centering does not restore the bit. The collapse survives the shift, so the rotation itself is pinning a coordinate.")
    if "none" in four and "p1-p99" in four:
        parts.append(
            f"4-bit unclipped AUC {four['none']['auc']:.3f} (X/6 {four['none']['x_of_6']}, pair-6 margin {four['none']['pair6_margin']:.3f}); "
            f"p1–p99 AUC {four['p1-p99']['auc']:.3f} (X/6 {four['p1-p99']['x_of_6']}, margin {four['p1-p99']['pair6_margin']:.3f}). "
            f"Median (max−p99) / (p99−p50) is {np.median(tail / np.maximum(body, 1e-9)):.2f}, so the outer percentile is where a few coordinates run away."
        )
    return " ".join(parts)


def _verdict(summary, fof, neighbor, lexical) -> str:
    def auc(method, mode, sl, encoder="prompted"):
        for row in summary:
            if row["encoder"] == encoder and row["method"] == method and row["mode"] == mode and row["slice"] == sl:
                return float(row["auc_mean"])
        return math.nan

    fof_row = next((r for r in fof["rows"] if r["method"] == "product/linf/r4" and r["source"] == "all"), None)
    fof_auc = float(fof_row["roc_auc"]) if fof_row else math.nan
    fof_acc = float(fof_row["triplet_accuracy"]) if fof_row else math.nan
    style = auc("product/linf/r4", "continuous", "surface_vs_ctx")
    cross_rates = [r for r in neighbor["summary"] if str(r.get("split", "")).endswith("_distance") and "frac_ge_t80" in r]
    neighbor_rate = max((float(r["frac_ge_t80"]) for r in cross_rates), default=math.nan)
    absent = []
    for sl in CONFLICT_TYPES:
        prod = tfidf = math.nan
        n_pos = n_neg = 0
        for row in lexical["auc"]:
            if row["slice"] == sl and row["subset"] == "trigger_absent":
                n_pos, n_neg = int(row["n_pos"]), int(row["n_neg"])
                if row["method"] == "product/linf/r4":
                    prod = float(row["roc_auc"])
                if row["method"] == "tfidf_diff":
                    tfidf = float(row["roc_auc"])
        if n_pos >= 30 and n_neg >= 30 and math.isfinite(prod):
            absent.append(prod >= 0.65 and prod >= tfidf + 0.05)
    n_absent_ok = int(sum(absent))
    gates = {
        "FOF-Bench": math.isfinite(fof_auc) and fof_auc >= 0.50 and fof_acc >= 0.45,
        "surface_vs_ctx": math.isfinite(style) and style >= 0.95,
        "neighbors": (not cross_rates) or (math.isfinite(neighbor_rate) and neighbor_rate < 0.25),
        "trigger_absent": n_absent_ok >= 5,
    }
    call = "PASS" if all(gates.values()) else ("FAIL" if not any(gates.values()) else "MIXED")
    detail = ", ".join(f"{name} {'ok' if ok else 'no'}" for name, ok in gates.items())
    if call == "PASS":
        nxt = "Proceed with M_topic (256-bit raw PCA-ITQ) times M_fact (28-d prompted product/linf, continuous or 4-bit uniform). Next work is Scope and compression."
    elif call == "FAIL":
        nxt = "Do not ship this product map. The shortcut checks failed; the next geometry is multi-vector / late interaction, or an asymmetric cone, trained on more than one generator."
    else:
        nxt = "Mixed. Keep the map only on the gates that passed, and do not treat it as a general factual coordinate until the failed gate is understood."
    return (
        f"**{call}.** Gates (FOF AUC≥0.50 and accuracy≥0.45, surface-vs-ctx AUC≥0.95, "
        f"neighbor mass above the 80% conflict-recall threshold <0.25, trigger-absent product AUC≥0.65 and ≥ TF-IDF+0.05 on at least 5 conflict types): {detail}. "
        f"FOF AUC {fof_auc:.3f}, accuracy {fof_acc:.3f}. surface vs ctx {style:.3f}. "
        f"Neighbor crossing rate {neighbor_rate:.3f}. Trigger-absent types held: {n_absent_ok}/{len(absent) or 7}. {nxt}"
    )


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", default=None)
    p.add_argument("--splits-dir", default=str(SPLITS_DIR))
    p.add_argument("--out-dir", default=str(RESULTS_DIR))
    p.add_argument("--folds", type=int, nargs="*", default=None)
    p.add_argument("--max-groups", type=int, default=0)
    p.add_argument("--collisions", default=str(FIXTURES_DIR / "collision_pairs.json"))
    p.add_argument("--refit", action="store_true")
    p.add_argument("--encode-missing", action="store_true")
    p.add_argument("--skip-fof", action="store_true")
    p.add_argument("--skip-neighbors", action="store_true")
    p.add_argument("--skip-lexical", action="store_true")
    p.add_argument("--no-docs-copy", action="store_true")
    ns = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run(ns)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
