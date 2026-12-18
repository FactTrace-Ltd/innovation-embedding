"""Stage 2, rung 2A: a residual linear adapter on frozen Harrier vectors (Step-2 scorer only).

``f(x) = normalize(x + ΔW x)`` with ``ΔW`` initialized to zero, so the untrained adapter
reproduces the frozen cosine exactly. It is trained on cached 1024-d vectors (no encoder forward
pass) with a triplet or multiple-negatives loss at temperature 0.05 plus a Frobenius penalty
``α‖ΔW‖²`` that pulls it back to the identity. ``α`` is swept and chosen on ``val`` only.

**This script does not train unless you pass ``--confirm-train``.** Without it, it prints the
plan (data sizes, length distributions, the sweep) and exits.

Usage (from the FactTrace-Prod repo root)::

    # Plan only: nothing is fitted.
    PYTHONPATH=$(pwd) FG_DATA_DIR=/home/ubuntu/data/factual_geometry \\
        .venv/bin/python -m experiments.factual_geometry.step2.train_linear_adapter --input-cache prompted

    # Train, select on val, export. The locked test split is not touched.
    ... train_linear_adapter --input-cache prompted --general-mix-ratio 0.2 --confirm-train

The adapted vectors are for Step-2 scoring only. Step-1 retrieval stays frozen raw Harrier.
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from ..encoder import l2_normalize
from ..fof.eval_fof_benchmark import (
    CONTRADICTION_SENSITIVE_PROMPT,
    load_corpus_slice,
    load_embedding_row_index,
    load_harrier_cached_vectors,
    load_stored_rows,
)
from ..loaders import _default_local_dir, collect_unique_texts, load_claim_groups
from ..metrics import roc_auc
from ..paths import ADAPTATION_DIR, SPLITS_DIR
from .adaptation import (
    GENERAL_MIX_RATIOS,
    TEMPERATURE,
    BalancedBatchSampler,
    TripletSet,
    anchor_loss,
    build_triplets,
    export_adapter_npz,
    length_distribution,
    mnrl_loss,
    overfit_flag,
    require_confirmation,
    selection_objective,
    triplet_loss,
)
from .data import PairTable, build_pair_table, restrict
from .splits import DEFAULT_SEED, load_splits

LOG = logging.getLogger("step2.linear_adapter")

ALPHA_GRID = (1e-1, 1e-2, 1e-3, 1e-4)
INPUT_CACHES = {"raw": None, "prompted": CONTRADICTION_SENSITIVE_PROMPT}


@dataclass
class AdapterConfig:
    input_cache: str = "prompted"
    loss: str = "mnrl"  # "mnrl" | "triplet"
    temperature: float = TEMPERATURE
    margin: float = 0.1
    alpha: float = 1e-2
    general_mix_ratio: float = 0.0
    lr: float = 1e-4
    batch_size: int = 128
    max_epochs: int = 20
    evals_per_epoch: int = 4
    patience: int = 6  # evaluations without improvement before stopping
    regression_penalty: float = 1.0
    seed: int = DEFAULT_SEED
    device: str | None = None


@dataclass
class AdapterResult:
    delta_w: np.ndarray
    config: AdapterConfig
    best_step: int
    best_objective: dict[str, float]
    baseline_objective: dict[str, float]
    history: list[dict[str, Any]] = field(default_factory=list)
    stopped_early: bool = False


def apply_adapter(x: np.ndarray, delta_w: np.ndarray) -> np.ndarray:
    """``normalize(x + ΔW x)`` for row vectors ``x``, rescaled to the norm of ``x``.

    Harrier vectors are unit length, so this is ``normalize(x + ΔW x)``. Keeping the input norm
    instead of renormalizing makes a zero ``ΔW`` return ``x`` bit for bit, so the untrained
    adapter reproduces the frozen cosine exactly.
    """
    x = np.asarray(x, dtype=np.float32)
    y = x + x @ np.asarray(delta_w, dtype=np.float32).T
    norm_x = np.linalg.norm(x, axis=1, keepdims=True)
    norm_y = np.linalg.norm(y, axis=1, keepdims=True)
    return (y * (norm_x / np.where(norm_y > 1e-12, norm_y, 1.0))).astype(np.float32)


def adapter_pair_scores(table: PairTable, vec_map: Mapping[str, np.ndarray], delta_w: np.ndarray) -> np.ndarray:
    """Step-2 score of every pair: cosine of the adapted source and candidate vectors."""
    a = apply_adapter(np.stack([vec_map[t] for t in table.source_text]), delta_w).astype(np.float64)
    b = apply_adapter(np.stack([vec_map[t] for t in table.cand_text]), delta_w).astype(np.float64)
    return np.einsum("ij,ij->i", a, b)


def _triplet_auc(X: np.ndarray, triplets: TripletSet, delta_w: np.ndarray, max_items: int = 20000, seed: int = 0) -> float:
    """Pooled AUC of paraphrase vs contradiction cosines on a sample of triplets."""
    idx = np.arange(len(triplets))
    if len(idx) > max_items:
        idx = np.random.RandomState(seed).choice(idx, max_items, replace=False)
    Z = apply_adapter(X, delta_w).astype(np.float64)
    a, p, n = Z[triplets.anchor[idx]], Z[triplets.pos[idx]], Z[triplets.neg[idx]]
    return roc_auc(np.einsum("ij,ij->i", a, p), np.einsum("ij,ij->i", a, n))


def train_adapter(
    train: TripletSet,
    train_vectors: np.ndarray,
    val_table: PairTable,
    val_vec_map: Mapping[str, np.ndarray],
    config: AdapterConfig,
    *,
    general_vectors: np.ndarray | None = None,
    confirm_train: bool = False,
) -> AdapterResult:
    """Fit ``ΔW`` on ``train`` and keep the step with the best balanced objective on ``val``.

    ``train_vectors`` holds the frozen vectors of ``train.texts``. ``general_vectors`` are frozen
    vectors of general corpus claims for the anchor term (needed when ``general_mix_ratio > 0``).
    """
    require_confirmation(confirm_train, "Linear adapter training")
    import torch

    if config.general_mix_ratio > 0 and general_vectors is None:
        raise ValueError("general_mix_ratio > 0 needs general_vectors")
    torch.manual_seed(config.seed)
    device = config.device or ("cuda" if torch.cuda.is_available() else "cpu")
    X = torch.from_numpy(np.asarray(train_vectors, dtype=np.float32)).to(device)
    G = torch.from_numpy(np.asarray(general_vectors, dtype=np.float32)).to(device) if general_vectors is not None else None
    dim = X.shape[1]
    delta = torch.zeros(dim, dim, device=device, requires_grad=True)
    opt = torch.optim.Adam([delta], lr=config.lr)
    sampler = BalancedBatchSampler(train, config.batch_size, seed=config.seed)
    rng = np.random.RandomState(config.seed + 1)
    n_general = int(round(config.general_mix_ratio * config.batch_size))

    def adapt(v):
        y = v + v @ delta.T
        return y * (v.norm(dim=-1, keepdim=True) / y.norm(dim=-1, keepdim=True).clamp_min(1e-12))

    zero = np.zeros((dim, dim), dtype=np.float32)
    base_obj, base_rows = selection_objective(val_table, adapter_pair_scores(val_table, val_vec_map, zero), None)
    best = {"objective": base_obj, "step": 0, "delta": zero}
    history: list[dict[str, Any]] = [{"step": 0, "epoch": 0.0, **{f"val_{k}": v for k, v in base_obj.items()}}]
    steps_per_epoch = sampler.batches_per_epoch()
    eval_every = max(1, steps_per_epoch // config.evals_per_epoch)
    since_best = 0
    stopped = False
    for step in range(1, config.max_epochs * steps_per_epoch + 1):
        idx = sampler.sample()
        a, p, n = adapt(X[train.anchor[idx]]), adapt(X[train.pos[idx]]), adapt(X[train.neg[idx]])
        task = mnrl_loss(a, p, n, config.temperature) if config.loss == "mnrl" else triplet_loss(a, p, n, config.margin)
        reg = config.alpha * (delta**2).sum()
        loss = task + reg
        anchor = torch.zeros((), device=device)
        if n_general:
            g = G[torch.from_numpy(rng.randint(0, G.shape[0], n_general)).to(device)]
            anchor = anchor_loss(adapt(g), g)
            loss = (1.0 - config.general_mix_ratio) * task + config.general_mix_ratio * anchor + reg
        opt.zero_grad()
        loss.backward()
        opt.step()

        if step % eval_every == 0:
            d = delta.detach().cpu().numpy()
            val_scores = adapter_pair_scores(val_table, val_vec_map, d)
            obj, _rows = selection_objective(val_table, val_scores, base_rows, penalty=config.regression_penalty)
            train_auc = _triplet_auc(train_vectors, train, d)
            val_auc = roc_auc(val_scores[val_table.y == 1], val_scores[val_table.y == 0])
            history.append(
                {
                    "step": step,
                    "epoch": step / steps_per_epoch,
                    "loss": float(loss.detach()),
                    "task_loss": float(task.detach()),
                    "anchor_loss": float(anchor.detach()),
                    "frobenius": float(np.sqrt((d.astype(np.float64) ** 2).sum())),
                    "train_auc": train_auc,
                    "val_auc": val_auc,
                    "overfit_flag": overfit_flag(train_auc, val_auc),
                    **{f"val_{k}": v for k, v in obj.items()},
                }
            )
            if obj["objective"] > best["objective"]["objective"] + 1e-5:
                best = {"objective": obj, "step": step, "delta": d.copy()}
                since_best = 0
            else:
                since_best += 1
                if since_best >= config.patience:
                    stopped = True
                    break
    return AdapterResult(
        delta_w=best["delta"],
        config=config,
        best_step=int(best["step"]),
        best_objective=best["objective"],
        baseline_objective=base_obj,
        history=history,
        stopped_early=stopped,
    )


def sweep_alpha(
    train: TripletSet,
    train_vectors: np.ndarray,
    val_table: PairTable,
    val_vec_map: Mapping[str, np.ndarray],
    config: AdapterConfig,
    alphas: Sequence[float] = ALPHA_GRID,
    *,
    general_vectors: np.ndarray | None = None,
    confirm_train: bool = False,
) -> tuple[AdapterResult, list[dict[str, Any]]]:
    """Train once per ``α`` and return the run with the best balanced validation objective."""
    require_confirmation(confirm_train, "Linear adapter α sweep")
    runs = []
    table = []
    for alpha in alphas:
        cfg = AdapterConfig(**{**asdict(config), "alpha": alpha})
        res = train_adapter(train, train_vectors, val_table, val_vec_map, cfg, general_vectors=general_vectors, confirm_train=True)
        runs.append(res)
        table.append({"alpha": alpha, "best_step": res.best_step, "stopped_early": res.stopped_early, **{f"val_{k}": v for k, v in res.best_objective.items()}})
        LOG.info("alpha=%g: best val objective %.4f at step %d", alpha, res.best_objective["objective"], res.best_step)
    best = max(runs, key=lambda r: r.best_objective["objective"])
    return best, table


def fit_adapted_itq(delta_w: np.ndarray, corpus_vectors: np.ndarray, *, bits: int = 256, iters: int = 50, sample: int = 50000, seed: int = 42):
    """Fresh ``d -> bits`` PCA-ITQ on *adapted* corpus vectors. The production fit is never reused or touched."""
    from ..fof.eval_fof_benchmark import fit_itq

    return fit_itq(apply_adapter(corpus_vectors, delta_w), bits=bits, iters=iters, sample=sample, seed=seed)


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", default=str(_default_local_dir()))
    p.add_argument("--splits-dir", default=str(SPLITS_DIR))
    p.add_argument("--output-dir", default=str(ADAPTATION_DIR / "linear_adapter"))
    p.add_argument("--input-cache", default="prompted", choices=sorted(INPUT_CACHES), help="Frozen Harrier vectors the adapter sits on.")
    p.add_argument("--loss", default="mnrl", choices=("mnrl", "triplet"))
    p.add_argument("--alphas", type=float, nargs="+", default=list(ALPHA_GRID), help="Frobenius-decay strengths swept on val.")
    p.add_argument("--general-mix-ratio", type=float, default=0.0, choices=GENERAL_MIX_RATIOS)
    p.add_argument("--general-size", type=int, default=20000, help="General corpus claims for the anchor term (raw input cache only).")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--max-epochs", type=int, default=20)
    p.add_argument("--patience", type=int, default=6)
    p.add_argument("--fit-itq", action="store_true", help="Also fit a fresh 1024 -> 256 PCA-ITQ on adapted corpus vectors and export c, W.")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--device", default=None)
    p.add_argument("--confirm-train", action="store_true", help="Required to fit anything. Without it only the plan is printed.")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    ns = _parse_args(argv)
    data_dir = Path(ns.data_dir)
    groups = load_claim_groups(str(data_dir / "pilot_stage"), dataset_format="pilot_csv")
    table = build_pair_table(groups, load_splits(ns.splits_dir))
    vec_map = load_harrier_cached_vectors(collect_unique_texts(groups), data_dir / "harrier_cache", INPUT_CACHES[ns.input_cache])
    if vec_map is None:
        raise SystemExit(f"Harrier cache for --input-cache {ns.input_cache} does not cover the pilot texts.")
    train = build_triplets(table, "train")
    val_table, _idx = restrict(table, (table.split == "val") & table.fit_ok)
    config = AdapterConfig(
        input_cache=ns.input_cache, loss=ns.loss, general_mix_ratio=ns.general_mix_ratio, lr=ns.lr, batch_size=ns.batch_size,
        max_epochs=ns.max_epochs, patience=ns.patience, seed=ns.seed, device=ns.device,
    )
    plan = {
        "rung": "2A linear adapter (Step-2 scorer only; Step 1 stays frozen raw Harrier)",
        "config": asdict(config),
        "alphas": ns.alphas,
        "train_triplets": len(train),
        "train_source_claims": len(set(train.seed_id.tolist())),
        "val_groups": len(val_table.groups),
        "val_pairs": len(val_table),
        "parameters": int(next(iter(vec_map.values())).shape[0]) ** 2,
        "length_distribution": length_distribution(table, "train") + length_distribution(table, "val"),
        "test_split": "locked: not read by this script",
    }
    if not ns.confirm_train:
        print(json.dumps(plan, indent=2))
        LOG.warning("Plan only. Nothing was fitted. Pass --confirm-train to train.")
        return 0

    general = None
    if ns.general_mix_ratio > 0:
        if ns.input_cache != "raw":
            raise SystemExit("--general-mix-ratio needs general vectors in the adapter's input space. Stored corpus vectors are raw Harrier; use --input-cache raw or encode a prompted general sample first.")
        row_index = load_embedding_row_index(data_dir / "embeddings_ids.csv")
        ids, _texts = load_corpus_slice(data_dir / "claims.csv", size=ns.general_size, seed=ns.seed, exclude_texts=set(collect_unique_texts(groups)), allowed_ids=row_index)
        general = l2_normalize(load_stored_rows(data_dir / "embeddings.npy", row_index, ids))

    X = np.stack([vec_map[t] for t in train.texts])
    best, sweep = sweep_alpha(train, X, val_table, vec_map, config, ns.alphas, general_vectors=general, confirm_train=True)
    c = W = None
    itq_stats: dict[str, Any] = {}
    if ns.fit_itq:
        if ns.input_cache != "raw" or general is None:
            raise SystemExit("--fit-itq needs raw general corpus vectors: use --input-cache raw with --general-mix-ratio > 0.")
        c, W, itq_stats = fit_adapted_itq(best.delta_w, general)
    out_dir = Path(ns.output_dir)
    name = f"linear_adapter_{ns.input_cache}_mix{ns.general_mix_ratio:g}"
    path = export_adapter_npz(out_dir / f"{name}.npz", best.delta_w, c=c, W=W, meta={"config": asdict(best.config), "best_step": best.best_step})
    (out_dir / f"{name}.json").write_text(
        json.dumps({"plan": plan, "alpha_sweep": sweep, "selected": asdict(best.config), "best_objective": best.best_objective, "baseline_objective": best.baseline_objective, "history": best.history, "itq": itq_stats}, indent=2)
        + "\n"
    )
    LOG.info("Exported %s (selected on val; evaluate test and the OOD gates once with eval_wise_ft.py)", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
