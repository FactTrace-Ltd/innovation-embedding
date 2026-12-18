"""Stage 2, rung 2B: LoRA fine-tuning of Harrier as a Step-2 scorer (not a Step-1 retriever).

Low-rank adapters (``r`` in {8, 16}, dropout in {0.05, 0.1}) are trained with
``CachedMultipleNegativesRankingLoss`` at temperature 0.05, linear warmup and cosine decay. The
balanced validation objective is evaluated every quarter epoch, the best step is kept, and
every evaluation where ``train AUC - val AUC > 0.05`` is flagged.

**Status: written but never executed.** ``peft`` is not in the locked environment, so the
training loop below has not been run. To enable it, add ``peft`` to ``requirements.txt`` and
run ``make lock`` (never ``pip install`` into ``.venv``). The schedule, the evaluation cadence
and the LoRA-weight helpers are unit-tested; the loop itself needs a first supervised run.

**This script does not train unless you pass ``--confirm-train``.** Without it, it prints the
plan and the preflight result and exits.

Usage (from the FactTrace-Prod repo root)::

    PYTHONPATH=$(pwd) FG_DATA_DIR=/home/ubuntu/data/factual_geometry \\
        .venv/bin/python -m experiments.factual_geometry.step2.train_lora_harrier --rank 8 --dropout 0.05
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from ..encoder import DEFAULT_MODEL_NAME
from ..fof.eval_fof_benchmark import CONTRADICTION_SENSITIVE_PROMPT
from ..loaders import _default_local_dir, load_claim_groups
from ..metrics import roc_auc
from ..paths import ADAPTATION_DIR, SPLITS_DIR
from .adaptation import (
    GENERAL_MIX_RATIOS,
    TEMPERATURE,
    BalancedBatchSampler,
    build_triplets,
    length_distribution,
    overfit_flag,
    require_confirmation,
    safe_output_path,
    selection_objective,
)
from .data import build_pair_table, pair_cosine, restrict
from .splits import DEFAULT_SEED, load_splits

LOG = logging.getLogger("step2.lora")

RANKS = (8, 16)
DROPOUTS = (0.05, 0.1)
PROMPTS = {"raw": None, "prompted": CONTRADICTION_SENSITIVE_PROMPT}


@dataclass
class LoraRunConfig:
    model_name: str = DEFAULT_MODEL_NAME
    prompt: str = "prompted"
    rank: int = 8
    lora_alpha: int = 16
    dropout: float = 0.05
    target_modules: tuple[str, ...] = ("q_proj", "v_proj")
    temperature: float = TEMPERATURE
    general_mix_ratio: float = 0.0
    lr: float = 1e-4
    warmup_ratio: float = 0.1
    batch_size: int = 64
    mini_batch_size: int = 16  # GradCache chunk: bounds GPU memory, not the number of in-batch negatives
    epochs: int = 3
    evals_per_epoch: int = 4
    patience: int = 4
    seed: int = DEFAULT_SEED


def lr_at_step(step: int, total_steps: int, base_lr: float, warmup_ratio: float) -> float:
    """Linear warmup to ``base_lr`` then cosine decay to zero."""
    warmup = max(1, int(round(warmup_ratio * total_steps)))
    if step < warmup:
        return base_lr * (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, total_steps - warmup))
    return base_lr * 0.5 * (1.0 + math.cos(math.pi * progress))


def eval_steps(steps_per_epoch: int, epochs: int, evals_per_epoch: int = 4) -> list[int]:
    """1-based steps at which validation runs: every ``1 / evals_per_epoch`` of an epoch."""
    total = steps_per_epoch * epochs
    every = steps_per_epoch / evals_per_epoch
    return sorted({min(total, max(1, int(round(every * i)))) for i in range(1, epochs * evals_per_epoch + 1)})


def lora_parameters(named_parameters: Mapping[str, Any] | Sequence[tuple[str, Any]]) -> dict[str, Any]:
    """The LoRA weights of a model: every parameter whose name carries a ``lora_`` component."""
    items = named_parameters.items() if isinstance(named_parameters, Mapping) else named_parameters
    return {name: value for name, value in items if "lora_" in name}


def preflight() -> dict[str, Any]:
    """What a LoRA run needs and whether this machine has it. Nothing is imported or loaded."""
    out: dict[str, Any] = {name: importlib.util.find_spec(name) is not None for name in ("peft", "torch", "sentence_transformers")}
    out["ready"] = all(out.values())
    if not out["peft"]:
        out["action"] = "Add peft to requirements.txt and run `make lock`; do not pip install into .venv."
    return out


def train_lora(table, config: LoraRunConfig, output_dir: Path, *, confirm_train: bool = False) -> dict[str, Any]:
    """LoRA training loop (GradCache MNRL, balanced batches, quarter-epoch validation, early stop).

    Never executed so far: see the module docstring.
    """
    require_confirmation(confirm_train, "LoRA training")
    check = preflight()
    if not check["ready"]:
        raise RuntimeError(f"LoRA training is not available here: {check}")

    import torch
    from peft import LoraConfig, TaskType
    from sentence_transformers import SentenceTransformer
    from sentence_transformers.losses import CachedMultipleNegativesRankingLoss
    from sentence_transformers.util import batch_to_device

    out_dir = safe_output_path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(config.seed)
    prompt = PROMPTS[config.prompt] or ""
    model = SentenceTransformer(config.model_name, model_kwargs={"dtype": torch.float32})
    model.add_adapter(
        LoraConfig(task_type=TaskType.FEATURE_EXTRACTION, r=config.rank, lora_alpha=config.lora_alpha, lora_dropout=config.dropout, target_modules=list(config.target_modules))
    )
    params = [p for n, p in model.named_parameters() if "lora_" in n]
    for n, p in model.named_parameters():
        p.requires_grad = "lora_" in n
    loss_fn = CachedMultipleNegativesRankingLoss(model, scale=1.0 / config.temperature, mini_batch_size=config.mini_batch_size)
    opt = torch.optim.AdamW(params, lr=config.lr)

    train = build_triplets(table, "train")
    val_table, _ = restrict(table, (table.split == "val") & table.fit_ok)
    val_texts = val_table.texts()
    sampler = BalancedBatchSampler(train, config.batch_size, seed=config.seed)
    steps_per_epoch = sampler.batches_per_epoch()
    total = steps_per_epoch * config.epochs
    when = set(eval_steps(steps_per_epoch, config.epochs, config.evals_per_epoch))
    probe = np.random.RandomState(config.seed).choice(len(train), min(1000, len(train)), replace=False)

    def encode(texts: Sequence[str]) -> np.ndarray:
        model.eval()
        with torch.no_grad():
            out = model.encode(list(texts), prompt=prompt or None, batch_size=64, normalize_embeddings=True, convert_to_numpy=True)
        model.train()
        return np.asarray(out, dtype=np.float32)

    def val_scores() -> np.ndarray:
        mat = encode(val_texts)
        return pair_cosine(val_table, {t: mat[i] for i, t in enumerate(val_texts)})

    def train_auc() -> float:
        ids = sorted({int(i) for col in (train.anchor[probe], train.pos[probe], train.neg[probe]) for i in col})
        mat = encode([train.texts[i] for i in ids]).astype(np.float64)
        at = {tid: mat[k] for k, tid in enumerate(ids)}
        pos = [float(at[a] @ at[p]) for a, p in zip(train.anchor[probe], train.pos[probe])]
        neg = [float(at[a] @ at[n]) for a, n in zip(train.anchor[probe], train.neg[probe])]
        return roc_auc(pos, neg)

    base_obj, base_rows = selection_objective(val_table, val_scores(), None)
    best = {"objective": base_obj, "step": 0}
    history: list[dict[str, Any]] = [{"step": 0, **{f"val_{k}": v for k, v in base_obj.items()}}]
    since_best = 0
    model.train()
    for step in range(1, total + 1):
        for group in opt.param_groups:
            group["lr"] = lr_at_step(step - 1, total, config.lr, config.warmup_ratio)
        idx = sampler.sample()
        columns = [[prompt + train.texts[i] for i in col[idx]] for col in (train.anchor, train.pos, train.neg)]
        features = [batch_to_device(model.tokenize(col), model.device) for col in columns]
        loss = loss_fn(features, None)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step in when:
            scores = val_scores()
            obj, _rows = selection_objective(val_table, scores, base_rows)
            t_auc, v_auc = train_auc(), roc_auc(scores[val_table.y == 1], scores[val_table.y == 0])
            history.append({"step": step, "epoch": step / steps_per_epoch, "loss": float(loss.detach()), "train_auc": t_auc, "val_auc": v_auc, "overfit_flag": overfit_flag(t_auc, v_auc), **{f"val_{k}": v for k, v in obj.items()}})
            if obj["objective"] > best["objective"]["objective"] + 1e-5:
                best = {"objective": obj, "step": step}
                torch.save({n: p.detach().cpu() for n, p in lora_parameters(dict(model.named_parameters())).items()}, out_dir / "lora_weights.pt")
                since_best = 0
            else:
                since_best += 1
                if since_best >= config.patience:
                    break
    summary = {"config": asdict(config), "best_step": best["step"], "best_objective": best["objective"], "baseline_objective": base_obj, "history": history}
    (out_dir / "lora_run.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", default=str(_default_local_dir()))
    p.add_argument("--splits-dir", default=str(SPLITS_DIR))
    p.add_argument("--output-dir", default=None, help="Default: results/regularized_adaptation/lora_r<rank>_d<dropout>.")
    p.add_argument("--prompt", default="prompted", choices=sorted(PROMPTS))
    p.add_argument("--rank", type=int, default=8, choices=RANKS)
    p.add_argument("--dropout", type=float, default=0.05, choices=DROPOUTS)
    p.add_argument("--general-mix-ratio", type=float, default=0.0, choices=GENERAL_MIX_RATIOS)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--confirm-train", action="store_true", help="Required to fit anything. Without it only the plan is printed.")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    ns = _parse_args(argv)
    config = LoraRunConfig(prompt=ns.prompt, rank=ns.rank, lora_alpha=2 * ns.rank, dropout=ns.dropout, general_mix_ratio=ns.general_mix_ratio, lr=ns.lr, batch_size=ns.batch_size, epochs=ns.epochs, seed=ns.seed)
    if config.general_mix_ratio > 0:
        raise SystemExit("--general-mix-ratio is not wired into the LoRA loop yet (it needs a frozen-teacher forward pass on general claims). Use 0.0, or the linear adapter for mixed runs.")
    groups = load_claim_groups(str(Path(ns.data_dir) / "pilot_stage"), dataset_format="pilot_csv")
    table = build_pair_table(groups, load_splits(ns.splits_dir))
    train = build_triplets(table, "train")
    steps = max(1, len(train) // config.batch_size)
    plan = {
        "rung": "2B LoRA on Harrier (Step-2 scorer only; Step 1 stays frozen raw Harrier)",
        "status": "training loop written but never executed",
        "preflight": preflight(),
        "config": asdict(config),
        "train_triplets": len(train),
        "steps_per_epoch": steps,
        "validation_at_steps": eval_steps(steps, config.epochs, config.evals_per_epoch),
        "length_distribution": length_distribution(table, "train"),
        "test_split": "locked: not read by this script",
    }
    if not ns.confirm_train:
        print(json.dumps(plan, indent=2))
        LOG.warning("Plan only. Nothing was fitted. Pass --confirm-train to train.")
        return 0
    out = Path(ns.output_dir) if ns.output_dir else ADAPTATION_DIR / f"lora_r{config.rank}_d{config.dropout:g}"
    summary = train_lora(table, config, out, confirm_train=True)
    LOG.info("Best val objective %.4f at step %d", summary["best_objective"]["objective"], summary["best_step"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
