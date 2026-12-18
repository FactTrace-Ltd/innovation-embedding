"""Last-token pooled 320-d encoders (``MaxDevv/FOF-80M``, ``codefuse-ai/F2LLM-v2-80M``) with a disk cache.

Both models are Qwen3 (hidden size 320) with last-token pooling and L2 normalization. Their tokenizer
appends ``<|im_end|>`` to every input, so the pooled token is the EOS token. F2LLM's tokenizer reports
``model_max_length=131072``, so ``max_seq_length`` is set to 1024 explicitly for both. FOF's
``1_Pooling/config.json`` declares ``embedding_dimension: 1024`` while the model outputs 320, so the
output dimension is asserted after loading.

Cache layout (one directory per model and normalization mode)::

    <cache_dir>/<model_slug>/<norm_mode>/vectors.npy        (N, dim) float32
                                         keys.npy           (N,) str
                                         token_lengths.npy  (N,) int64, tokens incl. EOS, before truncation
                                         manifest.json

A cache whose manifest identity (model, revision, norm mode, pooling, dtype, max length) differs from
the encoder's is discarded. Texts missing from the cache are encoded and appended.
"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from ..encoder import l2_normalize
from ..paths import CACHE_DIR
from ..text_norm import NORM_MODES, normalize_text

LOG = logging.getLogger(__name__)

FOF_MODEL_ID = "MaxDevv/FOF-80M"
BASE_MODEL_ID = "codefuse-ai/F2LLM-v2-80M"
MODEL_ALIASES: dict[str, str] = {"fof": FOF_MODEL_ID, "base": BASE_MODEL_ID}
MODEL_LABELS: dict[str, str] = {FOF_MODEL_ID: "FOF-80M", BASE_MODEL_ID: "F2LLM-v2-80M"}
EXPECTED_DIM = 320
DEFAULT_MAX_SEQ_LENGTH = 1024
EXPECTED_POOLING = "lasttoken"
DEFAULT_CACHE_DIR = CACHE_DIR

_IDENTITY_FIELDS = ("model_id", "revision", "norm_mode", "pooling", "dtype", "max_seq_length")


def model_slug(model_id: str) -> str:
    return model_id.replace("/", "__")


def resolve_snapshot(model_id: str, revision: str | None = None) -> tuple[str, str]:
    """Download ``model_id`` without its ``checkpoint-*`` folders; return ``(local_path, commit_sha)``."""
    from huggingface_hub import snapshot_download

    path = snapshot_download(model_id, revision=revision, ignore_patterns=["checkpoint-*"])
    return path, Path(path).name


class EmbeddingCache:
    """Append-only ``key -> vector`` store for one encoder identity."""

    def __init__(self, directory: str | Path, identity: dict[str, Any]) -> None:
        self.directory = Path(directory)
        self.identity = dict(identity)
        self.vectors: dict[str, np.ndarray] = {}
        self.token_lengths: dict[str, int] = {}

    @property
    def manifest_path(self) -> Path:
        return self.directory / "manifest.json"

    def load(self) -> int:
        """Load the stored vectors if the manifest identity matches; return the count loaded."""
        self.vectors.clear()
        self.token_lengths.clear()
        if not self.manifest_path.exists():
            return 0
        manifest = json.loads(self.manifest_path.read_text())
        stored = {k: manifest.get(k) for k in _IDENTITY_FIELDS}
        if stored != {k: self.identity.get(k) for k in _IDENTITY_FIELDS}:
            LOG.warning("Cache %s identity changed (%s != %s); discarding.", self.directory, stored, self.identity)
            return 0
        keys = np.load(self.directory / "keys.npy", allow_pickle=False)
        vecs = np.load(self.directory / "vectors.npy", allow_pickle=False)
        lens = np.load(self.directory / "token_lengths.npy", allow_pickle=False)
        if not (len(keys) == len(vecs) == len(lens)):
            LOG.warning("Cache %s is inconsistent; discarding.", self.directory)
            return 0
        for k, v, n in zip(keys, vecs, lens):
            self.vectors[str(k)] = np.asarray(v, dtype=np.float32)
            self.token_lengths[str(k)] = int(n)
        return len(self.vectors)

    def manifest(self) -> dict[str, Any]:
        keys = sorted(self.vectors)
        lens = np.array([self.token_lengths[k] for k in keys], dtype=np.int64)
        max_len = int(self.identity.get("max_seq_length") or 0)
        dim = int(next(iter(self.vectors.values())).shape[0]) if self.vectors else 0
        return {
            **{k: self.identity.get(k) for k in _IDENTITY_FIELDS},
            "dim": dim,
            "n_vectors": len(keys),
            "text_hash": hashlib.sha256("\n".join(keys).encode("utf-8")).hexdigest(),
            "n_truncated": int(np.sum(lens > max_len)) if max_len else 0,
            "token_stats": token_stats(lens),
        }

    def save(self) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        keys = sorted(self.vectors)
        np.save(self.directory / "keys.npy", np.array(keys))
        np.save(self.directory / "vectors.npy", np.stack([self.vectors[k] for k in keys]).astype(np.float32))
        np.save(self.directory / "token_lengths.npy", np.array([self.token_lengths[k] for k in keys], dtype=np.int64))
        self.manifest_path.write_text(json.dumps(self.manifest(), indent=2))


def token_stats(lengths: np.ndarray) -> dict[str, float]:
    if len(lengths) == 0:
        return {"p50": 0.0, "p95": 0.0, "max": 0.0, "mean": 0.0}
    arr = np.asarray(lengths, dtype=np.float64)
    return {
        "p50": float(np.percentile(arr, 50)),
        "p95": float(np.percentile(arr, 95)),
        "max": float(arr.max()),
        "mean": float(arr.mean()),
    }


class _SentenceTransformerBackend:
    """Loads a last-token pooled model with sentence-transformers and checks dimension and pooling."""

    def __init__(self, path: str, *, device: str | None, dtype: str, max_seq_length: int) -> None:
        import torch
        from sentence_transformers import SentenceTransformer

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        model_dtype = "auto" if dtype == "auto" else getattr(torch, dtype)
        self.model = SentenceTransformer(path, device=self.device, model_kwargs={"dtype": model_dtype})
        self.model.max_seq_length = max_seq_length
        self.max_seq_length = max_seq_length
        self.pooling = self._pooling_mode()
        if self.pooling != EXPECTED_POOLING:
            raise ValueError(f"{path}: expected {EXPECTED_POOLING} pooling, got {self.pooling!r}")

    def _pooling_mode(self) -> str:
        for module in self.model:
            mode = getattr(module, "pooling_mode", None)
            if mode is not None:
                return mode if isinstance(mode, str) else ",".join(mode)
        return "unknown"

    def token_lengths(self, texts: Sequence[str]) -> list[int]:
        enc = self.model.tokenizer(list(texts), add_special_tokens=True, truncation=False)
        return [len(ids) for ids in enc["input_ids"]]

    def encode(self, texts: Sequence[str], batch_size: int) -> np.ndarray:
        out = self.model.encode(
            list(texts),
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(out, dtype=np.float32)

    def manual_eos_pool(self, texts: Sequence[str]) -> np.ndarray:
        """Reference pooling from the model card: hidden state at the last attended token, L2-normalized."""
        import torch

        tok = self.model.tokenizer
        enc = tok(list(texts), padding=True, truncation=True, max_length=self.max_seq_length, return_tensors="pt")
        enc = {k: v.to(self.device) for k, v in enc.items()}
        auto_model = self.model[0].auto_model
        with torch.no_grad():
            hidden = auto_model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]).last_hidden_state
        mask = enc["attention_mask"]
        if tok.padding_side == "left":
            idx = torch.full((mask.shape[0],), mask.shape[1] - 1, device=mask.device)
        else:
            idx = mask.sum(dim=1) - 1
        pooled = hidden[torch.arange(mask.shape[0], device=mask.device), idx].float()
        return l2_normalize(pooled.cpu().numpy())


class HFEmbeddingEncoder:
    """Cached, normalization-aware encoder for the 320-d last-token pooled models.

    Implements :class:`experiments.factual_geometry.encoder.TextEncoder`. ``backend_factory`` and
    ``revision`` are injectable so tests run without downloads.
    """

    def __init__(
        self,
        model_id: str,
        *,
        norm_mode: str = "raw",
        dtype: str = "float32",
        device: str | None = None,
        batch_size: int = 64,
        max_seq_length: int = DEFAULT_MAX_SEQ_LENGTH,
        cache_dir: str | Path | None = DEFAULT_CACHE_DIR,
        revision: str | None = None,
        expected_dim: int = EXPECTED_DIM,
        verify_pooling: bool = True,
        backend_factory: Callable[..., Any] | None = None,
        max_batch_token_sq: int | None = None,
        checkpoint_every: int = 256,
    ) -> None:
        if norm_mode not in NORM_MODES:
            raise ValueError(f"Unknown norm mode {norm_mode!r}; expected one of {NORM_MODES}")
        self.model_id = MODEL_ALIASES.get(model_id, model_id)
        self.norm_mode = norm_mode
        self.dtype = dtype
        self.device = device
        self.batch_size = batch_size
        self.max_seq_length = max_seq_length
        self.max_batch_token_sq = max_batch_token_sq
        self.checkpoint_every = checkpoint_every
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.expected_dim = expected_dim
        self.verify_pooling = verify_pooling
        self._backend_factory = backend_factory
        self._backend = None
        self._local_path: str | None = None
        self.revision = revision
        self._cache: EmbeddingCache | None = None
        self.last_stats: dict[str, Any] = {}

    @property
    def label(self) -> str:
        return MODEL_LABELS.get(self.model_id, self.model_id)

    def _resolve(self) -> None:
        if self.revision is None or (self._local_path is None and self._backend_factory is None):
            self._local_path, self.revision = resolve_snapshot(self.model_id, self.revision)

    def identity(self) -> dict[str, Any]:
        self._resolve()
        return {
            "model_id": self.model_id,
            "revision": self.revision,
            "norm_mode": self.norm_mode,
            "pooling": EXPECTED_POOLING,
            "dtype": self.dtype,
            "max_seq_length": self.max_seq_length,
        }

    def _get_cache(self) -> EmbeddingCache | None:
        if self.cache_dir is None:
            return None
        if self._cache is None:
            self._cache = EmbeddingCache(
                self.cache_dir / model_slug(self.model_id) / self.norm_mode, self.identity()
            )
            n = self._cache.load()
            LOG.info("%s/%s: %d cached vectors", self.label, self.norm_mode, n)
        return self._cache

    def _get_backend(self):
        if self._backend is None:
            self._resolve()
            if self._backend_factory is not None:
                self._backend = self._backend_factory(
                    self._local_path or self.model_id,
                    device=self.device,
                    dtype=self.dtype,
                    max_seq_length=self.max_seq_length,
                )
            else:
                self._backend = _SentenceTransformerBackend(
                    self._local_path or self.model_id,
                    device=self.device,
                    dtype=self.dtype,
                    max_seq_length=self.max_seq_length,
                )
                if self.verify_pooling:
                    self._check_pooling()
        return self._backend

    def _check_pooling(self) -> None:
        probe = [
            "Only high miR-21 expression emerged as an independent prognostic factor (p = 0.003).",
            "Short claim.",
            "The average Cα RMSD was 2.20 Å when 10 conformations were considered.",
        ]
        st = self._backend.encode(probe, batch_size=len(probe))
        ref = self._backend.manual_eos_pool(probe)
        if st.shape[1] != self.expected_dim:
            raise ValueError(f"{self.model_id}: output dim {st.shape[1]} != expected {self.expected_dim}")
        agreement = float(np.min(np.sum(st * ref, axis=1)))
        LOG.info("%s: sentence-transformers vs manual EOS pooling min cosine %.6f", self.label, agreement)
        if agreement < 0.999:
            raise ValueError(f"{self.model_id}: pooled output disagrees with manual EOS pooling ({agreement:.4f})")

    def _key(self, normalized: str) -> str:
        payload = f"{self.model_id}|{self.revision}|{self.norm_mode}|{normalized}"
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:32]

    def encode(self, texts: Sequence[str], prompt: str | None = None) -> np.ndarray:
        if prompt:
            raise ValueError("The FOF benchmark encodes without an instruction prefix.")
        text_list = list(texts)
        if not text_list:
            return np.empty((0, self.expected_dim), dtype=np.float32)
        cache = self._get_cache()
        normalized = [normalize_text(t, self.norm_mode) for t in text_list]
        if cache is None:
            self._resolve()
        keys = [self._key(t) for t in normalized]
        store = cache.vectors if cache is not None else {}
        lens_store = cache.token_lengths if cache is not None else {}

        missing: dict[str, str] = {}
        for k, t in zip(keys, normalized):
            if k not in store and k not in missing:
                missing[k] = t

        if missing:
            backend = self._get_backend()
            m_keys = list(missing)
            m_texts = [missing[k] for k in m_keys]
            lengths = backend.token_lengths(m_texts)
            order = np.argsort([-int(n) for n in lengths], kind="stable")
            start = 0
            since_save = 0
            while start < len(order):
                idx0 = int(order[start])
                tok = max(1, min(int(lengths[idx0]), self.max_seq_length))
                if self.max_batch_token_sq is not None:
                    size = max(1, min(self.batch_size, int(self.max_batch_token_sq) // (tok * tok)))
                else:
                    size = self.batch_size
                idx = [int(i) for i in order[start : start + size]]
                raw = l2_normalize(backend.encode([m_texts[i] for i in idx], batch_size=len(idx)))
                if raw.shape[1] != self.expected_dim:
                    raise ValueError(f"{self.model_id}: output dim {raw.shape[1]} != expected {self.expected_dim}")
                for i, vec in zip(idx, raw):
                    store[m_keys[i]] = vec
                    lens_store[m_keys[i]] = int(lengths[i])
                start += len(idx)
                since_save += len(idx)
                if cache is not None and since_save >= self.checkpoint_every:
                    cache.save()
                    since_save = 0
                    LOG.info("%s/%s: encoded %d / %d missing texts", self.label, self.norm_mode, start, len(order))
            if cache is not None:
                cache.save()

        lens = np.array([lens_store[k] for k in keys], dtype=np.int64)
        self.last_stats = {
            "model_id": self.model_id,
            "norm_mode": self.norm_mode,
            "n_texts": len(text_list),
            "n_encoded": len(missing),
            "n_truncated": int(np.sum(lens > self.max_seq_length)),
            "n_changed_by_norm": int(sum(a != b for a, b in zip(text_list, normalized))),
            "token_stats": token_stats(lens),
        }
        LOG.info(
            "%s/%s: %d texts (%d encoded, %d truncated > %d tokens, %d changed by normalization), tokens p50=%.0f p95=%.0f max=%.0f",
            self.label,
            self.norm_mode,
            len(text_list),
            len(missing),
            self.last_stats["n_truncated"],
            self.max_seq_length,
            self.last_stats["n_changed_by_norm"],
            self.last_stats["token_stats"]["p50"],
            self.last_stats["token_stats"]["p95"],
            self.last_stats["token_stats"]["max"],
        )
        return np.stack([store[k] for k in keys]).astype(np.float32)
