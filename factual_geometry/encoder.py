"""Lazy Harrier embedding wrapper with optional disk caching and injectable test fakes.

Matches production encoding conventions in ``services/gpu/embedding/embedding_service.py``
and ``shared/libs/claim_matcher/embed.py`` (``microsoft/harrier-oss-v1-0.6b``, L2-normalized
``float32`` vectors of dimension 1024), while keeping ``torch`` and ``sentence_transformers``
strictly lazy so CPU-only tests run without downloading the 1.2 GB model.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Protocol, Sequence

import numpy as np

DEFAULT_MODEL_NAME = "microsoft/harrier-oss-v1-0.6b"
DEFAULT_EMBEDDING_DIM = 1024


class TextEncoder(Protocol):
    """Minimal encoder interface accepted by all factual geometry probes."""

    def encode(self, texts: Sequence[str], prompt: str | None = None) -> np.ndarray:
        """Return an L2-normalized ``(len(texts), dim)`` ``float32`` matrix."""
        ...


def l2_normalize(matrix: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Row-wise L2 normalize a 2-D matrix into ``float32``."""
    arr = np.asarray(matrix, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[None, :]
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return np.divide(arr, np.where(norms > eps, norms, 1.0)).astype(np.float32)


class HarrierEncoder:
    """Lazy ``microsoft/harrier-oss-v1-0.6b`` encoder with optional ``.npz`` vector cache."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        *,
        device: str | None = None,
        dtype: str | None = None,
        batch_size: int = 32,
        cache_dir: str | Path | None = None,
        max_batch_token_sq: int | None = None,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.dtype = dtype
        self.batch_size = batch_size
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        # Attention memory grows with ``batch * tokens**2``. With a budget set, long texts go through in
        # smaller batches (never truncated, as in production); ``None`` keeps fixed ``batch_size`` batches.
        self.max_batch_token_sq = max_batch_token_sq
        self._model = None

    def _load_model(self):
        if self._model is None:
            import torch
            from sentence_transformers import SentenceTransformer

            device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
            dtype_name = self.dtype or ("float16" if device.startswith("cuda") else "float32")
            # ``auto`` matches services/gpu/embedding/embedding_service.py (production loads with dtype="auto").
            model_dtype = "auto" if dtype_name == "auto" else getattr(torch, dtype_name)
            self._model = SentenceTransformer(
                self.model_name,
                device=device,
                model_kwargs={"dtype": model_dtype},
            )
        return self._model

    def unload(self) -> None:
        """Drop the model from GPU/CPU RAM. Cached vectors on disk are kept."""
        if self._model is None:
            return
        self._model = None
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    def _cache_key(self, text: str, prompt: str | None) -> str:
        payload = f"{self.model_name}\n{prompt or ''}\n{text}"
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:32]

    def _cache_path(self, prompt: str | None) -> Path | None:
        if self.cache_dir is None:
            return None
        slug = self.model_name.replace("/", "__")
        prompt_hash = hashlib.sha256((prompt or "").encode("utf-8")).hexdigest()[:12]
        return self.cache_dir / f"{slug}__{prompt_hash}.npz"

    def encode(self, texts: Sequence[str], prompt: str | None = None) -> np.ndarray:
        text_list = list(texts)
        if not text_list:
            return np.empty((0, DEFAULT_EMBEDDING_DIM), dtype=np.float32)

        cache_path = self._cache_path(prompt)
        cached: dict[str, np.ndarray] = {}
        if cache_path is not None and cache_path.exists():
            with np.load(cache_path, allow_pickle=False) as arc:
                if "keys" in arc.files and "vectors" in arc.files:
                    keys_arr = arc["keys"]
                    vecs_arr = arc["vectors"]
                    for k, v in zip(keys_arr, vecs_arr):
                        cached[str(k)] = np.asarray(v, dtype=np.float32)

        keys = [self._cache_key(t, prompt) for t in text_list]
        missing_map: dict[str, str] = {}
        for k, t in zip(keys, text_list):
            if k not in cached and k not in missing_map:
                missing_map[k] = t

        if missing_map and self.max_batch_token_sq is not None:
            self._encode_budgeted(missing_map, prompt, cached, cache_path)
        elif missing_map:
            missing_keys = list(missing_map.keys())
            missing_texts = [missing_map[k] for k in missing_keys]
            # Sort longest-first like shared/libs/claim_matcher/embed.py to reduce padding waste.
            order = np.argsort([-len(t) for t in missing_texts])
            ordered_texts = [missing_texts[i] for i in order]
            raw = self._load_model().encode(
                ordered_texts,
                prompt=prompt or None,
                batch_size=self.batch_size,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
            restored = np.zeros_like(raw, dtype=np.float32)
            restored[order] = np.asarray(raw, dtype=np.float32)
            restored = l2_normalize(restored)
            for k, vec in zip(missing_keys, restored):
                cached[k] = vec
            self._save_cache(cache_path, cached)

        return np.stack([cached[k] for k in keys], axis=0).astype(np.float32)

    @staticmethod
    def _save_cache(cache_path: Path | None, cached: dict[str, np.ndarray]) -> None:
        if cache_path is None:
            return
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        all_keys = np.array(list(cached.keys()))
        all_vecs = np.stack([cached[k] for k in all_keys], axis=0).astype(np.float32)
        np.savez(cache_path, keys=all_keys, vectors=all_vecs)

    def _encode_budgeted(
        self,
        missing_map: dict[str, str],
        prompt: str | None,
        cached: dict[str, np.ndarray],
        cache_path: Path | None,
        checkpoint_every: int = 1000,
    ) -> None:
        """Encode longest-first in batches sized so ``batch * tokens**2`` stays within the budget."""
        model = self._load_model()
        keys = list(missing_map.keys())
        texts = [missing_map[k] for k in keys]
        n_prompt = len(model.tokenizer(prompt, padding=False, truncation=False)["input_ids"]) if prompt else 0
        lengths = [len(ids) + n_prompt for ids in model.tokenizer(texts, padding=False, truncation=False)["input_ids"]]
        order = sorted(range(len(texts)), key=lambda i: -lengths[i])
        start = 0
        since_save = 0
        while start < len(order):
            longest = max(1, lengths[order[start]])
            size = max(1, min(self.batch_size, int(self.max_batch_token_sq) // (longest * longest)))
            idx = order[start : start + size]
            raw = model.encode(
                [texts[i] for i in idx],
                prompt=prompt or None,
                batch_size=size,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
            for i, vec in zip(idx, l2_normalize(np.asarray(raw, dtype=np.float32))):
                cached[keys[i]] = vec
            start += size
            since_save += size
            if since_save >= checkpoint_every:
                self._save_cache(cache_path, cached)
                since_save = 0
        self._save_cache(cache_path, cached)


class PrecomputedEncoder:
    """In-memory lookup encoder backed by a ``text -> vector`` mapping (for tests & ``.npy`` runs)."""

    def __init__(
        self,
        vectors_by_text: dict[str, np.ndarray],
        *,
        prompt_vectors: dict[str | None, dict[str, np.ndarray]] | None = None,
    ) -> None:
        self._default = {k: np.asarray(v, dtype=np.float32) for k, v in vectors_by_text.items()}
        self._by_prompt = prompt_vectors or {}

    def encode(self, texts: Sequence[str], prompt: str | None = None) -> np.ndarray:
        table = self._by_prompt.get(prompt, self._default)
        rows = []
        for t in texts:
            if t not in table:
                raise KeyError(f"Missing precomputed vector for text={t!r} (prompt={prompt!r})")
            rows.append(np.asarray(table[t], dtype=np.float32))
        if not rows:
            return np.empty((0, DEFAULT_EMBEDDING_DIM), dtype=np.float32)
        return l2_normalize(np.stack(rows, axis=0))


def encode_text_map(
    encoder: TextEncoder,
    texts: Sequence[str],
    *,
    prompt: str | None = None,
) -> dict[str, np.ndarray]:
    """Encode deduplicated ``texts`` once and return ``{text: float32_vector}``."""
    unique = list(dict.fromkeys(texts))
    if not unique:
        return {}
    mat = encoder.encode(unique, prompt=prompt)
    return {t: mat[i] for i, t in enumerate(unique)}
