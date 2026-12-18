"""Frozen Harrier token states, claim masks, and word pooling.

The instruction prefix is removed by character offsets. A 46-token check guards
the ordinary case. Word vectors are the mean of their subwords, L2-normalized
after that mean. Nothing here is fit on pilot labels.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

import numpy as np

from .align import BLOCK_KEYS, distance_block, l2_normalize_rows

LOG = logging.getLogger("multivector.token")

# Identical to fof.eval_fof_benchmark.CONTRADICTION_SENSITIVE_PROMPT. The eval
# entrypoint asserts the two strings still match.
CONTRADICTION_SENSITIVE_PROMPT = (
    "Instruct: Encode the exact factual assertions of this scientific finding so that "
    "valid paraphrases stay close while claims with altered numbers, reversed direction, "
    "changed significance, narrowed scope, escalated causality, or changed certainty are "
    "separated.\nQuery: "
)
INSTRUCTION_TOKEN_COUNT = 46
MODEL_ID = "microsoft/harrier-oss-v1-0.6b"
HIDDEN = 1024
N_BLOCKS = 28
# 0 = static embeddings. 13 = halfway. 20/24/27 = blocks −8/−4/−1 of the 28.
LAYERS: tuple[int, ...] = (0, 13, 20, 24, 27)
LONG_SEQUENCE = 1000
MAX_POSITIONS = 32768

# Factual words that a generic stop list would delete. Checked before the stop list.
KEEP_WORDS: frozenset[str] = frozenset(
    {
        "not", "no", "nor", "never", "neither", "none", "without", "only",
        "may", "might", "could", "must", "should", "would", "can", "will",
        "all", "some", "most", "many", "few", "every", "each", "both",
        "more", "less", "higher", "lower", "above", "below", "before", "after",
        "increased", "decreased", "increase", "decrease", "increases", "decreases",
        "increasing", "decreasing", "reduced", "reduce", "reduces", "reduction",
        "higher", "lower", "up", "down",
    }
)
_STOP_RAW: frozenset[str] = frozenset(
    """
    a an the of and or but if then than to for from in on at by with as into over
    under between among via per that this these those it its be is are was were
    been being am have has had do does did doing such also which who whom whose
    what when where how there here their they them we our you your he she his her
    i me my they them our ours yours theirs him itself themselves ourselves
    about against during through further again once so too very just
    not no nor never neither none without only
    may might could must should would can will
    all some most many few every each both
    more less higher lower above below before after
    """.split()
)
STOP_WORDS: frozenset[str] = frozenset(w for w in _STOP_RAW if w not in KEEP_WORDS)
UNITS: frozenset[str] = frozenset(
    {
        "fold", "folds", "nm", "um", "mm", "cm", "bp", "kb", "kda", "da", "mg", "kg",
        "ng", "ug", "ml", "ul", "hz", "rpm", "mol", "gy", "å", "μm", "μg", "μl",
    }
)

_WORD_RE = re.compile(
    r"~?\d+(?:[.,]\d+)+(?:[eE][+-]?\d+)?"
    r"|~?\d+(?:[eE][+-]?\d+)?"
    r"|[A-Za-z]{1,3}\d+(?:[.\-–—][A-Za-z0-9]+)+"
    r"|[A-Za-z0-9]+(?:[.\-–—][A-Za-z0-9]+)+"
    r"|[A-Za-z]+(?:['’][A-Za-z]+)?"
    r"|[<>≤≥=~≈%+\-−–—]+"
    r"|[^\s]"
)
_NUMBER_RE = re.compile(r"~?\d+(?:[.,]\d+)*(?:[eE][+-]?\d+)?%?")
_COMPARATOR_RE = re.compile(r"[<>≤≥=~≈%+\-−–—]+")
_PUNCT_RE = re.compile(r"^[^\w<>≤≥=~≈%+\-−–—]+$", re.UNICODE)

PREFIX_PROBES: tuple[str, ...] = (
    "The expression increased.",
    "2.1-fold increase",
    '"quoted claim"',
    "(p<0.05)",
    "≤5% homology",
    "–2.1 Å",
)


def word_spans(text: str) -> list[tuple[int, int, str]]:
    """Claim-relative ``(start, end, surface)`` spans. IDs like ``ucqPA.A5–2`` stay whole."""
    return [(m.start(), m.end(), m.group()) for m in _WORD_RE.finditer(text or "")]


def is_content_word(surface: str) -> bool:
    """True for numbers, comparators, units, negation, hedges, and non-stop words."""
    raw = (surface or "").strip()
    if not raw:
        return False
    key = raw.lower()
    if key in KEEP_WORDS or key in UNITS:
        return True
    if _NUMBER_RE.fullmatch(raw) or _COMPARATOR_RE.fullmatch(raw):
        return True
    if any(ch.isdigit() for ch in raw):
        return True
    if key in STOP_WORDS or _PUNCT_RE.fullmatch(raw):
        return False
    return True


def content_word_set(text: str) -> set[str]:
    """Lowercased content words, used by the string-overlap baseline."""
    return {surface.lower() for _s, _e, surface in word_spans(text) if is_content_word(surface)}


def claim_token_mask(
    input_ids: list[int] | np.ndarray,
    offsets: list[tuple[int, int]],
    prompt_char_len: int,
    prefix_ids: list[int] | None,
    special_ids: set[int],
) -> tuple[np.ndarray, int]:
    """Boolean mask over tokens that belong to the claim.

    Tokens wholly inside the prompt, padding, and EOS/BOS are dropped. A token
    that straddles the prompt boundary is kept: it contains the first claim
    characters. Returns the mask and how many wholly-inside tokens matched the
    46-id instruction prefix (``INSTRUCTION_TOKEN_COUNT`` when the cut is exact).
    """
    ids = [int(x) for x in input_ids]
    if len(ids) != len(offsets):
        raise ValueError("input_ids and offsets differ in length")
    mask = np.zeros(len(ids), dtype=bool)
    inside: list[int] = []
    for i, (tok, (start, end)) in enumerate(zip(ids, offsets)):
        if tok in special_ids or end <= start:
            continue
        if prompt_char_len and end <= prompt_char_len:
            inside.append(tok)
            continue
        mask[i] = True
    matched = 0
    if prefix_ids:
        matched = _prefix_match_length(inside, prefix_ids)
    return mask, matched


def _prefix_match_length(inside: list[int], prefix_ids: list[int]) -> int:
    """How far the inside-prompt ids follow the instruction prefix.

    A dangling whitespace token after the 46 instruction ids is allowed. A claim
    that fuses into the prefix is accepted when the surviving ids are still a
    prefix of the instruction (the offset mask is then the authority). Any other
    disagreement raises.
    """
    if not inside:
        raise AssertionError("no instruction tokens found before the claim")
    limit = min(len(inside), len(prefix_ids))
    if inside[:limit] != list(prefix_ids)[:limit]:
        raise AssertionError("instruction prefix ids do not match the claim-relative cut")
    if len(inside) < len(prefix_ids):
        return len(inside)
    extra = inside[len(prefix_ids) :]
    if len(extra) > 2:
        raise AssertionError(f"unexpected tokens inside the prompt: {len(extra)}")
    return len(prefix_ids)


def assign_word_ids(
    token_offsets: list[tuple[int, int]],
    spans: list[tuple[int, int, str]],
) -> np.ndarray:
    """Map each claim-relative token span onto the word it overlaps most."""
    out = np.full(len(token_offsets), -1, dtype=np.int32)
    for i, (start, end) in enumerate(token_offsets):
        best, best_overlap = -1, 0
        for w, (ws, we, _surface) in enumerate(spans):
            overlap = min(end, we) - max(start, ws)
            if overlap > best_overlap:
                best, best_overlap = w, overlap
        out[i] = best
    return out


def pool_word_vectors(vectors: np.ndarray, word_ids: np.ndarray) -> np.ndarray:
    """Mean-pool subwords that share a word id, then L2-normalize the means.

    ``word_ids < 0`` are dropped. An empty selection returns shape ``(0, d)``.
    """
    arr = np.asarray(vectors, dtype=np.float32)
    ids = np.asarray(word_ids)
    dim = arr.shape[1] if arr.ndim == 2 else 0
    if arr.ndim != 2 or arr.shape[0] == 0 or ids.size == 0:
        return np.zeros((0, dim), dtype=np.float32)
    order: list[int] = []
    groups: dict[int, list[int]] = {}
    for i, word in enumerate(ids.tolist()):
        if word < 0:
            continue
        bucket = groups.get(int(word))
        if bucket is None:
            groups[int(word)] = [i]
            order.append(int(word))
        else:
            bucket.append(i)
    if not order:
        return np.zeros((0, dim), dtype=np.float32)
    means = np.stack([arr[groups[word]].mean(axis=0) for word in order]).astype(np.float32)
    return l2_normalize_rows(means)


def materialize(
    vectors: np.ndarray,
    word_ids: np.ndarray,
    content: np.ndarray,
    token_set: str,
    grain: str,
    center: np.ndarray | None,
) -> np.ndarray:
    """One alignment view. Centering is subtracted before pooling and before L2."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] == 0:
        dim = arr.shape[1] if arr.ndim == 2 else HIDDEN
        return np.zeros((0, dim), dtype=np.float32)
    if center is not None:
        arr = arr - np.asarray(center, dtype=np.float32)
    ids = np.asarray(word_ids)
    keep = np.asarray(content, dtype=bool)
    if token_set == "content":
        arr = arr[keep]
        ids = ids[keep]
    elif token_set != "all":
        raise KeyError(token_set)
    if grain == "word":
        return pool_word_vectors(arr, ids)
    if grain != "subword":
        raise KeyError(grain)
    return l2_normalize_rows(arr)


def view_labels(
    labels: list[str],
    word_ids: np.ndarray,
    content: np.ndarray,
    token_set: str,
    grain: str,
) -> list[str]:
    """Labels aligned with :func:`materialize` rows. Word grain uses the first subword's word."""
    ids = np.asarray(word_ids)
    keep = np.ones(len(labels), dtype=bool) if token_set == "all" else np.asarray(content, dtype=bool)
    chosen = [i for i, flag in enumerate(keep.tolist()) if flag]
    if grain == "subword":
        return [labels[i] for i in chosen]
    seen: set[int] = set()
    out: list[str] = []
    for i in chosen:
        word = int(ids[i])
        if word < 0 or word in seen:
            continue
        seen.add(word)
        out.append(labels[i])
    return out


@dataclass
class TokenPack:
    """Contiguous float16 token states. ``offsets[i]:offsets[i+1]`` is text ``i``."""

    layers: dict[int, np.ndarray]
    offsets: np.ndarray
    word_ids: np.ndarray
    content: np.ndarray
    token_counts: np.ndarray

    @property
    def n_texts(self) -> int:
        return int(self.offsets.size - 1)


def mem_available_bytes() -> int:
    with open("/proc/meminfo", encoding="utf-8") as handle:
        for line in handle:
            if line.startswith("MemAvailable"):
                return int(line.split()[1]) * 1024
    return 0


def _special_ids(tokenizer) -> set[int]:
    ids = set()
    for name in ("pad_token_id", "eos_token_id", "bos_token_id"):
        value = getattr(tokenizer, name, None)
        if value is not None:
            ids.add(int(value))
    return ids


def instruction_prefix_ids(tokenizer) -> list[int]:
    """The 46 instruction ids, without the dangling space after ``Query:``."""
    ids = list(tokenizer(CONTRADICTION_SENSITIVE_PROMPT, add_special_tokens=False)["input_ids"])
    while ids:
        piece = tokenizer.convert_ids_to_tokens(ids[-1]).replace("Ġ", "").replace("Ċ", "")
        if piece.strip():
            break
        ids.pop()
    if len(ids) != INSTRUCTION_TOKEN_COUNT:
        raise RuntimeError(f"instruction prefix is {len(ids)} tokens, expected {INSTRUCTION_TOKEN_COUNT}")
    return ids


def assert_prefix_probes(tokenizer, prefix_ids: list[int]) -> None:
    """Digit, quote, and symbol claims must keep their first character and drop EOS/pad."""
    special = _special_ids(tokenizer)
    prompt_len = len(CONTRADICTION_SENSITIVE_PROMPT)
    for claim in PREFIX_PROBES:
        full = CONTRADICTION_SENSITIVE_PROMPT + claim
        encoded = tokenizer(full, add_special_tokens=True, return_offsets_mapping=True, truncation=False)
        ids = list(encoded["input_ids"])
        offsets = [(int(a), int(b)) for a, b in encoded["offset_mapping"]]
        mask, matched = claim_token_mask(ids, offsets, prompt_len, prefix_ids, special)
        kept = [ids[i] for i, flag in enumerate(mask.tolist()) if flag]
        if any(tok in special for tok in kept):
            raise AssertionError(f"special token survived in {claim!r}")
        decoded = tokenizer.decode(kept)
        head = claim.lstrip()[:1]
        if head and head not in decoded:
            raise AssertionError(f"claim head {head!r} missing from {decoded!r}")
        exact = list(ids[:INSTRUCTION_TOKEN_COUNT]) == list(prefix_ids)
        overlap = False
        for flag, (start, end) in zip(mask.tolist(), offsets):
            if flag and start < prompt_len < end:
                overlap = True
                break
            if flag and start >= prompt_len:
                overlap = True
                break
        if claim.startswith("The") and not exact:
            raise AssertionError("letter-leading probe lost the 46-token prefix")
        if not exact and not overlap:
            raise AssertionError(f"prefix cut missed {claim!r}")
        if matched != INSTRUCTION_TOKEN_COUNT and exact:
            raise AssertionError("exact 46-cut did not match the inside-prompt ids")
    LOG.info("prefix probes ok: 46-id cut or offset overlap, specials excluded")


def _tokenize_one(tokenizer, text: str, prompt: str | None, prefix_ids: list[int] | None, special: set[int]):
    prompt_len = len(prompt) if prompt else 0
    full = (prompt + text) if prompt else text
    encoded = tokenizer(full, add_special_tokens=True, return_offsets_mapping=True, truncation=False)
    ids = list(encoded["input_ids"])
    offsets = [(int(a), int(b)) for a, b in encoded["offset_mapping"]]
    truncated = 0
    if len(ids) > MAX_POSITIONS:
        ids = ids[:MAX_POSITIONS]
        offsets = offsets[:MAX_POSITIONS]
        truncated = 1
    mask, matched = claim_token_mask(ids, offsets, prompt_len, prefix_ids, special)
    kept_idx = [i for i, flag in enumerate(mask.tolist()) if flag]
    rel = []
    for i in kept_idx:
        start, end = offsets[i]
        rel.append((max(0, start - prompt_len), max(0, end - prompt_len)))
    spans = word_spans(text)
    word_ids = assign_word_ids(rel, spans)
    # Drop pieces that overlap no word (spaces, specials the offset map still kept).
    owned = [i for i, word in enumerate(word_ids.tolist()) if int(word) >= 0]
    kept_idx = [kept_idx[i] for i in owned]
    word_ids = word_ids[owned] if owned else np.zeros(0, dtype=np.int32)
    content = np.array(
        [bool(is_content_word(spans[int(word)][2])) for word in word_ids.tolist()],
        dtype=bool,
    )
    labels = [spans[int(word)][2] for word in word_ids.tolist()]
    return ids, kept_idx, word_ids, content, labels, truncated, matched


def load_backbone(model_id: str = MODEL_ID):
    """Load frozen Harrier in bfloat16. Prefer SDPA and record the implementation actually used."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    kwargs = {"attn_implementation": "sdpa"}
    try:
        model = AutoModel.from_pretrained(model_id, dtype=torch.bfloat16, local_files_only=True, **kwargs)
    except TypeError:
        model = AutoModel.from_pretrained(model_id, torch_dtype=torch.bfloat16, local_files_only=True, **kwargs)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    model.eval()
    impl = getattr(model.config, "_attn_implementation", None)
    n_layers = len(model.layers)
    if n_layers != N_BLOCKS:
        raise RuntimeError(f"Harrier has {n_layers} blocks, expected {N_BLOCKS}")
    LOG.info("attn_implementation=%s device=%s blocks=%d", impl, device, n_layers)
    if impl != "sdpa":
        LOG.warning("attention implementation is %s; long FOF sequences may OOM", impl)
    return model, tokenizer, impl


def release_model(model) -> None:
    import gc

    del model
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def _batches(lengths: list[int], limit: int = 32) -> list[list[int]]:
    """Batch short sequences. Anything over ``LONG_SEQUENCE`` tokens is a batch of one."""
    groups: list[list[int]] = []
    current: list[int] = []
    budget = 0
    cap = 1_000_000
    for i, length in enumerate(lengths):
        if length > LONG_SEQUENCE:
            if current:
                groups.append(current)
                current, budget = [], 0
            groups.append([i])
            continue
        trial = current + [i]
        longest = max(lengths[j] for j in trial)
        if len(trial) > limit or longest * longest * len(trial) > cap or budget + length > 8192:
            if current:
                groups.append(current)
            current, budget = [i], length
        else:
            current = trial
            budget += length
    if current:
        groups.append(current)
    return groups


def _forward_kept(model, tokenizer, batch_ids: list[list[int]], batch_keep: list[list[int]], layers: tuple[int, ...]):
    """Run one batch and return float16 claim tokens per layer, in batch order."""
    import torch

    device = next(model.parameters()).device
    width = max(len(ids) for ids in batch_ids)
    pad_id = int(tokenizer.pad_token_id)
    input_ids = torch.full((len(batch_ids), width), pad_id, dtype=torch.long, device=device)
    attention = torch.zeros((len(batch_ids), width), dtype=torch.long, device=device)
    for row, ids in enumerate(batch_ids):
        input_ids[row, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
        attention[row, : len(ids)] = 1
    captured: dict[int, torch.Tensor] = {}
    handles = []

    def _store(index):
        def hook(_module, _inputs, output, store=captured, layer=index):
            hidden = output[0] if isinstance(output, tuple) else output
            store[layer] = hidden

        return hook

    if 0 in layers:
        handles.append(model.embed_tokens.register_forward_hook(_store(0)))
    for index in layers:
        if index == 0:
            continue
        handles.append(model.layers[index].register_forward_hook(_store(index)))
    with torch.inference_mode():
        model(input_ids=input_ids, attention_mask=attention, use_cache=False)
    for handle in handles:
        handle.remove()
    out: list[dict[int, np.ndarray]] = []
    for row, keep in enumerate(batch_keep):
        states = {}
        for index in layers:
            hidden = captured[index][row].detach()
            if keep:
                picked = hidden[keep]
                states[index] = picked.to(torch.float16).cpu().numpy()
            else:
                states[index] = np.zeros((0, HIDDEN), dtype=np.float16)
        out.append(states)
    del captured, input_ids, attention
    return out


def encode_records(
    model,
    tokenizer,
    texts: list[str],
    prompt: str | None,
    layers: tuple[int, ...] = LAYERS,
    *,
    with_labels: bool = False,
) -> tuple[list[dict], dict[str, int]]:
    """Encode ``texts`` without retaining a corpus-sized tensor. Long rows are batch size 1."""
    prefix = instruction_prefix_ids(tokenizer) if prompt else None
    if prefix is not None:
        assert_prefix_probes(tokenizer, prefix)
    special = _special_ids(tokenizer)
    prepared = []
    truncated = 0
    exact = 0
    for text in texts:
        ids, keep, word_ids, content, labels, cut, matched = _tokenize_one(
            tokenizer, text, prompt, prefix, special
        )
        truncated += cut
        exact += int(matched == INSTRUCTION_TOKEN_COUNT) if prefix is not None else 0
        prepared.append((ids, keep, word_ids, content, labels))
    lengths = [len(ids) for ids, *_rest in prepared]
    records = [None] * len(texts)
    import time

    started = time.perf_counter()
    n_tokens = 0
    for group in _batches(lengths):
        states = _forward_kept(
            model,
            tokenizer,
            [prepared[i][0] for i in group],
            [prepared[i][1] for i in group],
            layers,
        )
        for local, index in enumerate(group):
            _ids, _keep, word_ids, content, labels = prepared[index]
            rec = {
                "layers": states[local],
                "word_ids": word_ids,
                "content": content,
                "n_tokens": int(content.size),
            }
            if with_labels:
                rec["labels"] = labels
            n_tokens += int(content.size)
            records[index] = rec
    elapsed = max(time.perf_counter() - started, 1e-6)
    stats = {
        "n_texts": len(texts),
        "n_tokens": n_tokens,
        "truncated": truncated,
        "prefix_exact": exact,
        "seconds": elapsed,
        "tokens_per_sec": n_tokens / elapsed,
    }
    return records, stats


def encode_pack(
    model,
    tokenizer,
    texts: list[str],
    prompt: str | None,
    layers: tuple[int, ...] = LAYERS,
) -> tuple[TokenPack, dict[str, int | float]]:
    """Encode straight into contiguous float16 buffers.

    Records are not retained, so the pilot corpus is not held twice.
    """
    import time

    prefix = instruction_prefix_ids(tokenizer) if prompt else None
    special = _special_ids(tokenizer)
    prepared = []
    truncated = 0
    exact = 0
    for text in texts:
        ids, keep, word_ids, content, _labels, cut, matched = _tokenize_one(
            tokenizer, text, prompt, prefix, special
        )
        truncated += cut
        exact += int(prefix is not None and matched == INSTRUCTION_TOKEN_COUNT)
        prepared.append((ids, keep, word_ids, content))
    counts = np.array([int(item[2].size) for item in prepared], dtype=np.int64)
    offsets = np.zeros(len(texts) + 1, dtype=np.int64)
    np.cumsum(counts, out=offsets[1:])
    total = int(offsets[-1])
    need = total * HIDDEN * 2 * len(layers)
    available = mem_available_bytes()
    LOG.info(
        "token pack: %d texts, %d tokens, %.2f GiB for %d layers, %.2f GiB RAM available",
        len(texts),
        total,
        need / (1024**3),
        len(layers),
        available / (1024**3),
    )
    if need > available * 0.72:
        raise MemoryError(f"pack needs {need / (1024**3):.2f} GiB with {available / (1024**3):.2f} GiB available")
    stored = {index: np.empty((total, HIDDEN), dtype=np.float16) for index in layers}
    word_ids = np.full(total, -1, dtype=np.int32)
    content = np.zeros(total, dtype=bool)
    for i, (_ids, _keep, wids, flags) in enumerate(prepared):
        sl = slice(int(offsets[i]), int(offsets[i + 1]))
        word_ids[sl] = wids
        content[sl] = flags
    lengths = [len(item[0]) for item in prepared]
    started = time.perf_counter()
    n_out = 0
    for group in _batches(lengths):
        states = _forward_kept(
            model,
            tokenizer,
            [prepared[i][0] for i in group],
            [prepared[i][1] for i in group],
            layers,
        )
        for local, index in enumerate(group):
            sl = slice(int(offsets[index]), int(offsets[index + 1]))
            for layer in layers:
                stored[layer][sl] = states[local][layer]
            n_out += int(counts[index])
        del states
    elapsed = max(time.perf_counter() - started, 1e-6)
    pack = TokenPack(layers=stored, offsets=offsets, word_ids=word_ids, content=content, token_counts=counts)
    stats = {
        "n_texts": len(texts),
        "n_tokens": int(n_out),
        "truncated": truncated,
        "prefix_exact": exact,
        "seconds": elapsed,
        "tokens_per_sec": n_out / elapsed,
    }
    return pack, stats


def pack_records(records: list[dict], layers: tuple[int, ...]) -> TokenPack:
    """Pack record tensors into one contiguous float16 buffer per layer."""
    counts = np.array([int(rec["n_tokens"]) for rec in records], dtype=np.int64)
    offsets = np.zeros(len(records) + 1, dtype=np.int64)
    np.cumsum(counts, out=offsets[1:])
    total = int(offsets[-1])
    need = total * HIDDEN * 2 * len(layers)
    available = mem_available_bytes()
    LOG.info(
        "token pack: %d texts, %d tokens, %.2f GiB for %d layers, %.2f GiB RAM available",
        len(records),
        total,
        need / (1024**3),
        len(layers),
        available / (1024**3),
    )
    if need > available * 0.72:
        raise MemoryError(f"pack needs {need / (1024**3):.2f} GiB with {available / (1024**3):.2f} GiB available")
    stored = {index: np.empty((total, HIDDEN), dtype=np.float16) for index in layers}
    word_ids = np.full(total, -1, dtype=np.int32)
    content = np.zeros(total, dtype=bool)
    for i, rec in enumerate(records):
        sl = slice(int(offsets[i]), int(offsets[i + 1]))
        word_ids[sl] = rec["word_ids"]
        content[sl] = rec["content"]
        for index in layers:
            stored[index][sl] = rec["layers"][index]
    return TokenPack(layers=stored, offsets=offsets, word_ids=word_ids, content=content, token_counts=counts)


def slice_text(pack: TokenPack, index: int) -> tuple[dict[int, np.ndarray], np.ndarray, np.ndarray]:
    sl = slice(int(pack.offsets[index]), int(pack.offsets[index + 1]))
    layers = {key: pack.layers[key][sl] for key in pack.layers}
    return layers, pack.word_ids[sl], pack.content[sl]


def anisotropy(pack: TokenPack, n_pairs: int = 200, seed: int = 42) -> list[dict[str, float]]:
    """Mean / p50 / p95 cosine of random token pairs. No pair labels are used."""
    rng = np.random.default_rng(seed)
    rows = []
    for index, matrix in pack.layers.items():
        n = matrix.shape[0]
        if n < 2:
            rows.append({"layer": index, "n_pairs": 0, "mean": math_nan(), "p50": math_nan(), "p95": math_nan()})
            continue
        left = rng.integers(0, n, size=n_pairs)
        right = rng.integers(0, n, size=n_pairs)
        same = left == right
        right[same] = (right[same] + 1) % n
        a = l2_normalize_rows(matrix[left].astype(np.float32))
        b = l2_normalize_rows(matrix[right].astype(np.float32))
        cos = np.einsum("ij,ij->i", a.astype(np.float64), b.astype(np.float64))
        p50, p95 = np.percentile(cos, [50, 95])
        rows.append(
            {
                "layer": int(index),
                "n_pairs": int(n_pairs),
                "mean": float(cos.mean()),
                "p50": float(p50),
                "p95": float(p95),
            }
        )
    return rows


def background_means(pack: TokenPack, layers: list[int]) -> dict[int, np.ndarray]:
    """Unlabeled mean of claim tokens. Used only for layers whose random cosine p50 exceeds 0.5."""
    means = {}
    for index in layers:
        matrix = pack.layers[index].astype(np.float32)
        if matrix.shape[0] == 0:
            continue
        means[index] = matrix.mean(axis=0)
    return means


def math_nan() -> float:
    return float("nan")


TOKEN_SETS: tuple[str, ...] = ("all", "content")
GRAINS: tuple[str, ...] = ("subword", "word")


def iter_views(layers: tuple[int, ...] | list[int], center_layers: set[int]):
    """View order shared by pilot packs and streamed FOF pairs."""
    for layer in layers:
        flags = (0, 1) if int(layer) in center_layers else (0,)
        for token_set in TOKEN_SETS:
            for grain in GRAINS:
                for flag in flags:
                    yield int(layer), token_set, grain, flag


def config_names(layers: tuple[int, ...] | list[int], center_layers: set[int]) -> list[dict[str, int | str]]:
    rows = []
    for layer, token_set, grain, flag in iter_views(layers, center_layers):
        for direction, agg in BLOCK_KEYS:
            rows.append(
                {
                    "layer": layer,
                    "token_set": token_set,
                    "grain": grain,
                    "center": flag,
                    "direction": direction,
                    "agg": agg,
                }
            )
    return rows


def _record_view(record: dict, layer: int, token_set: str, grain: str, center: np.ndarray | None) -> np.ndarray:
    return materialize(record["layers"][layer], record["word_ids"], record["content"], token_set, grain, center)


def score_record_pair(
    left: dict,
    right: dict,
    layers: tuple[int, ...],
    center_layers: set[int],
    centers: dict[int, np.ndarray],
) -> np.ndarray:
    """Distances for one pair, in :func:`config_names` order."""
    parts = []
    for layer, token_set, grain, flag in iter_views(layers, center_layers):
        center = centers.get(layer) if flag else None
        block, _tied = distance_block(
            _record_view(left, layer, token_set, grain, center),
            _record_view(right, layer, token_set, grain, center),
        )
        parts.append(block)
    return np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)


def _packed_view(
    pack: TokenPack,
    layer: int,
    token_set: str,
    grain: str,
    center: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    """One alignment view as a contiguous float16 buffer plus per-text offsets."""
    counts = np.empty(pack.n_texts, dtype=np.int64)
    for i in range(pack.n_texts):
        states, word_ids, content = slice_text(pack, i)
        counts[i] = materialize(states[layer], word_ids, content, token_set, grain, center).shape[0]
    offsets = np.zeros(pack.n_texts + 1, dtype=np.int64)
    np.cumsum(counts, out=offsets[1:])
    buf = np.empty((int(offsets[-1]), HIDDEN), dtype=np.float16)
    for i in range(pack.n_texts):
        states, word_ids, content = slice_text(pack, i)
        view = materialize(states[layer], word_ids, content, token_set, grain, center)
        buf[int(offsets[i]) : int(offsets[i + 1])] = view
    return buf, offsets


def score_text_pairs(
    pack: TokenPack,
    left_index: np.ndarray,
    right_index: np.ndarray,
    center_layers: set[int],
    centers: dict[int, np.ndarray],
) -> tuple[np.ndarray, dict[tuple[str, str], float]]:
    """Score every pair from a contiguous pack. One view buffer exists at a time."""
    n = int(left_index.size)
    n_cfg = len(config_names(tuple(pack.layers), center_layers))
    out = np.empty((n, n_cfg), dtype=np.float32)
    ties: dict[tuple[str, str], float] = {}
    col = 0
    first_layer = next(iter(pack.layers))
    width = len(BLOCK_KEYS)
    for layer, token_set, grain, flag in iter_views(tuple(pack.layers), center_layers):
        center = centers.get(layer) if flag else None
        buf, offsets = _packed_view(pack, layer, token_set, grain, center)
        n_tie = 0
        block = np.empty((n, width), dtype=np.float32)
        for row in range(n):
            a = int(left_index[row])
            b = int(right_index[row])
            left = buf[int(offsets[a]) : int(offsets[a + 1])].astype(np.float32)
            right = buf[int(offsets[b]) : int(offsets[b + 1])].astype(np.float32)
            block[row], tied = distance_block(left, right)
            n_tie += int(tied)
        out[:, col : col + width] = block
        col += width
        if flag == 0 and layer == first_layer:
            ties[(token_set, grain)] = n_tie / float(max(n, 1))
        del buf
        LOG.info("scored view layer=%d %s/%s center=%d", layer, token_set, grain, flag)
    return out, ties
