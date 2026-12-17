"""Dataset and embedding-batch loaders for the Factual Geometry suite.

Supports:
1. Curated JSON/YAML probe fixtures (deterministic sanity checks and mutation walks).
2. Pilot Consensus/Conflict evaluation CSVs (``consensus.csv`` + ``conflict.csv``, local or ``s3://``
   via :class:`shared.libs.claim_matcher.blobs.Blobs`), grouping by ``seed_id``, separating
   ``surface`` vs. ``context`` Consensus variants, and normalizing the 7 Conflict mutation types.
3. Secondary local adapters: ``syn-claim-testset-v1`` JSONL and class-4 ``mutated_claims.json``.
4. Local or S3 ``.npy`` embedding matrices (including ``EmbedService`` metadata ``.json`` files).
"""

from __future__ import annotations

import csv
import io
import json
import os
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .metrics import length_bucket, token_count

CANONICAL_CONFLICT_TYPES: tuple[str, ...] = (
    "Number",
    "Direction",
    "Significance",
    "Scope",
    "Causal wording",
    "Certainty",
    "Attribution",
)

_CONFLICT_LABEL_ALIASES: dict[str, str] = {
    # Number (C1)
    "number": "Number",
    "number_mutation": "Number",
    "numeric": "Number",
    "numeric_change": "Number",
    "c1": "Number",
    "d2": "Number",
    # Direction (C2)
    "direction": "Direction",
    "direction_mutation": "Direction",
    "direction_flip": "Direction",
    "direction_inversion": "Direction",
    "c2": "Direction",
    "d1": "Direction",
    # Significance (C3)
    "significance": "Significance",
    "significance_mutation": "Significance",
    "significance_flip": "Significance",
    "c3": "Significance",
    # Scope (C4)
    "scope": "Scope",
    "scope_mutation": "Scope",
    "qualifier_dropped": "Scope",
    "condition_ablation": "Scope",
    "c4": "Scope",
    "d5": "Scope",
    # Causal wording (C5)
    "causal": "Causal wording",
    "causal_wording": "Causal wording",
    "causal wording": "Causal wording",
    "causal_mutation": "Causal wording",
    "causal_escalation": "Causal wording",
    "c5": "Causal wording",
    # Certainty / hedge (C7)
    "certainty": "Certainty",
    "certainty_mutation": "Certainty",
    "hedge": "Certainty",
    "hedge_mutation": "Certainty",
    "c7": "Certainty",
    # Attribution (C8)
    "attribution": "Attribution",
    "attribution_mutation": "Attribution",
    "c8": "Attribution",
}

_CONSENSUS_LABELS: frozenset[str] = frozenset(
    {"support", "same_meaning", "same meaning", "consensus", "paraphrase", "c6"}
)

_CONTEXT_VERSION_HINTS: tuple[str, ...] = (
    "context",
    "ctx",
    "enriched",
    "resolved",
    "passage",
    "twin",
)
_SURFACE_VERSION_HINTS: tuple[str, ...] = (
    "surface",
    "paraphrase",
    "format",
    "lexical",
    "rewrite",
    # Pilot Consensus ``version`` values: ``ctx`` = context-enriched (above), ``min`` = minimal
    # surface rewrite. The ``min`` mapping is an assumption pending confirmation with the dataset owner.
    "min",
    "s",
    "f",
    "v1",
    "r1",
    "r2",
    "r3",
    "r4",
    "r5",
)


def normalize_conflict_type(raw_label: str | None) -> str | None:
    """Normalize a taxonomy code or dataset label into one of the 7 canonical Conflict types."""
    if raw_label is None:
        return None
    key = raw_label.strip().lower().replace("-", "_")
    if not key or key in _CONSENSUS_LABELS or key in {"no_match", "not_related", "unpairable"}:
        return None
    if key in _CONFLICT_LABEL_ALIASES:
        return _CONFLICT_LABEL_ALIASES[key]
    # Try stripping trailing "_mutation"
    if key.endswith("_mutation"):
        base = key[: -len("_mutation")]
        if base in _CONFLICT_LABEL_ALIASES:
            return _CONFLICT_LABEL_ALIASES[base]
    return raw_label.strip()


def infer_consensus_subtype(
    *,
    explicit_subtype: str | None = None,
    version: str | None = None,
    source_text: str | None = None,
    variant_text: str | None = None,
    version_map: Mapping[str, str] | None = None,
) -> str:
    """Classify a Consensus variant as ``'surface'`` or ``'context'``.

    Priority:
    1. Explicit ``consensus_subtype`` / ``rewrite_type`` field if provided.
    2. Caller-provided ``version_map`` lookup on ``version``.
    3. Keyword inspection on ``version`` (e.g., ``context`` / ``ctx`` / ``enriched`` vs ``surface``).
    4. Fallback heuristic: if ``variant_text`` adds >= 35% more tokens than ``source_text``
       (and at least 6 extra tokens), tag as ``'context'``; otherwise ``'surface'``.
    """
    if explicit_subtype:
        norm = explicit_subtype.strip().lower()
        if "context" in norm or norm == "ctx":
            return "context"
        if "surface" in norm or "paraphrase" in norm:
            return "surface"

    ver = (version or "").strip().lower()
    if ver and version_map:
        for k, v in version_map.items():
            if k.strip().lower() == ver:
                return "context" if "context" in v.lower() else "surface"

    if ver:
        if any(h in ver for h in _CONTEXT_VERSION_HINTS):
            return "context"
        if ver in _SURFACE_VERSION_HINTS or any(
            h in ver for h in ("surface", "paraphrase", "format", "lexical")
        ):
            return "surface"

    if source_text and variant_text:
        src_tok = token_count(source_text)
        var_tok = token_count(variant_text)
        if src_tok > 0 and (var_tok - src_tok) >= 6 and (var_tok / src_tok) >= 1.35:
            return "context"

    return "surface"


@dataclass(frozen=True)
class ClaimVariant:
    """One candidate variant (Consensus paraphrase or Conflict mutation) for a source claim."""

    variant_id: str
    text: str
    role: str  # "consensus" | "conflict"
    consensus_subtype: str | None = None  # "surface" | "context" (for consensus only)
    conflict_type: str | None = None  # One of CANONICAL_CONFLICT_TYPES (for conflict only)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ClaimGroup:
    """One target/source claim ``t`` paired with its Consensus and Conflict variants."""

    seed_id: str
    source_text: str
    consensus: tuple[ClaimVariant, ...]
    conflicts: tuple[ClaimVariant, ...]
    source_doi: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def token_count(self) -> int:
        return token_count(self.source_text)

    @property
    def length_bucket(self) -> str:
        return length_bucket(self.token_count)

    @property
    def surface_consensus(self) -> tuple[ClaimVariant, ...]:
        return tuple(v for v in self.consensus if v.consensus_subtype == "surface")

    @property
    def context_consensus(self) -> tuple[ClaimVariant, ...]:
        return tuple(v for v in self.consensus if v.consensus_subtype == "context")

    def conflicts_by_type(self) -> dict[str, list[ClaimVariant]]:
        grouped: dict[str, list[ClaimVariant]] = defaultdict(list)
        for v in self.conflicts:
            grouped[v.conflict_type or "Unknown"].append(v)
        return dict(grouped)


@dataclass(frozen=True)
class MutationWalkStep:
    """Single step ``s_k`` along a gradual slot-alignment boundary walk."""

    step_index: int
    aligned_slot: str
    text: str
    notes: str = ""


@dataclass(frozen=True)
class MutationWalkCase:
    """Multi-slot gradual boundary walk scenario for Probe 2."""

    walk_id: str
    target_text: str
    locked_contradiction_type: str
    locked_contradiction_desc: str
    surface_consensus: tuple[str, ...]
    context_consensus: tuple[str, ...]
    steps: tuple[MutationWalkStep, ...]
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def all_consensus(self) -> tuple[str, ...]:
        return self.surface_consensus + self.context_consensus


def _read_structured_file(path: Path) -> Any:
    raw = path.read_text(encoding="utf-8")
    suffix = path.suffix.lower()
    if suffix in {".yaml", ".yml"}:
        import yaml

        return yaml.safe_load(raw)
    return json.loads(raw)


def load_curated_fixture(path: str | Path) -> list[ClaimGroup]:
    """Load a curated JSON or YAML probe fixture into ``ClaimGroup`` objects."""
    p = Path(path)
    data = _read_structured_file(p)
    raw_groups = data["claims"] if isinstance(data, dict) and "claims" in data else data
    if not isinstance(raw_groups, list):
        raise ValueError(f"Expected a list of claims or dict with 'claims' key in {p}")

    groups: list[ClaimGroup] = []
    for idx, item in enumerate(raw_groups):
        seed_id = str(item.get("seed_id") or f"curated_{idx:03d}")
        source_text = str(item["source_text"]).strip()
        cons_list: list[ClaimVariant] = []
        for ci, c in enumerate(item.get("consensus", [])):
            if isinstance(c, str):
                text, subtype, vid, meta = c.strip(), "surface", f"{seed_id}:cons:{ci}", {}
            else:
                text = str(c["text"]).strip()
                subtype = infer_consensus_subtype(
                    explicit_subtype=c.get("subtype") or c.get("consensus_subtype"),
                    version=c.get("version"),
                    source_text=source_text,
                    variant_text=text,
                )
                vid = str(c.get("variant_id") or f"{seed_id}:cons:{ci}")
                meta = dict(c.get("metadata") or {})
            cons_list.append(
                ClaimVariant(
                    variant_id=vid,
                    text=text,
                    role="consensus",
                    consensus_subtype=subtype,
                    conflict_type=None,
                    metadata=meta,
                )
            )

        conf_list: list[ClaimVariant] = []
        for ki, k in enumerate(item.get("conflicts", [])):
            text = str(k["text"]).strip()
            ctype = normalize_conflict_type(k.get("conflict_type") or k.get("label"))
            if ctype is None:
                raise ValueError(f"Conflict entry in {seed_id} missing valid conflict_type: {k}")
            vid = str(k.get("variant_id") or f"{seed_id}:conf:{ki}")
            meta = dict(k.get("metadata") or {})
            conf_list.append(
                ClaimVariant(
                    variant_id=vid,
                    text=text,
                    role="conflict",
                    consensus_subtype=None,
                    conflict_type=ctype,
                    metadata=meta,
                )
            )

        groups.append(
            ClaimGroup(
                seed_id=seed_id,
                source_text=source_text,
                consensus=tuple(cons_list),
                conflicts=tuple(conf_list),
                source_doi=item.get("source_doi"),
                metadata=dict(item.get("metadata") or {}),
            )
        )
    return groups


def load_mutation_walks(path: str | Path) -> list[MutationWalkCase]:
    """Load Probe 2 gradual mutation walk scenarios from JSON or YAML."""
    p = Path(path)
    data = _read_structured_file(p)
    raw_walks = data["walks"] if isinstance(data, dict) and "walks" in data else data
    if not isinstance(raw_walks, list):
        raise ValueError(f"Expected list of walks or dict with 'walks' key in {p}")

    cases: list[MutationWalkCase] = []
    for idx, item in enumerate(raw_walks):
        walk_id = str(item.get("walk_id") or f"walk_{idx:03d}")
        steps = tuple(
            MutationWalkStep(
                step_index=int(s.get("step_index", si)),
                aligned_slot=str(s.get("aligned_slot", f"step_{si}")),
                text=str(s["text"]).strip(),
                notes=str(s.get("notes", "")),
            )
            for si, s in enumerate(item["steps"])
        )
        ctype = normalize_conflict_type(item.get("locked_contradiction_type")) or str(
            item.get("locked_contradiction_type", "Number")
        )
        cases.append(
            MutationWalkCase(
                walk_id=walk_id,
                target_text=str(item["target_text"]).strip(),
                locked_contradiction_type=ctype,
                locked_contradiction_desc=str(item.get("locked_contradiction_desc", "")),
                surface_consensus=tuple(str(x).strip() for x in item.get("surface_consensus", [])),
                context_consensus=tuple(str(x).strip() for x in item.get("context_consensus", [])),
                steps=steps,
                metadata=dict(item.get("metadata") or {}),
            )
        )
    return cases


def _default_blobs():
    from shared.libs.claim_matcher.blobs import Blobs

    return Blobs()


def load_pilot_csv_dataset(
    mutation_uri: str | Path,
    *,
    blobs: Any | None = None,
    version_map: Mapping[str, str] | None = None,
    require_both: bool = True,
    max_groups: int | None = None,
) -> list[ClaimGroup]:
    """Load Consensus/Conflict evaluation CSVs (``consensus.csv`` & ``conflict.csv``).

    Matches the pilot deliverable layout used by :mod:`shared.libs.claim_matcher.testset`:
    columns ``pair_id``, ``seed_id``, ``version``, ``label``, ``reference_text``,
    ``target_text``, ``reference_doi``. Supports both local directories and ``s3://`` URIs.
    """
    b = blobs if blobs is not None else _default_blobs()
    root = str(mutation_uri).rstrip("/")

    def _read_csv(filename: str) -> list[dict[str, str]]:
        uri = f"{root}/{filename}"
        raw = b.get(uri).decode("utf-8")
        return list(csv.DictReader(io.StringIO(raw)))

    consensus_rows = _read_csv("consensus.csv")
    conflict_rows = _read_csv("conflict.csv")

    sources: dict[str, str] = {}
    dois: dict[str, str | None] = {}
    cons_by_seed: dict[str, list[ClaimVariant]] = defaultdict(list)
    conf_by_seed: dict[str, list[ClaimVariant]] = defaultdict(list)

    for row in consensus_rows:
        sid = (row.get("seed_id") or "").strip()
        ref = (row.get("reference_text") or row.get("source_text") or "").strip()
        tgt = (row.get("target_text") or row.get("mutated_text") or "").strip()
        if not sid or not ref or not tgt:
            continue
        sources.setdefault(sid, ref)
        if row.get("reference_doi"):
            dois.setdefault(sid, row["reference_doi"].strip())
        subtype = infer_consensus_subtype(
            explicit_subtype=row.get("consensus_subtype") or row.get("rewrite_type"),
            version=row.get("version"),
            source_text=ref,
            variant_text=tgt,
            version_map=version_map,
        )
        cons_by_seed[sid].append(
            ClaimVariant(
                variant_id=(row.get("pair_id") or f"{sid}:cons:{len(cons_by_seed[sid])}").strip(),
                text=tgt,
                role="consensus",
                consensus_subtype=subtype,
                conflict_type=None,
                metadata={
                    "version": row.get("version"),
                    "label": row.get("label"),
                },
            )
        )

    for row in conflict_rows:
        sid = (row.get("seed_id") or "").strip()
        ref = (row.get("reference_text") or row.get("source_text") or "").strip()
        tgt = (row.get("target_text") or row.get("mutated_text") or "").strip()
        if not sid or not ref or not tgt:
            continue
        sources.setdefault(sid, ref)
        if row.get("reference_doi"):
            dois.setdefault(sid, row["reference_doi"].strip())
        ctype = normalize_conflict_type(row.get("label") or row.get("conflict_type"))
        if ctype is None:
            continue
        conf_by_seed[sid].append(
            ClaimVariant(
                variant_id=(row.get("pair_id") or f"{sid}:conf:{len(conf_by_seed[sid])}").strip(),
                text=tgt,
                role="conflict",
                consensus_subtype=None,
                conflict_type=ctype,
                metadata={
                    "version": row.get("version"),
                    "label": row.get("label"),
                },
            )
        )

    groups: list[ClaimGroup] = []
    for sid in sorted(sources):
        cons = cons_by_seed.get(sid, [])
        conf = conf_by_seed.get(sid, [])
        if require_both and (not cons or not conf):
            continue
        groups.append(
            ClaimGroup(
                seed_id=sid,
                source_text=sources[sid],
                consensus=tuple(cons),
                conflicts=tuple(conf),
                source_doi=dois.get(sid),
            )
        )
        if max_groups is not None and len(groups) >= max_groups:
            break
    return groups


def load_jsonl_dataset(
    path: str | Path,
    *,
    require_both: bool = True,
    max_groups: int | None = None,
) -> list[ClaimGroup]:
    """Load ``syn-claim-testset-v1`` style ``targets.jsonl`` grouped by ``seed_id``.

    Uses exact-copy ``L0`` rows (or explicit ``reference_text``) as ``source_text``;
    ``F``/``S``/``T`` ``C6`` items as Consensus (``T`` -> ``context``, ``F``/``S`` -> ``surface``);
    and ``C1``-``C8`` items as Conflict mutations.
    """
    rows = [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    by_seed: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row.get("keep") is False:
            continue
        sid = row.get("seed_id")
        if sid:
            by_seed[str(sid)].append(row)

    groups: list[ClaimGroup] = []
    for sid in sorted(by_seed):
        items = by_seed[sid]
        source_row = next(
            (r for r in items if r.get("operation") == "L0" or r.get("level") == "L0"),
            None,
        )
        source_text = (
            source_row["text"].strip()
            if source_row is not None
            else str(items[0].get("reference_text") or "").strip()
        )
        if not source_text:
            continue

        cons: list[ClaimVariant] = []
        conf: list[ClaimVariant] = []
        for r in items:
            if r is source_row:
                continue
            if r.get("gold_gate") == "no_match":
                continue
            primary = str(r.get("gold_primary") or "")
            tid = str(r.get("target_id") or f"{sid}:{len(cons) + len(conf)}")
            text = str(r.get("text") or "").strip()
            if not text:
                continue
            if primary.upper() == "C6":
                fam = str(r.get("family") or "").upper()
                subtype = "context" if fam == "T" else "surface"
                cons.append(
                    ClaimVariant(
                        variant_id=tid,
                        text=text,
                        role="consensus",
                        consensus_subtype=subtype,
                        metadata={"family": fam, "operation": r.get("operation")},
                    )
                )
            else:
                ctype = normalize_conflict_type(primary or r.get("changed_slot"))
                if ctype is not None:
                    conf.append(
                        ClaimVariant(
                            variant_id=tid,
                            text=text,
                            role="conflict",
                            conflict_type=ctype,
                            metadata={
                                "family": r.get("family"),
                                "changed_slot": r.get("changed_slot"),
                            },
                        )
                    )

        if require_both and (not cons or not conf):
            continue
        groups.append(
            ClaimGroup(
                seed_id=sid,
                source_text=source_text,
                consensus=tuple(cons),
                conflicts=tuple(conf),
            )
        )
        if max_groups is not None and len(groups) >= max_groups:
            break
    return groups


def load_class4_fixture(path: str | Path) -> list[ClaimGroup]:
    """Load local class-4 ``mutated_claims.json`` fixture into ``ClaimGroup`` objects."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    by_src: dict[str, dict[str, Any]] = {}
    for item in data.get("mutated_claims", []):
        orig = str(item.get("original_statement") or "").strip()
        mut = str(item.get("mutated_statement") or "").strip()
        if not orig or not mut:
            continue
        entry = by_src.setdefault(
            orig, {"seed_id": item.get("claim_id", f"c4_{len(by_src)}"), "cons": [], "conf": []}
        )
        cat = str(item.get("mutation_category") or "").upper()
        mtype = str(item.get("mutation_type") or "")
        if cat == "CONSENSUS":
            entry["cons"].append(
                ClaimVariant(
                    variant_id=str(item.get("claim_id") or f"cons_{len(entry['cons'])}"),
                    text=mut,
                    role="consensus",
                    consensus_subtype=infer_consensus_subtype(
                        version=mtype, source_text=orig, variant_text=mut
                    ),
                    metadata={"mutation_type": mtype},
                )
            )
        elif cat == "CONFLICT":
            ctype = normalize_conflict_type(mtype) or mtype or "Unknown"
            entry["conf"].append(
                ClaimVariant(
                    variant_id=str(item.get("claim_id") or f"conf_{len(entry['conf'])}"),
                    text=mut,
                    role="conflict",
                    conflict_type=ctype,
                    metadata={"mutation_type": mtype},
                )
            )

    return [
        ClaimGroup(
            seed_id=str(v["seed_id"]),
            source_text=src,
            consensus=tuple(v["cons"]),
            conflicts=tuple(v["conf"]),
        )
        for src, v in by_src.items()
    ]


def load_claim_groups(
    source: str | Path,
    *,
    dataset_format: str = "auto",
    blobs: Any | None = None,
    version_map: Mapping[str, str] | None = None,
    require_both: bool = True,
    max_groups: int | None = None,
) -> list[ClaimGroup]:
    """Unified entry point to load ``ClaimGroup`` lists from curated fixtures or pilot CSVs.

    ``dataset_format`` may be ``"auto"``, ``"curated"``, ``"pilot_csv"``, ``"jsonl"``, or ``"class4"``.
    """
    src_str = str(source)
    fmt = dataset_format.lower()

    if fmt == "auto":
        if src_str.startswith("s3://") or (Path(src_str).is_dir()):
            fmt = "pilot_csv"
        elif src_str.endswith(".jsonl"):
            fmt = "jsonl"
        elif src_str.endswith(("mutated_claims.json",)):
            fmt = "class4"
        else:
            fmt = "curated"

    if fmt == "curated":
        groups = load_curated_fixture(source)
        if require_both:
            groups = [g for g in groups if g.consensus and g.conflicts]
        return groups[:max_groups] if max_groups is not None else groups
    if fmt == "pilot_csv":
        return load_pilot_csv_dataset(
            source,
            blobs=blobs,
            version_map=version_map,
            require_both=require_both,
            max_groups=max_groups,
        )
    if fmt == "jsonl":
        return load_jsonl_dataset(source, require_both=require_both, max_groups=max_groups)
    if fmt == "class4":
        groups = load_class4_fixture(source)
        if require_both:
            groups = [g for g in groups if g.consensus and g.conflicts]
        return groups[:max_groups] if max_groups is not None else groups
    raise ValueError(f"Unsupported dataset_format: {dataset_format!r}")


def _default_local_dir() -> Path:
    """Local cache for S3 objects that must be memory-mapped (``$FG_DATA_DIR`` overrides)."""
    env = os.environ.get("FG_DATA_DIR")
    return Path(env) if env else Path.home() / ".cache" / "factual_geometry"


def load_embedding_matrix(
    uri_or_path: str | Path,
    *,
    blobs: Any | None = None,
    max_rows: int | None = None,
    seed: int = 42,
    local_dir: str | Path | None = None,
) -> np.ndarray:
    """Load a 2-D ``float32`` embedding matrix from a local or S3 ``.npy`` or batch ``.json``.

    S3 ``.npy`` objects are copied once into ``local_dir`` (default ``$FG_DATA_DIR`` or
    ``~/.cache/factual_geometry``) and memory-mapped, so a 4.7 GiB matrix is never fully in RAM.

    Supports:
    - Direct ``.npy`` files (local path or ``s3://bucket/key.npy``)
    - ``EmbedService`` metadata JSON files referencing ``embedding_npy_url``
    - ``.npz`` archives containing ``embeddings`` or ``X``
    """
    src = str(uri_or_path)
    b = blobs if blobs is not None else _default_blobs()

    if src.endswith(".json"):
        meta = b.get_json(src)
        npy_url = meta.get("embedding_npy_url") or meta.get("plain_uri")
        if not npy_url:
            raise ValueError(f"JSON metadata at {src} lacks 'embedding_npy_url' or 'plain_uri'")
        src = str(npy_url)

    if src.endswith(".npz"):
        raw = b.get(src)
        with np.load(io.BytesIO(raw), allow_pickle=False) as arc:
            key = "embeddings" if "embeddings" in arc.files else arc.files[0]
            mat = np.asarray(arc[key], dtype=np.float32)
    elif not src.startswith("s3://"):
        # Memory-map local .npy files so large scalability matrices sample without full RAM copy.
        mmap = np.load(src, mmap_mode="r", allow_pickle=False)
        if mmap.ndim != 2:
            raise ValueError(f"Expected 2-D embedding matrix at {src}, got shape {mmap.shape}")
        if max_rows is not None and mmap.shape[0] > max_rows:
            rng = np.random.RandomState(seed)
            idx = np.sort(rng.choice(mmap.shape[0], max_rows, replace=False))
            return np.asarray(mmap[idx], dtype=np.float32)
        return np.asarray(mmap, dtype=np.float32)
    else:
        # Copy the object to local disk once (Blobs.download keeps an existing copy) and memory-map
        # it. get_npy() would hold the whole matrix plus a BytesIO copy in RAM.
        if b is None or not hasattr(b, "download"):
            raise ValueError("S3 .npy loading requires a Blobs client with download()")
        local = Path(local_dir or _default_local_dir()) / Path(src.split("/")[-1]).name
        local = b.download(src, local)
        mmap = np.load(local, mmap_mode="r", allow_pickle=False)
        if mmap.ndim != 2:
            raise ValueError(f"Expected 2-D embedding matrix at {src}, got shape {mmap.shape}")
        if max_rows is not None and mmap.shape[0] > max_rows:
            rng = np.random.RandomState(seed)
            idx = np.sort(rng.choice(mmap.shape[0], max_rows, replace=False))
            return np.asarray(mmap[idx], dtype=np.float32)
        return np.asarray(mmap, dtype=np.float32)

    if mat.ndim != 2:
        raise ValueError(f"Expected 2-D embedding matrix at {src}, got shape {mat.shape}")
    if max_rows is not None and mat.shape[0] > max_rows:
        rng = np.random.RandomState(seed)
        idx = np.sort(rng.choice(mat.shape[0], max_rows, replace=False))
        mat = mat[idx]
    return np.ascontiguousarray(mat, dtype=np.float32)


def collect_unique_texts(groups: Sequence[ClaimGroup]) -> list[str]:
    """Return deduplicated claim texts across all source, consensus, and conflict strings."""
    seen: dict[str, None] = {}
    for g in groups:
        seen.setdefault(g.source_text, None)
        for v in g.consensus:
            seen.setdefault(v.text, None)
        for v in g.conflicts:
            seen.setdefault(v.text, None)
    return list(seen.keys())
