"""Factual Geometry Diagnostic & Experimentation Suite.

Isolated diagnostic probes and zero-training geometric transforms for investigating
scientific claim embeddings (``microsoft/harrier-oss-v1-0.6b``) and 256-bit PCA-ITQ
fingerprints without modifying any production service, schema, or fitted parameter file.
"""

from .metrics import (
    FactualGapResult,
    classify_failure_mode,
    compute_factual_gap,
    cosine_distance,
    hamming_distance,
    length_bucket,
    token_count,
)

__all__ = [
    "FactualGapResult",
    "classify_failure_mode",
    "compute_factual_gap",
    "cosine_distance",
    "hamming_distance",
    "length_bucket",
    "token_count",
]
