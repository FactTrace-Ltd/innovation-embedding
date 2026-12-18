"""Stable filesystem roots for the factual-geometry suite.

``PACKAGE_ROOT`` is this directory. ``PROJECT_ROOT`` is the parent of the
``experiments/`` checkout (FactTrace-Prod) when the suite lives at
``FactTrace-Prod/experiments/factual_geometry``. Probe CLIs insert it on
``sys.path`` so ``services`` and ``shared`` import.
"""

from __future__ import annotations

from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent
EXPERIMENTS_ROOT = PACKAGE_ROOT.parent
PROJECT_ROOT = EXPERIMENTS_ROOT.parent
FIXTURES_DIR = PACKAGE_ROOT / "fixtures"
RESULTS_DIR = PACKAGE_ROOT / "results"
CACHE_DIR = PACKAGE_ROOT / "cache"
DOCS_DIR = PACKAGE_ROOT / "docs"

# Step-2 hybrid benchmark and adaptation ladder (experiments/factual_geometry/step2).
SPLITS_DIR = RESULTS_DIR / "splits"
STEP2_RESULTS_DIR = RESULTS_DIR / "step2_hybrid"
ADAPTATION_DIR = RESULTS_DIR / "regularized_adaptation"
STEP2_HARRIER_CACHE_DIR = CACHE_DIR / "harrier_step2"
SEMANTIC_RESULTS_DIR = RESULTS_DIR / "semantic_geometry"
