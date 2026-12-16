# Factual Geometry Diagnostic & Experimentation Suite

Isolated diagnostic probes and zero-training geometric post-processing baselines for
investigating `microsoft/harrier-oss-v1-0.6b` (`1024d`) scientific claim embeddings and
`256`-bit `PCAITQ` fingerprints (`services/cpu/fingerprint/pca_itq_params.npz`).

> **Non-destructive guarantee**: All code, fixtures, outputs, and exported `.npz` files live
> exclusively under `experiments/factual_geometry/`. Production services, SQS/S3 message
> schemas, and `services/cpu/fingerprint/pca_itq_params.npz` are strictly read-only.

## Core Definitions

For a source claim $t$, its factual equivalence class $E(t)$ (valid Consensus paraphrases,
stratified into `surface` vs. `context` rewrites), and factual contradictions $x \notin E(t)$
(the 7 Conflict types: `Number`, `Direction`, `Significance`, `Scope`, `Causal wording`,
`Certainty`, `Attribution`):

- **Cohesion radius**: $r_{\text{in}}(t) = \max_{x \in E(t)} d(x, t)$
- **Separation radius**: $r^*(t) = \min_{x \notin E(t)} d(x, t)$
- **Factual gap**: $g(t) = r^*(t) - r_{\text{in}}(t)$ ($g(t) > 0$ = separable; $g(t) < 0$ = overlap)
- **Robust percentile gap**: $g_{90/10}(t) = P_{10}(d_{\text{out}}) - P_{90}(d_{\text{in}})$

## Modules

| File | Purpose |
| --- | --- |
| `metrics.py` | `cosine_distance`, `hamming_distance` (with optional bit slices), `compute_factual_gap`, failure-mode classification, length stratification |
| `loaders.py` | Unified loaders for curated JSON/YAML fixtures, pilot `consensus.csv`/`conflict.csv` (local or `s3://`), `syn-claim-testset-v1` JSONL, and `.npy` / `EmbedService` `.json` batches |
| `encoder.py` | Lazy `HarrierEncoder` (`microsoft/harrier-oss-v1-0.6b`, L2-normalized `float32`, optional local `.npz` cache) + `PrecomputedEncoder` for fast CPU tests |
| `probe_1_factual_gap.py` | 3-stage gap diagnostic: Raw 1024d Harrier $\rightarrow$ 256d continuous `(x - c) @ W` $\rightarrow$ 256-bit binarized PCA-ITQ |
| `probe_2_mutation_walk.py` | Multi-slot gradual boundary walk tracking $d(s_k, t)$ vs. $r_{\text{in}}(t)$ and exact crossing step $k^*$ |
| `probe_3_subspace_diagnostics.py` | Full 1024d corpus PCA tail-variance energy (PCs 1–256 vs. 257–1024) + context-vs-mutation angle $\theta$ |
| `probe_4_instruction_ablation.py` | Raw string encoding vs. `TARGET_PROMPT` and verification-aware `Instruct: ...\nQuery: ` prefixes |
| `transforms.py` | ABTT, PCA-Whitening, ZCA-Whitening, Dual-Subspace (`128` retrieval + `128` factual bits), and drop-in `float32` `.npz` export/verification |

## Running the Unit Tests (CPU, No Model Download)

```bash
PYTHONPATH=$(pwd) pytest experiments/factual_geometry/tests/ -v
```

## CLI Recipes

All probes default to the curated sanity fixtures under `experiments/factual_geometry/fixtures/`
and accept `--cache-dir /tmp/harrier_cache` so repeated runs reuse cached embeddings.

### Probe 1 — Multi-Stage Factual Gap Diagnostic

Curated 8-claim sanity fixture:

```bash
PYTHONPATH=$(pwd) python -m experiments.factual_geometry.probe_1_factual_gap \
  --cache-dir /tmp/harrier_cache \
  --output-dir experiments/factual_geometry/results/probe_1_sanity
```

Pilot Consensus/Conflict evaluation CSVs (local directory or S3 prefix containing `consensus.csv` and `conflict.csv`):

```bash
PYTHONPATH=$(pwd) python -m experiments.factual_geometry.probe_1_factual_gap \
  --dataset s3://facttrace-matcher-testset-us-east-1/pilot/mutation/ \
  --format pilot_csv \
  --max-groups 500 \
  --cache-dir /tmp/harrier_cache \
  --output-dir experiments/factual_geometry/results/probe_1_pilot
```

### Probe 2 — Gradual Mutation Walk / Boundary Probing

```bash
PYTHONPATH=$(pwd) python -m experiments.factual_geometry.probe_2_mutation_walk \
  --walks experiments/factual_geometry/fixtures/mutation_walks.json \
  --cache-dir /tmp/harrier_cache \
  --output-dir experiments/factual_geometry/results/probe_2
```

### Probe 3 — Tail-Variance Energy & Subspace Orthogonality

Against a local or S3 `.npy` corpus sample (or an `EmbedService` metadata `.json`):

```bash
PYTHONPATH=$(pwd) python -m experiments.factual_geometry.probe_3_subspace_diagnostics \
  --dataset experiments/factual_geometry/fixtures/probe_sanity.json \
  --corpus-embeddings s3://facttrace-matcher-testset-us-east-1/pilot/scalability/embeddings/embeddings.npy \
  --max-corpus-rows 50000 \
  --cache-dir /tmp/harrier_cache \
  --output-dir experiments/factual_geometry/results/probe_3
```

### Probe 4 — Harrier Instruction-Prefix Ablation

```bash
PYTHONPATH=$(pwd) python -m experiments.factual_geometry.probe_4_instruction_ablation \
  --dataset experiments/factual_geometry/fixtures/probe_sanity.json \
  --cache-dir /tmp/harrier_cache \
  --output-dir experiments/factual_geometry/results/probe_4
```

### Unsupervised Geometric Baselines & Drop-In `.npz` Export

Fit ABTT, PCA-Whitening, ZCA-Whitening, and Dual-Subspace (`128+128`) baselines on a frozen
Harrier corpus `.npy`, compare factual gap + Step-1 retrieval recall, and optionally export
a drop-in `.npz` verified bit-for-bit against `services/cpu/fingerprint/pca_itq.py`:

```bash
PYTHONPATH=$(pwd) python -m experiments.factual_geometry.transforms \
  --dataset experiments/factual_geometry/fixtures/probe_sanity.json \
  --corpus-embeddings /path/to/corpus_embeddings.npy \
  --max-corpus-rows 50000 \
  --abtt-k 10 \
  --export-transform dual_128ret_128whitened_tail \
  --export-path experiments/factual_geometry/results/transforms/dual_128_128.npz \
  --cache-dir /tmp/harrier_cache
```
