# Factual Geometry Diagnostic & Experimentation Suite

Isolated diagnostic probes and zero-training geometric post-processing baselines for
investigating `microsoft/harrier-oss-v1-0.6b` (`1024d`) scientific claim embeddings and
`256`-bit `PCAITQ` fingerprints (`services/cpu/fingerprint/pca_itq_params.npz`).

> **Non-destructive guarantee**: All code, fixtures, outputs, and exported `.npz` files live
> exclusively under `experiments/factual_geometry/`. Production services, SQS/S3 message
> schemas, and `services/cpu/fingerprint/pca_itq_params.npz` are strictly read-only.

## Layout

```
factual_geometry/
  encoder.py, loaders.py, metrics.py, transforms.py, text_norm.py, paths.py
  probes/          Harrier probes 1–4 and the encoder/fingerprint parity check
  fof/             FOF-80M vs F2LLM-v2-80M encoder, eval CLI, and plots
  fixtures/        Curated sanity JSON and the 9 collision pairs
  tests/           CPU unit tests (no model download)
  docs/            Written-up reports
  results/         Probe figures, FOF CSVs/plots, and 320→256 ITQ fits
  cache/           Local embedding cache (gitignored)
```

| Report | Path |
| --- | --- |
| Harrier probes 1–4 | [`docs/RESULTS_REPORT.md`](docs/RESULTS_REPORT.md) |
| FOF vs F2LLM vs Harrier | [`docs/FOF_RESULTS_REPORT.md`](docs/FOF_RESULTS_REPORT.md) |
| Nine fingerprint collisions | [`docs/collisions_and_near_neighbors.md`](docs/collisions_and_near_neighbors.md) |
| Supervisor brief | [`docs/SUPERVISOR_README.md`](docs/SUPERVISOR_README.md) |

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
| `probes/probe_1_factual_gap.py` | 3-stage gap diagnostic: Raw 1024d Harrier $\rightarrow$ 256d continuous `(x - c) @ W` $\rightarrow$ 256-bit binarized PCA-ITQ |
| `probes/probe_2_mutation_walk.py` | Multi-slot gradual boundary walk tracking $d(s_k, t)$ vs. $r_{\text{in}}(t)$ and exact crossing step $k^*$ |
| `probes/probe_3_subspace_diagnostics.py` | Full 1024d corpus PCA tail-variance energy (PCs 1–256 vs. 257–1024) + context-vs-mutation angle $\theta$ |
| `probes/probe_4_instruction_ablation.py` | Raw string encoding vs. `TARGET_PROMPT` and verification-aware `Instruct: ...\nQuery: ` prefixes |
| `transforms.py` | ABTT, PCA-Whitening, ZCA-Whitening, Dual-Subspace (`128` retrieval + `128` factual bits), and drop-in `float32` `.npz` export/verification |
| `text_norm.py` | Normalization modes `raw`, `unicode_ws` (NFC, keeps scientific symbols), `fof_paper_ascii` (the FOF model card's `clean`, verbatim) |
| `fof/fof_encoder.py` | Cached last-token 320-d encoder for `MaxDevv/FOF-80M` and `codefuse-ai/F2LLM-v2-80M` (max 1,024 tokens, dimension and pooling checks) |
| `fof/eval_fof_benchmark.py` | FOF-80M vs F2LLM-v2-80M vs Harrier on the pilot groups: separability, preference, ROC-AUC, Cohen's d, `Δm`, collision pairs, optional retrieval and 320 → 256 PCA-ITQ fits |
| `fof/plot_fof_comparison.py` | Figures from the benchmark CSVs (runs under any Python with matplotlib) |

## Running the Unit Tests (CPU, No Model Download)

From the FactTrace-Prod repo root:

```bash
PYTHONPATH=$(pwd) pytest experiments/factual_geometry/tests/ -v
```

## CLI Recipes

All probes default to the curated sanity fixtures under `experiments/factual_geometry/fixtures/`
and accept `--cache-dir /tmp/harrier_cache` so repeated runs reuse cached embeddings.
Commands assume the FactTrace-Prod repo root is the working directory.

### Probe 1 — Multi-Stage Factual Gap Diagnostic

Curated 8-claim sanity fixture:

```bash
PYTHONPATH=$(pwd) python -m experiments.factual_geometry.probes.probe_1_factual_gap \
  --cache-dir /tmp/harrier_cache \
  --output-dir experiments/factual_geometry/results/probe_1_sanity
```

Pilot Consensus/Conflict evaluation CSVs (local directory or S3 prefix containing `consensus.csv` and `conflict.csv`):

```bash
PYTHONPATH=$(pwd) python -m experiments.factual_geometry.probes.probe_1_factual_gap \
  --dataset s3://facttrace-matcher-testset-us-east-1/pilot/mutation/ \
  --format pilot_csv \
  --max-groups 500 \
  --cache-dir /tmp/harrier_cache \
  --output-dir experiments/factual_geometry/results/probe_1_pilot
```

### Probe 2 — Gradual Mutation Walk / Boundary Probing

```bash
PYTHONPATH=$(pwd) python -m experiments.factual_geometry.probes.probe_2_mutation_walk \
  --walks experiments/factual_geometry/fixtures/mutation_walks.json \
  --cache-dir /tmp/harrier_cache \
  --output-dir experiments/factual_geometry/results/probe_2
```

### Probe 3 — Tail-Variance Energy & Subspace Orthogonality

Against a local or S3 `.npy` corpus sample (or an `EmbedService` metadata `.json`):

```bash
PYTHONPATH=$(pwd) python -m experiments.factual_geometry.probes.probe_3_subspace_diagnostics \
  --dataset experiments/factual_geometry/fixtures/probe_sanity.json \
  --corpus-embeddings s3://facttrace-matcher-testset-us-east-1/pilot/scalability/embeddings/embeddings.npy \
  --max-corpus-rows 50000 \
  --cache-dir /tmp/harrier_cache \
  --output-dir experiments/factual_geometry/results/probe_3
```

### Probe 4 — Harrier Instruction-Prefix Ablation

```bash
PYTHONPATH=$(pwd) python -m experiments.factual_geometry.probes.probe_4_instruction_ablation \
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

### FOF-80M vs F2LLM-v2-80M benchmark

Compares `MaxDevv/FOF-80M`, its base `codefuse-ai/F2LLM-v2-80M` and Harrier on the 5,748 pilot groups
(22,532 texts). Harrier vectors come from the Probe 1/4 caches (`<data-dir>/harrier_cache/`), so Harrier is
not re-encoded. Model vectors are cached under `experiments/factual_geometry/cache/` (gitignored); outputs go to
`experiments/factual_geometry/results/fof_eval/` (`FOF_COMPARISON_REPORT.md`, CSVs, `decision_gate.json`).
The written-up results of the full pilot run are in [`docs/FOF_RESULTS_REPORT.md`](docs/FOF_RESULTS_REPORT.md).

Data layout under `FG_DATA_DIR`: `pilot_stage/{consensus,conflict}.csv`, `harrier_cache/`, and for the
optional stages `claims.csv`, `embeddings.npy`, `embeddings_ids.csv` (from `s3://facttrace-pilot-deliverables/scalability/`).

```bash
export PYTHONPATH=$(pwd) FG_DATA_DIR=/home/ubuntu/data/factual_geometry

# Dry run: 50 groups, all three normalization modes (about 15 s on a T4)
.venv/bin/python -m experiments.factual_geometry.fof.eval_fof_benchmark --max-groups 50 --device cuda \
  --output-dir /tmp/fof_dry_run

# Full pilot, chosen normalization modes only
.venv/bin/python -m experiments.factual_geometry.fof.eval_fof_benchmark --device cuda \
  --norm-mode raw fof_paper_ascii --primary-norm raw

# Full pilot + Step-1 retrieval and fresh 320 -> 256 PCA-ITQ fits on a 100k claims.csv slice
nohup .venv/bin/python -m experiments.factual_geometry.fof.eval_fof_benchmark --device cuda \
  --run-retrieval --fit-itq --corpus-size 100000 \
  > $FG_DATA_DIR/results/fof_eval.log 2>&1 &

# Figures (system python3 has matplotlib; the locked .venv does not)
python3 experiments/factual_geometry/fof/plot_fof_comparison.py
```

- `--norm-mode`: any of `raw`, `unicode_ws`, `fof_paper_ascii`. `fof_paper_ascii` deletes `−`, `–`, `±`, Greek
  letters and superscripts (`(− 2.0SD)` becomes `( 2.0SD)`), so it is a test of the card's preprocessing, not a default.
- `--primary-norm` (default `raw`, the same input as the Harrier caches) selects the headline tables, retrieval and ITQ.
- `--run-retrieval`: pool = pilot sources + `--corpus-size` random `claims.csv` claims; every Consensus and Conflict
  variant queries for its source by exact cosine. Harrier runs on the same pool using the stored `embeddings.npy`.
- `--fit-itq`: fits `(c, W)` (`320`, `320 x 256`) with the production recipe (seed 42, 50 ITQ iterations, 50k ITQ
  sample) on the same slice and writes only `results/fof_pca_itq_params.npz` and `results/base_f2llm_pca_itq_params.npz`,
  then reruns Probe 1 and Probe 3. The production `pca_itq_params.npz` is never applied to 320-d vectors.

Hardware and runtime (Tesla T4, `float32`): about 50 s per model per normalization mode for the pilot texts, so about
6 minutes for 2 models x 3 modes; the 100k retrieval/ITQ slice adds about 5 minutes per model. The full 1.23M slice
needs about 1 hour and 1.6 GB of cache per model. CPU works but is roughly 10x slower.
