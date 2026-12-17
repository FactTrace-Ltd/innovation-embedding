# FOF-80M vs F2LLM-v2-80M vs Harrier: pilot factual-geometry comparison

**Data:** 5,748 pilot groups, 22,532 unique texts, 12,379 (source, consensus, conflict) triplets; surface groups 3,938, context groups 4,308, symbol-heavy groups 1,791.
**Models:** `codefuse-ai/F2LLM-v2-80M` @ `ad88d7a12671`; `MaxDevv/FOF-80M` @ `25ed05b1751d` (dtype `float32`, last-token pooling, max 1,024 tokens, no instruction prefix).
**Headline normalization:** `raw` (same input text as the Harrier caches). Truncated inputs: base_raw 0, base_unicode_ws 0, base_fof_paper_ascii 0, fof_raw 0, fof_unicode_ws 0, fof_fof_paper_ascii 0.
**Metrics:** separability `Pr(r* > r_in)` per group on cosine distance; triplet preference `Pr(cos(A,P) > cos(A,N))`; ROC-AUC and Cohen's d of `cos(A,P)` vs `cos(A,N)`. Cosines and `g` are not comparable across models (FOF compresses cosines).

## 1. Headline (subset)

| Condition | Subset | Groups | Sep | Pref | AUC | d | cos(A,P) p50 | cos(A,N) p50 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Harrier (raw) | all | 5,748 | 30.3% | 52.5% | 0.529 | 0.07 | 0.942 | 0.922 |
| Harrier (raw) | surface | 3,938 | 71.0% | 80.2% | 0.801 | 1.21 | 0.988 | 0.925 |
| Harrier (raw) | context | 4,308 | 16.7% | 28.3% | 0.280 | -0.80 | 0.840 | 0.917 |
| Harrier (contradiction_sensitive) | all | 5,748 | 43.6% | 64.9% | 0.636 | 0.45 | 0.957 | 0.924 |
| Harrier (contradiction_sensitive) | surface | 3,938 | 86.7% | 90.9% | 0.907 | 1.57 | 0.990 | 0.925 |
| Harrier (contradiction_sensitive) | context | 4,308 | 29.1% | 42.2% | 0.388 | -0.34 | 0.904 | 0.923 |
| F2LLM-v2-80M (raw) | all | 5,748 | 30.9% | 53.4% | 0.532 | 0.08 | 0.888 | 0.860 |
| F2LLM-v2-80M (raw) | surface | 3,938 | 71.6% | 80.5% | 0.801 | 1.18 | 0.975 | 0.872 |
| F2LLM-v2-80M (raw) | context | 4,308 | 17.3% | 29.6% | 0.288 | -0.76 | 0.691 | 0.846 |
| FOF-80M (raw) | all | 5,748 | 37.4% | 57.7% | 0.570 | 0.25 | 0.982 | 0.905 |
| FOF-80M (raw) | surface | 3,938 | 72.9% | 81.4% | 0.814 | 1.07 | 0.999 | 0.912 |
| FOF-80M (raw) | context | 4,308 | 25.7% | 36.9% | 0.354 | -0.33 | 0.775 | 0.893 |

## 2. Conflict types (separability / ROC-AUC)

| Conflict type | Harrier (raw) | Harrier (contradiction_sensitive) | F2LLM-v2-80M (raw) | FOF-80M (raw) |
| --- | ---: | ---: | ---: | ---: |
| Number | 19.4% / 0.453 | 41.7% / 0.631 | 31.1% / 0.542 | 73.1% / 0.838 |
| Direction | 22.3% / 0.502 | 58.6% / 0.766 | 25.5% / 0.520 | 17.6% / 0.450 |
| Significance | 37.3% / 0.525 | 68.0% / 0.786 | 34.7% / 0.519 | 40.4% / 0.562 |
| Scope | 33.6% / 0.567 | 35.1% / 0.580 | 33.0% / 0.565 | 37.8% / 0.584 |
| Causal wording | 34.7% / 0.541 | 38.2% / 0.575 | 35.9% / 0.544 | 32.0% / 0.507 |
| Certainty | 22.6% / 0.480 | 22.2% / 0.483 | 21.1% / 0.445 | 24.9% / 0.466 |
| Attribution | 39.4% / 0.633 | 42.8% / 0.643 | 33.5% / 0.581 | 33.5% / 0.583 |

## 3. Margin shift per triplet (`Δm = m(new) - m(base)`, `m = cos(A,P) - cos(A,N)`)

| New | Base | Slice | Mean Δm | Median Δm | % Δm > 0 |
| --- | --- | --- | ---: | ---: | ---: |
| FOF-80M (raw) | F2LLM-v2-80M (raw) | all | 0.0354 | 0.0069 | 54.2% |
| FOF-80M (raw) | F2LLM-v2-80M (raw) | surface | 0.0150 | -0.0036 | 47.4% |
| FOF-80M (raw) | F2LLM-v2-80M (raw) | context | 0.0532 | 0.0181 | 60.3% |
| FOF-80M (raw) | F2LLM-v2-80M (raw) | Number | 0.2342 | 0.1948 | 85.7% |
| FOF-80M (raw) | F2LLM-v2-80M (raw) | Direction | -0.0134 | -0.0111 | 41.0% |
| FOF-80M (unicode_ws) | F2LLM-v2-80M (unicode_ws) | all | 0.0354 | 0.0068 | 54.2% |
| FOF-80M (fof_paper_ascii) | F2LLM-v2-80M (fof_paper_ascii) | all | 0.0354 | 0.0067 | 54.2% |
| F2LLM-v2-80M (raw) | Harrier (raw) | all | 0.0069 | 0.0012 | 51.1% |
| FOF-80M (raw) | Harrier (raw) | all | 0.0423 | 0.0035 | 53.9% |
| FOF-80M (raw) | Harrier (contradiction_sensitive) | all | 0.0241 | -0.0033 | 47.2% |

Comparisons against Harrier are scale-dependent (different cosine ranges); FOF vs F2LLM share an architecture.

## 4. Claim length and failure modes

| Length bucket | Harrier (raw) | Harrier (contradiction_sensitive) | F2LLM-v2-80M (raw) | FOF-80M (raw) |
| --- | ---: | ---: | ---: | ---: |
| short (<25) | 32.7% (n=4335) | 45.8% (n=4335) | 33.4% (n=4335) | 37.8% (n=4335) |
| medium (25-39) | 23.1% (n=1301) | 37.6% (n=1301) | 23.5% (n=1301) | 36.3% (n=1301) |
| multi_slot (40-80) | 22.3% (n=112) | 30.4% (n=112) | 21.4% (n=112) | 33.0% (n=112) |
| long (>80) | - (n=0) | - (n=0) | - (n=0) | - (n=0) |

| Condition | Separable | Separation trap | Cohesion failure (context) | Both |
| --- | ---: | ---: | ---: | ---: |
| Harrier (raw) | 1741 | 1920 | 1368 | 719 |
| Harrier (contradiction_sensitive) | 2507 | 1448 | 1459 | 334 |
| F2LLM-v2-80M (raw) | 1777 | 1903 | 1360 | 708 |
| FOF-80M (raw) | 2149 | 1744 | 1189 | 666 |

## 5. Normalization (80M models)

| Norm mode | Texts changed | Non-ASCII texts left |
| --- | ---: | ---: |
| raw | 0 | 4,885 |
| unicode_ws | 554 | 4,429 |
| fof_paper_ascii | 4,885 | 0 |

| Condition | All sep / AUC | Number sep / AUC | Symbol-heavy sep / AUC | Symbol-heavy Number sep / AUC | ASCII-only sep / AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| F2LLM-v2-80M (raw) | 30.9% / 0.532 | 31.1% / 0.542 | 27.0% / 0.523 | 23.8% / 0.524 | 32.7% / 0.536 |
| F2LLM-v2-80M (unicode_ws) | 30.9% / 0.532 | 31.1% / 0.542 | 27.1% / 0.522 | 23.8% / 0.524 | 32.7% / 0.536 |
| F2LLM-v2-80M (fof_paper_ascii) | 31.0% / 0.532 | 31.2% / 0.543 | 27.4% / 0.523 | 24.1% / 0.526 | 32.7% / 0.536 |
| FOF-80M (raw) | 37.4% / 0.570 | 73.1% / 0.838 | 37.2% / 0.581 | 68.8% / 0.820 | 37.5% / 0.566 |
| FOF-80M (unicode_ws) | 37.4% / 0.570 | 73.1% / 0.838 | 37.2% / 0.581 | 68.8% / 0.821 | 37.5% / 0.566 |
| FOF-80M (fof_paper_ascii) | 37.3% / 0.570 | 72.9% / 0.836 | 37.0% / 0.579 | 68.5% / 0.817 | 37.5% / 0.566 |

## 6. Nine exact-collision pairs

| Pair | Tag | Change | Harrier (raw) cos (rank) | F2LLM-v2-80M (raw) cos (rank) | FOF-80M (raw) cos (rank) |
| ---: | --- | --- | ---: | ---: | ---: |
| 1 | numeric | Number change: up-regulated 2.1 fold vs 2.34 fold | 0.9979 (6) | 0.9851 (6) | 0.4955 (7) |
| 2 | numeric | Numbers + condition: 2.20 Å (10 conformations) vs 1.66 Å (100 conformations) | 0.9978 (7) | 0.9315 (9) | 0.6197 (6) |
| 3 | numeric | Number change: p = 0.003 vs p = 0.037 | 0.9993 (3) | 0.9813 (7) | 0.8260 (4) |
| 4 | entity_swap | Entity IDs: ucqPA.A5–2 / ccqPA.A5–5 vs ucqPA.A5–3 / ccqPA.A5–6 | 0.9985 (5) | 0.9746 (8) | 0.8166 (5) |
| 5 | numeric | Number change: ~31% homology vs ~49% homology | 0.9994 (2) | 0.9948 (3) | 0.4622 (8) |
| 6 | trivial | Trivial paraphrase: 'than in' vs 'than those in' | 0.9996 (1) | 0.9998 (1) | 1.0000 (1) |
| 7 | numeric | Number + condition: 22% at 60% intensity vs 61% at 75% intensity | 0.9992 (4) | 0.9933 (4) | 0.1753 (9) |
| 8 | trivial | Trivial paraphrase: 'Of 48 patients' vs 'Out of 48 patients' | 0.9965 (8) | 0.9903 (5) | 0.9998 (3) |
| 9 | trivial | Trivial paraphrase: 'The results suggest' vs 'The results obtained suggest' | 0.9949 (9) | 0.9960 (2) | 0.9999 (2) |

| Condition | Pair 6 cos | Closest of 5/3/7/4 | Margin 6 - closest | All numeric/entity below trivial | # numeric/entity below all trivial | Pair 4 rank | Pair 4 below trivial |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Harrier (raw) | 0.9996 | 5 (0.9994) | 0.0001 | no | 0/6 | 5 | no |
| F2LLM-v2-80M (raw) | 0.9998 | 5 (0.9948) | 0.0049 | no | 4/6 | 8 | yes |
| F2LLM-v2-80M (unicode_ws) | 0.9998 | 5 (0.9948) | 0.0049 | no | 4/6 | 8 | yes |
| F2LLM-v2-80M (fof_paper_ascii) | 0.9998 | 5 (0.9948) | 0.0049 | no | 4/6 | 8 | yes |
| FOF-80M (raw) | 1.0000 | 3 (0.8260) | 0.1740 | yes | 6/6 | 5 | yes |
| FOF-80M (unicode_ws) | 1.0000 | 3 (0.8260) | 0.1740 | yes | 6/6 | 5 | yes |
| FOF-80M (fof_paper_ascii) | 1.0000 | 3 (0.8260) | 0.1740 | yes | 6/6 | 8 | yes |

Harrier values are the stored production vectors (`embeddings.npy`). Rank 1 = most similar of the 9. All conditions are in `collisions.csv`.

## 7. Step-1 retrieval (cosine Recall@k)

Pool: pilot sources + `claims.csv` distractors = 105,748 claims. Queries: every Consensus (paraphrase) and Conflict variant; hit = its own source.

| Condition | Query set | N | R@10 | R@100 | R@1000 |
| --- | --- | ---: | ---: | ---: | ---: |
| F2LLM-v2-80M (raw) | paraphrase_all | 8,246 | 97.7% | 99.4% | 99.9% |
| F2LLM-v2-80M (raw) | paraphrase_surface | 3,938 | 100.0% | 100.0% | 100.0% |
| F2LLM-v2-80M (raw) | paraphrase_context | 4,308 | 95.6% | 98.9% | 99.8% |
| F2LLM-v2-80M (raw) | conflict_all | 8,549 | 97.3% | 99.3% | 99.8% |
| F2LLM-v2-80M (raw) | conflict_Number | 1,246 | 97.2% | 99.4% | 100.0% |
| FOF-80M (raw) | paraphrase_all | 8,246 | 62.0% | 67.5% | 76.1% |
| FOF-80M (raw) | paraphrase_surface | 3,938 | 99.5% | 99.7% | 100.0% |
| FOF-80M (raw) | paraphrase_context | 4,308 | 27.8% | 38.1% | 54.3% |
| FOF-80M (raw) | conflict_all | 8,549 | 51.1% | 57.8% | 67.9% |
| FOF-80M (raw) | conflict_Number | 1,246 | 17.4% | 27.5% | 42.4% |
| Harrier (raw) | paraphrase_all | 8,246 | 98.6% | 99.6% | 99.8% |
| Harrier (raw) | paraphrase_surface | 3,938 | 100.0% | 100.0% | 100.0% |
| Harrier (raw) | paraphrase_context | 4,308 | 97.4% | 99.2% | 99.6% |
| Harrier (raw) | conflict_all | 8,549 | 98.5% | 99.6% | 99.9% |
| Harrier (raw) | conflict_Number | 1,246 | 98.2% | 99.8% | 100.0% |

Production PCA-ITQ recall 0.917/0.989/0.999 measures Hamming search vs exact-cosine neighbours (ANN fidelity), not paraphrase recall; the Harrier row above is the like-for-like reference. Harrier distractors use the stored production vectors and pilot texts the locally re-encoded cache.

## 8. Fresh 320 -> 256 PCA-ITQ fits

| Model | Fit rows | Variance top 256 | Bit balance min-max | Bits in 48-51% | Params |
| --- | ---: | ---: | ---: | ---: | --- |
| F2LLM-v2-80M (raw) | 100,000 | 98.3% | 49.2%-50.6% | 100.0% | `experiments/factual_geometry/results/base_f2llm_pca_itq_params.npz` |
| FOF-80M (raw) | 100,000 | 99.9% | 45.7%-54.0% | 57.0% | `experiments/factual_geometry/results/fof_pca_itq_params.npz` |

| Model | Stage | All sep | Surface sep | Context sep | Mean g (all) |
| --- | --- | ---: | ---: | ---: | ---: |
| F2LLM-v2-80M (raw) | stage1_raw_320d | 30.9% | 71.6% | 17.3% | -0.1148 |
| F2LLM-v2-80M (raw) | stage2_cont_256d | 31.0% | 71.8% | 17.3% | -0.1219 |
| F2LLM-v2-80M (raw) | stage3_bin_256bit | 30.1% | 70.1% | 16.7% | -0.0724 |
| FOF-80M (raw) | stage1_raw_320d | 37.4% | 72.9% | 25.7% | -0.0658 |
| FOF-80M (raw) | stage2_cont_256d | 37.7% | 72.8% | 26.2% | -0.1157 |
| FOF-80M (raw) | stage3_bin_256bit | 35.1% | 69.1% | 24.5% | -0.0723 |
| Harrier (reference) | stage1 / stage2 / stage3 | 30.3% / 32.3% / 29.9% | - | - | - |

| Model | Category | Head PCs 1-256 % | Tail PCs 257-320 % |
| --- | --- | ---: | ---: |
| F2LLM-v2-80M (raw) | Consensus (surface) | 97.4 | 2.6 |
| F2LLM-v2-80M (raw) | Consensus (context) | 97.6 | 2.4 |
| F2LLM-v2-80M (raw) | Conflict: Number | 97.1 | 2.9 |
| FOF-80M (raw) | Consensus (surface) | 99.2 | 0.8 |
| FOF-80M (raw) | Consensus (context) | 99.8 | 0.2 |
| FOF-80M (raw) | Conflict: Number | 99.8 | 0.2 |

- F2LLM-v2-80M (raw): angle between `v_ctx` and `v_mut` mean 49.3°, median 36.7° over 6,601 pairs (Harrier: 49.1° / 37.5°).
- FOF-80M (raw): angle between `v_ctx` and `v_mut` mean 47.1°, median 44.2° over 6,601 pairs (Harrier: 49.1° / 37.5°).

The 320-d tail is PCs 257-320 (64 dims) vs 257-1024 for Harrier, so tail energy is not directly comparable. Fits use the `claims.csv` slice, not run 523e6c29.

## Decision Gate Summary

Rules: the candidate *beats prompted Harrier* if its separability and ROC-AUC exceed `harrier_contradiction_sensitive` on surface, Number, Direction; it *hurts ctx* if its context separability is below production Harrier (raw); Recall@1000 is *kept* if paraphrase R@1000 is within 1% of Harrier on the same pool.

- **FOF-80M (raw): 3. Borrow the recipe, not the 80M weights.** surface 72.9% vs 86.7% (no), Number 73.1% vs 41.7% (beats), Direction 17.6% vs 58.6% (no). Context sep 25.7% vs Harrier raw 16.7%. Paraphrase R@1000: 76.1% vs 99.8%.
- **FOF-80M (unicode_ws): 3. Borrow the recipe, not the 80M weights.** surface 72.8% vs 86.7% (no), Number 73.1% vs 41.7% (beats), Direction 17.6% vs 58.6% (no). Context sep 25.7% vs Harrier raw 16.7%. Paraphrase R@1000: not run.
- **FOF-80M (fof_paper_ascii): 3. Borrow the recipe, not the 80M weights.** surface 72.7% vs 86.7% (no), Number 72.9% vs 41.7% (beats), Direction 17.5% vs 58.6% (no). Context sep 25.7% vs Harrier raw 16.7%. Paraphrase R@1000: not run.
