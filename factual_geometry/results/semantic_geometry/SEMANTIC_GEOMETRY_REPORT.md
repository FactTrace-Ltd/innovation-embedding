# Semantic geometry on frozen Harrier

Linear probes only: no SGD, no LoRA, no re-encode of the 100k distractor pool. Every moment is the uncentered `S = (1/n) Σ ΔΔᵀ`, fit on v1 train folds with `fit_excluded` papers removed. Inner choice of `α` and `γ` is a 3-way split of that train side, grouped by paper DOI. The `cos>0.99` and `cos>0.97` slices are the raw-Harrier pairs, so raw and prompted are scored on the same rows.

Pilot groups with both a surface and a context consensus rewrite: **2498**. Raw pairs with cosine > 0.99: **2970** (1596 consensus / 1374 conflict). Raw pairs with cosine > 0.97: **6625**.

## Verdict

A slice is **recoverable** when the best linear method's out-of-fold ROC-AUC is at least 0.65 and at least 0.05 above that encoder's 1024-d cosine. It is **flat** when the best AUC stays under 0.58. Anything between is **partial**. Quantized AUC is the 1-bit ITQ score of the winning semantic map when that map was one of the two quantized projections; otherwise the cell is blank.

| encoder | slice | cosine AUC | best linear | best AUC | gain | 1-bit AUC | call |
|---|---|---:|---|---:|---:|---:|---|
| raw | Number | 0.453 | `energy/Number/r4` | 0.705 | 0.253 | - | recoverable |
| raw | Direction | 0.501 | `energy/Direction/r4` | 0.923 | 0.421 | - | recoverable |
| raw | Significance | 0.525 | `geneig/Significance` | 0.925 | 0.400 | - | recoverable |
| raw | Scope | 0.567 | `energy/Scope/r4` | 0.660 | 0.093 | - | recoverable |
| raw | Causal wording | 0.541 | `geneig/Causal wording` | 0.876 | 0.336 | - | recoverable |
| raw | Certainty | 0.479 | `energy/Certainty/r2` | 0.878 | 0.399 | - | recoverable |
| raw | Attribution | 0.633 | `cpca/pooled/d8` | 0.994 | 0.361 | - | recoverable |
| raw | context_vs_min | 0.016 | `product/linf/r1` | 0.613 | 0.596 | 0.623 | partial |
| raw | matched_min | 0.592 | `product/linf/r8` | 0.905 | 0.313 | - | recoverable |
| raw | matched_ctx | 0.503 | `product/linf/r1` | 0.684 | 0.181 | 0.623 | recoverable |
| raw | cos>0.99 | 0.394 | `product/linf/r8` | 0.885 | 0.491 | - | recoverable |
| raw | cos>0.97 | 0.500 | `product/linf/r8` | 0.893 | 0.393 | - | recoverable |
| prompted | Number | 0.631 | `energy/Number/r32` | 0.908 | 0.277 | - | recoverable |
| prompted | Direction | 0.766 | `energy/Direction/r16` | 0.973 | 0.206 | - | recoverable |
| prompted | Significance | 0.786 | `energy/Significance/r16` | 0.966 | 0.181 | - | recoverable |
| prompted | Scope | 0.579 | `energy/Scope/r16` | 0.698 | 0.118 | - | recoverable |
| prompted | Causal wording | 0.575 | `geneig/Causal wording` | 0.935 | 0.360 | - | recoverable |
| prompted | Certainty | 0.482 | `geneig/Certainty` | 0.940 | 0.458 | - | recoverable |
| prompted | Attribution | 0.642 | `energy/Attribution/r2` | 0.999 | 0.357 | - | recoverable |
| prompted | context_vs_min | 0.140 | `product/linf/r4` | 0.754 | 0.614 | 0.724 | recoverable |
| prompted | matched_min | 0.814 | `product/linf/r8` | 0.940 | 0.126 | 0.734 | recoverable |
| prompted | matched_ctx | 0.597 | `product/linf/r4` | 0.807 | 0.209 | 0.724 | recoverable |
| prompted | cos>0.99 | 0.752 | `product/linf/r8` | 0.935 | 0.183 | 0.734 | recoverable |
| prompted | cos>0.97 | 0.777 | `product/linf/r8` | 0.937 | 0.161 | 0.734 | recoverable |

## Experiment A — coordinates and preferred directions

Out-of-fold AUC of the train-selected native coordinates and of the generalized-eigen direction, versus 1024-d cosine, on each conflict type.

| encoder | conflict | cosine | native k=16 | geneig | energy r=4 | SVD energy in 4 |
|---|---|---:|---:|---:|---:|---:|
| raw | Number | 0.453 | 0.503 | 0.618 | 0.705 | 0.409 |
| raw | Direction | 0.501 | 0.602 | 0.907 | 0.923 | 0.655 |
| raw | Significance | 0.525 | 0.645 | 0.925 | 0.838 | 0.671 |
| raw | Scope | 0.567 | 0.578 | 0.590 | 0.660 | 0.542 |
| raw | Causal wording | 0.541 | 0.593 | 0.876 | 0.826 | 0.625 |
| raw | Certainty | 0.479 | 0.572 | 0.873 | 0.835 | 0.605 |
| raw | Attribution | 0.633 | 0.788 | 0.991 | 0.989 | 0.820 |
| prompted | Number | 0.631 | 0.721 | 0.774 | 0.878 | 0.729 |
| prompted | Direction | 0.766 | 0.919 | 0.945 | 0.972 | 0.962 |
| prompted | Significance | 0.786 | 0.930 | 0.957 | 0.963 | 0.942 |
| prompted | Scope | 0.579 | 0.600 | 0.615 | 0.671 | 0.616 |
| prompted | Causal wording | 0.575 | 0.670 | 0.935 | 0.925 | 0.739 |
| prompted | Certainty | 0.482 | 0.642 | 0.940 | 0.924 | 0.701 |
| prompted | Attribution | 0.642 | 0.913 | 0.995 | 0.999 | 0.958 |

Within-type SVD explained energy (train folds, mean):

| encoder | conflict | rank 1 | rank 4 | rank 16 | participation | mean abs cos |
|---|---|---:|---:|---:|---:|---:|
| raw | Number | 0.108 | 0.157 | 0.270 | 62.9 | 0.062 |
| raw | Direction | 0.097 | 0.188 | 0.316 | 62.2 | 0.121 |
| raw | Significance | 0.098 | 0.191 | 0.309 | 58.6 | 0.144 |
| raw | Scope | 0.095 | 0.140 | 0.253 | 77.3 | 0.061 |
| raw | Causal wording | 0.090 | 0.158 | 0.276 | 77.0 | 0.082 |
| raw | Certainty | 0.112 | 0.170 | 0.288 | 58.4 | 0.113 |
| raw | Attribution | 0.198 | 0.265 | 0.375 | 23.1 | 0.221 |
| prompted | Number | 0.044 | 0.125 | 0.283 | 114.9 | 0.063 |
| prompted | Direction | 0.284 | 0.453 | 0.576 | 10.5 | 0.262 |
| prompted | Significance | 0.330 | 0.462 | 0.577 | 8.5 | 0.286 |
| prompted | Scope | 0.053 | 0.122 | 0.245 | 123.5 | 0.057 |
| prompted | Causal wording | 0.060 | 0.158 | 0.286 | 88.7 | 0.102 |
| prompted | Certainty | 0.074 | 0.146 | 0.265 | 90.0 | 0.123 |
| prompted | Attribution | 0.258 | 0.327 | 0.428 | 14.2 | 0.316 |

## Experiment B — `ctx − min` erasure

`erase_*` removes the leading `ctx − min` singular vectors. `concept_*` removes iterated balanced LDA directions fit on train embeddings only.

| encoder | method | context vs min | matched min | matched ctx | Number | Certainty |
|---|---|---:|---:|---:|---:|---:|
| raw | `cosine/1024` | 0.016 | 0.592 | 0.503 | 0.453 | 0.479 |
| raw | `erase_l2/k4` | 0.013 | 0.590 | 0.501 | 0.456 | 0.473 |
| raw | `erase_cos/k4` | 0.014 | 0.590 | 0.500 | 0.456 | 0.473 |
| raw | `erase_l2/k16` | 0.013 | 0.592 | 0.500 | 0.459 | 0.472 |
| raw | `erase_cos/k16` | 0.013 | 0.593 | 0.500 | 0.459 | 0.472 |
| raw | `concept_l2/m2` | 0.017 | 0.591 | 0.501 | 0.453 | 0.478 |
| raw | `concept_cos/m2` | 0.018 | 0.590 | 0.501 | 0.454 | 0.478 |
| prompted | `cosine/1024` | 0.140 | 0.814 | 0.597 | 0.631 | 0.482 |
| prompted | `erase_l2/k4` | 0.086 | 0.810 | 0.581 | 0.641 | 0.480 |
| prompted | `erase_cos/k4` | 0.086 | 0.810 | 0.582 | 0.642 | 0.480 |
| prompted | `erase_l2/k16` | 0.055 | 0.800 | 0.562 | 0.651 | 0.474 |
| prompted | `erase_cos/k16` | 0.055 | 0.799 | 0.563 | 0.652 | 0.473 |
| prompted | `concept_l2/m2` | 0.151 | 0.814 | 0.602 | 0.636 | 0.481 |
| prompted | `concept_cos/m2` | 0.150 | 0.814 | 0.602 | 0.636 | 0.481 |

Smallest principal angle (degrees) between the top-4 style subspace and each conflict type's top-4 SVD subspace:

- raw: Number 14.8; Direction 11.6; Significance 15.6; Scope 9.1; Causal wording 12.1; Certainty 9.6; Attribution 16.7
- prompted: Number 20.9; Direction 22.1; Significance 21.2; Scope 13.0; Causal wording 16.9; Certainty 12.1; Attribution 18.6

Style-subspace explained energy:
- raw top 1: 0.099 (participation 76.8)
- raw top 4: 0.146 (participation 76.8)
- raw top 16: 0.241 (participation 76.8)
- prompted top 1: 0.060 (participation 146.9)
- prompted top 4: 0.100 (participation 146.9)
- prompted top 16: 0.198 (participation 146.9)

## Experiment C — semantic projections

Matched-dimension AUC on all pairs. cPCA `α` and Fisher `γ` are the inner-CV choices; the grid file has every `(d, α)` and `(d, γ)`.

| encoder | method | d=32 AUC | d=256 AUC | context vs min |
|---|---|---:|---:|---:|
| raw | pca | 0.540 | 0.542 | 0.049 |
| raw | cpca pooled | 0.717 | 0.607 | 0.415 |
| raw | cpca balanced | 0.726 | 0.610 | 0.443 |
| raw | fisher balanced | 0.691 | 0.568 | 0.280 |
| raw | fisher + style | 0.685 | 0.562 | 0.275 |
| raw | product L∞ r=4 | 0.766 | 0.766 | 0.519 |
| raw | product L2 r=4 | 0.702 | 0.702 | 0.321 |
| prompted | pca | 0.679 | 0.662 | 0.340 |
| prompted | cpca pooled | 0.807 | 0.782 | 0.604 |
| prompted | cpca balanced | 0.816 | 0.787 | 0.615 |
| prompted | fisher balanced | 0.824 | 0.673 | 0.600 |
| prompted | fisher + style | 0.821 | 0.673 | 0.598 |
| prompted | product L∞ r=4 | 0.866 | 0.866 | 0.754 |
| prompted | product L2 r=4 | 0.825 | 0.825 | 0.634 |

Quantized winners (mean over folds):

| encoder | method | mode | AUC | conflict AUC | separability | balance hi |
|---|---|---|---:|---:|---:|---:|
| raw | `product/linf/r2` | 1bit | 0.626 | 0.627 | 0.238 | 0.943 |
| raw | `product/linf/r2` | 2bit_uniform | 0.668 | 0.670 | 0.348 | 0.947 |
| raw | `product/linf/r2` | 4bit_uniform | 0.769 | 0.771 | 0.616 | 0.490 |
| raw | `product/linf/r2` | 2bit_quantile | 0.698 | 0.700 | 0.450 | 0.250 |
| raw | `product/linf/r2` | 4bit_quantile | 0.736 | 0.738 | 0.593 | 0.063 |
| raw | `product/linf/r1` | 1bit | 0.623 | 0.623 | 0.232 | 0.898 |
| raw | `product/linf/r1` | 2bit_uniform | 0.656 | 0.658 | 0.296 | 0.947 |
| raw | `product/linf/r1` | 4bit_uniform | 0.768 | 0.769 | 0.571 | 0.490 |
| raw | `product/linf/r1` | 2bit_quantile | 0.688 | 0.690 | 0.382 | 0.250 |
| raw | `product/linf/r1` | 4bit_quantile | 0.737 | 0.739 | 0.570 | 0.063 |
| prompted | `product/linf/r4` | 1bit | 0.724 | 0.725 | 0.448 | 0.999 |
| prompted | `product/linf/r4` | 2bit_uniform | 0.758 | 0.763 | 0.549 | 0.873 |
| prompted | `product/linf/r4` | 4bit_uniform | 0.842 | 0.846 | 0.754 | 0.445 |
| prompted | `product/linf/r4` | 2bit_quantile | 0.789 | 0.792 | 0.642 | 0.250 |
| prompted | `product/linf/r4` | 4bit_quantile | 0.819 | 0.821 | 0.727 | 0.063 |
| prompted | `product/linf/r8` | 1bit | 0.734 | 0.734 | 0.478 | 1.000 |
| prompted | `product/linf/r8` | 2bit_uniform | 0.764 | 0.769 | 0.579 | 0.915 |
| prompted | `product/linf/r8` | 4bit_uniform | 0.835 | 0.838 | 0.744 | 0.445 |
| prompted | `product/linf/r8` | 2bit_quantile | 0.778 | 0.782 | 0.636 | 0.250 |
| prompted | `product/linf/r8` | 4bit_quantile | 0.803 | 0.806 | 0.702 | 0.063 |

## Exact collisions

Trivial pairs are 6, 8 and 9. `X/6` counts numeric/entity pairs (1–5, 7) whose distance exceeds every trivial pair. The margin is `min(non-trivial) − distance(pair 6)`; positive means Pair 6 is still the closer pair.

| encoder | method | X/6 | pair-6 margin | pair 1 | pair 4 | pair 5 | pair 6 |
|---|---|---:|---:|---:|---:|---:|---:|
| raw | `geneig/Number` | 0/6 | 0.000 | 0.002 | 0.005 | 0.001 | 0.000 |
| raw | `energy/Number/r4` | 3/6 | 0.004 | 0.012 | 0.028 | 0.012 | 0.002 |
| raw | `geneig/Direction` | 0/6 | -0.000 | 0.001 | 0.001 | 0.000 | 0.000 |
| raw | `energy/Direction/r4` | 0/6 | 0.000 | 0.004 | 0.002 | 0.001 | 0.001 |
| raw | `geneig/Significance` | 0/6 | 0.000 | 0.001 | 0.001 | 0.001 | 0.000 |
| raw | `energy/Significance/r4` | 0/6 | -0.000 | 0.002 | 0.002 | 0.001 | 0.002 |
| raw | `geneig/Scope` | 0/6 | -0.001 | 0.001 | 0.002 | 0.001 | 0.001 |
| raw | `energy/Scope/r4` | 0/6 | -0.000 | 0.002 | 0.005 | 0.001 | 0.002 |
| raw | `geneig/Causal wording` | 0/6 | -0.001 | 0.001 | 0.000 | 0.001 | 0.001 |
| raw | `energy/Causal wording/r4` | 0/6 | -0.001 | 0.004 | 0.004 | 0.002 | 0.002 |
| raw | `geneig/Certainty` | 1/6 | -0.000 | 0.004 | 0.000 | 0.001 | 0.001 |
| raw | `energy/Certainty/r4` | 0/6 | 0.001 | 0.005 | 0.002 | 0.002 | 0.001 |
| raw | `geneig/Attribution` | 0/6 | -0.001 | 0.001 | 0.001 | 0.000 | 0.001 |
| raw | `energy/Attribution/r4` | 0/6 | -0.002 | 0.002 | 0.002 | 0.001 | 0.004 |
| raw | `pca/d32` | 0/6 | -0.006 | 0.015 | 0.011 | 0.007 | 0.012 |
| raw | `pca/d256` | 0/6 | -0.001 | 0.038 | 0.046 | 0.021 | 0.021 |
| raw | `cpca/pooled/d32` | 0/6 | 0.001 | 0.005 | 0.004 | 0.003 | 0.002 |
| raw | `cpca/pooled/d256` | 0/6 | 0.004 | 0.024 | 0.015 | 0.013 | 0.009 |
| raw | `cpca/balanced/d32` | 0/6 | 0.001 | 0.005 | 0.004 | 0.003 | 0.002 |
| raw | `cpca/balanced/d256` | 0/6 | 0.004 | 0.024 | 0.015 | 0.013 | 0.009 |
| raw | `fisher/pooled/cons/d32` | 1/6 | 0.362 | 1.210 | 2.102 | 1.162 | 0.475 |
| raw | `fisher/pooled/cons/d256` | 0/6 | 0.696 | 3.841 | 3.279 | 2.262 | 1.282 |
| raw | `fisher/pooled/cons_style/d32` | 1/6 | 0.282 | 1.060 | 1.774 | 0.922 | 0.427 |
| raw | `fisher/pooled/cons_style/d256` | 0/6 | 0.599 | 3.340 | 2.807 | 1.951 | 1.204 |
| raw | `fisher/balanced/cons/d32` | 1/6 | 0.327 | 1.257 | 2.105 | 1.134 | 0.498 |
| raw | `fisher/balanced/cons/d256` | 0/6 | 0.716 | 3.844 | 3.278 | 2.248 | 1.272 |
| raw | `fisher/balanced/cons_style/d32` | 1/6 | 0.243 | 1.064 | 1.758 | 0.934 | 0.454 |
| raw | `fisher/balanced/cons_style/d256` | 0/6 | 0.618 | 3.334 | 2.811 | 1.949 | 1.193 |
| raw | `product/l2/r1` | 0/6 | -0.008 | 0.181 | 0.289 | 0.102 | 0.075 |
| raw | `product/linf/r1` | 0/6 | 0.003 | 0.130 | 0.257 | 0.071 | 0.055 |
| raw | `product/lse/r1` | 0/6 | -0.006 | 2.002 | 2.016 | 1.977 | 1.969 |
| raw | `product/l2/r2` | 1/6 | 0.136 | 0.261 | 0.554 | 0.240 | 0.079 |
| raw | `product/linf/r2` | 1/6 | 0.082 | 0.198 | 0.538 | 0.226 | 0.048 |
| raw | `product/lse/r2` | 0/6 | 0.033 | 2.027 | 2.077 | 2.005 | 1.973 |
| raw | `product/l2/r4` | 1/6 | 0.105 | 0.301 | 0.623 | 0.271 | 0.093 |
| raw | `product/linf/r4` | 4/6 | 0.061 | 0.256 | 0.604 | 0.259 | 0.056 |
| raw | `product/lse/r4` | 1/6 | 0.033 | 2.034 | 2.098 | 2.012 | 1.978 |
| raw | `product/l2/r8` | 1/6 | 0.093 | 0.272 | 0.462 | 0.223 | 0.092 |
| raw | `product/linf/r8` | 4/6 | 0.058 | 0.218 | 0.433 | 0.200 | 0.050 |
| raw | `product/lse/r8` | 0/6 | 0.031 | 2.033 | 2.071 | 2.010 | 1.979 |
| raw | `cosine/1024` | 0/6 | 0.000 | 0.002 | 0.002 | 0.001 | 0.000 |
| prompted | `geneig/Number` | 6/6 | 0.004 | 0.007 | 0.006 | 0.011 | 0.000 |
| prompted | `energy/Number/r4` | 6/6 | 0.016 | 0.027 | 0.038 | 0.119 | 0.002 |
| prompted | `geneig/Direction` | 0/6 | 0.001 | 0.001 | 0.001 | 0.005 | 0.001 |
| prompted | `energy/Direction/r4` | 4/6 | 0.001 | 0.014 | 0.003 | 0.013 | 0.002 |
| prompted | `geneig/Significance` | 3/6 | 0.000 | 0.012 | 0.000 | 0.008 | 0.000 |
| prompted | `energy/Significance/r4` | 4/6 | -0.000 | 0.013 | 0.002 | 0.028 | 0.003 |
| prompted | `geneig/Scope` | 2/6 | 0.001 | 0.003 | 0.001 | 0.002 | 0.000 |
| prompted | `energy/Scope/r4` | 4/6 | 0.002 | 0.012 | 0.005 | 0.016 | 0.002 |
| prompted | `geneig/Causal wording` | 3/6 | 0.000 | 0.003 | 0.001 | 0.001 | 0.000 |
| prompted | `energy/Causal wording/r4` | 6/6 | 0.004 | 0.007 | 0.005 | 0.014 | 0.001 |
| prompted | `geneig/Certainty` | 5/6 | -0.000 | 0.003 | 0.001 | 0.002 | 0.001 |
| prompted | `energy/Certainty/r4` | 5/6 | 0.001 | 0.008 | 0.003 | 0.018 | 0.002 |
| prompted | `geneig/Attribution` | 4/6 | -0.001 | 0.002 | 0.000 | 0.004 | 0.002 |
| prompted | `energy/Attribution/r4` | 4/6 | 0.001 | 0.008 | 0.003 | 0.010 | 0.002 |
| prompted | `pca/d32` | 4/6 | 0.009 | 0.030 | 0.020 | 0.048 | 0.011 |
| prompted | `pca/d256` | 6/6 | 0.046 | 0.133 | 0.065 | 0.254 | 0.019 |
| prompted | `cpca/pooled/d32` | 6/6 | 0.037 | 0.074 | 0.042 | 0.168 | 0.005 |
| prompted | `cpca/pooled/d256` | 6/6 | 0.035 | 0.109 | 0.045 | 0.205 | 0.010 |
| prompted | `cpca/balanced/d32` | 6/6 | 0.040 | 0.077 | 0.045 | 0.178 | 0.005 |
| prompted | `cpca/balanced/d256` | 6/6 | 0.038 | 0.113 | 0.047 | 0.214 | 0.010 |
| prompted | `fisher/pooled/cons/d32` | 6/6 | 2.449 | 4.755 | 2.784 | 11.179 | 0.335 |
| prompted | `fisher/pooled/cons/d256` | 6/6 | 2.330 | 10.607 | 3.226 | 18.563 | 0.896 |
| prompted | `fisher/pooled/cons_style/d32` | 6/6 | 1.961 | 3.842 | 2.386 | 8.228 | 0.310 |
| prompted | `fisher/pooled/cons_style/d256` | 6/6 | 2.009 | 9.194 | 2.794 | 15.578 | 0.784 |
| prompted | `fisher/balanced/cons/d32` | 6/6 | 2.469 | 4.728 | 2.806 | 11.386 | 0.336 |
| prompted | `fisher/balanced/cons/d256` | 6/6 | 2.328 | 10.588 | 3.220 | 18.533 | 0.892 |
| prompted | `fisher/balanced/cons_style/d32` | 6/6 | 2.038 | 4.098 | 2.392 | 8.624 | 0.314 |
| prompted | `fisher/balanced/cons_style/d256` | 6/6 | 2.009 | 9.180 | 2.788 | 15.585 | 0.778 |
| prompted | `product/l2/r1` | 5/6 | 0.248 | 0.565 | 0.347 | 0.689 | 0.098 |
| prompted | `product/linf/r1` | 6/6 | 0.254 | 0.398 | 0.336 | 0.574 | 0.081 |
| prompted | `product/lse/r1` | 5/6 | 0.052 | 2.128 | 2.024 | 2.155 | 1.972 |
| prompted | `product/l2/r2` | 6/6 | 0.481 | 0.595 | 0.581 | 1.538 | 0.100 |
| prompted | `product/linf/r2` | 6/6 | 0.308 | 0.376 | 0.559 | 1.318 | 0.068 |
| prompted | `product/lse/r2` | 6/6 | 0.114 | 2.149 | 2.093 | 2.529 | 1.980 |
| prompted | `product/l2/r4` | 6/6 | 0.512 | 0.807 | 0.871 | 2.805 | 0.116 |
| prompted | `product/linf/r4` | 6/6 | 0.346 | 0.625 | 0.848 | 2.660 | 0.060 |
| prompted | `product/lse/r4` | 6/6 | 0.171 | 2.220 | 2.175 | 3.131 | 1.989 |
| prompted | `product/l2/r8` | 6/6 | 0.619 | 1.181 | 0.785 | 2.945 | 0.119 |
| prompted | `product/linf/r8` | 6/6 | 0.452 | 1.030 | 0.729 | 2.713 | 0.065 |
| prompted | `product/lse/r8` | 6/6 | 0.178 | 2.337 | 2.168 | 3.199 | 1.990 |
| prompted | `cosine/1024` | 6/6 | 0.002 | 0.021 | 0.002 | 0.058 | 0.000 |

Quantized collision distances use the same X/6 rule (larger = more separated).

| encoder | method | mode | X/6 | pair-6 margin |
|---|---|---|---:|---:|
| raw | `product/linf/r2` | 1bit | 3/6 | -0.200 |
| raw | `product/linf/r2` | 2bit_uniform | 3/6 | -0.200 |
| raw | `product/linf/r2` | 4bit_uniform | 0/6 | -0.200 |
| raw | `product/linf/r2` | 2bit_quantile | 1/6 | 0.600 |
| raw | `product/linf/r2` | 4bit_quantile | 1/6 | 0.366 |
| raw | `product/linf/r1` | 1bit | 0/6 | -0.200 |
| raw | `product/linf/r1` | 2bit_uniform | 1/6 | 0.000 |
| raw | `product/linf/r1` | 4bit_uniform | 0/6 | -0.400 |
| raw | `product/linf/r1` | 2bit_quantile | 1/6 | 0.000 |
| raw | `product/linf/r1` | 4bit_quantile | 1/6 | -0.800 |
| prompted | `product/linf/r4` | 1bit | 6/6 | 0.400 |
| prompted | `product/linf/r4` | 2bit_uniform | 5/6 | 0.483 |
| prompted | `product/linf/r4` | 4bit_uniform | 6/6 | 0.512 |
| prompted | `product/linf/r4` | 2bit_quantile | 5/6 | 0.083 |
| prompted | `product/linf/r4` | 4bit_quantile | 6/6 | 2.862 |
| prompted | `product/linf/r8` | 1bit | 4/6 | -0.400 |
| prompted | `product/linf/r8` | 2bit_uniform | 6/6 | 0.429 |
| prompted | `product/linf/r8` | 4bit_uniform | 6/6 | 0.905 |
| prompted | `product/linf/r8` | 2bit_quantile | 6/6 | 0.919 |
| prompted | `product/linf/r8` | 4bit_quantile | 6/6 | 5.426 |

## Quantization masking

Continuous `|uᵀΔ|` is the out-of-fold generalized-eigen direction of that pair's conflict type (for an exact collision, the largest of the seven type directions). Hamming and margins use the production 256-bit PCA-ITQ on raw Harrier only (`bit = ((x − c) @ W) > 0` in float32). Prompted vectors are not passed through that fit.

| set | encoder | n | median abs proj | median Hamming | median of median margins |
|---|---|---:|---:|---:|---:|
| highcos_conflict | raw | 50 | 0.031 | 10.0 | 0.0277 |
| exact_collision | raw | 9 | 0.004 | 0.0 | 0.0286 |
| highcos_conflict | prompted | 50 | 0.060 | - | - |

## Train versus out-of-fold

Gaps below are train AUC minus out-of-fold AUC on the slice `all`. Large positive gaps are in-sample shrinkage, not a test result.

| encoder | method | train AUC | OOF AUC | gap |
|---|---|---:|---:|---:|
| prompted | `cpca/balanced/d256` | 0.854 | 0.787 | 0.067 |
| prompted | `cpca/pooled/d256` | 0.845 | 0.782 | 0.063 |
| prompted | `cpca/balanced/d128` | 0.857 | 0.804 | 0.054 |
| prompted | `fisher/balanced/cons/d128` | 0.785 | 0.734 | 0.051 |
| prompted | `cpca/pooled/d128` | 0.847 | 0.798 | 0.050 |
| prompted | `fisher/pooled/cons/d128` | 0.784 | 0.735 | 0.049 |
| prompted | `fisher/balanced/cons_style/d128` | 0.780 | 0.733 | 0.047 |
| prompted | `fisher/balanced/cons/d256` | 0.720 | 0.673 | 0.047 |
| prompted | `fisher/pooled/cons/d256` | 0.720 | 0.674 | 0.046 |
| prompted | `fisher/pooled/cons_style/d128` | 0.779 | 0.734 | 0.045 |
| prompted | `fisher/balanced/cons_style/d256` | 0.718 | 0.673 | 0.045 |
| prompted | `fisher/balanced/cons/d64` | 0.833 | 0.788 | 0.044 |
| prompted | `fisher/pooled/cons_style/d256` | 0.717 | 0.674 | 0.043 |
| prompted | `cpca/balanced/d64` | 0.854 | 0.811 | 0.043 |
| prompted | `fisher/pooled/cons/d64` | 0.831 | 0.789 | 0.042 |
| prompted | `fisher/balanced/cons_style/d64` | 0.826 | 0.786 | 0.041 |
| prompted | `cpca/pooled/d64` | 0.844 | 0.804 | 0.040 |
| prompted | `fisher/pooled/cons_style/d64` | 0.824 | 0.786 | 0.039 |
| prompted | `fisher/balanced/cons/d32` | 0.858 | 0.824 | 0.034 |
| prompted | `fisher/pooled/cons/d32` | 0.853 | 0.821 | 0.032 |
| prompted | `fisher/balanced/cons_style/d32` | 0.853 | 0.821 | 0.032 |
| prompted | `fisher/pooled/cons_style/d32` | 0.848 | 0.818 | 0.030 |
| prompted | `cpca/balanced/d32` | 0.846 | 0.816 | 0.030 |
| prompted | `cpca/pooled/d32` | 0.835 | 0.807 | 0.028 |
| prompted | `product/l2/r8` | 0.829 | 0.801 | 0.027 |

Caches: raw `/home/ubuntu/data/factual_geometry/harrier_cache/microsoft__harrier-oss-v1-0.6b__e3b0c44298fc.npz`, prompted `/home/ubuntu/data/factual_geometry/harrier_cache/microsoft__harrier-oss-v1-0.6b__ba57b1f68ed4.npz`. Collision raw vectors are the stored `embeddings.npy` rows; prompted collision vectors are the Stage-1 cache.

