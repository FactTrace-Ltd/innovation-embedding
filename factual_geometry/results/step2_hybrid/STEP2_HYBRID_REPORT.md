# Step-2 hybrid benchmark (Stage 1): generated tables

- Pilot: 5748 groups, 16795 (source, candidate) pairs, 4063 papers.
- Splits: `025a170cf45cc725` (5-fold CV grouped by paper DOI). 21 pairs from the collision-gate papers are scored but never fitted on.
- Every combiner number is out-of-fold. Cells show the mean ± standard deviation over the 5 folds.
- Separability is the share of source claims whose furthest paraphrase still scores above the nearest contradiction. ROC-AUC compares all paraphrase scores with all contradiction scores in the slice.

## Methods

| method | family | what it computes | fitted on training folds |
| --- | --- | --- | --- |
| `harrier_raw` | single | Harrier raw cosine | nothing |
| `harrier_prompted` | single | Harrier prompted cosine | nothing |
| `fof` | single | FOF-80M cosine | nothing |
| `numeric_sym` | single | numeric features only (symmetric) | nothing |
| `numeric_asym` | single | numeric features only (asymmetric) | nothing |
| `avg_prompted_fof` | zero_param | mean of prompted and FOF cosine | nothing |
| `rankavg_prompted_fof` | zero_param | mean of prompted and FOF ranks | rank normalization on train folds (no labels) |
| `gate_asym_0.25` | zero_param | prompted rank − 0.25·numeric flag (asym) | rank normalization on train folds (no labels) |
| `gate_asym_0.5` | zero_param | prompted rank − 0.5·numeric flag (asym) | rank normalization on train folds (no labels) |
| `gate_asym_1` | zero_param | prompted rank − 1·numeric flag (asym) | rank normalization on train folds (no labels) |
| `gate_sym_0.5` | zero_param | prompted rank − 0.5·numeric flag (sym) | rank normalization on train folds (no labels) |
| `gate_asym_id_1` | zero_param | prompted rank − 1·(numeric flag (asym) or identifier mismatch) | rank normalization on train folds (no labels) |
| `gate_asym_cv` | zero_param | prompted rank − λ·numeric flag (asym), λ picked on train folds | rank normalization + 1 parameter (λ from the fixed grid) |
| `prompted_fof_if_numbers` | zero_param | prompted rank; mean with FOF rank when both claims have numbers | rank normalization on train folds (no labels) |
| `lr_prompted_fof` | oof_lr | LR[prompted, fof] | scaler + 2 weights + bias; C by inner grouped CV |
| `lr_prompted_numeric` | oof_lr | LR[prompted, num_flag_asym, num_max_rel_diff] | scaler + 3 weights + bias; C by inner grouped CV |
| `lr_prompted_fof_numeric` | oof_lr | LR[prompted, fof, num_flag_asym, num_max_rel_diff] | scaler + 4 weights + bias; C by inner grouped CV |

## Separability (%): paraphrase styles

| method | all | surface | context |
| --- | ---: | ---: | ---: |
| `harrier_raw` | 30.3 ± 1.1 | 71.0 ± 1.1 | 16.7 ± 0.4 |
| `harrier_prompted` | 43.6 ± 1.0 | 86.7 ± 0.9 | 29.1 ± 1.8 |
| `fof` | 37.4 ± 1.9 | 72.9 ± 1.3 | 25.7 ± 2.6 |
| `numeric_sym` | 22.8 ± 0.8 | 35.4 ± 1.1 | 19.3 ± 0.9 |
| `numeric_asym` | 20.1 ± 0.7 | 20.3 ± 1.0 | 20.2 ± 0.8 |
| `avg_prompted_fof` | 42.9 ± 1.6 | 88.0 ± 1.2 | 27.8 ± 2.7 |
| `rankavg_prompted_fof` | 40.3 ± 1.0 | 85.6 ± 1.5 | 25.1 ± 1.6 |
| `gate_asym_0.25` | 47.8 ± 0.6 | 88.5 ± 1.3 | 34.0 ± 1.5 |
| `gate_asym_0.5` | 52.1 ± 0.7 | 88.7 ± 1.2 | 39.8 ± 1.4 |
| `gate_asym_1` | 53.9 ± 0.6 | 88.7 ± 1.2 | 42.2 ± 1.1 |
| `gate_sym_0.5` | 44.1 ± 0.7 | 88.7 ± 1.1 | 29.1 ± 1.9 |
| `gate_asym_id_1` | 53.9 ± 0.6 | 88.8 ± 1.3 | 42.1 ± 1.0 |
| `gate_asym_cv` | 53.9 ± 0.6 | 88.7 ± 1.2 | 42.2 ± 1.1 |
| `prompted_fof_if_numbers` | 44.4 ± 0.8 | 87.6 ± 1.2 | 29.7 ± 1.8 |
| `lr_prompted_fof` | 43.7 ± 1.0 | 86.2 ± 0.6 | 29.4 ± 1.6 |
| `lr_prompted_numeric` | 53.9 ± 0.6 | 88.7 ± 1.2 | 42.2 ± 1.1 |
| `lr_prompted_fof_numeric` | 58.8 ± 0.5 | 85.5 ± 1.2 | 50.2 ± 0.7 |

## Separability (%): conflict types

| method | Number | Direction | Significance | Scope | Causal wording | Certainty | Attribution |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `harrier_raw` | 19.5 ± 2.2 | 22.3 ± 4.2 | 37.2 ± 2.3 | 33.5 ± 2.7 | 34.7 ± 3.2 | 22.7 ± 2.2 | 39.3 ± 4.7 |
| `harrier_prompted` | 41.8 ± 3.2 | 58.6 ± 3.4 | 67.9 ± 4.4 | 35.1 ± 1.0 | 38.2 ± 2.6 | 22.3 ± 2.3 | 42.7 ± 3.5 |
| `fof` | 73.0 ± 4.9 | 17.7 ± 3.7 | 40.3 ± 3.4 | 37.8 ± 2.5 | 32.0 ± 3.4 | 24.9 ± 2.0 | 33.4 ± 1.9 |
| `numeric_sym` | 87.5 ± 2.4 | 2.7 ± 1.7 | 44.3 ± 3.5 | 10.6 ± 1.6 | 4.7 ± 1.0 | 4.3 ± 1.1 | 2.9 ± 1.0 |
| `numeric_asym` | 90.6 ± 1.2 | 0.6 ± 0.6 | 42.1 ± 3.0 | 5.3 ± 1.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| `avg_prompted_fof` | 67.7 ± 5.9 | 36.2 ± 3.8 | 56.4 ± 5.3 | 38.7 ± 1.9 | 37.8 ± 2.1 | 24.2 ± 2.8 | 38.0 ± 3.6 |
| `rankavg_prompted_fof` | 54.6 ± 3.9 | 34.5 ± 4.5 | 55.6 ± 4.3 | 36.3 ± 1.0 | 37.6 ± 2.2 | 22.4 ± 3.9 | 39.7 ± 3.4 |
| `gate_asym_0.25` | 61.2 ± 3.7 | 58.5 ± 3.6 | 75.7 ± 3.5 | 37.0 ± 1.9 | 38.2 ± 2.6 | 22.3 ± 2.3 | 42.6 ± 3.6 |
| `gate_asym_0.5` | 84.7 ± 2.2 | 58.5 ± 3.6 | 81.4 ± 3.3 | 38.3 ± 2.2 | 38.2 ± 2.6 | 22.3 ± 2.3 | 42.6 ± 3.6 |
| `gate_asym_1` | 95.6 ± 1.3 | 58.5 ± 3.6 | 83.1 ± 3.6 | 38.5 ± 2.4 | 38.2 ± 2.6 | 22.3 ± 2.3 | 42.6 ± 3.6 |
| `gate_sym_0.5` | 56.9 ± 4.6 | 47.5 ± 3.9 | 65.4 ± 4.0 | 36.6 ± 1.6 | 37.8 ± 2.2 | 22.3 ± 2.3 | 42.1 ± 3.7 |
| `gate_asym_id_1` | 95.2 ± 1.1 | 58.0 ± 3.4 | 82.6 ± 3.3 | 39.3 ± 2.4 | 38.2 ± 2.6 | 22.3 ± 2.3 | 42.4 ± 3.6 |
| `gate_asym_cv` | 95.6 ± 1.3 | 58.5 ± 3.6 | 83.1 ± 3.6 | 38.5 ± 2.4 | 38.2 ± 2.6 | 22.3 ± 2.3 | 42.6 ± 3.6 |
| `prompted_fof_if_numbers` | 54.6 ± 3.4 | 53.5 ± 2.5 | 64.4 ± 4.2 | 36.3 ± 1.0 | 37.9 ± 2.8 | 23.2 ± 3.1 | 42.0 ± 3.3 |
| `lr_prompted_fof` | 40.0 ± 3.6 | 59.4 ± 4.1 | 69.4 ± 4.6 | 35.0 ± 1.3 | 38.0 ± 2.7 | 22.2 ± 2.2 | 43.4 ± 3.7 |
| `lr_prompted_numeric` | 95.6 ± 1.3 | 58.5 ± 3.6 | 83.1 ± 3.6 | 38.5 ± 2.4 | 38.2 ± 2.6 | 22.3 ± 2.3 | 42.6 ± 3.4 |
| `lr_prompted_fof_numeric` | 94.4 ± 1.7 | 73.4 ± 3.4 | 90.4 ± 0.8 | 39.6 ± 2.2 | 40.4 ± 1.9 | 24.0 ± 2.0 | 52.7 ± 4.2 |

## Separability (%): source length (words)

| method | short (<25) | medium (25-39) | multi_slot (40-80) |
| --- | ---: | ---: | ---: |
| `harrier_raw` | 32.7 ± 1.6 | 23.1 ± 1.1 | 22.7 ± 11.8 |
| `harrier_prompted` | 45.8 ± 1.2 | 37.6 ± 3.7 | 30.0 ± 12.4 |
| `fof` | 37.8 ± 2.8 | 36.3 ± 3.4 | 32.7 ± 10.3 |
| `numeric_sym` | 21.2 ± 0.8 | 27.7 ± 2.6 | 27.1 ± 8.7 |
| `numeric_asym` | 18.3 ± 0.9 | 25.8 ± 2.0 | 24.2 ± 8.2 |
| `avg_prompted_fof` | 44.5 ± 2.2 | 38.3 ± 3.3 | 34.8 ± 17.1 |
| `rankavg_prompted_fof` | 42.3 ± 1.5 | 34.6 ± 3.2 | 31.3 ± 13.0 |
| `gate_asym_0.25` | 49.4 ± 0.9 | 43.3 ± 3.3 | 36.6 ± 12.8 |
| `gate_asym_0.5` | 53.4 ± 1.3 | 49.0 ± 2.9 | 40.8 ± 11.4 |
| `gate_asym_1` | 55.1 ± 1.1 | 50.8 ± 3.4 | 44.4 ± 14.8 |
| `gate_sym_0.5` | 45.7 ± 1.1 | 39.8 ± 3.3 | 32.9 ± 11.7 |
| `gate_asym_id_1` | 55.1 ± 1.2 | 50.6 ± 3.4 | 43.6 ± 13.1 |
| `gate_asym_cv` | 55.1 ± 1.1 | 50.8 ± 3.4 | 44.4 ± 14.8 |
| `prompted_fof_if_numbers` | 46.5 ± 1.1 | 38.3 ± 3.2 | 34.2 ± 12.4 |
| `lr_prompted_fof` | 46.0 ± 1.2 | 37.4 ± 2.9 | 30.0 ± 12.4 |
| `lr_prompted_numeric` | 55.1 ± 1.1 | 50.8 ± 3.4 | 44.2 ± 14.4 |
| `lr_prompted_fof_numeric` | 60.1 ± 1.0 | 55.1 ± 2.8 | 50.5 ± 13.0 |

## ROC-AUC: paraphrase styles

| method | all | surface | context |
| --- | ---: | ---: | ---: |
| `harrier_raw` | 0.529 ± 0.004 | 0.801 ± 0.008 | 0.280 ± 0.003 |
| `harrier_prompted` | 0.636 ± 0.003 | 0.907 ± 0.003 | 0.388 ± 0.006 |
| `fof` | 0.570 ± 0.005 | 0.814 ± 0.006 | 0.354 ± 0.008 |
| `numeric_sym` | 0.576 ± 0.006 | 0.730 ± 0.005 | 0.439 ± 0.005 |
| `numeric_asym` | 0.602 ± 0.004 | 0.603 ± 0.005 | 0.602 ± 0.004 |
| `avg_prompted_fof` | 0.625 ± 0.005 | 0.919 ± 0.006 | 0.363 ± 0.008 |
| `rankavg_prompted_fof` | 0.611 ± 0.003 | 0.897 ± 0.006 | 0.353 ± 0.005 |
| `gate_asym_0.25` | 0.673 ± 0.003 | 0.922 ± 0.005 | 0.445 ± 0.005 |
| `gate_asym_0.5` | 0.696 ± 0.003 | 0.924 ± 0.005 | 0.489 ± 0.003 |
| `gate_asym_1` | 0.708 ± 0.002 | 0.924 ± 0.006 | 0.511 ± 0.003 |
| `gate_sym_0.5` | 0.638 ± 0.004 | 0.924 ± 0.005 | 0.380 ± 0.005 |
| `gate_asym_id_1` | 0.707 ± 0.003 | 0.924 ± 0.006 | 0.510 ± 0.004 |
| `gate_asym_cv` | 0.708 ± 0.002 | 0.924 ± 0.006 | 0.511 ± 0.003 |
| `prompted_fof_if_numbers` | 0.641 ± 0.003 | 0.912 ± 0.005 | 0.395 ± 0.005 |
| `lr_prompted_fof` | 0.635 ± 0.003 | 0.904 ± 0.003 | 0.389 ± 0.006 |
| `lr_prompted_numeric` | 0.708 ± 0.002 | 0.924 ± 0.006 | 0.511 ± 0.003 |
| `lr_prompted_fof_numeric` | 0.722 ± 0.002 | 0.897 ± 0.004 | 0.561 ± 0.004 |

## ROC-AUC: conflict types

| method | Number | Direction | Significance | Scope | Causal wording | Certainty | Attribution |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `harrier_raw` | 0.453 ± 0.016 | 0.501 ± 0.006 | 0.525 ± 0.006 | 0.567 ± 0.011 | 0.541 ± 0.017 | 0.479 ± 0.018 | 0.633 ± 0.011 |
| `harrier_prompted` | 0.631 ± 0.017 | 0.766 ± 0.008 | 0.786 ± 0.016 | 0.579 ± 0.009 | 0.575 ± 0.017 | 0.482 ± 0.017 | 0.642 ± 0.013 |
| `fof` | 0.838 ± 0.012 | 0.450 ± 0.011 | 0.562 ± 0.023 | 0.584 ± 0.010 | 0.507 ± 0.017 | 0.466 ± 0.013 | 0.583 ± 0.013 |
| `numeric_sym` | 0.897 ± 0.007 | 0.485 ± 0.014 | 0.667 ± 0.018 | 0.534 ± 0.013 | 0.513 ± 0.012 | 0.509 ± 0.010 | 0.492 ± 0.006 |
| `numeric_asym` | 0.965 ± 0.004 | 0.501 ± 0.003 | 0.708 ± 0.018 | 0.528 ± 0.008 | 0.500 ± 0.001 | 0.500 ± 0.000 | 0.499 ± 0.001 |
| `avg_prompted_fof` | 0.811 ± 0.012 | 0.625 ± 0.011 | 0.684 ± 0.016 | 0.600 ± 0.015 | 0.558 ± 0.020 | 0.486 ± 0.015 | 0.615 ± 0.014 |
| `rankavg_prompted_fof` | 0.743 ± 0.016 | 0.629 ± 0.004 | 0.694 ± 0.016 | 0.584 ± 0.010 | 0.543 ± 0.018 | 0.466 ± 0.015 | 0.621 ± 0.012 |
| `gate_asym_0.25` | 0.805 ± 0.017 | 0.766 ± 0.007 | 0.848 ± 0.017 | 0.592 ± 0.010 | 0.575 ± 0.017 | 0.482 ± 0.017 | 0.642 ± 0.012 |
| `gate_asym_0.5` | 0.922 ± 0.012 | 0.765 ± 0.007 | 0.879 ± 0.017 | 0.600 ± 0.010 | 0.575 ± 0.017 | 0.482 ± 0.017 | 0.642 ± 0.012 |
| `gate_asym_1` | 0.979 ± 0.004 | 0.765 ± 0.007 | 0.891 ± 0.016 | 0.605 ± 0.012 | 0.575 ± 0.017 | 0.482 ± 0.017 | 0.642 ± 0.012 |
| `gate_sym_0.5` | 0.742 ± 0.017 | 0.683 ± 0.014 | 0.752 ± 0.014 | 0.589 ± 0.015 | 0.572 ± 0.016 | 0.490 ± 0.016 | 0.623 ± 0.013 |
| `gate_asym_id_1` | 0.976 ± 0.006 | 0.761 ± 0.005 | 0.885 ± 0.015 | 0.612 ± 0.013 | 0.574 ± 0.017 | 0.482 ± 0.017 | 0.641 ± 0.012 |
| `gate_asym_cv` | 0.979 ± 0.004 | 0.765 ± 0.007 | 0.891 ± 0.016 | 0.605 ± 0.012 | 0.575 ± 0.017 | 0.482 ± 0.017 | 0.642 ± 0.012 |
| `prompted_fof_if_numbers` | 0.739 ± 0.016 | 0.737 ± 0.004 | 0.762 ± 0.015 | 0.585 ± 0.008 | 0.566 ± 0.017 | 0.477 ± 0.018 | 0.637 ± 0.014 |
| `lr_prompted_fof` | 0.614 ± 0.019 | 0.773 ± 0.010 | 0.789 ± 0.016 | 0.578 ± 0.009 | 0.575 ± 0.016 | 0.482 ± 0.017 | 0.644 ± 0.013 |
| `lr_prompted_numeric` | 0.978 ± 0.006 | 0.765 ± 0.007 | 0.891 ± 0.016 | 0.605 ± 0.012 | 0.575 ± 0.017 | 0.482 ± 0.017 | 0.642 ± 0.012 |
| `lr_prompted_fof_numeric` | 0.970 ± 0.005 | 0.829 ± 0.012 | 0.920 ± 0.010 | 0.598 ± 0.020 | 0.589 ± 0.010 | 0.476 ± 0.018 | 0.686 ± 0.017 |

## ROC-AUC: source length (words)

| method | short (<25) | medium (25-39) | multi_slot (40-80) |
| --- | ---: | ---: | ---: |
| `harrier_raw` | 0.541 ± 0.006 | 0.492 ± 0.004 | 0.476 ± 0.050 |
| `harrier_prompted` | 0.647 ± 0.003 | 0.607 ± 0.016 | 0.563 ± 0.061 |
| `fof` | 0.573 ± 0.006 | 0.563 ± 0.011 | 0.573 ± 0.050 |
| `numeric_sym` | 0.571 ± 0.007 | 0.594 ± 0.014 | 0.577 ± 0.032 |
| `numeric_asym` | 0.594 ± 0.006 | 0.628 ± 0.011 | 0.602 ± 0.035 |
| `avg_prompted_fof` | 0.631 ± 0.006 | 0.612 ± 0.009 | 0.598 ± 0.065 |
| `rankavg_prompted_fof` | 0.618 ± 0.004 | 0.593 ± 0.010 | 0.584 ± 0.051 |
| `gate_asym_0.25` | 0.679 ± 0.004 | 0.658 ± 0.015 | 0.614 ± 0.064 |
| `gate_asym_0.5` | 0.700 ± 0.004 | 0.686 ± 0.014 | 0.638 ± 0.078 |
| `gate_asym_1` | 0.711 ± 0.004 | 0.698 ± 0.014 | 0.654 ± 0.087 |
| `gate_sym_0.5` | 0.643 ± 0.005 | 0.628 ± 0.014 | 0.604 ± 0.061 |
| `gate_asym_id_1` | 0.711 ± 0.005 | 0.696 ± 0.013 | 0.657 ± 0.086 |
| `gate_asym_cv` | 0.711 ± 0.004 | 0.698 ± 0.014 | 0.654 ± 0.087 |
| `prompted_fof_if_numbers` | 0.651 ± 0.004 | 0.615 ± 0.014 | 0.588 ± 0.055 |
| `lr_prompted_fof` | 0.646 ± 0.003 | 0.604 ± 0.017 | 0.559 ± 0.059 |
| `lr_prompted_numeric` | 0.711 ± 0.004 | 0.698 ± 0.014 | 0.654 ± 0.087 |
| `lr_prompted_fof_numeric` | 0.728 ± 0.003 | 0.708 ± 0.016 | 0.655 ± 0.103 |

## Style-matched comparisons (pooled out-of-fold, separability % / ROC-AUC)

Pilot contradictions exist in the same two styles as the paraphrases: `min` edits the source in place, `ctx` edits the context-enriched rewrite. Matched views compare like with like. In the cross views the rewrite style alone decides the outcome.

| method | matched_min (surface vs min conflicts) | matched_ctx (context vs ctx conflicts) | cross (surface vs ctx conflicts) | cross (context vs min conflicts) |
| --- | ---: | ---: | ---: | ---: |
| `harrier_raw` | 59.5% / 0.592 | 50.3% / 0.503 | 99.7% / 0.995 | 0.5% / 0.016 |
| `harrier_prompted` | 81.7% / 0.814 | 65.3% / 0.597 | 99.6% / 0.996 | 13.1% / 0.140 |
| `fof` | 62.1% / 0.619 | 57.4% / 0.559 | 99.6% / 0.994 | 11.2% / 0.104 |
| `numeric_sym` | 22.1% / 0.610 | 20.9% / 0.557 | 68.5% / 0.842 | 19.1% / 0.299 |
| `numeric_asym` | 20.9% / 0.604 | 20.5% / 0.602 | 20.5% / 0.603 | 20.8% / 0.602 |
| `avg_prompted_fof` | 83.4% / 0.835 | 68.4% / 0.576 | 99.7% / 0.997 | 10.0% / 0.104 |
| `rankavg_prompted_fof` | 80.0% / 0.789 | 68.8% / 0.593 | 99.8% / 0.997 | 5.4% / 0.065 |
| `gate_asym_0.25` | 84.2% / 0.844 | 68.9% / 0.652 | 99.6% / 0.996 | 18.7% / 0.199 |
| `gate_asym_0.5` | 84.4% / 0.847 | 68.9% / 0.670 | 99.6% / 0.996 | 27.3% / 0.273 |
| `gate_asym_1` | 84.4% / 0.847 | 68.9% / 0.671 | 99.6% / 0.996 | 30.9% / 0.321 |
| `gate_sym_0.5` | 84.5% / 0.847 | 66.4% / 0.583 | 99.6% / 0.997 | 12.5% / 0.138 |
| `gate_asym_id_1` | 84.5% / 0.848 | 68.9% / 0.669 | 99.7% / 0.996 | 30.8% / 0.321 |
| `gate_asym_cv` | 84.4% / 0.847 | 68.9% / 0.671 | 99.6% / 0.996 | 30.9% / 0.321 |
| `prompted_fof_if_numbers` | 82.8% / 0.821 | 68.1% / 0.608 | 99.7% / 0.996 | 12.5% / 0.139 |
| `lr_prompted_fof` | 81.0% / 0.808 | 64.5% / 0.595 | 99.5% / 0.995 | 13.9% / 0.145 |
| `lr_prompted_numeric` | 84.4% / 0.847 | 68.9% / 0.671 | 99.6% / 0.996 | 30.9% / 0.321 |
| `lr_prompted_fof_numeric` | 83.4% / 0.838 | 68.3% / 0.661 | 95.1% / 0.951 | 44.3% / 0.445 |

Groups per view: matched_min (surface vs min conflicts): 2809, matched_ctx (context vs ctx conflicts): 3675, cross (surface vs ctx conflicts): 2969, cross (context vs min conflicts): 2926.

## Numeric parser: how often each flag fires

On paraphrase rows a flag is a false positive. On contradiction rows it is a detection.

| dataset | slice | label | pairs | numbers in both | sym flag | asym flag | comparator flip | unit mismatch | word swap |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| pilot | surface | paraphrase | 3938 | 45.4% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| pilot | Significance | contradiction | 1235 | 58.1% | 64.9% | 41.9% | 9.6% | 0.1% | 0.0% |
| pilot | context | paraphrase | 4308 | 46.2% | 61.8% | 0.5% | 0.0% | 0.0% | 0.1% |
| pilot | Attribution | contradiction | 1226 | 37.5% | 28.7% | 0.2% | 0.0% | 0.0% | 0.0% |
| pilot | Scope | contradiction | 1266 | 38.3% | 37.8% | 5.6% | 0.0% | 0.0% | 0.3% |
| pilot | Number | contradiction | 1246 | 92.8% | 97.9% | 93.2% | 0.0% | 0.0% | 5.3% |
| pilot | Direction | contradiction | 1082 | 25.6% | 27.1% | 0.8% | 0.4% | 0.0% | 0.0% |
| pilot | Certainty | contradiction | 1236 | 35.8% | 30.8% | 0.2% | 0.0% | 0.0% | 0.1% |
| pilot | Causal wording | contradiction | 1258 | 31.0% | 34.5% | 0.1% | 0.0% | 0.0% | 0.0% |
| pilot | all conflicts (min) | contradiction | 4028 | 45.5% | 21.9% | 20.8% | 1.6% | 0.0% | 0.8% |
| pilot | all conflicts (ctx) | contradiction | 4521 | 46.4% | 68.0% | 20.5% | 1.3% | 0.0% | 0.9% |
| FOF-Bench | arxiv positive | paraphrase | 1000 | 43.6% | 21.7% | 15.3% | 0.1% | 0.0% | 1.3% |
| FOF-Bench | pubmed positive | paraphrase | 1000 | 45.1% | 29.0% | 24.1% | 0.0% | 0.3% | 2.0% |
| FOF-Bench | arxiv negative | contradiction | 1000 | 52.3% | 17.6% | 15.9% | 0.6% | 0.0% | 1.5% |
| FOF-Bench | pubmed negative | contradiction | 1000 | 56.9% | 23.5% | 22.3% | 0.5% | 0.0% | 2.9% |

## Number contradictions the parser misses

Groups whose Number contradictions all pass the asymmetric numeric check, scored by each neural signal alone.

| signal | groups | separability | ROC-AUC |
| --- | ---: | ---: | ---: |
| `harrier_raw` | 65 | 40.0% | 0.613 |
| `harrier_prompted` | 65 | 58.5% | 0.687 |
| `fof` | 65 | 69.2% | 0.751 |

## Logistic-regression combiners: fitted weights per fold (standardized features)

| method | fit | C | train rows | bias | fof | num_flag_asym | num_max_rel_diff | prompted |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `lr_prompted_fof` | fold 0 | 0.01 | 13427 | -0.007 | -0.024 | – | – | 0.466 |
| `lr_prompted_fof` | fold 1 | 0.01 | 13403 | -0.007 | -0.029 | – | – | 0.463 |
| `lr_prompted_fof` | fold 2 | 0.01 | 13415 | -0.006 | -0.012 | – | – | 0.462 |
| `lr_prompted_fof` | fold 3 | 0.01 | 13424 | -0.007 | -0.018 | – | – | 0.462 |
| `lr_prompted_fof` | fold 4 | 0.01 | 13427 | -0.006 | -0.018 | – | – | 0.455 |
| `lr_prompted_numeric` | fold 0 | 0.01 | 13427 | -0.169 | – | -1.008 | -0.122 | 0.434 |
| `lr_prompted_numeric` | fold 1 | 0.01 | 13403 | -0.169 | – | -1.004 | -0.134 | 0.431 |
| `lr_prompted_numeric` | fold 2 | 0.01 | 13415 | -0.176 | – | -0.991 | -0.187 | 0.436 |
| `lr_prompted_numeric` | fold 3 | 0.01 | 13424 | -0.168 | – | -1.030 | -0.088 | 0.433 |
| `lr_prompted_numeric` | fold 4 | 0.01 | 13427 | -0.173 | – | -1.018 | -0.139 | 0.432 |
| `lr_prompted_fof_numeric` | fold 0 | 0.01 | 13427 | -0.177 | -0.315 | -1.089 | -0.124 | 0.620 |
| `lr_prompted_fof_numeric` | fold 1 | 0.01 | 13403 | -0.177 | -0.324 | -1.087 | -0.139 | 0.623 |
| `lr_prompted_fof_numeric` | fold 2 | 0.01 | 13415 | -0.184 | -0.303 | -1.068 | -0.192 | 0.615 |
| `lr_prompted_fof_numeric` | fold 3 | 0.01 | 13424 | -0.175 | -0.311 | -1.110 | -0.088 | 0.616 |
| `lr_prompted_fof_numeric` | fold 4 | 0.01 | 13427 | -0.180 | -0.321 | -1.101 | -0.143 | 0.621 |
| `lr_prompted_fof` | all pilot (OOD gates) | 0.01 | 16774 | -0.007 | -0.023 | – | – | 0.466 |
| `lr_prompted_numeric` | all pilot (OOD gates) | 0.01 | 16774 | -0.180 | – | -1.060 | -0.107 | 0.436 |
| `lr_prompted_fof_numeric` | all pilot (OOD gates) | 0.01 | 16774 | -0.189 | -0.329 | -1.150 | -0.106 | 0.632 |

## Step 1: frozen raw Harrier, exact cosine over 105,748 claims

| query set | queries | R@1 | R@10 | R@100 | R@1000 |
| --- | ---: | ---: | ---: | ---: | ---: |
| paraphrase_all | 8246 | 88.6% | 98.6% | 99.6% | 99.8% |
| paraphrase_surface | 3938 | 99.8% | 100.0% | 100.0% | 100.0% |
| paraphrase_context | 4308 | 78.3% | 97.4% | 99.2% | 99.6% |
| conflict_all | 8549 | 87.8% | 98.5% | 99.6% | 99.9% |
| conflict_Number | 1246 | 86.6% | 98.2% | 99.8% | 100.0% |
| conflict_Direction | 1082 | 89.4% | 99.0% | 99.9% | 100.0% |
| conflict_Significance | 1235 | 89.2% | 98.9% | 99.8% | 100.0% |
| conflict_Scope | 1266 | 85.9% | 97.9% | 99.1% | 99.7% |
| conflict_Causal wording | 1258 | 90.0% | 99.0% | 99.9% | 99.9% |
| conflict_Certainty | 1236 | 88.0% | 98.8% | 99.6% | 99.9% |
| conflict_Attribution | 1226 | 86.0% | 97.6% | 99.5% | 99.9% |

## End to end: Step 1 top-100 then Step 2

| method | all: R@100 × sep | all: R@100 × AUC | all: joint sep | surface: R@100 × sep | surface: R@100 × AUC | surface: joint sep | context: R@100 × sep | context: R@100 × AUC | context: joint sep |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `harrier_raw` | 30.2% | 0.527 | 30.2% | 71.0% | 0.801 | 71.0% | 16.6% | 0.278 | 16.6% |
| `harrier_prompted` | 43.4% | 0.633 | 43.5% | 86.7% | 0.907 | 86.7% | 28.9% | 0.385 | 29.0% |
| `fof` | 37.2% | 0.568 | 37.3% | 72.9% | 0.814 | 72.9% | 25.5% | 0.351 | 25.6% |
| `numeric_sym` | 22.7% | 0.574 | 22.7% | 35.4% | 0.730 | 35.5% | 19.2% | 0.435 | 19.2% |
| `numeric_asym` | 20.0% | 0.600 | 20.1% | 20.2% | 0.603 | 20.4% | 20.1% | 0.597 | 20.2% |
| `avg_prompted_fof` | 42.7% | 0.623 | 42.8% | 88.0% | 0.919 | 88.0% | 27.6% | 0.360 | 27.7% |
| `rankavg_prompted_fof` | 40.2% | 0.609 | 40.3% | 85.6% | 0.897 | 85.6% | 24.9% | 0.350 | 25.0% |
| `gate_asym_0.25` | 47.6% | 0.670 | 47.7% | 88.5% | 0.922 | 88.5% | 33.8% | 0.442 | 33.9% |
| `gate_asym_0.5` | 51.9% | 0.693 | 52.0% | 88.7% | 0.924 | 88.7% | 39.5% | 0.485 | 39.6% |
| `gate_asym_1` | 53.7% | 0.705 | 53.8% | 88.7% | 0.924 | 88.7% | 41.9% | 0.507 | 42.0% |
| `gate_sym_0.5` | 43.9% | 0.636 | 44.0% | 88.7% | 0.924 | 88.7% | 28.9% | 0.377 | 28.9% |
| `gate_asym_id_1` | 53.7% | 0.704 | 53.7% | 88.8% | 0.924 | 88.8% | 41.8% | 0.506 | 41.9% |
| `gate_asym_cv` | 53.7% | 0.705 | 53.8% | 88.7% | 0.924 | 88.7% | 41.9% | 0.507 | 42.0% |
| `prompted_fof_if_numbers` | 44.2% | 0.638 | 44.3% | 87.6% | 0.912 | 87.6% | 29.5% | 0.392 | 29.6% |
| `lr_prompted_fof` | 43.6% | 0.632 | 43.6% | 86.2% | 0.904 | 86.2% | 29.2% | 0.386 | 29.3% |
| `lr_prompted_numeric` | 53.7% | 0.705 | 53.8% | 88.7% | 0.924 | 88.7% | 41.9% | 0.507 | 42.0% |
| `lr_prompted_fof_numeric` | 58.6% | 0.719 | 58.6% | 85.4% | 0.897 | 85.4% | 49.8% | 0.557 | 49.9% |

## End to end: Step 1 top-1000 then Step 2

| method | all: R@1000 × sep | all: R@1000 × AUC | all: joint sep | surface: R@1000 × sep | surface: R@1000 × AUC | surface: joint sep | context: R@1000 × sep | context: R@1000 × AUC | context: joint sep |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `harrier_raw` | 30.2% | 0.528 | 30.3% | 71.0% | 0.801 | 71.0% | 16.6% | 0.279 | 16.6% |
| `harrier_prompted` | 43.5% | 0.635 | 43.6% | 86.7% | 0.907 | 86.7% | 29.0% | 0.387 | 29.1% |
| `fof` | 37.3% | 0.569 | 37.4% | 72.9% | 0.814 | 72.9% | 25.6% | 0.352 | 25.7% |
| `numeric_sym` | 22.7% | 0.575 | 22.8% | 35.4% | 0.730 | 35.4% | 19.3% | 0.437 | 19.3% |
| `numeric_asym` | 20.0% | 0.601 | 20.1% | 20.2% | 0.603 | 20.2% | 20.2% | 0.600 | 20.2% |
| `avg_prompted_fof` | 42.8% | 0.624 | 42.9% | 88.0% | 0.919 | 88.0% | 27.8% | 0.361 | 27.9% |
| `rankavg_prompted_fof` | 40.3% | 0.610 | 40.3% | 85.6% | 0.897 | 85.6% | 25.0% | 0.352 | 25.1% |
| `gate_asym_0.25` | 47.7% | 0.671 | 47.8% | 88.5% | 0.922 | 88.5% | 33.9% | 0.444 | 34.0% |
| `gate_asym_0.5` | 52.0% | 0.695 | 52.1% | 88.7% | 0.924 | 88.7% | 39.7% | 0.487 | 39.8% |
| `gate_asym_1` | 53.8% | 0.706 | 53.9% | 88.7% | 0.924 | 88.7% | 42.1% | 0.509 | 42.2% |
| `gate_sym_0.5` | 44.0% | 0.637 | 44.1% | 88.7% | 0.924 | 88.7% | 29.0% | 0.378 | 29.1% |
| `gate_asym_id_1` | 53.8% | 0.706 | 53.9% | 88.8% | 0.924 | 88.8% | 42.0% | 0.508 | 42.1% |
| `gate_asym_cv` | 53.8% | 0.706 | 53.9% | 88.7% | 0.924 | 88.7% | 42.1% | 0.509 | 42.2% |
| `prompted_fof_if_numbers` | 44.3% | 0.640 | 44.4% | 87.6% | 0.912 | 87.6% | 29.6% | 0.394 | 29.8% |
| `lr_prompted_fof` | 43.7% | 0.634 | 43.7% | 86.2% | 0.904 | 86.2% | 29.3% | 0.388 | 29.4% |
| `lr_prompted_numeric` | 53.8% | 0.706 | 53.9% | 88.7% | 0.924 | 88.7% | 42.1% | 0.509 | 42.2% |
| `lr_prompted_fof_numeric` | 58.7% | 0.721 | 58.8% | 85.4% | 0.897 | 85.4% | 50.0% | 0.559 | 50.1% |

## OOD gate: the nine exact-collision pairs

Pairs 6, 8 and 9 are trivial rewrites. Pairs 1, 2, 3, 4, 5 and 7 change a number or an entity. A scorer passes when all six rank below all three trivial pairs.

| method | pair 6 score | closest numeric/entity pair | its score | margin | pairs below all trivial | pass | order (most to least similar) |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `harrier_raw` | 0.9996 | 5 | 0.9994 | 0.0001 | 0/6 | no | 6 > 5 > 3 > 7 > 4 > 1 > 2 > 8 > 9 |
| `harrier_prompted` | 0.9997 | 4 | 0.9975 | 0.0022 | 6/6 | yes | 6 > 8 > 9 > 4 > 3 > 1 > 2 > 7 > 5 |
| `fof` | 1.0000 | 3 | 0.8260 | 0.1740 | 6/6 | yes | 6 > 9 > 8 > 3 > 4 > 2 > 1 > 5 > 7 |
| `numeric_sym` | -0.0000 | 4 | -0.0000 | 0.0000 | 5/6 | no | 4 > 6 > 8 > 9 > 1 > 5 > 2 > 3 > 7 |
| `numeric_asym` | -0.0000 | 4 | -0.0000 | 0.0000 | 5/6 | no | 4 > 6 > 8 > 9 > 1 > 5 > 2 > 3 > 7 |
| `avg_prompted_fof` | 0.9998 | 4 | 0.9070 | 0.0928 | 6/6 | yes | 6 > 9 > 8 > 4 > 3 > 2 > 1 > 5 > 7 |
| `rankavg_prompted_fof` | 0.9929 | 4 | 0.6692 | 0.3237 | 6/6 | yes | 6 > 9 > 8 > 4 > 3 > 1 > 2 > 7 > 5 |
| `gate_asym_0.25` | 0.9999 | 4 | 0.9869 | 0.0130 | 6/6 | yes | 6 > 8 > 9 > 4 > 3 > 1 > 2 > 7 > 5 |
| `gate_asym_0.5` | 0.9999 | 4 | 0.9869 | 0.0130 | 6/6 | yes | 6 > 8 > 9 > 4 > 3 > 1 > 2 > 7 > 5 |
| `gate_asym_1` | 0.9999 | 4 | 0.9869 | 0.0130 | 6/6 | yes | 6 > 8 > 9 > 4 > 3 > 1 > 2 > 7 > 5 |
| `gate_sym_0.5` | 0.9999 | 4 | 0.9869 | 0.0130 | 6/6 | yes | 6 > 8 > 9 > 4 > 3 > 1 > 2 > 7 > 5 |
| `gate_asym_id_1` | 0.9999 | 4 | -0.0131 | 1.0130 | 6/6 | yes | 6 > 8 > 9 > 4 > 3 > 1 > 2 > 7 > 5 |
| `gate_asym_cv` | 0.9999 | 4 | 0.9869 | 0.0130 | 6/6 | yes | 6 > 8 > 9 > 4 > 3 > 1 > 2 > 7 > 5 |
| `prompted_fof_if_numbers` | 0.9929 | 4 | 0.6692 | 0.3237 | 6/6 | yes | 6 > 9 > 8 > 4 > 3 > 1 > 2 > 7 > 5 |
| `lr_prompted_fof` | 0.5597 | 4 | 0.5628 | -0.0031 | 5/6 | no | 4 > 6 > 8 > 9 > 3 > 1 > 2 > 7 > 5 |
| `lr_prompted_numeric` | 0.7583 | 4 | 0.7413 | 0.0170 | 6/6 | yes | 6 > 8 > 9 > 4 > 1 > 5 > 3 > 7 > 2 |
| `lr_prompted_fof_numeric` | 0.7670 | 4 | 1.0443 | -0.2772 | 5/6 | no | 4 > 6 > 8 > 9 > 1 > 7 > 5 > 2 > 3 |

## OOD gate: FOF-Bench scientific slice (2000 test triplets, arXiv and PubMed)

Each triplet is an abstract, a valid rewrite and a near-copy with one fact edited. FOF-80M was trained on this benchmark's train split, so this is in-distribution for it and out-of-distribution for every other row. Combiners use weights fitted on the pilot only.

| method | all: triplet acc | arxiv: triplet acc | pubmed: triplet acc | all: AUC | arxiv: AUC | pubmed: AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `harrier_raw` | 2.6% | 5.3% | 0.0% | 0.019 | 0.064 | 0.000 |
| `harrier_prompted` | 0.1% | 0.2% | 0.0% | 0.002 | 0.001 | 0.000 |
| `fof` | 30.2% | 31.5% | 28.9% | 0.324 | 0.347 | 0.295 |
| `numeric_sym` | 14.4% | 12.6% | 16.2% | 0.473 | 0.479 | 0.468 |
| `numeric_asym` | 12.2% | 11.0% | 13.4% | 0.493 | 0.501 | 0.485 |
| `avg_prompted_fof` | 16.1% | 16.8% | 15.3% | 0.161 | 0.165 | 0.153 |
| `rankavg_prompted_fof` | 4.1% | 4.8% | 3.4% | 0.057 | 0.056 | 0.039 |
| `gate_asym_0.25` | 0.5% | 0.9% | 0.2% | 0.014 | 0.009 | 0.006 |
| `gate_asym_0.5` | 6.1% | 6.4% | 5.8% | 0.071 | 0.081 | 0.072 |
| `gate_asym_1` | 11.8% | 11.0% | 12.6% | 0.155 | 0.136 | 0.169 |
| `gate_sym_0.5` | 6.1% | 6.4% | 5.8% | 0.072 | 0.083 | 0.070 |
| `gate_asym_id_1` | 11.8% | 10.9% | 12.6% | 0.162 | 0.145 | 0.174 |
| `gate_asym_cv` | 11.8% | 11.0% | 12.6% | 0.155 | 0.136 | 0.169 |
| `prompted_fof_if_numbers` | 2.5% | 2.8% | 2.1% | 0.027 | 0.020 | 0.021 |
| `lr_prompted_fof` | 0.1% | 0.2% | 0.0% | 0.002 | 0.001 | 0.000 |
| `lr_prompted_numeric` | 12.0% | 11.2% | 12.8% | 0.156 | 0.136 | 0.171 |
| `lr_prompted_fof_numeric` | 11.8% | 10.9% | 12.6% | 0.154 | 0.135 | 0.170 |
