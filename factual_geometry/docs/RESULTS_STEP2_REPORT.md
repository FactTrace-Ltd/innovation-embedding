# Step-2 hybrid benchmark — Stage 1 results

**Dataset:** Same 5,748 dual groups as [`RESULTS_REPORT.md`](RESULTS_REPORT.md) / [`FOF_RESULTS_REPORT.md`](FOF_RESULTS_REPORT.md): 16,795 (source, candidate) pairs, 4,063 papers. Splits `v1` fingerprint `025a170cf45cc725`, grouped by paper DOI, 5-fold CV. 15 claims from 8 dual groups (21 pairs) share a DOI with a collision-gate paper and are scored but never fitted on (`fit_excluded`).

**What this run is:** Score frozen signals and cheap combiners on already-retrieved pairs. No Harrier or FOF weights were updated. Stage 2 training was not started.

**Full tables:** [`../results/step2_hybrid/STEP2_HYBRID_REPORT.md`](../results/step2_hybrid/STEP2_HYBRID_REPORT.md) and the CSVs beside it. Figures: [`step2_separability_by_style.png`](../results/step2_hybrid/step2_separability_by_style.png), [`step2_conflict_heatmap.png`](../results/step2_hybrid/step2_conflict_heatmap.png), [`numeric_flag_rates.png`](../results/step2_hybrid/numeric_flag_rates.png). Reproduce with `python -m experiments.factual_geometry.step2.eval_step2_hybrid --encode-missing --run-fof-bench-ood` then `python3 experiments/factual_geometry/step2/plot_step2.py`.

**Metric:** Separability = share of source claims whose every paraphrase scores above every contradiction. ROC-AUC = paraphrase scores vs contradiction scores (Mann–Whitney, ties 0.5). Combiner numbers are out-of-fold; cells are mean ± sd over the five paper-grouped folds.

---

## Pause recommendation

**Do not start Stage 2 training.** **Do not replace Step-1 retrieval with FOF-80M or any Stage-2 encoder.** Ship, if anything, **prompted Harrier cosine + an asymmetric numeric gate** (`gate_asym_1` / `lr_prompted_numeric`, 53.9% ± 0.6 / 0.708 ± 0.002). That is a parser on top of a frozen prompt, not a new model.

A second neural encoder is not needed for Number. The remaining failure modes — Certainty, Scope, Causal wording, Attribution, residual Direction, and context-paraphrase vs near-copy contradiction — are wording and style, not quantities. Fine-tuning Harrier to look like FOF-80M would re-solve Number (already solved) and would likely hurt Direction and Step-1 recall, which is already 99.8% paraphrase R@1000 with frozen raw Harrier.

The 4-feature LR that adds FOF on top of the numeric gate (58.8%) is not a candidate. It puts a stable **negative** weight on FOF, spends the extra 5 points on the style-mismatch cell, **fails** the 9-pair collision gate, and does not beat FOF-80M on FOF-Bench.

---

## Executive takeaways

1. **The +10 point jump is a numeric gate, not a second encoder.** Prompted Harrier is 43.6% ± 1.0. Averaging or regressing it with FOF-80M stays at 43–44%. Subtracting 1 from the prompted rank when the parser says a source quantity changed or went missing reaches **53.9%**. The 3-feature LR recovers that rule exactly (same 53.9 / 0.708, coefficient on `num_flag_asym` ≈ −1.0 on standardized features, C=0.01 every fold).
2. **FOF-80M’s Number skill is redundant with the parser.** Number separability: FOF 73.0%, numeric_asym alone 90.6%, gate_asym_1 **95.6%**. The 65 Number groups the parser misses are still better under FOF (69%) than prompted Harrier (58%), but that is 65 / 5,748 groups.
3. **The asymmetric flag is the usable one.** Surface paraphrase FPR: 0.0% both flags. Context paraphrase FPR: symmetric 61.8%, asymmetric **0.5%**. Number detection: 93.2% asymmetric. Symmetric mismatch fires on context paraphrases because they add cohort numbers; that is not a contradiction.
4. **Headline `surface` / `context` are still mostly a style confound.** Style-matched: prompted 81.7% (surface vs `min` edits) and 65.3% (context vs `ctx` edits). Cross-style: 99.6% (surface vs `ctx` conflicts, trivial) and 13.1% (context vs `min` conflicts — the production failure). The numeric gate lifts that last cell to 30.9%; the 4-feature LR to 44.3%, by using FOF as a style detector.
5. **Step 1 is not the bottleneck.** Frozen raw Harrier, exact cosine, 105,748-claim pool: paraphrase R@1000 **99.8%** (surface 100%, context 99.6%). End-to-end joint separability at k=1000 equals Step-2 separability. Do not touch the retriever.
6. **Collision gate:** raw Harrier fails (0/6 numeric–entity pairs below the three trivial rewrites). Prompted Harrier, FOF, and every numeric gate **pass**. Numeric features alone miss pair 4 (identifier swap `A5–2` → `A5–3`). `gate_asym_id_1` was added after seeing that pair; it passes with a large margin. The 4-feature LR **fails** (ranks pair 4 above pair 6).
7. **FOF-Bench is not a fair OOD for Harrier.** Triplet accuracy: prompted 0.1%, raw 2.6%, FOF 30.2%. Positives are long rewritten abstracts; negatives are near-copies of the short anchor. That is the same geometry as context-vs-`min`, and FOF-80M was trained on this benchmark. The numeric flag is also uninformative there (FPR 15–24% on the long positives vs 16–22% detection on negatives).

---

## 1. Headline (5,748 groups, 5-fold grouped CV)

![Separability by paraphrase style](../results/step2_hybrid/step2_separability_by_style.png)

| method | all | surface | context |
| --- | ---: | ---: | ---: |
| Harrier raw | 30.3 ± 1.1 | 71.0 ± 1.1 | 16.7 ± 0.4 |
| Harrier prompted | 43.6 ± 1.0 | 86.7 ± 0.9 | 29.1 ± 1.8 |
| FOF-80M | 37.4 ± 1.9 | 72.9 ± 1.3 | 25.7 ± 2.6 |
| prompted + FOF (avg / rank / LR) | 40.3–44.4 | 85.6–88.0 | 25.1–29.7 |
| **gate_asym_1 / lr_prompted_numeric** | **53.9 ± 0.6** | **88.7 ± 1.2** | **42.2 ± 1.1** |
| lr_prompted_fof_numeric | 58.8 ± 0.5 | 85.5 ± 1.2 | 50.2 ± 0.7 |

Baselines match [`FOF_RESULTS_REPORT.md`](FOF_RESULTS_REPORT.md) exactly (raw 30.3/0.529, prompted 43.6/0.636, FOF 37.4/0.570). Fresh Harrier encodes of 16 cached pilot texts agree with the cache at min cosine 1.000 (raw) / 0.9999 (prompted).

`gate_asym_cv` always picked λ=1 from the fixed grid `{0.25, 0.5, 1.0}`. `gate_asym_id_1` is 53.9% too; the identifier feature does not move the pilot.

---

## 2. Conflict types

![Method × slice heatmap](../results/step2_hybrid/step2_conflict_heatmap.png)

Separability % (fold mean ± sd):

| method | Number | Direction | Significance | Scope | Causal | Certainty | Attribution |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Harrier raw | 19.5 ± 2.2 | 22.3 ± 4.2 | 37.2 ± 2.3 | 33.5 ± 2.7 | 34.7 ± 3.2 | 22.7 ± 2.2 | 39.3 ± 4.7 |
| Harrier prompted | 41.8 ± 3.2 | **58.6 ± 3.4** | 67.9 ± 4.4 | 35.1 ± 1.0 | 38.2 ± 2.6 | 22.3 ± 2.3 | 42.7 ± 3.5 |
| FOF-80M | 73.0 ± 4.9 | 17.7 ± 3.7 | 40.3 ± 3.4 | 37.8 ± 2.5 | 32.0 ± 3.4 | 24.9 ± 2.0 | 33.4 ± 1.9 |
| numeric_asym alone | 90.6 ± 1.2 | 0.6 | 42.1 ± 3.0 | 5.3 | 0.0 | 0.0 | 0.0 |
| **gate_asym_1** | **95.6 ± 1.3** | 58.5 ± 3.6 | **83.1 ± 3.6** | 38.5 ± 2.4 | 38.2 ± 2.6 | 22.3 ± 2.3 | 42.6 ± 3.6 |
| lr_prompted_fof_numeric | 94.4 ± 1.7 | 73.4 ± 3.4 | 90.4 ± 0.8 | 39.6 ± 2.2 | 40.4 ± 1.9 | 24.0 ± 2.0 | 52.7 ± 4.2 |

- Number and Significance are where the gate fires. Direction / Causal / Certainty / Attribution are unchanged vs prompted Harrier, as they should be: the parser is silent there (asymmetric flag 0.8%, 0.1%, 0.2%, 0.2%).
- Averaging prompted with FOF **hurts Direction** (58.6% → 36%) to buy Number (41.8% → 68%). The parser buys Number without that tax.
- Scope barely moves for anyone (33–40%). Certainty is stuck at 22–25%, AUC ≤ 0.49.

---

## 3. Numeric parser

![Flag rates](../results/step2_hybrid/numeric_flag_rates.png)

Rules were designed by looking at **train-split samples only**, then frozen. Three iterations: skip table/figure labels; treat digit-letter glue as identifiers; ignore the pronoun “one”; do not treat extra candidate numbers as a mismatch.

| slice | pairs | numbers in both | sym flag | asym flag |
| --- | ---: | ---: | ---: | ---: |
| surface paraphrase | 3,938 | 45.4% | **0.0%** | **0.0%** |
| context paraphrase | 4,308 | 46.2% | 61.8% | **0.5%** |
| Number contradiction | 1,246 | 92.8% | 97.9% | **93.2%** |
| Significance contradiction | 1,235 | 58.1% | 64.9% | 41.9% (comparator flip 9.6%) |
| Scope / Direction / others | — | — | 27–38% | 0–6% |

65 Number groups (all contradictions pass the asymmetric check) remain. On those, FOF is still the best neural signal (69% sep / 0.751) vs prompted 58% / 0.687. They are a mix of identifier-like tokens, spelled-out quantities, and wording that is labelled Number but is not a quantity change.

On FOF-Bench the same flag is not a contradiction detector (see §7).

---

## 4. Why the 4-feature LR is not the winner

Every fold of `lr_prompted_fof_numeric` (C=0.01, ~13.4k train rows):

- prompted **+0.62**
- FOF **−0.31**
- `num_flag_asym` **−1.09**
- `num_max_rel_diff` **−0.13**

`lr_prompted_fof` (no numeric features) already gives FOF a weight of −0.02. Once the parser is present, FOF’s Number information is duplicate and the model uses FOF’s remaining variance — which, on this pilot, is style. Style-matched:

| method | matched min | matched ctx | surface vs ctx (easy) | **context vs min (hard)** |
| --- | ---: | ---: | ---: | ---: |
| prompted | 81.7 / 0.814 | 65.3 / 0.597 | 99.6 / 0.996 | 13.1 / 0.140 |
| gate_asym_1 | 84.4 / 0.847 | 68.9 / 0.671 | 99.6 / 0.996 | 30.9 / 0.321 |
| lr_prompted_fof_numeric | 83.4 / 0.838 | 68.3 / 0.661 | **95.1 / 0.951** | **44.3 / 0.445** |

The +5 points on `all` come from the hard cross cell, and they **cost** 4 points on the easy cross cell and 3 points on surface. The same model ranks collision pair 4 (entity-id swap, no numeric flag, FOF cosine 0.82) *above* trivial pair 6. That is not a scorer we should ship.

---

## 5. Step 1 and end-to-end

Frozen raw Harrier, exact cosine, 5,748 sources + 100,000 `claims.csv` distractors (pool 105,748).

| query set | n | R@1 | R@100 | R@1000 |
| --- | ---: | ---: | ---: | ---: |
| paraphrase (all) | 8,246 | 88.6% | 99.6% | **99.8%** |
| paraphrase surface | 3,938 | 99.8% | 100% | 100% |
| paraphrase context | 4,308 | 78.3% | 99.2% | 99.6% |
| Number conflicts | 1,246 | 86.6% | 99.8% | 100% |

Joint separability (a group is separable only if every paraphrase was retrieved at k **and** Step 2 ranks all paraphrases above all contradictions) at k=1000 equals the Step-2 table. Retrieval is not dropping the pairs the matcher then fails on.

---

## 6. Collision gate (9 pairs, Hamming-0 fingerprints)

Pairs 6, 8, 9 = trivial rewrites. Pairs 1, 2, 3, 5, 7 = number changes. Pair 4 = entity-id swap. Pass = all six numeric/entity pairs score below all three trivial ones.

| method | pass | notes |
| --- | --- | --- |
| Harrier raw | no (0/6) | pair 5 (~31% vs ~49% homology) sits next to pair 6 |
| Harrier prompted | **yes (6/6)** | small margin; pair 4 is closest of the six |
| FOF-80M | **yes (6/6)** | large margin (0.174) |
| numeric_asym | no (5/6) | pair 4 unflagged (`id_src_mismatch` only) |
| gate_asym_1 | **yes** | pair 4 still high (no numeric flag) but below 6, 8, 9 |
| gate_asym_id_1 | **yes** | pair 4 pulled to −0.013; this feature was added after seeing pair 4 |
| lr_prompted_fof_numeric | **no (5/6)** | pair 4 ranked first |

Raw collision vectors are the stored production `embeddings.npy` rows (the Harrier cache did not contain these 18 texts). Prompted collision vectors were encoded in this run; min cosine vs the pilot cache on 16 overlapping texts is 0.9999.

Six of the nine collision papers share a DOI with the pilot (15 claims / 8 dual groups). They were forced to `test` / `fit_excluded`. An earlier note that “8 of 9 pairs are outside the pilot” was true only by exact text, not by paper.

---

## 7. FOF-Bench scientific slice (eval-only)

2,000 test triplets (1,000 arXiv + 1,000 PubMed) from `MaxDevv/FOF-Bench` revision `fcea43775e1cbb4c7448ef1a8fd14f487bc5152c`, `test.jsonl`, cc-by-nc-sa-4.0. 189 rows with a JSON object in `positive`/`negative` were dropped before sampling. Combiners use weights fitted on the pilot only. FOF-80M is **in-distribution**.

| method | triplet acc | AUC |
| --- | ---: | ---: |
| Harrier raw | 2.6% | 0.019 |
| Harrier prompted | 0.1% | 0.002 |
| FOF-80M | 30.2% | 0.324 |
| numeric_asym | 12.2% | 0.493 |
| gate_asym_1 / lr_prompted_numeric | 12% | 0.16 |

The positives are long rewrites of the abstract (token p50 ≈ 650–870, p95 > 1,400). The negatives are near-copies of the short anchor with one fact edited. Any encoder that prefers lexical near-copies to long paraphrases — which is Harrier’s documented context-vs-`min` failure — will score ~0%. FOF-80M was trained for this exact contrast and still only reaches 30%. This gate says “Harrier is not FOF-Bench”; it does not say the numeric gate overfits the pilot, and it is not a reason to fine-tune Harrier on FOF-Bench.

---

## 8. What remains unsolved

| failure mode | after Stage 1 | likely lever |
| --- | --- | --- |
| Number | 95.6% (was 19% raw / 42% prompted) | parser; 65 residual groups, some of them identifiers |
| Significance | 83% (was 37 / 68) | comparator / p-value branch of the same parser |
| Direction | 58.5%, unchanged vs prompted | wording; FOF is *worse* than chance |
| Scope | ~38% | wording / quantifier scope |
| Causal wording | 38% | wording |
| Attribution | 43% | wording |
| Certainty | 22%, AUC 0.48 | wording; no signal we have moves it |
| context paraphrase vs `min` contradiction | 31% with the gate, 13% prompted | style geometry; the 4-feature LR “solves” it by cheating |

Stage 2 (linear adapter / LoRA / WiSE-FT) would only be worth running if the goal is Direction / Certainty / Scope / Causal / the context-vs-copy geometry, with a recipe that **cannot** collapse to a number detector, and with Step-1 R@1000, FOF-Bench, and the collision gate as hard regression checks. That is a different project from “make Number work,” which Stage 1 already did.

---

## Disclosures

- Parser rules were iterated on train-split samples only (three passes), then frozen before scoring val/test/OOD.
- `gate_asym_id_1` was added after seeing that collision pair 4 is an identifier swap, not a quantity change.
- `gate_asym_cv` picks λ on train folds from `{0.25, 0.5, 1.0}`; it always picked 1.
- Rank normalisation uses train-fold scores, no labels.
- Pooled LR AUC mixes five fold models; fold mean ± sd is the headline.
- FOF-80M is in-distribution on FOF-Bench; Harrier is not.
- FOF-Bench is cc-by-nc-sa-4.0; malformed non-text rows were dropped (189).
- 6/9 collision papers share a DOI with the pilot (15 claims / 8 dual `fit_excluded`).
- LoRA (`train_lora_harrier.py`) has never been executed; `peft` is not installed. The linear adapter has only been trained on synthetic 24-d vectors in unit tests. WiSE-FT currently interpolates linear adapters only.
- Stage 2 export refuses any path outside `results/regularized_adaptation/` and refuses to touch `services/cpu/fingerprint/pca_itq_params.npz`.
