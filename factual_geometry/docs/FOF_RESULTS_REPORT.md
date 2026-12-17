# FOF-80M vs F2LLM-v2-80M vs Harrier — Results Report

**Dataset:** Same pilot set as `RESULTS_REPORT.md`: **5,748** source claims with both Consensus (`surface` = `min`, `context` = `ctx`) and Conflict variants (**22,532** unique texts, **12,379** source / paraphrase / contradiction triplets).  
**Models:** `MaxDevv/FOF-80M` @ `25ed05b1751d` (fine-tuned) and its base `codefuse-ai/F2LLM-v2-80M` @ `ad88d7a12671`, both `320-d`, last-token pooling, `float32`, max 1,024 tokens (0 truncated), no instruction prefix. Harrier rows reuse the `RESULTS_REPORT.md` caches (`raw` and `contradiction_sensitive`).  
**Metric:** Factual gap `g = r* - r_in` on cosine distance, separable if `g > 0`. Because the 80M models use a different cosine scale from Harrier, the scale-free metrics carry the comparison: separability, triplet preference `Pr(cos(A,P) > cos(A,N))` and ROC-AUC. Raw distances and `g` are only comparable within a model.  
**Full tables:** [`../results/fof_eval/FOF_COMPARISON_REPORT.md`](../results/fof_eval/FOF_COMPARISON_REPORT.md) and CSVs beside it. Reproduce with `python -m experiments.factual_geometry.fof.eval_fof_benchmark --run-retrieval --fit-itq` (see `README.md`).

---

## Executive Takeaways

1. **Decision gate: outcome 3. Borrow the recipe, not the 80M weights.** FOF beats prompted Harrier on Number conflicts but loses on surface paraphrases and Direction conflicts, and its step-1 recall is far below Harrier's.
2. **FOF's gain is concentrated in Number conflicts.** Number separability is **73.1%** (AUC **0.838**), against **31.1%** for the base model, **19.4%** for raw Harrier and **41.7%** for prompted Harrier. FOF is also the only model that ranks all six numeric/entity collision pairs below the three trivial rewordings.
3. **The gain comes from the fine-tune, not the architecture.** Base F2LLM-v2-80M tracks raw Harrier closely on every slice (all **30.9%** vs **30.3%**, surface **71.6%** vs **71.0%**, context **17.3%** vs **16.7%**).
4. **FOF breaks retrieval.** On a 105,748-claim pool, paraphrase Recall@1000 is **76.1%** (Harrier **99.8%**, base **99.9%**). Context paraphrases drop to **54.3%** and Number-conflict variants to **42.4%**, so step 1 would often fail to surface the fact an opinion is about.
5. **Text normalization does not matter.** `raw`, `unicode_ws` and `fof_paper_ascii` agree within 0.3 pp on every headline metric.

---

## 1. Headline separability (5,748 groups, raw text)

![Separability and ROC-AUC by subset and conflict type](../results/fof_eval/fof_separability_auc.png)

| Condition | Subset | N | Sep (`g>0`) | Pref | ROC-AUC |
| --- | --- | ---: | ---: | ---: | ---: |
| Harrier raw (production) | all | 5,748 | 30.3% | 52.5% | 0.529 |
| Harrier raw (production) | surface | 3,938 | 71.0% | 80.2% | 0.801 |
| Harrier raw (production) | context | 4,308 | 16.7% | 28.3% | 0.280 |
| Harrier `contradiction_sensitive` | all | 5,748 | **43.6%** | **64.9%** | **0.636** |
| Harrier `contradiction_sensitive` | surface | 3,938 | **86.7%** | **90.9%** | **0.907** |
| Harrier `contradiction_sensitive` | context | 4,308 | **29.1%** | **42.2%** | **0.388** |
| F2LLM-v2-80M (base) | all | 5,748 | 30.9% | 53.4% | 0.532 |
| F2LLM-v2-80M (base) | surface | 3,938 | 71.6% | 80.5% | 0.801 |
| F2LLM-v2-80M (base) | context | 4,308 | 17.3% | 29.6% | 0.288 |
| FOF-80M | all | 5,748 | 37.4% | 57.7% | 0.570 |
| FOF-80M | surface | 3,938 | 72.9% | 81.4% | 0.814 |
| FOF-80M | context | 4,308 | 25.7% | 36.9% | 0.354 |

- On these metrics, prompted Harrier remains the strongest condition overall. FOF lands between raw and prompted Harrier.
- **Failure modes** (groups): FOF has `2,149` separable, `1,744` separation traps, `1,189` cohesion failures, `666` both. Prompted Harrier has `2,507` / `1,448` / `1,459` / `334`. FOF has fewer context cohesion failures than prompted Harrier, but more separation traps.
- **Claim length:** FOF's advantage over the base grows with length (short `37.8%` vs `33.4%`, medium `36.3%` vs `23.5%`, multi-slot `33.0%` vs `21.4%`). The multi-slot bucket only has 112 groups.

---

## 2. Conflict types

| Conflict type | Harrier raw | Harrier prompted | F2LLM base | FOF-80M |
| --- | ---: | ---: | ---: | ---: |
| Number (798) | 19.4% / 0.453 | 41.7% / 0.631 | 31.1% / 0.542 | **73.1% / 0.838** |
| Direction (664) | 22.3% / 0.502 | **58.6% / 0.766** | 25.5% / 0.520 | 17.6% / 0.450 |
| Significance | 37.3% / 0.525 | **68.0% / 0.786** | 34.7% / 0.519 | 40.4% / 0.562 |
| Scope | 33.6% / 0.567 | 35.1% / 0.580 | 33.0% / 0.565 | **37.8% / 0.584** |
| Causal wording | 34.7% / 0.541 | **38.2% / 0.575** | 35.9% / 0.544 | 32.0% / 0.507 |
| Certainty | 22.6% / 0.480 | 22.2% / 0.483 | 21.1% / 0.445 | **24.9% / 0.466** |
| Attribution | 39.4% / 0.633 | **42.8% / 0.643** | 33.5% / 0.581 | 33.5% / 0.583 |

Cells are separability / ROC-AUC.

- **Number:** FOF pushes the nearest numeric contradiction far out (mean `r* = 0.298` vs `0.133` for the base model). The paired margin shift versus the base is positive for **85.7%** of Number triplets (median `Δm = +0.195`).
- **Direction:** FOF is worse than its own base (`17.6%` vs `25.5%`, AUC below 0.5), and **41.0%** of Direction triplets improve. A flipped direction such as "increased" → "decreased" sits closer to the source under FOF (mean `r* = 0.044` vs `0.088` for the base).
- The other five types change by at most a few points, so FOF's improvement is specific to numbers rather than general.

---

## 3. Nine exact-collision pairs

These are the nine claim pairs from `collisions_and_near_neighbors.md` whose stored 256-bit fingerprints are identical (Hamming distance 0).

![Cosine of the nine collision pairs](../results/fof_eval/fof_collisions.png)

| Condition | Trivial pair 6 cos | Closest numeric/entity pair | Margin | Numeric/entity pairs below all trivial |
| --- | ---: | ---: | ---: | ---: |
| Harrier raw (stored vectors) | 0.9996 | pair 5, 0.9994 | 0.0001 | 0 / 6 |
| F2LLM-v2-80M | 0.9998 | pair 5, 0.9948 | 0.0049 | 4 / 6 |
| FOF-80M | 1.0000 | pair 3, 0.8260 | **0.1740** | **6 / 6** |

- Under Harrier, every collision pair sits in a `0.995–0.9996` band, and two trivial rewordings (pairs 8 and 9) rank *below* all six fact-changing pairs.
- FOF puts all three trivial pairs at `≥ 0.9998` and every numeric/entity pair at `≤ 0.83` (pair 7 at `0.18`).
- With nine pairs this is a qualitative check that agrees with the Number slice in Section 2, not a statistical result.

---

## 4. Step-1 retrieval (exact cosine, 105,748-claim pool)

Pool: the 5,748 pilot sources plus 100,000 `claims.csv` distractors. Each Consensus and Conflict variant is a query, and a hit means its own source is in the top k.

| Condition | Query set | N | R@10 | R@100 | R@1000 |
| --- | --- | ---: | ---: | ---: | ---: |
| Harrier raw | paraphrase (all) | 8,246 | 98.6% | 99.6% | 99.8% |
| Harrier raw | paraphrase (context) | 4,308 | 97.4% | 99.2% | 99.6% |
| Harrier raw | conflict (Number) | 1,246 | 98.2% | 99.8% | 100.0% |
| F2LLM-v2-80M | paraphrase (all) | 8,246 | 97.7% | 99.4% | 99.9% |
| F2LLM-v2-80M | paraphrase (context) | 4,308 | 95.6% | 98.9% | 99.8% |
| F2LLM-v2-80M | conflict (Number) | 1,246 | 97.2% | 99.4% | 100.0% |
| FOF-80M | paraphrase (all) | 8,246 | **62.0%** | **67.5%** | **76.1%** |
| FOF-80M | paraphrase (surface) | 3,938 | 99.5% | 99.7% | 100.0% |
| FOF-80M | paraphrase (context) | 4,308 | **27.8%** | **38.1%** | **54.3%** |
| FOF-80M | conflict (Number) | 1,246 | **17.4%** | **27.5%** | **42.4%** |

- The Number separation that helps FOF in Sections 2–3 is the same property that hurts it here: a numeric contradiction is pushed so far from its source that the source is outside the top 1,000 for most queries. Step 1 needs to retrieve that source for the contradiction to be checked at all.
- Context paraphrases are also pushed out of reach, even though FOF separates them better than the base model does.
- The production PCA-ITQ figures (`0.917 / 0.989 / 0.999`) measure Hamming-search fidelity to exact-cosine neighbours, not paraphrase recall, so they are not comparable with this table.

---

## 5. Fresh 320 → 256-bit PCA-ITQ fits

Each fit uses 100,000 `claims.csv` vectors (50,000-row ITQ sample, 50 iterations, seed 42). The parameters are saved to `results/{fof,base_f2llm}_pca_itq_params.npz`, and Harrier's production `pca_itq_params.npz` was not used or modified.

| Model | Variance in top 256 PCs | Bit balance min–max | Bits within 48–51% | Sep 320-d → 256-d → 256-bit |
| --- | ---: | ---: | ---: | --- |
| Harrier (production fit, for reference) | 76.8% (1024 → 256) | - | - | 30.3% → 32.3% → 29.9% |
| F2LLM-v2-80M | 98.3% | 49.2–50.6% | 100% | 30.9% → 31.0% → 30.1% |
| FOF-80M | 99.9% | 45.7–54.0% | 57% | 37.4% → 37.7% → 35.1% |

- Like Harrier's, the base model binarizes cleanly (−0.8 pp).
- FOF loses **2.3 pp** to binarization and has poorly balanced bits. Its embeddings put 99.9% of variance in 256 PCs, and the Number-conflict difference energy sits **99.8%** in the head PCs. The information survives the projection, but sign quantization is less faithful.
- The context-vs-mutation angle is similar across models (FOF median **44.2°**, base **36.7°**, Harrier **37.5°**). In none of them are context shifts and factual mutations orthogonal.

---

## 6. Normalization

| Norm mode | Texts changed | FOF all sep / AUC | FOF Number sep / AUC | FOF symbol-heavy Number sep |
| --- | ---: | ---: | ---: | ---: |
| `raw` | 0 | 37.4% / 0.570 | 73.1% / 0.838 | 68.8% |
| `unicode_ws` | 554 | 37.4% / 0.570 | 73.1% / 0.838 | 68.8% |
| `fof_paper_ascii` | 4,885 | 37.3% / 0.570 | 72.9% / 0.836 | 68.5% |

- The FOF card's ASCII cleaning deletes characters like `−`, `–` and Greek letters, and still changes nothing at the aggregate level. Running the production text through it is unnecessary.
- FOF is slightly weaker on symbol-heavy Number claims (`68.8%` vs `73.1%`), and the gap is the same in every mode.

---

## Caveats

- **Pool size:** retrieval uses a 105,748-claim pool, not the 1.2M production index. Recall at full scale will be lower for all models, and probably much lower for FOF.
- **Harrier retrieval inputs:** Harrier pilot queries use the locally re-encoded cache (bf16 on a T4), while distractors use the stored `embeddings.npy`. The two sources agree to a median cosine of `0.99993` (`RESULTS_REPORT.md`).
- **Training overlap:** FOF's fine-tuning data is not documented against this pilot set, so contamination cannot be ruled out.
- **Thresholds:** the gate compares against prompted Harrier and requires recall within 1 pp. These thresholds come from the evaluation plan, not from a production requirement.
- **Model size:** this compares an 80M fine-tune with a 0.6B base model. It says nothing about how the same fine-tuning recipe would do on Harrier.

## Next Steps

1. **Port the recipe, not the model:** apply FOF's contrastive recipe (numeric hard negatives) to Harrier and rerun this suite. The pass condition is Number separation without the recall loss.
2. **Second-stage scorer, untested:** keep Harrier for step-1 retrieval and score Harrier's top-k candidates with FOF, aiming at Number conflicts. Section 4 suggests FOF should never pick the candidates itself.
3. **Direction:** neither FOF nor the base model handles polarity flips, so prompted Harrier remains the best signal there. Any recipe port needs Direction hard negatives as well.
