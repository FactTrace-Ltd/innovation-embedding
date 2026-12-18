# Bi-encoder close-out checks

Frozen raw Harrier + production 256-bit PCA-ITQ for Step-1 retrieval. Numeric features are evaluated as **Step-4 verification signals**, not as a Step-1/2 ranking penalty. No model was trained. Cached vectors only.

- Pool: 105,748 claims (pilot sources + 100,000 `claims.csv` distractors, seed 42).
- Queries: 16,795 Consensus paraphrases and Conflict variants.
- Splits: `v1` fingerprint `025a170cf45cc725`.
- ITQ: read-only `pca_itq_params.npz`, bits `((X - c) @ W) > 0` in float32.
- Hamming ranks: **inclusive** = items strictly closer than the true source (ties do not inflate R@k); **pessimistic** = inclusive + every other item at the same Hamming distance. Source-row order is not used.
- The 0.917 / 0.989 / 0.999 figures in `pca_itq.py` are Hamming recall of *exact-cosine neighbours* on the fit hold-out. This check is paraphrase / mutation R@k on the Stage 1 pool.

## Check 1 — 256-bit Hamming vs 1024-d cosine retrieval

| query set | n | cosine R@1 | Hamming incl. R@1 | cosine R@100 | Hamming incl. R@100 | cosine R@1000 | Hamming incl. R@1000 | Δ pp incl. @1000 | Hamming pess. R@1000 | Δ pp pess. @1000 | queries with a Hamming tie |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `paraphrase_all` | 8246 | 88.6% | 77.6% | 99.6% | 96.9% | 99.8% | 99.3% | -0.46 | 99.2% | -0.57 | 1333 |
| `paraphrase_surface` | 3938 | 99.8% | 99.7% | 100.0% | 100.0% | 100.0% | 100.0% | +0.00 | 100.0% | +0.00 | 5 |
| `paraphrase_context` | 4308 | 78.3% | 57.4% | 99.2% | 94.0% | 99.6% | 98.7% | -0.88 | 98.5% | -1.09 | 1328 |
| `conflict_all` | 8549 | 87.8% | 76.2% | 99.6% | 96.7% | 99.9% | 99.4% | -0.56 | 99.3% | -0.63 | 1449 |
| `conflict_Number` | 1246 | 86.6% | 75.6% | 99.8% | 97.0% | 100.0% | 99.8% | -0.24 | 99.8% | -0.24 | 220 |
| `conflict_Direction` | 1082 | 89.4% | 78.0% | 99.9% | 96.8% | 100.0% | 99.6% | -0.37 | 99.5% | -0.46 | 157 |
| `conflict_Significance` | 1235 | 89.2% | 77.0% | 99.8% | 97.8% | 100.0% | 99.6% | -0.40 | 99.6% | -0.40 | 207 |
| `conflict_Scope` | 1266 | 85.9% | 74.3% | 99.1% | 95.4% | 99.7% | 98.7% | -0.95 | 98.5% | -1.18 | 237 |
| `conflict_Causal wording` | 1258 | 90.0% | 78.9% | 99.9% | 97.4% | 99.9% | 99.4% | -0.48 | 99.4% | -0.56 | 178 |
| `conflict_Certainty` | 1236 | 88.0% | 76.3% | 99.6% | 96.5% | 99.9% | 99.2% | -0.73 | 99.1% | -0.81 | 211 |
| `conflict_Attribution` | 1226 | 86.0% | 73.7% | 99.5% | 96.1% | 99.9% | 99.2% | -0.73 | 99.2% | -0.73 | 239 |

**Gate (inclusive R@1000, context and Number, tolerance 1.0 pp):** `KEEP` (worst drop +0.88 pp; paraphrase_context +0.88 pp, conflict_Number +0.24 pp).
PCA-ITQ stays the Step-1 index. Do not start a 1024-d ANN project on the back of this check.

## Check 2 — bidirectional numeric flags

Forward = stored source (min/core) → incoming candidate. Reverse = stored candidate → incoming source. `shorter_to_longer` always treats the shorter text as the stored claim. `unit_label_conflict` is eval-only (shared known unit/label with a different value, or a comparator flip); the parser itself is unchanged.

| slice | label | n | symmetric | forward_asym | reverse_asym | shorter_to_longer_asym | unit_label_conflict |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| surface | paraphrase | 3938 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| context | paraphrase | 4308 | 61.8% | 0.5% | 61.7% | 0.9% | 1.9% |
| Number | contradiction | 1246 | 97.9% | 93.2% | 97.9% | 93.3% | 47.8% |
| Direction | contradiction | 1082 | 27.1% | 0.8% | 26.9% | 0.9% | 0.8% |
| Significance | contradiction | 1235 | 64.9% | 41.9% | 64.7% | 42.0% | 41.5% |
| Scope | contradiction | 1266 | 37.8% | 5.6% | 36.7% | 5.1% | 2.8% |
| Causal wording | contradiction | 1258 | 34.5% | 0.1% | 34.5% | 0.8% | 0.4% |
| Certainty | contradiction | 1236 | 30.8% | 0.2% | 30.8% | 0.3% | 0.8% |
| Attribution | contradiction | 1226 | 28.7% | 0.2% | 28.5% | 0.3% | 1.2% |

On paraphrase rows a flag is a false positive. On contradiction rows it is a detection.

### `id_src_mismatch` (both directions, paraphrases)

| slice | n | forward FPR | reverse FPR | either FPR |
| --- | ---: | ---: | ---: | ---: |
| surface | 3938 | 0.0% | 0.0% | 0.0% |
| context | 4308 | 1.3% | 20.6% | 21.0% |

Sample false positives (15; texts truncated in this table, full strings in `id_mismatch_false_positives.csv`):

| # | kind | dir | fwd | rev | source IDs | candidate IDs | source (120 chars) | candidate (120 chars) |
| ---: | --- | --- | ---: | ---: | --- | --- | --- | --- |
| 1 | context | reverse | 0.00 | 1.00 | `` | `nj35` | Inactivation of the TonB system significantly compromises the resistance of A. hydrophila to macrolides. | The resistance of Aeromonas hydrophila NJ-35 to macrolides is significantly impaired, relative to the wild-type strain,  |
| 2 | context | reverse | 0.00 | 1.00 | `` | `sp75` | Most of the identified genes had functional annotation and were associated with regulatory developmental or physiologica | Most of the 13 and five unique candidate genes found within 100 kb of significant SNPs for % root and shoot weight, resp |
| 3 | context | reverse | 0.00 | 1.00 | `` | `covid19positive` | An electrophysiological study was performed in the athlete with ectopic atrial tachycardia triggered by exertion to rule | Among COVID-19-positive young competitive and elite football players from Juventus Football Club assessed at the J Medic |
| 4 | context | reverse | 0.00 | 1.00 | `` | `big5flx o78` | Splenocyte proliferation in response to APEC soluble antigen was significantly elevated in the live-attenuated vaccinate | In male Big5FLX turkeys, splenocyte proliferation in response to APEC soluble antigen was significantly increased at day |
| 5 | context | reverse | 0.00 | 1.00 | `` | `c9orf72 c9orf72` | No significant difference was found in the levels of transcripts unspliced at the 3’ end of intron 1 in brain. | No significant difference (Mann–Whitney U test) was observed in the amounts of C9orf72 transcripts unspliced at the 3’ e |
| 6 | context | forward | 1.00 | 1.00 | `msi1` | `msi12 c24` | Unfertilized msi1 seeds contain no paternally contributed alleles. | Unfertilized seeds of homozygous msi1-2 mutants in C24, collected at 7 days after flower opening, carry no paternally co |
| 7 | context | reverse | 0.00 | 1.00 | `` | `pre2000` | Random-effects RRs for shortest compared to longest duration of quitting, selecting results least adjusted for other asp | Using the results least adjusted for other aspects of smoking, a significantly raised random-effects RR of adenocarcinom |
| 8 | context | reverse | 0.00 | 1.00 | `` | `pc1 pc4` | The authors also isolated novel Methylocella isolates with considerable differences to extant strains. | The authors obtained novel Methylocella isolates, Methylocella sp. PC1 and PC4, from the Pipe Creek (NY, USA) natural ga |
| 9 | context | reverse | 0.00 | 1.00 | `` | `hepatonet1` | The authors' approach demonstrates the value of targeting motif searches to sub-networks replete with a topological feat | In HepatoNet1, several substrate cycles found by EFM analysis on cycle-enriched ShReD modules are not detected when the  |
| 10 | context | reverse | 0.00 | 1.00 | `` | `brca1` | The effect of chest X-ray exposure was significant only for women over the age of 60. | In analyses stratified by age at censoring among GENESIS BRCA1/2-negative familial breast cancer cases and unrelated con |
| 11 | context | reverse | 0.00 | 1.00 | `` | `ibet151 mv4 k562` | In the genome-wide map of BET proteins sensitivity to I-BET, drug-mediated displacement from chromatin prolongs the paus | The pausing of RNA Pol II is extended by drug-mediated displacement of BET proteins from chromatin, according to the gen |
| 12 | context | reverse | 0.00 | 1.00 | `` | `c57bl jins2akita` | Loss of insulin-mediated intra-islet suppression of glucagon production appears to be a contributor to the hyperglycemia | In male Akita mice (C57BL/6 J-Ins2Akita), a model of insulin-deficient diabetes, hyperglycemia seems to be partly attrib |
| 13 | context | forward | 1.00 | 0.00 | `s1a` | `` | The authors found high correlation between duplicate ddPCR reactions (R-square = 1; Additional file 1: Figure S1A). | High correlation (R-square = 1) between duplicate ddPCR reactions was observed by the authors when the reproducibility o |
| 14 | context | reverse | 0.00 | 1.00 | `` | `hp20 xad7hp hp2mg` | The control sample, cultured in the absence of resin, generated the highest biomass accumulation at 250 ± 12 g/L. | After 14 days of cultivation, the Taxus baccata vascular stem cell control sample, grown without resin, produced the hig |
| 15 | context | reverse | 0.00 | 1.00 | `` | `1st 1st` | HHS patients had a higher rate of comorbidity (11%) than non-HHS patients (6.9%) (P < 0.05). | Among patients treated for congenital upper extremity malformation at Beijing Ji Shui Tan Hospital between October 1st,  |

## Check 4 — Step 3/4 and extraction handoff (read-only)

The production claim matcher is **not** `semantic_match` → reranker → NLI. Link and Label are the FN_final_Exp pair:

1. **Step 4 (`matcher_label`).** `services/cpu/matcher_label/matcher_label_worker.py` calls `shared/libs/claim_matcher/steps.py` `label`. Each matched pair is one Haiku call (`MATCHER_LABEL_MODEL`, adaptive thinking). Inputs: reference claim + sentence/neighbours/section/title/abstract + paper lookup sentences, and the target with its context. Output: `gate` (`same_finding` / `no_match`), `changes[]` (`variable`, `reference`, `target`), `primary` by taxonomy precedence (attribution > direction > significance > causal > hedge > scope > number). **Cleanest place for `numeric_features.py`:** compute `pair_features(reference_text, target_text)` (and `shorter_to_longer` if the stored claim may be the long one) in the label worker and pass the flags into `prompts.label_user` as auxiliary verification, or as a deterministic `number`/`significance` hint after the model returns. Do **not** subtract them in `matcher_search` / fingerprint / Step-1 Hamming.
2. **Error breakdown on the six unsolved slices.** `python scripts/claim_matcher/run_matcher.py full` on `s3://facttrace-matcher-testset-us-east-1/pilot/` writes `matcher-report/<run_id>/results.jsonl`. Slice by `meta.label` (`certainty_mutation`, `scope_mutation`, `causal_mutation`, `attribution_mutation`, `direction_mutation`) and by `meta.version` (`min` vs `ctx`) for the context-vs-min cell. Scores are `label_accuracy` / `strict_accuracy` / link R@k in `testset.py`. Tests: `tests/test_claim_matcher_lib.py`, `tests/test_claim_matcher_services.py`. Taxonomy: `shared/libs/claim_matcher/TAXONOMY.md`.
3. **Upstream `respectively` / multi-value splits.** Not in Prod service code. Claims come from the pinned `claim-extraction` wheel (`vendor/claim_workflow/`, `CLAIM_WORKFLOW_COMMIT`, run as `claim-workflow extract --sentences` by `services/cpu/claim_workflow/`). The Haiku claim agent decomposes one evidence unit into several claims and can keep only one of the paired values. Collisions 1, 2, 3, 4, 5, 7 in `docs/collisions_and_near_neighbors.md` are that failure (Pair 1 and 5 mis-assign a value; 2, 4, 7 split two values from one sentence; 3 keeps one of two p-values). The next extraction PR belongs in that package, not in a FactTrace-Prod worker.

## Go / No-Go sign-off

1. `PCA-ITQ status`: **KEEP** — keep production 256-bit Hamming for Step 1.
2. `numeric_features.py status`: **READY for Step-4 integration (forward and shorter_to_longer)**; `id_src_mismatch` **DROP** (either-direction paraphrase FPR 21.0%).
3. `Recommended next PR`: `shared/libs/claim_matcher/steps.py` / `prompts.label_user` (pass numeric flags into Label as verification, not a retrieval penalty). Parallel extraction work: `respectively` / multi-value decomposition in the pinned `claim-extraction` package (`vendor/claim_workflow/`).

