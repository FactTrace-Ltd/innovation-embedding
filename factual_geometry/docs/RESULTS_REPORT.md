# Factual Geometry Diagnostic — Results Report

**Dataset:** Pilot matcher evaluation (`s3://facttrace-matcher-testset-us-east-1/pilot/mutation/`): **5,748** source claims with both Consensus (`surface` = `min`, `context` = `ctx`) and Conflict variants (**22,532** unique texts).  
**Model & fingerprint:** `microsoft/harrier-oss-v1-0.6b` (`1024-d`, `bfloat16` → `float32`) and production `services/cpu/fingerprint/pca_itq_params.npz` (`256-bit`, read-only).  
**Metric:** Factual gap `g(t) = r*(t) - r_in(t)` where `r_in` = distance to furthest valid paraphrase and `r*` = distance to nearest factual contradiction. `g > 0` = separable.

---

## Executive Takeaways

1. **The 256-bit PCA-ITQ fingerprint is NOT the bottleneck.** Binarizing raw 1024-d Harrier to 256 bits changes the overall separable rate by **-0.4 percentage points** (`30.3% → 29.9%`) and mean gap by **-0.0009**.
2. **The failure is in raw Harrier's treatment of context vs. facts.** Surface paraphrases are mostly separable (**71–75%**), but context-enriched paraphrases (`ctx`) sit far from the source (mean `r_in = 0.165` vs `0.015` for surface), collapsing separability to **16–18%**.
3. **Number and Direction contradictions are the hardest traps** (`19–23%` separable), while **Attribution and Significance** are easiest (`35–39%`).
4. **Verification-aware prompting helps substantially without retraining.** Switching from raw strings to a contradiction-sensitive instruction prefix lifts 256-bit separability from **29.9% → 44.4%** overall (**71.9% → 84.7%** on surface, **16.0% → 30.9%** on context).

---

## 1. Probe 1 — Multi-Stage Factual Gap (5,748 groups)

![Probe 1 and Probe 4 summary](../results/harrier/summary_plot.png)

| Stage | Subset | N | Sep Rate (`g>0`) | Mean `r_in` | Mean `r*` | Mean `g(t)` | Median `g(t)` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Raw Harrier `1024-d` | all | 5,748 | **30.3%** | 0.1277 | 0.0683 | -0.0594 | -0.0340 |
| Raw Harrier `1024-d` | surface | 3,938 | **71.0%** | 0.0146 | 0.0664 | +0.0518 | +0.0146 |
| Raw Harrier `1024-d` | context | 4,308 | **16.7%** | 0.1652 | 0.0691 | -0.0961 | -0.0941 |
| PCA-ITQ `256-d` cont | all | 5,748 | **32.3%** | 0.2108 | 0.1168 | -0.0940 | -0.0479 |
| PCA-ITQ `256-bit` bin | all | 5,748 | **29.9%** | 0.1848 | 0.1245 | -0.0603 | -0.0430 |
| PCA-ITQ `256-bit` bin | surface | 3,938 | **71.9%** | 0.0594 | 0.1229 | +0.0635 | +0.0391 |
| PCA-ITQ `256-bit` bin | context | 4,308 | **16.0%** | 0.2258 | 0.1246 | -0.1012 | -0.1055 |

- **Failure modes (256-bit):** `1,720` separable, `1,938` separation traps (contradiction lands too close), `1,408` cohesion failures (context paraphrase drifts too far), `682` both.
- **Claim length:** Short (`<25` tokens, `32.1%` sep) is slightly easier than medium (`25–39`, `23.3%`) and multi-slot (`40–80`, `22.3%`).

---

## 2. Conflict Types & Subspace Diagnostics (Probe 1 + Probe 3)

![Conflict types and Probe 3 subspace energy](../results/harrier/conflict_and_subspace.png)

**Probe 3 (50,000-vector corpus PCA; top 256 PCs retain `76.81%` of corpus variance):**
- **Energy split:** `56–71%` of factual-mutation difference energy already sits in the retained PCs `1–256` (and production `W` captures the same share). Only **Number** (`43.7%` tail) and **surface paraphrases** (`42.4%` tail) put >40% in the dropped tail `257–1024`.
- **Context vs. Fact angle (6,601 pairs):** Mean angle between `v_ctx = φ(x_ctx) - φ(t)` and `v_mut = φ(x_mut) - φ(t)` is **49.1°** (`cos = 0.565`, median **37.5°**). Context shifts and factual mutations are **not orthogonal** — they share a large common component, which is why context paraphrases invade the contradiction zone.

---

## 3. Probe 4 — Instruction-Prefix Ablation (5,748 groups)

| Condition | Mode | Raw `1024-d` Sep (all) | `256-bit` Sep (all) | `256-bit` Sep (surface) | `256-bit` Sep (context) | `256-bit` Mean `g` |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `raw_baseline` (production) | sym | 30.3% | 29.9% | 71.9% | 16.0% | -0.0603 |
| `matcher_target_prompt_sym` | sym | 31.3% | 31.4% | 74.4% | 17.4% | -0.0459 |
| `matcher_target_prompt_asym` | asym | 30.8% | 31.4% | 72.8% | 16.8% | -0.0279 |
| `factual_equivalence_strict` | sym | 42.1% | 42.9% | 84.4% | 29.1% | -0.0099 |
| `contradiction_sensitive` | sym | **43.6%** | **44.4%** | **84.7%** | **30.9%** | **-0.0069** |

- The current matcher retrieval prompt barely moves the gap (`+1.5 pp`).
- Verification-aware prompts (`factual_equivalence_strict`, `contradiction_sensitive`) cut context cohesion radius `r_in` nearly in half (`0.165 → 0.083–0.099` raw) while keeping `r*` stable, adding **+13–14.5 pp** to 256-bit separability.
- *Caveat:* These two prompts are hand-written and unvalidated on Step-1 retrieval recall; symmetric prompting also requires re-embedding stored references.

---

## 4. Probe 2 — Gradual Mutation Walk (3 illustrative hand-written walks)

Aligning study-context slots (`population → measurement → time_window → comparator`) while locking a factual contradiction:
- **Number (`WALK-NUM-01`):** crosses inside `r_in (all)` at **step 1** (`population`) in all 3 stages; final `256-bit` distance `0.039` vs `r_in = 0.145`.
- **Direction (`WALK-DIR-02`):** crosses inside `r_in (all)` at **step 2** (`measurement`) in all 3 stages; final `256-bit` distance `0.031` vs `r_in = 0.121`.
- **Significance (`WALK-SIG-03`):** never crosses in `1024-d` or `256-d` continuous, but **crosses at step 3** (`time_window`) in `256-bit` binary.

---

## 5. Embedding Space View (400 random pilot groups, 1,584 claims)

![Harrier embedding space](../results/harrier/embedding_space.png)

- **PCA (left):** Top 2 PCs capture only `8.3%` of variance (`5.4% + 2.9%`); global linear projection is uninformative.
- **t-SNE (right, cosine):** Claims cluster tightly by source topic, with paraphrases and contradictions interleaved inside each cluster — visually confirming that factual contradictions sit in the same local neighborhood as valid paraphrases.

---

## Caveat & Next Steps

- **Encoder parity:** Local `bfloat16` on Tesla T4 matched stored `embeddings.npy` at median cosine `0.99993` (`0.34%` per-bit flip rate across 256 bits, all on `|(X-c)@W| ≈ 0.0003` boundary bits). Production `PCAITQ` on stored vectors matched `fingerprints.csv` `200/200` (`100%`).
- **Next:** (1) Run `transforms.py` (ABTT / Whitening / Dual-Subspace) to test whether unsupervised linear transforms beat the `29.9%` baseline without re-embedding; (2) test `contradiction_sensitive` prompt on Step-1 retrieval recall against the 1.2M index before considering a prompt change.
