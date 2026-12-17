# Factual Geometry Experiments

We are testing whether Harrier embeddings keep factually equivalent claims together and factually contradictory claims apart, and how much of that separation survives the production 256-bit fingerprint.

For a source claim `t`:

- `r_in` is the distance to the furthest valid paraphrase (cohesion).
- `r*` is the distance to the nearest factual contradiction (separation).
- The factual gap is `g = r* - r_in`. Positive means the two groups do not overlap.

Distances are cosine in continuous space and Hamming on the bits. The same claims are scored in three representations: raw 1024-d Harrier, the continuous 256-d PCA-ITQ projection `(x - c) @ W`, and the 256-bit code `((x - c) @ W) > 0`. The production fit in `pca_itq_params.npz` is used read-only.

## Data

Pairs come from the matcher pilot set:

- `s3://facttrace-matcher-testset-us-east-1/pilot/mutation/consensus.csv` — valid paraphrases of a source claim (`ctx` and `min` versions).
- `s3://facttrace-matcher-testset-us-east-1/pilot/mutation/conflict.csv` — contradictions of the same sources, in seven types: number, direction, significance, scope, causal wording, certainty, attribution.

Probe 3 also uses the stored corpus `pilot/scalability/embeddings/embeddings.npy` (about 1.2M Harrier vectors) to fit a full 1024-d PCA. Claims are encoded with `microsoft/harrier-oss-v1-0.6b`.

## Experiments

**Probe 1 — factual gap.** For each source, compute `r_in`, `r*`, and `g` in all three representations. Report the median gap and the fraction of sources with `g < 0`, split by paraphrase type (`ctx` vs `min`), claim length, and contradiction type. This is the main result: where the fingerprint loses factual separation.

**Probe 2 — boundary walk.** Start from a claim that is wrong on one fact and also differs in study context (population, time window, comparator). Align one context slot at a time, keeping the factual error fixed, and record the step where distance to the source drops inside `r_in`. That step is where a false claim becomes indistinguishable from a valid paraphrase.

**Probe 3 — where the signal sits.** Fit PCA on the corpus. For each paraphrase or contradiction, split the energy of the difference vector between the first 256 principal components (what PCA-ITQ keeps) and components 257–1024 (what it drops). Also measure the angle between a context-change vector and a fact-change vector. If fact changes live mostly in the dropped tail, or along the same direction as context changes, the fingerprint cannot separate them.

**Probe 4 — prompt ablation.** Production encodes the raw claim string. Re-encode the same Probe 1 pairs with an instruction prefix (the matcher retrieval prompt, plus stricter factual-equivalence and contradiction prompts) and compare `g`. Symmetric runs prefix every string. One asymmetric run leaves the source raw, matching stored reference vectors, and prefixes only the candidate.

**Transforms.** Unsupervised linear maps on frozen Harrier vectors, scored with the same gap and with Step-1 retrieval recall: remove the top principal components (all-but-the-top), PCA whitening, ZCA whitening, and a 128+128 dual code (128 bits for retrieval, 128 bits from a whitened projection). A candidate can be exported as a drop-in `(c, W)` file. The production `pca_itq_params.npz` is not overwritten.
