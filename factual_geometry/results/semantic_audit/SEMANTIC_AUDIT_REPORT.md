# Semantic audit: prompted product/linf/r4

Frozen Harrier, no SGD. The product bases were refit on the v1 train folds (`fit_excluded` papers left out) and checked against the published geometry run before anything else was scored. A higher continuous score is more paraphrase-like (`-L∞`). On triplets and collisions, a larger distance is the contradiction.

Parity: continuous all 0.866 (published 0.866), context vs min 0.754 (0.754), 4-bit 0.842 / balance 0.445, 1-bit 0.724 / balance 0.999.

## Scorecard

| slice | cosine | r4 cont | r4 4-bit | r2 cont | r8 cont | raw r4 |
|---|---:|---:|---:|---:|---:|---:|
| all | 0.636 | 0.866 | 0.842 | 0.857 | 0.859 | 0.766 |
| surface | 0.907 | 0.956 | 0.939 | 0.942 | 0.962 | 0.946 |
| context | 0.388 | 0.782 | 0.750 | 0.776 | 0.760 | 0.593 |
| matched_min | 0.814 | 0.933 | 0.911 | 0.916 | 0.940 | 0.902 |
| matched_ctx | 0.597 | 0.807 | 0.780 | 0.799 | 0.795 | 0.661 |
| surface_vs_ctx | 0.995 | 0.978 | 0.967 | 0.968 | 0.983 | 0.988 |
| context_vs_min | 0.140 | 0.754 | 0.718 | 0.751 | 0.721 | 0.519 |
| Number | 0.631 | 0.801 | 0.769 | 0.755 | 0.838 | 0.626 |
| Direction | 0.766 | 0.963 | 0.964 | 0.957 | 0.964 | 0.875 |
| Significance | 0.786 | 0.958 | 0.954 | 0.959 | 0.960 | 0.800 |
| Scope | 0.579 | 0.650 | 0.627 | 0.615 | 0.664 | 0.625 |
| Causal wording | 0.575 | 0.871 | 0.842 | 0.876 | 0.824 | 0.758 |
| Certainty | 0.482 | 0.847 | 0.776 | 0.866 | 0.791 | 0.747 |
| Attribution | 0.642 | 0.995 | 0.987 | 0.996 | 0.990 | 0.950 |
| cos>0.99 | 0.752 | 0.930 | 0.893 | 0.910 | 0.935 | 0.884 |
| cos>0.97 | 0.777 | 0.932 | 0.907 | 0.915 | 0.937 | 0.890 |

Train minus out-of-fold AUC for prompted `product/linf/r4`:

| slice | cont train | cont OOF | gap | 4-bit train | 4-bit OOF | gap |
|---|---:|---:|---:|---:|---:|---:|
| all | 0.883 | 0.866 | 0.017 | 0.860 | 0.842 | 0.019 |
| surface_vs_ctx | 0.980 | 0.978 | 0.001 | 0.970 | 0.967 | 0.003 |
| context_vs_min | 0.780 | 0.754 | 0.026 | 0.744 | 0.718 | 0.027 |
| Number | 0.825 | 0.801 | 0.024 | 0.793 | 0.769 | 0.024 |
| Certainty | 0.872 | 0.847 | 0.025 | 0.813 | 0.776 | 0.037 |
| Scope | 0.676 | 0.650 | 0.026 | 0.655 | 0.627 | 0.027 |

## 1-bit balance

1-bit varies the train shift and then runs fresh ITQ. 4-bit varies only the train bin edges. The two factors are not crossed.

| method | family | center | clip | AUC | sep | balance hi | cos>0.99 | X/6 | pair-6 margin | pair 4 |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| product/linf/r4 | 1bit | none | n/a | 0.724 | 0.448 | 0.999 | 0.724 | 6 | 0.200 | 0.600 |
| product/linf/r4 | 1bit | mean | n/a | 0.750 | 0.514 | 0.554 | 0.780 | 5 | -0.200 | 0.600 |
| product/linf/r4 | 1bit | median | n/a | 0.750 | 0.507 | 0.600 | 0.775 | 5 | 0.400 | 0.800 |
| product/linf/r4 | 4bit | none | none | 0.842 | 0.754 | 0.445 | 0.893 | 6 | 0.429 | 1.830 |
| product/linf/r4 | 4bit | none | p1-p99 | 0.856 | 0.785 | 0.315 | 0.929 | 6 | 1.516 | 3.857 |
| product/linf/r4 | 4bit | none | p0.5-p99.5 | 0.856 | 0.781 | 0.341 | 0.920 | 6 | 0.946 | 3.456 |
| product/linf/r8 | 1bit | none | n/a | 0.734 | 0.478 | 1.000 | 0.774 | 4 | -0.200 | 0.400 |
| product/linf/r8 | 1bit | mean | n/a | 0.760 | 0.546 | 0.540 | 0.796 | 5 | 0.200 | 1.400 |
| product/linf/r8 | 1bit | median | n/a | 0.753 | 0.539 | 0.607 | 0.791 | 5 | 0.600 | 0.600 |
| product/linf/r8 | 4bit | none | none | 0.835 | 0.744 | 0.445 | 0.899 | 6 | 1.022 | 2.395 |
| product/linf/r8 | 4bit | none | p1-p99 | 0.841 | 0.756 | 0.315 | 0.930 | 6 | 3.077 | 4.605 |
| product/linf/r8 | 4bit | none | p0.5-p99.5 | 0.841 | 0.754 | 0.341 | 0.930 | 6 | 2.638 | 4.206 |

Train coordinates sit off zero: median |mean| 0.350, median raw sign-on rate 0.551, fraction of coordinates with sign-on rate above 0.99 0.021. Uncentered 1-bit ITQ balance hi 0.999; mean-center 0.554; median-center 0.600. The collapsed bit is the uncentered sign split. Median-centering before ITQ is enough to bring the on-rate back; this is not a bug in the bin helper. 4-bit unclipped AUC 0.842 (X/6 6, pair-6 margin 0.429); p1–p99 AUC 0.856 (X/6 6, margin 1.516). Median (max−p99) / (p99−p50) is 0.84, so the outer percentile is where a few coordinates run away.

## Collisions

Continuous L∞ X/6 = 6/6, pair-6 margin 0.350, pair 4 distance 0.848. 4-bit uniform X/6 = 6/6, margin 0.429.

| pair | tag | winner | Number | Direction | Significance | Scope | Causal wording | Certainty | Attribution | L∞ |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | numeric | Number | 0.610 | 0.183 | 0.203 | 0.262 | 0.169 | 0.207 | 0.168 | 0.610 |
| 2 | numeric | Number | 1.015 | 0.169 | 0.081 | 0.609 | 0.315 | 0.279 | 0.342 | 1.015 |
| 3 | numeric | Number | 0.406 | 0.081 | 0.225 | 0.090 | 0.203 | 0.320 | 0.118 | 0.406 |
| 4 | entity_swap | Number | 0.848 | 0.043 | 0.035 | 0.105 | 0.121 | 0.075 | 0.065 | 0.848 |
| 5 | numeric | Number | 2.660 | 0.178 | 0.431 | 0.349 | 0.340 | 0.500 | 0.224 | 2.660 |
| 6 | trivial | Certainty | 0.047 | 0.029 | 0.042 | 0.040 | 0.033 | 0.056 | 0.052 | 0.056 |
| 7 | numeric | Number | 2.376 | 0.215 | 0.224 | 0.554 | 0.514 | 0.449 | 0.167 | 2.376 |
| 8 | trivial | Number | 0.264 | 0.141 | 0.169 | 0.152 | 0.067 | 0.114 | 0.109 | 0.264 |
| 9 | trivial | Attribution | 0.069 | 0.111 | 0.058 | 0.077 | 0.091 | 0.089 | 0.126 | 0.126 |

Largest consensus distances and smallest conflict distances (out of fold):

| kind | rank | subset | channel | distance | cosine | source | candidate |
|---|---:|---|---|---:|---:|---|---|
| consensus_fp | 1 | context | Certainty | 4.711 | 0.874 | The possible change in the biomechanical properties of the bone-cage from soft tissue fragments may be a limitation of the model. | A limitation of the finite element model of PLIF with an autologous bone-cage is that the soft tissue fragments frequently present in autog… |
| consensus_fp | 2 | surface | Direction | 4.476 | 0.877 | The expression of the NOTCH3 downstream target gene Hes-1 was unregulated in MUC4/Y overexpression cells. | The expression of the NOTCH3 downstream target gene Hes-1 was up-regulated in cells overexpressing MUC4/Y. |
| consensus_fp | 3 | context | Direction | 4.274 | 0.786 | The scores of parents were generally lower than those of their children for Psychosocial Health Summary (mean 70.3 vs 79.1; p = 0.015). | In a cohort of 60 Middle Eastern children with beta-thalassemia and their parents, the children's self-report scores on the PedsQL 4.0 Psyc… |
| consensus_fp | 4 | context | Direction | 4.240 | 0.806 | However, the mean pain intensity was significantly lower in the intervention group than in the placebo group at the end of the sixth week (… | At the end of the sixth week (T3), the Vaseline placebo group exhibited significantly higher mean knee pain intensity (VAS) than the group … |
| consensus_fp | 5 | context | Scope | 4.191 | 0.838 | In 1 study, bacteria was identified as a possible source of inflammation. | Bacteria were identified as a potential origin of inflammation by only 1 of the 53 studies that this systematic review of inflammation in h… |
| consensus_fp | 6 | context | Causal wording | 4.148 | 0.780 | The uncertainty in the estimates limits strong conclusions about peripherally expressed BMI SNPs and TRD. | Although uncertainty in the estimates constrains firm conclusions, a positive effect of BMI on treatment-resistant depression (TRD) was ind… |
| consensus_fp | 7 | context | Attribution | 4.044 | 0.760 | CLAMP FP entities include generic terms as well, such as "disorder" and "symptoms". | Generic terms, for example "disorder" and "symptoms", are among the false positive entities that CLAMP version 1.6.1 predicted, relative to… |
| consensus_fp | 8 | context | Direction | 3.929 | 0.857 | When each marker was considered individually, a higher average frequency difference was observed between the continents for NFKB1 (17 %). | When the four markers were examined one by one, the NFKB1 (rs28362491) polymorphism had the smallest average allelic frequency difference b… |
| conflict_miss | 1 | Number | Number | 0.047 | 1.000 | Specific data for amplification from the NF54-derived, 3D7 genome shows that dc8-2 amplifies two DC8-like group B genes that contain a char… | Specific data for amplification from the NF54-derived, 3D7 genome shows that dc8-2 amplifies two DC8-like group B genes that contain a char… |
| conflict_miss | 2 | Scope | Number | 0.103 | 0.999 | The authors described the successful establishment of an initial series of 223 hiPSC lines, derived from 15 patients affected by 8 differen… | The authors described the successful establishment of an initial series of 223 hiPSC lines, derived from 15 patients affected by 8 differen… |
| conflict_miss | 3 | Number | Scope | 0.131 | 0.993 | The existence of the sodium adduct of glucose-di-octanoate (m/z 455.261) confirms the formation of sugar-di-octanoates. | The existence of the sodium adduct of glucose-di-octanoate (m/z 455.216) confirms the formation of sugar-di-octanoates. |
| conflict_miss | 4 | Number | Number | 0.132 | 1.000 | The final two-factor model for the Behavior Change CFA, with correlated errors permitted between items regarding likelihood to make changes… | The final two-factor model for the Behavior Change CFA, with correlated errors permitted between items regarding likelihood to make changes… |
| conflict_miss | 5 | Number | Number | 0.141 | 0.999 | The authors did not observe that OR estimates were larger when blood was collected closer to diagnosis (within 5 years: OR ~ 1.01, 0.98, 1.… | The authors did not observe that OR estimates were larger when blood was collected closer to diagnosis (within 5 years: OR ~ 1.01, 0.98, 1.… |
| conflict_miss | 6 | Scope | Attribution | 0.153 | 0.986 | Sternal deformities (pectus excavatum and pectus carinatum) were seen in 54% of patients with PTPN11 pathogenic variants. | Sternal deformities (pectus excavatum and pectus carinatum) were seen in 54% of male patients with PTPN11 pathogenic variants. |
| conflict_miss | 7 | Scope | Causal wording | 0.155 | 0.996 | More than 5 uORFs were found in the testis-enriched 5′-UTRs of Proca1 in 197 testis-enriched novel exons. | More than 5 uORFs were found in the testis-enriched 5′-UTRs of Proca1 in 197 testis-enriched annotated exons. |
| conflict_miss | 8 | Scope | Number | 0.160 | 0.998 | Of the peaks identified for H3K4me3, 5599 (52%) intersected with annotated genes or their proximal promoters (here defined as regions locat… | Of the peaks identified for H3K4me3, 5599 (52%) intersected with annotated genes or their proximal promoters (here defined as regions locat… |

## FOF-Bench

Stage-1 references, not refit: prompted cosine AUC 0.00183275, FOF-80M AUC 0.3236655. Correct triplet means `d(anchor, positive) < d(anchor, negative)`.

| method | source | accuracy | AUC |
|---|---|---:|---:|
| product/linf/r4 | all | 0.052 | 0.071 |
| product/linf/r4 | arxiv | 0.053 | 0.061 |
| product/linf/r4 | pubmed | 0.051 | 0.060 |
| product/linf/r8 | all | 0.048 | 0.065 |
| product/linf/r8 | arxiv | 0.049 | 0.057 |
| product/linf/r8 | pubmed | 0.047 | 0.059 |
| cpca/balanced/d32 | all | 0.034 | 0.051 |
| cpca/balanced/d32 | arxiv | 0.035 | 0.046 |
| cpca/balanced/d32 | pubmed | 0.032 | 0.040 |
| fisher/balanced/cons/d32 | all | 0.028 | 0.041 |
| fisher/balanced/cons/d32 | arxiv | 0.028 | 0.038 |
| fisher/balanced/cons/d32 | pubmed | 0.028 | 0.036 |
| cosine/1024 | all | 0.001 | 0.002 |
| cosine/1024 | arxiv | 0.002 | 0.001 |
| cosine/1024 | pubmed | 0.000 | 0.000 |

Mean per-channel AUC and how often that channel wins L∞ on the negative:

| channel | AUC | firing |
|---|---:|---:|
| Number | 0.124 | 0.195 |
| Direction | 0.105 | 0.112 |
| Significance | 0.060 | 0.023 |
| Scope | 0.045 | 0.165 |
| Causal wording | 0.031 | 0.060 |
| Certainty | 0.049 | 0.124 |
| Attribution | 0.171 | 0.321 |

- **success** (arxiv, margin 2.794, winner Number, tokens 55/181/55). Positive distances: Number 1.121, Direction 0.753, Significance 0.744, Scope 1.237, Causal wording 0.933, Certainty 1.171, Attribution 0.626. Negative: Number 4.059, Direction 0.662, Significance 0.447, Scope 1.401, Causal wording 0.535, Certainty 0.466, Attribution 1.118. Anchor: We critically revisit the various attempts to prove one eighth law in 2D turbulence and reconcile them. Herein, the one-eight law has been …
- **success** (pubmed, margin 2.300, winner Number, tokens 94/367/94). Positive distances: Number 0.841, Direction 0.295, Significance 0.699, Scope 0.665, Causal wording 0.406, Certainty 0.727, Attribution 1.084. Negative: Number 3.389, Direction 0.051, Significance 0.112, Scope 0.628, Causal wording 0.134, Certainty 0.291, Attribution 0.242. Anchor: As a proof-of-principle study, a multiple reaction monitoring (MRM) assay was developed for quantitation of proteotypic peptides, represent…
- **success** (arxiv, margin 1.978, winner Direction, tokens 56/137/56). Positive distances: Number 0.666, Direction 0.588, Significance 0.668, Scope 0.980, Causal wording 0.650, Certainty 0.722, Attribution 0.462. Negative: Number 0.232, Direction 2.958, Significance 1.483, Scope 0.258, Causal wording 0.415, Certainty 0.742, Attribution 0.780. Anchor: We analyze the role played by the Polyakov loop in the description of the chiral phase transition within the framework of nonlocal SU(3) ch…
- **success** (arxiv, margin 1.914, winner Number, tokens 128/245/128). Positive distances: Number 0.533, Direction 0.601, Significance 0.758, Scope 1.083, Causal wording 0.580, Certainty 0.731, Attribution 0.426. Negative: Number 2.996, Direction 0.270, Significance 0.408, Scope 0.724, Causal wording 0.390, Certainty 0.683, Attribution 0.768. Anchor: We have analyzed the phase space distribution of a sample of about 900 non--kinematically selected low metallicity stars in the solar vicin…
- **success** (arxiv, margin 1.809, winner Number, tokens 68/167/68). Positive distances: Number 0.549, Direction 0.514, Significance 0.603, Scope 0.535, Causal wording 0.765, Certainty 0.288, Attribution 0.362. Negative: Number 2.574, Direction 0.130, Significance 0.117, Scope 0.451, Causal wording 0.165, Certainty 0.280, Attribution 0.489. Anchor: We consider wave equations in three space dimensions, and obtain new weighted $L^\infty$-$L^\infty$ estimates for a tangential derivative t…
- **error** (pubmed, margin -0.001, winner Number, tokens 152/786/152). Positive distances: Number 0.950, Direction 0.329, Significance 0.391, Scope 0.840, Causal wording 0.384, Certainty 0.927, Attribution 0.721. Negative: Number 0.975, Direction 0.082, Significance 0.161, Scope 0.134, Causal wording 0.132, Certainty 0.181, Attribution 0.131. Anchor: Chaperonins are absolutely required for the folding of a subset of proteins in the cell. An earlier proteome-wide analysis of Escherichia c…
- **error** (arxiv, margin -0.002, winner Scope, tokens 219/738/216). Positive distances: Number 0.704, Direction 0.266, Significance 0.650, Scope 0.846, Causal wording 0.668, Certainty 0.766, Attribution 0.956. Negative: Number 0.227, Direction 0.180, Significance 0.201, Scope 0.956, Causal wording 0.302, Certainty 0.465, Attribution 0.713. Anchor: We describe a subgrid model for including galaxies into hydrodynamical cosmological simulations of galaxy cluster evolution. Each galaxy co…
- **error** (arxiv, margin -0.002, winner Direction, tokens 207/699/207). Positive distances: Number 0.516, Direction 0.781, Significance 0.875, Scope 1.060, Causal wording 0.427, Certainty 0.955, Attribution 0.311. Negative: Number 0.154, Direction 1.087, Significance 0.526, Scope 0.323, Causal wording 0.438, Certainty 0.486, Attribution 0.530. Anchor: Positive frequency Wightman function, vacuum expectation values of the field square and the energy-momentum tensor induced by a Z_{2}-symme…
- **error** (pubmed, margin -0.009, winner Number, tokens 206/684/206). Positive distances: Number 0.343, Direction 0.244, Significance 0.245, Scope 0.614, Causal wording 0.476, Certainty 1.037, Attribution 0.418. Negative: Number 1.028, Direction 0.039, Significance 0.030, Scope 0.083, Causal wording 0.060, Certainty 0.091, Attribution 0.049. Anchor: Proteomics can bring breakthroughs in the study of traditional Chinese medicine (TCM). Yin-Chen-Hao-Tang (YCHT), a famous TCM formulae, has…
- **error** (arxiv, margin -0.010, winner Number, tokens 90/427/90). Positive distances: Number 0.487, Direction 0.639, Significance 0.719, Scope 1.137, Causal wording 0.515, Certainty 0.545, Attribution 0.337. Negative: Number 1.127, Direction 0.268, Significance 0.152, Scope 0.247, Causal wording 0.170, Certainty 0.201, Attribution 0.503. Anchor: We propose a physical implementation of the quantum NAND tree evaluation algorithm. Our approach, based on continuous time quantum walks, u…

## Real neighbors

- `same_paper_candidates` n=16629 p10 38.000 p50 54.000 p90 59.000
- `same_paper_sampled` n=200 p10 40.900 p50 54.000 p90 59.000
- `cross_paper_nn` n=832 p10 51.000 p50 65.000 p90 74.000
- `cross_paper_sampled` n=200 p10 51.000 p50 57.000 p90 60.000
- `same_paper_distance` n=200 p10 1.034 p50 2.268 p90 3.746, fraction above the 80% conflict-recall threshold 0.850, above 90% 0.940
- `cross_paper_distance` n=200 p10 1.582 p50 2.384 p90 3.727, fraction above the 80% conflict-recall threshold 0.975, above 90% 1.000
- `pilot_conflict_distance` n=8549 p10 0.898 p50 2.372 p90 4.711
- `pilot_consensus_distance` n=8246 p10 0.293 p50 0.839 p90 1.674

| split | band | Hamming | channel | distance | cosine | doi | text a | text b |
|---|---|---:|---|---:|---:|---|---|---|
| same_paper | in_band | 54 | Number | 5.364 | 0.845 | 10.1186/s13027-018-0176- | The authors found HPV-16 and 18 to be associated with 87% of the total CC tissue samples in the authors' study. | Together the three most-common HPV genotypes (HPV-16, 18 and 45) were found in over 90% of the authors' samples. |
| same_paper | in_band | 57 | Certainty | 0.985 | 0.784 | 10.1186/s40580-022-00327 | The luminescent solar diffuser (LSD) spectrally converts the impinging light into more photosynthetically effective light. | Photon management through spectral conversion materials improves the quality of light reaching the microalgae, thus altering their photosyn… |
| same_paper | in_band | 42 | Number | 0.968 | 0.847 | 10.1186/s41232-018-0061- | Implantation of agarose and MSCs into the articular cartilage defect of rabbit resulted in positive staining for type II collagen and prote… | Implantation of MSCs seeded on cross-linking gelatin into the osteochondral defect of rabbits provides the repair for the affected area. |
| same_paper | in_band | 60 | Number | 0.967 | 0.741 | 10.1186/s13046-020-01639 | The inhibitory effect of melatonin on PDK improves the sensitivity of tumor cells to chemoradiotherapy. | Inhibition of pyruvate dehydrogenase kinase increases oxygen consumption of tumor cells. |
| same_paper | in_band | 56 | Direction | 1.019 | 0.891 | 10.1186/s13071-016-1328- | Social mobilization through the use of radio stations and community information systems contributed to the success of the hang-up campaign … | Social mobilization through the use of radio stations and community information systems made information readily available to community mem… |
| cross_paper | in_band | 53 | Causal wording | 1.013 | 0.728 | 10.1186/s11658-021-00305 | The increased acetylation of β-catenin benefits the gene transcription mediated by FOXP1. | Creb1 phosphorylation is enhanced by shear stress loading or stimulation of Wnt/β-catenin signaling. |
| cross_paper | in_band | 54 | Direction | 5.533 | 0.583 | 10.1186/s40001-018-0317- | Pre-miR-122 cannot bind to the HCV 5′-UTR. | hnRNPL positively affects the biogenesis of some circRNAs. |
| cross_paper | in_band | 58 | Scope | 5.737 | 0.588 | 10.1186/1471-2164-11-257 | H3K9ac activity is confined to TSSs. | LncRNAs produced by pseudogenes have similar base sequences to parental gene transcripts. |
| cross_paper | in_band | 60 | Scope | 5.563 | 0.678 | 10.1186/1471-2164-11-257 | H3K9ac activity is confined to TSSs. | The T4 primase has a TOPRIM fold. |
| cross_paper | in_band | 43 | Scope | 5.723 | 0.698 | 10.1186/1471-2164-11-257 | H3K9ac activity is confined to TSSs. | Tip60 enrichment correlates with H3K27ac levels and chromatin accessibility (DHS sites). |

## Lexical shortcuts

TF-IDF uses `|tf(a) − tf(b)|` times a train-only idf. Trigger n-grams are the top 10 coefficients on that outer train fold. Edit distance is capped at 120 characters.

| slice | subset | n_pos | n_neg | TF-IDF | axis | product r4 | surface |
|---|---|---:|---:|---:|---:|---:|---:|
| Number | all | 1148 | 1246 | 0.970 | 0.908 | 0.801 | 0.746 |
| Number | trigger_present | 185 | 196 | 0.954 | 0.863 | 0.776 | 0.709 |
| Number | trigger_absent | 573 | 621 | 0.970 | 0.916 | 0.799 | 0.770 |
| Direction | all | 936 | 1082 | 0.913 | 0.973 | 0.963 | 0.818 |
| Direction | trigger_present | 248 | 272 | 0.915 | 0.981 | 0.976 | 0.777 |
| Direction | trigger_absent | 305 | 368 | 0.896 | 0.969 | 0.960 | 0.830 |
| Significance | all | 1303 | 1235 | 0.974 | 0.966 | 0.958 | 0.672 |
| Significance | trigger_present | 471 | 561 | 0.961 | 0.966 | 0.957 | 0.719 |
| Significance | trigger_absent | 67 | 65 | 0.889 | 0.830 | 0.809 | 0.603 |
| Scope | all | 1196 | 1266 | 0.926 | 0.697 | 0.651 | 0.821 |
| Scope | trigger_present | 334 | 335 | 0.915 | 0.766 | 0.750 | 0.770 |
| Scope | trigger_absent | 368 | 402 | 0.930 | 0.713 | 0.630 | 0.838 |
| Causal wording | all | 1289 | 1258 | 0.948 | 0.935 | 0.871 | 0.676 |
| Causal wording | trigger_present | 530 | 596 | 0.938 | 0.930 | 0.859 | 0.699 |
| Causal wording | trigger_absent | 102 | 101 | 0.883 | 0.842 | 0.861 | 0.527 |
| Certainty | all | 1208 | 1236 | 0.984 | 0.940 | 0.847 | 0.815 |
| Certainty | trigger_present | 155 | 202 | 0.989 | 0.914 | 0.752 | 0.847 |
| Certainty | trigger_absent | 169 | 164 | 0.918 | 0.839 | 0.767 | 0.838 |
| Attribution | all | 1166 | 1226 | 1.000 | 0.999 | 0.995 | 0.909 |
| Attribution | trigger_present | 649 | 843 | 1.000 | 0.999 | 0.993 | 0.908 |
| Attribution | trigger_absent | 8 | 8 | 1.000 | 1.000 | 0.984 | 0.828 |
| context_vs_min | all | 2926 | 2926 | 0.999 | 0.519 | 0.754 | 0.857 |
| context_vs_min | trigger_present | 681 | 681 | 0.997 | 0.585 | 0.655 | 0.786 |
| context_vs_min | trigger_absent | 51 | 51 | 0.992 | 0.616 | 0.819 | 0.888 |
| surface_vs_ctx | all | 2969 | 2969 | 0.998 | 0.995 | 0.979 | 0.713 |
| surface_vs_ctx | trigger_present | 1120 | 1120 | 0.998 | 0.995 | 0.980 | 0.725 |
| surface_vs_ctx | trigger_absent | 76 | 76 | 0.983 | 0.960 | 0.964 | 0.729 |

Top TF-IDF-diff n-grams (mean |weight| across folds) and the n-grams that track the linear axis:

- **Number** TF-IDF: `showed` (0.394), `3` (0.349), `5` (0.317), `2` (0.315), `three` (0.314), `70` (0.295), `41` (0.293), `8` (0.293)
  axis correlation: `the` (0.212), `4` (0.200), `of` (0.197), `in` (0.196), `3` (0.194), `7` (0.193), `6` (0.193), `8` (0.186)
- **Direction** TF-IDF: `showed` (0.450), `was` (0.408), `less` (0.393), `lower` (0.344), `following` (0.319), `to` (0.317), `lowest` (0.308), `not` (0.307)
  axis correlation: `lower` (0.194), `less` (0.188), `lowest` (0.162), `more` (0.146), `worse` (0.137), `the lowest` (0.129), `poorly` (0.122), `decreased` (0.121)
- **Significance** TF-IDF: `not` (0.654), `not significantly` (0.587), `non significant` (0.410), `no significant` (0.410), `non significantly` (0.401), `05` (0.398), `0 05` (0.349), `non` (0.343)
  axis correlation: `not` (0.569), `not significantly` (0.501), `05` (0.362), `no significant` (0.360), `0 05` (0.359), `was not` (0.356), `no` (0.320), `was significantly` (0.262)
- **Scope** TF-IDF: `some` (0.460), `showed` (0.430), `only` (0.418), `was` (0.395), `all` (0.374), `following` (0.356), `found` (0.334), `were` (0.334)
  axis correlation: `the` (0.299), `of` (0.280), `only` (0.272), `in` (0.263), `and` (0.235), `all` (0.221), `some` (0.203), `a` (0.173)
- **Causal wording** TF-IDF: `associated` (0.473), `with` (0.471), `associated with` (0.444), `showed` (0.438), `linked` (0.408), `caused` (0.394), `found` (0.310), `linked with` (0.288)
  axis correlation: `associated` (0.494), `associated with` (0.487), `with` (0.344), `association` (0.259), `be associated` (0.235), `effect` (0.210), `correlated` (0.210), `is associated` (0.196)
- **Certainty** TF-IDF: `may` (0.870), `appeared to` (0.706), `appeared` (0.702), `likely` (0.567), `apparently` (0.418), `possibly` (0.312), `seemed` (0.303), `appears` (0.295)
  axis correlation: `appeared` (0.436), `appeared to` (0.428), `may` (0.398), `be` (0.320), `to be` (0.255), `may have` (0.235), `may be` (0.223), `have been` (0.199)
- **Attribution** TF-IDF: `citation` (0.525), `previous` (0.469), `previous studies` (0.339), `showed` (0.290), `studies citation` (0.272), `reported that` (0.265), `citation reported` (0.265), `studies` (0.263)
  axis correlation: `citation` (0.900), `previous` (0.892), `previous studies` (0.892), `studies citation` (0.887), `citation reported` (0.885), `reported that` (0.876), `studies` (0.858), `reported` (0.820)

## Go / No-Go

**MIXED.** Gates (FOF AUC≥0.50 and accuracy≥0.45, surface-vs-ctx AUC≥0.95, neighbor mass above the 80% conflict-recall threshold <0.25, trigger-absent product AUC≥0.65 and ≥ TF-IDF+0.05 on at least 5 conflict types): FOF-Bench no, surface_vs_ctx ok, neighbors no, trigger_absent no. FOF AUC 0.071, accuracy 0.052. surface vs ctx 0.978. Neighbor crossing rate 0.975. Trigger-absent types held: 1/6. Mixed. Keep the map only on the gates that passed, and do not treat it as a general factual coordinate until the failed gate is understood.

