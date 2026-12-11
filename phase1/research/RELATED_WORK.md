# Related work (only papers whose text was opened)

Every entry below was read from the linked page (arXiv HTML or PMC full text) during this study.
"Unknown" means the page did not say. Numbers are the papers' own; they are not comparable with ours
unless the split and the entity source (gold vs predicted) match, which is never fully the case.

Columns: dataset, split used, whether gold entities/types are given to the relation step, what the
paper shows that matters here.

## A. Entity-type and mention shortcuts in general relation extraction (prior art for our claim)

These show that the idea "types or names alone explain much of an RE score" is **not new**. Our claim
must therefore be about CTI benchmarks specifically (how they were built, how large the effect is,
and what remains when it is removed), not about the existence of the shortcut.

| Paper | Dataset | Split | Gold entities / types | Finding relevant here |
|---|---|---|---|---|
| Peng et al., "Learning from Context or Names? An Empirical Study on Neural Relation Extraction", EMNLP 2020. [arXiv 2010.01923](https://arxiv.org/html/2010.01923v2) | TACRED (pilot); SemEval-2010 T8, Wiki80, ChemProt, FewRel | unknown (official vs random not stated) | gold mentions; TACRED gold types in the Context+Type setting | BERT on TACRED: context+mention 0.683 micro-F1, only mention 0.466, only type 0.277. Names and types carry much of the signal. |
| Rosenman, Jacovi, Goldberg, "Exposing Shallow Heuristics of Relation Extraction Models with Challenge Data", EMNLP 2020 (short). [arXiv 2010.03656](https://arxiv.org/html/2010.03656v1) | TACRED; challenge set CRE (3,000 sentences) | standard TACRED test; CRE evaluation only | gold pairs and types | Models rely on an "event + type" heuristic: RC-SpanBERT 89.7 acc on CRE positives but 42.5 on negatives. |
| Zhou and Chen, "An Improved Baseline for Sentence-level Relation Extraction", AACL-IJCNLP 2022. [arXiv 2102.01373](https://arxiv.org/html/2102.01373v4) | TACRED, TACREV, Re-TACRED | standard sizes listed (Table 3) | gold names, spans, NER types | Typed entity markers beat entity masking (74.6 vs 60.9 F1, RoBERTa-large, TACRED); still ahead on a test subset with unseen entities. |
| Lyu and Chen, "Relation Classification with Entity Type Restriction", Findings ACL-IJCNLP 2021. [arXiv 2105.08393](https://arxiv.org/html/2105.08393v1) | TACRED | unknown beyond TACRED | gold types ("entity types are known") | Restricting candidate relations by type pair raises F1 (SpanBERT 70.8 -> 75.2); ~89% of a GCN's false positives already satisfy the type restriction. |
| Wang et al., "Should We Rely on Entity Mentions for Relation Extraction? Debiasing ... with Counterfactual Analysis", NAACL 2022. [arXiv 2205.03784](https://arxiv.org/html/2205.03784v1) | TACRED, TACREV, Re-TACRED, SemEval | standard tests plus a "challenging" subset where the entity-implied relation is absent | gold mentions; types optional | An entity-only model gets Hit@1 above 50%; on the challenging subset a debiasing step raises F1-macro 56.4 -> 73.6. |

## B. Train-test overlap and leakage (prior art for our duplicate analysis)

| Paper | Dataset | Split | Gold entities | Finding relevant here |
|---|---|---|---|---|
| Elangovan, He, Verspoor, "Memorization vs. Generalization: Quantifying Data Leakage in NLP Performance Evaluation", EACL 2021. [arXiv 2102.01818](https://arxiv.org/html/2102.01818v1) | AIMed (RE), BC2GM, ChEMU, BC3ACT, SST2 | AIMed random 10-fold vs document-unique folds | protein pair marked | Random folds: train-test unigram similarity 96.95 vs 67.14 for document-unique folds; BioBERT F1 77.9 vs 64.4. Same mechanism as TIRE's random split. |
| Lewis, Stenetorp, Riedel, "Question and Answer Test-Train Overlap in Open-Domain QA Datasets", 2020 (venue not stated on page). [arXiv 2008.02637](https://arxiv.org/html/2008.02637v1) | WebQuestions, TriviaQA, Open NQ | canonical (random) | n/a | Near-duplicate paraphrases in about 30% of test questions; models much weaker on non-repeated ones. Not RE; cited for method. |

## C. CTI relation extraction datasets and systems

| Paper | Dataset | Split | Gold entities at test | Reported RE score | Type-only / majority baseline |
|---|---|---|---|---|---|
| Mouiche and Saad, "Context-aware Entity-Relation Extraction for Threat Intelligence Knowledge Graphs" (CTiKG), arXiv May 2026, no venue stated. [arXiv 2605.15904](https://arxiv.org/html/2605.15904v1) | DNRTI-AUG-STIX2 (7,947 sentences, 19 entity types); same size and type count as the TIRE file we audit, so very likely the same data | 70:15:15; random vs grouped, seed and dedup unknown | unknown | P/R/F1 0.98/0.98/0.98 | none reported |
| Mouiche and Saad, "TIJERE: A Novel Threat Intelligence Joint Extraction Model Based on Analyst Expert Knowledge", arXiv 2026. [arXiv 2605.02041](https://arxiv.org/html/2605.02041v1) | DNRTI-JE (6,592 sentences, 15 relations + noRelation) | 70:15:15; procedure, seed unknown | unknown | RE F1 0.98 (0.44 without the expert features) | none reported |
| Lekssays, Sencar, Yu, "From Text to Actionable Intelligence: Automating STIX Entity and Relationship Extraction" (AZERG), RAID 2025. [arXiv 2507.16576](https://arxiv.org/html/2507.16576v1) | AZERG + AnnoCTRPlus (914 passages, 2,075 relations), manual annotation reviewed by two others | report / campaign / vendor-separated, ~70/30 | unknown (T3/T4 take entity pairs) | T4 (relation type) F1 84.60 | none reported |
| Cheng et al., "CTINexus: Automatic CTI Knowledge Graph Construction Using Large Language Models", Euro S&P 2025. [arXiv 2410.21060](https://arxiv.org/html/2410.21060v2) | 150 reports, open-vocabulary triplets, 3 annotators + arbiter (kappa 0.80 triplet) | not stated for the new dataset | "ground truth inputs" in RQ2/RQ3; types to relation step unknown | relation prediction F1 90.99 (GPT-4, 2-shot) | none reported |
| Wang et al., "Joint Extraction of CTI Entity Relationships Based on a Parallel Ensemble Prediction Model" (SecCti), Sensors 25(16):5193, 2025. [PMC12389821](https://pmc.ncbi.nlm.nih.gov/articles/PMC12389821/) | SecCti, 4,741 sentences (3,690 GPT-4o generated) | 8:1:1; procedure unknown | unknown | micro F1 87.8 | none reported. Dataset not obtained (see DATA_CARDS). |
| Das et al., "A Structured CTI Dataset Using STIX 2.1 Entities and MITRE ATT&CK Mappings", arXiv Jul 2026. [arXiv 2607.23312](https://arxiv.org/html/2607.23312v1) | 150 reports, 5,817 STIX relationships, manual | n/a (dataset paper) | n/a | n/a | n/a. Data "available upon acceptance": not obtainable, so not used. |

Pages that could not be read (so nothing from them is used): the PeerJ article cs-2769 (HTTP 403) and
the Springer chapter 10.1007/978-3-032-01823-6_1 (login redirect), both listed by the TIRE authors.
The AnnoCTR paper (LREC-COLING 2024, per the repository README) was not opened; only its repository and
data were used, so its paper is not summarised here.

## What is new in this study, given the above

1. **Not new:** that RE models exploit entity types and names (section A), or that random splits with
   near-duplicates inflate scores (section B).
2. **New for CTI, as far as the papers above show:** none of the CTI papers in section C reports a
   type-pair-only or majority baseline, says whether gold entities reach the relation step, or checks
   near-duplicates across its split.
3. **Specific to TIRE / DNRTI-AUG-STIX2:** the authors state that relation types were assigned
   automatically from an ontology over entity pairs (CTiKG Sec. 3.3); we show the measurable consequence
   (the label is a deterministic function of the ordered type pair, H(label | type pair) = 0, 0 mixed
   type pairs) and that a lookup table reaches 0.999 accuracy on the authors' notebook split without
   reading the text, at or above the 0.98 F1 the authors report for trained models (different metric, split
   and model, so a like-for-like comparison is not possible).
4. Novelty claims are limited to these three CTI datasets; we did not survey every CTI RE paper.
