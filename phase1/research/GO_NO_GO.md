# Stage 1: go / no-go

**Decision: GO, with a narrowed claim.** The extreme effect (the entity-type pair decides every label) is
specific to TIRE. On the human-annotated AZERG data the type pair is a strong shortcut but leaves a real
problem (a hard subset of 463 of 628 test pairs). On CTINexus (open relation vocabulary) the type pair
explains little. So the study is:

1. a **dataset audit of the two DNRTI-derived files from the same authors** (TIRE's
   `dnrti_aug_stix2_je.json` and TIJERE's `dnrti-je.json`): in both, the label is a function of the
   ordered entity-type pair, which is consistent with automatic assignment from entity types; and the
   random sample-level split in the authors' notebook puts a duplicate or near-duplicate of 44-46% of
   test sentences in training (see the split caveat in section 3); and
2. a **cross-dataset measurement** of how far entity types and near-duplicates explain CTI relation
   scores, with AZERG as the dataset where text has to do real work.

The claim "CTI relation-extraction benchmarks in general measure type lookup" is **not** supported by
these data and is dropped. CTINexus is used descriptively only: its test set has 147 typed pairs and 803
open relation labels, too few and too sparse for a firm conclusion.

All numbers: `python -X utf8 research/stage1_audit.py` (writes `results/stage1.json` and
`results/stage1_tables.md`; deterministic, no model). Data sources, licenses and hashes:
[DATA_CARDS.md](DATA_CARDS.md).

## 1. Baselines on each dataset's published split

| Dataset | Train / test pairs | Majority acc | Type-pair acc [95% CI] | Type-pair macro-F1 | McNemar p vs majority | Hard subset |
|---|---|---|---|---|---|---|
| TIRE (notebook-procedure split, reconstructed) | 46,260 / 7,528 | 0.393 | **0.999** [0.997, 1.000] | 0.998 | < 1e-300 | 0 |
| TIRE (variant-grouped split) | 43,617 / 8,320 | 0.370 | **1.000** [1.000, 1.000] | 1.000 | < 1e-300 | 0 |
| AZERG | 1,645 / 628 | 0.229 | **0.713** [0.635, 0.784] | 0.368 | 7.6e-62 | 463 |
| CTINexus | 1,557 / 147 | 0.007 | 0.143 [0.058, 0.238] | 0.062 | 1.9e-06 | 137 |

CI: 95% bootstrap over test documents. Hard subset: test pairs whose type pair has two or more labels in
train (noRelation counts). The baselines are deterministic, so seeds do not apply.

## 2. How much the ordered type pair decides the label (all data)

| Dataset | Type pairs | Ambiguous | Pairs in ambiguous type pairs | Ceiling acc of a type lookup | H(label) -> H(label given type pair), bits |
|---|---|---|---|---|---|
| TIRE | 327 | **0** | 0.0% | 1.000 | 2.96 -> **0.00** |
| AZERG | 71 | 30 | 91.1% | 0.809 | 2.83 -> 0.79 |
| AZERG, related vs none | 71 | 29 | 88.7% | 0.952 | 0.54 -> 0.21 |
| CTINexus (803 open labels) | 184 | 108 | 94.5% | 0.289 | 8.71 -> 3.39 |

AZERG has one more type-based shortcut, in its own task format: the relation-typing task (T4) lists the
"possible relationship labels" for each pair, and for **225 of 555** test positives (40.5%) that list has
exactly one relation label besides "is not related to" / "not sure". A model reading the prompt gets those
answers from the entity types without reading the passage.

## 3. Duplicates between published test and train

| Dataset | Test docs | Exact copy in train | Near-duplicate (token Jaccard >= 0.8, raw or entities masked) | Test pairs in such docs |
|---|---|---|---|---|
| TIRE, notebook-procedure split (reconstructed), test | 994 | 366 | 436 in total (43.9%) | 52.2% |
| TIRE, notebook-procedure split (reconstructed), val | 993 | 373 | 453 (45.6%) | 57.0% |
| DNRTI-JE, authors' notebook split (actual), test | 823 | 339 | 381 (46.3%) | 56.9% |
| DNRTI-JE, authors' notebook split (actual), val | 822 | 368 | 398 (48.4%) | 61.8% |
| TIRE, variant-grouped split (ours) | 1,070 | 0 | 5 (0.5%) | 1.4% |
| AZERG | 108 | 0 | 0 | 0% |
| CTINexus (`test/` vs other reports) | 11 | 0 | 0 | 0% |

**Split caveat.** The authors' notebook (JE_BERT_CRF.ipynb, cell 4) loads `dnrti_for_je.json` and prints
4,934 / 822 / 823 samples, which matches DNRTI-JE (6,579 samples), **not** the TIRE file (7,947 samples).
For TIRE the "notebook split" is therefore our reconstruction (the same procedure applied to the TIRE
file), and we do **not** know that the published TIRE scores used it; the papers state 70:15:15 with no
seed. The leakage figure that is confirmed on the authors' own split is the DNRTI-JE one (46.3%). Sizes:
the TIRE file has 7,947 samples, 5,863 distinct texts (exact) and 5,398 variant groups after the phase1
normalisation; TIJERE's paper reports 6,592 sentences for DNRTI-JE, the file has 6,579 samples
(4,601 distinct texts). The 13-sample difference is unexplained.

CTINexus note: in the repository (commit 0c68853), **10 of the 11 `test/` reports are byte-identical
copies of files in `demo/`**, the folder its kNN retriever draws in-context examples from. We did not run
CTINexus and do not know whether its published evaluation used this folder layout, so no claim is made
about its reported scores; it is listed as something to check.

## 4. Overlap between datasets (sentences of 8+ tokens)

| Query -> reference | Exact | Near-duplicate |
|---|---|---|
| TIRE -> CyberNER (DNRTI part) | 3,900 of 5,487 | 4,653 (84.8%) |
| TIRE -> CyberNER (APTNER part) | 3,121 | 3,642 (66.4%) |
| CyberNER-DNRTI -> TIRE | 5,614 of 6,532 | 6,492 (99.4%) |
| CyberNER-APTNER -> TIRE | 3,841 of 9,177 | 4,358 (47.5%) |
| AZERG test -> CTINexus | 4 of 972 | 5 (0.5%) |
| AZERG test -> AZERG train | 2 | 2 (0.2%) |
| TIRE -> CTINexus | 6 | 8 (0.1%) |

TIRE and CyberNER share most sentences: CyberNER contains DNRTI, and APTNER also overlaps TIRE heavily.
**Any NER training on CyberNER must remove these sentences before testing on TIRE (Stage 3).** AZERG and
CTINexus share a few passages (e.g. the Crambus report), so cross-dataset tests between them must drop
those.

## 5. How TIRE's relation and noRelation labels were built

Facts measured on the file:
- **Every** unordered entity pair in **every** sample (7,947 of 7,947) is labelled exactly once, always
  with the earlier entity as head (61,783 of 61,783 tuples).
- The 327 ordered type pairs split into 207 that are always a relation and 120 that are always
  noRelation; **none is mixed**. The largest noRelation-only pairs are same-type pairs (IDTY->IDTY 3,604,
  LOC->LOC 3,438, ACT->ACT 2,675) and pairs with TIME as head.
- Inside the 207 relation type pairs, the pair is labelled as a relation **100% of the time at every
  token distance**: 0-2 tokens apart and 41+ tokens apart alike (12,332 and 501 pairs). Human
  annotators who read the sentence would be expected to leave some distant pairs unrelated (on AZERG, 277
  annotated candidate pairs are "not related").
- Reversing the type order does not give a consistent inverse relation (e.g. `uses`/`associatedWith`,
  `hasVulnerability`/`associatedWith`, `noRelation`/`uses`): the label is a lookup on the *ordered* pair.
- 353 of 35,607 entity-string pairs get different labels in different sentences, always because the
  same strings carry different entity types there.

The TIJERE paper by the same authors says the relation types were predefined with UCO domain / range
rules and the data "carefully cross-validated by the authors"; it gives no per-pair annotation procedure
or agreement score (arXiv 2605.02041, Sec. 3.1).

A second paper by the same authors (Mouiche and Saad, "Context-aware Entity-Relation Extraction for Threat
Intelligence Knowledge Graphs", arXiv 2605.15904v1, Sec. 3.3, subsection "DNRTI-AUG-STIX2 Domain Ontology")
describes a dataset with the same name profile as our file (DNRTI-AUG-STIX2: 7,947 sentences, 19 entity
types; our file has 7,947 samples and 19 types). It says the ontology was used to "automatically assign
relation types to entity pairs", discarding invalid ones. Manual labelling in that paper (Sec. 3.2) covers
entity labels only. It does not say how `noRelation` pairs were created, and it gives a 70:15:15 split with
no seed or grouping stated.

**Conclusion (worded as an inference).** Every measurement above is *consistent with automatic
assignment of relation labels from entity types*: a (head type, tail type) -> relation table applied
to all entity pairs, with pairs outside the table labelled `noRelation` (120 negative-only and 0 mixed
type pairs; 100% positive at every distance). The CTiKG paper describes automatic assignment for
DNRTI-AUG-STIX2, but we cannot prove that our file is that dataset (same size and type count only), and
how `noRelation` pairs were produced is undocumented. We therefore do not write "the labels are
rule-built"; we write "consistent with automatic assignment from entity types" and ask the authors
(question below). Under such a construction a type lookup is the ceiling for any model.

**Same pattern in the authors' second file (DNRTI-JE).** `dnrti-je.json` from the TIJERE repository
(commit d32c93d; 6,579 samples, 12 DNRTI entity types) is the file size the authors' notebook prints
(4,934 / 822 / 823). On that split: H(label | type pair) = 0.000 over 143 type pairs, 0 mixed, 54
noRelation-only; every entity pair labelled once, head always earlier; type-pair lookup accuracy 1.000
on test (majority 0.423); TF-IDF types+text 0.989 and text only 0.813, both below the lookup
(McNemar 0 vs 53 and 0 vs 942 discordant pairs). 46.3% of test sentences (56.9% of test instances) have
an exact or near-duplicate in train; 339 of 823 test sentences appear verbatim in train.
Command: `python -X utf8 research/stage1_dnrti_je.py` (results/stage1_dnrti_je.json).

**Question to send to the authors (not sent; for the user to decide):** (1) Were the relation labels in
`dnrti_aug_stix2_je.json` and `dnrti-je.json` assigned by the ontology/type rules described in CTiKG
Sec. 3.3, by hand, or both? (2) How were `noRelation` pairs chosen: every remaining entity pair, or a
sample? (3) Which file and which split (the notebook's 75/12.5/12.5 with seed 42, or the 70:15:15 in
the papers) produced the RE scores reported in the TIRE (ACNS 2025 workshops) and TIJERE papers?

## 6. Consequences for the next stages

- Stage 2 evaluates on TIRE and AZERG (and CTINexus only descriptively). The TIRE hard subset is empty,
  so the hard-subset results come from AZERG (463 test pairs).
- Every TIRE text model is evaluated on both the authors' split and the variant-grouped split.
- Stage 3 must deduplicate CyberNER against TIRE and AZERG test sentences first.
- Related work on entity-type and entity-name shortcuts in general relation extraction must be read
  before any novelty claim (Stage deliverable `RELATED_WORK.md`).

## Blockers recorded

- No GPU on this machine (CPU only, 12 cores, 31 GB RAM). Transformer fine-tuning is limited
  accordingly; see `RESULTS.md` for what was and was not run.
- DNRTI-JE, STIXnet and CDTier have no license; arXiv 2607.23312 data is not released (DATA_CARDS.md).
