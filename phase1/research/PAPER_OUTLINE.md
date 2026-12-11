# Paper outline

**Working title.** What do CTI relation-extraction benchmarks measure? Entity types, construction
artefacts and near-duplicates in three public datasets.

**Question.** Do CTI relation-extraction benchmarks measure extraction from text, or can entity types
and near-duplicate sentences explain their scores?

**Short answer from our data (so far).** It depends on the dataset. On the two DNRTI-derived files
(TIRE and DNRTI-JE) the label is a deterministic function of the ordered entity-type pair, consistent
with automatic assignment from entity types, and a lookup table matches or beats every text model run so
far. On AZERG (manual annotation) types explain much but not all of the label; whether a text model adds
value there is the open, decisive test (fine-tuned transformer vs lookup on the hard subset). CTINexus is
descriptive only (147 test pairs, 803 open labels).

**What decides the paper's strength.** If the fine-tuned transformer beats the type lookup on AZERG's
hard subset (McNemar on those 463 pairs), the paper can say: text models add value on human-annotated CTI
data, while TIRE-style benchmarks cannot measure it. If it does not, the paper is a negative result: on
the public CTI RE data we could test, no model we trained shows extraction beyond entity types.

All numbers below are in `research/RESULTS.md`; table numbers refer to it. Every claim names its table.

## Claims

C1. **In both DNRTI-derived files the label is a function of the ordered type pair, consistent with
automatic assignment from entity types.** TIRE: H(label given type pair) = 0.000 over 327 type pairs,
0 mixed, 120 noRelation-only, positive at every token distance (Table 1.2). DNRTI-JE: 0.000 over 143
type pairs, 0 mixed, 54 noRelation-only (Table 1.5). Wording: "consistent with automatic assignment";
the CTiKG paper describes automatic assignment for DNRTI-AUG-STIX2, but our file's identity with it is
inferred from size and type count, and the noRelation procedure is undocumented. Questions for the
authors are in GO_NO_GO.md section 5. *Status: measured; cause inferred.*

C2. **On the authors' actual split, about half the test set has a duplicate in training.** Only
DNRTI-JE can be checked: the authors' notebook loads it and prints 4,934 / 822 / 823. 46.3% of test
sentences (56.9% of test instances) have an exact or near-duplicate in train; 339 of 823 are verbatim
(Tables 1.3, 1.5). For TIRE the same procedure gives 43.9% (Table 1.3), but that split is our
reconstruction; we do not know which split produced the published TIRE scores (the papers say 70:15:15,
no seed).

C3. **A type-pair lookup matches or beats every text model run so far on TIRE and DNRTI-JE.**
TIRE notebook-procedure split: lookup 0.999 vs TF-IDF types+text 0.979 / 0.988 (tuned), frozen CySecBERT
probe 0.927; McNemar p 2.2e-37 (Tables 2.2, 2.3). Variant-grouped split: 1.000 vs 0.976 / 0.988.
DNRTI-JE: 1.000 vs 0.989 (Table 1.5). Adding text to the types makes TF-IDF worse (2 vs 148 discordant
pairs, p 1.6e-41). A fine-tuned encoder was not feasible on TIRE on CPU; since the lookup is at 0.999-1.000
no model can beat it by a measurable margin, but we state this as "for the models run".

C3b. **Hiding the types removes much of the score.** TF-IDF text-only 0.733 (notebook-procedure split)
and 0.616 (grouped); probe text-only 0.784 (notebook-procedure split); DNRTI-JE TF-IDF text-only 0.813
(Tables 2.2, 1.5). The lower grouped-split score is consistent with a near-duplicate effect, but the
splits also differ in size and composition, so it is not an isolated measurement.

C4. **AZERG: types are a strong shortcut; whether text adds value is the decisive open test.** 30 of 71
type pairs ambiguous, covering 91.1% of instances; ceiling 0.809 (Table 1.2). Lookup 0.709 vs majority
0.229 (Table 1.1). No TF-IDF model beats the lookup (0.28-0.52 vs 0.71, Table 2.2), including after tuning
on validation, and validation-to-test shift (C5) affects all text models. Hard subset (type pair has
2+ training labels): n = 463 of 628; lookup 0.680 there. Fine-tuned CySecBERT vs lookup on that subset:
[pending, Table 2.6]. "Text matters on AZERG" is **not** claimed until that comparison is in.

C4b. **CTINexus (descriptive only).** Type-pair lookup 0.143 on 147 test pairs with 803 open labels
(Table 1.1); too small and sparse to support a claim that types explain little in general.

C5. **Text features learned on one CTI dataset do not transfer to another; types transfer only
partly.** TIRE -> AZERG: TF-IDF types+text 0.298 vs 0.645 in-domain; AZERG -> TIRE: 0.493 vs 0.846;
in both directions the cross-dataset model is no better than the cross-dataset type lookup
(Table 2.5). Within AZERG, validation (mostly AnnoCTRPlus passages) and test (only AZERG passages)
behave differently: validation-selected TF-IDF reaches 0.74 validation accuracy but 0.47 test.

C6. **Confidence on TIRE adds nothing to the type pair.** P(predicted label | type pair) separates
correct from wrong edges perfectly (AUROC 1.000) while model confidence reaches 0.969-0.975; on AZERG
the two are statistically indistinguishable for types+text (AUROC diff 95% CI [-0.088, 0.027]) and the
type pair wins for text-only (Table 5.2). Temperature scaling and isotonic regression fitted on
validation reduce TIRE ECE from 0.105 to 0.005-0.009 but make AZERG text-only *worse* (0.093 -> 0.199),
consistent with the validation/test shift in C5 (Table 5.1).

C7. **End to end and linking (system realism).** Entity linking to ATT&CK against AnnoCTR: precision
0.754, recall 0.168 on test; 0.945 precision on links inside AnnoCTR's KB (Table 4.2). NER with a
fine-tuned tagger vs the rule-based tagger, and strict end-to-end triple F1 vs gold-entity F1:
[pending, Tables 3.1-3.3, 4.1].

C8. **Reporting practice.** None of the CTI RE papers we opened reports a type-only or majority
baseline, says whether gold entities reach the relation step, or checks near-duplicates across its
split (RELATED_WORK.md, section C).

## What is not claimed

- Not that entity-type shortcuts are new: Peng et al. 2020, Rosenman et al. 2020, Zhou and Chen 2022,
  Lyu and Chen 2021, Wang et al. 2022 show them on TACRED-style data (RELATED_WORK.md, section A).
- Not that TIRE's authors' models are wrong; only that their test cannot distinguish a text model from
  a lookup table.
- Not a new state of the art on AZERG; our CPU-trained models are below the published LLM results,
  which use a different task setup.

## Paper structure

1. Introduction: the question; why scores near 0.98 on CTI RE deserve an audit; contributions C1-C8.
2. Related work: shortcuts in general RE; leakage and overlap; CTI RE datasets (RELATED_WORK.md).
3. Datasets and provenance: TIRE, AZERG, CTINexus, CyberNER (DATA_CARDS.md: source, version, hash,
   licence); excluded datasets and why.
4. Audit method: type-pair and majority baselines, conditional entropy, ambiguity, near-duplicate
   detection (token Jaccard), cross-dataset overlap, construction analysis (Tables 1.1-1.4).
5. Relation models and ablations: inputs types+text / text / masked+types / masked / types; TF-IDF,
   frozen CySecBERT probe, fine-tuned CySecBERT (AZERG); published vs variant-grouped split; hard subset;
   cross-dataset (Tables 2.1-2.5).
6. Pipeline realism: NER, end-to-end, entity linking (Tables 3.x, 4.x).
7. Confidence: calibration and selective prediction vs the type-pair score (Tables 5.1-5.3).
8. Discussion and recommendations for CTI RE benchmarks: always report the type-pair baseline and the
   hard subset; group splits by near-duplicate; say whether entities are gold; document negative-pair
   construction.
9. Limitations (below).

## Limitations

- **Compute.** CPU only (no GPU). CySecBERT was fine-tuned on AZERG only; on TIRE only a frozen-encoder
  probe was feasible. A fine-tuned encoder on TIRE could narrow the text-only gap; it cannot exceed the
  lookup, whose accuracy is already 0.999-1.000.
- **Model scope.** No LLM baselines (paid APIs were out of scope); AZERG's and CTINexus's published
  numbers use LLMs and different task framing, so we do not compare to them directly.
- **Construction evidence for TIRE** comes from the data plus the authors' description; how noRelation
  pairs were generated is not documented, and we did not obtain the authors' scripts.
- **CTINexus** has open-vocabulary relation labels (803 strings); exact-label accuracy understates
  semantic agreement, and its test files overlap its own demonstration pool, so we use it for the
  audit (Stage 1) only.
- **AZERG split shift.** Our validation set is 15% of the published train passages (mostly AnnoCTRPlus);
  the test set contains only AZERG passages. Validation-based selection and calibration transfer
  imperfectly (C5, C6). We did not move any test passage into validation.
- **Determinism.** liblinear and the probe's logistic regression are deterministic on fixed features,
  so their 5 seeds give identical results (sd 0); seed variance is real only for fine-tuned models.
  Significance for deterministic models uses McNemar and document bootstrap, not across-seed tests.
- **Tuned TF-IDF** (C and class weight) was added after the first TF-IDF test scores were seen; its
  choice used validation only, and both configurations are reported.
- **Entity linking** uses exact name/alias matching on ATT&CK 19.1, while AnnoCTR was annotated on an
  earlier ATT&CK version (version drift is measured, Table 4.2).
- **Stage 6** (time-stamped real reports) [status pending].
