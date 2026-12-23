# Phase 1 Cleanup and Fix Report

Branch: `phase1-cleanup-fixes` (based on `main` @ `76b2549`).
The issues PDF was not in the repository; the issue list used is the one in the
task brief (issues 1 to 17, with the descriptions and approximate line numbers given there).

Python used: system CPython 3.13.2 (`python`). The repo's `.venv` is broken
(it points at `C:\Users\ssudi\...\python.exe`, which does not exist on this machine).
Library versions: scikit-learn 1.6.1, torch 2.13.0+cpu, torch_geometric 2.8.0,
networkx 3.5, numpy 2.2.2. The `neo4j` driver is not installed.

---

## Stage 0: Baseline and audit

### Entry points and call graph

| Entry point | Calls | Inputs | Outputs |
|---|---|---|---|
| `train_relation_extractor.py` | `load_tire_data_dedup` -> sklearn `Pipeline(TfidfVectorizer, LogisticRegression)` -> `_collapse_guard` | `../TIRE/dnrti_aug_stix2_je.json` | `models/fast_extractor.pkl`, `models/label_map.json`, `models/confusion_matrix.txt` |
| `ingestion_pipeline.py` | `build_persistent_store` -> `DualLayerTKG`; `_seed_mitre_through_tkg`; `TripletExtractor.extract_from_tire_sample`; `_ensure_nodes`; `DualLayerTKG.ingest_triplet`; `InMemoryGraphStore.to_pyg_data` | TIRE json, `../enterprise-attack.json`, `models/fast_extractor.pkl` | `phase1_output/tkg_mutations.jsonl`, `tkg_node_index.json`, `tkg_pyg_snapshot.pt` |
| `test_phase1.py` | store tests, extractor tests, subprocess run of `ingestion_pipeline.py --samples 10`, UQ, NER, leakage, `diagnostics.run_calibration_check` | TIRE json, model pkl | console only |
| `diagnostics.py` | `TripletExtractor.diagnose_confidence_distribution`, `run_calibration_check`, `run_ner_sanity_check` | TIRE json, model pkl | console only |

Phase 2 (read only) consumes `phase1_output/tkg_pyg_snapshot.pt`, `phase1_output/tkg_mutations.jsonl`
(`threshold_weight` per EDGE line, aligned by position), `phase1_output/tkg_node_index.json`
(`zero_day_test.py` uses its key order as node order) and `models/label_map.json`.

### Baseline (original code, run into a temporary folder)

Command: `python -X utf8 ingestion_pipeline.py --samples 100000 --seed-mitre --export-pyg --output-dir <tmp>`

| Metric | Baseline |
|---|---|
| Test suite | 25/25 "passed" (the runner counted skips as passes; no skip occurred in this run) |
| Nodes | 9,417 (2,196 MITRE + 7,221 TIRE) |
| Edges (after merge) | 41,646 (20,171 MITRE + 21,475 TIRE) |
| TIRE triples scored | 37,598 (35,441 accepted, 1,541 flagged, 616 rejected) |
| Duplicate (src,tgt) merges | 15,507 |
| val_acc / majority baseline | 0.9699 / 0.3336 |
| c_NLP histogram (TIRE) | <0.50: 616 (1.6%); 0.50-0.70: 1,541 (4.1%); 0.70-0.90: 9,768 (26.0%); >=0.90: 25,673 (68.3%) |
| c_NLP mean / std | 0.9059 / 0.1103 |
| ATT&CK bundle | Enterprise ATT&CK 19.1 (collection modified 2026-05-12) |

### Unused / duplicate / stale inventory

Evidence = whole-repo search (`phase1/`, `phase2/`, root `*.md`/`*.py`) plus `pyflakes`.

| Item | Evidence | Removal risk | Class |
|---|---|---|---|
| `ingestion_pipeline.py`: imports `uuid`, `Path`, `List/Dict/Optional`, `SOURCE_REPUTATION` (twice); constant `LAMBDA_DECAY`; local `total_tire` | pyflakes; `LAMBDA_DECAY` only defined, never read in this file | none | SAFE TO DELETE (done) |
| `tkg_store.py`: imports `defaultdict`, `datetime`, `neo4j_exc` | pyflakes | none | SAFE TO DELETE (done) |
| `diagnostics.py`: import `defaultdict` | pyflakes | none | SAFE TO DELETE (done) |
| `test_phase1.py`: import `Table`, `build_persistent_store`, `defaultdict`; locals `entity_pairs`, `all_clean` | pyflakes | none | SAFE TO DELETE (done) |
| `triplet_extractor.py`: dead expression `MIN_CONF_STD if False else 0.03` | always 0.03 | none | SAFE TO DELETE (done) |
| `README.md`: "Fine-tune BERT", `--quick-check`, `--epochs`, `models/relation_extractor.pt` | no BERT code in phase1; `train_relation_extractor.py` has no argparse; no `.pt` model | doc only | fixed in Stage 8 |
| `FYP_P1structure.backup.txt` (untracked) | differs from `FYP_P1structure.txt` only by a stale "JE_BERT_CRF" line; untracked so deleting it is not recoverable from git | data loss | NEEDS MY DECISION |
| `FYP_P1structure.txt` | not referenced; contains stale v15 numbers | doc | KEEP (corrected numbers go in `SLIDE_CORRECTIONS.md`) |
| `tkg_store._seed_mitre_to_store` / `seed_from_mitre` | used only by test 1g; duplicates `_seed_mitre_through_tkg` but with un-prefixed node ids (the old "Unknown->Unknown" bug) | test path only | KEEP, consolidated in Stage 2 |
| `TripletExtractor.__init__(label_map_path=...)`, `self._label_map` | never read | none | KEEP (public signature; harmless) |
| Analysis scripts referenced by `phase1_report.md`/spec: `analyze_schema_ambiguity.py`, `check_entity_leakage.py`, `check_leakage.py`, `check_production_tkg_determinism.py`, `inspect_pyg_features.py`, `verify_binary_gatekeeper.py` | not imported by the pipeline; cited as evidence in reports | breaks report reproducibility | KEEP; later: the three that rebuilt the old split now read the saved split (follow-up 2); `check_leakage.py` archived as the user asked (its 97.2% is historical) |
| Analysis scripts not referenced anywhere: `demo_decay.py`, `diagnose_split_divergence.py`, `final_diagnostics.py`, `sweep_pdfs_for_stale_numbers.py`, `verify_label_map.py`, `verify_relation_merge.py`, `verify_val_majority_baseline.py` | zero references | they are standalone tools, some now stale (e.g. `verify_relation_merge.py` assumes the old (u,v) merge key) | DECIDED later: `diagnose_split_divergence.py`, `verify_relation_merge.py`, `verify_val_majority_baseline.py` moved to `archive/` (follow-up 2); the rest kept, they read current outputs |
| `phase1_output/tkg_pyg_snapshot.pt` tracked in git although `phase1_output/` is gitignored | `git ls-files` | Phase 2 reads it | KEEP (old copy backed up in Stage 2) |
| `SOURCE_REPUTATION["cyberner"]` | no code path creates `cyberner` edges | slide claim | handled in Stage 6 (issue 9) |
| Tiered NER + entity cap (`extract_entities_heuristic`, `TripletExtractor.extract`) | not called by the production pipeline (it uses TIRE gold entities) | n/a | KEEP and integrate (Stage 6, issue 6) |
| Neo4j backend | driver not installed, no server | n/a | KEEP, fix `$hops` (Stage 8), mark untested |
| Root-level `repo.zip`, `temp_pull/`, `temp_repo/`, `Final_project.zip` | outside `phase1/` | out of scope | not touched |

## Stage 1: Cleanup

Removed only the SAFE TO DELETE items above (one commit). Tests after: 25/25, identical to baseline.
No behaviour change.

## Stage 2: Clean reproducible runs (issue 15)

**Confirmed.** `JSONLGraphStore.__init__` loaded any existing `tkg_node_index.json` and every write
opened `tkg_mutations.jsonl` in append mode. The committed `phase1_output/` log holds
58,645 EDGE + 9,813 NODE records, while one full run writes 57,153 EDGE + 9,417 NODE records,
so it holds more than one run (one full run plus partial runs; not exactly "4 runs").
Further sources of run-to-run difference found while reproducing: `uuid4` edge ids,
`time.time()` timestamps for MITRE objects and auto-registered nodes, a wall-clock TIRE
stream start, wall-clock decay at flush time, and flush-timer-dependent record order
(each flush wrote all nodes, then all edges).

**Fix.**
- `ingestion_pipeline.prepare_fresh_output_dir`: a non-empty output dir is moved (never deleted)
  to `<parent>/phase1_output_backups/<name>_<UTC stamp>/`, then recreated empty.
- `JSONLGraphStore(output_dir, resume=False)` refuses to open a directory that already holds a log
  (`resume=True` only for replay).
- Deterministic ids: MITRE edges keep their STIX relationship id, TIRE edges are `tire:<sample>:<relation#>`.
- Deterministic time: MITRE nodes/edges use the STIX `modified` time; TIRE edges use a fixed simulated
  stream (`2026-05-12T14:00:00Z` = ATT&CK 19.1 release, +300 s per sample) and are labelled `time_simulated=True`.
- Decay uses one fixed reference time (issue 4, see Stage 5), so logged `effective_confidence` no longer depends on flush time.
- Mutations are persisted in arrival order (`write_ordered`), so timed flushes do not reorder the log.
- `tkg_store.parse_mitre_bundle` is now the single MITRE parser (the duplicate in `_seed_mitre_to_store`, which used
  un-prefixed ids, now calls it).
- `run_manifest.json` per run: seed, args, SHA-256 of TIRE / ATT&CK / model, ATT&CK version, git commit + dirty flag,
  simulated-time settings, decay reference time, counts, c_NLP stats and a canonical graph digest.

**Tests.** `tests/test_reproducibility.py` (store refuses to append; old output is backed up not deleted;
two consecutive 40-sample runs into the same folder give identical counts, digest, node index and mutation log).

**Result.** Two consecutive full runs (`--samples 100000 --seed-mitre --export-pyg`) into the same folder:
`tkg_mutations.jsonl` (66,570 records) and `tkg_node_index.json` byte-identical, identical graph digest, first run backed up.
Counts unchanged from baseline (9,417 nodes, 41,646 edges, 35,441/1,541/616).

**Phase 2 impact.** Paths unchanged. The mutation log now holds exactly one run, but Phase 2's positional alignment of
`threshold_weight` is still wrong (log order is not PyG edge order; repeated observations); fixed properly in Stage 7.

## Stage 3: Extraction correctness (issues 2, 1, 3)

These three were fixed in one commit because they touch the same lines (the TIRE reading
loop and its scoring call) and all needed the same retrain; the commit message lists each.

### Issue 2: reversed TIRE direction: CONFIRMED, FIXED
Evidence: `TIRE/JE_BERT_CRF.ipynb` unpacks `for relation_type, end_entity_idx, start_entity_idx in relations`;
sample 0 has `['targets', 1, 0]` where entity 0 is `admin@338` (APT) and 1 is `organizations` (IDTY).
Old code read `rel[1]` as subject, producing `organizations -targets-> admin@338`. Over the whole file the
old reading gives 2,449 `targets` edges IDTY->APT and none APT->IDTY.
Fix: new `features.py` (`tire_relation_endpoints`, `iter_tire_instances`) used by training, OOF scoring,
`TripletExtractor.extract_from_tire_sample`, `diagnose_confidence_distribution`, and the analysis scripts
(`analyze_schema_ambiguity.py`, `check_entity_leakage.py`, `diagnose_split_divergence.py`,
`verify_binary_gatekeeper.py`, `verify_val_majority_baseline.py`, `diagnostics.py`).
`[E1]/[E2]` markers are now placed on the exact gold token span (E1 = head/subject) instead of the
first string occurrence. Model retrained.
Tests: `tests/test_extraction.py::test_direction_known_sample`, `test_markers_follow_direction_and_spans`,
`test_extractor_triples_have_subject_head`, `test_direction_type_pairs_on_full_dataset` (pass).

20 sample triples after the fix (every 1,700th positive relation, OOF confidence):

| subject (type) | relation | object (type) | c_nlp |
|---|---|---|---|
| admin@338 (APT) | targets | organizations (IDTY) | 0.916 |
| APT37 (APT) | targets | electronics (IDTY) | 0.970 |
| Unit 42 (SECTEAM) | identifies | campaigns (ACT) | 0.989 |
| campaign (ACT) | targets | ASEAN Defence Minister 's Meeting (IDTY) | 0.973 |
| TEMP.Zagros (APT) | identifiedBy | Palo Alto Networks (SECTEAM) | 1.000 |
| Dragos (SECTEAM) | uses | networks (TOOL) | 0.898 |
| Clever Kitten (APT) | hasAttackLocation | Islamic Republic of Iran (LOC) | 0.983 |
| Group-IB (SECTEAM) | hasLocation | US (LOC) | 0.935 |
| hacking (ACT) | targets | message traffic (IDTY) | 0.976 |
| LYCEUMs (APT) | targets | HR staff (IDTY) | 0.999 |
| FireEye (SECTEAM) | identifies | APT41 (APT) | 0.997 |
| CVE-2017-10271 (VULID) | targetedBy | download (ACT) | 0.849 |
| APT33 (APT) | uses | domestic aviation capabilities (ACT) | 0.879 |
| security firm (IDTY) | hasVulnerability | Adobe Reader vulnerability (VULNAME) | 0.471 |
| Volgmer (MAL) | uses | listing directories (ACT) | 0.977 |
| aviation (IDTY) | targetedBy | strategic decision making (ACT) | 0.846 |
| Microsoft (IDTY) | uses | SOL (TOOL) | 0.948 |
| phishing (ACT) | targets | credentials (IDTY) | 0.967 |
| FireEye (SECTEAM) | identifies | Shamoon (MAL) | 0.996 |
| SWC (ACT) | targets | international industry organization (IDTY) | 0.987 |

A few gold labels in TIRE itself look questionable (e.g. "Dragos uses networks", "Microsoft uses SOL");
those are dataset annotations, not extraction errors.

### Issue 1: confidence of the wrong relation: CONFIRMED, FIXED
Evidence: `extract_from_tire_sample` did `_, c_nlp = self._classify_relation(feat)` (max probability) and kept
the gold `rel_type`. With OOF scoring, 824 of 37,598 gold triples have predicted != gold, so their old c_nlp
was the probability of a different relation.
Fix: `features.gold_probability` looks the gold label up in the fitted model's own `classes_`
(the extractor now uses `pipeline.classes_`, not the saved sorted label list). A gold label unseen in
training gets c_nlp = 0.0 (rejected), is counted (`TripletExtractor.unseen_gold`, `oof["unseen_gold"]`)
and logged as a warning. In the current data every label is seen in every fold (count 0).
Tests: `test_gold_probability_uses_gold_not_argmax`, `test_score_gold_with_trained_model_when_prediction_differs` (pass).

### Issue 3: scoring the training data: CONFIRMED, FIXED
Evidence: the old pipeline scored all 7,947 TIRE samples with the production model, which had been trained on
70% of those sentences.
Fix: `train_relation_extractor.compute_oof_scores`: 5 folds assigned per sentence (seed 42); each fold's model
is trained on the other 4 folds and scores only its own held-out sentences; saved to
`models/tire_oof_scores.json` with the dataset SHA-256. Ingestion refuses to run without it or if the hash
differs. The train/val/test held-out evaluation is separate and unchanged in design.
Tests: `test_oof_zero_overlap_per_fold_on_actual_fit_data` (spy records the exact sentences each fold was
fitted on; zero overlap with the scored sentences in all 5 folds), `test_overlap_checker_detects_leak`
(negative control), `test_saved_oof_scores_match_dataset_and_cover_all_relations` (pass).

### Before / after (37,598 positive TIRE relations)

| c_nlp distribution | <0.50 reject | 0.50-0.70 flag | 0.70-0.90 | >=0.90 | mean |
|---|---|---|---|---|---|
| Baseline: old model, reversed direction, P(argmax), in-sample | 616 | 1,541 | 9,768 | 25,673 | 0.906 |
| New model, P(gold), in-sample (for reference only) | 855 | 1,295 | 8,939 | 26,509 | 0.904 |
| **New: P(gold), out-of-fold (used by ingestion)** | **1,327** | **1,428** | **7,256** | **27,587** | **0.904** |

| Metric | Baseline | After Stage 3 |
|---|---|---|
| val_acc / test_acc | 0.9699 / n.a. | 0.9601 / 0.9630 |
| majority baseline (val) | 0.3336 | 0.3336 |
| Nodes | 9,417 | 9,417 |
| Edges | 41,646 | 41,183 |
| Accepted / flagged / rejected | 35,441 / 1,541 / 616 | 34,843 / 1,428 / 1,327 |

Note: the LogisticRegression (saga, max_iter=1000) raises a ConvergenceWarning on every fit. This was
true before too; hyperparameters were not changed. `n_jobs=-1` was removed from it because it has no
effect for the multinomial solver.

Phase 2 impact: edges are now oriented subject -> object; edge count and `threshold_weight` mix change.

## Stage 4: Honest tests (issues 10, 11, 13, 12, 14)

The old `test_phase1.py` runner is replaced by a pytest suite (`test_phase1.py` + `tests/`); the old CLI flags
(`--test-db`, `--test-model`, ...) still work and select pytest markers. Every repaired check has a negative
control that feeds it a deliberately broken input and must fail.

| Issue | Confirmed? | Evidence | Fix | Test (negative control) |
|---|---|---|---|---|
| 10 leakage test rebuilt the split | CONFIRMED | `test_no_leakage` shuffled `list({text for item in raw})`, a set (order not the training order, and it included sentences with no relations), then checked that set against itself | Training writes the split it actually uses to `models/split_membership.json` (sentence SHA-1 per split + dataset hash); tests load it, check pairwise disjointness, full coverage of sentences, and that its sizes equal the counts stored in the model pickle | `test_no_sentence_in_two_splits_of_the_trained_model`, `test_split_membership_matches_trained_model_counts`; `test_leakage_checker_detects_overlap` |
| 11 UQ test used `raw[-100:]` | CONFIRMED | file position has no relation to the shuffled split; 70% of those samples are training sentences | UQ test scores P(gold) on the saved TEST split only | `test_uq_on_actual_held_out_test_split`; `test_uq_checker_rejects_collapsed_scores` |
| 13 calibration features differed from training | CONFIRMED | `run_calibration_check` built `"{t1} REL {t2} \| {text}"` with no `[E1]/[E2]` markers and reversed types | `diagnostics.calibration_report` uses `features.instance_feature` (the training function) on the saved TEST split; 10-bin reliability table, ECE, policy-bucket table, explicit monotonicity statement | `test_calibration_uses_training_features` (reported accuracy must equal the training run's recorded test_acc to 1e-12; marker-less features must not); `test_ece_math_on_known_values`; `test_monotonicity_checker` |
| 12 skips counted as passes | CONFIRMED | `passes += 1  # skip counts as pass` in tests 6 and 7; `diagnostics.run_calibration_check` returned True on missing model/data | pytest; runner prints `passed / failed / skipped` separately and lists each skip; exit code 1 on any failure | `tests/test_runner.py` runs a file with 1 pass, 1 fail, 2 skips and requires counts (1, 1, 2) |
| 14 no type-pair baseline | CONFIRMED | only majority baseline existed | `features.type_pair_baseline`; training records majority and type-pair-only baselines for val and test next to model accuracy in `models/training_metrics.json`, with the note | `test_type_pair_baseline_on_known_example`, `test_metrics_report_baselines_next_to_accuracy` |

Also removed `TripletExtractor.diagnose_confidence_distribution` (it used `raw[-n:]`; replaced by
`diagnostics.confidence_distribution`) and the `--samples` flag of `diagnostics.py`.

### Results

Test suite: **passed=46, failed=0, skipped=0** (MITRE seeding test deselected unless `--seed-mitre`).

| Accuracy (same sentence-grouped split) | val | test |
|---|---|---|
| Model (TF-IDF + LR) | 0.9601 | 0.9630 |
| **Entity-type-pair-only baseline** | **0.9999** | **0.9984** |
| Majority baseline (`noRelation`) | 0.3336 | 0.3999 |

**Important finding:** in TIRE, the STIX2 entity-type pair almost completely determines the relation.
A lookup table from (head type, tail type) to the most common relation beats the trained model on both
held-out splits. The model's 96% accuracy must not be presented as evidence of learned relation extraction;
the slide claim needs this caveat.

Calibration on the held-out TEST split (9,268 instances, accuracy 0.9630), ECE = **0.0970**.
The model is under-confident in every populated bin (accuracy above mean confidence; consistent with
`class_weight="balanced"`). Accuracy over the 4 policy buckets is monotonic
(0.604 / 0.898 / 0.975 / 0.995), but over the 10 reliability bins it is **not monotonic**
(the 0.2-0.3 bin, N=22, has accuracy 0.636 above the 0.3-0.4 bin, 0.471).

| bin | N | mean conf | accuracy |
|---|---|---|---|
| 0.1-0.2 | 2 | 0.180 | 0.000 |
| 0.2-0.3 | 22 | 0.281 | 0.636 |
| 0.3-0.4 | 140 | 0.355 | 0.471 |
| 0.4-0.5 | 258 | 0.450 | 0.678 |
| 0.5-0.6 | 330 | 0.550 | 0.885 |
| 0.6-0.7 | 514 | 0.655 | 0.907 |
| 0.7-0.8 | 877 | 0.754 | 0.956 |
| 0.8-0.9 | 1,726 | 0.859 | 0.986 |
| 0.9-1.0 | 5,399 | 0.962 | 0.995 |

Held-out UQ (P(gold), 5,562 positive test relations): mean 0.894, std 0.151, 533 unique values;
5,100 accepted / 276 flagged / 186 rejected.

Out-of-fold scores were recomputed with folds run in parallel and are bit-identical to the sequential run.

Phase 2 impact: none on the snapshot. Open question: given the type-pair result, is the relation classifier
the right source of c_NLP at all, or should c_NLP for gold TIRE triples be presented as "how typical this
sentence is for the relation" rather than as extraction confidence?

## Stage 5: Graph structure and time (issues 5, 16, 4)

### Issue 5: rejected triples created nodes: CONFIRMED, FIXED
Evidence: `run_pipeline` called `_ensure_nodes(...)` for every triple and only then `ingest_triplet`, which
applies the threshold. A rejected triple therefore left its subject/object as nodes with no edge.
Orphan auto-registered nodes in a full run: **23** at baseline, **129** after the Stage 3 OOF scoring
(more rejections).
Fix: the threshold gate (`DualLayerTKG._apply_threshold`, unchanged thresholds) is applied before
`_ensure_nodes`; rejected triples are only written to `rejected_triples.jsonl`; flagged triples (still
ingested at threshold_weight 0.3) are also written to `flagged_triples.jsonl` (`DualLayerTKG.write_audit_logs`). The
confidence histogram now includes zero confidences. The run manifest counts both logs.
Tests: `tests/test_graph_structure.py::test_orphan_checker_detects_old_behaviour` (negative control: the old
order leaves 2 orphans), `test_pipeline_rejections_create_no_nodes` (400-sample run: 0 orphans, manifest
rejected == logged).

| Full run (`--samples 100000 --seed-mitre --export-pyg`) | After Stage 3 | After Stage 5 |
|---|---|---|
| Nodes | 9,417 | **9,288** (2,196 MITRE + 7,092 TIRE) |
| Orphan auto-registered nodes | 129 | **0** |
| Edges | 41,183 | 41,183 |
| Accepted / flagged / rejected | 34,843 / 1,428 / 1,327 | 34,843 / 1,428 / 1,327 |
| rejected_triples.jsonl / flagged_triples.jsonl lines | n/a | 1,327 / 1,428 |

### Issue 16: merge key (u, v) dropped a second relation: CONFIRMED (code), FIXED (latent in current data)
Evidence: `InMemoryGraphStore` was an `nx.DiGraph`, and `add_edge(u, v, ...)` overwrote any earlier
relation between the same pair (comment in the code admitted it). On the current data there are
**0** directed pairs with more than one relation (counted by `multi_relation_pairs()`), so the edge count is
unchanged; the defect would bite as soon as entity linking (Stage 6) or new data merges entities.
Fix: `nx.MultiDiGraph` keyed by relation; merge key is `(u, v, relation)`. A repeat of the same relation
increments `obs_count`, keeps `first_seen` (new attribute), and keeps the latest observation's values
(same last-write policy as before for that key). `stats["pairs_with_multiple_relations"]` is reported in
the run manifest.
Test: `test_different_relations_between_same_pair_are_kept` (uses + targets + repeated uses: 2 edges,
obs_count 2, first_seen kept, 1 multi-relation pair, 1 merge).

### Issue 4: decay used the wall clock: CONFIRMED, FIXED
(The code change was made in Stage 2, because issue 15 could not be fixed without it; this section is its
report.) Evidence: `TKGEdge.compute_metrics` used `time.time() - self.timestamp` in seconds while
`LAMBDA_DECAY = 0.01` was documented per hour, and c_eff was computed at flush time, so two runs on
different days (or with different flush timing) gave different c_eff for identical inputs.
Fix: `compute_metrics(reference_time)` requires a fixed reference time and refuses `None` or a reference
earlier than the edge; dt is in hours (formula and lambda unchanged). The pipeline uses
`--reference-time` (ISO-8601) or, by default, the latest input timestamp, recorded in the run manifest.
`set_reference_time` recomputes c_eff and R for every edge in memory (flushed ones included). TIRE
timestamps are simulated (`time_simulated=True` on the edge, start and step in the manifest); MITRE edges
use the STIX `modified` time.
Tests: `tests/test_time_decay.py` (older edge has lower c_eff; exact value for 48 h; monkeypatched
`time.time` gives identical results; earlier reference time refused; recompute updates flushed edges).

Phase 2 impact: fewer nodes (no orphans; node indices change); new audit files; c_eff values now fixed for a
given input; `edge_time`/`first_seen` semantics documented in Stage 7. Phase 2 code that indexes
`graph[u][v]` would need `graph[u][v][relation]` if it ever reads the NetworkX object (it currently does not).

## Stage 6: Missing components (issues 6, 7, 9)

### Design note: issue 6 (NER is not used in ingestion)
*Problem.* The tiered NER (`extract_entities_heuristic`, Tier 1 lists at confidence 1.0, Tier 2 verb-context
candidates capped at 0.65) existed, but ingestion only read TIRE gold entities, so the NER and its cap never
ran. `TripletExtractor.extract` also passed NER labels ("Threat-Actor") into the feature string, while the
classifier was trained on TIRE codes ("APT"), so types never matched the training features.
*Decision (section 6 default: keep the tiered NER and cap, integrate into raw-text ingestion).*
`ingestion_pipeline.py --raw-text FILE` ingests documents (blank-line separated). Each document is split into
sentences (simple deterministic rule) and entities are paired only within a sentence, as in TIRE.
`NER_TO_TIRE` maps NER labels to TIRE codes (Threat-Actor->APT, Malware->MAL, Attack-Pattern->ACT,
Vulnerability->VULID, Domain->DOM, Identity->IDTY, Security-Team->SECTEAM, Candidate-Entity->UNK) before the
feature string is built; nodes therefore share ids with TIRE nodes. c_NLP = P(predicted relation), capped at
the entity tier confidence (unchanged rule; thresholds unchanged). Edges get `source_name="extracted"`
(reputation 0.70, existing value), ids `raw:<doc>:<n>`, simulated time like TIRE. TIRE ingestion keeps using
gold entities with out-of-fold P(gold) (Stage 3).
*Evaluation* (`evaluate_ner.py` -> `models/ner_eval.json`; exact normalised string per sentence; gold types
the NER has no label for stay in the gold set and count against recall):

| Corpus | gold | predicted | typed P / R / F1 | untyped P / R / F1 |
|---|---|---|---|---|
| TIRE held-out test sentences | 3,145 | 416 | 0.685 / 0.091 / 0.160 | 0.724 / 0.096 / 0.169 |
| CyberNER (all sentences, STIX tags) | 55,424 | 8,574 | 0.636 / 0.098 / 0.170 | 0.698 / 0.108 / 0.187 |

The NER is precise-ish but has very low recall (about 10%); per type, Threat-Actor and Vulnerability are best
(CyberNER typed recall 0.28 and 0.47), Identity and Malware are near zero recall. Tier 2 candidates: 38 / 755
predicted, 29 / 425 typed-correct. Caveat: the Tier 1 lists may have been written with TIRE in view, so the TIRE
numbers can be optimistic; CyberNER is the fairer number. Raw-text ingestion is therefore a demonstration
path, not a source of a dense graph.
Example (`examples/sample_reports.txt`, 3 documents): 6 edges, all six entities linked to MITRE (APT28,
Mimikatz, Lazarus Group, WannaCry, FIN7, Carbanak). Visible limitations: "Carbanak" is in the NER's APT list
(so FIN7 affiliatedWith Carbanak), each pair is produced in both directions with inverse relations, and
X-Agent / Kaspersky are missed.
Tests: `tests/test_raw_text.py` (feature strings use TIRE codes, with a negative control built from NER
labels; Tier 2 cap gives FLAGGED at most; end-to-end `--raw-text` run).

### Design note: issue 7 (no entity linking)
*Problem.* TIRE nodes were `TYPE::surface form` and MITRE nodes `Label::stix-id`, so "APT28", "Sofacy" and the
MITRE intrusion set were three unconnected nodes; TIRE and MITRE were separate islands.
*Decision (section 6 default).* `entity_linking.EntityLinker`: an entity links to a MITRE node only if its
normalised string (NFKC, case-fold, letters and digits only) equals the MITRE name or one of its aliases,
the types are compatible (APT->Threat-Actor; MAL/TOOL->Malware/Tool; ACT->Attack-Pattern; other types never
link), and exactly one non-revoked, non-deprecated MITRE object matches. Two or more candidates: left
unmerged and written to `entity_links_ambiguous.json`. Every link is written to `entity_links.jsonl` with the
string it matched on. Linking is on whenever `--seed-mitre` is given; `--no-entity-linking` turns it off.
No fuzzy matching.

| Full run, `--seed-mitre --export-pyg` | No linking | With linking |
|---|---|---|
| Nodes | 9,288 | **8,753** |
| Edges | 41,183 | 40,386 (more repeat observations merge) |
| Duplicate observations merged | 15,259 | 16,056 |
| Pairs carrying more than one relation (issue 16) | 0 | **11** |
| Weakly connected components | 614 | 595 |
| TIRE edge writes touching a MITRE node | 0 | 12,310 of 36,271 |
| Linked surface forms / distinct MITRE nodes / ambiguous | n/a | 535 / 305 / 6 |

Links by type: APT->Threat-Actor 225, MAL->Malware 220, TOOL->Malware 39, TOOL->Tool 29, ACT->Attack-Pattern 12,
MAL->Tool 10. Spot check (every 27th link) is all correct, including alias links (Sofacy->APT28,
Operation Saffron Rose->Ajax Security Team, "( APT ) 40"->APT40/Leviathan). The 6 ambiguous cases (e.g. "server",
"malware", "digital certificates", which are sub-technique names under several parents, and DNSMessenger,
an alias of two MITRE malware entries) are correctly left unmerged. Risk: generic ACT names that happen to be
unique (e.g. "web shell") are linked; there are only 12 ACT links, all listed in `entity_links.jsonl`.
Tests: `tests/test_entity_linking.py` (normalisation; name and alias links; incompatible types; near-miss
negative control; ambiguous logged and unmerged; revoked never a target; pipeline run: linked surface forms
never become nodes, TIRE edges end on MITRE nodes, every endpoint is a node).

### Design note: issue 9 (CyberNER claimed but unused)
*Evidence.* `SOURCE_REPUTATION["cyberner"] = 0.80` was the only reference; no code read CyberNER.
`../CyberNER/dataset/cyberner_combined_stix.csv` (word-level STIX 2.1 BIO tags) is in the repository.
*Decision (section 6 default: integrate only if the data is in the repo).* CyberNER has entity tags, not
relations, so it cannot feed graph edges; it is integrated as the NER evaluation set (`evaluate_ner.py`,
numbers above). The `cyberner` reputation constant is removed because no edge can carry that source. The
slide claim is corrected in `SLIDE_CORRECTIONS.md` (Stage 8).

Phase 2 impact: with linking (now the default with `--seed-mitre`) node count, node ids and edge count change,
and TIRE edges now attach to MITRE nodes (a single connected TIRE+MITRE graph rather than two islands).
Open question for the person: whether ACT->Attack-Pattern links on generic names are wanted at all.

## Stage 7: Phase 2 handoff (issue 8)

### Issue 8: snapshot not aligned with what Phase 2 reads: CONFIRMED, FIXED on the Phase 1 side
Evidence: the old snapshot held only `edge_index`, `edge_attr`, `num_nodes`, in NetworkX iteration order
(not time order), and no relation type, time, threshold weight, edge ids or node ids. Phase 2
(`train_tgn.load_threshold_weights`) therefore read `threshold_weight` from the JSONL EDGE lines by position.
On the current full run there are 56,442 EDGE lines for 40,386 edges, and that positional read gives the
wrong weight to **7,492** edges. Phase 2 also takes `num_relations` from the 16-label TIRE label map (the graph
has 18 relations) and draws relation ids at random. `to_pyg_data` returned the raw NetworkX graph on any
error, silently.
Fix (`InMemoryGraphStore.to_pyg_data`, only fields added; `edge_attr` meaning unchanged): edges sorted
chronologically; added `edge_type`, `relation_map`, `edge_time`, `edge_first_seen`, `edge_time_simulated`,
`threshold_weight`, `c_eff`, `threat_reliability`, `obs_count`, `edge_source`, `source_map`, `edge_ids`,
`node_ids`, `node_labels`, `reference_time`, `lambda_decay`, `dt_unit`. Metrics are recomputed at the fixed
reference time before export. The silent fallback is removed (errors now raise).
`HANDOFF.md` lists every field with dtype, shape and unit, the full-run numbers, and the 7 changes Phase 2
needs (not made: Phase 2 is read-only for this task).
Tests (`tests/test_handoff.py`, 400-sample run with MITRE): every snapshot edge equals the graph edge it names
(rebuilt from the JSONL log) on all fields; each graph edge appears once; dtypes/shapes; edges
non-decreasing in time; `first_seen <= edge_time`; reference time equals the manifest; node order equals
`tkg_node_index.json` key order. Negative control: the positional JSONL read is detected as misaligned.

Suite after Stage 7: **passed=61, failed=0, skipped=0** (MITRE seeding test deselected unless `--seed-mitre`).

Phase 2 impact: Phase 2 runs unchanged on the new snapshot (old fields keep their meaning), but its
threshold weights remain misaligned until it reads `data.threshold_weight`. With chronological order, the
last 15% (Phase 2's validation split) is all TIRE edges, whose times are simulated from file order.

## Stage 8: Final run and documentation (issue 17)

- **Neo4j `$hops`: CONFIRMED, FIXED, UNTESTED LIVE.** `MATCH ...-[r:RELATES*1..$hops]-...` is invalid Cypher
  (a parameter cannot be a variable-length bound). `Neo4jGraphStore.influence_query(hops)` accepts only an
  `int` in 1..5 (bools, strings, floats and injection strings are refused) and writes it into the query
  text; node ids stay a parameter. `tests/test_neo4j_query.py` (12 cases). No Neo4j server or driver is
  available here, so the live backend is untested.
- **Two clean runs.** `ingestion_pipeline.py --samples 100000 --seed-mitre --export-pyg` twice into the
  default `phase1_output/` (the first run's output was moved to `phase1_output_backups/`), with different
  `PYTHONHASHSEED` values. `tkg_mutations.jsonl`, `tkg_node_index.json`, `tkg_pyg_snapshot.pt`,
  `entity_links*.json*`, `rejected_triples.jsonl` and `flagged_triples.jsonl` are byte-identical; the
  manifests differ only in `backup_of_previous_output`; graph digest
  `3faa28f0255ecc10264ae8edd5e33c24034efe62bda73bfcceda836c6efc4b23`.
  The first attempt found a real defect: `entity_links.jsonl` differed between runs because `EntityLinker`
  iterated a Python set of aliases (order depends on the hash seed), so `matched_on` changed. Fixed (name
  first, then sorted aliases) with a test over 6 hash seeds that fails on the old code; the runs were then
  repeated (results above).
- **Retrain from scratch** with the README command (`python -X utf8 train_relation_extractor.py`, exit 0):
  `tire_oof_scores.json`, `split_membership.json`, `training_metrics.json`, `confusion_matrix.txt`,
  `label_map.json` byte-identical to the previous training; `fast_extractor.pkl` has identical
  coefficients and vocabulary (pickle bytes differ only in serialisation, so the committed file was kept).
- **Dataset facts** verified from the manifest: Enterprise ATT&CK 19.1 (collection modified 2026-05-12),
  2,196 MITRE nodes (446 revoked or deprecated), 20,171 relationships read. "v15: 9,417 nodes" is wrong on
  both counts: 9,417 was the old whole-graph node count.
- **README** rewritten: BERT, `--quick-check`, `--epochs` and `relation_extractor.pt` removed (none exist);
  every command in it was run.
- **SLIDE_CORRECTIONS.md**: 16 corrected claims with sources.
- phase2/ verified unchanged (SHA-256 of every file before and after).

## Final report

Branch `phase1-cleanup-fixes`, starting from `76b2549`. Not pushed; no PR.
Final suite: `python -X utf8 test_phase1.py --seed-mitre` -> **passed=75, failed=0, skipped=0**.

| Issue | Status | Evidence | Files changed | Tests |
|---|---|---|---|---|
| 1 Confidence of the wrong relation | FIXED | P(argmax) stored with the gold label; 824 of 37,598 OOF predictions differ from gold | features.py, triplet_extractor.py | test_extraction (2) pass |
| 2 Reversed TIRE direction | FIXED | tuple is [label, tail, head] (confirmed in JE_BERT_CRF.ipynb); edges were object -> subject | features.py, triplet_extractor.py, train_relation_extractor.py, analysis scripts | test_extraction (4) pass |
| 3 Scoring the training data | FIXED | production model scored the 70% it trained on | train_relation_extractor.py, ingestion_pipeline.py, models/tire_oof_scores.json | OOF zero-overlap + negative control pass |
| 4 Wall-clock decay, seconds vs per-hour lambda | FIXED | `time.time() - ts` in s with lambda per h; c_eff depended on run day and flush time | tkg_store.py, ingestion_pipeline.py, demo_decay.py | test_time_decay (4) pass |
| 5 Rejected triples created nodes | FIXED | 23 orphan nodes at baseline, 129 after Stage 3, 0 now | ingestion_pipeline.py, tkg_store.py | test_graph_structure (2) pass |
| 6 NER not used | FIXED | NER never ran in ingestion; NER labels did not match training type codes | triplet_extractor.py, ingestion_pipeline.py, evaluate_ner.py | test_raw_text (4) pass; NER typed F1 0.16-0.17 |
| 7 No entity linking | FIXED | TIRE and MITRE were separate islands | entity_linking.py, ingestion_pipeline.py | test_entity_linking (9) pass |
| 8 Snapshot misaligned with Phase 2 | FIXED (Phase 1 side) | Phase 2 positional JSONL read misassigns 7,492 of 40,386 weights | tkg_store.py, HANDOFF.md | test_handoff (3) pass; Phase 2 changes listed, not made |
| 9 CyberNER claimed, unused | FIXED | only a reputation constant referenced it | tkg_store.py, evaluate_ner.py | covered by NER evaluation |
| 10 Leakage test rebuilt the split | FIXED | test shuffled a set of all texts and compared it with itself | train_relation_extractor.py, features.py, test_phase1.py | leakage tests + negative control pass |
| 11 UQ test on raw[-100:] | FIXED | file tail is 70% training sentences | test_phase1.py | UQ test + negative control pass |
| 12 Skips counted as passes | FIXED | `passes += 1  # skip counts as pass` | test_phase1.py, pytest.ini, tests/test_runner.py | runner test (1/1/2) pass |
| 13 Calibration used other features | FIXED | no [E1]/[E2] markers, reversed types | diagnostics.py | calibration tests + negative control pass; ECE 0.097, not monotonic over 10 bins |
| 14 No type-pair baseline | FIXED | baseline beats the model (0.9984 vs 0.9630 test) | features.py, train_relation_extractor.py | baseline tests pass |
| 15 Non-reproducible runs | FIXED | log appended across runs (58,645 EDGE lines vs 57,153 for one run); uuid ids; wall-clock times | ingestion_pipeline.py, tkg_store.py | test_reproducibility pass; two clean runs byte-identical |
| 16 Merge key (u, v) | FIXED | DiGraph overwrote a second relation; 0 such pairs before linking, 11 after | tkg_store.py | test_graph_structure multi-relation pass |
| 17 Final run and docs | FIXED (Neo4j UNTESTED live) | `*1..$hops` invalid Cypher; README listed BERT and non-existent flags; slide facts wrong | tkg_store.py, README.md, SLIDE_CORRECTIONS.md, entity_linking.py | test_neo4j_query (12), hash-seed test pass |

### Before / after (full run)

| | Before cleanup | After |
|---|---|---|
| Nodes | 9,417 | 8,753 |
| Edges | 41,646 | 40,386 |
| Accepted / flagged / rejected | 35,441 / 1,541 / 616 | 34,843 / 1,428 / 1,327 |
| Orphan nodes | 23 | 0 |
| TIRE-MITRE links | 0 | 535 forms -> 305 MITRE nodes (6 ambiguous unmerged) |
| Pairs with 2+ relations kept | n/a (overwritten) | 11 |
| Relation classifier val / test | 0.970 (reversed direction, val only) | 0.960 / 0.963 |
| Type-pair baseline val / test | not measured | 0.9999 / 0.9984 |
| Calibration | "near-pass" with mismatched features | ECE 0.097, not monotonic over 10 bins |
| Tests | 25/25 (skips counted as passes) | 75 passed, 0 failed, 0 skipped |
| Two runs identical | no | yes (digest 3faa28f0...) |
| Snapshot fields | 3 | 20 |

### Choices made (section 6 defaults)
Thresholds and formulas unchanged. Snapshot: only fields added (edge order is now chronological, which
Phase 2's positional split assumes). Entity linking exact, compatible types, ambiguous unmerged, on by default
with `--seed-mitre`. CyberNER used for NER evaluation only. Neo4j kept, query fixed, untested. TIRE times are
simulated and labelled as such.

### Left for the person
1. Phase 2 changes in HANDOFF.md (threshold weights from the snapshot, 18 relations and true edge types,
   time input, and re-running Phase 2 on the new snapshot).
2. The type-pair result: decide how to present the classifier and c_NLP.
3. Whether generic ACT -> Attack-Pattern links (12) are wanted.
4. Untracked `FYP_P1structure.backup.txt` and the unreferenced scripts listed as NEEDS DECISION in Stage 0
   were left in place.
5. Neo4j needs a live test if it will be shown.

### How to undo
All work is on branch `phase1-cleanup-fixes`; `git checkout 76b2549` (or the previous branch) restores the
old state. Earlier `phase1_output/` folders are in `phase1_output_backups/` (git-ignored, never deleted).

## Pre-presentation checks (requested after the final report)

Suite after these fixes: `python -X utf8 test_phase1.py --seed-mitre` -> **passed=84, failed=0, skipped=0**.
The numbers in the earlier sections are kept as they were measured at the time; the current numbers are
here, in README.md, HANDOFF.md and SLIDE_CORRECTIONS.md.

### 1. Near-duplicate (augmented variant) leakage: CONFIRMED, FIXED
`dnrti_aug_stix2_je.json` is the augmented DNRTI set. Two kinds of repetition:
- the same sentence text in several samples (3,341 samples share 1,257 texts, some with different entity
  annotations). The exact-text split already kept these together;
- **variants with an entity swapped or a word changed**, e.g. "The APT41 will also use a compromised
  account ..." (train) and "The group will also use a compromised account ..." (val), or "... for the
  Cobalt , enabling ..." / "... for the OilRig , enabling ...". These were split apart.

Check (`check_near_duplicates.py`, rule in `features.variant_pairs`): two sentences are variants if they
are identical after masking entity spans with their type, or their raw token sets have Jaccard >= 0.8, or
their masked token sets have Jaccard >= 0.8 with both masked sentences at least 8 tokens long. On the old
split (5,398 sentences): 880 variant pairs, **430 across splits** (train-test 195, train-val 201,
val-test 34); **122 test and 133 val sentences had a variant in training**. (Masked-exact matches alone:
63 test and 63 val sentences, mostly IOC lines like "APT33 : <IP> <domain> .")

Fix: `features.variant_groups` joins variants into 4,642 groups (largest 50); `split_texts` and
`assign_folds` now place whole groups (train 3,780 / val 810 / test 808 sentences; folds 1,080 / 1,080 /
1,080 / 1,079 / 1,079). The saved `split_membership.json` records the group of each sentence. After
retraining: **0 variant pairs across splits and 0 across out-of-fold folds.**
Tests (`tests/test_variant_leakage.py`): entity-swap pair detected on a synthetic example; grouped split
and folds keep groups whole; no rule pair crosses the trained split; no rule pair crosses OOF folds;
negative control: the ungrouped split on the same data puts more than 100 variant pairs in different splits.

| Same model and settings | Old split (exact text) | New split (variant groups) |
|---|---|---|
| Model accuracy val / test | 0.9601 / 0.9630 | **0.9560 / 0.9590** |
| Type-pair baseline val / test | 0.9999 / 0.9984 | 0.9994 / 0.9999 |
| Majority baseline val / test | 0.3336 / 0.3999 | 0.4155 / 0.3698 |
| ECE (test) | 0.0970, not monotonic over 10 bins | **0.0860, monotonic** over 10 bins and 4 buckets |
| Policy buckets accuracy (test) | 0.604 / 0.898 / 0.975 / 0.995 | 0.559 / 0.872 / 0.974 / 0.997 |
| OOF c_NLP <0.5 / 0.5-0.7 / 0.7-0.9 / >=0.9 | 1,327 / 1,428 / 7,256 / 27,587 | 1,387 / 1,443 / 6,579 / 28,189 |
| Graph nodes / edges | 8,753 / 40,386 | 8,763 / 40,411 |
| Accepted / flagged / rejected | 34,843 / 1,428 / 1,327 | 34,768 / 1,443 / 1,387 |
| Weakly connected components | 595 | 596 |
| NER typed F1 on TIRE test sentences | 0.160 | 0.185 (different test sentences) |

The leakage inflated accuracy by about 0.4 points. Two clean runs after retraining are again byte-identical
(graph digest `1217ea03840048266e2c8766d1342ece388b773b4248c86f6811b82bdd95078b`).

### 2. Type-pair result on positive relations and macro-F1
`features.relation_scores`, recorded in `models/training_metrics.json` as `detailed_scores`.

| New split | Accuracy | Accuracy, positive relations only | Macro-F1 (16 labels) | Macro-F1, positive labels |
|---|---|---|---|---|
| Model, val | 0.9560 | 0.9699 | 0.8739 | 0.8682 |
| Type-pair baseline, val | 0.9994 | 0.9990 | 0.9991 | 0.9991 |
| Model, test | 0.9590 | 0.9804 | 0.9075 | 0.9043 |
| Type-pair baseline, test | 0.9999 | 0.9998 | 0.9998 | 0.9998 |

(Old split, for reference: model test 0.9630 / 0.9840 / 0.8827 / 0.8775; baseline test 0.9984 / 0.9973 /
0.9980 / 0.9980.) The baseline is not winning by predicting `noRelation`: it is as good on positive
relations and on macro-F1, where the model is much weaker on rare labels. Test:
`test_relation_scores_positive_only_and_macro_f1`.

### 3. Raw-text relations in both directions: CONFIRMED, FIXED
Cause: `TripletExtractor.extract` scored every ordered pair (i, j), i != j. In TIRE every entity pair is
annotated **once**, with the earlier entity as head (all 61,783 relations have head index < tail index;
entities are listed in text order in all 7,947 samples), and the label carries the direction (uses /
usedBy, targets / targetedBy). The classifier never saw a (later, earlier) pair, so it labelled the reverse
order with the inverse relation, and every pair became two edges.
Fix (supported by the gold data above): entities are sorted by position in the sentence and each pair is
scored once, earlier entity first. `examples/sample_reports.txt`: 6 edges -> 3 (APT28 uses Mimikatz,
Lazarus Group uses WannaCry, FIN7 affiliatedWith Carbanak). The NER still misses many entities (X-Agent,
Kaspersky) and tags Carbanak as a threat actor, so raw-text ingestion is a prototype.
Tests: `test_tire_gold_pairs_are_annotated_once_earlier_entity_first` (the data fact),
`test_each_pair_scored_once_earlier_entity_first`, negative control
`test_both_direction_checker_catches_old_behaviour`.

### 4. Time results
Confirmed and documented, no code change: TIRE timestamps are simulated (file order, 300 s steps), and
Phase 2's last-15% chronological validation slice is entirely TIRE. HANDOFF.md and SLIDE_CORRECTIONS.md
(row 18) say not to present it as forecasting over real time.

### 5. Commits and the issues they cover (history not rewritten)
The earlier summary said "one commit per issue"; that was not exact. Issues 1, 2 and 3 share one commit,
issues 10 to 14 share one, and the issue 4 code went in with issue 15.

| Commit | Issues | Content |
|---|---|---|
| 6edf37e | Stage 0/1 | audit report; removal of proven-unused imports and locals |
| 454c5a0 | 15, 4 (code) | fresh output dir, deterministic ids and times, run manifest; fixed reference time for decay |
| f2cd420 | 2, 1, 3 | relation direction, gold-relation confidence, out-of-fold scoring, retrain |
| f38cef9 | 10, 11, 13, 12, 14 | honest tests, shared-feature calibration, baselines |
| 5e0b403 | 14 | report correction (test majority baseline) |
| 6763ad3 | 5 | threshold gate before node creation; audit logs |
| b244263 | 16 | MultiDiGraph keyed by relation |
| 0a26d65 | 4 (report) | Stage 5 report section |
| 21b33f8 | 7 (+ 6 CLI wiring) | entity linking; `ingestion_pipeline.py` also carries the `--raw-text` wiring |
| 0c506cc | 6 | NER type mapping, raw-text mode, NER evaluation |
| 94f6b04 | 9 | CyberNER as NER evaluation; constant removed; Stage 6 report |
| 836095a | 8 | aligned chronological snapshot; HANDOFF.md |
| b70a0a9 | 17 | Neo4j `$hops` fix |
| ef14b6f | 7 (bug found by 17) | deterministic alias order in the entity linker |
| 67fb20d | 17 | README, SLIDE_CORRECTIONS.md, final report, snapshot |
| 746a10a | 2/3/10 follow-up, 14 follow-up | variant-grouped split and folds, retrain; positive-only accuracy and macro-F1 (one commit, both changes touch the training code) |
| b3d0843 | 6 follow-up | raw-text pairs scored once, earlier entity first |
| (this commit) | docs | report, README, HANDOFF, slide corrections, updated NER evaluation |

### 6. Every script run once (requested)
See `run_results/RESULTS.md` and `run_results/logs/`. 24 runs, 23 exit 0; `analyze_schema_ambiguity.py`
(an older, unreferenced analysis script) crashes on an empty subset, a pre-existing bug left as is. The older
analysis scripts rebuild the old exact-text split, so their accuracies are not current numbers. Correction
found: after entity linking, 106 MITRE edges are restated by TIRE and, under the existing latest-value merge
rule, carry TIRE values; SLIDE_CORRECTIONS.md row 4 fixed accordingly.

## Follow-up: MITRE precedence, old scripts, the `contains` class, clean runs

Suite: `python -X utf8 test_phase1.py --seed-mitre` -> **passed=89, failed=0, skipped=0**.
phase2/ unchanged (SHA-256 of all 12 files same as before the cleanup).

### 1. MITRE precedence on repeated edges: FIXED
When TIRE or raw text repeats a MITRE edge (same subject, object, relation), the edge now keeps MITRE's
source, c_NLP, reputation, timestamp and threshold weight. Only `obs_count` (and so corroboration) and the
per-source counts change; c_eff and R are computed from the kept values. Between non-MITRE sources the
latest observation still wins. Full run: 20,171 MITRE edges, **0 overwritten**; all **106** restated
edges keep MITRE values (324 observations on them; 218 TIRE repeats kept MITRE values, manifest
`mitre_values_kept_on_repeat`). Snapshot: 20,171 MITRE + 20,240 TIRE edges (was 20,065 + 20,346);
threshold weight 1.0 / partial / 0.3 = 36,239 / 3,410 / 762; new field `edge_n_sources` (106 edges = 2).
Nodes, edges and accepted / flagged / rejected unchanged. Tests: `tests/test_mitre_precedence.py`
(TIRE and raw-text repeats, the non-MITRE control, log replay, a negative control that detects a manual
overwrite, and a pipeline run). Commit df2b160.

### 2. Old analysis scripts
References were searched in all reports and docs. Cited, so **updated** (commit 1a185ef):
`analyze_schema_ambiguity.py`, `check_entity_leakage.py`, `verify_binary_gatekeeper.py` read the saved
split; the empty-subset crash is fixed; all exit 0. Current-split results: type pair -> relation 100%
deterministic in the annotations; 4-way ablation all features 0.9653, masked 0.9731, type pair only
0.9986, **context only 0.4149 = majority 0.4155** (old split: 0.4862). Binary relation-vs-none: types only
0.9997, context only 0.6761 (majority 0.5845). **Archived** with `git mv` (commit 0b8f4a5):
`check_leakage.py` (its 97.2% is the historical v1 figure), `verify_val_majority_baseline.py`,
`verify_relation_merge.py`, `diagnose_split_divergence.py`; see `archive/README.md`. Nothing deleted.

### 3. Why `contains` has val F1 0.00 (no tuning; production model unchanged)
`analyze_weak_class.py` (writes `models/weak_class_contains.json`):
- Counts: train 240 instances (80 sentences), val 43 (15), test 49 (22); 0.4-0.6% of each split.
- It is fully determined by type pair: e.g. FILE -> MAL has 196 train instances, all `contains`. The
  type-pair baseline gets 42 / 43 on val and 49 / 49 on test.
- The production model predicts val `contains` as noRelation 14, targetedBy 13, usedBy 10,
  associatedWith 3, monitoredBy 2, uses 1; **it predicts `contains` for nothing in val**. Test: 8 / 49
  correct. It gets only **79 of its own 240 training instances** right, so this is not lack of data or
  overfitting.
- The out-of-fold models (same settings, other training subsets) get it right: train 227 / 240,
  val 31 / 43, test 49 / 49.
- Cause: the saga solver stops at `max_iter=1000` without converging (ConvergenceWarning on every fit).
  The `contains` intercept is -12.37 against +2 to +4.4 for frequent classes, which outweighs its large
  type-pair weight. Diagnostic refit with the same settings on the same split
  (`diagnose_saga_convergence.py 1000 5000`, nothing saved): at 1000 iterations it reproduces the
  production numbers exactly (val 0.9560, macro-F1 0.8739); at 5000 iterations it is **still not
  converged**, the intercept is -0.93, `contains` is 36 / 43 on val and 49 / 49 on test, but overall val
  accuracy falls to 0.9384 and macro-F1 to 0.8644 (186 false `contains` on train).
- Conclusion: per-class results of this classifier depend on where the optimiser stops. That is an
  optimisation problem, not a data problem. Fixing it means changing training settings (more iterations
  until convergence, or another solver), which was not done because tuning was ruled out; it is listed
  for the person.

### 4. Clean runs
Two clean runs of `ingestion_pipeline.py --samples 100000 --seed-mitre --export-pyg` into
`phase1_output/` (the previous folder moved to `phase1_output_backups/`): `tkg_mutations.jsonl`,
`tkg_node_index.json`, `tkg_pyg_snapshot.pt`, both audit logs and both entity-link files are
byte-identical; `run_manifest.json` differs only in the backup folder path. Graph digest b62425f2...
Phase 2's positional JSONL read would now misassign 6,893 of 40,411 weights (HANDOFF item 1).

| Commit | Content |
|---|---|
| df2b160 | MITRE precedence, `edge_n_sources`, tests |
| 1a185ef | cited analysis scripts on the saved split; empty-subset fix |
| 0b8f4a5 | archive of four outdated scripts; `phase1_report.md` notes |
| 3aa569c | clean-run snapshot; README, HANDOFF, SLIDE_CORRECTIONS |
| (this commit) | `contains` analysis, convergence diagnostic, this section |

## Gap fixes (2026-12-08/09, branch `phase1-gap-fixes`)

Requested: fix the gaps left partial by the gap audit, run everything, share outputs. phase2/ was not
edited (the person decided this on 2026-12-08).

Suite: `python -X utf8 test_phase1.py --seed-mitre` with a live Neo4j server -> **passed=110, failed=0,
skipped=0**; `pytest research/tests` -> 11 passed. Two full runs (`--samples 100000 --seed-mitre
--export-pyg`) give byte-identical mutation log, node index, snapshot, audit logs, entity links and
self-loop log; graph digest afbb6e09... Previous output backed up to `phase1_output_backups/`.

| Gap | Status | What was done | Evidence |
|---|---|---|---|
| Relation model did not converge (`contains` val F1 0.00) | FIXED | liblinear, C=20, class_weight balanced, chosen on validation (research Stage 2 grid); the build fails if training does not converge | val / test 0.985 / 0.988 (was 0.956 / 0.959); `contains` val F1 0.84; ECE 0.042 (was 0.086); commit 13c498a |
| Entity linking recall 0.17 | IMPROVED | tier 2: mention dictionary learned from AnnoCTR **train** (157 entries, `build_link_dictionary.py`); tier 3: character n-gram fuzzy match, threshold 0.8 chosen on AnnoCTR dev | AnnoCTR test: P / R / F1 0.754 / 0.168 / 0.275 -> 0.818 / 0.325 / 0.465 (research Table 4.2). TACTIC mentions are still never linked; techniques only 0.23 recall. Full run: 762 surface forms linked (exact 535, dictionary 26, fuzzy 201); commit 3384ce5 |
| Edge times simulated | FIXED for dated input | a raw-text document may start with `DATE: <ISO 8601>`; its edges get that time with `edge_time_simulated=False`. `build_dated_reports.py` writes the 34 AnnoCTR test reports with their TimeML creation dates (2020-08-26 to 2022-02-03). MITRE already used STIX `modified` times | AnnoCTR run: 34 / 34 documents real-time, all extracted edges `time_simulated=False`. **TIRE has no dates, so TIRE edges stay simulated** and labelled so; commit 534f4a8 |
| Fine-tuned NER not in the pipeline | FIXED (opt-in) | `train_ner_tagger.py` saves the CySecBERT tagger (seed 0, epoch chosen on validation) to `models/ner_cysecbert/`; `--ner cysecbert` uses it for raw text; labels are TIRE type codes; entity confidence caps c_NLP | saved tagger: val 0.704, test strict typed span F1 0.697 (study: 0.697 ± 0.004 over 5 seeds). On the 34 AnnoCTR reports: rules score 335 pairs (149 accepted), tagger 10,575 (2,073 accepted). Because out-of-dataset precision is 0.10 to 0.19, **rules stay the default**; commits 6d4269a, 8c3d9b9 |
| CyberNER only used for evaluation | KEPT, by decision | CyberNER has entity tags but no relations, so it cannot feed the graph. It is the out-of-dataset NER test (research Table 3.3: tagger F1 0.17 on its CyNER part, 0.22 on its Attacker part; rules 0.17 overall). Adding it as NER training data needs a STIX-to-TIRE label mapping and is left as future work | research/RESULTS.md Stage 3 |
| Neo4j backend untested | FIXED | tested live against Neo4j Community 5.26.0 (Windows zip, Java 21; Docker Desktop failed to start on this machine). Credentials from `NEO4J_USER` / `NEO4J_PASSWORD`; an unreachable server now raises instead of silently writing JSONL; edges also store `time_simulated`, `threshold_weight`, `source_reputation` | `tests/test_neo4j_live.py`: round trip, idempotent MERGE, 1/2/3-hop influence query, unreachable server, pipeline run; commit 3dd7b60 |
| Phase 2 reads weights by log position, ignores edge types and times | NOT FIXED (phase2/ not edited, by decision) | the snapshot carries `threshold_weight`, `edge_type`, `edge_time`; HANDOFF.md lists the exact Phase 2 changes | positional read now misassigns 2,980 of 40,357 weights; Phase 2 results still come from the old snapshot |

### Found while testing: self-loop edges (FIXED)
310 TIRE triples had the same node at both ends, almost all `affiliatedWith` between aliases that entity
linking merges into one ATT&CK group (for example APT1 and Comment Crew); 182 sentences. They were
ingested as self-loops. They are now written to `self_loops_skipped.jsonl` and counted in the manifest
(`self_loops_skipped`), not ingested. Edges: 40,411 -> 40,357 (20,186 TIRE). `tests/test_self_loops.py`.

### Full-run numbers after the fixes
Nodes 8,599 (was 8,763; more aliases linked). Edges 40,357. Accepted / flagged / rejected 36,172 / 494 /
622 (was 34,768 / 1,443 / 1,387: the converged model is more confident; its calibration is better, ECE
0.042, and accuracy rises across the policy buckets 0.45 / 0.76 / 0.98 / 1.00). Threshold weight 1.0 /
partial / 0.3 = 38,516 / 1,587 / 254. MITRE edges restated by TIRE: 135, all keep MITRE values.

| Commit | Content |
|---|---|
| 13c498a | relation extractor: liblinear C=20, convergence guard |
| 3384ce5 | entity linking: dictionary + fuzzy tiers |
| 534f4a8 | raw text: real publication times |
| 6d4269a | raw text: fine-tuned NER tagger option |
| 3dd7b60 | Neo4j: live tests, env credentials, no silent fallback |
| ca85e2d | linking test update |
| 6fc60a5 | research: NER 5 seeds, end to end, linking table |
| 8c3d9b9 | self-loops skipped and logged; rules default NER |
| (this commit) | final snapshot, README / HANDOFF / this section |
