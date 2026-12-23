# Phase 1: every script run once (2026-12-05)

Branch `phase1-cleanup-fixes`, Windows, system Python 3.13, `python -X utf8 <script>` from `phase1/`.
Full output of each run is in `run_results/logs/` (one file per run, with the command, exit code and
time). 24 runs: **23 exited 0, 1 failed** (`analyze_schema_ambiguity.py`).

After the runs, every committed result was unchanged: all files in `models/` and
`phase1_output/tkg_pyg_snapshot.pt` byte-identical, except `fast_extractor.pkl`, whose retrained model has
identical coefficients and vocabulary (only the pickle bytes differ, so the committed file was kept).

## Main pipeline (current code and current split)

| # | Command | Exit | Time | Exact result |
|---|---|---|---|---|
| 01 | `train_relation_extractor.py` | 0 | 1,253 s | 5,398 sentences, 61,783 instances; train/val/test 3,780 / 810 / 808 sentences (43,617 / 9,846 / 8,320 instances). **val_acc 0.9560, test_acc 0.9590**; majority val 0.4155. Type-pair baseline val 0.9994, test 0.9999. Positive-only accuracy: model val 0.9699 / test 0.9804, baseline 0.9990 / 0.9998. Macro-F1: model val 0.8739 / test 0.9075, baseline 0.9991 / 0.9998. Weakest classes (val F1): contains 0.00 (43 instances), monitoredBy 0.46. OOF c_NLP <0.5 / 0.5-0.7 / 0.7-0.9 / >=0.9 = 1,387 / 1,443 / 6,579 / 28,189, mean 0.9053; no unseen gold labels. ConvergenceWarning on every fit (unchanged hyperparameters). |
| 02 | `test_phase1.py --seed-mitre` | 0 | 259 s | **passed=84, failed=0, skipped=0** |
| 03 | `ingestion_pipeline.py --samples 100000 --seed-mitre --export-pyg` | 0 | 25 s | **8,763 nodes, 40,411 edges**; accepted / flagged / rejected 34,768 / 1,443 / 1,387 (92.5% / 3.8% / 3.7%); 15,971 repeat observations merged; c_NLP mean 0.9053, std 0.1589, 891 distinct values; 535 entity links to 305 MITRE nodes, 6 ambiguous; snapshot identical to the committed one |
| 04 | `ingestion_pipeline.py --seed-mitre --raw-text examples/sample_reports.txt --output-dir run_results/raw_text_output` | 0 | 10 s | 3 triples, all accepted (c_NLP 0.981 to 0.997): APT28 uses Mimikatz, Lazarus Group uses WannaCry, FIN7 affiliatedWith Carbanak; all 6 entities linked to MITRE. 2 of the 3 already exist in MITRE and merged. The summary prints "UQ signal: COLLAPSED" only because 3 values are too few for that check |
| 05 | `diagnostics.py` | 0 | 4 s | Held-out test, P(gold) on 5,243 positive relations: mean 0.9072, std 0.1586, accepted / flagged / rejected 4,857 / 185 / 201. Calibration on 8,320 instances: accuracy 0.9590, **ECE 0.0860**, model under-confident above 0.3; accuracy monotonic over 10 bins and 4 buckets (0.559 / 0.872 / 0.974 / 0.997). NER sanity 5/5 PASS |
| 06 | `evaluate_ner.py` | 0 | 7 s | TIRE test sentences: typed P 0.688 / R 0.107 / F1 0.185; untyped F1 0.193. CyberNER: typed P 0.636 / R 0.098 / F1 0.170; untyped F1 0.187 |
| 07 | `check_near_duplicates.py` | 0 | 29 s | 880 variant pairs among 5,398 sentences; **0 across splits** |
| 12 | `demo_decay.py` | 0 | 5 s | c_NLP 0.92: c_eff 0.9200 at 0 h, 0.5693 at 48 h; R 0.8100 vs 0.6346 |
| 15 | `inspect_pyg_features.py` | 0 | 16 s | snapshot 8,763 nodes, 40,411 edges, edge_attr [40411, 3]: c_NLP min 0.5002 / mean 0.9667, reputation mean 0.8490, corroboration mean 0.2348 |
| 18 | `verify_label_map.py` | 0 | 3 s | PASS, 16 classes match |
| 21-24 | `features.py`, `entity_linking.py`, `tkg_store.py`, `triplet_extractor.py` | 0 | <5 s | library modules, no output (import check only) |

## Older analysis scripts (kept from before the cleanup)

These were listed as "needs your decision" in the Stage 0 audit. **They rebuild the old split themselves
(exact text, no variant grouping: train 43,996 / val 8,519 instances), so their accuracies are not the
current numbers.**

| # | Command | Exit | Exact result | Note |
|---|---|---|---|---|
| 08 | `analyze_schema_ambiguity.py` | **1** | Type pair -> relation deterministic for 100% of 61,783 instances. Full-dataset ablation: types+text 0.9728, masked text 0.9772, **type pair only 0.9987**, context only 0.4862 (majority 0.3336). Then **crashes** (IndexError): the "ambiguous subset" is empty and the script takes the majority of an empty list | pre-existing bug; the "empty subset guard" from an earlier commit does not cover this path. Not fixed (not asked) |
| 09 | `check_entity_leakage.py` | 0 | Same 4-way ablation: 0.9728 / 0.9772 / **0.9987** / 0.4862; entity strings add -0.4 pp | old split |
| 10 | `check_leakage.py` | 0 | Top similar val/train pairs have similarity 1.0000 (exact duplicates); then `[SKIP] Could not load model: 'model'` | uses an instance-level `train_test_split` (the historical leaky split it was written to show) and an old pickle key; its "clean val_acc" step does not run. Under the current split identical sentences are always in the same split (07) |
| 11 | `check_production_tkg_determinism.py` | 0 | Current graph: 297 type pairs, 281 deterministic (39,737 edges, 98.3%), 16 ambiguous (674 edges, 1.7%), e.g. Malware -> ACT: uses 188, associatedWith 12 | the graph is no longer 100% type-deterministic once MITRE types and linking are in |
| 13 | `diagnose_split_divergence.py` | 0 | MITRE: 20,171 edges kept, 157 skipped (unmapped relation), 697 skipped (endpoint not a node); 2,196 node + 20,171 edge records = 22,367 (the old "23,265 records" claim does not add up) | stale explanatory text |
| 14 | `final_diagnostics.py` | 0 | Name variants across types (e.g. "eternalblue" in 5 node ids); NER on 7,947 samples: 4,728 entities, 0 flagged as garbage by its heuristic | heuristic only |
| 16 | `sweep_pdfs_for_stale_numbers.py` | 0 | 0 stale numbers in both Action Plan PDFs | its pattern list does not include the numbers corrected in SLIDE_CORRECTIONS.md |
| 17 | `verify_binary_gatekeeper.py` | 0 | 327 type pairs: 207 only positive, 120 only noRelation, 0 mixed. Binary relation-vs-none: types+text 0.9894, **type pair only 0.9995**, context only 0.7447 | old split |
| 19 | `verify_relation_merge.py` | 0 | prints **[FAIL]**: 11 node pairs carry more than one relation | expected now: since the issue 16 fix these are kept as separate edges, which this old script (written for the old (source, target) merge) reports as a conflict |
| 20 | `verify_val_majority_baseline.py` | 0 | old split: val 8,519 instances, binary majority 0.6664, PASS against its hard-coded expected values | old split |

## Found while checking these results

The new MITRE / TIRE edge counts led to one correction. After entity linking, TIRE restates **106 MITRE
relationships** (218 observations). The existing merge rule keeps the latest observation's values, so those
106 edges now count as TIRE edges and carry the TIRE c_NLP and reputation 0.70 instead of MITRE's 1.0.
SLIDE_CORRECTIONS.md row 4 said these 106 were MITRE duplicates; that is corrected. Whether MITRE values
should win when TIRE repeats a MITRE edge is a design choice that was left as it is.

**Update:** MITRE now takes precedence (commit df2b160): the 106 edges keep MITRE's values. Rows 08, 09
and 17 were re-run on the current split (`run_results/logs/upd_*.log`, CLEANUP_REPORT follow-up 2), and
rows 10, 13, 19 and 20 are now in `archive/`.
