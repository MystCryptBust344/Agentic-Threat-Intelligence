# Phase 1: Temporal Knowledge Graph (TKG) ingestion

Builds the threat knowledge graph that Phase 2 trains on: MITRE ATT&CK (structured) plus TIRE relation
annotations (text), with a confidence score per edge, a threshold policy, and time decay.
What Phase 2 receives is described in [HANDOFF.md](HANDOFF.md). The cleanup of this phase, with evidence
for every change, is in [CLEANUP_REPORT.md](CLEANUP_REPORT.md).

All commands below were run on Windows from this folder with the system Python 3.13
(`python -X utf8 ...`) and finished without error.

## Architecture

```
  TIRE sentences (gold entities)          raw text (--raw-text)
        |  out-of-fold P(gold relation)         |  tiered NER -> classifier P(predicted)
        +-------------------+-------------------+
                            v
              entity linking to MITRE (exact name / alias, compatible type)
                            v
  DualLayerTKG.ingest_triplet()
    |- threshold gate (before any node is created)  -> ACCEPTED / FLAGGED / REJECTED
    |- c_eff = c_NLP * exp(-lambda * dt), dt in hours to a fixed reference time
    |- R     = (c_eff + source_reputation) / 2
    +- InMemoryGraphStore (NetworkX MultiDiGraph keyed by relation;
    |    a repeat of a MITRE edge keeps MITRE's values, only obs_count grows)
           | flush
           +- JSONLGraphStore (append-only log, default) or Neo4jGraphStore (untested)
                            v
  tkg_pyg_snapshot.pt for Phase 2 (edges in time order)
```

## Data (paths relative to this folder)

| Input | Path | Facts (from `phase1_output/run_manifest.json`) |
|---|---|---|
| TIRE (DNRTI, STIX2 types) | `../TIRE/dnrti_aug_stix2_je.json` | 7,947 samples, 5,398 distinct sentences, 37,598 gold relations |
| MITRE ATT&CK | `../enterprise-attack.json` | Enterprise ATT&CK **19.1** (collection modified 2026-05-12): 2,196 nodes (446 revoked or deprecated, kept as nodes but never linked to), 20,171 relationships |
| CyberNER | `../CyberNER/dataset/cyberner_combined_stix.csv` | used only to evaluate the NER (it has entity tags, not relations) |

## Files

| File | Purpose |
|---|---|
| `features.py` | shared TIRE parsing (relation direction), feature strings, split and fold assignment, baselines |
| `train_relation_extractor.py` | TF-IDF + logistic regression relation classifier; sentence-grouped split; 5-fold out-of-fold scores |
| `triplet_extractor.py` | tiered rule-based NER, gold-relation scoring, raw-text extraction |
| `entity_linking.py` | links extracted entities to MITRE nodes |
| `tkg_store.py` | the graph: stores, metrics, MITRE parser, PyG export |
| `ingestion_pipeline.py` | end-to-end run; writes `phase1_output/` |
| `diagnostics.py` | held-out calibration (reliability table, ECE) and confidence distribution |
| `evaluate_ner.py` | NER precision / recall / F1 on TIRE test sentences and CyberNER |
| `check_near_duplicates.py` | augmented-variant leakage check across train/val/test |
| `analyze_weak_class.py` | read-only report on one weak relation class (default `contains`): counts per split, type pairs, what it is predicted as |
| `analyze_schema_ambiguity.py`, `check_entity_leakage.py`, `verify_binary_gatekeeper.py` | ablations cited in `phase1_report.md` (type pair only / masked text / context only); read the saved split |
| other `*.py` analysis scripts | standalone checks on the current outputs (`check_production_tkg_determinism.py`, `demo_decay.py`, `inspect_pyg_features.py`, `verify_label_map.py`, ...) |
| `archive/` | four outdated scripts kept for the record; see `archive/README.md` |
| `test_phase1.py`, `tests/` | pytest suite; the runner prints passed / failed / skipped separately |

## Commands

### 1. Train the relation extractor (about 12 minutes on a laptop CPU)
```powershell
python -X utf8 train_relation_extractor.py
```
Writes `models/fast_extractor.pkl`, `label_map.json`, `split_membership.json`, `tire_oof_scores.json`,
`training_metrics.json`, `confusion_matrix.txt`. Seeded (42); a retrain gives the same scores.
`--folds N` changes the number of out-of-fold folds (default 5).

### 2. Run the tests
```powershell
python -X utf8 test_phase1.py
```
Runs everything except the slow MITRE seeding test (add `--seed-mitre` to include it). A subset:
`--test-db`, `--test-model`, `--test-ingestion`, `--test-uq`, `--test-ner`, `--test-leakage`,
`--test-calibration`. `python -X utf8 -m pytest` runs the same suite with plain pytest output.

### 3. Build the graph and the Phase 2 snapshot
```powershell
python -X utf8 ingestion_pipeline.py --samples 100000 --seed-mitre --export-pyg
```
`--samples` caps the number of TIRE samples (default 50; 100000 means all 7,947). An existing
`phase1_output/` is moved to `phase1_output_backups/<timestamp>/` first, never deleted.
Other options: `--reference-time 2026-06-09T04:10:00+00:00` (decay "now"; default is the latest input
timestamp), `--no-entity-linking`, `--output-dir DIR`, `--neo4j-uri bolt://localhost:7687` (needs the `neo4j` driver,
a server, and the password in the `NEO4J_PASSWORD` environment variable; `NEO4J_USER` defaults to `neo4j`).
An unreachable server is an error, not a silent switch to JSONL. Tested live against Neo4j Community
5.26.0 (Windows zip, Java 21, no Docker): set `NEO4J_TEST_URI` and `NEO4J_PASSWORD` and run
`pytest tests/test_neo4j_live.py`. On Windows, if Bolt fails with "Unable to establish loopback
connection", add `server.jvm.additional=-Djdk.net.unixdomain.tmpdir=<a short path>` to `conf/neo4j.conf`.

### 4. Ingest raw text instead of TIRE
```powershell
python -X utf8 ingestion_pipeline.py --seed-mitre --raw-text examples/sample_reports.txt
```
Documents are separated by blank lines. A document may start with a line `DATE: 2021-07-14` (ISO 8601);
its edges then carry that real publication time (`edge_time_simulated=False`). Undated documents get
simulated times like TIRE. A dated corpus of the 34 AnnoCTR test reports (dates from each report's TimeML
creation time) is built with `python build_dated_reports.py`. Entities come from the rule-based tiers by default (`--ner rules`: precision about 0.65,
recall about 10%, see step 6) or from the fine-tuned CySecBERT tagger (`--ner cysecbert`; train it once
with `python -X utf8 train_ner_tagger.py`, about 1 hour on 12 CPU cores; weights in
`models/ner_cysecbert/`, git-ignored, metrics in `models/ner_cysecbert/ner_metrics.json`). The tagger
reaches 0.70 strict typed span F1 on TIRE test but only 0.17 to 0.23 on other corpora (precision 0.10 to
0.19; research/RESULTS.md, Stage 3), so it finds many more entities on new reports, many of them wrong.
The manifest records which NER was used. Raw-text extraction on new reports is still a **prototype**. Each entity pair in a sentence is scored once, earlier
entity first, as in the TIRE annotations.

### 5. Calibration and confidence diagnostics (held-out test split)
```powershell
python -X utf8 diagnostics.py
```

### 6. NER evaluation
```powershell
python -X utf8 evaluate_ner.py
```
Writes `models/ner_eval.json`.

### 7. Near-duplicate (augmented variant) leakage check
```powershell
python -X utf8 check_near_duplicates.py
```
Writes `models/near_duplicate_report.json` (0 variant pairs across splits on the current split).

## Confidence policy (unchanged)

| c_NLP | threshold_weight | Status |
|---|---|---|
| >= 0.90 | 1.0 | ACCEPTED |
| 0.70 to 0.90 | c_NLP | ACCEPTED |
| 0.50 to 0.70 | 0.3 | FLAGGED (in the graph, also listed in `flagged_triples.jsonl`) |
| < 0.50 | none | REJECTED (only in `rejected_triples.jsonl`; creates no node or edge) |

For TIRE, c_NLP is the out-of-fold probability of the gold relation (each sentence is scored by a model
that never saw it). For raw text it is the probability of the predicted relation, capped at 0.65 when an
entity is a Tier 2 candidate.

## Formulas (unchanged)

```
c_eff = c_NLP * exp(-0.01 * dt)      dt = (reference_time - edge time) in hours
R     = (c_eff + source_reputation) / 2      reputation: MITRE 1.0, TIRE 0.70, extracted 0.70
```

Repeat observations of the same (subject, object, relation) merge into one edge and raise its
`obs_count`. If MITRE stated the edge, its source, c_NLP, reputation, timestamp and threshold weight are
kept when TIRE or raw text repeats it (106 edges in the full run); otherwise the latest observation's
values are kept. c_eff and R are computed from the kept values.

## Results of the current full run

| | Value | Source |
|---|---|---|
| Nodes | 8,599 (2,196 MITRE + 6,403 TIRE) | `run_manifest.json` |
| Edges | 40,357 (20,171 MITRE + 20,186 TIRE); 135 MITRE edges are also stated by TIRE and keep MITRE's values | snapshot `edge_source`, `edge_n_sources` |
| TIRE relations accepted / flagged / rejected | 36,172 / 494 / 622 (plus 310 alias self-loops logged in `self_loops_skipped.jsonl`, not ingested) | `run_manifest.json` |
| Entity links | 762 TIRE surface forms to 345 MITRE nodes (exact 535, dictionary 26, fuzzy 201), 6 ambiguous left unmerged. On AnnoCTR test: precision 0.82, recall 0.33 (exact only: 0.75 / 0.17) | `entity_links*.json*` |
| Relation classifier accuracy, val / test (augmented variants kept in one split) | 0.985 / 0.988 (liblinear, C=20, converged; chosen on validation) | `models/training_metrics.json` |
| Entity-type-pair lookup baseline, val / test | **0.9994 / 0.9999** (beats the classifier; also on positive-only accuracy and macro-F1) | `models/training_metrics.json` |
| Calibration on test: ECE | 0.042 (monotonic over the 4 policy buckets; not over 10 bins, because the 4 instances in [0.2, 0.3) are all correct) | `diagnostics.py` |
| Weakest relation class | `contains`: val F1 0.84 (was 0.00 under the unconverged saga solver; see CLEANUP_REPORT, gap fixes) | `models/training_metrics.json` |
| NER typed F1, TIRE test / CyberNER: rule-based | 0.185 / 0.170 | `models/ner_eval.json` |
| NER strict typed span F1, TIRE test: fine-tuned CySecBERT (5 seeds) / saved tagger | 0.697 ± 0.004 / 0.697; out of dataset 0.17 to 0.23 | research/RESULTS.md Table 3.1, 3.3; `models/ner_cysecbert/ner_metrics.json` |

Two clean runs give byte-identical `tkg_mutations.jsonl`, `tkg_node_index.json`, `tkg_pyg_snapshot.pt`
and audit files; the graph digest is stored in the manifest.

## Output files (`phase1_output/`)

| File | Content |
|---|---|
| `tkg_mutations.jsonl` | append-only log of every node and edge observation, in arrival order |
| `tkg_node_index.json` | node id -> record (key order = snapshot node order) |
| `tkg_pyg_snapshot.pt` | PyG snapshot for Phase 2 (fields in `HANDOFF.md`) |
| `run_manifest.json` | seed, inputs and hashes, ATT&CK version, reference time, counts, graph digest |
| `rejected_triples.jsonl`, `flagged_triples.jsonl` | audit logs |
| `self_loops_skipped.jsonl` | triples whose two ends are one node (aliases merged by entity linking, or two mentions of one entity); logged, not ingested |
| `entity_links.jsonl`, `entity_links_ambiguous.json` | entity linking decisions |
