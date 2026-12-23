# Phase 2 report: audit, repair and re-run (11 Dec 2026)

Work done on the Mac copy of FYP-B9 (`~/Downloads/FYP-B9/datasets_1/Final_project`), Apple M2 Pro,
CPU only, Python 3.11.4, torch 2.15.0, torch_geometric 2.8.1 (fresh venv; the Mac had no torch).
Code is on branch `phase2-audit-repair` of the git repo in `phase2/` (baseline commit `363e501` = code as found).
**Every number below is read from a JSON file written by the runs listed in section 6.** Nothing is hardcoded.

**Bottom line.** The repaired pipeline runs end to end and is tested (32/32 tests pass), but the
Phase 2 targets are **not met** under a valid protocol: validation Hits@10 is **0.097 ± 0.003**
(target 0.70), Tier-1 ransomware Hits@10 is **0.054 ± 0.005**, and the model beats a non-learned
popularity baseline only slightly on validation (MRR 0.046 vs 0.040) and loses to it on Tier 1.
Phase 2 should not be called complete or successful on these numbers. The Phase 3 embedding
export was generated: **[8599, 128]** (not [9417, 128]; the graph has 8,599 nodes now).

## 1. Audit

Full table with evidence: [AUDIT.md](AUDIT.md). Summary: 14 findings confirmed, 6 partly confirmed
(#3, #4, #5, #17, #18, #19), none rejected, plus 5 extra issues (A1–A5). The most important:

* #1 threshold weights read from the JSONL by position: wrong on 2,980 of 40,357 edges.
* #6 the confidence weight did not scale neighbour messages: with all weights 0, embeddings still moved by 0.425.
* #10 validation "Hits@10" ranked 1 positive against 1 negative, so it was 1.0 by construction.
* #11 Tier 1 ranked against 10 random negatives: a random scorer gets 0.909.
* #14 Tier 2 never read the test edge features, so L2 noise and L3 "adversarial features" could not change any score.
* A1 the saved checkpoint and metrics were from the old 9,417-node snapshot (a 3-epoch quick check, val acc 0.538).

Why 6 are "partly": #3 timestamps now exist in Phase 1 but Phase 2 ignored them; #4 the node order is correct
today but was never checked; #5 the split is already chronological but validation is 100% TIRE and 4,058/6,053
validation edges touch an unseen node; #17 zero-day used generators but training had no seed at all;
#18/#19 the slides and final report are not on this Mac, so only code and saved JSON could be checked.

## 2. Corrections

One fix per finding, with the code location and test: [FIX_PLAN.md](FIX_PLAN.md). In short:

* Data: every per-edge field read from the snapshot, with fail-fast checks (shape, policy, reputation vs source,
  corroboration vs obs_count, relation ids, time order, node ids vs node index). No padding or defaults.
* Model: attention conv where w = c_nlp · a · τ · w_thr scales the whole message; τ uses real edge age with a
  learned rate and offset; relation embeddings in the encoder; relation-aware Hadamard + MLP decoder;
  content features (hashed name + type) and degree instead of node-id embeddings. 64-d edges, 128-d nodes,
  2 layers × 4 heads kept.
* Training: chronological 85/15 split; each batch's whole TIRE report removed from message passing; filtered
  1-vs-all softmax (every node a negative); AdamW, warm-up + cosine, grad clip 1.0; checkpoint picked on
  filtered MRR of a fixed 1,000-edge validation subset; results reported on the other 5,053 validation edges.
* Evaluation: filtered ranking against all 8,599 nodes, head and tail prediction, Hits@1/5/10 and MRR, random
  expectation and a popularity baseline on the same queries; seen-vs-unseen breakdown; Tier 1 retrained without
  a curated ransomware set; Tier 2 L1/L2/L3 rebuilt; Tier 3 with reference groups; MITRE and relation ablations.
* Reproducibility: per-stream `torch.Generator`s, 3 seeds, mean ± std, checkpoints carry config, snapshot
  SHA-256 and split info; plots only from saved JSON and fail if any is missing.

## 3. Files changed / added (phase2/)

| File | Status |
|---|---|
| `phase2_data.py` | new: aligned loading, validation, split, content features, encoding graph |
| `tgn_model.py` | rewritten |
| `ranking.py` | new: negatives, filtered ranking, metrics, baselines |
| `train_tgn.py` | rewritten (`--no-relations`, `--no-mitre`, `--resume`, `--quick-check`) |
| `zero_day_test.py` | rewritten (`--tier1-only`, `--skip-tier1`, `--resume`) |
| `plot_phase2_results.py` | rewritten; outputs `plots/` |
| `export_embeddings.py` | new: Phase 3 export |
| `run_phase2.sh`, `resume_phase2.sh` | new: full run / resume after interruption |
| `tests/test_phase2.py` | new: 32 tests |
| `AUDIT.md`, `FIX_PLAN.md`, `PHASE2_REPORT.md` | new |

Old outputs replaced on 2026-12-11: the pre-audit `models/tgn_phase2.pt`, `models/*.json` and `plots/*.png` (invalid protocol) were moved to `Final_project/backups/phase2_old_outputs_20261211T151812Z/` (also zipped). The repaired run's outputs are canonical: checkpoints, metrics and the Phase 3 export under `runs/`, figures under `plots/`.
No Phase 1 code was changed.

## 4. Tests

`tests/test_phase2.py`, 32 tests: alignment (threshold weight, truncated fields, relation ids, node-id order,
Δt), chronological split, zero-weight = no-edge, monotone weight scaling, composite weight components, temporal
decay, unseen-node features, relation ids change scores, report-level batching, supervised-edge masking (spied
on every training encode), filtered/typed negatives, full-softmax masking, metric math, ties, trivial old
protocol vs new, filtered ranking, ransomware exclusions, Tier-1 training excludes ransomware edges, 3-hop MITRE
chains, L2 changes inputs, L3 new indices, generator independence, seed reproducibility, plots fail without
results, no hardcoded numbers in the plot script.

Output (`runs/logs/pytest.log`, after the full run): `32 passed in 2.52s`.

Phase 1 suite (`python -m pytest` in `phase1/`): 102 passed, 7 skipped, 1 failed because `transformers` was not
installed; after installing it, `tests/test_ner_backend.py` gives 4 passed.

## 5. Phase 1 re-run

Before the run, `phase1/phase1_output/` was copied to
`phase1_output_backups/phase1_output_mac_before_rerun_20261211T111426Z/` (the pipeline also moved it to
`phase1/phase1_output_backups/phase1_output_20261211T111432Z/` by itself).
`python -X utf8 ingestion_pipeline.py --samples 100000 --seed-mitre --export-pyg`: exit 0, 8.2 s wall,
log `Final_project/phase1_rerun_console.log`. Result: 8,599 nodes, 40,357 edges; **every snapshot field is
identical** to the previous snapshot (checked tensor by tensor). The manifest's `graph_digest` differs
(`a4a5e5…` vs `afbb6e…`), but no tensor or count does. The file's SHA-256 now starts `0e862f1f9fc4`.

## 6. Experimental results

Runs (all on the snapshot with SHA-256 `0e862f1f9fc4…`, CPU, 2 threads per job, 4 jobs in parallel):

| Run | Command | Output |
|---|---|---|
| main | `train_tgn.py --seeds 0 1 2 --run-name main` | `runs/main/summary.json`, `runs/main/seed*/metrics.json` |
| no relations | `... --run-name no_relations --no-relations` | `runs/no_relations/` |
| no MITRE | `... --run-name no_mitre --no-mitre` | `runs/no_mitre/` |
| Tier 1 | `zero_day_test.py --seeds 0 1 2 --tier1-only` | `runs/zero_day/tier1_seed*/metrics.json` |
| Tiers 2–3 | `zero_day_test.py --seeds 0 1 2 --skip-tier1` | `runs/zero_day/summary.json`, `tier23_seed*.json` |
| export | `export_embeddings.py` | `runs/main/phase3_node_embeddings.pt` |

Started 11:35 UTC. The Mac slept at about 12:37; main seed 2 and Tier-1 seed 2 were lost and re-run from
scratch with `--resume` (finished seeds reused) at 13:20, under `caffeinate`. Ended 13:37 UTC
(`runs/logs/timing.txt`). Per-seed training time: main 30.0 / 21.0 / 15.5 min (early stopping at best epochs
18, 13, 13 + 6), no-relations 12.7–16.8 min, no-MITRE 11.8–13.1 min, Tier 1 16.2–24.1 min; Tiers 2–3 19 s.

### 6.1 Validation (link prediction)

Chronological split: train 34,304 edges (20,171 MITRE + 14,133 TIRE), validation 6,053 edges (**all TIRE, all
simulated times**), 4,058 touching a node never seen in training. Ranking against all 8,599 nodes, filtered,
head + tail. Report subset = 5,053 validation edges not used for checkpoint selection. Mean ± std over 3 seeds.

| Model | MRR | Hits@1 | Hits@5 | Hits@10 |
|---|---|---|---|---|
| **TGN (main)** | **0.0462 ± 0.0012** | 0.0193 ± 0.0008 | 0.0640 ± 0.0008 | **0.0971 ± 0.0032** |
| no relation embedding | 0.0180 ± 0.0006 | 0.0047 ± 0.0005 | 0.0215 ± 0.0015 | 0.0391 ± 0.0025 |
| no MITRE edges in training | 0.0453 ± 0.0008 | 0.0196 ± 0.0004 | 0.0624 ± 0.0016 | 0.0940 ± 0.0020 |
| popularity baseline (no learning) | 0.0402 ± 0.0009 | 0.0160 ± 0.0010 | — | 0.0912 ± 0.0009 |
| random scorer (expected) | 0.0011 | 0.0001 | 0.0006 | 0.0012 |

Breakdown for the main model: edges whose two nodes were both seen in training (1,669 of the report subset)
Hits@10 **0.198 ± 0.005**, MRR 0.095; edges with an unseen node (3,384) Hits@10 **0.047 ± 0.003**, MRR 0.022.
Whole validation set (6,053): MRR 0.0463 ± 0.0009, Hits@10 0.0975 ± 0.0026.
Learned decay rate λ ≈ 0.00094–0.00096 per hour (initialised at 0.001), learned offset ≈ 0 h.

**Is Hits@10 ≥ 0.70 reached under the valid protocol? No.** It is 0.097, about 7× below target, and only
0.006 above the popularity baseline.

Reading the ablations: relation embeddings matter (removing them cuts MRR by 61%). Removing MITRE edges from
training changes almost nothing, which is expected here because validation contains no MITRE edges.

### 6.2 Tier 1: label novelty (ransomware)

Curated set: 49 nodes (`runs/zero_day/ransomware_nodes.json`). The old substring rule matched 50; 15 of those
were false positives and are now excluded (*Archive via Utility*, *Archive Collected Data*, *ZIP archive*,
*RAR archive*, *PowerArchiver 2019*, *continued access*, *HIVE*, *EDB'S HIVE*, …), and 14 real ones it missed
are now included (*SamSam*, *Akira*, *Clop*, *Petya*, *Locky*, *Babuk*, *Egregor*, *.WCRY*, …).
759 held-out edges. A separate model per seed was trained without any of them.

| | MRR | Hits@1 | Hits@10 |
|---|---|---|---|
| TGN trained without ransomware | 0.0275 ± 0.0019 | 0.0116 ± 0.0034 | **0.0542 ± 0.0053** |
| same model, MITRE edges removed from encoding graph | 0.0092 ± 0.0019 | — | 0.0169 ± 0.0030 |
| popularity baseline | 0.0410 | — | 0.0935 |
| random scorer | — | — | 0.0012 |

Tier 1 fails the 0.70 target and is **below** the popularity baseline. MITRE edges carry most of what the model
gets right here (Hits@10 drops from 0.054 to 0.017 without them).

### 6.3 Tier 2: structure novelty (3 seeds, main checkpoints)

| Level | What it is | Result |
|---|---|---|
| L1 | 100 real 3-hop MITRE paths (300 edges), removed from the encoding graph and ranked; these edges were training targets | MRR 0.203 ± 0.017, Hits@10 0.419 ± 0.036 |
| L2 | σ = 0.15 noise on every edge feature (mean |Δ| 0.088; 29% of threshold weights changed) + 20% of edges rewired; 500 validation queries | MRR 0.048 → 0.042, Hits@10 0.104 → 0.089; query-node embedding cosine clean vs perturbed 0.980 |
| L3a | 1,822 real validation nodes never seen in training; 3,384 queries | MRR 0.022, Hits@10 0.047 |
| L3b | 50 synthetic nodes at new indices with synthetic names, 100 FLAGGED-tier edges | mean link probability 0.855 ± 0.081 (FLAGGED features) vs 0.985 (same structure, MITRE-like features); real validation edges 0.854 |

L3b refutes the old "adversarial link score 0.0021 PASS" claim: under this model, edges of invented nodes with
FLAGGED features get the **same** link probability as real validation edges. Edge features do change the
score (0.855 → 0.985 with MITRE-like features), but the model does not reject the adversarial subgraph.

### 6.4 Tier 3: escalation (max cosine to known-malicious type centroids < 0.40)

| Group | Escalated |
|---|---|
| L1 chain nodes | 0.502 ± 0.015 |
| L2 query nodes (perturbed) | 0.741 ± 0.021 |
| L3a unseen real nodes | 0.937 ± 0.017 |
| L3b synthetic new nodes | 0.260 ± 0.072 |
| reference: known malicious training nodes | 0.041 ± 0.013 |
| reference: Course-of-Action training nodes | 0.576 ± 0.228 |
| reference: all training nodes | 0.653 ± 0.011 |

The 0.40 rule escalates 65% of ordinary *training* nodes and only 26% of invented malicious-looking nodes. It
separates "malicious-type" from "other-type" nodes; it is **not** a working novelty detector at this threshold.

### 6.5 Phase 3 export

`runs/main/phase3_node_embeddings.pt`: `embeddings` [8599, 128] (finite), `node_ids`, `node_labels`, snapshot
SHA-256, checkpoint `runs/main/seed0/model.pt`, encoded with all 40,357 edges at `reference_time`.
**[9417, 128] was not generated**: 9,417 is the old snapshot's node count, and that snapshot is not on this Mac.

### 6.6 Figures (`plots/`, all read from the JSON above)

`fig1_training_curves.png`, `fig2_validation_ranking.png`, `fig3_tier1_ransomware.png`, `fig4_tier2_3.png`,
`fig5_threshold_weights.png`.

## 7. Corrections needed in slides / report (#18, #19)

Slides and the final report were not on this Mac, so this list is from the code, the old saved JSON and the
old plot defaults; check each slide against it.

* Any "100% / 1.000 validation Hits@10": remove. It was 1 positive vs 1 negative. Replace with 0.097 ± 0.003.
* Tier-1 "Hits@10 0.98 / 0.985 PASS": remove. Random scoring gave ~0.91 under that protocol; the model also
  saw the ransomware edges in training. Replace with 0.054 ± 0.005 (fails the 0.70 target).
* "0.0021 adversarial link score, correctly rejected": remove. The old code never read the adversarial
  features. Under the repaired protocol the adversarial edges score 0.855, the same as real edges.
* Tier-2 cosines 0.772/0.521/0.682 (plot defaults) or 0.7209/0.4165/0.5369 (old JSON): replace with section 6.3/6.4.
* Training loss curves 0.6005… / 0.284…: replace with `fig1_training_curves.png` (a different loss now).
* "41,646 edges", "9,417 nodes", "35,640 / 5,281 / 725" threshold counts, "37,598 triplets", "56 ransomware
  nodes / 754 edges": replace with 40,357 edges, 8,599 nodes, 38,516 / 1,587 / 254, 49 nodes / 759 edges.
* Do not describe validation as forecasting over real time: all validation edges are TIRE edges with simulated
  timestamps.

## 8. Remaining limitations

* The target metric is far from reached. The main reasons are in the data split: validation is entirely later
  TIRE reports, 67% of validation edges involve a node never seen in training, and many targets are one-off
  surface strings (hashes, file names, IPs) that no model can rank highly from a name.
* TIRE timestamps are simulated (file order), so "temporal" here means file position for TIRE.
* No separate test split: 85/15 as briefed. The checkpoint is selected on 1,000 validation edges and results
  are reported on the other 5,053, but the same validation period informed design choices during development
  (decoder and masking choices were made after dev runs on seed 0).
* Training-period message passing is a snapshot (Δt to the training cut-off), not strictly causal per event.
* The learned temporal offset stayed at 0 and λ stayed near its initial value; the temporal term is not shown
  to help (no ablation of it was run).
* Tier-3 cosine threshold 0.40 is not calibrated (see 6.4).
* Only 3 seeds; all seeds share the same split (the checkpoint-selection subset differs per seed).
* Phase 1 manifest `graph_digest` differs between the Windows and Mac runs although every tensor is identical;
  not investigated.
