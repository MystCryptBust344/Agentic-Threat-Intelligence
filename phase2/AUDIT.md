# Phase 2 audit (Stage 1)

Audited on 2026-12-11, on the Mac copy of FYP-B9 (`~/Downloads/FYP-B9/datasets_1/Final_project`),
against the code as found (git baseline commit `363e501` in `phase2/`). No code was changed before this
table was written.

## What was measured, and on what data

* **Phase 1 snapshot on this machine is the NEW one** (`phase1_output/tkg_pyg_snapshot.pt`, 9 Dec 2026):
  **8,599 nodes, 40,357 edges**, 21 fields including `edge_type`, `relation_map` (18 relations),
  `edge_time`, `threshold_weight`, `node_ids`, `node_labels` (see `phase1/HANDOFF.md`).
  Edge order is chronological (`edge_time` non-decreasing: checked, True).
* **The saved Phase 2 outputs were produced on the OLD snapshot** (9,417 nodes, 41,646 edges), which is
  not on this machine: `models/tgn_phase2.pt` has `node_emb.weight` [9417,128], `relation_emb` [16,128],
  and was a `--quick-check` run (3 epochs, batch 64), saved at **epoch 1** with `val_acc = 0.538`
  (near chance). `training_metrics.json` (18 Sep) has 3 epochs; `zero_day_metrics.json` (29 Sep).
  The old checkpoint cannot be used with the new snapshot: node *i* is a different entity in each.
* The line numbers quoted in the audit brief do not all match the files here (the brief was written
  against another revision). The table gives the lines in the files as found.
* Measurements were made with a fresh venv (Python 3.11.4, torch 2.15.0, torch_geometric 2.8.1) on an
  Apple M2 Pro, using the original Phase 2 code.

## Table

| ID | Code evidence (file:line, measured numbers) | Verdict | Severity | Correction needed | Depends on |
|---|---|---|---|---|---|
| 1 | `train_tgn.py:69-109` and `zero_day_test.py:93-110` read `threshold_weight` from every `EDGE` line of `tkg_mutations.jsonl` **by position**, then pad/truncate to E. Current log: **56,837 EDGE lines for 40,357 edges**; positional read disagrees with `data.threshold_weight` on **2,980 of 40,357** edges (positional counts 39,023 / 1,150 / 184 vs true 38,516 / 1,587 / 254). `plot_phase2_results.py:116` hardcodes 35,640 / 5,281 / 725 and `:351` "41,646 TKG Edges" (old snapshot). The "1,019 correctly aligned" figure belongs to the old snapshot and cannot be re-measured here. | **Confirmed** | Critical | Use `data.threshold_weight` with shape/range assertions; read all counts from the snapshot. | — |
| 2 | Random relation ids: `train_tgn.py:231` (pos), `:237` (neg), `:318`/`:322` (val); `zero_day_test.py:243`, `:252`, `:530`. `num_relations = len(label_map.json)` = 16 (`train_tgn.py:373`, `zero_day_test.py:682`) although the snapshot has **18 relations** and a true `edge_type` per edge (bincount: `uses` 24,007, `targets` 3,199, … `attributed-to` 26). | **Confirmed** | Critical | Use `data.edge_type`, `num_relations = len(data.relation_map)`. | — |
| 3 | `train_tgn.py:256` passes `delta_t_hours=None`; `tgn_model.py:190-192` turns None into zeros, so temporal importance is one constant for all edges (measured: single value 0.99309). Phase 1 **does now export** `edge_time`, `reference_time`, `dt_unit="hours"`; "Phase 1 exports no timestamps" was true only of the old snapshot. | **Confirmed** (time unused); timestamp part **not confirmed** for current snapshot | High | Compute Δt = (t_ref − edge_time)/3600 per edge, relative to the encoding time of each split. Report that TIRE times are simulated. | — |
| 4 | `zero_day_test.py:135-141` uses the key order of `tkg_node_index.json` as node index, never checked. Measured on current files: key order **equals** `data.node_ids` (True), so no wrong nodes today, but nothing would catch a mismatch. | **Partly** (latent) | Medium | Use `data.node_ids` / `data.node_labels`; assert index keys equal `node_ids`. | — |
| 5 | `train_tgn.py:118-154` slices the first 85% of edges positionally. On the current snapshot edge order **is** chronological (`edge_time` monotone), so the slice is a time split; "grouped by source" does not hold now (true only of the old snapshot). Measured consequence: train = 34,304 edges, val = 6,053, **val is 100% TIRE** (MITRE 0 / TIRE 6,053) with simulated times; **4,058 of 6,053 val edges have an endpoint never seen in train**. | **Partly** | High | Keep chronological split but make it explicit (sort by `edge_time`, assert), report the source composition, and evaluate unseen-node edges with an inductive encoder. | 3, 9 |
| 6 | `tgn_model.py:326` multiplies only the 64-d edge embedding by the composite weight; in `TransformerConv` the edge embedding is *added* to key and value, so the neighbour term W_v·x_j passes at full strength. Measured (untrained model, current snapshot): setting **every** weight to 0 still changes node embeddings vs. a graph with no edges by mean |Δh| = **0.425**. | **Confirmed** | Critical | Scale the whole message by w = c_nlp·α·τ·w_thr (custom conv). | — |
| 7 | `train_tgn.py:249-257` encodes on the full training `edge_index` and samples positives from the same edges (`:225`): each supervised edge is visible in message passing (label leakage). | **Confirmed** | High | Hold out the supervised batch's edges from the message-passing graph. | 6 |
| 8 | `train_tgn.py:161-174`: uniform `randint` negatives; `edge_index` argument unused; no filtering of true edges; no hard/type-aware negatives. | **Confirmed** | Medium | Filtered corruption of head/tail, plus degree-/type-matched hard negatives. | 2 |
| 9 | `tgn_model.py:271` `nn.Embedding(num_nodes, 128)` is the only node input; no content features. 4,058/6,053 val edges touch an unseen node, whose embedding is an untrained random vector. | **Confirmed** | Critical | Content-derived node features (type + name text hashing) so unseen nodes get a representation. | — |
| 10 | `train_tgn.py:339-348`: Hits@10 is computed over **1 positive + 1 negative**, so rank ≤ 2 ≤ 10 and Hits@10 = 1.0 by construction (saved JSON: 1.0, 1.0, 1.0). Best checkpoint chosen by `val_loss` (`:462`) with random relations; saved checkpoint = epoch 1, val_acc 0.538. | **Confirmed** | Critical | Filtered ranking against many candidates, Hits@1/5/10 + MRR; select checkpoint on val MRR. | 2, 8 |
| 11 | `zero_day_test.py:233-263`: 1 positive vs **10** random negatives, `rank <= k` with k=10 ⇒ a hit unless the positive is last of 11; random-scorer expectation = 10/11 = **0.909**. Positives are `rw_edges[:200]` (first 200 by edge order, not a sample). | **Confirmed** | Critical | Rank against all candidate tails (filtered); report random baseline alongside. | 10 |
| 12 | `zero_day_test.py:694-699` loads the ordinary checkpoint, trained on the train split which contains ransomware edges; masking happens only at encode time (`:209-213`). Old checkpoint is also on 9,417 nodes. | **Confirmed** | Critical | Retrain a separate Tier-1 model with ransomware nodes' edges removed from training. | 13 |
| 13 | `zero_day_test.py:77-81,129-142` substring match. Current snapshot: **50 nodes** matched (755 edges); **14** match only `"hive"` inside "archive" (e.g. *Archive Collected Data*, *ZIP archive*, *RAR archive*, *PowerArchiver 2019*), **1** matches `"conti"` in *continued access*; 16 keywords. (Old snapshot: 56 nodes / 754 edges.) | **Confirmed** | High | Curated list with word-boundary matching and explicit exclusions; save the list. | — |
| 14 | Tier 2: `_score_test_subgraph` (`zero_day_test.py:504-588`) **never uses the test edge features** `ea`/`tw` — only node ids on frozen `h_train`. So L2's σ=0.15 noise (`:488`) and L3's "adversarial features" (`:317-322`) cannot change any score. L1 (`:334-386`) takes the first neighbour of the first 50 adjacency keys: ≤2 edges per chain (2-hop), not 3-hop, and not restricted to MITRE. L3 remaps ids by `% num_nodes` (`:453`): 8599..8648 → nodes 0..49, which are MITRE *Course-of-Action* nodes. | **Confirmed** (and worse than stated) | Critical | L1 real 3-hop MITRE paths; L2 perturb inputs the encoder actually reads; L3 new nodes with content features, encoded with the new subgraph. | 6, 9 |
| 15 | No Hits@1, Hits@5, MRR anywhere (grep). MITRE ablation only via optional `--ablate-mitre` on Tier 1 with the leaky protocol. | **Confirmed** | High | Compute and save all metrics; MITRE ablation always run. | 10, 11 |
| 16 | `plot_phase2_results.py:31-59` hardcoded defaults used silently on any exception (`:73-75`, `:111-112`); `:59` "Hits@10 = 0.9800 [PASS]"; `:116` threshold counts, `:121` c_nlp counts, `:303/:335` "37,598", `:390` "Hits@10 across 20 epochs: 1.000", `:410` [56, 754, 200], `:193` "Best ckpt (epoch 2)", `:211` "98.1% final". Also accuracy is multiplied by 100 **twice** (`:67` and `:199`). | **Confirmed** | High | Plot only from saved JSON; fail loudly if missing. | 15 |
| 17 | `train_tgn.py` sets **no seed** (global `torch.randint` at `:225,231,234,237,315-322`), so training is not reproducible. `zero_day_test.py` does use per-function `torch.Generator`s (`:238,308,480,517`), so "global RNG reseeded" is not what this revision does; seed 42 is reused for two streams. No multi-seed runs. | **Partly** | Medium | Per-stream generators from one base seed; ≥3 seeds with mean/std. | — |
| 18 | Saved JSON vs. plot defaults disagree: epoch 1-3 loss JSON 0.2842/0.1390/0.1123 vs defaults 0.6005/0.2746/0.1794; Tier-2 cos JSON 0.7209/0.4165/0.5369 vs defaults 0.772/0.521/0.682; link score JSON 0.928/0.747/1.7e-5 vs default 0.8676/0.7558/0.0021. Tier-1 JSON 0.98. The slides are not on this machine, so slide-vs-JSON could not be checked directly. | **Partly** (JSON vs plot defaults confirmed; slides unseen) | High | Regenerate all numbers from real runs; quote only saved JSON. | 16 |
| 19 | Code-level overclaims: `zero_day_test.py:553` "CORRECTLY REJECTED by link predictor", `:571-576`, docstring `:25-38` (features are never read, see 14); `plot_phase2_results.py:390` "Hits@10 across 20 epochs: 1.000" (an artefact, see 10). The "0.0021" value is the plot default. Slide wording itself not on this machine. | **Confirmed** (code); slides unseen | High | Remove claims; report results with baselines. | 10, 14 |
| 20 | No relation-embedding ablation anywhere. | **Confirmed** | Medium | Train/evaluate a variant with the relation input removed. | 2 |

## Additional issues found

| ID | Evidence | Severity |
|---|---|---|
| A1 | Saved checkpoint/metrics were made on the old 9,417-node snapshot; with the current 8,599-node snapshot every node index refers to a different entity, so all saved Phase 2 numbers are void for the current graph. | Critical |
| A2 | Tier-2 "malicious centroid" (`zero_day_test.py:417-421`) = mean of the first 100 MITRE edge sources (with repeats), which are Course-of-Action (mitigation) nodes first — not a malicious cluster. Cosine uses `h_src` only. | High |
| A3 | `build_tgn_from_pyg_snapshot` (`tgn_model.py:396`) hardcodes `num_relations=16`. | Low |
| A4 | Checkpoint stores no snapshot digest/node count check at load; `zero_day_test.py:686-692` silently falls back to an untrained model when no checkpoint exists. | Medium |
| A5 | No Phase 3 embedding export exists ([N,128] file). | Medium |

## Phase 1 interface

No Phase 1 change is needed: the current snapshot already provides `threshold_weight`, `edge_type`,
`relation_map`, `edge_time`, `reference_time`, `node_ids`, `node_labels`. Phase 2 must read them.
Node names (for content features) are in `tkg_node_index.json`, whose key order equals `node_ids`.
