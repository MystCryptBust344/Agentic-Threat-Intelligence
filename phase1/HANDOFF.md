# Phase 1 to Phase 2 handoff

This file describes exactly what Phase 1 gives Phase 2, and what Phase 2 must change to use it
correctly. Phase 2 code was **not** edited during the Phase 1 cleanup.

## How the snapshot is produced

```powershell
python -X utf8 ingestion_pipeline.py --samples 100000 --seed-mitre --export-pyg
```

Outputs in `phase1_output/` (an existing folder is moved to `../phase1_output_backups/` first):

| File | Content |
|---|---|
| `tkg_pyg_snapshot.pt` | PyG `Data` object described below (load with `torch.load(path, weights_only=False)`, because it holds Python lists and dicts) |
| `tkg_mutations.jsonl` | every node and edge **observation** in arrival order (more EDGE lines than graph edges, because repeat observations merge) |
| `tkg_node_index.json` | node id -> node record; key order equals `data.node_ids` |
| `run_manifest.json` | seed, inputs and SHA-256, ATT&CK version, reference time, counts, graph digest |
| `rejected_triples.jsonl`, `flagged_triples.jsonl` | audit logs; rejected triples are not in the graph |
| `entity_links.jsonl`, `entity_links_ambiguous.json` | TIRE entity -> MITRE node links, and cases left unmerged |

## Snapshot fields

E = number of graph edges, N = number of nodes. All per-edge tensors share the same edge order.

| Field | dtype | shape | Meaning / unit |
|---|---|---|---|
| `edge_index` | int64 | [2, E] | row 0 = subject (head) node index, row 1 = object (tail) node index |
| `edge_attr` | float32 | [E, 3] | unchanged from before: col 0 `c_nlp` (raw extraction confidence; 1.0 for MITRE; out-of-fold P(gold) for TIRE), col 1 `source_reputation` (MITRE 1.0, TIRE 0.70), col 2 `ln(1+obs_count) / ln(1+max obs_count)` |
| `num_nodes` | int | | N |
| `edge_type` | int64 | [E] | relation index; name via `relation_map` |
| `relation_map` | dict str->int | | all relations present in the graph, sorted by name (18 in the full run: 16 TIRE labels minus `noRelation`, plus MITRE `attributed-to`, `mitigates`, `subtechnique-of`) |
| `edge_time` | float64 | [E] | time of the latest observation of this edge, UTC epoch **seconds** |
| `edge_first_seen` | float64 | [E] | time of the first observation, UTC epoch seconds |
| `edge_time_simulated` | bool | [E] | True for TIRE edges (TIRE has no timestamps: 2026-05-12T14:00Z + 300 s per sample in file order); False for MITRE (STIX `modified` time) and for `--raw-text` documents with a `DATE:` header (real publication time) |
| `threshold_weight` | float32 | [E] | Phase 1 policy gate: 1.0 if c_nlp >= 0.90, c_nlp if 0.70-0.90, 0.3 if 0.50-0.70 (flagged). Rejected triples (< 0.50) are not in the graph |
| `c_eff` | float32 | [E] | `c_nlp * exp(-lambda_decay * dt)`, dt = (reference_time - edge_time) / 3600, in **hours** |
| `threat_reliability` | float32 | [E] | `(c_eff + source_reputation) / 2` |
| `obs_count` | int64 | [E] | number of merged observations of this (subject, object, relation) |
| `edge_n_sources` | int64 | [E] | number of distinct sources that stated this edge (added in the MITRE-precedence change; 2 for the 106 MITRE edges that TIRE restates) |
| `edge_source` | int64 | [E] | index into `source_map` |
| `source_map` | dict str->int | | `mitre-attack`, `tire` (and `extracted` for `--raw-text` runs) |
| `edge_ids` | list[str] | E | id of the latest observation: STIX relationship id for MITRE, `tire:<sample>:<relation>` for TIRE; matches `edge_id` in `tkg_mutations.jsonl` |
| `node_ids` | list[str] | N | node id of each node index (`Label::stix-id` for MITRE, `TYPE::surface form` for unlinked TIRE entities) |
| `node_labels` | list[str] | N | node type (MITRE label or TIRE type code) |
| `reference_time` | float | | fixed "now" for decay, UTC epoch seconds (default: latest input timestamp); also in `run_manifest.json` |
| `lambda_decay` | float | | 0.01 per hour |
| `dt_unit` | str | | `"hours"` |

**Edge order is chronological** by `edge_time` (ties keep insertion order), so a positional split is a
time split. **Node order** is graph insertion order: MITRE nodes first, then TIRE nodes in order of first
observation.

Graph is a multigraph keyed by relation: the same (subject, object) pair can carry several relations
(11 pairs in the full run with entity linking).

**Merge rule for repeat observations.** A repeat of the same (subject, object, relation) raises
`obs_count` (and so the corroboration column). Between non-MITRE sources the latest observation's
values are kept. **MITRE takes precedence**: when TIRE or raw text repeats an edge that MITRE stated, the
edge keeps MITRE's source, c_nlp, reputation, timestamp and threshold_weight; only `obs_count` and the
per-source counts change, and `c_eff` and `threat_reliability` are computed from the kept values. In the
full run this applies to 106 MITRE edges (218 TIRE observations); before this rule they carried TIRE values.

## Full-run numbers (current code, `--samples 100000 --seed-mitre --export-pyg`)

| | Old snapshot (committed before cleanup) | New snapshot |
|---|---|---|
| Nodes | 9,417 | 8,599 |
| Edges | 41,646 | 40,357 (20,171 MITRE + 20,186 TIRE; 135 MITRE edges also stated by TIRE) |
| Fields | edge_index, edge_attr, num_nodes | the 21 fields above |
| threshold_weight 1.0 / partial / 0.3 | not in snapshot | 38,516 / 1,587 / 254 |
| Edge time range | not in snapshot | MITRE 2026-04-14 to 2026-05-05 (real), TIRE 2026-05-12 to 2026-06-09 (simulated) |

## What Phase 2 must change (not done: the person decided on 2026-12-08 that phase2/ is not edited)

1. **threshold_weight** (`train_tgn.load_threshold_weights`): it reads `threshold_weight` from the JSONL
   EDGE lines by position. There are 56,837 EDGE lines for 40,357 edges, so position i of the log is not
   edge i of the snapshot: in the full run, **2,980 of 40,357** edges get the wrong weight that way.
   Use `data.threshold_weight` instead. (`tests/test_handoff.py::test_positional_jsonl_read_is_detected_as_misaligned`
   demonstrates this.)
2. **Relations** (`train_tgn.py`, `tgn_model.py`): `num_relations = len(label_map.json)` = 16 TIRE labels,
   and relation ids for positives are drawn at random. Use `num_relations = len(data.relation_map)` (18)
   and the true `data.edge_type`.
3. **Time** (`train_tgn.py` passes `delta_t_hours=None`): use
   `(data.reference_time - data.edge_time) / 3600` (hours) if the TGN should see time.
4. **Chronological split** (`build_train_val_split`): now valid because edges are sorted by time. Note what
   it means: every MITRE edge is older than every TIRE edge, so the last 15% (validation) is entirely TIRE,
   and TIRE times are simulated from file order. This is a split by source and file position, not a real
   temporal hold-out. **Do not present Phase 2 validation results as forecasting over real time.**
5. **Node order** (`zero_day_test.find_ransomware_nodes`): it uses the key order of `tkg_node_index.json`
   as node index. That order now equals `data.node_ids` (tested), but use `data.node_ids` /
   `data.node_labels` directly.
6. **Counts in plots** (`plot_phase2_results.py` title "41,646 TKG Edges"): read the count from the
   snapshot (40,357 now).
7. Phase 2 must be re-run on the new snapshot; old checkpoints index 9,417 nodes.

## Check

`python -X utf8 -m pytest tests/test_handoff.py` builds a 400-sample snapshot and checks, edge by edge,
that every snapshot field equals the graph edge it names (rebuilt from `tkg_mutations.jsonl`), that edge
times are non-decreasing, that dtypes and shapes are as listed, and that node order equals the node index.
