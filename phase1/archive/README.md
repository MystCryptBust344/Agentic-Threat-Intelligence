# Archived analysis scripts

These scripts are kept for the record and are **not part of the current pipeline or tests**. Nothing was
deleted; they were moved here with `git mv`, so their history is intact. Their output does not describe
the current split, model or graph.

They read paths relative to the working directory, so run them from `phase1/`, for example
`python -X utf8 archive/check_leakage.py`. Their output from the last run (before the move) is in
`run_results/RESULTS.md`, rows 10, 13, 19 and 20.

| Script | What it did | Why it is archived | Replaced by |
|---|---|---|---|
| `check_leakage.py` | Showed that the v1 **instance-level** split put the same sentence in train and val (the "97.2%" figure in `phase1_report.md` and the specification) | It rebuilds that historical leaky split on purpose, and its model step reads a pickle key (`'model'`) that no longer exists, so it skips that step. The 97.2% figure is **historical** (v1 split); it does not describe the current split | `check_near_duplicates.py` (exact and near-duplicate variants across splits; 0 on the current split) |
| `verify_val_majority_baseline.py` | Checked the binary majority baseline on val against hard-coded values | Rebuilds the old exact-text split (val 8,519 instances) and checks hard-coded numbers from it. Not cited anywhere | `models/training_metrics.json` `baselines` (majority and type-pair baselines on the saved split) |
| `verify_relation_merge.py` | Checked that the old (source, target) merge lost no relation | Written for the old merge key. Since issue 16 the key is (source, target, relation), so the 11 pairs that carry two relations are kept as two edges, and this script reports them as a `[FAIL]`. Not cited anywhere | `run_manifest.json` `counts.pairs_with_multiple_relations`; the merge tests in `tests/` |
| `diagnose_split_divergence.py` | Explained the old MITRE / TIRE record counts | Its explanatory text is stale (the "23,265 records" it explains does not add up: 2,196 node + 20,171 edge records = 22,367). Not cited anywhere | `run_manifest.json` `counts`; `HANDOFF.md` |

The other analysis scripts were **not** archived:

- `analyze_schema_ambiguity.py`, `check_entity_leakage.py`, `verify_binary_gatekeeper.py` are cited in
  `phase1_report.md`, so they were updated to read the saved, variant-grouped split
  (`models/split_membership.json`); `analyze_schema_ambiguity.py` no longer crashes on an empty subset.
- `check_production_tkg_determinism.py`, `demo_decay.py`, `final_diagnostics.py`,
  `inspect_pyg_features.py`, `sweep_pdfs_for_stale_numbers.py`, `verify_label_map.py` read the current
  outputs and still run correctly, so they stay where they are.
