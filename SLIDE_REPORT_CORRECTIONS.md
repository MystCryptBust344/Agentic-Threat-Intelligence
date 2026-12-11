# Corrections needed in the final report (audit findings #18 / #19)

Source checked: `Agentic_TI_Final_Report.tex` (and its compiled `.pdf`) on `main`.
No slide deck (`.pptx` / `.key`) is in the repository, so only the report is covered here.
The `.tex` and `.pdf` are **not edited** on this branch; this file lists what to change.

Every "new value" below comes from files committed on this branch:
`phase2/PHASE2_REPORT.md`, `phase2/runs/**/summary.json`, `phase2/runs/**/metrics*.json`
and the Phase 1 snapshot `phase1/phase1_output/tkg_pyg_snapshot.pt`
(re-run on 2026-12-11). Nothing is copied from the old report.

## Why the old numbers cannot stay

The old Phase 2 code (still on `main`) evaluated with flaws documented in `phase2/AUDIT.md`:
validation negatives drawn so the true tail was almost always ranked top (Hits@10 = 1.0),
the Tier-1 test ranked against a tiny candidate set, the "ransomware" set was a substring
match (e.g. "hive" in "archive"), and the L3 adversarial score was computed on node ids
taken modulo N (it scored real nodes, not adversarial ones). Accuracy/BCE loss on a
1:1 sampled task is not a ranking metric. The repaired protocol is filtered ranking
against all 8,599 nodes, both directions, 3 seeds, compared against random and popularity baselines.

## Line-by-line

| Line(s) | Report says | Should say (this branch) |
|---|---|---|
| 89, 192, 197, 229, 353 | 9,417 nodes, 41,646 edges, `[41646 x 3]` | 8,599 nodes, 40,357 edges, `edge_attr [40357 x 3]` (current Phase 1 snapshot) |
| 181-184 | c_nlp tiers 25,673 / 9,768 / 1,541 / 616 | Snapshot `threshold_weight` tiers: 38,516 full / 1,587 partial / 254 flagged (rejected edges are not in the graph). Re-derive the percentages from these counts |
| 90, 252-253, 334, 336 | 20 epochs, epoch-2 checkpoint on val loss, train acc 98.15%, loss 0.5935 -> 0.0636 | Up to 25 epochs, early stopping (patience 6); checkpoint selected on validation **MRR** (1,000-edge selection subset). Drop accuracy/BCE rows: not ranking metrics |
| 254, 335 | Validation Hits@10 = 100% "perfect ranking", PASS vs >= 70% | Validation Hits@10 = **0.097 +/- 0.003**, MRR 0.046 (3 seeds). Popularity baseline 0.091, random 0.001. **Target of 0.70 not met: FAIL** |
| 263, 274 | "16 ransomware families"; 56 nodes / 754 edges / 200 evaluated | Curated word-boundary set: **49 nodes, 759 edges, all edges evaluated**; old rule had 15 false positives and missed 14 families |
| 91, 275, 337, 354 | Tier-1 Hits@10 = 99.00%, PASS | Tier-1 Hits@10 = **0.054 +/- 0.005**, MRR 0.028; popularity baseline 0.094. **FAIL** (below baseline) |
| 275 | Deterministic via `torch.manual_seed(42)` | Per-stream `torch.Generator`s, seeds 0/1/2, mean +/- std reported |
| 293 | L1: link 0.8357, cos 0.766, escalation 19.2% | L1 (3-hop MITRE chains): MRR 0.203, Hits@10 0.419; escalation rate 0.50 |
| 299-300 | L2: link 0.7218, cos 0.483, escalation 46.0% | L2 (input perturbation): MRR 0.048 -> 0.042, Hits@10 0.104 -> 0.089; escalation 0.74 |
| 305-306, 91, 338, 354 | L3 adversarial link score 0.0019 "CORRECTLY REJECTS", PASS | L3b link probability **0.855** (FLAGGED-style features) vs 0.985 (MITRE-like) vs 0.854 for real edges: **not rejected, FAIL**. L3a Hits@10 0.047 |
| Tier 3 | escalation claims | Escalation (centred cosine, threshold 0.40): L1 0.50, L2 0.74, L3a 0.94, L3b 0.26; known malicious 0.04, Course-of-Action 0.58, all train nodes 0.65. The 0.40 rule does **not** separate malicious from benign |
| 348, 353-354 | "mathematically validated", "production" claims | Reword to reflect the measured results above |

## Ablations worth adding (new)

- Without relation embeddings: Hits@10 0.039 (relations matter).
- Without MITRE edges in training: Hits@10 0.094 (little effect on validation).
- Tier 1 with MITRE removed from the encoding graph: 0.017.
- Seen-node vs unseen-node validation edges: Hits@10 0.198 vs 0.047.
