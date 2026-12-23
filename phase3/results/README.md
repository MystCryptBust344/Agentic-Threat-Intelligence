# Phase 3 final results: what is here and what it means

Main run: 2026-12-12 (start 13:46, end 16:42, 176 minutes on CPU). Follow-up check:
2026-12-12 (section 6b). Analysis of attacker knowledge, the pre-registered harden-ahead
test, the pre-registered learned-schedule tests, kill-chain attribution and the adaptive-attacker
test: 2026-12-14 (sections 6c–6i).
Every number in this file comes from the JSON files in this folder. `RESULTS.md` holds the
full tables of the main run. `make_report.py` generates it, so do not edit it by hand.

**For the thesis, read section 8 first.** It states what Phase 3 supports and what it does
not, measured against the project goal.

## 1. Short answer

| Question (from `../README.md` section 10, fixed before the run) | Answer |
|---|---|
| Does any policy choose invalid actions? | **No.** All 8 defenders made 0 invalid actions in 600 evaluation episodes. The action mask works. |
| Does `full` DDQN beat `belief_greedy` and `greedy_coverage` on held-out actors (p < 0.05)? | **No. It is much worse.** Return per step is −0.516 vs. −0.143 and −0.137, and breach rate is 65% vs. 0%. The paired test is p ≈ 1e-162, in the wrong direction. |
| Do the knowledge-graph features help (`full` vs. `no_kg`)? | **No measurable difference** (held-out: +0.26 return per episode, p = 0.54). |
| Do the Phase 2 embeddings help (`full` vs. `no_embeddings`)? | **Not convincingly.** The paired test gives p = 0.0012 on held-out actors, but the gain is small (1.2 of ~60 return units). The 5-seed spreads overlap (−0.516 ± 0.029 vs. −0.536 ± 0.035). Section 4 explains why this should not be claimed. |

**Conclusion:** the Phase 3 pipeline is built, tested and runs end to end. However, the
learned defender (masked Double DQN, 150,000 training steps) **has not learned a useful
policy**. It does only a little better than a random defender and much worse than the simple
rule-based baselines. This is a negative result, and it must be reported as one. The thesis
cannot claim that the DDQN defender, or the knowledge-graph features it uses, improve defence.
Sections 6b and 6c explain why: starting from demonstrations fixes the learning failure, and
in this environment even perfect knowledge of the attacker is worth nothing. It only helps
when resources are scarce. Section 6d then shows, in a pre-registered test, that realistic
attribution from alerts does improve defence against unseen actors, once the defender waits
for evidence before hardening the deeper subnets.

**Final headline numbers (fresh, never-used test sets, pre-registered; sections 6f–6h):**

| | Result |
|---|---|
| Learned defender, main environment, unseen groups (6f) | **0.0% breaches** (flat DDQN of this section: 71.3%); non-inferior to the best rules; does not beat them. On a second fresh set (6i): 0.7%, so **below 1%** |
| Against an adaptive attacker that evades deployed mitigations (6i) | Learned defender **0.2% breaches** (flat DDQN 72.3%); still non-inferior to the best rule |
| Identifying the attacking group from alerts (6g) | **93.3% top-1, 99.3% top-5** among 121 groups (simpler belief: 62.0% / 79.3%), on simulated attacks |
| Identifying the group behind real ATT&CK campaigns (6j) | 14.3% top-1, 23.8% top-5 among 151 groups (chance 3.3% top-5, p = 5.2e-4); "largest profile first" also gets 23.8% top-5 |
| Improved model (malware/tools added) on 19 unseen real reports, past-only knowledge (6l) | **36.8% top-5** (old model 0%, largest profile 15.8%); beats chance and the old model, not shown to beat the simple rule |
| Is the simulator realistic? Attacker calibrated to real off-profile rates (6n) | The off-profile rate does **not** explain the simulator's easier attribution (94.0% top-5 at the real campaigns' rate vs 23.8% real; K1 not met); it matches the very noisy AnnoCTR case (2.7% vs 0%; K2 met). Defence holds: learned defender 0.1% breaches on unseen groups with a fully off-profile attacker (D1 met) |
| Same improved model on 249 held-out report cases, leave-one-report-out (6m) | **45.0% top-1, 61.4% top-5** vs 14.9% for largest profile (p = 1.6e-26); an easier, undated setting |
| Flagging never-seen groups as unknown (6g) | AUROC 0.857 |
| Attribution improves defence (6d, 6g) | Yes against unseen groups with harden-ahead (6d, +1.43, survives Holm); kill-chain attribution's extra gain is significant for known groups only |

## 2. How these results were produced

1. `pytest`: 28 of 28 tests passed at the time of the main run. With the tests added for later
   sections, 45 of 45 pass (2026-12-23; the log is in `../runs/logs/pytest.log`).
2. `kg_adapter.py` built the threat catalog from the Phase 1 graph snapshot (sha256
   `0e862f1f9fc4…`) and the Phase 2 embeddings:
   - 697 techniques, 42 mitigations and 151 threat actors
   - 121 actors are used for training; 30 are **held out** and never seen in training
3. `train.py` trained 4 feature variants with 5 seeds each (20 agents, about 33 minutes each,
   4 in parallel). For each agent, the policy kept is the one with the best validation score
   (30 validation episodes, training actors).

   | variant | what the agent sees |
   |---|---|
   | `full` | network state + belief over actors + knowledge-graph features + Phase 2 embeddings |
   | `no_embeddings` | as `full`, without the Phase 2 embeddings |
   | `no_kg` | without any knowledge-graph or embedding features |
   | `oracle_actor` | as `full`, plus the **true** attacker identity. This is a deliberate leak, used only as an upper bound. |

4. `evaluate.py` played 300 test episodes against training actors and 300 against held-out
   actors.
   - Test seeds start at 2·10¹² and were never used in training, validation or tuning.
   - Every defender played the **same** 300 episodes (same attacker, same random seed), so the
     comparisons are paired.
   - For a DDQN variant, each episode's score is the mean over its 5 seeds.
5. `make_report.py` wrote `RESULTS.md`, the figures and the summary JSON files.

## 3. Files in this folder

| File | What it contains |
|---|---|
| `RESULTS.md` | All tables: catalog, training summary, evaluation (both actor sets), action mix, paired t-tests, timing |
| `fig1_learning_curves.png` | Validation return during training: mean of 5 seeds, band = min to max |
| `fig2_return.png` | Return per step for each defender, for training actors and held-out actors |
| `fig3_breach.png` | Share of episodes that ended in a breach of a critical host, for each defender |
| `eval_train_actors.json`, `eval_heldout_actors.json` | Raw evaluation output: per-defender metrics, per-seed metrics, action counts, paired tests |
| `training_summary.json` | For each run and seed: best step, best validation return and breach rate, training time |
| `catalog_summary.json` | Counts and hashes of the threat catalog used (lets anyone check which graph was used) |
| `timing.txt` | Wall-clock time for each stage |
| `followup_dqfd_full_seed0.json` | Log of the follow-up check in section 6b (start from the baseline, then fine-tune) |
| `actor_value.json` | Section 6c: static upper bound (per stage and over the whole profile) and the simulation in two settings, with paired tests |
| `fig4_actor_value.png` | Section 6c: rule-based defenders with no, realistic and perfect attacker knowledge, held-out actors |
| `attribution.json` | Section 6d: who (rank of the true group) and what (next-attempt prediction) diagnostics |
| `harden_ahead.json`, `fig5_harden_ahead.png` | Section 6d: the pre-registered harden-ahead confirmation (H1–H3) |
| `schedule_rl.json`, `fig6_schedule_rl.png` | Section 6e: the learned schedule (kg and no_kg, 5 seeds each) vs. the rules, with S1–S3 |
| `schedule_rl_main.json`, `fig7_learned_main.png` | Section 6f: the learned schedule in the main environment vs. rules and the flat DDQN (fresh seeds), M1/M2/S1/S2 |
| `killchain.json`, `fig8_killchain.png` | Section 6g: kill-chain attribution accuracy (A1, A2) and defence tests G1–G3 (fresh seeds) |
| `adaptive.json`, `fig9_adaptive.png` | Section 6i: all main-environment defenders against the adaptive attacker (evade 0 / 0.5 / 1.0, fresh seeds), R1–R3 |
| `campaigns.json` | Section 6j: E5, attribution on the 21 real ATT&CK campaigns |
| `forecast_defence_dev.json` | Section 6k: forecast → defence headroom check (development seeds) |
| `campaigns_v2_dev.json`, `campaigns_v2_seen.json`, `campaigns_v2_fresh.json` | Section 6l: the improved model (C1–C4) and ablations on 2022 pseudo-campaigns, the 21 seen campaigns and the 19 fresh AnnoCTR reports (E6) |
| `campaigns_v3_dev.json`, `campaigns_v3_frozen.json`, `campaigns_v3_test.json`, `campaigns_v3_seen.json` | Section 6m: the 18-configuration dev grid, the frozen choice, the one-time test on 249 report cases (E7) and the frozen model on the seen sets |
| `calibration.json` | Section 6n: attribution and defence with the attacker's off-profile rate set to 0.25 / 0.15 / 1.0 (E8, fresh seeds `8·10**12`) |
| `captain11.json` | Section 6o: the frozen E7 model restricted to the CAPTAIN (arXiv 2409.16400) group set (post hoc) |
| `traces_final/*.jsonl` | **Phase 4 input (recommended).** 5 episodes per actor set for `harden_2u1s_killchain`, `harden_ahead_killchain` and the main-environment learned schedule (kg, seed 0): each step's decision with its ATT&CK mitigation name and TKG node ID, the kill-chain attribution (top groups with node IDs, P(unknown)) before the decision, the attacker event and the reward (`../make_traces.py`) |
| `traces/*.jsonl` | Step-by-step logs of 5 episodes per defender and actor set: belief, chosen action with its ATT&CK mitigation name and graph node ID, attacker event, reward. These are the input for Phase 4 (explanations). |

The trained policies (`policy.pt`) and per-seed logs are in `../runs/<variant>/seed<k>/`.

**How to read the metrics**
- **Return per step:** between −1 and 0; 0 means no harm. It combines compromise (weight 0.7),
  disruption caused by the defender (0.2) and action cost (0.1). A breach charges the worst
  score for every remaining step, so breaches dominate this number.
- **Breach rate:** the share of episodes in which the attacker reached its objective on a
  critical host.
- **Mean compromise / mean disruption:** the average share of weighted hosts that are
  compromised, or that the defender took down (isolated or re-imaging).

## 4. What the results show

**a) The rule-based baselines solve this environment; the DDQN does not.**
- Greedy coverage and belief-greedy stop every attack (0% breaches) at a cost of about −0.14
  per step.
- The DDQN variants let 65–73% of attacks through and score about −0.52.
- No-op scores −0.66 and random scores −0.63, so the DDQN closes only about 20% of the gap
  from random to the baselines.

**b) The DDQN behaves almost like a random defender.** Action mix on held-out actors (`full`):

| | noop | mitigate | isolate | restore | monitor |
|---|---|---|---|---|---|
| DDQN `full` | 0.09 | 0.16 | 0.21 | 0.43 | 0.12 |
| Random valid | 0.10 | 0.20 | 0.21 | 0.33 | 0.16 |
| Greedy coverage | 0.30 | 0.10 | 0.00 | 0.57 | 0.03 |

- The baselines never isolate a host. They place their mitigations early and re-image hosts
  that raise an alert.
- The DDQN isolates hosts about 20% of the time. This raises its own disruption (0.24 vs.
  0.16) without lowering compromise (0.26 vs. 0.09).

**c) It is still learning, but slowly** (Fig. 1).
- Mean validation return rises from about −0.60 to about −0.52 over 150,000 steps. That is
  still far from the baselines' −0.14.
- The seed bands are wide, and several seeds reached their best score early (20,000–30,000
  steps). This suggests training is unstable, not merely too short.

**d) Even the oracle does not help.**
- `oracle_actor` is told the true attacker, yet scores no better (−0.529 vs. −0.516).
- So the bottleneck is **learning**, not missing information. This also explains why the
  `no_kg` and `no_embeddings` ablations show no clear effect: an agent that cannot yet use
  even perfect information cannot show the value of a knowledge-graph feature.

**e) Held-out actors are scored almost the same as training actors** (for example, `full`
−0.516 vs. −0.523). This holds for every defender, so this environment does not yet test
generalisation to new actors hard. Greedy coverage uses only technique frequencies, and it
also does as well on unseen actors.

**f) Why the `full` vs. `no_embeddings` p-value (0.0012) should not be claimed.**
- The paired test averages the 5 seeds per episode and then treats the 300 episodes as
  independent. That measures episode-to-episode noise but hides **seed-to-seed** variance,
  which is the larger source of uncertainty here (SD 0.03 across seeds).
- With only 5 seeds per variant, the seed ranges overlap.
- The difference is also tiny compared with the gap to the baselines.
- Fair wording: "no reliable difference between feature variants."

## 5. Likely causes (hypotheses written 2026-12-12, after the main run)

*Later outcome:* starting from demonstrations (6b) and learning over 9 macro actions (6e, 6f)
removed the failure: 0% breaches in the main environment (6f). This supports causes 1 and 3.
Causes 2 and 4 were not tested separately.

1. **Too little training for the problem size.** There are 172 actions, a 60-step horizon and
   150,000 steps, which is about 2,500 episodes. Of these, 60% are spent mostly exploring at
   random. Useful mitigations are rare among random actions.
2. **The reward is dominated by breaches.** A breach charges all remaining steps at once.
   This gives large, noisy targets, while the early decisions that prevented the breach get
   little credit.
3. **Exploration causes harm.** Random isolations and re-imagings take hosts offline and
   disrupt them. The replay buffer therefore fills with bad episodes, so the agent rarely sees
   what a good episode looks like.
4. **Policy selection is noisy.** Each agent's "best" checkpoint is picked from 30 validation
   episodes. A seed whose best checkpoint came at 20,000–30,000 steps was probably selected
   by luck.

## 6. Recommended next steps (written 2026-12-12) and what was done

*What happened to each:*
- **1, start from the baseline:** done (6b, then 6e and 6f).
- **2, reward shaping:** not done. 1 solved the problem without changing the reward, so the
  reward stays as pre-registered.
- **3, longer training:** not done. It was replaced by the smaller macro action space (6e).
- **4, make the environment more actor-dependent:** done as the scarce setting (6c–6e, 6g).
- **New test sets:** used for 6f and 6g (see 6h).

In order of expected value per hour of compute:

1. **Start from the baseline (imitation, then RL).**
   - First pre-train the Q-network to copy `greedy_coverage`, either by behaviour cloning or
     by DQN from demonstrations (DQfD).
   - Then fine-tune with Double DQN.
   - This gives the agent a working policy to improve on, rather than learning from scratch.
2. **Reward shaping.**
   - Spread the breach penalty out, or cap it.
   - Give a small reward for each attack step that a mitigation blocks.
3. **Train longer, with more validation episodes.**
   - Use 500,000 to 1,000,000 steps.
   - Use about 100 validation episodes per checkpoint.
   - Run a quick 1-seed check first.
4. **Make the environment more actor-dependent.** Otherwise the knowledge-graph features
   cannot matter even if training succeeds (see 4e).

Recompute the success criteria (section 10 of `../README.md`) only after a change like these.
Use new evaluation seeds, so this run's test set is not reused to tune.

## 6b. Follow-up check: start from the baseline (1 seed, validation only, 2026-12-12)

This tested option 1 from section 6. The script is `../train_dqfd.py` and the log is
`followup_dqfd_full_seed0.json`.

**Method**
- The teacher, `greedy_coverage`, played 400 training episodes (24,000 transitions).
- The Q-network (`full` features, seed 0) was pre-trained for 15,000 updates. The loss was the
  Double DQN loss plus a large-margin imitation loss.
- It was then fine-tuned for 100,000 steps with ε going from 0.05 to 0.01. A quarter of every
  batch came from the demonstrations.
- The reward is unchanged.
- All scores below use the same 60 validation episodes (training actors). The test seeds and
  the held-out actors were not used.

| checkpoint | return (episode) | breach rate |
|---|---|---|
| teacher `greedy_coverage` | −7.95 | 0% |
| **after pre-training (kept as best)** | **−8.10** | **0%** |
| fine-tune 10k / 20k / 30k / 40k / 50k | −8.50 / −8.49 / −8.31 / −8.83 / −8.14 | 0–2% |
| fine-tune 60k / 70k / 80k / 90k / 100k | −9.63 / −10.49 / −11.67 / −11.70 / −15.37 | 7% → 23% |
| (first run, DDQN from scratch, seed 0, for comparison) | −30.2 | 67% |

**What this shows**
1. **Starting from demonstrations fixes the learning failure.** The network can represent the
   good policy: after pre-training it scores at the teacher's level, with 0 invalid actions.
   So the poor first run was a learning (exploration) problem, not a bug or a capacity limit.
2. **Fine-tuning did not improve on the teacher.** It stayed slightly below the pre-trained
   policy for 50,000 steps, then got worse: 23% breaches by 100,000 steps. Once the replay
   buffer fills with the agent's own data, the Q-values drift away from the demonstrations.
3. **There is little room to improve on the teacher here.** The teacher already stops every
   attack, and the best playbook found during tuning scored about −7.6. The environment, as
   tuned, is essentially solved by a fixed rule, and the rule does not use the knowledge graph.
   Belief-greedy, which does use it, is no better. So this environment cannot show a benefit
   from RL or from the knowledge-graph features, however well the agent is trained.

## 6c. How much is knowing the attacker worth? (2026-12-14)

The project's core idea is that the knowledge graph tells the defender **who** is attacking
(actor → techniques) and therefore **what** to deploy (technique → mitigations). Sections 4 and
6b showed no benefit. This analysis asks how large that benefit could be at most, so the result
can be explained rather than only reported. Script: `../analysis_actor_value.py`. Output:
`actor_value.json` and `fig4_actor_value.png`.

**Part 1: static upper bound** (ATT&CK data only, no simulation). For every actor, we compare
how much of its technique use is blocked by k mitigations chosen two ways:
- **greedy:** chosen for all known groups together (no attribution)
- **oracle:** chosen for that actor's own profile (perfect attribution)

| k mitigations (whole profile) | greedy covers | oracle covers | gain | overlap of the two sets |
|---|---|---|---|---|
| 3 | 40% | 49% | +9 points | 36% |
| 6 (the budget in the main runs) | 57% | 60% | +3 points | 57% |
| 10 | 62% | 66% | +3 points | 70% |

(Training actors shown; held-out actors give the same picture.)

- Per kill-chain stage (1 mitigation, attacker on-profile 75% of the time), the gain is +2 to
  +15 points. Only 0–37% of actors gain more than 20 points, depending on the stage.
- 29% of ATT&CK techniques have **no** mitigation at all. For the discovery stage, 78% of
  attack attempts cannot be mitigated.
- **Reason:** ATT&CK mitigations are generic. "User Account Management", "Execution
  Prevention" and "User Training" cover a large share of every group's techniques, so ranking
  mitigations by plain frequency already gets most of what knowing the actor would give.

**Part 2: simulation** on the test seeds, 300 paired episodes per actor set. Four rule-based
defenders differ only in how they rank mitigations. The "scarce" setting (3 mitigations,
3 restores, mitigation effect 0.85, attacker on-profile 90%) was chosen on tuning seeds as
the setting where perfect attribution helped most.

| held-out actors (return per step / breach rate) | current environment | scarce |
|---|---|---|
| Restore only (no mitigations) | −0.208 / 0% | −0.616 / 100% |
| Greedy coverage (no attribution) | −0.137 / 0% | −0.477 / 96% |
| Belief-greedy (attribution from alerts, uses the KG) | −0.143 / 0% | −0.490 / 96% |
| **Oracle playbook (true actor, upper bound)** | −0.138 / 0% | **−0.408 / 80%** |

Paired tests (difference in episode return; positive = first is better):

| comparison | current, held-out | scarce, held-out | scarce, training actors |
|---|---|---|---|
| oracle − greedy | −0.11 (p = 0.66) | **+4.13 (p = 1e-9)**; breaches −15 points | +1.18 (p = 0.07); breaches −7 points |
| belief − greedy | −0.36 (p = 0.13) | −0.79 (p = 0.15) | **−1.80 (p = 0.002)** |
| oracle − belief | +0.25 (p = 0.31) | **+4.92 (p = 5e-13)** | **+2.98 (p = 3e-6)** |
| greedy − restore only | **+4.26 (p = 4e-38)** | **+8.31 (p = 5e-43)** | **+9.85 (p = 2e-47)** |

All defenders made 0 invalid actions. In the "current" setting, greedy and belief-greedy give
exactly the numbers of the main evaluation, as expected.

**What this shows**
1. **In the main environment, knowing the attacker is worth nothing,** even when the defender
   knows it perfectly (oracle = greedy, p = 0.66). Restoring alerting hosts is the main lever.
   This is why no DDQN variant, and no feature ablation, could show a knowledge-graph benefit.
   That is not a training failure.
2. **When resources are scarce, perfect attribution does help, significantly.** With only 3
   mitigations and 3 restores, ranking mitigations by the true actor's TKG profile cut
   breaches on held-out actors from 96% to 80% (p = 1e-9). The actor → technique → mitigation
   chain in the knowledge graph therefore carries real defensive value. On training actors the
   effect is smaller and not significant (p = 0.07), so its size depends on the actor mix.
3. **Realistic attribution captures none of that value.** The belief, inferred from noisy
   alerts, is no better than greedy, and even worse on training actors (p = 0.002). The gap
   between oracle and belief (p ≤ 3e-6) is the part of the project's goal still open: **the
   bottleneck is identifying the attacker from alerts, not using the knowledge once the
   attacker is known.**
4. **Caveat:** the scarce setting is deliberately harsh (80–96% breaches). It is a stress test
   that shows the effect exists, not a realistic operating point.

## 6d. Can realistic attribution help? "Harden ahead" (2026-12-14)

### Exploration (tuning seeds `10**12 + 90_000 + i`, training actors only)

Section 6c showed that alert-based attribution captured none of the oracle's value. Three
diagnostics, all on tuning seeds, found out why:
1. **Attribution itself works reasonably well.** After 20 noisy alerts, the true group is ranked
   first among 121 about 57% of the time and in the top 5 about 77%. Predicting the next
   technique from the belief is about as good as knowing the true group.
2. **The problem is timing.** The playbook spends its mitigations in the first steps, before
   any alert exists, so attribution has nothing to work with. Waiting is expensive: even the
   oracle loses its whole advantage over greedy if it holds its mitigations for 3 steps.
3. **The attacker must cross user → server → critical.** So a defender can harden the user
   subnet at once and keep the rest of its budget for the deeper subnets, which it hardens
   once attribution has evidence. This is `HardenAhead` in `../baselines.py`: know who,
   predict what, harden ahead.

On 600 tuning episodes (scarce setting), `harden_ahead_belief` beat `harden_ahead_greedy`
(identical schedule, attribution-free ranking) by +1.25 return per episode, p = 8e-7, with
breaches falling from 93.2% to 87.0%. Several variants were tried to get there, so this number
may be optimistic. It is **not** reported as a result; it motivated the test below.

### Pre-registered confirmation (fixed before the test seeds were used)

- **Setting:** `scarce` from section 6c (3 mitigations, 3 restores, mitigation effect 0.85,
  on-profile 90%).
- **Data:** test seeds `2·10**12 + i` (`evaluate.episode_plan`), 300 paired episodes for each of
  training actors and **held-out actors**. Held-out actors are the primary set.
- **Defenders, fixed in code before the run:**
  - `harden_ahead_greedy`: k0 = 1, then 2 mitigations on server/critical after 5 alerts or at
    step 8, ranked without attribution
  - `harden_ahead_belief`: the same schedule, ranked by the alert-based belief
  - `harden_ahead_oracle`: the same schedule, ranked by the true actor (upper bound only)
  - `harden_2u1c`: 2 user mitigations now, 1 critical mitigation later, no attribution
  - `greedy_coverage`: the current playbook, as a reference
- **Hypotheses** (two-sided paired t-test on episode return, α = 0.05):
  - **H1 (main):** `harden_ahead_belief` > `harden_ahead_greedy`. Realistic attribution
    improves the same defence.
  - **H2:** `harden_ahead_oracle` > `harden_ahead_belief`. There is attribution value left to
    capture.
  - **H3:** `harden_2u1c` vs. `harden_ahead_belief`. Is attribution-based defence the best
    rule-based defence overall? The expectation from tuning is **no** (`harden_2u1c` is
    better).
- **Reporting:** all three are reported whatever the outcome. Nothing is re-tuned after the
  test seeds are seen.

The results follow below this line once the run is done.

### Results (run 2026-12-14 on the test seeds; `harden_ahead.json`, `attribution.json`, Fig. 5)

| scarce setting, 300 paired episodes | training actors: return / breach | held-out actors: return / breach |
|---|---|---|
| Greedy playbook (reference) | −0.446 / 92.3% | −0.477 / 95.7% |
| Harden ahead, no attribution | −0.489 / 91.3% | −0.482 / 90.0% |
| **Harden ahead, attribution from alerts** | −0.463 / 88.7% | **−0.458 / 87.3%** |
| Harden ahead, true actor (upper bound) | −0.453 / 86.0% | −0.454 / 87.0% |
| 2 user + 1 critical, no attribution | **−0.428 / 78.7%** | **−0.433 / 83.7%** |

| hypothesis (difference in episode return) | training actors | held-out actors (primary) | verdict |
|---|---|---|---|
| **H1** attribution > no attribution, same schedule | +1.53, p = 1.3e-5 (breaches −2.7 points) | **+1.43, p = 2.5e-5** (breaches −2.7 points) | **Confirmed** |
| **H2** true actor > attribution from alerts | +0.64, p = 0.051 | +0.27, p = 0.48 | **Not confirmed**: no significant gap left |
| **H3** best attribution-free schedule vs. attribution | +2.12, p = 4e-5 for `harden_2u1c` | +1.48, p = 0.006 for `harden_2u1c` | As expected: the schedule matters more |

All defenders made 0 invalid actions.

**What this shows**
1. **Realistic attribution from the knowledge graph improves defence, including against
   unseen threat actors (H1).** Given the same deployment schedule, ranking the later
   mitigations by the alert-based belief beats ranking them without attribution on both actor
   sets (p ≤ 3e-5). This is the project's first realistic, pre-registered positive result.
2. **It works for actors the defender has never seen.** Held-out actors are not even
   hypotheses in the belief. The belief still predicts their next techniques usefully (see
   "what" below), because they behave like known groups.
3. **The alert-based belief captures nearly all of the available value (H2).** On held-out
   actors the gap to the true-actor upper bound is not significant (p = 0.48): about 84% of
   the oracle's gain is captured. On training actors the remaining gap is borderline
   (p = 0.051).
4. **The effect is modest, and the schedule matters more (H3).** Breaches fall by only about
   3 points. A schedule that ignores attribution but places the mitigations better
   (`harden_2u1c`) is the best rule-based defender overall. So the honest claim is "the TKG
   improves *which* mitigations to deploy", not "the TKG gives the best defence". Choosing the
   schedule (when, where and with what) is a sequential decision; that is the job a learning
   agent should do.

**Attribution diagnostics** (current environment, greedy playbook, test seeds; about 37 real
and 9 false alerts per episode):

| alerts seen | true group ranked 1st of 121 | in top 5 | ceiling: perfect sensor, 1st / top 5 |
|---|---|---|---|
| 5 | 29% | 56% | 34% / 61% |
| 10 | 42% | 68% | 53% / 79% |
| 20 | 54% | 75% | 63% / 83% |
| end of episode | 61% | 79% | 70% / 86% |

"What": the gain in predicting each attack attempt over a frequency guess (nats per attempt;
higher is better):

| predictor | training actors | held-out actors |
|---|---|---|
| Environment belief (`belief.next_technique`, used by `belief_greedy` and the DDQN observation) | −1.07 | −0.62 |
| HardenAhead's matched belief | **+0.75** | +0.42 |
| True group's profile (ceiling) | +0.53 | +0.51 |

- **A limitation found here:** the environment belief's *predictive* distribution has no
  off-profile smoothing. Once it is confident, it gives almost zero probability to techniques
  outside the suspected group's profile, so it predicts worse than a frequency guess. This
  probably contributed to `belief_greedy` and the DDQN's `full` features never helping. It was
  not changed after the fact, so that the main results stay reproducible.
- **The matched model fixes it,** and on training actors it even beats the true-profile
  ceiling, because it is restricted to the techniques the simulator can use.

## 6e. Learning the schedule with RL (pre-registered 2026-12-14, before any pilot result)

**Why.** H3 showed that the deployment schedule (when, where, with which ranking) matters more
than attribution, and a fixed rule cannot adapt it per attacker. The flat 172-action DDQN
failed to learn (section 4).

**Design.**
- `../schedule_env.py` gives the agent 9 macro actions: no-op, restore the hottest alerting
  host, next mitigation on user/server/critical ranked by frequency, the same ranked by the
  alert-based belief, and monitor a critical host. The agent decides *when* and *where*; the
  TKG rankings decide *what*.
- Both best rules are expressed exactly in this space (80/80 identical episodes; there is a
  test for it).
- `kg`: belief features in the observation and the belief-ranked actions available.
- `no_kg`: neither, i.e. no attribution from the TKG at all.
- Both variants get **identical** demonstrations from the best attribution-free rule
  (`harden_2u1c`), so any kg advantage must be discovered by RL.
- Setting: `scarce`. Training uses training actors and seeds; checkpoints are chosen on
  validation episodes.

**Method choice (pilot, validation only).** One seed each of {scratch, dqfd} × {kg, no_kg},
100,000 steps. The method with the higher mean best-validation return (averaged over kg and
no_kg) is used for the final runs; on a tie, dqfd. The pilot never touches the test seeds.

**Final test** (chosen method; kg and no_kg; seeds 0–4; test seeds, 300 paired episodes per
actor set; held-out actors primary; α = 0.05):
- **S1 (main):** learned schedule (`kg`) beats `harden_2u1c`, the best rule-based defender.
  This needs both:
  - a paired t-test on the per-episode return (mean of the 5 seeds) with p < 0.05, and
  - at least 4 of the 5 seeds individually better than `harden_2u1c`.
- **S2 (does the TKG help a learned defender?):** `kg` beats `no_kg`. This needs both:
  - the paired episode test with p < 0.05, and
  - a Welch t-test on the 5 vs. 5 seed means with p < 0.05. This seed-level test addresses
    the weakness noted in section 4f.
- **S3:** learned schedule (`kg`) vs. `harden_ahead_belief`, reported.

All outcomes are reported, whatever they are. Nothing is re-tuned after the test seeds are
seen.

**Pilot result (2026-12-14, seed 0, 60 validation episodes; references on the same episodes:
`harden_2u1c` −24.66 / 80% breach, `harden_ahead_belief` −25.67 / 82%):**

| pilot run | best validation return / breach | at step |
|---|---|---|
| scratch, kg | −27.33 / 87% | 100,000 |
| scratch, no_kg | −27.54 / 77% | 80,000 |
| dqfd, kg | −24.54 / 78% | 10,000 |
| dqfd, no_kg | −24.22 / 78% | 40,000 |

Mean of kg and no_kg: dqfd −24.38 vs. scratch −27.44, so **dqfd is used for the final runs**,
as the rule above requires. Already visible: fine-tuning from demonstrations stays at the level
of the best rule and no longer degrades (compare section 6b). It shows no clear gain over the
rule within the noise of 60 episodes.

### Final results (test seeds, 2026-12-14; `schedule_rl.json`, Fig. 6, `../run_schedule.ps1`)

Training took 63 minutes (10 runs, 5 in parallel); evaluation took 6 minutes. There were no
errors and 0 invalid actions.

| scarce setting, 300 paired episodes | training actors: return / breach | held-out actors: return / breach |
|---|---|---|
| Greedy playbook | −0.446 / 92.3% | −0.477 / 95.7% |
| Harden ahead, attribution (rule) | −0.463 / 88.7% | −0.458 / 87.3% |
| **2 user + 1 critical (best rule)** | **−0.428 / 78.7%** | **−0.433 / 83.7%** |
| Learned schedule, no TKG (5 seeds) | −0.427 / 79.8% | −0.440 / 84.8% |
| Learned schedule, with TKG (5 seeds) | −0.430 / 79.7% | −0.435 / 83.9% |

| criterion | training actors | held-out actors (primary) | verdict |
|---|---|---|---|
| **S1** learned (kg) beats the best rule | −0.08 return/episode, p = 0.13; 1 of 5 seeds better | −0.08, p = 0.35; 1 of 5 seeds better | **Not met**: the learned schedule equals the best rule |
| **S2** kg beats no_kg | −0.14, p = 0.29; Welch p = 0.24 | +0.31, p = 0.017; Welch on seed means p = 0.020 | **Formally met on held-out actors, but see below** |
| **S3** learned (kg) vs. harden-ahead rule | +2.03, p = 6e-5 | +1.40, p = 0.007 | The learned schedule beats the attribution rule (it copies the better rule) |
| extra: no_kg vs. best rule | +0.06, p = 0.69 | −0.38, p = 0.004 | no_kg loses ground on unseen actors |

**What the agents actually do** (held-out actors; per-episode comparison with the best rule,
computed after the pre-registered test):

| | episodes identical to `harden_2u1c` | belief-ranked actions chosen |
|---|---|---|
| with TKG, seeds 0–4 | 96%, 95%, 91%, 80%, 91% | 4–20 of about 13,400 decisions (≈0.1%) |
| no TKG, seeds 0–4 | 89%, 74%, 62%, 94%, 73% | not available |

In the episodes where an agent departs from the rule, it is worse on average in 9 of 10 seeds.

**What this shows**
1. **RL now learns stably, but it learns the demonstrated rule and nothing better (S1 not
   met).** Starting from demonstrations in a 9-action space fixed the failures of sections 4
   and 6b: no collapse and no degradation. But within 100,000 steps per seed the agents found
   no schedule better than `harden_2u1c`.
2. **The S2 result must not be read as "the learned defender uses the TKG".** The criterion is
   met on held-out actors (+0.31, p = 0.017 episode-level, p = 0.020 seed-level). But the kg
   agent almost never chooses a belief-ranked action. Its advantage is that it **departs from
   the rule less often**, while the no_kg agent's departures cost it on unseen actors
   (−0.38 vs. the rule, p = 0.004). The belief features may stabilise the agent, but the data
   cannot tell that apart from a regularisation effect of the larger observation. On training
   actors there is no difference. Fair wording: "with TKG features the learned defender
   generalised to unseen actors without loss, while without them it lost slightly. It did not
   learn to use attribution-ranked mitigations."
3. **Why RL did not exploit attribution here.** In section 6d, attribution-ranked hardening
   gained only about 3 breach points, and only in the attribution-based schedule. That is
   small next to the noise of a reinforcement signal dominated by breaches. Demonstrations from
   a rule that never uses the belief actions give the agent no reason to try them, and
   ε = 0.10 → 0.02 explores them rarely.

## 6f. Learned schedule in the MAIN environment (pre-registered 2026-12-14, before training)

**Why.** Section 4's learned defender (flat, 172 actions, from scratch) reached 65% breaches in
the main environment. The method that learns stably (6e: 9 macro actions, starting from
demonstrations) has not been run there.

**Fixed before training**
- **Setting:** `current`, the main environment of sections 4–5.
- **Method:** dqfd, chosen by the 6e pilot and not re-piloted.
- **Teacher:** `harden_4u1s` (4 user mitigations at once, then server mitigations). It was
  chosen on tuning seeds as the best plan expressible in the 9 actions (−0.131 per step, 0%
  breaches, vs. −0.136 for `greedy_coverage`).
- **Runs:** 5 seeds × {kg, no_kg}, 100,000 steps each (`../run_schedule_main.ps1`).
- **Data: a FRESH test set**, seeds `3·10**12 + i`, never used before; 300 paired episodes per
  actor set. Held-out actors are primary.
- **M1 (main):** the learned schedule (kg) is **non-inferior** to `greedy_coverage`. This needs
  both:
  - the lower bound of the 95% CI of the paired difference above −1.0 return per episode
    (−0.017 per step), and
  - a breach rate of at most 1%.
- **M2:** the learned schedule (kg) beats section 4's flat DDQN (`full`, re-evaluated on the
  same fresh episodes), paired p < 0.05.
- **S1** (beats its teacher, at least 4 of 5 seeds better) and **S2** (kg vs. no_kg, episode
  and seed level) are reported by the same rules as in 6e.

### Results (fresh seeds `3·10**12 + i`, 2026-12-14; `schedule_rl_main.json`, Fig. 7)

Training took 62 minutes (10 runs, 5 in parallel), evaluation 9 minutes.

| return per step / breach | training actors | held-out actors (primary) |
|---|---|---|
| Flat DDQN, 172 actions, from scratch (section 4, `full`) | −0.533 / 69.7% | −0.544 / 71.3% |
| Greedy playbook (`greedy_coverage`) | −0.131 / 0.0% | −0.142 / 0.3% |
| Belief-greedy (rule) | −0.140 / 0.0% | −0.145 / 0.3% |
| 4 user + server (`harden_4u1s`, rule, the teacher) | −0.135 / 0.0% | −0.145 / 0.0% |
| Learned schedule, no TKG (5 seeds) | −0.136 / 0.1% | −0.146 / 0.0% |
| **Learned schedule, with TKG (5 seeds)** | **−0.136 / 0.4%** | **−0.146 / 0.0%** |

| test (return per episode) | training actors | held-out actors (primary) | verdict |
|---|---|---|---|
| **M1** learned (kg) non-inferior to greedy playbook | −0.32, 95% CI [−0.79, 0.15], breaches 0.4% | −0.20, 95% CI [−0.71, 0.31], p = 0.43, breaches 0.0% | **Met** on both sets (CI lower bound above −1.0, breaches ≤ 1%) |
| **M2** learned (kg) beats flat DDQN | +23.82, p = 2e-182; Welch on seed means p = 5e-6 | +23.91, p = 7e-186; Welch p = 9e-6 | **Met**: breaches 71.3% → 0.0% |
| **S1** learned (kg) beats its teacher | −0.10, p = 0.004; 0 of 5 seeds better | −0.04, p = 0.018; 1 of 5 seeds better | **Not met**: slightly *worse* than the teacher (by 0.04 return per episode, i.e. 0.001 per step) |
| **S2** kg beats no_kg | −0.03, p = 0.46; Welch p = 0.74 | +0.00, p = 0.90; Welch p = 0.95 | **Not met**: no difference |

All learned defenders made 0 invalid actions. Action mix of the learned schedule (kg, both
sets): restore 56%, no-op 30%, user mitigation 7%, server mitigation 3%, monitor 3%, belief-ranked
mitigations 0%.

**What this shows**
1. **The learned defender is fixed in the main environment.** The same environment, the same
   attacker and the same fresh episodes: the flat DDQN of section 4 lets the attacker reach a
   critical host in 71% of episodes against unseen groups; the learned schedule in **0%**.
   This is the largest effect in Phase 3 (p = 7e-186), confirmed on 5 seeds each.
2. **It is as good as the best rule-based defence (non-inferiority, pre-registered), but not
   better.** Against the greedy playbook the difference is −0.20 per episode (95% CI −0.71 to
   +0.31, about 0.003 per step). Against its own teacher it is slightly worse (S1). The agent has
   learned to execute the teacher's plan reliably, not to improve on it.
3. **The TKG features make no difference here (S2),** as expected from 6c: with ample resources,
   knowing the attacker is worth nothing in this environment.
4. **Honest summary:** the learning failure of section 4 is solved: a learned defender reaches
   0% breaches on unseen threat groups. "Beats the rules" is still not supported.

## 6g. Kill-chain attribution (pre-registered 2026-12-14, before the fresh seeds were used)

**Why.** The environment belief's likelihood ignores that an alerted technique's tactics fix
which kill-chain step it belongs to, and that the alerted host's platform restricts which
techniques an attacker could use there. `../attribution.py` (`KillChainBelief`) builds a
correctly specified likelihood from the TKG: technique → tactics → kill-chain step,
technique → platforms, and group → profile. It adds an "unknown" hypothesis to flag groups it
has never seen.

**Design fixed on tuning data only.**
- Tuning seeds `10**12 + 90_000 + i`, training actors. For open-set detection, 24 training
  actors were used as pseudo-unknown groups; the real held-out actors were not used.
- Uniform prior over kill-chain steps: an estimated prior was only marginally better (97.9%
  vs. 96.6% top-1), so the simpler model was fixed.
- p_off = 0.25 and false-alert share 0.20. Results move by at most about 1 point for p_off
  between 0.15 and 0.35.
- Tuning results:
  - end-of-episode top-1 96.6% and top-5 100% (current belief: 63% / 85%);
  - open-set AUROC 0.88;
  - in the scarce setting, `harden_2u1s_killchain` (2 user mitigations now, then 1 server
    mitigation ranked by kill-chain attribution) was the best defender found: −0.400 per
    step, vs. −0.425 for the same schedule without attribution and −0.428 for `harden_2u1c`.
    Several schedules were tried to find it, so it is confirmed below on new data.

**Confirmation: a second FRESH test set,** seeds `4·10**12 + i`, never used before; 300 episodes
per actor set; held-out actors primary for defence (`../analysis_killchain.py`).
- **A1 (attribution accuracy, training actors, main environment, greedy playbook):** the
  KillChainBelief end-of-episode top-1 accuracy is at least 90%, and higher than the
  environment belief's (exact McNemar test, p < 0.05).
- **A2 (open-set):** AUROC of P(unknown) for held-out vs. training actors, reported together
  with the detection rate at the threshold fixed on tuning data (5% false-positive rate on the
  pseudo-split).
- **G1 (main defence result):** `harden_2u1s_killchain` beats `harden_2u1s_greedy`, the same
  schedule without attribution (paired, p < 0.05).
- **G2:** `harden_2u1s_killchain` beats `harden_2u1c`, the best attribution-free defender of
  6d/6e (paired, p < 0.05).
- **G3:** `harden_ahead_killchain` beats `harden_ahead_belief`: better attribution gives better
  defence (paired, p < 0.05).
- G1–G3 are reported with Holm-corrected p-values as well.

### Results (fresh seeds `4·10**12 + i`, 2026-12-14; `killchain.json`, Fig. 8)

**A. Attribution accuracy** (training actors, main environment, 300 episodes; the true group among
121 known groups):

| | after 10 alerts: top-1 / top-5 | after 20 alerts | end of episode |
|---|---|---|---|
| environment belief (`belief.py`) | 45.7% / 69.3% | 52.3% / 76.0% | 62.0% / 79.3% |
| **kill-chain belief (`attribution.py`)** | **61.0% / 86.7%** | **79.7% / 96.0%** | **93.3% / 99.3%** |

- **A1 met:** 93.3% top-1 at the end of the episode, above the 90% target and far above the
  environment belief. Exact McNemar test: 95 episodes correct only with the kill-chain belief,
  1 only with the environment belief, p = 2e-27. (An earlier version of this file said 87; the
  JSON value is 95, consistent with 93.3% − 62.0% of 300 = 94 net. `verify_results.py` now
  checks it.)
- **A2 (open-set):** AUROC 0.857 for telling held-out groups from known ones by P(unknown). At
  the threshold fixed on tuning data, 45% of held-out groups are flagged as unknown, with 6%
  false alarms on known groups.

**B. Defence** (scarce setting, 300 paired episodes per set):

| return per step / breach | training actors | held-out actors |
|---|---|---|
| Greedy playbook | −0.465 / 95.7% | −0.481 / 95.3% |
| 2 user + 1 critical, no attribution (`harden_2u1c`) | −0.430 / 81.7% | −0.430 / **77.3%** |
| 2 user + 1 server, no attribution | −0.429 / 86.7% | −0.436 / 84.0% |
| **2 user + 1 server, kill-chain attribution** | **−0.393 / 81.7%** | **−0.423** / 82.3% |
| 2 user + 1 server, true actor profile (reference) | −0.408 / 80.7% | −0.408 / 80.7% |
| Harden ahead, old belief | −0.461 / 89.0% | −0.473 / 89.7% |
| Harden ahead, kill-chain attribution | −0.441 / 85.0% | −0.465 / 89.0% |

| test | training actors: diff, p (Holm) | held-out actors (primary): diff, p (Holm) | verdict (primary set) |
|---|---|---|---|
| G1 kill-chain vs. same schedule without attribution | +2.13, p = 3e-7 (6e-7) | +0.76, p = 0.061 (0.18) | **Not met** (training: met) |
| G2 kill-chain 2u1s vs. `harden_2u1c` | +2.20, p = 5e-8 (2e-7) | +0.41, p = 0.33 (0.48) | **Not met** (training: met) |
| G3 kill-chain vs. old belief, harden ahead | +1.21, p = 0.001 (0.001) | +0.44, p = 0.24 (0.48) | **Not met** (training: met) |

All defenders made 0 invalid actions.

**What this shows**
1. **The TKG supports highly accurate attribution, when it is used correctly.** Modelling
   which kill-chain step and platform each alerted technique implies raises top-1
   identification among 121 groups from 62% to **93%** (top-5: 99%). This is a confirmed,
   fresh-data result and the strongest accuracy number of Phase 3.
2. **Better attribution gives better defence against groups the defender knows.** On training
   actors, all three defence tests hold even after Holm correction: kill-chain attribution
   makes `harden_2u1s_killchain` the best defender, beating the best attribution-free
   defender by +2.20 per episode (p = 5e-8).
3. **Against never-seen groups (the pre-registered primary set) the defence benefit is not
   confirmed.** The effects point the same way but are smaller and not significant (G1 p =
   0.06). This is expected from the design: held-out groups are not hypotheses, so the belief
   can only approximate them through similar known groups. Open-set detection (A2) flags fewer
   than half of them. On the fresh held-out seeds, the attribution-free `harden_2u1c` has the
   lowest breach rate (77.3%).
4. **Honest summary:** kill-chain attribution is accurate (A1) and improves defence against
   known threat groups. Extending that benefit to unseen groups needs better open-set
   handling: the main remaining gap for the project's zero-day goal.

## 6h. Multiple comparisons and test-set reuse (statistical honesty note)

**Holm correction across all primary tests.** Phase 3 ran 8 pre-registered primary superiority
tests, each on its pre-registered primary set. To guard against "one of many tests was lucky",
here they are corrected together (Holm, m = 8; computed by `../verify_results.py --holm`). M1 is a
non-inferiority test decided by a confidence interval, so it is not in this family.

| test | p | Holm p | direction as claimed? | verdict after correction |
|---|---|---|---|---|
| 6d H1 | 2.5e-5 | 1.5e-4 | yes | **Holds** |
| 6e S1 | 0.349 | 0.698 | no | not met (as before) |
| 6e S2 | 0.017 | 0.083 | yes | **No longer significant** |
| 6f M2 | 7.2e-186 | 5.7e-185 | yes | **Holds** |
| 6f S1 | 0.018 | 0.083 | no (learned is slightly worse) | not met (as before) |
| 6f S2 | 0.897 | 0.897 | yes | not met (as before) |
| 6g A1 | 2.4e-27 | 1.7e-26 | yes | **Holds** |
| 6g G1 | 0.061 | 0.184 | yes | not met (as before) |

The three headline results (attribution helps harden-ahead, H1; the learned defender beats the
flat DDQN, M2; kill-chain attribution is accurate, A1) survive the correction. The 6e S2 result
("TKG features help the learned defender generalise") does not, and the 6f re-test of S2 on
fresh seeds found no difference either. Section 8 therefore lists it as not supported.

**Test-set reuse.** Seeds `2·10**12 + i` were used for the main run (section 4) and reused for 6c,
6d and 6e. Within those sections, design choices were made on tuning seeds (`10**12 + 90_000 + i`)
and then tested once, but the same test episodes served several sections. Sections 6f and 6g
therefore each used a FRESH test set (`3·10**12 + i` and `4·10**12 + i`) that nothing had touched.
The main new claims (M1, M2 and A1) rest on those fresh sets. H1 (6d) rests on the reused set
and should be cited with this caveat.

## 6i. Robustness to an adaptive attacker (pre-registered 2026-12-14, before the fresh seeds were used)

**Why.** All results so far use a scripted attacker that ignores the defender's mitigations. The
First Review promised "self-play vs. adversary". A full self-play attacker is out of scope (see
`../README.md` section 8, decision 2). This is the in-scope check: does the defence still hold
when the attacker **adapts** to the defender?

**Adaptive attacker (`attacker_evade` in `../config.py`).** Before each attempt the attacker sees
which mitigations are deployed in the target's subnet. It down-weights every technique they
mitigate by `(1 − attacker_evade)`, choosing among its profile's alternatives. If every usable
technique is mitigated, it keeps its normal choice.
- `attacker_evade = 1.0`: a worst case, with perfect reconnaissance and full evasion
  whenever an alternative exists.
- `attacker_evade = 0`: exactly the scripted attacker of all other sections (unit-tested).
- No defender was retrained. The learned policies were trained against the scripted attacker,
  so this is an out-of-distribution test.

**Implementation check only (tuning seeds, training actors, 60 episodes).**

| return per step | scripted | evade 0.5 | evade 1.0 |
|---|---|---|---|
| greedy | −0.125 | −0.129 | −0.184 |
| teacher rule | −0.129 | −0.147 | −0.198 |
| no-op | −0.661 | −0.661 | −0.661 |

The no-op defender is unchanged, as expected, because it has no mitigations to evade. No
design choice was tuned on this.

**Fixed before the test**
- **Data: a FRESH test set**, seeds `5·10**12 + i`, never used before. 300 paired episodes per
  actor set; held-out actors primary; main environment (`current`).
- **Defenders:** the greedy playbook, belief-greedy, `harden_4u1s`, the learned schedule (kg and
  no_kg, 5 seeds each, the 6f runs), and the flat DDQN (`full`, 5 seeds).
- **Conditions:** `attacker_evade` = 0 (scripted), 0.5, and 1.0 (primary), all on the same seeds.
- **R1 (main):** under the adaptive attacker (1.0), the learned schedule (kg) is non-inferior to the
  greedy playbook. This needs both:
  - the lower bound of the 95% CI of the paired difference above −1.0 return per episode, and
  - a breach rate no more than 1 percentage point above the greedy playbook's.
- **R2:** under the adaptive attacker (1.0), the learned schedule (kg) beats the flat DDQN (paired,
  p < 0.05).
- **R3 (reported):** for every defender, the paired change from the scripted to the adaptive
  attacker (return and breach rate). This shows how much each defence relies on the attacker
  not adapting.

### Results (fresh seeds `5·10**12 + i`, 2026-12-14; `adaptive.json`, Fig. 9)

Run time 29 minutes. All defenders made 0 invalid actions.

| held-out actors: return per step / breach | scripted | evade 0.5 | evade 1.0 (primary) |
|---|---|---|---|
| Flat DDQN (section 4) | −0.523 / 67.1% | −0.537 / 69.3% | −0.557 / 72.3% |
| Greedy playbook | −0.135 / 0.0% | −0.146 / 0.0% | −0.189 / 0.0% |
| Belief-greedy | −0.144 / 0.0% | −0.157 / 0.0% | −0.187 / 0.0% |
| `harden_4u1s` (teacher) | −0.138 / 0.3% | −0.152 / 0.0% | −0.195 / 0.0% |
| Learned schedule, no TKG | −0.139 / 0.3% | −0.153 / 0.1% | −0.195 / 0.1% |
| **Learned schedule, with TKG** | −0.140 / 0.7% | −0.154 / 0.2% | −0.196 / 0.2% |

| test | training actors | held-out actors (primary) | verdict |
|---|---|---|---|
| **R1** learned (kg) non-inferior to greedy, adaptive attacker | −0.13, 95% CI [−0.58, 0.31]; breaches 0.5% vs. 0.0% | −0.43, 95% CI [−0.86, 0.00], p = 0.053; breaches 0.2% vs. 0.0% | **Met** on both sets |
| **R2** learned (kg) beats flat DDQN, adaptive attacker | +22.32, p = 2e-168 | +21.65, p = 4e-155 | **Met**: breaches 72.3% → 0.2% |

R3, the change from the scripted to the adaptive attacker (evade 1.0), paired on the same
held-out episodes:

| defender | return per episode | breaches |
|---|---|---|
| Greedy playbook | −3.22 (p = 1e-27) | ±0 |
| Belief-greedy | −2.58 | ±0 |
| `harden_4u1s` | −3.38 | −0.3 points |
| Learned (kg) | −3.37 (p = 4e-28) | −0.5 points |
| Learned (no_kg) | −3.39 | −0.3 points |
| Flat DDQN | −2.00 | **+5.2 points** |

**What this shows**
1. **The defence holds against an attacker that adapts to it.** The worst-case adaptive
   attacker knows every deployed mitigation and evades it. It costs every mitigation-based
   defender about 3.4 return units per episode (more hosts get compromised along the way). It
   does **not** turn this into breaches: the learned schedule stays at 0.2% breaches on unseen
   groups, because restoring compromised hosts does not depend on predicting the technique.
   The flat DDQN, which relies less on restore, gets 5 points more breaches.
2. **The learned defender is still as good as the best rules (R1) and far better than the flat
   DDQN (R2),** although it was trained only against the scripted attacker. It is, however,
   borderline slightly worse than the greedy playbook here (−0.43 per episode, p = 0.053; within
   the pre-registered margin).
3. **Caveat on the 0% figure:** on this second fresh set, the learned schedule had 0.7% breaches
   against the *scripted* attacker (6f: 0.0%). So across fresh test sets, its breach rate is
   **below 1%**, not exactly zero.
4. **What it does not show:** an attacker that learns over many episodes (self-play). That
   remains future work (`../README.md` section 8, decision 2).

## 6j. Attribution on real ATT&CK campaigns (E5 of `../../PREREGISTRATION.md`, 2026-12-22)

**Why.** The 93.3% of section 6g was measured on attacks the simulator generated from the same
group profiles the belief reads. This test asks the same belief to name the group behind **real**
campaigns. Evidence: the technique list of an ATT&CK 19.1 `campaign` object. Answer: the group it is
`attributed-to`.

**Design (fixed in `../../PREREGISTRATION.md` before the script was run; details in its
Deviations table).**
- `KillChainBelief`, unchanged, with default parameters.
- All 151 catalog groups are hypotheses.
- A campaign's techniques are an unordered bag; each technique's count is split over its platforms.
- Ties count against the true group.
- Campaigns: 56 live, of which 31 have no attributed group, 3 are attributed to groups outside the
  catalog, and 1 has fewer than 3 techniques. That leaves **21 campaigns**; the pre-registration
  estimated 22 from the raw file.
- Confirmatory test **E5**: true group in the top 5 more often than chance (5 / 151 = 3.3%), exact
  one-sided binomial test.

### Results (`campaigns.json`, `analysis_campaigns.py`)

top-1 / top-5 / top-10 / MRR, among 151 groups:

| evidence | kill-chain belief | Jaccard overlap with profile | largest profile first |
|---|---|---|---|
| all campaign techniques (**primary**, n = 21) | 14.3% / 23.8% / 33.3% / 0.214 | 9.5% / 19.0% / 23.8% / 0.174 | 0.0% / 23.8% / 57.1% / 0.123 |
| only techniques NOT in the group's profile (n = 19) | 0.0% / 0.0% / 0.0% / 0.007 | 0.0% / 0.0% / 0.0% / 0.007 | 0.0% / 26.3% / 63.2% / 0.134 |
| dated profiles: links created before the campaign (n = 21) | 14.3% / 23.8% / 38.1% / 0.215 | 9.5% / 23.8% / 28.6% / 0.175 | 4.8% / 23.8% / 42.9% / 0.146 |
| dated profiles, techniques not in profile (n = 19) | 0.0% / 0.0% / 0.0% / 0.010 | 0.0% / 0.0% / 0.0% / 0.007 | 5.3% / 26.3% / 47.4% / 0.158 |

**E5: met.** 5 of 21 campaigns have the true group in the top 5 against 3.3% chance, p = 5.2e-4.
Even with the largest possible Holm factor for the family E1, E3, E5 (×3), the adjusted p is 1.6e-3.

**What this shows**
1. **The real-world accuracy is far below the simulated one:** 14.3% top-1 on real campaigns vs.
   93.3% on simulated attacks (6g). The 93.3% must be reported as accuracy *in the simulator*, not as
   real-world attribution accuracy.
2. **The belief is better than chance and better than simple profile overlap at the top of the
   list** (top-1 14.3% vs. 9.5%, MRR 0.214 vs. 0.174). But it is **no better than "largest profile
   first" at top-5** (23.8% each) and worse at top-10 (33.3% vs. 57.1%). Groups with large profiles
   carry out many documented campaigns, and the belief does not use that prior.
3. **All of the signal comes from techniques already in the profile.** On the techniques a campaign
   adds beyond the profile, every profile-based method ranks the true group near the bottom.
4. **It is not MITRE copying the campaign into the profile.** Profiles built only from links
   created before the campaign give the same result (14.3% / 23.8%).
5. **Likely cause, a mismatch between the simulator and the real data (hypothesis, not tested
   here):** real campaigns use 57% techniques outside the group's profile (226 of 520 in the
   profile), but the belief assumes 25% (`p_off`, from the simulator). Each off-profile technique
   pushes large-profile groups down, e.g. Lazarus Group ranks 44th on Operation Dream Job although
   29 of its 55 techniques are in its profile.
   **Not done here:** tuning `p_off` or adding a group-size prior on these 21 campaigns would be
   tuning on the test set. Any such change has to be chosen on other data first (for example, links
   added in the 2022 development window) and then confirmed on new evidence. **This was done
   afterwards in 6l and 6m.**

## 6k. Does the Phase 2 forecast help the defender? (step D of `../../PREREGISTRATION.md`, 2026-12-22)

**Question (E3, the planned headline test).** The attacker is one of the 31 ATT&CK groups that MITRE
gave new technique links from 2023 on. It uses its full 19.1 profile. The `belief_greedy` defender
(code unchanged) is told one of four things about each group:
- **STALE:** its links from before 2023;
- **BASELINE:** STALE plus the top-k links of group-kNN;
- **FORECAST:** STALE plus the top-k links of the Phase 2 forecaster
  (`../../phase2/FORECAST_RESULTS.md`);
- **ORACLE:** its true 19.1 profile.

Scarce setting; details fixed before the run (Deviations table of the pre-registration).

**Headroom check first (stop rule 1), development seeds `6·10**12 + i`, 300 paired episodes.**

Return per episode / breach rate:

| k | STALE | BASELINE | FORECAST | ORACLE | correct added links (BASELINE / FORECAST) |
|---|---|---|---|---|---|
| 5 | −29.35 / 94.3% | −29.68 / 95.0% | −29.42 / 95.0% | −29.23 / 92.7% | 21 / 26 of 155 |
| 10 | −29.35 / 94.3% | −29.48 / 94.7% | −30.23 / 95.0% | −29.23 / 92.7% | 49 / 40 of 310 |
| 20 | −29.35 / 94.3% | −28.29 / 92.7% | −29.60 / 95.7% | −29.23 / 92.7% | 84 / 70 of 620 |

**Headroom: not passed.** ORACLE − STALE = +0.12 return/episode (SE 0.51), one-sided p = 0.41;
breaches −1.7 points. Knowing exactly which techniques the group will later be documented using does
not measurably help this defender. As pre-registered, **E3 is reported as "no headroom", not as a
negative result, and the test seeds `7·10**12 + i` were not used** (`analysis_forecast.py --phase
test` refuses to run).

Exploratory only, development seeds: FORECAST − BASELINE is +0.26 (k = 5), −0.75 (k = 10) and
−1.31 (k = 20). The best single cell is BASELINE at k = 20, above ORACLE. This is noise-level
variation, consistent with the knowledge making little difference.

**Why there is no headroom (interpretation):**
1. **The new links are a small part of what the attacker does.** For these 31 groups, 454 links were
   added after 2022 against 2,864 already known. Most attacks use techniques the stale profile already
   contains.
2. **ATT&CK mitigations are broad.** One mitigation covers many techniques, so an extra 10–20 known
   techniques rarely changes which 3 mitigations rank highest (the same reason as in 6c).
3. **This setting is very hard for every defender** (93–95% breaches): 3 mitigations and 3 restores
   are not enough against these large, active groups, whatever the defender knows.

**What it means for the project claim.** The pre-registered end-to-end question cannot be answered
positively in this simulator. Even a perfect forecast of future ATT&CK links would not improve
defence measurably, so a better forecaster could not either. Together with E1 (not met) and E2 (no
effect of time), the honest conclusion is that the value of the knowledge graph for defence comes
from its static actor → technique → mitigation structure (6c, 6d, 6g), not from forecasting how it
changes. A different, separately pre-registered design (for example an attacker restricted to its
new techniques) could test a narrower version. It was not run here.

## 6l. Improved attribution for real campaigns (E6, section 10 of `../../PREREGISTRATION.md`, 2026-12-22)

**Why.** 6j showed the simulator-built belief is weak on real campaigns. Four changes were fixed in
advance, with **no tuning on any data** (every setting written down before any code):

| change | rule |
|---|---|
| C1 | off-profile rate averaged over 0.05, 0.15, …, 0.95 instead of fixed at 0.25 |
| C2 | group prior proportional to the number of techniques in its profile |
| C3 | malware and tools as a second kind of evidence (same off-list averaging as C1) |
| C4 | a technique whose parent or sub-technique is in the profile counts as half a match |

`new` = C1 + C2 + C3 + C4. With all four switched off, the code reproduces E5 exactly (unit test).

**Three evaluation sets** (`analysis_campaigns_v2.py`):
- **dev:** 18 pseudo-campaigns made of a group's links added in 2022, knowledge from before 2022.
  For finding bugs only; every technique and every software in them is new to the group by
  construction. It found one bug: groups with no known technique scored as generic attackers and
  outranked every real group. They are no longer candidates (Deviations table).
- **seen:** the 21 campaigns of 6j. **Already seen, so not evidence.**
- **fresh (the test):** ATT&CK 19.2, 20.0 and 20.1 add only one new campaign, with no group. So,
  as logged in the Deviations table before any score, the fresh set is **AnnoCTR reports**
  (Phase 1's corpus) whose expert links name exactly one ATT&CK group and at least 3 techniques:
  22 reports, of which 3 were dropped because their group had no known technique before the report
  date, leaving **19 reports**. For each report the model only sees 19.1 links created **before the
  report's date** (50 to 103 candidate groups). Run once.

### Results (`campaigns_v2_dev.json`, `campaigns_v2_seen.json`, `campaigns_v2_fresh.json`)

top-1 / top-5 / top-10 / MRR:

| model | dev (n = 18) | seen (n = 21, not evidence) | **fresh (n = 19)** |
|---|---|---|---|
| `e5` | 0.0% / 0.0% / 0.0% / 0.011 | 14.3% / 23.8% / 33.3% / 0.214 | 0.0% / 0.0% / 5.3% / 0.035 |
| `e5+C1` | 0.0% / 0.0% / 0.0% / 0.011 | 9.5% / 23.8% / 38.1% / 0.201 | 0.0% / 0.0% / 5.3% / 0.032 |
| `e5+C2` | 0.0% / 0.0% / 0.0% / 0.015 | 14.3% / 23.8% / 38.1% / 0.227 | 0.0% / 0.0% / 0.0% / 0.029 |
| `e5+C3` | 0.0% / 0.0% / 0.0% / 0.011 | 42.9% / 66.7% / 71.4% / 0.527 | 21.1% / 26.3% / 31.6% / 0.265 |
| `e5+C4` | 0.0% / 0.0% / 0.0% / 0.011 | 9.5% / 14.3% / 47.6% / 0.174 | 0.0% / 5.3% / 10.5% / 0.045 |
| `new` | 0.0% / 0.0% / 0.0% / 0.020 | 66.7% / 76.2% / 85.7% / 0.711 | 26.3% / 36.8% / 36.8% / 0.338 |
| `jaccard` | 0.0% / 0.0% / 0.0% / 0.010 | 9.5% / 19.0% / 23.8% / 0.174 | 0.0% / 5.3% / 5.3% / 0.051 |
| `largest_profile` | 5.6% / 5.6% / 11.1% / 0.096 | 0.0% / 23.8% / 57.1% / 0.123 | 0.0% / 15.8% / 26.3% / 0.087 |

**Pre-registered tests on the fresh set (Holm over E6a–E6c):**
- **E6a met:** `new` beats chance (mean chance 6.6% top-5; exact Poisson-binomial), Holm p = 3.9e-4.
- **E6c met:** `new` beats `e5` at top 5: 7 reports in the top 5 only with `new`, 0 only with `e5`, Holm p = 0.016.
- **E6b not met:** `new` vs "largest profile first": 7 vs 3, p = 0.172.

The section's main claim needed E6b and E6c, so it is **not met**: on unseen reports the new model
beats chance and the old model, but is not shown to beat the simple rule.

**What this shows**
1. **Malware and tools are what work.** C3 alone takes fresh top-5 from 0% to 26.3%; the other
   three changes add little, and C4 alone is slightly worse on the seen set. Every one of the 7
   fresh hits had at least one of the report's software in the group's earlier list; with no
   software match, the best rank was 13th.
2. **The 76.2% on the seen campaigns does not carry over in full**, because the fresh setting is
   harder: at each report's date, 89% of its techniques were not yet in the group's ATT&CK profile
   (seen campaigns: 52%).
3. **The honest real-world number for the improved model is 36.8% top-5 on unseen reports with
   past-only knowledge.**

## 6m. Report-level test with more data (E7, section 11 of `../../PREREGISTRATION.md`, 2026-12-22)

**Why.** 19 reports are too few to separate the model from the simple rule (E6b), and all 40 real
cases used so far had been seen. ATT&CK cites the report behind each group → technique and group →
software link, which gives a much larger set.

**Design (fixed before any score; `analysis_campaigns_v3.py`).**
- One case = one (group, report) pair: the group's techniques (at least 3) and software that cite
  that report. Excluded: reports also cited by a campaign (219 pairs had too few techniques, 9 reports
  overlapped campaigns, 29 named several groups).
- **Leave one report out:** the group keeps only links that also cite another report. This setting
  is **not dated** (other reports may be later), so it is easier than the AnnoCTR test of 6l.
- Split fixed by a hash of the report name: **dev 310 cases (301 usable)** for tuning, **test 262
  (249 usable)** scored once.
- Tuned on dev: neighbour smoothing (techniques and software of the 20 most similar groups,
  beta 0 / 0.1 / 0.3) and evidence weights (software ×1 / 2 / 3, size prior on/off): 18
  configurations, E6 among them. With E6 settings the code reproduces the E6 ranks exactly.

**Dev grid.** No new configuration beat E6: E6 (beta 0, software ×1, prior on) had the best dev
top-5, 49.2% / 65.4% / 73.4% / 0.570; the best smoothing had the same top-5 with lower MRR
(47.5% / 65.4% / 73.4% / 0.558). Largest profile: 4.3% / 14.0% / 20.6% / 0.100. **The frozen model
is E6 itself.**

### Test results (`campaigns_v3_test.json`, n = 249, run once)

| model | top-1 / top-5 / top-10 / MRR |
|---|---|
| **frozen model (= E6)** | 45.0% / 61.4% / 70.3% / 0.535 |
| largest profile first | 2.4% / 14.9% / 24.9% / 0.089 |
| chance (top-5) | 3.3% |

| cases | frozen model | largest profile first |
|---|---|---|
| with software (n = 166) | 56.0% / 69.9% / 76.5% / 0.632 | 1.2% / 13.9% / 21.7% / 0.073 |
| no software (n = 83) | 22.9% / 44.6% / 57.8% / 0.342 | 4.8% / 16.9% / 31.3% / 0.119 |

**Pre-registered tests (Holm over E7a–E7c):**
- **E7a and E7c met:** the model beats "largest profile first" at top 5, 126 cases in the top 5 only
  with the model and 10 only with the rule, Holm p = 1.6e-26. (E7a and E7c are the same comparison
  because tuning chose E6.)
- **E7b not met by construction:** the tuned model is E6, so there is no difference (0 vs 0).

On the seen sets the frozen model is unchanged: 76.2% top-5 on the 21 campaigns, 36.8% on the 19
AnnoCTR reports (`campaigns_v3_seen.json`).

**What this shows**
1. **With enough cases, the improved model clearly beats the simple rule** (61.4% vs 14.9% top-5),
   answering the question E6b could not with 19 reports.
2. **Tuning did not help.** Neighbour smoothing and heavier software weights did not beat the
   fixed E6 settings, so the score increase from 37% to 61% comes from the **easier setting**, not
   from a better model.
3. **Two numbers, two questions:** 61.4% = "given everything else known about every group, which
   group is this report about?"; 36.8% (6l) = "a new report, with only what was known at the time".

## 6n. Is the simulator realistic? Calibrating the attacker (E8, section 12 of `../../PREREGISTRATION.md`, 2026-12-23)

**Why.** Simulated attribution (6g, 93.3% top-1) is far above the real-data results (6j, 6l). The
obvious suspect was the attacker's off-profile rate: the simulated attacker leaves its ATT&CK
profile with probability 0.25 per attempt, while 57% of real campaigns' techniques (and 89% of the
dated AnnoCTR reports' techniques) are off-profile.

**Correction found before the test (tuning seeds only, logged in the Deviations table).** The real
rates are shares of *distinct* techniques, and on that measure the default simulator is already at
63%, above the campaigns' 57%. The rates were therefore matched on the same measure: 0.15 → 57%
(campaigns), 1.0 → 84% (the maximum, closest to AnnoCTR's 89%), 0.25 → 63% (default).

**Design.** Main environment, fresh seeds `8·10**12 + i`, 300 paired episodes per actor set, same
seeds in all three conditions; no defender retrained; beliefs unchanged. Attribution among the 121
training groups from **campaign-like evidence** (the distinct alerted techniques, as E5 scored real
campaigns; primary) and from full alerts (as in 6g). Script `analysis_calibration.py`,
results `calibration.json`.

### Part A: attribution (`calibration.json`, training actors, n = 300 each)

top-1 / top-5 / top-10 / MRR:

| attacker setting | distinct off-profile | campaign-like evidence | full alerts (as 6g) |
|---|---|---|---|
| 0.25 (default) | 63.0% | 63.0% / 87.0% / 93.7% / 0.730 | 95.0% / 99.7% / 100.0% / 0.972 |
| 0.15 (= campaigns' 57%) | 57.0% | 81.0% / 94.0% / 98.3% / 0.866 | 95.7% / 100.0% / 100.0% / 0.976 |
| 1.0 (closest to AnnoCTR's 89%) | 83.6% | 0.7% / 2.7% / 7.7% / 0.040 | 1.0% / 3.3% / 6.7% / 0.042 |

**Calibration criteria:**
- **K1 not met:** at the campaigns' off-profile share, simulated top-5 is 94.0%, far outside the
  real campaigns' Wilson 95% interval [10.6%, 45.1%] (real 23.8%).
- **K2 met:** at the AnnoCTR-like share, simulated top-5 is 2.7%, inside the interval [0%, 16.8%]
  of the same model on the dated AnnoCTR reports (real 0%).

**What this shows**
1. **The off-profile rate does not explain why the simulator is easier.** At the real campaigns'
   rate, simulated attribution is still near-perfect. The remaining differences are in *which*
   techniques attackers use off-profile: the simulated attacker picks popular ATT&CK techniques that
   every group might use, so they barely mislead the belief; real groups add specific techniques
   that point towards other groups. Real campaigns also rank among 151 groups (here 121).
2. **The simulator does reproduce the very noisy case** (K2). Attribution collapses when almost
   all techniques are off-profile, in simulation and in reality.
3. **Consequence (pre-registered outcome 2):** simulated attribution is reported as an **upper
   bound** for attackers that follow their documented behaviour, not as real-world accuracy.

### Part B: defence under the calibrated attackers (`calibration.json`)

Return per step / breach rate, held-out actors (300 paired episodes):

| defender | 0.25 (default) | 0.15 | 1.0 (noisiest) |
|---|---|---|---|
| greedy playbook | −0.140 / 0.0% | −0.133 / 0.0% | −0.143 / 0.0% |
| learned schedule, with TKG | −0.148 / 0.6% | −0.144 / 0.1% | −0.144 / 0.1% |
| flat DDQN (section 4) | −0.526 / 68.0% | −0.525 / 67.5% | −0.524 / 67.9% |

- **D1 (primary, noisiest attacker 1.0): met.** Learned schedule vs greedy playbook −0.06, 95% CI [−0.56, 0.43]
  return/episode; breaches 0.1% vs 0.0%. At 0.15 D1 is narrowly **not met**:
  −0.66, 95% CI [−1.10, −0.21], just past the −1.0 margin, with breaches 0.1% vs 0.0%.
- **D2: met at both rates.** The learned schedule beats the flat DDQN by +22.84 return/episode at
  both rates (Holm p = 2.2e-174 and 9.0e-173).
- **D3:** changing the attacker's off-profile rate changes no defender's breach rate by more than
  0.6 points.

**What this shows.** The defence results do not depend on the attacker following its profile:
with a fully off-profile attacker, the learned defender still keeps breaches at 0.1% on unseen
groups. Mitigation-based defence works on the techniques that hit the network, whoever uses them.

## 6o. Comparison with a published method on its own groups (post hoc, 2026-12-23)

**Not pre-registered; a reference point for related work.** CAPTAIN (Rani et al., arXiv 2409.16400)
attributes real vendor reports to 11 APT groups and reports 55.17% accuracy and 61.36% top-1 macro
precision on 145 held-out samples. `analysis_captain11.py` re-scores the E7 cases (6m) whose true
group is one of those groups, with only those groups as candidates. The model is the frozen E7 model;
nothing is tuned. APT17 (G0025) has 2 techniques in ATT&CK 19.1, below the catalog minimum of 5, so
10 groups remain (APT10 is menuPass and "RocketKitten" is G0130, Ajax Security Team, in ATT&CK).
Result file `captain11.json`.

| Split | Cases | Top-1 | Top-2 | Top-3 | Macro precision | Macro F1 |
|---|---|---|---|---|---|---|
| test (scored once in 6m) | 51 | 56.9% | 64.7% | 76.5% | 46.3% | 48.5% |
| dev + test | 102 | 60.8% | 70.6% | 79.4% | 55.1% | 56.6% |

Chance top-1 is 10%. The test top-1 Wilson 95% interval is [43.3%, 69.5%]. "Largest profile first"
scores 0% top-1: APT28 and Lazarus Group tie at 94 techniques, and leaving the report out always puts
the true group second.

**What this shows.** On CAPTAIN's groups, our top-1 accuracy is on par with theirs (56.9% vs 55.17%;
the interval includes their value) and macro precision is lower (46.3% vs 61.36%). Our model is not
trained on the evaluation reports: it matches against ATT&CK knowledge with the report left out.
Data, labels and splits still differ, so this is not a head-to-head benchmark.

## 7. Reproduce

From `phase3/`, with `../.venv-win`:

```
powershell -ExecutionPolicy Bypass -File .\run_phase3.ps1
..\.venv-win\Scripts\python.exe make_report.py --runs full no_embeddings no_kg oracle_actor
..\.venv-win\Scripts\python.exe train_dqfd.py --features full --seed 0 --run-name dqfd_full --threads 2   # section 6b, about 75 min
..\.venv-win\Scripts\python.exe analysis_actor_value.py --episodes 300                                     # section 6c, about 6 min
..\.venv-win\Scripts\python.exe analysis_attribution.py --episodes 300                                     # section 6d, about 4 min
powershell -ExecutionPolicy Bypass -File .\run_schedule.ps1                                                # section 6e, about 70 min
```

Sections 6f–6h, Phase 4 traces and the number check:

```
powershell -ExecutionPolicy Bypass -File .\run_schedule_main.ps1     # section 6f, about 75 min
..\.venv-win\Scripts\python.exe analysis_killchain.py --episodes 300 # section 6g
..\.venv-win\Scripts\python.exe analysis_adaptive.py --episodes 300  # section 6i, about 30 min
..\.venv-win\Scripts\python.exe analysis_campaigns.py                # section 6j, seconds
..\.venv-win\Scripts\python.exe analysis_forecast.py --phase dev     # section 6k, about 3 min (needs ../phase2 dated_attack.py and forecast_attack.py outputs)
..\.venv-win\Scripts\python.exe analysis_campaigns_v2.py --phase dev   # section 6l (also --phase seen; --phase fresh ran once and refuses to rerun)
..\.venv-win\Scripts\python.exe analysis_campaigns_v3.py --phase seen  # section 6m (--phase dev froze the model; --phase test ran once and refuses to rerun)
..\.venv-win\Scripts\python.exe analysis_calibration.py --smoke --episodes 6   # section 6n code check on tuning seeds (the 300-episode run used seeds 8·10**12 once, about 45 min)
..\.venv-win\Scripts\python.exe analysis_captain11.py           # section 6o, seconds (post hoc)
..\.venv-win\Scripts\python.exe make_traces.py --episodes 5          # traces_final/
..\.venv-win\Scripts\python.exe verify_results.py --holm             # section 6h + README number check
```

The section 6e pilot: `train_schedule.py --method {scratch,dqfd} {--kg,--no-kg} --seed 0 --run-name pilot_<method>_<kg|nokg>`.

## 8. What Phase 3 means for the project goal

**Project goal:** use a temporal knowledge graph of threat intelligence (Phase 1) and its
embeddings (Phase 2) to give a defender knowledge of *who* is attacking and *what* they will do
next, and show this leads to better defence, including against threat actors not seen
before.

| Part of the claim | Phase 3 evidence | Status |
|---|---|---|
| The TKG can drive a defence simulation | The threat catalog (697 techniques, 42 mitigations, 151 actors) comes straight from the Phase 1 snapshot; the attacker follows real ATT&CK group profiles; every action and trace links back to TKG node IDs | **Supported** |
| Knowing the attacker (from the TKG) can improve defence | Perfect attribution beats no attribution when resources are scarce (breaches 96% → 80% on held-out actors, p = 1e-9), but not in the main setting (section 6c) | **Supported only as an upper bound, and only when resources are scarce** |
| The defender can infer the attacker from alerts well enough to benefit | Deploying everything at once leaves nothing to infer: belief-greedy is never better than greedy (section 6c). With "harden ahead", alert-based attribution beats the same schedule without it on held-out actors (+1.43 return/episode, p = 2.5e-5, pre-registered) and captures about 84% of the oracle's gain (section 6d) | **Supported** (modest effect: breaches −3 points) |
| The TKG identifies the attacker from noisy alerts | Kill-chain attribution (technique → tactic → kill-chain step, technique → platform, group → profile): **93.3% top-1, 99.3% top-5** among 121 groups, vs. 62.0% / 79.3% for the simpler belief; fresh seeds, pre-registered, McNemar p = 2e-27, survives Holm (6g A1, 6h). On **real** ATT&CK campaigns (6j): 14.3% top-1, 23.8% top-5 among 151 groups, above chance (E5, p = 5.2e-4) but equal to "largest profile first" at top-5 | **Supported in the simulator**; on real campaigns better than chance, but modest |
| Real-world evidence (malware/tools, group size) improves attribution on unseen reports | Pre-registered, no tuning (6l): on 19 unseen AnnoCTR reports with past-only knowledge, 36.8% top-5 vs 0% for the 6j model (E6c, Holm p = 0.016) and 15.8% for largest profile (E6b, p = 0.17, not met). On 249 held-out leave-one-report-out cases (6m): 61.4% top-5 vs 14.9% (E7a, Holm p = 1.6e-26). Tuning on 301 dev cases found nothing better | **Supported**: beats the old model on unseen reports, and the simple rule given other reports' knowledge; with past-only knowledge, not shown to beat the simple rule |
| The simulator behaves like real attackers | Calibrated on distinct off-profile techniques (6n): at the real campaigns' rate, simulated attribution stays near-perfect (94.0% top-5 vs 23.8% real, K1 not met); at the AnnoCTR-like rate it matches (2.7% vs 0%, K2 met). The defence results hold at every rate (D1 met at the noisiest attacker, 0.1% breaches; D2 met) | **Partly supported**: realistic for defence; simulated attribution is an upper bound |
| It can flag never-seen groups as unknown | AUROC 0.857; at the threshold fixed on tuning data, 45% of held-out groups flagged at 6% false alarms (6g A2) | **Partly supported** |
| A learned (DDQN) defender can defend well | Main environment, fresh seeds, pre-registered: learned schedule (9 macro actions, from demonstrations, 5 seeds) has **0.0% breaches** on held-out actors vs. **71.3%** for section 4's flat DDQN (p = 7e-186, survives Holm) and is non-inferior to the best rules (6f M1, M2) | **Supported** |
| The defence holds against an attacker that adapts | Worst-case adaptive attacker (sees and evades every deployed mitigation), fresh seeds, pre-registered: learned defender 0.2% breaches on unseen groups, non-inferior to the greedy playbook (R1) and far better than the flat DDQN (R2, p = 4e-155). Adapting costs every mitigation-based defender about 3.4 return/episode but no extra breaches (6i) | **Supported** for a one-step adaptive attacker; a learning (self-play) attacker is future work |
| A learned (DDQN) defender beats rule-based defence | Equals the best rule, does not beat it: 6e S1 and 6f S1 not met (6f: slightly worse than its teacher, −0.04 per episode) | **Not supported** |
| TKG features help a learned defender | Flat DDQN: no reliable difference (4f). Learned schedule: kg > no_kg on held-out actors in 6e (+0.31, p = 0.017) but not after Holm correction (0.083, section 6h), and no difference on fresh seeds in the main environment (6f S2, p = 0.90). The agent hardly uses belief actions (≈0.1% / 0%) | **Not supported** |
| The Phase 2 embeddings help | No reliable difference between feature variants (section 4f) | **Not supported** |
| Forecasting new actor → technique links (real ATT&CK dates) improves defence | Phase 2 forecaster does not reliably beat group-kNN (E1 not met, `../../phase2/FORECAST_RESULTS.md`); even a perfect forecast does not help the defender (headroom p = 0.41, 6k) | **Not supported** (no headroom in this simulator) |
| It generalises to unseen actors | Attribution helps held-out actors as much as training actors (H1: +1.43 vs. +1.53), even though they are not belief hypotheses: they are predicted through similar known groups (section 6d). The stronger kill-chain attribution improves defence against known groups (G1–G3, Holm-significant) but its gain on held-out groups is not significant (G1 +0.76, p = 0.061; 6g). The learned defender's 0% breaches hold on held-out actors (6f) | **Supported for harden-ahead (6d) and for the learned defender's breach rate (6f)**; the extra gain of better attribution is shown only for known groups |
| Knowing the attacker gives the best defence overall | A better attribution-free schedule (`harden_2u1c`) beats attribution-based harden-ahead (H3, p = 0.006) | **Not supported**: the TKG improves *which* mitigations, the schedule decides *when and where* |

**Suggested thesis wording.** "The knowledge graph's actor → technique → mitigation structure
has measurable defensive value. ATT&CK mitigations are generic, so knowing the attacker
changes the best mitigation choice only when resources are scarce. There, perfect attribution
stops about 15 percentage points more attacks against unseen threat actors. Acting on
attribution requires timing: a defender that commits everything before any evidence cannot
use it. A 'harden ahead' defender instead protects the entry point at once and hardens
deeper subnets once alerts have revealed the likely attacker. Attribution inferred from noisy
alerts then improves defence significantly, including against threat actors never seen
before (pre-registered test, p = 2.5e-5), and captures most of the value of perfect
attribution. The effect is modest, and the deployment schedule matters more than
attribution. Modelling the kill-chain step and platform implied by each alerted technique
identifies the simulated attacking group among 121 with 93% top-1 and 99% top-5 accuracy (on
real ATT&CK campaigns, 14% top-1 and 24% top-5 among 151 groups, above chance; adding the
malware and tools a report names, as a pre-registered change, raises this to 37% top-5 on unseen
reports with past-only knowledge and to 61% top-5 on 249 held-out report cases, where it clearly
beats a largest-profile baseline), and this
better attribution improves defence against known groups; for never-seen groups the gain was
not significant. A Double DQN defender over the flat 172-action space failed to learn (71%
breaches against unseen groups). Learning the schedule over 9 macro actions, started from
demonstrations, reduced this to 0% on a fresh pre-registered test set and was non-inferior
to the best rule-based defence, but did not exceed it, and it did not learn to use
attribution-ranked mitigations. Against a worst-case attacker that sees and evades every
deployed mitigation, the learned defender still kept breaches below 1% (0.2%), at a moderate
cost in compromise."

**Limitations to state in the thesis**
- **Simulator:** a custom, abstract simulator (not CybORG or CyberBattleSim). The decision and
  its reasons are in `../README.md` section 8.
- **Attacker:** scripted, following real ATT&CK group profiles. Robustness was tested against a
  one-step adaptive attacker (6i), but not against one that learns over many episodes
  (self-play).
- ATT&CK mitigation data is generic, and 29% of techniques have no mitigation, so attribution
  can only change the best defence when resources are scarce. The scarce setting is a
  deliberate stress test (80–96% breaches), not a realistic operating point.
- The environment belief's predictive distribution is unsmoothed (section 6d). This was found
  after the main runs and left unchanged, so that those runs stay reproducible.
- The positive attribution result (6d) is modest: about 3 breach points. It used the test set
  shared with sections 4 and 6c–6e (section 6h).
- The simulated attacker's off-profile techniques are popular, generic ones, so simulated
  attribution stays easier than real attribution at the same off-profile rate (6n). Simulated
  attribution numbers are upper bounds.
- Real-world attribution (6j–6m) rests on few unseen dated cases (19 AnnoCTR reports). A report
  naming one group is taken as its attribution, and the 249-case test (6m) is not dated, so it may
  use knowledge from later reports.
- No learned defender beats the best rule. The learned defender's strength is reliability
  (breaches below 1% on every fresh test set, including against the adaptive attacker), not a
  new strategy.

**Future work, in order of promise**
1. A richer attack-surface model, in which actors differ in where and how they attack, not
   only in which techniques they use, so that attribution matters without scarce resources.
2. Demonstrations that use the belief actions (for example `harden_ahead_belief`), or
   exploration targeted at them, so that RL can learn when attribution is worth acting on.
3. A sequence model on Phase 2's temporal embeddings for attribution, compared against the
   matched belief, which is already near the true-profile ceiling for "what comes next".
4. A learning attacker (self-play), starting from the adaptive attacker of 6i, and porting the
   environment to CybORG.

**Phase 3 status: complete.** Every planned step has run, every pre-registered test is
reported (with Holm correction across all primary tests, section 6h), each part of the thesis
claim is mapped to its evidence above, `../verify_results.py` checks the numbers in this file
against the JSON files, and `traces_final/` holds the decision traces for Phase 4.
