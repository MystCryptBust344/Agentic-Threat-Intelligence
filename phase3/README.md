# Phase 3: Knowledge-graph-grounded defence agent (masked Double DQN)

Status (2026-12-14): **complete.** All steps have run (section 8). The results and their
explanation are in `results/README.md` (read its section 8 first). `verify_results.py` checks
that every number written there matches the result files.

## 1. What Phase 3 does, in one paragraph

A defender agent protects a small simulated enterprise network (15 hosts in 3 subnets) against
an attacker. The attacker behaves like a real threat group: it is one of the ATT&CK groups in
our knowledge graph, and it uses that group's own techniques, in kill-chain order. Each step,
the defender sees only noisy alerts ("technique T seen on host H"). It picks one action:
deploy an ATT&CK mitigation on a subnet, isolate a host, restore a host, monitor a host, or do
nothing. A **mask** removes actions that are unsafe or not allowed (budget used up, no evidence
on that host, isolating a critical server, and so on). The agent is a **Double DQN** that only
ever chooses among valid actions. We then measure whether knowledge from Phases 1 and 2 (who
the attacker probably is, what it will do next, which mitigation stops that) makes the defender
better than defenders without that knowledge, **including against threat groups it never saw
in training**.

## 2. Why it is designed this way

| Decision | Why |
|---|---|
| Custom, seeded environment (Gymnasium API, no simulator dependency) | The First Review puts packet-level simulation out of scope. Existing simulators (CyberBattleSim, CybORG) do not use ATT&CK techniques as their attacker actions, so they cannot use our knowledge graph. A seeded environment also makes every result reproducible, in the same way Phase 2 was made reproducible. **Open decision:** confirm with the supervisor that a custom environment is accepted (see section 8). |
| Attacker = a real ATT&CK group's technique profile from the TKG | It links Phase 3 to Phase 1's graph. The attacker's techniques come from `uses` edges (Threat-Actor → Attack-Pattern), and the order of its steps comes from ATT&CK tactics. |
| Defender mitigations = ATT&CK Course-of-Action nodes linked by `mitigates` edges | Each defender action is a node in the graph, so a decision can be explained by pointing at graph edges. This is what Phase 4 needs. |
| 42 mitigations, applied per **subnet**, not per host | Only 44 of the 268 Course-of-Action nodes are current (224 are deprecated). "Do Not Mitigate" and "Pre-compromise" are not actions, which leaves 42. Applying them per subnet gives 172 actions in total (42×3 + 3×15 + 1). A flat per-host design would give 676, and per-subnet is also how most of these controls are deployed in practice (User Training, Network Segmentation, ...). |
| Action mask with safety and topology rules | This is the "topology-constrained, safety-constrained response" promised for gap G2. The agent cannot pick an action that breaks a rule, and the logs show 0 invalid actions. |
| Defender infers the actor from alerts (Bayesian belief), never from the ground truth | Giving the true actor to the defender would make the task trivial. We measured this: with clean alerts, 3 techniques identify the actor 86% of the time. So alerts are noisy (missed detections, false alerts, off-profile techniques), and held-out groups are **not** among the defender's candidates; it has an explicit "unknown actor" hypothesis instead. |
| Held-out threat groups (20%) | This is the Phase 3 version of Phase 2's zero-day question: does the policy still work against a group it never trained on? |
| Phase 2 embeddings used as features, with ablations | Phase 2's forecaster is weak (validation Hits@10 0.097), so we do **not** assume its embeddings help. We test it: full features vs. no embeddings vs. no knowledge-graph features at all, plus an oracle that is given the true actor (an upper bound only). |
| Rewards scaled to [−1, 0] per step | This addresses gap G2 (RL rewards in the literature are unbounded and unnormalised). A breach ends the episode and charges −1 for every remaining step, so letting the attacker win early can never look good. |

## 3. Architecture

```
phase1_output/tkg_pyg_snapshot.pt ─┐
phase1_output/tkg_node_index.json ─┤
enterprise-attack.json (tactics, ──┼─► kg_adapter.py ─► artifacts/catalog.pkl
   platforms, tactic order)        │       techniques (+tactics, platforms), 42 mitigations,
phase2/runs/main/                  │       mitigates matrix [M,T], actor profiles [A,T],
   phase3_node_embeddings.pt ──────┘       train / held-out actor split, embeddings
                                                   │
             ┌─────────────────────────────────────┴───────────────────┐
             ▼                                                         ▼
   attacker.py  (scripted ATT&CK group:                     belief.py (defender side:
     kill-chain stages, profile techniques,                   posterior over KNOWN actors
     platform-aware, blocked by mitigations)                  + "unknown"; next-technique
             │                                                forecast; mitigation relevance)
             ▼                                                         │
   env.py  CyberDefenseEnv  (15 hosts, 3 subnets, noisy alerts, ◄──────┘
             masks, normalised reward, Gymnasium-style reset/step)
             │  observation + action mask
             ▼
   ddqn.py  masked Double DQN  ◄── train.py (seeds, checkpoint on validation return)
             │
             ▼
   evaluate.py  policies × {training actors, held-out actors}, paired episodes
             ├─► results/*.json   (all numbers come from here)
             └─► results/traces/*.jsonl  (decision traces with graph node ids → Phase 4)
```

## 4. How one episode runs

1. `reset(seed)`: sample an actor (a training actor while training; a held-out actor for the
   zero-day test), host platforms and links between subnets.
2. Each step:
   1. The defender's action is applied. An invalid action raises an error, because agents must
      use the mask.
   2. The attacker makes two attempts. On its most advanced host it tries the next kill-chain
      stage:
      `initial-access → execution → persistence/stealth/defense-impairment →
      privilege-escalation/credential-access → discovery → lateral-movement`
      (or `collection/exfiltration/impact` on a critical host, which is a breach). The
      technique comes from the group's profile, filtered by tactic and host platform. With
      probability 0.25 it is an off-profile technique. Success probability is 0.75, cut by 60%
      if a deployed mitigation in that subnet covers the technique (budget: 6 deployments).
   3. Alerts: each attempt is detected with probability 0.30 (0.9 on a monitored host), and each
      step adds a false alert with probability 0.15.
   4. The defender's belief is updated **from alerts only**.
   5. Reward: −(0.7·weighted compromise + 0.2·disruption + 0.1·action cost), in [−1, 0].
      Compromise and disruption are both weighted by importance (user 1, server 2, critical 4).
      A restored host is re-imaged and stays offline (counted as disruption) for 6 steps.
3. The episode ends at 60 steps, or at a breach (reward −(steps remaining)).

## 5. Interface

**Inputs** (read-only, hash-checked):

| File | Used for |
|---|---|
| `../phase1/phase1_output/tkg_pyg_snapshot.pt` (loaded through `phase2_data.load_tkg`, so Phase 2's checks run) | `uses` and `mitigates` edges, edge `threshold_weight` |
| `../phase1/phase1_output/tkg_node_index.json` | names; revoked/deprecated flags |
| `../enterprise-attack.json` | tactic order, technique tactics and platforms |
| `../phase2/runs/main/phase3_node_embeddings.pt` | 128-d technique and actor embeddings; must have the same `snapshot_sha256` and `node_ids` as the snapshot, otherwise the loader stops |

**Outputs:**

| Path | Content |
|---|---|
| `artifacts/catalog.pkl`, `artifacts/catalog_summary.json` | the threat catalog and its counts and input hashes |
| `runs/<run>/seed<k>/policy.pt`, `train_log.json` | trained Q-network (with config) and learning curve |
| `results/eval_<set>.json` | per-policy metrics (mean ± std over episodes and seeds) |
| `results/traces/<policy>_<set>.jsonl` | per-step decisions: alerts, valid-action count, chosen action, top Q-values, belief (top actors, P(unknown)), graph node ids of the techniques and mitigations involved |

## 6. Leakage rules (enforced in code and tests)

* The observation is computed from public state (alerts, the defender's own actions, time and
  budget) and the belief. It never reads the attacker's actor or host stages. A test changes
  the true actor after a step and checks that the observation is unchanged.
* Held-out actors are not in the defender's candidate list, and their embeddings are never put
  into an observation.
* `oracle_actor` mode deliberately gives the true actor. It is only an upper bound and is
  labelled as such everywhere.
* Known limitation: the technique embeddings were computed by Phase 2 on the whole graph, which
  includes held-out actors' `uses` edges. The effect is indirect (it goes through technique
  vectors, not actor vectors). It is listed here, not hidden.

## 7. Files

| File | Purpose |
|---|---|
| `config.py` | all constants: environment, reward, training, feature modes |
| `kg_adapter.py` | builds and caches the threat catalog from Phase 1, Phase 2 and ATT&CK |
| `belief.py` | Bayesian actor posterior, next-technique forecast, mitigation relevance |
| `attacker.py` | scripted ATT&CK-group attacker and kill-chain stages |
| `env.py` | `CyberDefenseEnv`: network, actions, masks, alerts, reward, observation |
| `baselines.py` | no-op, random-valid, greedy-coverage, belief-greedy policies |
| `ddqn.py` | Q-network, replay buffer, masked Double DQN update |
| `train.py` | training over seeds; checkpoint chosen on validation return |
| `evaluate.py` | paired evaluation of all policies; JSON results and decision traces |
| `tests/test_phase3.py` | unit tests on a small synthetic catalog, plus real-data checks (skipped if inputs are missing) |

## 8. Step plan and status

| # | Step | Status |
|---|---|---|
| 0 | Windows Python 3.11 venv (`../.venv-win`) from `../requirements.txt` | done 2026-12-12 (Python 3.11.9; all pins installed). Phase 1/2 tests re-run 2026-12-14 on this venv: Phase 1 103 passed, 7 skipped (all 7 are `test_neo4j_live.py`, which needs a running Neo4j server); Phase 2 36 passed |
| 1 | `kg_adapter.py`: catalog + `catalog_summary.json` | done: 42 mitigations, 697 techniques, 151 actors (121 train / 30 held out) |
| 2 | `belief.py`, `attacker.py`, `env.py` + tests | done; 28/28 tests pass |
| 3 | baselines | done |
| 4 | masked Double DQN + training | done; 5,000-step smoke run works (0 invalid actions; the run folder was deleted in clean-up, and `test_smoke_training_runs_and_never_takes_invalid_actions` checks the same thing) |
| 4b | environment difficulty tuned on validation episodes (section 11) | done 2026-12-12 |
| 5 | evaluation: training vs. held-out actors; ablations `full`, `no_embeddings`, `no_kg`, `oracle_actor`; 5 seeds | **done 2026-12-12; negative result.** 0 invalid actions; DDQN (−0.52/step, 65% breaches) is far worse than the greedy baselines (−0.14, 0%); no reliable ablation effect. See `results/README.md` |
| 6 | Optional: an attacker that picks techniques using Phase 2's decoder scores. Do this only if a check shows Phase 2 ranks actor→technique links better than plain frequency | **not done (optional, by decision).** Phase 2's forecaster is weak (validation Hits@10 0.097), and the Phase 2 embeddings showed no reliable benefit here (section 4f of `results/README.md`), so the precondition is not expected to hold. Listed as future work |
| 7 | Report: numbers only from `results/*.json`, compared with baselines, with paired tests | done: `results/RESULTS.md` (generated) + `results/README.md` (explanation) |
| 8 | Fix the learning problem (imitation pre-training, reward shaping, longer training); see `results/README.md` section 6 | 1-seed check done 2026-12-12 (`train_dqfd.py`): pre-training on the playbook matches it (−8.10 vs. −7.95, 0% breaches); RL fine-tuning did not improve it and later degraded. The environment leaves little room above the playbook. See `results/README.md` 6b |
| 9 | How much is knowing the attacker worth? `analysis_actor_value.py` (+ opt-in `restore_budget`, 29/29 tests) | done 2026-12-14: perfect attribution is worth nothing in the main setting; when resources are scarce it cuts held-out breaches 96% → 80% (p = 1e-9), but alert-based attribution captures none of it. See `results/README.md` 6c and 8 |
| 10 | Attribution: diagnostics + "harden ahead" (`HardenAhead` in `baselines.py`, `analysis_attribution.py`) | done 2026-12-14. Pre-registered test on the test seeds: alert-based attribution beats the same schedule without it on held-out actors (+1.43 return/episode, p = 2.5e-5); the best rule overall is the attribution-free `harden_2u1c`. See `results/README.md` 6d |
| 11 | Learn the schedule with RL (`schedule_env.py`, 9 macro actions; `train_schedule.py`), kg vs. no_kg | done 2026-12-14 (pilot chose dqfd; 10 runs + test-seed evaluation). S1 not met: the learned schedule equals the best rule (held-out −0.08, p = 0.35). S2 formally met on held-out actors (+0.31, p = 0.017, seed-level p = 0.020), but via better generalisation, not attribution use (≈0.1% belief actions). See `results/README.md` 6e |
| 12 | Learned schedule in the MAIN environment (`run_schedule_main.ps1`, fresh seeds `3·10**12`) | done 2026-12-14. Held-out actors: **0.0% breaches** vs. 71.3% for the flat DDQN (M2, p = 7e-186); non-inferior to the greedy playbook (M1 met); does not beat its teacher (S1 not met); kg = no_kg (S2 not met). See `results/README.md` 6f |
| 13 | Kill-chain attribution (`attribution.py`, `analysis_killchain.py`, fresh seeds `4·10**12`) | done 2026-12-14. **93.3% top-1 / 99.3% top-5** (A1 met, p = 2e-27); open-set AUROC 0.857; defence gain Holm-significant on training actors, not on held-out (G1 p = 0.061). See `results/README.md` 6g |
| 14 | Holm correction across all primary tests, test-set reuse note, number check (`verify_results.py`, 76/76 then; 149/149 after rows 16–21), Phase 4 traces (`make_traces.py` → `results/traces_final/`) | done 2026-12-14. H1, M2, A1 survive Holm; 6e S2 does not (0.083). See `results/README.md` 6h |
| 15 | Adaptive attacker (`attacker_evade` in `config.py`, `analysis_adaptive.py`, fresh seeds `5·10**12`): decision 2 of section 8 | done 2026-12-14. Worst-case adaptive attacker (evade 1.0), held-out actors: learned defender **0.2% breaches**, non-inferior to the greedy playbook (R1 met), far better than the flat DDQN (72.3%, R2 met). Adapting costs every mitigation-based defender about 3.4 return/episode but no extra breaches. See `results/README.md` 6i |
| — | **Phase 3 complete** (results/README.md section 8: claim vs. evidence, limitations, future work) | 2026-12-14 |
| 16 | Attribution on real ATT&CK campaigns (`analysis_campaigns.py`; E5 of `../PREREGISTRATION.md`) | done 2026-12-22. 21 campaigns, 151 groups: **14.3% top-1, 23.8% top-5**, above chance (E5 met, p = 5.2e-4) but equal to "largest profile first" at top-5. The 93.3% of row 13 is accuracy in the simulator. See `results/README.md` 6j |
| 17 | Does the Phase 2 forecast help the defender? (`analysis_forecast.py`; step D / E3 of `../PREREGISTRATION.md`) | done 2026-12-22. Headroom check **not passed**: even the true future profile does not help (ORACLE − STALE +0.12 return/episode, p = 0.41), so E3 is "no headroom" and the test seeds were not used. See `results/README.md` 6k |
| 18 | Improved real-campaign attribution (`analysis_campaigns_v2.py`; E6, section 10 of `../PREREGISTRATION.md`): malware/tools, off-profile averaging, group-size prior, sub-technique matching, all fixed in advance | done 2026-12-22. Fresh set = 19 unseen AnnoCTR reports, past-only knowledge: **36.8% top-5** vs 0% for row 16's model (E6c met) and 15.8% for largest profile (E6b not met, p = 0.17). Malware/tools give almost all of the gain. See `results/README.md` 6l |
| 19 | Report-level test with more data (`analysis_campaigns_v3.py`; E7, section 11): 572 leave-one-report-out cases from ATT&CK citations, tuned on dev, test scored once | done 2026-12-22. Tuning found nothing better than row 18's model. Test (n = 249): **45.0% top-1, 61.4% top-5** vs 14.9% for largest profile (E7a met, Holm p = 1.6e-26); an easier, undated setting. See `results/README.md` 6m |
| 20 | Is the simulator realistic? Attacker calibrated to real off-profile rates (`analysis_calibration.py`; E8, section 12; fresh seeds `8·10**12`) | done 2026-12-23. The default simulator is already more off-profile than real campaigns (63% vs 57% distinct techniques). At the campaigns' rate simulated attribution stays at 94.0% top-5 (real 23.8%; K1 not met), at the AnnoCTR-like rate it matches (2.7% vs 0%; K2 met): simulated attribution is an upper bound. Defence holds against a fully off-profile attacker: 0.1% breaches on unseen groups (D1, D2 met). See `results/README.md` 6n |
| 21 | Comparison with a published method (`analysis_captain11.py`, post hoc): the frozen E7 model restricted to the 11 CAPTAIN groups (arXiv 2409.16400; 10 in our catalog) | done 2026-12-23. Test (n = 51): **56.9% top-1** vs CAPTAIN's 55.17% (on par; macro precision 46.3% vs 61.36%). See `results/README.md` 6o |

**Decisions (made 2026-12-14 as the project's working position; to be confirmed by the supervisor):**

1. **Custom environment: kept** (not CybORG/CAGE). Reasons:
   - CybORG and CyberBattleSim do not use ATT&CK techniques as attacker actions, so they
     cannot use the TKG, which is the point of the project.
   - The First Review puts packet-level simulation out of scope.
   - Every run is seeded and every number traces back to a JSON file (`verify_results.py`).
   - The environment was tuned on validation episodes only (section 11), and simple rules are
     strong in it, so the learned results are not inflated by an easy simulator.

   Limits stated in the thesis: abstract hosts and no traffic; success and detection
   probabilities are assumptions. Porting to CybORG is future work.
2. **No full self-play attacker; an adaptive-attacker stress test instead** (`attacker_evade`,
   `analysis_adaptive.py`, `results/README.md` 6i). Reasons:
   - The scripted attacker follows real ATT&CK group profiles from the TKG. A self-play attacker
     would learn whatever beats this defender, not what real groups do, and would no longer be
     tied to the graph.
   - Self-play is a research project in its own right and often unstable.
   - The First Review's "self-play vs. adversary" is addressed within scope by the adaptive
     attacker, which sees the deployed mitigations and evades them, on fresh pre-registered
     test seeds.

   Full self-play is future work.

## 9. How to run (from this folder)

```
python -m pytest tests -q                                   # unit tests (no data needed for most)
python kg_adapter.py                                        # build artifacts/catalog.pkl and print counts
python train.py --features full --seeds 0 1 2 3 4 --run-name full
python train.py --features no_embeddings --seeds 0 1 2 3 4 --run-name no_embeddings
python train.py --features no_kg --seeds 0 1 2 3 4 --run-name no_kg
python train.py --features oracle_actor --seeds 0 1 2 3 4 --run-name oracle_actor
python evaluate.py --runs full no_embeddings no_kg oracle_actor --episodes 200
python train_dqfd.py --features full --seed 0 --run-name dqfd_full --threads 2   # start from demonstrations
python analysis_actor_value.py --episodes 300                                     # value of attacker knowledge
python analysis_attribution.py --episodes 300                                     # harden ahead (6d)
powershell -ExecutionPolicy Bypass -File .\run_schedule.ps1                       # learned schedule, scarce (6e)
powershell -ExecutionPolicy Bypass -File .\run_schedule_main.ps1                  # learned schedule, main env (6f)
python analysis_killchain.py --episodes 300                                       # kill-chain attribution (6g)
python analysis_adaptive.py --episodes 300                                        # adaptive attacker (6i), about 30 min
python make_traces.py --episodes 5                                                # Phase 4 traces
python verify_results.py --holm                                                   # Holm table + number check (6h)
```

On this Windows machine, use `..\.venv-win\Scripts\python.exe` in place of `python`.

## 10. Success criteria (decided before seeing results)

* 0 invalid actions for every policy (the mask works).
* The main claim needs `full` DDQN to beat `belief_greedy` and `greedy_coverage` on **held-out
  actors**, over 5 seeds with a paired test, p < 0.05, using normalised return and breach rate.
* Whether knowledge-graph or embedding features help is answered by `full` vs. `no_kg` and
  `full` vs. `no_embeddings`. "They don't help" is a valid result and will be reported as such.

## 11. Environment tuning record (2026-12-12, before any final evaluation)

All tuning used **validation episodes only**: training actors, seeds `10**12 + 90_000 + i`
(60 episodes). The evaluation seeds (`2·10**12 + i`) and the held-out actors were not used.
Scripts were throw-away sweeps; the numbers below are their output.

**Problem with the first draft.** A fixed playbook (deploy the most-covering mitigations, restore
hosts that alert) was never breached in any of 18 budget × efficacy × success settings, even with
4 mitigations at 50% strength. Ablations showed why: **either** defence alone was enough. Removing
restores still gave 0 breaches, and so did removing mitigations. Restoring was instant and nearly
free: the playbook re-imaged about 23 compromised hosts per episode, including critical servers,
at almost no reward cost. Lowering detection, raising attacker success to 0.9 or lengthening
episodes to 100 steps still gave 0 breaches. With no room above a fixed rule, a learned policy
could not show anything.

**Changes (model, not only numbers), each a config switch:**

| Change | Why it is realistic |
|---|---|
| `restore_steps = 6`: a restored host is re-imaged and stays offline for 6 steps | re-imaging takes time; the host is out of service meanwhile |
| `disruption_by_criticality = True`: out-of-service hosts weighted like compromise (critical 4×) | taking a database server offline costs the business more than a laptop |
| `attacker_actions_per_step = 2` | an attacker's tempo is not tied to the defender's decision cycle |
| `p_success 0.75`, `mitigation_efficacy 0.60`, `mitigation_budget 6`, `p_detect 0.30` | mitigations reduce rather than eliminate a technique; detection coverage is partial |

**Result on the same validation episodes (normalised return per step, breach rate):**

| Policy | First draft | Tuned |
|---|---|---|
| no-op | −0.26, 0.40 | −0.68, 1.00 |
| random valid | −0.18, 0.13 | −0.61, 0.93 |
| greedy coverage | −0.05, 0.00 | −0.13, 0.00 (restore after 1 alert) |

The playbook still prevents breaches, so a 20–40% playbook breach rate (the original aim) was
**not** reached. But there is now measurable headroom on return: simple variants of the same
playbook score from −0.127 to −0.253 (restore after 1, 2 or 3 alerts; with or without isolation),
so the decisions matter. The baselines use the best variant found (restore after 1 alert, no
isolation), so the DDQN is compared against the strongest simple rule, not a weak one. Breach rate
is therefore expected to separate random from rule-based defenders. The DDQN-vs-playbook
comparison will mostly be decided by return (less compromise for the same disruption).
