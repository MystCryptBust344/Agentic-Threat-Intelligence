# Pre-registration: main claim and end-to-end test

Fixed on **2026-12-22**, before any code for this test was written and before any result for it was
seen. After this date the only allowed changes are the ones listed in section 8 ("Deviations"), each
dated and with its reason. Results are reported whatever they turn out to be.

## 1. Why this document

Phases 1 to 3 work as software, but the results do not yet show that one phase improves the next:

- Phase 2 ablations: removing the confidence gate, the time term or the Phase 1 edge signals makes no
  measurable difference (5 seeds, p >= 0.30; `phase2/PHASE2_REPORT.md`).
- Phase 3: TKG features and Phase 2 embeddings give the learned agent no benefit
  (`phase3/results/README.md`, S2 not met).
- The TIRE timestamps that Phase 2 learns from are simulated (file order), so a time signal cannot
  help there.

This test asks the question all three phases were built for, on data with **real dates**:
does a forecast made from the temporal graph help a defender?

## 2. Main claim (the one sentence the paper stands on)

> Forecasting, from a temporal knowledge graph with real dates, which ATT&CK techniques a known threat
> group will be documented as using next lets a defender choose better mitigations against that group
> than its current profile or a non-learned forecast does, in a simulated enterprise network.

**Scope.** Known groups (in ATT&CK before the cut-off date), the Phase 3 simulator, and rule-based
defenders whose code is fixed. Not claimed: real-network performance, unknown groups, or that the
learned DDQN agent benefits (that is a secondary question, section 6).

## 3. Data with real dates (checked on 2026-12-22, read-only)

Source: the repository's `enterprise-attack.json` (ATT&CK 19.1). Every group -> technique `uses`
relationship has a `created` date: the day MITRE added that link. Revoked and deprecated objects are
removed.

| Fact | Value |
|---|---|
| Live groups / techniques | 174 / 697 |
| Group -> technique links | 4,546, created 2017 to 2026 (`created` never equals `modified`) |
| Development window: train before 2022-01-01, target = links created in 2022 | 2,496 training links; 189 new links to techniques that already existed; 21 groups |
| Test window: train before 2023-01-01, target = links created 2023-01-01 or later | 2,904 training links; **352 new links** to techniques that already existed; **31 groups**; 582 candidate techniques |
| Attributed campaigns with 3 or more techniques | 25 (520 technique links; only 226 of them also appear in the group's profile) |

**What the date means.** `created` is when the link entered ATT&CK (when it became known), not when
the group started using the technique. The claim is about forecasting what defenders' shared
knowledge will add, and is always worded that way.

**Known distortion.** The sub-technique restructuring in March to June 2020 created many links at
once (432 links in those four months). Both cut-off dates are after it, so it affects training data
only, not the targets.

## 4. Rules that prevent leakage

1. **Candidates.** A target link counts only if its group and its technique were both created before
   the cut-off. Links to techniques added later cannot be forecast and are reported separately
   (89 of 441 in the test window).
2. **Features.** A forecaster may use only what existed before the cut-off: graph structure,
   link dates, tactic and platform. It may **not** use the 19.1 text descriptions, which were edited
   after the cut-off.
3. **Windows.** All model selection (architecture, learning rate, epochs, k in section 5,
   decay constant) uses the development window only. The test window is scored **once** per
   final configuration.
4. **Simulator seeds.** Development episodes use seeds `6*10**12 + i`, which nothing has used before. The final
   test uses `7*10**12 + i`, also never used and touched only once. Seeds `2*10**12` to
   `5*10**12` are already used by earlier Phase 3 tests and are not reused.
5. **Simulator settings.** No simulator parameter is changed for this test. The primary setting is
   the existing `scarce` setting of `phase3/analysis_actor_value.py` (3 mitigations, 3 restores,
   mitigation effect 0.85, attacker on-profile 90%). It was chosen on tuning seeds on 2026-12-14,
   before this test was designed. The default ("current") setting is reported as secondary.

## 5. The end-to-end test

**Attacker.** Each episode samples one of the 31 test-window groups. The attacker draws techniques
from that group's **full 19.1 profile** (what it is now known to do), using the existing Phase 3
attacker code without changes.

**Defender.** `belief_greedy` from `phase3/baselines.py`, code unchanged. Only the actor -> technique
knowledge it reads is swapped. That knowledge is one of:

| Knowledge | What the defender is told about each group |
|---|---|
| STALE | its links created before 2023-01-01 |
| BASELINE | STALE + the top-k links from the **best non-learned forecaster** on the development window (chosen from popularity, EdgeBank and group-similarity kNN) |
| FORECAST | STALE + the top-k links from the Phase 2 temporal model, trained on data before 2023-01-01 only |
| ORACLE | the full 19.1 profile (upper bound; reads the future, never a usable defender) |

k is the same for BASELINE and FORECAST, chosen from {5, 10, 20} on the development window.

**Episodes.** 300 paired episodes per knowledge source: same seed, same group, same network.

**Primary metric.** Mean episode return (the Phase 3 reward, higher is better). Breach rate,
compromised-host-steps and mitigation cost are secondary.

## 6. Hypotheses

Confirmatory family (Holm correction over these three, alpha 0.05):

| ID | Hypothesis | Test | Met if |
|---|---|---|---|
| **E1** Forecast quality | Phase 2's temporal model ranks the 352 test-window links higher than the best non-learned forecaster | paired one-sided Wilcoxon on per-link reciprocal rank; 95% CI from a bootstrap that resamples groups | Holm-adjusted p < 0.05 |
| **E3** End to end (**primary**) | FORECAST gives a higher mean return than BASELINE | paired one-sided t-test over 300 episodes (Wilcoxon reported alongside) | Holm-adjusted p < 0.05 |
| **E5** Attribution on campaigns | The Phase 3 belief, given a campaign's techniques, ranks the true group in its top 5 more often than chance | exact one-sided binomial test against 5 / (number of known groups) | Holm-adjusted p < 0.05 |

Secondary (reported, not part of the claim):

- **E2** Time matters: the full temporal model beats the same model without time features on E1's metric.
- **E4** Gap closed: (FORECAST - STALE) / (ORACLE - STALE), with a bootstrap 95% CI.
- E3 repeated in the "current" setting, and with the learned macro-action agent (no retraining).
- E5 on only the campaign techniques that are **not** in the group's profile, and with profiles built
  from links created before the campaign's own `created` date (so that MITRE copying a campaign's
  techniques into the group's profile cannot inflate the score).
- Exploratory: adding the 34 dated AnnoCTR reports from Phase 1 (`time_simulated=False`) as an
  extracted, confidence-weighted layer, and checking whether E1 changes. This is the only place where
  the Phase 1 confidence scores can matter, because ATT&CK links all carry confidence 1.0.

**E5 data.** Campaigns whose group has fewer than 5 profile techniques are excluded, as in the
Phase 3 catalog (`min_profile_techniques = 5`), which leaves 22. Order is unknown in a campaign, so the
belief is computed on the bag of techniques.

## 7. Stop rules and how each outcome is reported

1. **Headroom check (development seeds only, done first).** If ORACLE does not beat STALE on
   development episodes (paired one-sided p < 0.05), knowing the future profile is not worth anything
   in this simulator. Then E3 cannot be informative: it is **reported as "no headroom", not as a
   negative result**, and the test seeds are not used for E3.
2. **E1 not met.** E3 is still run and reported. A FORECAST that is no better at forecasting is not
   expected to help, and the paper says so.
3. **E3 not met.** The paper reports it as a negative end-to-end result. The supported contributions
   then become the dated forecasting benchmark (E1, E2), non-circular attribution (E5) and the Phase 3
   robustness results (R1, R2).
4. **Everything met.** The paper may state the main claim in section 2, within its scope, and no
   wider.

## 8. Deviations

Any change after 2026-12-22 is added here with its date, what changed, why, and whether the test
window or test seeds had already been seen at that point.

| Date | Change | Reason | Test data seen before? |
|---|---|---|---|
| 2026-12-22 | E5 details not fixed in section 6, now fixed in `phase3/analysis_campaigns.py`: (a) belief = `KillChainBelief` with its default parameters and **all** catalog groups as hypotheses (not only the training groups); (b) a campaign has no platforms, so each technique's count of 1 is split evenly over the catalog platforms it runs on; (c) rank ties count against the true group; (d) a campaign attributed to several groups counts as a hit if any of them is in the top k; (e) "excluded" = campaigns whose groups are all outside the 151-group Phase 3 catalog (not only those with fewer than 5 techniques) | specification only, written before the script was run | No (no campaign result had been computed) |
| 2026-12-22 | E1/E2 details not fixed in sections 5-6, now fixed in `phase2/forecast_attack.py` before it was run. (a) **Ranking:** for each group with at least one target, the target technique is ranked among the window's candidates, minus the group's links before the cut-off and its other targets (filtered). Ties take the mid-rank, so a constant score gives the random-level rank. (b) **Baselines:** popularity = number of groups linked to the technique before the cut-off. EdgeBank = 1 if the (group, technique) link was seen before the cut-off, else 0; for new links it is constant by construction. Group-similarity kNN = sum over the k most cosine-similar groups' binary profiles, k from {5, 10, 20, 50, all}. BASELINE = the best of these by development MRR. (c) **Temporal model:** `ConfidenceWeightedTGN` from `tgn_model.py`, unchanged. It is trained on rolling yearly inner cut-offs inside the training period: the encoding graph is the edges before Jan 1 of year y, the targets are the group -> technique links created in year y, for y = 2019 up to the year before the window's cut-off. Loss = softmax over candidates, other known links masked. Node features are node type, tactics and platforms only (no names, section 4 rule 2). Grid on the development window, 3 seeds per configuration: lr {1e-3, 3e-3} x lambda_init {1e-5, 1e-4} per hour; epochs chosen by development MRR. The chosen configuration and epoch count are then frozen, and the test window is run once with 5 seeds. (d) **Primary per-link score for E1/E2:** the reciprocal rank averaged over the 5 seeds. (e) **Tests:** one-sided Wilcoxon signed-rank test (scipy) on per-link reciprocal ranks; 95% CI of the mean difference from 2,000 bootstrap resamples of groups. E2 compares against the same model with `use_temporal=False` (tau = 1). | specification only, written before the script was run | No (neither window had been scored by any forecaster) |
| 2026-12-22 | **Forecaster revised on the development window** (decided by the user after the first development grid; the first grid's results are kept in `forecast_dev_v1.json`). On development, the first grid's best model (MRR 0.135) was below group-kNN k = 20 (0.140) and overfitted after about 8 epochs; it had only about 400 training links. Two changes, and a bounded grid, fixed before any further run. (1) **Baseline-aware scoring:** model score = the TGN decoder score + a learned linear mix of two non-learned inputs, both computed at the task's own cut-off from that cut-off's graph only: log(1+popularity) scaled to [0,1], and the group-kNN k = 20 score divided by its maximum for that group. E1 then asks whether temporal graph learning adds to the simple signals, and is reported in those words. (2) **More training tasks:** half-year inner cut-offs (Jan 1 and Jul 1, from 2019 up to 6 months before the window's cut-off) as an alternative to yearly ones. New grid: {residual + yearly, residual + half-yearly} x lr {1e-3, 3e-4}, lambda_init 1e-5 (the first grid's best), 3 seeds, at most 60 epochs, epochs by development MRR. The final configuration is the best by development MRR over the first grid **and** this one (8 configurations in total; the paper reports this number). E2 uses the chosen configuration with `use_temporal=False`. No further revision is made after this grid. | the first temporal model did not beat the simple baselines on development data | No (only the development window had been scored) |
| 2026-12-22 | E3/E4 details not fixed in section 5, now fixed in `phase3/analysis_forecast.py` before it was run. (a) **Knowledge swap:** the environment, attacker and false alerts use the full 19.1 catalog. Only the `belief_greedy` defender's `ActorBelief` is rebuilt from the knowledge matrix (same epsilon and prior as `EnvConfig`). (b) **Hypotheses:** catalog groups with at least 1 link before 2023-01-01, the same set for all four knowledge sources. (c) **Forecast additions:** top k techniques by score among the window's candidates not already in the group's pre-2023 profile. They are added only for the 112 eligible groups; other groups keep STALE. (d) **k** from {5, 10, 20}: the value with the highest mean return of BASELINE and FORECAST averaged, on development seeds (neutral between the two). (e) **Headroom:** ORACLE vs STALE, paired one-sided t-test on episode return (scipy `ttest_rel`), 300 development episodes (seeds `6*10**12 + i`, attacker = test-window group `i mod 31`), scarce setting. FORECAST vs BASELINE on development seeds is reported as exploratory only. (f) The E3 test on seeds `7*10**12 + i` is run by a separate command after the development results have been reviewed. | specification only, written before the script was run | No (no simulation for step D had been run) |

## 9. Planned files

- **Done 2026-12-22 (step B):** `phase2/dated_attack.py` builds the dated ATT&CK graph and both windows.
  It writes `phase2/runs/dated_attack/manifest.json` and checks every count in section 3 (all 8 match;
  all leakage checks are 0). Tests: `phase2/tests/test_dated_attack.py`.
- **Done 2026-12-22 (step C):** `phase2/forecast_attack.py`; results in `phase2/runs/forecast/`
  (`forecast_test.json`; E1 and E2 are there instead of in `results/forecast.json`) and
  `phase2/FORECAST_RESULTS.md`. **E1 not met** (Wilcoxon p = 0.96, although MRR is 0.081 vs 0.062).
  E2: no practical effect of time.
- **Done 2026-12-22 (step D):** `phase3/analysis_forecast.py`. **Headroom check not passed** (ORACLE −
  STALE +0.12 return/episode, p = 0.41; `results/forecast_defence_dev.json`). Under stop rule 1, E3 is
  reported as "no headroom", and the test seeds `7*10**12 + i` were not used. E4 was not computed.
  See `phase3/results/README.md` 6k.
- `phase3/analysis_campaigns.py`: E5; writes `results/campaigns.json`.
- `verify_results.py` is extended so every number reported for this test is checked against the JSON files.
