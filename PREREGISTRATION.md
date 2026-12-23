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
| 2026-12-22 | **New section 10 (E6), improved real-campaign attribution**, requested by the user after E5. Four changes (C1–C4), every setting fixed before any code; new hypothesis family E6a–E6c, tested only on campaigns from ATT&CK releases after 19.1. E1, E3 and E5 and their family are unchanged. | E5 was met but low (14.3% top-1) and tied with the largest-profile rule at top 5 | **Yes for the 21 campaigns** (E5 results, the 57% off-profile rate and their software overlap had been seen), so they are reported only as "already seen". **No for the fresh test set** (not yet available or downloaded) |
| 2026-12-22 | **E6 implementation details and one bug fix** (`phase3/analysis_campaigns_v2.py`). (a) The KillChainBelief likelihood is affine in p_off, so it is computed at 0 and 1 and interpolated; at 0.25 with E5 settings it equals E5 to 1e-16 (tested). (b) Technique frequencies stay from the plain profiles; C4 only changes the profile matrix. (c) Software background counts catalog groups only. (d) **Bug fix after the first development run:** groups with no known technique at the knowledge date were left as hypotheses, and the model scored them as generic attackers that outranked every real group (49 of 151 groups before 2022). They are now excluded, from the model and from both baselines, and chance = 5 / (groups with a known technique). This has no effect on the seen or fresh sets (every catalog group has 5 or more techniques in 19.1; seen results unchanged). (e) Development pseudo-campaigns need a group with at least one link before 2022. (f) Within a kill-chain step the profile mass is divided by max(n, 1), exactly as in KillChainBelief, so a group whose only match in a step is a C4 half match keeps half the mass (found by the unit test on fractional weights; all 19.1 weights are 1, so dev and seen results were identical before and after). No model setting in 10.2 was changed.
| 2026-12-22 | **E6 fresh set changed to AnnoCTR reports** (decided by the user). Releases 19.2, 20.0 and 20.1 add no usable campaign (one new campaign, C0064, with no group). New fresh set, replacing 10.4's source: (a) **Reports:** AnnoCTR documents in `phase1/research/data/annoctr/AnnoCTR/linking_mitre_only/{train,dev,test}.jsonl` whose expert entity links name **exactly one** ATT&CK group (an `attack.mitre.org/groups/G...` link), which is in the 151-group catalog, and at least 3 techniques in the 19.1 catalog (`techniques/T.../[sub]` links). Software = the report's `software/S...` links that are 19.1 malware or tools. The report date is the `YYYY-MM-DD` in the document name; a report without one is excluded. A group named in a report is taken as its attribution; reports naming several groups are excluded. (b) **Knowledge per report:** only 19.1 group → technique and group → software links created **before the report date** (so MITRE adding links from the same report cannot help). Hypotheses = groups with at least one technique link before that date; a report whose group has none is excluded. Chance for E6a = 5 / (number of hypotheses), averaged over reports (exact Poisson-binomial tail). (c) Tests E6a–E6c, Holm, the 10-report minimum and the one-run rule are unchanged; results go to `results/campaigns_v2_fresh.json`. | MITRE has added too few campaigns since 19.1 | Partly: the count of reports meeting (a) (22, 16 groups, median 8 techniques, 13 with software) was seen; **no score of any model on any report had been computed** |
| 2026-12-22 | **New section 11 (E7)**, requested by the user after E6 ("try to improve"): report-level leave-one-report-out cases from ATT&CK citations, hashed dev/test split, an 18-configuration grid tuned on dev only, and a new Holm family E7a–E7c on the test split. E1–E6 are unchanged. | E6b not met; the user wants a higher score | Counts only (609 group-report pairs with 3 or more techniques that no campaign cites; 412 with software); **no model scored on any of them**. The E6 per-case diagnosis (each hit had a software match; 89% of AnnoCTR techniques off-profile) had been seen |
| 2026-12-23 | **New section 12 (E8), simulator calibration**, requested by the team: attacker off-profile rate set to the observed real rates (0.57, 0.89), fresh seeds `8*10**12 + i`, calibration criteria K1–K2 and defence tests D1–D3. E1–E7 unchanged. | justify the simulator against real data | The calibration targets (57%, 89%, 5/21, 0/19) are from data already seen, used only to set and compare the simulator; **no simulation with seeds `8*10**12` had been run** |
| 2026-12-23 | **E8 rates corrected before the test run.** A code check on tuning seeds (`10**12 + 90_000 + i`, 6 episodes) showed that `p_off_profile` is a per-attempt probability, while the real 57% / 89% are shares of **distinct** techniques. A sweep on the same tuning seeds (120 episodes per value) gave the distinct off-profile share the simulator actually produces: 0.0 → 37%, 0.10 → 53%, 0.20 → 60%, **0.25 (default) → 63%**, 0.5 → 72%, 1.0 → 84.5% (the maximum, because off-profile picks are frequency-weighted ATT&CK techniques that sometimes fall in the profile). So the rates are now matched on the same measure: conditions {0.25 (reference, 63%), **0.15** (≈ 57%, the campaigns; for K1), **1.0** (84.5%, the closest reachable to the AnnoCTR 89%; for K2)}. K1 and K2 compare at 0.15 and 1.0. **D1's primary rate is now 1.0** (the noisiest attacker; 0.15 is less noisy than the default), with 0.15 reported; D2 Holm is over 0.15 and 1.0. Seeds, defenders, evidence types and all other criteria are unchanged. | the planned rates did not measure the same thing as the real rates | No: only tuning seeds had been used; **no episode on seeds `8*10**12`** | | (d): found in the development check, as section 10.3 intends | Yes for the 21 seen campaigns (run once before and once after the fix, identical); no for the fresh set |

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
- **Planned (section 10):** `phase3/analysis_campaigns_v2.py`, the improved campaign attribution model
  (E6). Writes `results/campaigns_v2_dev.json` (development check), `results/campaigns_v2_seen.json`
  (the 21 campaigns already seen) and `results/campaigns_v2_fresh.json` (fresh test, run once).
  **Status 2026-12-22:** dev and seen phases run. Fresh-set check (counts only, nothing scored): the
  releases after 19.1 (19.2 of 2026-08-05, 20.0 of 2026-10-13, 20.1 of 2026-11-05; downloaded to
  `attack_releases/`) add **one** new campaign (C0064), which is not attributed to any group. So there
  are 0 usable fresh campaigns, the size rule (10.4) is not met, and the fresh test has not been run.
  **Fresh test run once on 2026-12-22 on AnnoCTR reports (section 8 entry):** 22 reports met the
  rules, 3 more were excluded because their group had no technique link before the report date,
  so n = 19. Top-5: new model 36.8% (7/19), E5 model 0%, largest profile 15.8%; mean chance 6.6%.
  **E6a met** (Holm p = 3.9e-4), **E6c met** (new beats E5: 7 vs 0 discordant, Holm p = 0.016),
  **E6b not met** (new vs largest profile: 7 vs 3, p = 0.17). So the main claim of 10.5 (E6b and E6c)
  is **not met**: the new model beats chance and the old model on unseen reports, but is not shown
  to beat the simple rule. Almost all of the gain comes from C3 (malware/tools: 26.3% top-5 alone).
- **Done 2026-12-22 (section 11, E7):** `phase3/analysis_campaigns_v3.py`. 572 report-level cases
  (dev 310, test 262; 301 and 249 usable). Code check: with the E6 settings it reproduces the E6 ranks
  on the 21 campaigns exactly. **Dev grid:** none of the 17 new configurations beat E6 (E6 top-5 65.4%,
  best smoothing 65.4% with lower MRR), so the frozen configuration is E6 itself (beta 0, w_sw 1,
  w_prior 1). **Test, run once:** top-5 **61.4%**, top-1 45.0%, top-10 70.3% (n = 249), against 14.9%
  for largest profile and 3.3% chance. **E7a and E7c met** (126 vs 10 discordant, Holm p = 1.6e-26);
  **E7b not met** by construction (tuned = E6, 0 discordant). With software 69.9% top-5 (n = 166),
  without 44.6% (n = 83). Seen sets with the frozen model: unchanged (76.2% on 21 campaigns, 36.8% on
  19 AnnoCTR reports).
- **Done 2026-12-23 (section 12, E8):** `phase3/analysis_calibration.py`, `results/calibration.json`
  (seeds `8*10**12`, used once, 44.6 min). Rates matched on distinct techniques (Deviations table).
  **K1 not met** (simulated top-5 94.0% at the campaigns' 57% vs real 23.8%, interval
  [10.6%, 45.1%]); **K2 met** (2.7% at 84% vs real 0%, interval [0%, 16.8%]). Outcome 2: simulated
  attribution is an upper bound. **D1 met** at the primary rate 1.0 (−0.06, 95% CI [−0.56, 0.43];
  breaches 0.1% vs 0.0%), narrowly not met at 0.15 (CI lower −1.10); **D2 met** at both (Holm
  p ≤ 9.0e-173). See `phase3/results/README.md` 6n.

## 10. Improved attribution on real campaigns (E6), written 2026-12-22 before any code

### 10.1 Why

E5 was met (5 of 21 campaigns in the top 5, p = 5.2e-4), but the score is low: 14.3% top-1 and
23.8% top-5, and the simple "largest profile first" rule ties it at top 5 and beats it at top 10
(57.1% vs 33.3%). The model was built for the simulator, and four things in it do not fit real
campaigns:

1. It assumes a fixed off-profile rate of 0.25; in the 21 campaigns the observed rate is 57%.
2. It gives every group the same prior, although large, active groups appear in more reports.
3. It uses techniques only. ATT&CK also records the malware and tools a campaign used, and some
   are used by only one group.
4. A sub-technique counts as a miss when the group's profile lists only its parent (or the
   other way round).

**What has already been seen.** The 21 campaigns are the E5 test set, and their results are known:
the 57% off-profile rate, the baselines' scores and, from a count made while writing this section,
their software overlap (22 of the 25 attributed campaigns list software; 64 campaign → software
links, 45 of them also in the group's own software list, 31 of them software used by exactly one
group). These numbers motivated the changes. **So the 21 campaigns cannot give evidence for the
new model**; they are reported only as "already seen" (10.5).

### 10.2 The new model, fixed here

All settings are fixed below, from first principles. **No parameter is tuned on any data**, so no
choice can follow from the test results. The E5 conventions stay the same: all 151 catalog groups
as hypotheses, each technique's count split over its platforms, ties counted against the true
group, a hit if any attributed group is in the top k.

| Change | Exact rule |
|---|---|
| C1 Off-profile rate | Instead of p_off = 0.25, the campaign's likelihood is averaged over p_off in {0.05, 0.15, ..., 0.95} with equal weight (a uniform prior). The rate is never set from the 57%. |
| C2 Group-activity prior | Prior of group a proportional to the number of techniques in its profile (power 1, not tuned). This replaces the uniform prior over groups; the 'unknown' hypothesis is dropped, as in E5. |
| C3 Malware and tools | A second evidence term over the campaign's software (ATT&CK `malware` and `tool` objects it `uses`). Under group a, each software s has probability (1 − q) · [s in a's software] / (size of a's software list) + q · background(s), where background = (number of groups using s + 1), normalised over all software. q is averaged over the same grid as C1, separately. If a group has no software, q = 1 for it. The software term multiplies the technique term (independence assumed). |
| C4 Sub-technique matching | If a campaign technique is not in the group's profile but its parent or one of its sub-techniques is, it counts as half in the profile (weight 0.5 instead of 1 in the profile matrix). Siblings do not count. |

The new model is **C1 + C2 + C3 + C4 together**. That is the only model tested confirmatorily.

### 10.3 Development check (no selection)

**Pseudo-campaigns from 2022:** for each catalog group with 3 or more group → technique links
created in 2022 (development window, section 3), the pseudo-campaign = those techniques plus the
software links created for the group in 2022. Profiles, software lists and the activity prior use
only links created before 2022-01-01. Every pseudo-campaign technique is new to the group by
construction, so this is a harder setting than real campaigns. It is run for the old model, the new
model and the baselines, and it is used **only to find bugs**. No setting in 10.2 may change because
of it. If a bug fix is needed, it is logged in section 8.

### 10.4 Fresh test set

- **Source:** campaigns in the first ATT&CK Enterprise release after 19.1 that are not in 19.1
  (new campaign IDs), attributed to a group in the 151-group catalog, with 3 or more techniques in
  the 19.1 catalog.
- **Knowledge is frozen at 19.1:** profiles, software lists and the activity prior all come from
  19.1. So the test is forward in time, and MITRE copying a new campaign's techniques into the
  group's profile cannot help the model. The new release is used only for the campaigns and their
  `attributed-to` links.
- **Size rule:** if there are fewer than 10 such campaigns, E6 is not run on that release. The
  campaigns are kept, and the next release is added until there are 10 or more. The test is then
  run once on the pooled set.
- **Run once:** the script refuses to rerun the fresh test once `results/campaigns_v2_fresh.json`
  exists, and refuses an ATT&CK file whose version is 19.1 or older.

### 10.5 Hypotheses (new family, Holm correction over E6a–E6c, alpha 0.05)

| ID | Hypothesis | Test | Met if |
|---|---|---|---|
| **E6a** | The new model ranks the true group in its top 5 more often than chance | exact one-sided binomial test against 5 / 151 | Holm-adjusted p < 0.05 |
| **E6b** | The new model beats "largest profile first" at top 5 | exact one-sided sign test (McNemar) on the campaigns where exactly one of the two is a top-5 hit | Holm-adjusted p < 0.05 |
| **E6c** | The new model beats the E5 model at top 5 | same test as E6b | Holm-adjusted p < 0.05 |

**Main claim of section 10:** "the improved model is better than the simple baseline and the old
model on campaigns it has never seen" needs **E6b and E6c** both met. With about 10–20 campaigns
these tests have low power, and a null result is reported as "not shown", not as "no effect".

**Secondary (reported, not part of the claim):** top-1, top-10 and MRR; each change alone added to
the E5 model (C1, C2, C3, C4), to show where any gain comes from; the Jaccard baseline; the
off-profile rate in the fresh campaigns; and all of this on the 21 seen campaigns, labelled
"already seen, not evidence".

### 10.6 What each outcome means

1. **E6b and E6c met:** the paper may say the real-world fixes improve attribution on new
   campaigns, within this scope.
2. **Only E6a met:** the model works better than chance on new campaigns, but is not shown to beat
   the simple rule. The paper says so.
3. **Better on the 21 seen campaigns but not on fresh ones:** reported as overfitting to what we
   had seen. The seen-set gain is not claimed.
4. **Fewer than 10 fresh campaigns available by the write-up deadline:** only the development
   check and the seen-set numbers are reported, clearly labelled, with no claim.

## 11. Tuned attribution on report-level cases (E7), written 2026-12-22 before any code

### 11.1 Why

E6 (section 9 status) beat chance and the E5 model on 19 unseen AnnoCTR reports (36.8% top-5) but
not the largest-profile rule (p = 0.17). The user asked for a further improvement. All 40 real cases
used so far (21 campaigns, 19 AnnoCTR reports) are now seen, and each of the 7 E6 hits had a
software match, so a new, larger test set and tuning on separate data are both needed.

### 11.2 Report-level cases from ATT&CK citations

Every ATT&CK 19.1 group → technique and group → software `uses` link cites one or more reports
(`external_references` with a `source_name`, other than `mitre-attack`). One **case** = one
(catalog group g, report R) pair:

- techniques = g's technique links (19.1 catalog techniques) that cite R; at least 3 are required;
  software = g's malware/tool links that cite R;
- excluded: reports also cited by any campaign `uses` link (overlap with the E5 campaigns), and
  reports cited for more than one group (attribution unclear);
- **knowledge for the case (leave one report out):** all 19.1 links of the other groups, and those
  of g's links that cite **at least one report other than R**. A technique or software known only
  from R is removed from g's knowledge. Technique frequencies and software background counts are
  recomputed from this knowledge. Hypotheses = catalog groups with at least one known technique;
  a case whose g has none left is excluded;
- this setting is **not dated**: other reports may be later than R. It answers "given everything
  else known, which group wrote up this report's activity?", and the paper says so. It is easier
  than the dated AnnoCTR setting, so the two results are reported side by side, not merged.

**Split, fixed by hash:** a case is in **dev** if the first hex digit of sha256(R's `source_name`)
is 0–7, else **test**. Dev is used for all tuning. Test is scored once, by a separate command,
after the configuration is frozen.

### 11.3 What is tuned (bounded grid, on dev only)

The E6 model (C1–C4) plus two additions:

- **S, neighbour smoothing:** each group's technique and software lists are extended with those of
  its k = 20 most similar groups (cosine similarity of the knowledge's binary technique profiles),
  with weight beta × (mean neighbour use) in [0, beta], for entries the group does not already have.
  beta in {0, 0.1, 0.3}. For software, P(s | a) uses the weighted list instead of the plain one.
- **W, evidence weights:** total score = technique term + w_sw × software term + w_prior × C2 prior,
  with w_sw in {1, 2, 3} and w_prior in {0, 1}.

That is 3 × 3 × 2 = 18 configurations, including E6 itself (beta 0, w_sw 1, w_prior 1).
**Selection:** highest dev top-5; ties broken by dev MRR, then by the simpler configuration (lower
beta, then lower w_sw). The chosen configuration is frozen to `results/campaigns_v3_frozen.json`
before the test command can run.

### 11.4 Hypotheses (new family, Holm over E7a–E7c, alpha 0.05, test split only)

| ID | Hypothesis | Test | Met if |
|---|---|---|---|
| **E7a** | The tuned model beats "largest profile first" at top 5 | exact one-sided McNemar on discordant cases | Holm p < 0.05 |
| **E7b** | The tuned model beats the E6 model at top 5 | same | Holm p < 0.05 |
| **E7c** | The E6 model (untuned) beats "largest profile first" at top 5 | same | Holm p < 0.05 |

E7c is a larger replication of the E6b question that failed on 19 reports. Secondary: top-1,
top-10, MRR, chance level (Poisson-binomial), results by whether the case has software, and the
frozen model on the 21 campaigns and the 19 AnnoCTR reports, labelled "already seen".

**What would justify "about 60–70%":** only the test-split top-5 of the tuned model, in this
leave-one-report-out setting. The dated AnnoCTR number (36.8%) stays the headline for unseen
real reports with past-only knowledge.

## 12. Calibrating the simulator to real attacker behaviour (E8), written 2026-12-23 before any code

### 12.1 Why

Simulated attribution (6g, 93.3% top-1) is far above the real-data results (6j: 23.8% top-5 on 21
campaigns; 6l: 0% top-5 for the same model on 19 dated AnnoCTR reports). The team asked whether the
simulator can be justified. The main known difference is one parameter: the simulated attacker
picks a technique outside its ATT&CK profile with probability `p_off_profile` = 0.25, while the
observed share of off-profile techniques is **57%** in the 21 campaigns (section 3; 6j) and **89%**
in the 19 dated AnnoCTR reports (6l). Both rates come from data already seen; they are used only to
set the simulator, never as test evidence.

### 12.2 Design

- **Conditions:** `p_off_profile` in {0.25 (reference), **0.57 (primary)**, 0.89}; every other
  setting is the main ('current') environment, unchanged. No defender is retrained, and the
  defenders' beliefs keep their own assumptions (KillChainBelief p_off 0.25, `belief_epsilon` 0.25):
  the deployed models do not know the real rate.
- **Seeds:** fresh `8*10**12 + i`, never used; 300 episodes per actor set, the same seeds and
  attackers in every condition (paired). (`7*10**12` stays reserved for E3, which stop rule 1 ended.)
- **Part A, attribution (training actors, greedy playbook, as in 6g):** at the end of each episode,
  the true group's rank among the 121 training groups under KillChainBelief, from two kinds of
  evidence: **(primary) campaign-like:** the set of distinct alerted techniques, each count split
  over its platforms (`analysis_campaigns.platform_counts`), as E5 scored real campaigns; and
  **(secondary) full alerts:** alert counts by host platform, as in 6g. Reported: top-1 / top-5 /
  top-10 / MRR, and the realised off-profile share of the attacker's chosen techniques.
- **Part B, defence (training and held-out actors):** the defenders of 6i: greedy_coverage,
  belief_greedy, harden_4u1s, the learned schedule with and without TKG (5 seeds each, `main_kg`,
  `main_nokg`) and the flat DDQN (5 seeds, `full`).

### 12.3 Pre-specified criteria

**Calibration (descriptive, decided by interval, not a significance test).** The calibrated
simulator "reproduces real attribution" if both hold:
- **K1:** campaign-like top-5 at p_off 0.57 lies inside the Wilson 95% interval of the real E5
  top-5, 5/21 = [10.6%, 45.1%];
- **K2:** campaign-like top-5 at p_off 0.89 lies inside the Wilson 95% interval of the same model
  on the dated AnnoCTR reports, 0/19 = [0%, 16.8%].
The real cases rank among 151 groups and the simulated ones among 121; this difference is stated,
not corrected.

**Defence under realistic attackers (held-out actors, primary p_off 0.57; 0.89 reported).**
- **D1** (non-inferiority, as R1/M1): learned schedule (kg) vs greedy_coverage: 95% CI lower bound of
  the paired return difference > −1.0 return/episode AND breach rate ≤ greedy_coverage's + 0.01.
- **D2:** learned schedule (kg) beats the flat DDQN (paired one-sided t-test, p < 0.05).
- **D3** (reported): breach rate of every defender at each rate, and the paired change from 0.25.
Holm over D2 at 0.57 and 0.89 (2 tests). D1 is decided by its interval and is not in a Holm family.

### 12.4 What each outcome means

1. **K1 and K2 met:** with the real off-profile rate, the simulator reproduces real attribution
   accuracy, so 93.3% is explained as the clean-attacker case, and the simulator is justified as
   calibratable. Simulated attribution numbers are then reported at the calibrated rate too.
2. **K1 or K2 not met:** the off-profile rate alone does not explain the gap; the remaining
   differences (ordered alerts, platforms, 121 vs 151 groups, generic off-profile choices) are
   listed, and simulated attribution is reported only as an upper bound.
3. **D1 met at 0.57:** the defence results hold against realistically noisy attackers.
   **D1 not met:** the defence claims are restricted to the scripted attacker, and the paper says so.
