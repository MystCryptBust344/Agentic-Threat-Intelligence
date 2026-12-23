"""
Phase 3 tests. Most use a small synthetic catalog (no data files needed);
the last group checks the real catalog and is skipped when the Phase 1/2
outputs or torch_geometric are not available.
"""

import copy
import os

import numpy as np
import pytest
import torch

import config as C
from attacker import ScriptedAttacker, build_technique_masks
from baselines import BASELINES, make_baseline
from belief import ActorBelief
from ddqn import DDQNAgent, Replay, masked_argmax
from env import CyberDefenseEnv
from kg_adapter import CatalogError, ThreatCatalog, split_actors
from train import run_episode, run_seed

TACTICS = ["reconnaissance", "resource-development", "initial-access", "execution", "persistence",
           "privilege-escalation", "defense-impairment", "stealth", "credential-access", "discovery",
           "lateral-movement", "collection", "command-and-control", "exfiltration", "impact"]
USED_TACTICS = [t for t in TACTICS if t not in ("reconnaissance", "resource-development", "command-and-control")]


def tiny_catalog(emb_dim: int = 8, n_actors: int = 10, n_held: int = 2) -> ThreatCatalog:
    """3 techniques per used tactic (all platforms) + 4 techniques no actor uses,
    6 mitigations, n_actors actors."""
    rng = np.random.default_rng(123)
    tech_tactics, tech_names = [], []
    for tac in USED_TACTICS:
        for k in range(3):
            tech_tactics.append([tac])
            tech_names.append(f"{tac}-{k}")
    T_base = len(tech_tactics)
    for k in range(4):                                   # in no profile: evidence for "unknown actor"
        tech_tactics.append(["collection"])
        tech_names.append(f"unused-{k}")
    T = len(tech_tactics)
    M = 6
    mitigates = np.zeros((M, T), dtype=bool)
    mitigates[0, [i for i, tt in enumerate(tech_tactics) if tt == ["initial-access"]]] = True  # blocks all entry
    for m in range(1, M):
        mitigates[m, rng.choice(T, size=6, replace=False)] = True
    profiles = np.zeros((n_actors, T), dtype=np.float32)
    for a in range(n_actors):
        for j, tac in enumerate(USED_TACTICS):
            profiles[a, 3 * j + (a + j) % 3] = 1.0
        profiles[a, (a * 7) % T_base] = 0.8
    held = list(range(n_actors - n_held, n_actors))
    return ThreatCatalog(
        tactics=list(TACTICS), tech_ids=[f"Attack-Pattern::t{i}" for i in range(T)], tech_names=tech_names,
        tech_tactics=tech_tactics, tech_platforms=[list(C.PLATFORMS) for _ in range(T)],
        mit_ids=[f"Course-of-Action::m{m}" for m in range(M)], mit_names=[f"mit{m}" for m in range(M)],
        mitigates=mitigates, actor_ids=[f"Threat-Actor::a{a}" for a in range(n_actors)],
        actor_names=[f"actor{a}" for a in range(n_actors)], profiles=profiles,
        train_actors=list(range(n_actors - n_held)), heldout_actors=held,
        tech_emb=rng.normal(size=(T, emb_dim)).astype(np.float32) if emb_dim else None,
        actor_emb=rng.normal(size=(n_actors, emb_dim)).astype(np.float32) if emb_dim else None,
        meta={"snapshot_sha256": "synthetic"})


@pytest.fixture
def cat():
    c = tiny_catalog()
    c.validate()
    return c


def random_valid_episode(env, seed, actor=None):
    rng = np.random.default_rng(seed)
    obs, _ = env.reset(seed=seed, options=None if actor is None else {"actor": actor})
    out = []
    while True:
        mask = env.action_mask()
        a = int(rng.choice(np.nonzero(mask)[0]))
        obs, r, term, trunc, info = env.step(a)
        out.append((a, obs.copy(), r, term, trunc, info))
        if term or trunc:
            return out


# ── catalog ──────────────────────────────────────────────────────────────────
def test_catalog_rejects_missing_stage_tactic(cat):
    bad = copy.deepcopy(cat)
    bad.tactics = [t for t in bad.tactics if t != "stealth"]
    with pytest.raises(CatalogError, match="stealth"):
        bad.validate()


def test_actor_split_is_disjoint_complete_and_order_independent():
    ids = [f"a{i}" for i in range(50)]
    tr, he = split_actors(ids, 0.2, seed=0)
    assert not set(tr) & set(he) and sorted(tr + he) == list(range(50)) and len(he) == 10
    rev = list(reversed(ids))
    tr2, he2 = split_actors(rev, 0.2, seed=0)
    assert sorted(rev[i] for i in he2) == sorted(ids[i] for i in he)


# ── action space and masks ───────────────────────────────────────────────────
def test_action_count_formula_and_real_size_under_limit(cat):
    env = CyberDefenseEnv(cat)
    assert env.n_actions == 1 + env.S * cat.M + 3 * env.H
    cfg = C.EnvConfig()
    assert 1 + cfg.num_subnets * 42 + 3 * cfg.num_hosts < 3000      # real catalog: 42 mitigations


def test_describe_action_roundtrip(cat):
    env = CyberDefenseEnv(cat)
    env.reset(seed=0)
    kinds = {env.action_kind(a) for a in range(env.n_actions)}
    assert kinds == {"noop", "mitigate", "isolate", "restore", "monitor"}
    with pytest.raises(ValueError):
        env.describe_action(env.n_actions)


def test_mask_rules(cat):
    env = CyberDefenseEnv(cat)
    env.reset(seed=1)
    m = env.action_mask()
    assert m[0]
    assert not m[env._iso0:env._res0].any(), "no evidence yet: nothing may be isolated"
    assert not m[env._res0:env._mon0].any(), "no evidence yet: nothing may be restored"
    assert m[env._mit0:env._iso0].all() and m[env._mon0:].all()
    # evidence on a critical host: may be restored, never isolated
    crit = int(np.nonzero(env.net.critical)[0][0])
    env.evidence[crit] = True
    m = env.action_mask()
    assert m[env._res0 + crit] and not m[env._iso0 + crit]
    # deployed mitigation is masked; exhausted budget masks every mitigation
    env.step(env._mit0)
    assert not env.action_mask()[env._mit0]
    env.mit_used = env.cfg.mitigation_budget
    assert not env.action_mask()[env._mit0:env._iso0].any()


def test_isolation_cap(cat):
    env = CyberDefenseEnv(cat)
    env.reset(seed=2)
    env.evidence[:] = True
    n = 0
    while env.action_mask()[env._iso0:env._res0].any():
        h = int(np.nonzero(env.action_mask()[env._iso0:env._res0])[0][0])
        env.net.isolated[h] = True
        n += 1
    assert n == env.max_isolated


def test_restore_takes_host_offline(cat):
    env = CyberDefenseEnv(cat, C.EnvConfig(restore_steps=3))
    env.reset(seed=8)
    h = 0
    env.net.stage[h] = C.STAGE_ESCALATE
    env.evidence[h] = True
    _, _, _, _, info = env.step(env._res0 + h)
    assert env.net.stage[h] == 0 and env.net.offline[h] == 3 and env.net.unreachable()[h]
    crit = np.asarray(env.cfg.subnet_criticality)[env.net.subnet]
    assert info["disruption"] >= crit[h] / crit.sum() - 1e-12      # importance-weighted out-of-service
    m = env.action_mask()
    assert not m[env._res0 + h] and not m[env._iso0 + h]      # nothing to do on a host being re-imaged
    for _ in range(3):
        env.step(0)
    assert env.net.offline[h] == 0 and not env.net.unreachable()[h]


def test_restore_budget_limits_restores(cat):
    env = CyberDefenseEnv(cat, C.EnvConfig(restore_budget=2, restore_steps=0))
    env.reset(seed=9)
    for h in (0, 1):
        env.evidence[h] = True
        env.step(env._res0 + h)
    env.evidence[2] = True
    assert env.res_used == 2 and not env.action_mask()[env._res0:env._mon0].any()
    env.reset(seed=9)
    assert env.res_used == 0
    default = CyberDefenseEnv(cat)
    default.reset(seed=9)
    default.evidence[0] = True
    assert default.cfg.restore_budget is None and default.action_mask()[default._res0]


def test_invalid_action_raises(cat):
    env = CyberDefenseEnv(cat)
    env.reset(seed=0)
    with pytest.raises(ValueError):
        env.step(env._iso0)            # isolate without evidence


# ── reward, termination, determinism ─────────────────────────────────────────
def test_reward_bounds_and_breach_penalty(cat):
    cfg = C.EnvConfig(p_success=1.0, p_off_profile=0.0)       # fast attacker -> breaches happen
    env = CyberDefenseEnv(cat, cfg)
    saw_breach = False
    for seed in range(20):
        for a, obs, r, term, trunc, info in random_valid_episode(env, seed):
            if term:
                saw_breach = True
                assert info["breach"] and r == -(cfg.horizon - (info["t"] - 1))
            else:
                assert -1.0 - 1e-9 <= r <= 0.0
    assert saw_breach


def test_same_seed_same_episode(cat):
    e1, e2 = CyberDefenseEnv(cat), CyberDefenseEnv(cat)
    a = random_valid_episode(e1, 7)
    b = random_valid_episode(e2, 7)
    assert len(a) == len(b)
    for x, y in zip(a, b):
        assert x[0] == y[0] and x[2] == y[2] and np.array_equal(x[1], y[1])


# ── leakage ──────────────────────────────────────────────────────────────────
def test_observation_does_not_depend_on_true_actor(cat):
    env = CyberDefenseEnv(cat, C.EnvConfig(features="full"))
    env.reset(seed=3, options={"actor": 0})
    for _ in range(10):
        env.step(0)
    o1 = env._observe()
    env.actor = 5
    env.attacker.actor = 5
    assert np.array_equal(o1, env._observe())


def test_oracle_mode_does_leak_so_the_leak_test_can_detect_it(cat):
    env = CyberDefenseEnv(cat, C.EnvConfig(features="oracle_actor"))
    env.reset(seed=3, options={"actor": 0})
    o1 = env._observe()
    env.actor = 5
    assert not np.array_equal(o1, env._observe())


def test_heldout_actor_is_not_a_belief_hypothesis(cat):
    env = CyberDefenseEnv(cat, actor_pool=cat.heldout_actors, known_actors=cat.train_actors)
    _, info = env.reset(seed=0)
    assert info["actor_heldout"] and info["actor"] not in env.belief.known
    assert env.belief.num_hypotheses == len(cat.train_actors) + 1


def test_feature_modes_zero_the_right_blocks(cat):
    obs = {}
    for f in C.FEATURE_MODES:
        env = CyberDefenseEnv(cat, C.EnvConfig(features=f))
        env.reset(seed=4, options={"actor": 1})
        for _ in range(8):
            env.step(0)
        obs[f] = env._observe()
    d = cat.emb_dim
    assert not obs["no_kg"][-(2 * d + 2 + cat.M):].any()
    assert not obs["no_embeddings"][-2 * d:].any() and obs["no_embeddings"][-(2 * d + 2 + cat.M):-2 * d].any()
    assert obs["full"][-2 * d:].any()


# ── belief ───────────────────────────────────────────────────────────────────
def test_belief_identifies_actor_from_its_own_techniques(cat):
    b = ActorBelief(cat, cat.train_actors, epsilon=0.25, prior_unknown=0.2)
    a = 3
    techs = list(np.nonzero(cat.profiles[a])[0])
    b.update(techs * 2)
    assert int(np.argmax(b.posterior)) == cat.train_actors.index(a)
    assert abs(b.posterior.sum() - 1) < 1e-9 and 0 <= b.entropy() <= 1
    assert b.mitigation_relevance().shape == (cat.M,)


def test_belief_moves_to_unknown_for_off_profile_evidence(cat):
    b = ActorBelief(cat, cat.train_actors, epsilon=0.25, prior_unknown=0.2)
    p0 = b.p_unknown()
    unused = np.nonzero(cat.profiles[cat.train_actors].sum(0) == 0)[0]
    assert len(unused) > 0
    b.update(list(unused[:5]))
    assert b.p_unknown() > p0


# ── attacker ─────────────────────────────────────────────────────────────────
def test_full_mitigation_blocks_initial_access(cat):
    cfg = C.EnvConfig(p_success=1.0, mitigation_efficacy=1.0, p_off_profile=0.5)
    env = CyberDefenseEnv(cat, cfg)
    env.reset(seed=5)
    env.net.mitigated[0, 0] = True                 # mitigation 0 covers every initial-access technique
    for _ in range(40):
        env.step(0)
    assert (env.net.stage == 0).all()


def test_attacker_follows_kill_chain_and_platform(cat):
    cfg = C.EnvConfig(p_success=1.0)
    env = CyberDefenseEnv(cat, cfg)
    env.reset(seed=6)
    seen = []
    for _ in range(30):
        _, _, term, trunc, info = env.step(0)
        assert len(info["events"]) <= cfg.attacker_actions_per_step
        for ev in info["events"]:
            if ev["technique"] >= 0:
                tac = cat.tech_tactics[ev["technique"]][0]
                seen.append((ev["group"], tac))
                plat = env.net.platform_name(ev["target_host"])
                assert plat in cat.tech_platforms[ev["technique"]]
        if term or trunc:
            break
    assert seen[0] == ("entry", "initial-access")
    assert ("stage1", "execution") in seen


def test_adaptive_attacker_avoids_mitigated_techniques(cat):
    masks = build_technique_masks(cat)
    world = np.ones(cat.T)
    plat = C.PLATFORMS[0]
    usable = np.nonzero(masks[("entry", plat)])[0]
    assert len(usable) >= 2
    keep = usable[0]
    avoid = np.ones(cat.T)
    avoid[keep] = 0.0                                  # every usable technique but one is "mitigated"
    full = ScriptedAttacker(cat, 0, C.EnvConfig(attacker_evade=1.0, p_off_profile=0.5), masks, world)
    rng = np.random.default_rng(0)
    picks = {full.pick_technique("entry", plat, rng, avoid) for _ in range(200)}
    assert picks == {int(keep)}
    # all usable techniques mitigated: falls back to the normal choice instead of giving up
    rng = np.random.default_rng(0)
    assert full.pick_technique("entry", plat, rng, np.ones(cat.T)) in set(usable.tolist())
    # attacker_evade = 0 (the default) is exactly the scripted attacker: same draws with or without avoid
    plain = ScriptedAttacker(cat, 0, C.EnvConfig(), masks, world)
    r1, r2 = np.random.default_rng(3), np.random.default_rng(3)
    assert [plain.pick_technique("entry", plat, r1) for _ in range(50)] == \
           [plain.pick_technique("entry", plat, r2, avoid) for _ in range(50)]


def test_campaign_attribution_helpers(cat):
    """analysis_campaigns.py (6j): platform split, conservative ranks, exact binomial tail."""
    from analysis_campaigns import binom_sf, conservative_rank, platform_counts
    c2 = copy.deepcopy(cat)
    c2.tech_platforms[0] = ["Linux"]
    c2.tech_platforms[1] = ["Plan9"]                  # no catalog platform: spread over all of them
    tp = platform_counts(c2, [0, 1, 1])
    assert tp.shape == (len(C.PLATFORMS), c2.T)
    assert tp[C.PLATFORMS.index("Linux"), 0] == 1.0 and tp[:, 0].sum() == 1.0
    assert np.allclose(tp[:, 1], 2.0 / len(C.PLATFORMS))
    s = np.array([0.5, 0.9, 0.5, 0.1])
    assert conservative_rank(s, [1]) == 1
    assert conservative_rank(s, [0]) == 3              # tie with group 2 counts against it
    assert conservative_rank(s, [3, 1]) == 1           # several true groups: best rank
    assert binom_sf(0, 10, 0.3) == pytest.approx(1.0)
    assert binom_sf(10, 10, 0.5) == pytest.approx(0.5 ** 10)
    assert binom_sf(2, 3, 0.5) == pytest.approx(0.5)


def test_campaign_attribution_v2(cat):
    """analysis_campaigns_v2.py (E6): reproduces E5 at p_off 0.25, C4 half matches, software term, tests."""
    from attribution import KillChainBelief
    import analysis_campaigns_v2 as V
    masks = build_technique_masks(cat)
    T = cat.T
    rel = V.half_matches(["T1", "T1.001", "T1.002", "T2"] + [""] * (T - 4))
    assert sorted(rel[0]) == [1, 2] and rel[1] == [0] and rel[3] == []          # siblings 1, 2 not linked
    prof = np.zeros((2, T), dtype=np.float32)
    prof[0, 0] = 1.0
    prof[1, 1] = 1.0
    p4 = V.c4_profiles(prof, rel)
    assert p4[0, 1] == p4[0, 2] == V.HALF and p4[1, 0] == V.HALF and p4[1, 2] == 0.0 and p4[0, 0] == 1.0
    kn = V.Knowledge(cat, masks, cat.profiles, {0: {"s1"}}, ["s1", "s2"], rel, "test")
    lik0, lik1 = kn.parts[False]
    kcb = KillChainBelief(cat, list(range(cat.A)), masks)
    assert np.allclose(0.75 * lik0 + 0.25 * lik1, kcb.lik[:, :-1], atol=1e-12)
    sw = kn.sw_loglik(["s1"], 0.5)
    assert sw[0] > sw[1]                                   # the only group listing s1 gains
    e5 = V.score(kn, [0, 1, 2], [], V.VARIANTS["e5"])
    assert np.allclose(e5, kcb.log_posterior(V.platform_counts(cat, [0, 1, 2]))[:-1] - kcb.log_prior[0])
    r = V.mcnemar_one_sided(np.array([1, 1, 1, 0], bool), np.array([0, 0, 1, 1], bool))
    assert (r["a_only"], r["b_only"]) == (2, 1) and r["p"] == pytest.approx(0.5)
    from analysis_campaigns import binom_sf
    assert V.poisson_binom_sf(3, [0.2] * 7) == pytest.approx(binom_sf(3, 7, 0.2))
    assert V.poisson_binom_sf(1, [0.5, 0.25]) == pytest.approx(1 - 0.5 * 0.75)
    h = V.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert h["a"] == pytest.approx(0.03) and h["c"] == pytest.approx(0.06) and h["b"] == pytest.approx(0.06)


def test_campaign_attribution_v3(cat):
    """analysis_campaigns_v3.py (E7): equals E6 at E6 settings, leave-one-report-out, split, smoothing."""
    import analysis_campaigns_v2 as V2
    import analysis_campaigns_v3 as V3
    masks = build_technique_masks(cat)
    rel = V2.half_matches([""] * cat.T)
    software = ["s0", "s1", "s2"]
    gsw = {0: {"s0"}, 1: {"s1", "s2"}}
    bsw = np.zeros((cat.A, 3))
    for a, ss in gsw.items():
        for s in ss:
            bsw[a, software.index(s)] = 1.0
    prof = (cat.profiles > 0).astype(np.float64)
    kn2 = V2.Knowledge(cat, masks, prof, gsw, software, rel, "test")
    kn3 = V3.KnowledgeV3(cat, masks, rel, prof, bsw)
    techs = [int(t) for t in np.nonzero(prof[0])[0][:3]]
    s2 = V2.score(kn2, techs, ["s0", "s2"], V2.VARIANTS["new"])
    s3 = V3.combine(kn3.terms(techs, [0, 2], 0.0), kn3.size, V3.E6_CONFIG)
    assert np.allclose(s2, s3)
    # leave one report out: a link cited only by report R disappears, one also cited elsewhere stays
    t_only, t_both = techs[0], techs[1]
    cd = {"gt": {(0, t_only): {"R"}, (0, t_both): {"R", "Q"}}, "gs": {(0, 0): {"R"}}}
    kn = V3.case_knowledge(cat, masks, rel, cd, bsw, {"id": "R", "group": 0})
    assert kn.prof[0, t_only] == 0 and kn.prof[0, t_both] == 1 and kn.sw_bin[0, 0] == 0
    assert kn.prof[1].sum() == prof[1].sum()                         # other groups untouched
    # split is a fixed function of the report name and gives both halves
    names = [f"report {i}" for i in range(64)]
    assert [V3.split_of(n) for n in names] == [V3.split_of(n) for n in names]
    assert {V3.split_of(n) for n in names} == {"dev", "test"}
    # neighbour mean: each group's single nearest neighbour
    b = np.array([[1, 1, 0], [1, 1, 0], [0, 0, 1]], dtype=float)
    nm = V3.neighbour_mean(b > 0, b, k=1)
    assert np.allclose(nm[0], b[1]) and np.allclose(nm[1], b[0])
    assert len(V3.CONFIGS) == 18 and V3.E6_CONFIG in V3.CONFIGS


def test_calibration_helpers(cat):
    """analysis_calibration.py (E8): Wilson intervals, the recorded attacker choices, restored attacker."""
    import analysis_calibration as K
    lo, hi = K.wilson(5, 21)
    assert lo == pytest.approx(0.1063, abs=1e-3) and hi == pytest.approx(0.4509, abs=1e-3)
    assert K.wilson(0, 19)[0] == 0.0 and K.wilson(0, 19)[1] == pytest.approx(0.1682, abs=1e-3)
    env = CyberDefenseEnv(cat, C.EnvConfig(), actor_pool=cat.train_actors, known_actors=cat.train_actors)
    seen, tp, chosen = K.play_greedy_recording(env, {"seed": 123, "actor": cat.train_actors[0]})
    assert all(0 <= t < cat.T for t in chosen) and len(chosen) > 0
    assert seen.sum() == tp.sum()                                     # same alerts, two layouts
    assert env.attacker.step.__name__ != "rec"                         # wrapper removed after the episode


def test_captain11_restricted_rank_and_metrics():
    """analysis_captain11.py (6o): rank among allowed groups only; macro metrics on a tiny example."""
    import analysis_captain11 as K
    scores = np.array([5.0, 9.0, 4.0, 7.0])
    allowed = np.array([True, False, True, True])              # group 1 (best overall) is not a candidate
    assert K.restricted_rank(scores, allowed, 0) == (2, 3)
    assert K.restricted_rank(scores, allowed, 3) == (1, 3)
    rows = [{"true": 0, "pred": 0, "rank": 1}, {"true": 0, "pred": 3, "rank": 2}, {"true": 3, "pred": 3, "rank": 1}]
    m = K.metrics(rows, [0, 3])
    assert m["top1_accuracy"] == pytest.approx(2 / 3) and m["top2_accuracy"] == 1.0
    assert m["macro_precision"] == pytest.approx((1.0 + 0.5) / 2)
    assert m["macro_recall"] == pytest.approx((0.5 + 1.0) / 2)


# ── DDQN ─────────────────────────────────────────────────────────────────────
def test_masked_argmax_ignores_invalid_actions():
    q = torch.tensor([[1.0, 100.0, 2.0], [5.0, 4.0, 300.0]])
    mask = torch.tensor([[True, False, True], [True, True, False]])
    assert masked_argmax(q, mask).tolist() == [2, 0]


def test_td_target_uses_only_valid_next_actions():
    agent = DDQNAgent(4, 3, C.TrainConfig(hidden=(8,)), seed=0)
    with torch.no_grad():
        for p in agent.q.parameters():
            p.zero_()
        agent.q.net[-1].bias.copy_(torch.tensor([0.0, 50.0, 1.0]))   # action 1 looks best but is invalid
    agent.sync_target()
    b = {"obs": torch.zeros(1, 4), "act": torch.zeros(1, dtype=torch.long), "rew": torch.tensor([-1.0]),
         "nobs": torch.zeros(1, 4), "term": torch.tensor([0.0]), "nmask": torch.tensor([[True, False, True]])}
    y = agent.td_target(b)
    assert torch.allclose(y, torch.tensor([-1.0 + agent.cfg.gamma * 1.0]))


def test_greedy_and_explore_only_pick_valid():
    agent = DDQNAgent(5, 20, C.TrainConfig(hidden=(16,)), seed=0)
    rng = np.random.default_rng(0)
    for i in range(200):
        mask = rng.random(20) < 0.2
        mask[0] = True
        obs = rng.normal(size=5).astype(np.float32)
        assert mask[agent.act(obs, mask, eps=0.5, rng=rng)]


def test_smoke_training_runs_and_never_takes_invalid_actions(cat, tmp_path):
    tcfg = C.TrainConfig(total_steps=600, learning_starts=100, batch_size=32, replay_size=1000,
                         target_sync_every=100, eval_every=300, eval_episodes=2, hidden=(32,))
    log = run_seed(cat, C.EnvConfig(horizon=20), tcfg, seed=0, out_dir=str(tmp_path), verbose=False)
    assert os.path.exists(tmp_path / "policy.pt") and os.path.exists(tmp_path / "train_log.json")
    assert all(p["invalid_actions"] == 0 for p in log["curve"])
    assert np.isfinite(log["curve"][-1]["loss_last1000"])


def test_training_is_reproducible(cat):
    tcfg = C.TrainConfig(total_steps=300, learning_starts=50, batch_size=16, replay_size=500,
                         target_sync_every=50, eval_every=300, eval_episodes=2, hidden=(16,))
    a = run_seed(cat, C.EnvConfig(horizon=15), tcfg, seed=1, verbose=False)
    b = run_seed(cat, C.EnvConfig(horizon=15), tcfg, seed=1, verbose=False)
    strip = lambda log: [{k: v for k, v in p.items() if k != "elapsed_s"} for p in log["curve"]]
    assert strip(a) == strip(b) and a["episodes"] == b["episodes"]


# ── baselines ────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("name", list(BASELINES))
def test_baselines_only_take_valid_actions(cat, name):
    env = CyberDefenseEnv(cat)
    pol = make_baseline(name, seed=0)
    for seed in range(3):
        res = run_episode(env, lambda o, m: pol.act(env, o, m), seed)
        assert res["invalid_actions"] == 0


def test_harden_ahead_schedule_and_no_leak(cat):
    """Mitigations: k0 on users first, later ones only on the late subnets; the ranking must not
    depend on the hidden true actor."""
    env = CyberDefenseEnv(cat, C.EnvConfig(mitigation_budget=3, restore_budget=3))
    pol = make_baseline("harden_ahead_belief")
    for seed in range(4):
        res = run_episode(env, lambda o, m: pol.act(env, o, m), seed)
        assert res["invalid_actions"] == 0
        mit = env.net.mitigated
        assert mit[0].sum() <= 1 and mit.sum() <= 3
        if mit.sum() > 1:
            assert mit[0].sum() == 1
    a, b = CyberDefenseEnv(cat), CyberDefenseEnv(cat)
    a.reset(seed=5, options={"actor": cat.train_actors[0]})
    b.reset(seed=5, options={"actor": cat.train_actors[1]})
    a.seen_tech_count[:] = b.seen_tech_count[:] = 0
    a.seen_tech_count[3] = b.seen_tech_count[3] = 2
    assert np.allclose(pol.predicted(a), pol.predicted(b))


def test_schedule_env_teachers_match_primitive_baselines(cat):
    """The macro action space must express the rule-based defenders exactly."""
    from schedule_env import ScheduleEnv, TEACHERS
    for name, cfg in (("harden_2u1c", C.EnvConfig(mitigation_budget=3, restore_budget=3)),
                      ("harden_ahead_belief", C.EnvConfig(mitigation_budget=3, restore_budget=3)),
                      ("harden_4u1s", C.EnvConfig())):
        base = CyberDefenseEnv(cat, cfg)
        pol = make_baseline(name)
        senv = ScheduleEnv(CyberDefenseEnv(cat, cfg), use_kg=True)
        t = TEACHERS[name]()
        for seed in range(3):
            a = run_episode(base, lambda o, m: pol.act(base, o, m), seed)
            b = run_episode(senv, lambda o, m: t.act(senv, m), seed)
            assert a["return"] == pytest.approx(b["return"]) and b["invalid_actions"] == 0


def test_schedule_env_no_kg_removes_attribution(cat):
    from schedule_env import ScheduleEnv
    cfg = C.EnvConfig(mitigation_budget=3, restore_budget=3)
    with pytest.raises(ValueError):
        ScheduleEnv(CyberDefenseEnv(cat, cfg), use_kg=False)          # base must be features='no_kg'
    senv = ScheduleEnv(CyberDefenseEnv(cat, C.EnvConfig(mitigation_budget=3, restore_budget=3, features="no_kg")),
                       use_kg=False)
    obs, _ = senv.reset(seed=1)
    senv.base.seen_tech_count[3] = 4
    assert not senv.action_mask()[5:8].any()
    x = senv._extras()
    assert x[3] == 0 and x[4] == 0
    assert obs.shape == (senv.obs_dim,)


# ── real data (skipped when inputs are not present) ──────────────────────────
def _real_inputs_available() -> bool:
    try:
        import torch_geometric  # noqa: F401  (needed to unpickle the PyG snapshot)
    except Exception:
        return False
    return all(os.path.exists(p) for p in (C.SNAPSHOT_PATH, C.NODE_INDEX_PATH, C.ATTACK_JSON_PATH, C.EMBEDDINGS_PATH))


@pytest.mark.skipif(not _real_inputs_available(), reason="Phase 1/2 outputs or torch_geometric not available")
def test_real_catalog():
    from kg_adapter import build_catalog
    cat = build_catalog()
    s = cat.summary()
    assert s["mitigations"] == 42, s["mitigations"]
    assert "stealth" in cat.tactics and "defense-impairment" in cat.tactics
    assert "Do Not Mitigate" not in cat.mit_names and "Pre-compromise" not in cat.mit_names
    assert cat.emb_dim == 128
    assert not set(cat.train_actors) & set(cat.heldout_actors)
    env = CyberDefenseEnv(cat)
    assert env.n_actions == 1 + 3 * 42 + 3 * 15
    random_valid_episode(env, 0)
