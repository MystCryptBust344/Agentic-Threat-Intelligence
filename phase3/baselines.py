"""
baselines.py - non-learned defenders. Each policy is act(env, obs, mask) -> action and
only uses the mask, the observation and env.public_state() (never hidden attacker state).

  noop             never acts (lower bound)
  random_valid     uniform over valid actions (what the mask alone gives)
  greedy_coverage  ATT&CK-only playbook: deploy the mitigations that cover the most
                   techniques used by known groups; restore any host that alerts
  belief_greedy    IDENTICAL playbook except that mitigations are ranked by the BELIEF's
                   forecast of the next techniques (uses the knowledge graph like the DDQN
                   does, without learning). The only difference to greedy_coverage is the
                   ranking, so comparing the two isolates the value of the actor inference.

restore_after = 1 was chosen on validation episodes as the strongest simple setting
(normalised return -0.127 vs -0.168 for 2 alerts and -0.253 for 3; adding isolation
made it worse, -0.198), so the DDQN is compared against the best playbook found,
not a weak one.
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np

from env import CyberDefenseEnv


class Policy:
    name = "policy"

    def reset(self, env: CyberDefenseEnv) -> None:
        pass

    def act(self, env: CyberDefenseEnv, obs: np.ndarray, mask: np.ndarray) -> int:
        raise NotImplementedError


class NoOp(Policy):
    name = "noop"

    def act(self, env, obs, mask):
        return 0


class RandomValid(Policy):
    name = "random_valid"

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)

    def act(self, env, obs, mask):
        return int(self.rng.choice(np.nonzero(mask)[0]))


def _target_subnet(ps: Dict) -> int:
    """Subnet with the most recent alert evidence; the entry subnet if there is none."""
    ev = ps["evidence"] & ~ps["isolated"]
    if not ev.any():
        return 0
    counts = np.bincount(ps["subnet"][ev], minlength=int(ps["subnet"].max()) + 1)
    return int(np.argmax(counts))


class _Playbook(Policy):
    restore_after = 1          # alerts on a host before it is restored (tuned on validation)
    isolate = False

    def mitigation_scores(self, env: CyberDefenseEnv) -> np.ndarray:
        raise NotImplementedError

    def act(self, env, obs, mask):
        ps = env.public_state()
        H, M = env.H, env.M
        # 1. contain: hosts alerting now with enough evidence
        hot = np.nonzero((ps["alerts_now"] > 0) & (ps["alerts_cum"] >= self.restore_after))[0]
        for h in hot[np.argsort(-ps["alerts_cum"][hot])]:
            if self.isolate and not ps["critical"][h] and mask[env._iso0 + h]:
                return env._iso0 + int(h)
            if mask[env._res0 + h]:
                return env._res0 + int(h)
        # 2. isolated hosts are restored next (cleans them and ends the disruption)
        for h in np.nonzero(ps["isolated"])[0]:
            if mask[env._res0 + h]:
                return env._res0 + int(h)
        # 3. prevent: best mitigation not yet deployed in the most active subnet
        s = _target_subnet(ps)
        scores = self.mitigation_scores(env)
        for m in np.argsort(-scores):
            a = env._mit0 + s * M + int(m)
            if mask[a] and scores[m] > 0:
                return a
        # 4. watch the critical hosts
        for h in np.nonzero(ps["critical"] & ~ps["monitored"])[0]:
            if mask[env._mon0 + h]:
                return env._mon0 + int(h)
        return 0


class GreedyCoverage(_Playbook):
    name = "greedy_coverage"

    def __init__(self):
        self._scores: Optional[np.ndarray] = None

    def mitigation_scores(self, env):
        if self._scores is None:
            freq = env.cat.technique_frequency(env.known_actors)     # known groups only
            self._scores = env.cat.mitigates.astype(np.float64) @ freq
        return self._scores


class BeliefGreedy(_Playbook):
    name = "belief_greedy"

    def mitigation_scores(self, env):
        return env.belief.mitigation_relevance()


class HardenAhead(Policy):
    """'Know who, predict what, harden ahead' (added 2026-12-14, results/README.md section 6d).

    The attacker must cross user -> server -> critical. So:
      1. restore alerting hosts (same rule as the playbook above);
      2. deploy `k0` mitigations on the USER subnet at once, ranked for initial-access techniques
         by frequency over the known groups (no evidence exists yet);
      3. keep the rest of the budget for the `late_subnets` and deploy it once `wait_alerts` alerts
         were seen (or at step `max_wait`), ranked for the techniques used AFTER initial access, by
            ranking = "greedy": frequency over the known groups (no attribution), or
            ranking = "belief": the predictive distribution of a Bayesian belief over the known
                                groups, updated from the alerted techniques (attribution);
      4. monitor critical hosts.
    The belief here is restricted to the techniques the simulator can use (its 'matched' model);
    it reads only alerted techniques (env.seen_tech_count) and the known groups' profiles.
    Stateless: everything is derived from the environment's public state each step.
    """

    def __init__(self, ranking: str = "belief", k0: int = 1, wait_alerts: int = 5, max_wait: int = 8,
                 late_subnets=(1, 2), name: Optional[str] = None, eps: float = 0.25):
        if ranking not in ("greedy", "belief", "killchain"):
            raise ValueError(ranking)
        self.ranking, self.k0, self.wait_alerts, self.max_wait = ranking, k0, wait_alerts, max_wait
        self.late_subnets, self.eps = tuple(late_subnets), eps
        self.name = name or f"harden_ahead_{ranking}"
        self._cache_key, self._tabs = None, None

    def _tables(self, env: CyberDefenseEnv):
        key = (id(env.cat), tuple(env.known_actors))
        if key != self._cache_key:
            from attacker import ALL_GROUPS, GROUP_ENTRY
            cat = env.cat
            entry = env.tech_masks[(GROUP_ENTRY, None)]
            late = np.zeros(cat.T, dtype=bool)
            for g in ALL_GROUPS:
                if g != GROUP_ENTRY:
                    late |= env.tech_masks[(g, None)]
            sim = (entry | late).astype(np.float64)
            freq = cat.technique_frequency(env.known_actors).astype(np.float64)
            w_all = (freq + 1.0) / (freq + 1.0).sum()
            w_sim = (freq + 1.0) * sim
            w_sim /= w_sim.sum()
            bg = 0.8 * w_sim + 0.2 * w_all                  # off-profile attempts + false alerts, never 0
            prof = cat.profiles[env.known_actors].astype(np.float64) * sim[None]
            rows = prof.sum(1, keepdims=True)
            q = np.where(rows > 0, prof / np.maximum(rows, 1e-12), w_sim[None])
            Q = (1 - self.eps) * q + self.eps * bg[None]
            self._tabs = {"entry": entry, "late": late, "freq": freq, "Q": Q, "logQ": np.log(Q),
                          "Mt": cat.mitigates.astype(np.float64)}
            if self.ranking == "killchain":
                from attribution import KillChainBelief
                self._tabs["kcb"] = KillChainBelief(cat, env.known_actors, env.tech_masks)
            self._cache_key = key
        return self._tabs

    def predicted(self, env: CyberDefenseEnv) -> np.ndarray:
        """Distribution over the attacker's techniques used to rank the late mitigations."""
        tb = self._tables(env)
        if self.ranking == "greedy":
            return tb["freq"] / tb["freq"].sum()
        if self.ranking == "killchain":
            return tb["kcb"].technique_distribution(env.seen_tp_count)
        lp = tb["logQ"] @ env.seen_tech_count
        p = np.exp(lp - lp.max())
        return (p / p.sum()) @ tb["Q"]

    def act(self, env, obs, mask):
        ps = env.public_state()
        M, tb = env.M, self._tables(env)
        hot = np.nonzero(ps["alerts_now"] > 0)[0]
        for h in hot[np.argsort(-ps["alerts_cum"][hot])]:
            if mask[env._res0 + h]:
                return env._res0 + int(h)
        for h in np.nonzero(ps["isolated"])[0]:
            if mask[env._res0 + h]:
                return env._res0 + int(h)
        used = int(ps["mitigated"].sum())
        if used < self.k0:
            sc = tb["Mt"] @ (tb["freq"] * tb["entry"])
            for m in np.argsort(-sc):
                if mask[env._mit0 + int(m)]:
                    return env._mit0 + int(m)
        ready = env.seen_tech_count.sum() >= self.wait_alerts or env.t >= self.max_wait
        if used >= self.k0 and ready:
            n_late = int(ps["mitigated"][list(self.late_subnets)].sum())
            s = self.late_subnets[n_late % len(self.late_subnets)]
            sc = tb["Mt"] @ (self.predicted(env) * tb["late"])
            for m in np.argsort(-sc):
                a = env._mit0 + s * M + int(m)
                if mask[a]:
                    return a
        for h in np.nonzero(ps["critical"] & ~ps["monitored"])[0]:
            if mask[env._mon0 + h]:
                return env._mon0 + int(h)
        return 0


def _harden_ahead_greedy():
    return HardenAhead("greedy")


def _harden_ahead_belief():
    return HardenAhead("belief")


def _harden_ahead_killchain():
    """Same schedule as harden_ahead_belief, ranked by attribution.KillChainBelief (section 6g)."""
    return HardenAhead("killchain", name="harden_ahead_killchain")


def _harden_2u1c():
    """Best attribution-free schedule found on tuning seeds: 2 user mitigations now, 1 critical later."""
    return HardenAhead("greedy", k0=2, late_subnets=(2,), name="harden_2u1c")


def _harden_4u1s():
    """Best macro-expressible plan for the MAIN environment (tuning seeds, 2026-12-14): 4 user mitigations
    at once, then server mitigations, no waiting, no attribution."""
    return HardenAhead("greedy", k0=4, late_subnets=(1,), wait_alerts=0, name="harden_4u1s")


def _harden_2u1s_greedy():
    """2 user mitigations now, 1 server mitigation once 5 alerts were seen, frequency ranking (no attribution)."""
    return HardenAhead("greedy", k0=2, late_subnets=(1,), name="harden_2u1s_greedy")


def _harden_2u1s_killchain():
    """Same schedule as harden_2u1s_greedy, server mitigation ranked by KillChainBelief attribution (6g)."""
    return HardenAhead("killchain", k0=2, late_subnets=(1,), name="harden_2u1s_killchain")


BASELINES = {p.name: p for p in (NoOp, RandomValid, GreedyCoverage, BeliefGreedy)}
BASELINES.update({"harden_ahead_greedy": _harden_ahead_greedy, "harden_ahead_belief": _harden_ahead_belief,
                  "harden_2u1c": _harden_2u1c, "harden_4u1s": _harden_4u1s,
                  "harden_ahead_killchain": _harden_ahead_killchain,
                  "harden_2u1s_greedy": _harden_2u1s_greedy, "harden_2u1s_killchain": _harden_2u1s_killchain})


def make_baseline(name: str, seed: int = 0) -> Policy:
    if name == "random_valid":
        return RandomValid(seed)
    return BASELINES[name]()
