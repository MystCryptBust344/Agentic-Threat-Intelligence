"""
attribution.py - KillChainBelief: a correctly specified Bayesian attribution model built on the TKG
(results/README.md section 6g).

The environment's ActorBelief (belief.py) scores an alerted technique t under group a as
    (1-eps) * profile_a(t) / |profile_a| + eps * background(t)
which ignores two things the defender knows from the TKG and its own asset inventory:
  * a technique's TACTICS tell which kill-chain step it can belong to, and an attacker picks its
    technique among the ones of that step only;
  * the alerted host's PLATFORM: an attacker picks among techniques that run on that platform.
So a group with a large profile is penalised for techniques it could never have chosen at that
step, and small differences between groups are drowned out.

KillChainBelief scores an alert (technique t on a host of platform p) under group a as
    P(t | a, p) = (1 - f) * sum_g w_g * [ (1 - o_ag) * U(profile_a ∩ S(g, p))(t) + o_ag * W(g, p)(t) ]
                + f * W_all(t)
  g      kill-chain step group (entry, stage1..4, lateral, objective)          (attacker.ALL_GROUPS)
  S(g,p) techniques of step g's tactics that run on platform p                (TKG tactics + platforms)
  U(.)   uniform over a set;  W(g,p) frequency-weighted over S(g,p) (known groups' frequency)
  o_ag   p_off, or 1 if group a has no technique in S(g, p)
  f      share of false alerts;  w_g  prior over steps (uniform by default)
Hypotheses: the known (training) groups + one 'unknown' group, whose likelihood is the average of
the known groups' likelihoods (a generic attacker). Held-out groups are never hypotheses; a high
posterior on 'unknown' flags a group the defender has not seen (open-set detection).

Only TKG data, the known groups and the defender's own inventory are used; the hidden true actor
and held-out profiles are never read.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

import config as C
from attacker import ALL_GROUPS


class KillChainBelief:
    def __init__(self, cat, known_actors: List[int], tech_masks: Dict, p_off: float = 0.25,
                 p_false: float = 0.20, prior_unknown: float = 0.20,
                 group_prior: Optional[Dict[str, float]] = None):
        self.cat, self.known = cat, list(known_actors)
        K, T, P = len(self.known), cat.T, len(C.PLATFORMS)
        freq = cat.technique_frequency(self.known).astype(np.float64) + 1.0
        w_all = freq / freq.sum()
        gp = group_prior or {g: 1.0 / len(ALL_GROUPS) for g in ALL_GROUPS}
        prof = cat.profiles[self.known].astype(np.float64)
        lik = np.zeros((P, K, T))
        for pi, pname in enumerate(C.PLATFORMS):
            acc = np.zeros((K, T))
            for g in ALL_GROUPS:
                m = tech_masks[(g, pname)].astype(np.float64)
                if m.sum() == 0:                                   # attacker falls back to any platform
                    m = tech_masks[(g, None)].astype(np.float64)
                if m.sum() == 0:
                    continue
                w = freq * m
                w /= w.sum()
                pm = prof * m[None]
                n = pm.sum(1, keepdims=True)
                on = np.where(n > 0, pm / np.maximum(n, 1.0), 0.0)
                off = np.where(n > 0, p_off, 1.0)
                acc += gp[g] * ((1 - off) * on + off * w[None])
            lik[pi] = (1 - p_false) * acc + p_false * w_all[None]
        unknown = lik.mean(1, keepdims=True)                         # generic attacker
        self.lik = np.concatenate([lik, unknown], axis=1)            # [P, K+1, T]
        self.loglik = np.log(self.lik)
        self.log_prior = np.log(np.concatenate([np.full(K, (1 - prior_unknown) / K), [prior_unknown]]))
        self.p_off, self.p_false = p_off, p_false

    def log_posterior(self, tp_counts: np.ndarray) -> np.ndarray:
        """tp_counts [P, T]: alerts by host platform and technique (env.seen_tp_count)."""
        return self.log_prior + np.einsum("pkt,pt->k", self.loglik, tp_counts)

    def posterior(self, tp_counts: np.ndarray) -> np.ndarray:
        lp = self.log_posterior(tp_counts)
        p = np.exp(lp - lp.max())
        return p / p.sum()

    def rank_of(self, tp_counts: np.ndarray, actor_pos: int) -> int:
        """Rank (1 = best) of known group number actor_pos among the KNOWN groups only."""
        lp = self.log_posterior(tp_counts)[:-1]
        return int((lp > lp[actor_pos]).sum()) + 1

    def technique_distribution(self, tp_counts: np.ndarray) -> np.ndarray:
        """Predicted distribution over the attacker's techniques (platform-averaged), for ranking mitigations."""
        p = self.posterior(tp_counts)
        return np.einsum("k,pkt->t", p, self.lik) / self.lik.shape[0]
