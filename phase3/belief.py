"""
belief.py - the defender's inference about WHO is attacking, from alerts only.

Hypotheses: every KNOWN actor (the training actors) plus one "unknown actor".
Held-out actors are not hypotheses, so in the zero-day test the true actor is
never in the list; the belief can only move mass to "unknown".

For an alert of technique t:
    P(t | actor a) = (1 - eps) * q_a(t) + eps * bg(t)      q_a = a's profile, normalised
    P(t | unknown) = bg(t)                                  bg  = smoothed technique frequency
                                                                  over the known actors
eps covers missed detections of the profile, false alerts and off-profile techniques.

Outputs used by the observation:
  posterior            [K+1]  (last entry = unknown)
  p_unknown, entropy   scalars (entropy normalised to [0,1])
  next_technique       [T]    P(next technique) = sum_a P(a) q_a + P(unknown) bg
  mitigation_relevance [M]    sum_t P(next = t) * mitigates[m, t]
  actor_embedding      [d]    sum over KNOWN a of P(a) * emb(a)  (unknown mass -> 0 vector)
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np

from kg_adapter import ThreatCatalog


class ActorBelief:
    def __init__(self, cat: ThreatCatalog, known_actors: List[int], epsilon: float = 0.25,
                 prior_unknown: float = 0.20):
        if not known_actors:
            raise ValueError("belief needs at least one known actor")
        if not 0.0 < epsilon < 1.0 or not 0.0 < prior_unknown < 1.0:
            raise ValueError("epsilon and prior_unknown must be in (0, 1)")
        self.cat = cat
        self.known = list(known_actors)
        K, T = len(self.known), cat.T
        prof = cat.profiles[self.known].astype(np.float64)             # [K,T]
        self.q = prof / prof.sum(1, keepdims=True)
        freq = cat.technique_frequency(self.known) + 1.0                 # add-one smoothing
        self.bg = freq / freq.sum()                                      # [T]
        self.eps = epsilon
        # log-likelihood table [K+1, T]
        lik = np.vstack([(1 - epsilon) * self.q + epsilon * self.bg[None, :], self.bg[None, :]])
        self.loglik = np.log(lik)
        self.log_prior = np.log(np.concatenate([np.full(K, (1 - prior_unknown) / K), [prior_unknown]]))
        self.mitigates = cat.mitigates.astype(np.float64)                # [M,T]
        self.actor_emb = None if cat.actor_emb is None else cat.actor_emb[self.known].astype(np.float64)
        self.reset()

    @property
    def num_hypotheses(self) -> int:
        return len(self.known) + 1

    def reset(self) -> None:
        self.log_post = self.log_prior.copy()
        self.n_alerts = 0

    def update(self, techniques: List[int]) -> None:
        """Add the evidence of the alerts' technique indices (one entry per alert)."""
        for t in techniques:
            self.log_post = self.log_post + self.loglik[:, int(t)]
            self.n_alerts += 1
        self.log_post -= self.log_post.max()                              # keep numbers bounded

    @property
    def posterior(self) -> np.ndarray:
        p = np.exp(self.log_post - self.log_post.max())
        return p / p.sum()

    def p_unknown(self) -> float:
        return float(self.posterior[-1])

    def entropy(self) -> float:
        p = self.posterior
        nz = p[p > 0]
        return float(-(nz * np.log(nz)).sum() / np.log(len(p)))

    def next_technique(self) -> np.ndarray:
        p = self.posterior
        return p[:-1] @ self.q + p[-1] * self.bg

    def mitigation_relevance(self) -> np.ndarray:
        return self.mitigates @ self.next_technique()

    def actor_embedding(self) -> Optional[np.ndarray]:
        if self.actor_emb is None:
            return None
        return self.posterior[:-1] @ self.actor_emb

    def top_actors(self, k: int = 3) -> List[dict]:
        """For logging / explanation: most probable hypotheses with names and node ids."""
        p = self.posterior
        order = np.argsort(-p)[:k]
        out = []
        for i in order:
            if i == len(self.known):
                out.append({"actor": "unknown", "node_id": None, "p": float(p[i])})
            else:
                a = self.known[i]
                out.append({"actor": self.cat.actor_names[a], "node_id": self.cat.actor_ids[a], "p": float(p[i])})
        return out
