"""
env.py - CyberDefenseEnv: the defender's world (Gymnasium-style API, no gym dependency).

    obs, info = env.reset(seed=..., options={"actor": idx})     # options optional
    mask = env.action_mask()                                     # bool [n_actions]
    obs, reward, terminated, truncated, info = env.step(action)

Actions (172 with the default config and 42 mitigations):
    0                         no-op
    1 + s*M + m               deploy mitigation m on subnet s        (budget, once per (s, m))
    1 + S*M + h               isolate host h                         (needs evidence on h or a neighbour;
                                                                      never critical; at most 30% isolated)
    1 + S*M + H + h           restore host h (wipe attacker, un-isolate) (needs evidence on h, or h isolated)
    1 + S*M + 2H + h          monitor host h (better detection)      (budget)

Reward per step = -(w_c * weighted compromise + w_d * disruption + w_a * action cost), in [-1, 0].
A breach (attacker acts on its objective on a critical host) ends the episode with
reward -(steps remaining), i.e. -1 for this and every step it would have lasted.

The OBSERVATION is built only from public state (alerts, the defender's own
actions, budgets, time, asset inventory) and the defender's belief. The true
actor and the attacker's host stages are in `info` for logging only; agents
must not read `info`.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional

import numpy as np

import config as C
from attacker import IDLE, ScriptedAttacker, build_technique_masks
from belief import ActorBelief
from kg_adapter import ThreatCatalog

HOST_FEATS_BASE = 9      # alerts now, cumulative, recency, evidence, isolated, monitored, critical, frontier, offline


class Network:
    """Hosts, links and defender-controlled state. Regenerated every episode."""

    def __init__(self, cfg: C.EnvConfig, num_mitigations: int, rng: np.random.Generator):
        H, S = cfg.num_hosts, cfg.num_subnets
        self.subnet = np.concatenate([np.full(n, s) for s, n in enumerate(cfg.subnet_sizes)]).astype(np.int64)
        self.critical = self.subnet == (S - 1)
        self.platform = np.zeros(H, dtype=np.int64)
        for h in range(H):
            self.platform[h] = rng.choice(len(C.PLATFORMS), p=np.asarray(cfg.subnet_platform_probs[self.subnet[h]]))
        adj = np.zeros((H, H), dtype=bool)
        for s in range(S):
            members = np.nonzero(self.subnet == s)[0]
            adj[np.ix_(members, members)] = True              # flat subnet: all hosts reach each other
            if s + 1 < S:
                nxt = np.nonzero(self.subnet == s + 1)[0]
                lo, hi = cfg.links_per_lower_host
                for h in members:
                    k = int(rng.integers(lo, hi + 1))
                    for j in rng.choice(nxt, size=min(k, len(nxt)), replace=False):
                        adj[h, j] = adj[j, h] = True
                for j in nxt:                                  # every upper host reachable from below
                    if not adj[members, j].any():
                        h = int(rng.choice(members))
                        adj[h, j] = adj[j, h] = True
        np.fill_diagonal(adj, False)
        self.adj = adj
        self.stage = np.zeros(H, dtype=np.int64)              # attacker progress (hidden)
        self.isolated = np.zeros(H, dtype=bool)
        self.offline = np.zeros(H, dtype=np.int64)            # steps left while being re-imaged
        self.monitored = np.zeros(H, dtype=bool)
        self.mitigated = np.zeros((S, num_mitigations), dtype=bool)

    def platform_name(self, h: int) -> str:
        return C.PLATFORMS[int(self.platform[h])]

    def unreachable(self) -> np.ndarray:
        """Hosts the attacker can neither act on nor move to: isolated or being re-imaged."""
        return self.isolated | (self.offline > 0)


class CyberDefenseEnv:
    def __init__(self, cat: ThreatCatalog, cfg: Optional[C.EnvConfig] = None,
                 actor_pool: Optional[List[int]] = None, known_actors: Optional[List[int]] = None):
        self.cat = cat
        self.cfg = cfg or C.EnvConfig()
        if self.cfg.features not in C.FEATURE_MODES:
            raise ValueError(f"features must be one of {C.FEATURE_MODES}, got {self.cfg.features!r}")
        self.actor_pool = list(cat.train_actors if actor_pool is None else actor_pool)
        self.known_actors = list(cat.train_actors if known_actors is None else known_actors)
        if not self.actor_pool:
            raise ValueError("empty actor pool")
        self.H, self.S, self.M = self.cfg.num_hosts, self.cfg.num_subnets, cat.M
        self.n_actions = 1 + self.S * self.M + 3 * self.H
        self._mit0 = 1
        self._iso0 = 1 + self.S * self.M
        self._res0 = self._iso0 + self.H
        self._mon0 = self._res0 + self.H
        self.max_isolated = int(math.floor(self.cfg.max_isolated_fraction * self.H))

        self.tech_masks = build_technique_masks(cat)
        self.world_freq = cat.technique_frequency()                     # attacker world: all actors
        fa = self.world_freq + 1.0
        self.false_alert_p = fa / fa.sum()
        self.belief = ActorBelief(cat, self.known_actors, self.cfg.belief_epsilon, self.cfg.belief_prior_unknown)
        self.emb_dim = cat.emb_dim
        self.emb_scale = 1.0 / (float(np.std(cat.tech_emb)) + 1e-8) if cat.tech_emb is not None else 1.0
        self.obs_dim = (self.H * (HOST_FEATS_BASE + self.S + len(C.PLATFORMS))
                        + self.S * self.M + 4 + (2 + self.M) + 2 * self.emb_dim)
        self.rng = np.random.default_rng(0)
        self.net: Optional[Network] = None

    # ── action helpers ────────────────────────────────────────────────────────
    def describe_action(self, a: int) -> Dict:
        a = int(a)
        if a == 0:
            return {"kind": "noop"}
        if a < self._iso0:
            s, m = divmod(a - self._mit0, self.M)
            return {"kind": "mitigate", "subnet": int(s), "subnet_name": self.cfg.subnet_names[s],
                    "mitigation": int(m), "mitigation_name": self.cat.mit_names[m],
                    "node_id": self.cat.mit_ids[m]}
        for kind, base in (("isolate", self._iso0), ("restore", self._res0), ("monitor", self._mon0)):
            if base <= a < base + self.H:
                return {"kind": kind, "host": a - base}
        raise ValueError(f"action {a} outside [0, {self.n_actions})")

    def action_kind(self, a: int) -> str:
        return self.describe_action(a)["kind"]

    def _frontier(self) -> np.ndarray:
        ev = self.evidence
        return ev | (self.net.adj[:, ev].any(1) if ev.any() else np.zeros(self.H, dtype=bool))

    def action_mask(self) -> np.ndarray:
        net, cfg = self.net, self.cfg
        mask = np.zeros(self.n_actions, dtype=bool)
        mask[0] = True
        if self.mit_used < cfg.mitigation_budget:
            mask[self._mit0:self._iso0] = ~net.mitigated.reshape(-1)
        online = net.offline == 0
        if int(net.isolated.sum()) < self.max_isolated:
            iso = self._frontier() & ~net.isolated & online
            if not cfg.allow_isolate_critical:
                iso &= ~net.critical
            mask[self._iso0:self._res0] = iso
        if cfg.restore_budget is None or self.res_used < cfg.restore_budget:
            mask[self._res0:self._mon0] = (self.evidence | net.isolated) & online
        if self.mon_used < cfg.monitor_budget:
            mask[self._mon0:] = ~net.monitored
        return mask

    # ── episode ───────────────────────────────────────────────────────────────
    def reset(self, seed: Optional[int] = None, options: Optional[Dict] = None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        options = options or {}
        actor = options.get("actor")
        self.actor = int(self.rng.choice(self.actor_pool)) if actor is None else int(actor)
        self.net = Network(self.cfg, self.M, self.rng)
        self.attacker = ScriptedAttacker(self.cat, self.actor, self.cfg, self.tech_masks, self.world_freq)
        self.belief.reset()
        self.t = 0
        self.mit_used = 0
        self.mon_used = 0
        self.res_used = 0
        self.alerts_now = np.zeros(self.H, dtype=np.int64)
        self.alerts_cum = np.zeros(self.H, dtype=np.int64)
        self.last_alert = np.full(self.H, -1, dtype=np.int64)
        self.evidence = np.zeros(self.H, dtype=bool)               # alert since the host was last restored
        self.seen_tech_count = np.zeros(self.cat.T, dtype=np.float64)
        # alerts by the alerted host's platform (bookkeeping for attribution.KillChainBelief;
        # not part of the observation, so it changes nothing for the policies of sections 4-6e)
        self.seen_tp_count = np.zeros((len(C.PLATFORMS), self.cat.T), dtype=np.float64)
        self.breached = False
        return self._observe(), {"actor": self.actor, "actor_name": self.cat.actor_names[self.actor],
                                 "actor_heldout": self.actor not in self.known_actors}

    def _apply_defender(self, a: int) -> (float, int):
        """Returns (action cost, hosts restored this step)."""
        net, cfg = self.net, self.cfg
        d = self.describe_action(a)
        k = d["kind"]
        if k == "noop":
            return 0.0, 0
        if k == "mitigate":
            net.mitigated[d["subnet"], d["mitigation"]] = True
            self.mit_used += 1
            return cfg.cost_mitigation, 0
        h = d["host"]
        if k == "isolate":
            net.isolated[h] = True
            return cfg.cost_isolate, 0
        if k == "restore":
            net.stage[h] = C.STAGE_ENTRY
            net.isolated[h] = False
            net.offline[h] = cfg.restore_steps        # re-imaging: host unavailable for this many steps
            self.evidence[h] = False
            self.res_used += 1
            return cfg.cost_restore, 1
        net.monitored[h] = True
        self.mon_used += 1
        return cfg.cost_monitor, 0

    def step(self, action: int):
        if self.net is None:
            raise RuntimeError("call reset() first")
        a = int(action)
        if not (0 <= a < self.n_actions) or not self.action_mask()[a]:
            raise ValueError(f"invalid action {a} ({self.describe_action(a) if 0 <= a < self.n_actions else 'out of range'}); "
                             "agents must choose from action_mask()")
        cfg, net, rng = self.cfg, self.net, self.rng
        net.offline = np.maximum(net.offline - 1, 0)      # re-imaging started earlier makes progress
        cost, restored = self._apply_defender(a)

        events, alerts = [], []
        for _ in range(cfg.attacker_actions_per_step):
            ev = self.attacker.step(net, rng)
            events.append(ev)
            if ev is not IDLE and ev.technique >= 0:
                h = ev.target_host
                p = cfg.p_detect_monitored if net.monitored[h] else cfg.p_detect
                if rng.random() < p:
                    alerts.append((ev.technique, h, False))
            if ev.breach:
                break
        # the step's main event: the breach if there was one, else the last attempt
        event = next((ev for ev in events if ev.breach), events[-1])
        if rng.random() < cfg.p_false_alert:
            alerts.append((int(rng.choice(self.cat.T, p=self.false_alert_p)), int(rng.integers(self.H)), True))

        self.alerts_now[:] = 0
        for t, h, _ in alerts:
            self.alerts_now[h] += 1
            self.alerts_cum[h] += 1
            self.last_alert[h] = self.t
            self.evidence[h] = True
            self.seen_tech_count[t] += 1
            self.seen_tp_count[int(net.platform[h]), t] += 1
        self.belief.update([t for t, _, _ in alerts])

        crit = np.asarray(cfg.subnet_criticality)[net.subnet]
        stage_w = np.asarray(cfg.stage_compromise)[net.stage]
        compromise = float((crit * stage_w).sum() / crit.sum())
        # isolated or re-imaging hosts are out of service; an instant restore (restore_steps=0)
        # still costs one host-step of service
        out = (net.isolated | (net.offline > 0)).astype(np.float64)
        if cfg.restore_steps == 0 and restored:
            out[self.describe_action(a)["host"]] = 1.0
        w_out = crit if cfg.disruption_by_criticality else np.ones(self.H)
        disruption = min(1.0, float((w_out * out).sum() / w_out.sum()))
        action_cost = cost / max(cfg.cost_mitigation, cfg.cost_isolate, cfg.cost_restore, cfg.cost_monitor)
        steps_left = cfg.horizon - self.t
        if event.breach:
            self.breached = True
            reward = -float(steps_left)
        else:
            reward = -(cfg.w_compromise * compromise + cfg.w_disruption * disruption + cfg.w_action_cost * action_cost)
        self.t += 1
        terminated = bool(event.breach)
        truncated = (not terminated) and self.t >= cfg.horizon
        info = {
            "t": self.t, "action": self.describe_action(a), "event": event.to_dict(),
            "events": [ev.to_dict() for ev in events],
            "event_technique_id": self.cat.tech_ids[event.technique] if event.technique >= 0 else None,
            "alerts": [{"technique": int(t), "technique_id": self.cat.tech_ids[t], "host": int(h), "false_alert": fa}
                       for t, h, fa in alerts],
            "compromise": compromise, "disruption": disruption, "action_cost": action_cost,
            "compromised_hosts": int((net.stage > 0).sum()), "breach": terminated,
            "actor": self.actor,
        }
        return self._observe(), float(reward), terminated, truncated, info

    # ── observation (public state + belief only) ──────────────────────────────
    def _belief_view(self):
        """(p_unknown, entropy, mitigation relevance [M], actor embedding [d] or None)."""
        if self.cfg.features == "oracle_actor":            # UPPER BOUND ONLY: gives the true actor
            q = self.cat.profiles[self.actor].astype(np.float64)
            q = q / q.sum()
            rel = self.cat.mitigates.astype(np.float64) @ q
            emb = None if self.cat.actor_emb is None else self.cat.actor_emb[self.actor].astype(np.float64)
            return 0.0, 0.0, rel, emb
        b = self.belief
        return b.p_unknown(), b.entropy(), b.mitigation_relevance(), b.actor_embedding()

    def _observe(self) -> np.ndarray:
        cfg, net = self.cfg, self.net
        H, S = self.H, self.S
        recency = np.where(self.last_alert >= 0, np.exp(-(self.t - self.last_alert) / 5.0), 0.0)
        host = np.zeros((H, HOST_FEATS_BASE + S + len(C.PLATFORMS)), dtype=np.float32)
        host[:, 0] = np.minimum(self.alerts_now, 3) / 3.0
        host[:, 1] = np.log1p(self.alerts_cum) / math.log1p(cfg.horizon)
        host[:, 2] = recency
        host[:, 3] = self.evidence
        host[:, 4] = net.isolated
        host[:, 5] = net.monitored
        host[:, 6] = net.critical
        host[:, 7] = self._frontier()
        host[:, 8] = net.offline / max(1, cfg.restore_steps)
        host[np.arange(H), HOST_FEATS_BASE + net.subnet] = 1.0
        host[np.arange(H), HOST_FEATS_BASE + S + net.platform] = 1.0
        glob = np.array([self.t / cfg.horizon,
                         1.0 - self.mit_used / max(1, cfg.mitigation_budget),
                         1.0 - self.mon_used / max(1, cfg.monitor_budget),
                         float(net.isolated.sum()) / H], dtype=np.float32)

        kg = np.zeros(2 + self.M, dtype=np.float32)
        emb = np.zeros(2 * self.emb_dim, dtype=np.float32)
        if cfg.features != "no_kg":
            p_unk, ent, rel, a_emb = self._belief_view()
            kg[0], kg[1], kg[2:] = p_unk, ent, rel
            if cfg.features != "no_embeddings" and self.emb_dim > 0:
                if a_emb is not None:
                    emb[:self.emb_dim] = a_emb * self.emb_scale
                n = self.seen_tech_count.sum()
                if n > 0:
                    emb[self.emb_dim:] = (self.seen_tech_count @ self.cat.tech_emb / n) * self.emb_scale
        obs = np.concatenate([host.reshape(-1), net.mitigated.reshape(-1).astype(np.float32), glob, kg, emb])
        assert obs.shape == (self.obs_dim,), (obs.shape, self.obs_dim)
        return obs.astype(np.float32)

    def public_state(self) -> Dict:
        """What a rule-based defender may look at (no hidden attacker state)."""
        return {"t": self.t, "alerts_now": self.alerts_now.copy(), "alerts_cum": self.alerts_cum.copy(),
                "evidence": self.evidence.copy(), "isolated": self.net.isolated.copy(),
                "monitored": self.net.monitored.copy(), "critical": self.net.critical.copy(),
                "offline": self.net.offline.copy(),
                "subnet": self.net.subnet.copy(), "mitigated": self.net.mitigated.copy(),
                "belief": self.belief}
