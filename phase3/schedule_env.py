"""
schedule_env.py - a high-level ('schedule') action space on top of CyberDefenseEnv.

Why (results/README.md 6d, H3): the deployment SCHEDULE - when, where, and with which ranking
to deploy - mattered more than attribution, and a fixed rule cannot adapt it per attacker. The
flat 172-action DDQN failed to learn at all (section 4). Here the agent chooses WHEN and WHERE;
the WHAT (which mitigation) comes from the knowledge graph rankings used by baselines.HardenAhead.

Macro actions (9):
    0  no-op
    1  restore the hottest alerting host (then isolated hosts), as in the playbooks
    2  deploy the next mitigation on USER     subnet, ranked by frequency over known groups
    3  deploy the next mitigation on SERVER   subnet, ranked by frequency
    4  deploy the next mitigation on CRITICAL subnet, ranked by frequency
    5  deploy the next mitigation on USER     subnet, ranked by the alert-based belief (TKG)
    6  ...                         on SERVER  subnet, ranked by the belief
    7  ...                         on CRITICAL subnet, ranked by the belief
    8  monitor an unmonitored critical host
User-subnet rankings are for initial-access techniques; server/critical rankings for the
techniques used after initial access (same tables as HardenAhead).

use_kg=False removes ALL attribution: actions 5-7 are masked and the observation's belief
features are zero (the base env runs with features='no_kg').

Observation = base observation + 7 extras: restores left, mitigations left, log(alerts seen),
matched-belief max posterior and entropy (0 when use_kg=False), alerts seen >= 5, t / horizon.
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np

import config as C
from baselines import HardenAhead
from env import CyberDefenseEnv

N_MACRO = 9
MACRO_NAMES = ("noop", "restore", "mit_user_freq", "mit_server_freq", "mit_critical_freq",
               "mit_user_belief", "mit_server_belief", "mit_critical_belief", "monitor_critical")
N_EXTRA = 7


class ScheduleEnv:
    def __init__(self, base: CyberDefenseEnv, use_kg: bool = True):
        if not use_kg and base.cfg.features != "no_kg":
            raise ValueError("use_kg=False needs a base env with features='no_kg'")
        self.base, self.use_kg = base, use_kg
        self._freq_rank = HardenAhead("greedy")
        self._bel_rank = HardenAhead("belief")
        self.n_actions = N_MACRO
        self.obs_dim = base.obs_dim + N_EXTRA

    # pass-throughs used by train.run_episode / validate
    @property
    def cfg(self):
        return self.base.cfg

    @property
    def breached(self):
        return self.base.breached

    @property
    def actor(self):
        return self.base.actor

    def action_kind(self, a: int) -> str:
        return MACRO_NAMES[int(a)]

    # ── macro -> primitive ────────────────────────────────────────────────────
    def _restore_target(self, pmask) -> Optional[int]:
        env = self.base
        ps = env.public_state()
        hot = np.nonzero(ps["alerts_now"] > 0)[0]
        for h in hot[np.argsort(-ps["alerts_cum"][hot])]:
            if pmask[env._res0 + h]:
                return env._res0 + int(h)
        for h in np.nonzero(ps["isolated"])[0]:
            if pmask[env._res0 + h]:
                return env._res0 + int(h)
        return None

    def _mitigation(self, subnet: int, ranker: HardenAhead, pmask) -> Optional[int]:
        env = self.base
        tb = ranker._tables(env)
        if subnet == 0:
            sc = tb["Mt"] @ (ranker.predicted(env) * tb["entry"]) if ranker.ranking == "belief" \
                else tb["Mt"] @ (tb["freq"] * tb["entry"])
        else:
            sc = tb["Mt"] @ (ranker.predicted(env) * tb["late"])
        for m in np.argsort(-sc):
            a = env._mit0 + subnet * env.M + int(m)
            if pmask[a]:
                return a
        return None

    def _monitor(self, pmask) -> Optional[int]:
        env = self.base
        for h in np.nonzero(env.net.critical & ~env.net.monitored)[0]:
            if pmask[env._mon0 + h]:
                return env._mon0 + int(h)
        return None

    def primitive(self, a: int, pmask=None) -> Optional[int]:
        pmask = self.base.action_mask() if pmask is None else pmask
        a = int(a)
        if a == 0:
            return 0
        if a == 1:
            return self._restore_target(pmask)
        if 2 <= a <= 4:
            return self._mitigation(a - 2, self._freq_rank, pmask)
        if 5 <= a <= 7:
            return self._mitigation(a - 5, self._bel_rank, pmask) if self.use_kg else None
        if a == 8:
            return self._monitor(pmask)
        raise ValueError(f"macro action {a} outside [0, {N_MACRO})")

    def action_mask(self) -> np.ndarray:
        pmask = self.base.action_mask()
        return np.array([self.primitive(a, pmask) is not None for a in range(N_MACRO)], dtype=bool)

    # ── episode ───────────────────────────────────────────────────────────────
    def _extras(self) -> np.ndarray:
        env, cfg = self.base, self.base.cfg
        n = float(env.seen_tech_count.sum())
        x = np.zeros(N_EXTRA, dtype=np.float32)
        x[0] = 1.0 if cfg.restore_budget is None else 1.0 - env.res_used / max(1, cfg.restore_budget)
        x[1] = 1.0 - env.mit_used / max(1, cfg.mitigation_budget)
        x[2] = math.log1p(n) / math.log1p(4 * cfg.horizon)
        if self.use_kg:
            tb = self._bel_rank._tables(env)
            lp = tb["logQ"] @ env.seen_tech_count
            p = np.exp(lp - lp.max())
            p /= p.sum()
            x[3] = float(p.max())
            nz = p[p > 0]
            x[4] = float(-(nz * np.log(nz)).sum() / math.log(len(p)))
        x[5] = float(n >= 5)
        x[6] = env.t / cfg.horizon
        return x

    def _obs(self, base_obs) -> np.ndarray:
        return np.concatenate([base_obs, self._extras()]).astype(np.float32)

    def reset(self, seed=None, options=None):
        obs, info = self.base.reset(seed=seed, options=options)
        return self._obs(obs), info

    def step(self, a: int):
        p = self.primitive(a)
        if p is None:
            raise ValueError(f"invalid macro action {a} ({MACRO_NAMES[int(a)]}); choose from action_mask()")
        obs, r, term, trunc, info = self.base.step(p)
        info["macro"] = MACRO_NAMES[int(a)]
        return self._obs(obs), r, term, trunc, info


def make_schedule_env(cat, cfg: C.EnvConfig, pool, use_kg: bool = True) -> ScheduleEnv:
    from dataclasses import replace
    base = CyberDefenseEnv(cat, replace(cfg, features="full" if use_kg else "no_kg"),
                           actor_pool=pool, known_actors=cat.train_actors)
    return ScheduleEnv(base, use_kg)


# ── the two best rule-based defenders, expressed in macro actions (demonstrations) ──
class MacroTeacher:
    """k0 user mitigations at once (frequency), then the rest on `late` subnets once 5 alerts were seen
    (or at step 8), ranked by `ranking`; restores and monitoring as in the playbooks.
    'harden_2u1c' = (k0=2, late=(2,), freq); 'harden_ahead_belief' = (k0=1, late=(1,2), belief)."""

    def __init__(self, k0: int, late, ranking: str, wait_alerts: int = 5, max_wait: int = 8):
        self.k0, self.late, self.ranking = k0, tuple(late), ranking
        self.wait_alerts, self.max_wait = wait_alerts, max_wait

    def act(self, senv: ScheduleEnv, mask) -> int:
        env = senv.base
        if mask[1]:
            return 1
        used = int(env.net.mitigated.sum())
        if used < self.k0 and mask[2]:
            return 2
        ready = env.seen_tech_count.sum() >= self.wait_alerts or env.t >= self.max_wait
        if used >= self.k0 and ready:
            n_late = int(env.net.mitigated[list(self.late)].sum())
            s = self.late[n_late % len(self.late)]
            a = (5 if self.ranking == "belief" else 2) + s
            if mask[a]:
                return a
        if mask[8]:
            return 8
        return 0


TEACHERS = {"harden_2u1c": lambda: MacroTeacher(2, (2,), "freq"),
            "harden_ahead_belief": lambda: MacroTeacher(1, (1, 2), "belief"),
            "harden_ahead_greedy": lambda: MacroTeacher(1, (1, 2), "freq"),
            "harden_4u1s": lambda: MacroTeacher(4, (1,), "freq", wait_alerts=0)}
