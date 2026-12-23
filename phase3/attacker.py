"""
attacker.py - a scripted attacker that behaves like one ATT&CK group from the TKG.

Per host, the attacker walks the kill chain (config.STAGE_TACTICS):

    stage 0 clean        -> initial-access (entry subnet) / lateral-movement from a neighbour
    stage 1 foothold     -> execution
    stage 2 executed     -> persistence / stealth / defense-impairment
    stage 3 persistent   -> privilege-escalation / credential-access
    stage 4 escalated    -> discovery
    stage 5 ready        -> lateral-movement to a clean neighbour, or on a CRITICAL host
                            collection / exfiltration / impact  = BREACH

Each step it makes ONE attempt. The technique comes from the group's own profile
(TKG `uses` edges), restricted to the stage's tactics and the host's platform;
with probability p_off_profile (or if the profile has none) it uses a technique
of that tactic that other groups use, weighted by how common it is.
A mitigation deployed in the target host's subnet that `mitigates` the
technique cuts the success probability by `mitigation_efficacy`.

The attacker reads the network state (stages, isolation, links, mitigations);
it never reads the defender's belief.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np

import config as C
from kg_adapter import ThreatCatalog

GROUP_ENTRY = "entry"
GROUP_LATERAL = "lateral"
GROUP_OBJECTIVE = "objective"


def stage_group(stage: int) -> str:
    return f"stage{stage}"


def group_tactics(group: str) -> Tuple[str, ...]:
    if group == GROUP_ENTRY:
        return C.STAGE_TACTICS[C.STAGE_ENTRY]
    if group == GROUP_LATERAL:
        return C.LATERAL_TACTICS
    if group == GROUP_OBJECTIVE:
        return C.OBJECTIVE_TACTICS
    return C.STAGE_TACTICS[int(group[len("stage"):])]


ALL_GROUPS = (GROUP_ENTRY, GROUP_LATERAL, GROUP_OBJECTIVE) + tuple(
    stage_group(s) for s in range(C.STAGE_EXECUTE, C.STAGE_READY))


def build_technique_masks(cat: ThreatCatalog) -> Dict[Tuple[str, Optional[str]], np.ndarray]:
    """(group, platform or None) -> bool [T]: techniques usable for that step."""
    masks = {}
    for g in ALL_GROUPS:
        tac = group_tactics(g)
        masks[(g, None)] = cat.techniques_for(tac)
        for p in C.PLATFORMS:
            masks[(g, p)] = cat.techniques_for(tac, p)
    return masks


@dataclass
class AttackEvent:
    group: str                 # entry / lateral / objective / stageN / idle
    source_host: int           # host the attacker acts from (-1 for initial access / idle)
    target_host: int           # host the technique is used against (-1 if idle)
    technique: int             # catalog technique index (-1 if none available / idle)
    success: bool
    mitigated: bool
    breach: bool

    def to_dict(self) -> Dict:
        return dict(self.__dict__)


IDLE = AttackEvent("idle", -1, -1, -1, False, False, False)


class ScriptedAttacker:
    def __init__(self, cat: ThreatCatalog, actor: int, cfg: C.EnvConfig,
                 tech_masks: Dict[Tuple[str, Optional[str]], np.ndarray], world_freq: np.ndarray):
        self.cat = cat
        self.actor = int(actor)
        self.cfg = cfg
        self.masks = tech_masks
        self.profile = cat.profiles[self.actor].astype(np.float64)
        self.world_w = world_freq.astype(np.float64) + 1.0   # off-profile: common techniques more likely

    # ── technique choice ──────────────────────────────────────────────────────
    def _evade(self, w: np.ndarray, avoid: Optional[np.ndarray]) -> np.ndarray:
        """Adaptive attacker: down-weight techniques the defender has mitigated in the target subnet.
        Keeps the original weights if every usable technique is mitigated (nothing better to switch to)."""
        if avoid is None or w.sum() == 0:
            return w
        w2 = w * (1.0 - self.cfg.attacker_evade * avoid)
        return w2 if w2.sum() > 0 else w

    def pick_technique(self, group: str, platform: str, rng: np.random.Generator,
                       avoid: Optional[np.ndarray] = None) -> int:
        mask = self.masks[(group, platform)]
        w = self._evade(self.profile * mask, avoid)
        if w.sum() > 0 and rng.random() >= self.cfg.p_off_profile:
            return int(rng.choice(self.cat.T, p=w / w.sum()))
        w = self.world_w * mask
        if w.sum() == 0:                              # nothing for this platform: any platform
            w = self.world_w * self.masks[(group, None)]
        w = self._evade(w, avoid)
        if w.sum() == 0:
            return -1
        return int(rng.choice(self.cat.T, p=w / w.sum()))

    # ── one attacker step ─────────────────────────────────────────────────────
    def _lateral_targets(self, net, h: int) -> np.ndarray:
        nb = np.nonzero(net.adj[h])[0]
        return nb[(net.stage[nb] == C.STAGE_ENTRY) & (~net.unreachable()[nb])]

    def _workable(self, net, h: int) -> bool:
        if net.stage[h] < C.STAGE_READY or net.critical[h]:
            return True
        return len(self._lateral_targets(net, h)) > 0

    def choose(self, net, rng: np.random.Generator) -> Tuple[str, int, int]:
        """Returns (group, source_host, target_host); group 'idle' if nothing can be done."""
        blocked = net.unreachable()
        owned = np.nonzero((net.stage >= C.STAGE_EXECUTE) & (~blocked))[0]
        active = [int(h) for h in owned if self._workable(net, int(h))]
        if not active:
            entries = np.nonzero((net.subnet == 0) & (net.stage == C.STAGE_ENTRY) & (~blocked))[0]
            if len(entries) == 0:
                return "idle", -1, -1
            return GROUP_ENTRY, -1, int(rng.choice(entries))
        if rng.random() < self.cfg.p_random_host:
            h = int(rng.choice(active))
        else:
            # most advanced host first (stage, then deeper subnet); ties broken at random
            keys = np.array([net.stage[a] * 10 + net.subnet[a] for a in active])
            best = [a for a, k in zip(active, keys) if k == keys.max()]
            h = int(rng.choice(best))
        s = int(net.stage[h])
        if s < C.STAGE_READY:
            return stage_group(s), h, h
        if net.critical[h]:
            return GROUP_OBJECTIVE, h, h
        cand = self._lateral_targets(net, h)
        deepest = cand[net.subnet[cand] == net.subnet[cand].max()]
        return GROUP_LATERAL, h, int(rng.choice(deepest))

    def step(self, net, rng: np.random.Generator) -> AttackEvent:
        group, src, tgt = self.choose(net, rng)
        if group == "idle":
            return IDLE
        avoid = None
        if self.cfg.attacker_evade > 0:   # adaptive attacker: sees which mitigations the target subnet has
            avoid = (net.mitigated[net.subnet[tgt]].astype(np.float64) @ self.cat.mitigates > 0).astype(np.float64)
        t = self.pick_technique(group, net.platform_name(tgt), rng, avoid)
        if t < 0:
            return AttackEvent(group, src, tgt, -1, False, False, False)
        mitigated = bool((net.mitigated[net.subnet[tgt]] & self.cat.mitigates[:, t]).any())
        p = self.cfg.p_success * ((1.0 - self.cfg.mitigation_efficacy) if mitigated else 1.0)
        success = bool(rng.random() < p)
        breach = False
        if success:
            if group in (GROUP_ENTRY, GROUP_LATERAL):
                net.stage[tgt] = C.STAGE_EXECUTE
            elif group == GROUP_OBJECTIVE:
                breach = True
            else:
                net.stage[tgt] = net.stage[tgt] + 1
        return AttackEvent(group, src, tgt, t, success, mitigated, breach)
