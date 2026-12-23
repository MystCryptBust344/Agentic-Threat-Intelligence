"""
config.py - every Phase 3 constant in one place.

Nothing in the other modules hardcodes a number that belongs here; tests build
small configs from these dataclasses.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
PHASE1_OUT = os.path.join(ROOT, "phase1", "phase1_output")
PHASE2_DIR = os.path.join(ROOT, "phase2")
SNAPSHOT_PATH = os.path.join(PHASE1_OUT, "tkg_pyg_snapshot.pt")
NODE_INDEX_PATH = os.path.join(PHASE1_OUT, "tkg_node_index.json")
ATTACK_JSON_PATH = os.path.join(ROOT, "enterprise-attack.json")
EMBEDDINGS_PATH = os.path.join(PHASE2_DIR, "runs", "main", "phase3_node_embeddings.pt")
ARTIFACTS_DIR = os.path.join(HERE, "artifacts")
CATALOG_PATH = os.path.join(ARTIFACTS_DIR, "catalog.pkl")
RUNS_DIR = os.path.join(HERE, "runs")
RESULTS_DIR = os.path.join(HERE, "results")

# ── Kill-chain stages of the attacker on ONE host ─────────────────────────────
# ATT&CK 19.1 tactic short names. "defense-evasion" no longer exists in 19.1:
# it was split into "stealth" and "defense-impairment". kg_adapter asserts that
# every name below exists in the ATT&CK matrix, so a future ATT&CK change fails
# loudly instead of silently emptying a stage.
STAGE_ENTRY = 0           # host clean; attacker needs initial-access (entry subnet) or lateral movement
STAGE_EXECUTE = 1
STAGE_PERSIST = 2
STAGE_ESCALATE = 3
STAGE_DISCOVER = 4
STAGE_READY = 5           # host fully owned: move laterally, or act on objective if critical
NUM_STAGES = 6

STAGE_TACTICS: Dict[int, Tuple[str, ...]] = {
    STAGE_ENTRY: ("initial-access",),
    STAGE_EXECUTE: ("execution",),
    STAGE_PERSIST: ("persistence", "stealth", "defense-impairment"),
    STAGE_ESCALATE: ("privilege-escalation", "credential-access"),
    STAGE_DISCOVER: ("discovery",),
}
LATERAL_TACTICS: Tuple[str, ...] = ("lateral-movement",)
OBJECTIVE_TACTICS: Tuple[str, ...] = ("collection", "exfiltration", "impact")

# Course-of-Action nodes that are not defender actions.
EXCLUDED_MITIGATION_NAMES = ("Do Not Mitigate", "Pre-compromise")

PLATFORMS: Tuple[str, ...] = ("Windows", "Linux", "macOS")


@dataclass
class CatalogConfig:
    min_profile_techniques: int = 5     # actors with fewer techniques are too thin to simulate
    heldout_fraction: float = 0.20      # share of actors never seen in training (zero-day test)
    split_seed: int = 0


@dataclass
class EnvConfig:
    # topology: subnet 0 = users (entry), 1 = servers, 2 = critical
    subnet_sizes: Tuple[int, ...] = (8, 5, 2)
    subnet_names: Tuple[str, ...] = ("user", "server", "critical")
    subnet_criticality: Tuple[float, ...] = (1.0, 2.0, 4.0)
    # platform probabilities per subnet, order = PLATFORMS
    subnet_platform_probs: Tuple[Tuple[float, ...], ...] = (
        (0.70, 0.05, 0.25),
        (0.45, 0.55, 0.00),
        (0.50, 0.50, 0.00),
    )
    links_per_lower_host: Tuple[int, int] = (1, 2)   # each host links to 1-2 hosts of the next subnet
    horizon: int = 60

    # Difficulty values below were tuned on 2026-12-12 on VALIDATION episodes only (training actors,
    # validation seeds); see README section 11. The first draft (p_success 0.65, efficacy 0.85,
    # budget 12, p_detect 0.45, 1 attempt/step, instant cheap restore) let a fixed playbook stop
    # every attack, leaving nothing to learn.

    # attacker
    p_success: float = 0.75
    mitigation_efficacy: float = 0.60    # success prob multiplied by (1 - efficacy) if mitigated
    p_off_profile: float = 0.25          # attacker uses a technique outside its known profile
    p_random_host: float = 0.20          # attacker works on a random owned host, not the most advanced
    attacker_actions_per_step: int = 2   # attempts the attacker makes per defender step

    # observation noise
    p_detect: float = 0.30
    p_detect_monitored: float = 0.90
    p_false_alert: float = 0.15

    # defender budgets and safety rules
    mitigation_budget: int = 6
    monitor_budget: int = 5
    max_isolated_fraction: float = 0.30  # business continuity: never isolate more than 30% of hosts
    allow_isolate_critical: bool = False  # critical servers may be restored, never isolated
    restore_steps: int = 6               # steps a restored (re-imaged) host stays offline; 0 = instant
    restore_budget: Optional[int] = None  # max restores per episode; None = unlimited (the default for all
                                          # main results). Used by analysis_actor_value.py's "scarce" setting.
    attacker_evade: float = 0.0           # adaptive attacker (results/README.md 6i): techniques mitigated in the
                                          # target subnet get weight (1 - attacker_evade). 0 = the scripted
                                          # attacker of all other results (bit-identical); 1 = avoids every
                                          # deployed mitigation whenever an alternative exists.

    # reward weights (sum to 1 so that every non-terminal step is in [-1, 0])
    disruption_by_criticality: bool = True   # out-of-service hosts weighted like compromise (critical = 4x user)
    w_compromise: float = 0.70
    w_disruption: float = 0.20
    w_action_cost: float = 0.10
    cost_mitigation: float = 1.0
    cost_isolate: float = 0.3
    cost_restore: float = 0.5
    cost_monitor: float = 0.2
    # compromise weight of a host by stage (stages 0..5)
    stage_compromise: Tuple[float, ...] = (0.0, 0.5, 0.5, 0.5, 1.0, 1.0)

    # belief (defender's actor inference)
    belief_epsilon: float = 0.25         # P(alert not explained by the actor's profile)
    belief_prior_unknown: float = 0.20

    # observation feature mode: full | no_embeddings | no_kg | oracle_actor
    features: str = "full"

    @property
    def num_hosts(self) -> int:
        return int(sum(self.subnet_sizes))

    @property
    def num_subnets(self) -> int:
        return len(self.subnet_sizes)

    def to_dict(self) -> Dict:
        return asdict(self)


FEATURE_MODES = ("full", "no_embeddings", "no_kg", "oracle_actor")


@dataclass
class TrainConfig:
    total_steps: int = 150_000
    learning_starts: int = 2_000
    batch_size: int = 128
    gamma: float = 0.97
    lr: float = 5e-4
    hidden: Tuple[int, ...] = (256, 256)
    replay_size: int = 100_000
    target_sync_every: int = 1_000
    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_decay_fraction: float = 0.6
    grad_clip: float = 10.0
    eval_every: int = 10_000
    eval_episodes: int = 30
    train_every: int = 1

    def to_dict(self) -> Dict:
        return asdict(self)
