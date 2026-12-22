"""
make_traces.py - step-by-step decision traces of the FINAL Phase 3 defenders, the input for Phase 4
(explanations). One JSON line per step: the chosen action (with ATT&CK mitigation name and TKG node id),
the kill-chain attribution belief (top groups with TKG node ids, P(unknown)), the alerts (ATT&CK technique
ids), the attacker's event (logged for evaluation only; the defender never sees it) and the reward.

Defenders traced (held-out and training actors, `--episodes` each, test seeds 2*10**12 + i):
    harden_2u1s_killchain   scarce setting  (best rule-based defender, uses kill-chain attribution; 6g)
    harden_ahead_killchain  scarce setting  (attribution-driven harden-ahead; 6g)
    learned_main_kg         main setting    (learned schedule, seed 0 of runs/main_kg; 6f) - if trained

Usage:  python make_traces.py [--episodes 5]
Writes results/traces_final/<defender>_<actor set>.jsonl
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np

import config as C
from analysis_actor_value import SETTINGS
from attribution import KillChainBelief
from baselines import make_baseline
from ddqn import load_policy
from env import CyberDefenseEnv
from evaluate import episode_plan
from kg_adapter import load_catalog
from schedule_env import MACRO_NAMES, make_schedule_env


def top_groups(cat, kcb, known, tp, k=3):
    p = kcb.posterior(tp)
    order = np.argsort(-p)[:k]
    out = []
    for i in order:
        if i == len(known):
            out.append({"group": "unknown (not a known group)", "node_id": None, "p": float(p[i])})
        else:
            a = known[i]
            out.append({"group": cat.actor_names[a], "node_id": cat.actor_ids[a], "p": float(p[i])})
    return out, float(p[-1])


def trace(path, cat, base_env, act_fn, plan, macro_env=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    kcb = KillChainBelief(cat, base_env.known_actors, base_env.tech_masks)
    with open(path, "w", encoding="utf-8") as f:
        for ep_no, ep in enumerate(plan):
            env = macro_env if macro_env is not None else base_env
            obs, info0 = env.reset(seed=ep["seed"], options={"actor": ep["actor"]})
            while True:
                mask = env.action_mask()
                a = int(act_fn(env, obs, mask))
                prim = macro_env.primitive(a) if macro_env is not None else a
                groups, p_unk = top_groups(cat, kcb, base_env.known_actors, base_env.seen_tp_count)
                rec = {"episode": ep_no, "seed": ep["seed"], "t": base_env.t,
                       "decision": {"macro": MACRO_NAMES[a] if macro_env is not None else None,
                                    **base_env.describe_action(prim)},
                       "attribution_before_decision": {"top_groups": groups, "p_unknown": p_unk,
                                                       "alerts_seen": int(base_env.seen_tech_count.sum())},
                       "mitigations_deployed": int(base_env.net.mitigated.sum())}
                obs, r, term, trunc, info = env.step(a)
                rec.update({"reward": float(r),
                            "alerts": [{"technique_id": al["technique_id"],
                                        "technique": cat.tech_names[al["technique"]], "host": al["host"]}
                                       for al in info["alerts"]],
                            "attacker_event_for_evaluation_only": info["event"],
                            "true_actor_for_evaluation_only": {"name": info0["actor_name"],
                                                               "heldout": info0["actor_heldout"]},
                            "breach": bool(info["breach"])})
                f.write(json.dumps(rec) + "\n")
                if term or trunc:
                    break


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--episodes", type=int, default=5)
    a = p.parse_args()
    cat = load_catalog()
    out_dir = os.path.join(C.RESULTS_DIR, "traces_final")
    for set_name, pool in (("heldout_actors", cat.heldout_actors), ("train_actors", cat.train_actors)):
        plan = episode_plan(pool, a.episodes)
        for name in ("harden_2u1s_killchain", "harden_ahead_killchain"):
            env = CyberDefenseEnv(cat, SETTINGS["scarce"], actor_pool=pool, known_actors=cat.train_actors)
            pol = make_baseline(name)
            trace(os.path.join(out_dir, f"{name}_{set_name}.jsonl"), cat, env,
                  lambda e, o, m, q=pol: q.act(e, o, m), plan)
        pth = os.path.join(C.RUNS_DIR, "main_kg", "seed0", "policy.pt")
        if os.path.exists(pth):
            agent, _ = load_policy(pth)
            senv = make_schedule_env(cat, SETTINGS["current"], pool, use_kg=True)
            trace(os.path.join(out_dir, f"learned_main_kg_{set_name}.jsonl"), cat, senv.base,
                  lambda e, o, m: agent.greedy(o, m), plan, macro_env=senv)
    print(f"wrote traces to {out_dir}")


if __name__ == "__main__":
    main()
