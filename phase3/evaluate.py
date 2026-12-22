"""
evaluate.py - paired evaluation of every defender on TRAINING actors and HELD-OUT actors.

Every policy plays exactly the same episodes (same seeds, same actor per episode),
so differences are paired. Episode seeds are disjoint from training and validation.

  baselines: noop, random_valid, greedy_coverage, belief_greedy
  DDQN runs: every runs/<run>/seed*/policy.pt for the names given with --runs

Writes results/eval_<set>.json (per-policy metrics; DDQN as mean +/- std over
seeds) and results/traces/<policy>_<set>.jsonl (step-by-step decisions with the
knowledge-graph node ids involved, for Phase 4).

Usage:
    python evaluate.py --runs full no_embeddings no_kg oracle_actor --episodes 200
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
from typing import Dict, List, Optional

import numpy as np

import config as C
from baselines import make_baseline
from ddqn import load_policy
from env import CyberDefenseEnv
from kg_adapter import ThreatCatalog, load_catalog
from train import run_episode

EVAL_SEED_BASE = 2 * 10 ** 12
METRICS = ("return", "normalized_return", "breach", "mean_compromise", "mean_disruption", "invalid_actions")


def episode_plan(pool: List[int], n: int) -> List[Dict]:
    """Deterministic, balanced: episode i uses actor pool[i % len(pool)] and seed EVAL_SEED_BASE + i."""
    return [{"seed": EVAL_SEED_BASE + i, "actor": pool[i % len(pool)]} for i in range(n)]


def make_env(cat: ThreatCatalog, features: str, pool: List[int]) -> CyberDefenseEnv:
    return CyberDefenseEnv(cat, C.EnvConfig(features=features), actor_pool=pool, known_actors=cat.train_actors)


def play(env: CyberDefenseEnv, policy_fn, plan: List[Dict], reset_fn=None) -> List[Dict]:
    out = []
    for ep in plan:
        if reset_fn:
            reset_fn()
        out.append(run_episode(env, policy_fn, ep["seed"], ep["actor"]))
    return out


def aggregate(episodes: List[Dict]) -> Dict:
    agg = {}
    for m in METRICS:
        v = np.array([float(e[m]) for e in episodes])
        agg[m] = {"mean": float(v.mean()), "std": float(v.std()), "n": int(len(v))}
    kinds: Dict[str, int] = {}
    for e in episodes:
        for k, c in e["action_counts"].items():
            kinds[k] = kinds.get(k, 0) + c
    total = max(1, sum(kinds.values()))
    agg["action_share"] = {k: c / total for k, c in sorted(kinds.items())}
    return agg


def paired_test(a: np.ndarray, b: np.ndarray) -> Dict:
    """Paired t-test of a - b (per episode). p from scipy if available, else normal approximation."""
    d = a - b
    n = len(d)
    sd = d.std(ddof=1) if n > 1 else 0.0
    if sd > 0:
        t = float(d.mean() / (sd / math.sqrt(n)))
    else:
        t = 0.0 if d.mean() == 0 else math.copysign(float("inf"), float(d.mean()))
    try:
        from scipy import stats
        p = float(stats.ttest_rel(a, b).pvalue)
    except Exception:
        p = float(math.erfc(abs(t) / math.sqrt(2))) if math.isfinite(t) else 0.0
    return {"mean_diff": float(d.mean()), "t": t, "p": p, "n": n}


def write_trace(path: str, env: CyberDefenseEnv, policy_fn, plan: List[Dict], q_fn=None) -> None:
    """Step-by-step decisions for the first episodes of `plan` (Phase 4 input)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for ep_no, ep in enumerate(plan):
            obs, info0 = env.reset(seed=ep["seed"], options={"actor": ep["actor"]})
            while True:
                mask = env.action_mask()
                a = int(policy_fn(obs, mask))
                rec = {"episode": ep_no, "seed": ep["seed"], "t": env.t,
                       "valid_actions": int(mask.sum()),
                       "belief_top": env.belief.top_actors(3),
                       "p_unknown": env.belief.p_unknown(),
                       "chosen": env.describe_action(a)}
                if q_fn is not None:
                    q = q_fn(obs).copy()
                    q[~mask] = -np.inf
                    top = np.argsort(-q)[:3]
                    rec["top_q"] = [{"action": env.describe_action(int(i)), "q": float(q[i])} for i in top]
                rel = env.belief.mitigation_relevance()
                rec["top_relevant_mitigations"] = [{"node_id": env.cat.mit_ids[m], "name": env.cat.mit_names[m],
                                                    "relevance": float(rel[m])} for m in np.argsort(-rel)[:3]]
                obs, r, term, trunc, info = env.step(a)
                rec.update({"reward": r, "alerts": info["alerts"],
                            # ground truth below is for the explanation layer / analysis, not the agent
                            "truth": {"actor": env.cat.actor_names[info0["actor"]],
                                      "actor_node_id": env.cat.actor_ids[info0["actor"]],
                                      "actor_heldout": info0["actor_heldout"],
                                      "event": info["event"], "event_technique_id": info["event_technique_id"],
                                      "compromised_hosts": info["compromised_hosts"]}})
                f.write(json.dumps(rec) + "\n")
                if term or trunc:
                    break


def evaluate_set(cat: ThreatCatalog, set_name: str, pool: List[int], runs: List[str],
                 n_episodes: int, n_traces: int) -> Dict:
    plan = episode_plan(pool, n_episodes)
    results: Dict[str, Dict] = {}
    per_episode: Dict[str, np.ndarray] = {}

    for name in ("noop", "random_valid", "greedy_coverage", "belief_greedy"):
        env = make_env(cat, "full", pool)
        pol = make_baseline(name, seed=0)
        eps = play(env, lambda o, m, p=pol, e=env: p.act(e, o, m), plan,
                   reset_fn=(lambda: pol.__init__(0)) if name == "random_valid" else None)
        results[name] = {"kind": "baseline", **aggregate(eps)}
        per_episode[name] = np.array([e["return"] for e in eps])
        if name == "belief_greedy" and n_traces:
            write_trace(os.path.join(C.RESULTS_DIR, "traces", f"{name}_{set_name}.jsonl"),
                        env, lambda o, m, p=pol, e=env: p.act(e, o, m), plan[:n_traces])
        print(f"[{set_name}] {name:<16} return {results[name]['return']['mean']:8.2f}  "
              f"breach {results[name]['breach']['mean']:.2f}")

    for run in runs:
        paths = sorted(glob.glob(os.path.join(C.RUNS_DIR, run, "seed*", "policy.pt")))
        if not paths:
            raise FileNotFoundError(f"no trained policies under runs/{run}/seed*/policy.pt")
        seed_aggs, seed_returns = [], []
        for i, path in enumerate(paths):
            agent, ck = load_policy(path)
            feats = ck["env_config"]["features"]
            env = make_env(cat, feats, pool)
            if (agent.obs_dim, agent.n_actions) != (env.obs_dim, env.n_actions):
                raise RuntimeError(f"{path}: policy shape {(agent.obs_dim, agent.n_actions)} != env "
                                   f"{(env.obs_dim, env.n_actions)}; catalog or config changed since training")
            eps = play(env, agent.greedy, plan)
            seed_aggs.append(aggregate(eps))
            seed_returns.append(np.array([e["return"] for e in eps]))
            if i == 0 and n_traces:
                write_trace(os.path.join(C.RESULTS_DIR, "traces", f"ddqn_{run}_{set_name}.jsonl"),
                            env, agent.greedy, plan[:n_traces], q_fn=agent.q_values)
        # relative to phase3/ with forward slashes, so result files carry no machine-specific paths
        rel = [os.path.relpath(p, C.HERE).replace(os.sep, "/") for p in paths]
        entry = {"kind": "ddqn", "features": feats, "seeds": len(paths), "policy_files": rel}
        for m in METRICS:
            means = [a[m]["mean"] for a in seed_aggs]
            entry[m] = {"mean": float(np.mean(means)), "std_over_seeds": float(np.std(means)), "per_seed": means}
        entry["action_share_seed0"] = seed_aggs[0]["action_share"]
        results[f"ddqn_{run}"] = entry
        per_episode[f"ddqn_{run}"] = np.mean(seed_returns, axis=0)     # seed-averaged, still paired by episode
        print(f"[{set_name}] ddqn_{run:<11} return {entry['return']['mean']:8.2f} +/- "
              f"{entry['return']['std_over_seeds']:.2f}  breach {entry['breach']['mean']:.2f}")

    comparisons = {}
    for name in per_episode:
        if name.startswith("ddqn_"):
            for base in ("belief_greedy", "greedy_coverage"):
                comparisons[f"{name}_vs_{base}"] = paired_test(per_episode[name], per_episode[base])
    if "ddqn_full" in per_episode:
        for other in ("ddqn_no_kg", "ddqn_no_embeddings"):
            if other in per_episode:
                comparisons[f"ddqn_full_vs_{other}"] = paired_test(per_episode["ddqn_full"], per_episode[other])
    return {"set": set_name, "actors": len(pool), "episodes": n_episodes,
            "seed_base": EVAL_SEED_BASE, "results": results, "paired_tests_on_return": comparisons,
            "catalog_inputs": {k: cat.meta.get(k) for k in ("snapshot_sha256", "attack_sha256", "embeddings")}}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", nargs="*", default=[])
    p.add_argument("--episodes", type=int, default=200)
    p.add_argument("--traces", type=int, default=5)
    p.add_argument("--sets", nargs="+", default=["train_actors", "heldout_actors"],
                   choices=["train_actors", "heldout_actors"])
    a = p.parse_args()
    cat = load_catalog()
    os.makedirs(C.RESULTS_DIR, exist_ok=True)
    for s in a.sets:
        pool = cat.train_actors if s == "train_actors" else cat.heldout_actors
        res = evaluate_set(cat, s, pool, a.runs, a.episodes, a.traces)
        path = os.path.join(C.RESULTS_DIR, f"eval_{s}.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
