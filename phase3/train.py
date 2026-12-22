"""
train.py - train the masked Double DQN defender, one model per seed.

Training episodes use TRAINING actors only. Every `eval_every` steps the greedy
policy is scored on a fixed set of validation episodes (training actors, seeds
disjoint from training and from the final evaluation in evaluate.py); the
checkpoint with the best validation return is kept. Held-out actors are never
touched here.

Usage:
    python train.py --features full --seeds 0 1 2 3 4 --run-name full
    python train.py --features full --seeds 0 --run-name smoke --total-steps 5000   # quick check
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import time
from typing import Dict, List, Optional

import numpy as np
import torch

import config as C
from ddqn import DDQNAgent, Replay, save_policy
from env import CyberDefenseEnv
from kg_adapter import ThreatCatalog, load_catalog

VAL_SEED_BASE = 10 ** 12          # validation episodes: VAL_SEED_BASE + seed * 10_000 + i
TRAIN_SEED_MAX = 10 ** 12         # training episode seeds are drawn from [0, TRAIN_SEED_MAX)


def run_episode(env: CyberDefenseEnv, choose, seed: int, actor: Optional[int] = None) -> Dict:
    """Play one episode with choose(obs, mask) -> action. Returns summary metrics."""
    obs, info = env.reset(seed=seed, options=None if actor is None else {"actor": actor})
    total, steps, comp, disr = 0.0, 0, 0.0, 0.0
    kinds: Dict[str, int] = {}
    invalid = 0
    while True:
        mask = env.action_mask()
        a = int(choose(obs, mask))
        if not mask[a]:
            invalid += 1
            a = 0
        k = env.action_kind(a)
        kinds[k] = kinds.get(k, 0) + 1
        obs, r, term, trunc, step_info = env.step(a)
        total += r
        steps += 1
        comp += step_info["compromise"]
        disr += step_info["disruption"]
        if term or trunc:
            break
    return {"return": total, "normalized_return": total / env.cfg.horizon, "breach": bool(env.breached),
            "steps": steps, "mean_compromise": comp / steps, "mean_disruption": disr / steps,
            "action_counts": kinds, "invalid_actions": invalid, "actor": info["actor"],
            "actor_heldout": info["actor_heldout"]}


def validate(agent: DDQNAgent, env: CyberDefenseEnv, seeds: List[int]) -> Dict:
    eps = [run_episode(env, agent.greedy, s) for s in seeds]
    return {"mean_return": float(np.mean([e["return"] for e in eps])),
            "breach_rate": float(np.mean([e["breach"] for e in eps])),
            "invalid_actions": int(sum(e["invalid_actions"] for e in eps))}


def run_seed(cat: ThreatCatalog, env_cfg: C.EnvConfig, tcfg: C.TrainConfig, seed: int,
             out_dir: Optional[str] = None, verbose: bool = True) -> Dict:
    env = CyberDefenseEnv(cat, env_cfg, actor_pool=cat.train_actors, known_actors=cat.train_actors)
    val_env = CyberDefenseEnv(cat, env_cfg, actor_pool=cat.train_actors, known_actors=cat.train_actors)
    agent = DDQNAgent(env.obs_dim, env.n_actions, tcfg, seed)
    replay = Replay(tcfg.replay_size, env.obs_dim, env.n_actions)
    rng_episodes = np.random.default_rng([seed, 1])     # training episode seeds
    rng_explore = np.random.default_rng([seed, 2])      # epsilon-greedy
    rng_replay = np.random.default_rng([seed, 3])       # minibatches
    val_seeds = [VAL_SEED_BASE + seed * 10_000 + i for i in range(tcfg.eval_episodes)]

    decay_steps = max(1, int(tcfg.eps_decay_fraction * tcfg.total_steps))
    obs, _ = env.reset(seed=int(rng_episodes.integers(TRAIN_SEED_MAX)))
    ep_ret, ep_returns, losses, curve = 0.0, [], [], []
    best = {"mean_return": -float("inf"), "step": 0}
    best_sd = agent.state_dict()
    t0 = time.time()
    for step in range(1, tcfg.total_steps + 1):
        eps = max(tcfg.eps_end, tcfg.eps_start - (tcfg.eps_start - tcfg.eps_end) * step / decay_steps)
        mask = env.action_mask()
        a = agent.act(obs, mask, eps, rng_explore)
        nobs, r, term, trunc, _ = env.step(a)
        replay.add(obs, a, r, nobs, float(term), env.action_mask())
        ep_ret += r
        obs = nobs
        if term or trunc:
            ep_returns.append(ep_ret)
            ep_ret = 0.0
            obs, _ = env.reset(seed=int(rng_episodes.integers(TRAIN_SEED_MAX)))
        if step >= tcfg.learning_starts and step % tcfg.train_every == 0:
            losses.append(agent.update(replay.sample(tcfg.batch_size, rng_replay)))
        if step % tcfg.target_sync_every == 0:
            agent.sync_target()
        if step % tcfg.eval_every == 0 or step == tcfg.total_steps:
            v = validate(agent, val_env, val_seeds)
            point = {"step": step, "eps": eps, **v,
                     "train_return_last20": float(np.mean(ep_returns[-20:])) if ep_returns else None,
                     "loss_last1000": float(np.mean(losses[-1000:])) if losses else None,
                     "elapsed_s": round(time.time() - t0, 1)}
            curve.append(point)
            if v["mean_return"] > best["mean_return"]:
                best = {"mean_return": v["mean_return"], "breach_rate": v["breach_rate"], "step": step}
                best_sd = agent.state_dict()
            if verbose:
                print(f"[seed {seed}] step {step:>7}  eps {eps:.2f}  val return {v['mean_return']:8.2f}  "
                      f"breach {v['breach_rate']:.2f}  invalid {v['invalid_actions']}  "
                      f"loss {point['loss_last1000'] if point['loss_last1000'] is not None else float('nan'):.4f}")
    agent.load_state_dict(best_sd)
    log = {"seed": seed, "best": best, "curve": curve, "episodes": len(ep_returns),
           "obs_dim": env.obs_dim, "n_actions": env.n_actions,
           "env_config": env_cfg.to_dict(), "train_config": tcfg.to_dict(),
           "catalog": {k: v for k, v in cat.summary().items() if k != "meta"},
           "catalog_inputs": {k: cat.meta.get(k) for k in ("snapshot_sha256", "attack_sha256", "embeddings")},
           "env": {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__}}
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        save_policy(os.path.join(out_dir, "policy.pt"), agent,
                    {"env_config": env_cfg.to_dict(), "seed": seed, "best": best,
                     "snapshot_sha256": cat.meta.get("snapshot_sha256")})
        with open(os.path.join(out_dir, "train_log.json"), "w", encoding="utf-8") as f:
            json.dump(log, f, indent=2)
    return log


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--features", default="full", choices=C.FEATURE_MODES)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--run-name", default=None)
    p.add_argument("--total-steps", type=int, default=None)
    p.add_argument("--threads", type=int, default=2)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    run = a.run_name or a.features
    cat = load_catalog()
    env_cfg = C.EnvConfig(features=a.features)
    tcfg = C.TrainConfig()
    if a.total_steps:
        tcfg.total_steps = a.total_steps
        tcfg.eval_every = max(1, min(tcfg.eval_every, a.total_steps // 5))
        tcfg.learning_starts = min(tcfg.learning_starts, a.total_steps // 5)
    out = os.path.join(C.RUNS_DIR, run)
    logs = [run_seed(cat, env_cfg, tcfg, s, os.path.join(out, f"seed{s}")) for s in a.seeds]
    summary = {"run_name": run, "features": a.features, "seeds": a.seeds,
               "best_val_return": [l["best"]["mean_return"] for l in logs],
               "best_val_return_mean": float(np.mean([l["best"]["mean_return"] for l in logs])),
               "best_val_return_std": float(np.std([l["best"]["mean_return"] for l in logs]))}
    with open(os.path.join(out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
