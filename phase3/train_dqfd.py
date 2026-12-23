"""
train_dqfd.py - Double DQN started from demonstrations (DQfD-style), as a fix for the
negative result of train.py (see results/README.md, sections 5-6).

Why: plain DDQN learned from scratch stayed close to random (-0.52 per step vs. -0.14 for
the greedy playbook). Here the agent first copies a working policy and RL then has to
improve on it.

How (one seed):
  1. Demonstrations: the `greedy_coverage` playbook (the teacher) plays N episodes on
     TRAINING actors with training seeds. Its transitions are kept in a separate demo buffer
     that is never overwritten.
  2. Pre-training on the demo buffer only:
        loss = TD loss (masked Double DQN, same as ddqn.py)
             + lambda * large-margin loss:  max_{valid a} [Q(s,a) + margin*(a != a_E)] - Q(s,a_E)
     The margin term makes the teacher's action the greedy one; the TD term gives the Q values
     a meaning, so step 3 can improve on the teacher.
  3. Fine-tuning: the agent acts (small epsilon) and stores its own transitions. Each update uses
     a batch from its own replay plus a slice of demo samples; the margin loss is applied only to
     the demo samples.
  4. The checkpoint with the best validation return is kept, the pre-trained (step 0) checkpoint
     included. So the result honestly shows whether fine-tuning beat plain copying.

Seeds: training episodes use [0, 10**12) as in train.py; validation uses the same seeds as
train.py (10**12 + seed*10_000 + i). The final evaluation seeds (2*10**12 + i) and the held-out
actors are not used here. The reward is unchanged.

Usage:
    python train_dqfd.py --features full --seed 0 --run-name dqfd_full
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import config as C
from baselines import make_baseline
from ddqn import NEG_INF, DDQNAgent, Replay, masked_argmax, save_policy
from env import CyberDefenseEnv
from kg_adapter import load_catalog
from train import TRAIN_SEED_MAX, VAL_SEED_BASE, run_episode, validate


@dataclass
class DQfDConfig:
    demo_episodes: int = 400
    pretrain_updates: int = 15_000
    finetune_steps: int = 100_000
    margin: float = 0.8
    lam: float = 1.0                  # weight of the margin loss
    demo_fraction: float = 0.25       # share of each fine-tuning batch drawn from demonstrations
    eps_start: float = 0.05
    eps_end: float = 0.01
    weight_decay: float = 1e-5
    val_episodes: int = 60
    eval_every: int = 10_000


class DemoBuffer(Replay):
    """Replay that also stores the mask of the CURRENT state (needed for the margin max)."""

    def __init__(self, capacity, obs_dim, n_actions):
        super().__init__(capacity, obs_dim, n_actions)
        self.cmask = np.zeros((capacity, n_actions), dtype=bool)

    def add_demo(self, o, a, r, no, term, cmask, nmask):
        self.cmask[self.i] = cmask
        self.add(o, a, r, no, term, nmask)

    def sample(self, batch, rng):
        idx = rng.integers(0, self.n, size=batch)
        return {"obs": torch.from_numpy(self.obs[idx]), "act": torch.from_numpy(self.act[idx]),
                "rew": torch.from_numpy(self.rew[idx]), "nobs": torch.from_numpy(self.nobs[idx]),
                "term": torch.from_numpy(self.term[idx]), "nmask": torch.from_numpy(self.nmask[idx]),
                "cmask": torch.from_numpy(self.cmask[idx])}


def margin_loss(q: torch.Tensor, a_e: torch.Tensor, cmask: torch.Tensor, margin: float) -> torch.Tensor:
    """Large-margin imitation loss over VALID actions only."""
    bonus = torch.full_like(q, margin)
    bonus.scatter_(1, a_e[:, None], 0.0)
    best = (q + bonus).masked_fill(~cmask, NEG_INF).max(1).values
    return (best - q.gather(1, a_e[:, None])[:, 0]).mean()


def dqfd_update(agent: DDQNAgent, own: dict | None, demo: dict, dcfg: DQfDConfig) -> dict:
    keys = ("obs", "act", "rew", "nobs", "term", "nmask")
    b = demo if own is None else {k: torch.cat([own[k], demo[k]]) for k in keys}
    y = agent.td_target(b)
    q_all = agent.q(b["obs"])
    td = F.smooth_l1_loss(q_all.gather(1, b["act"][:, None])[:, 0], y)
    nd = demo["obs"].shape[0]
    jm = margin_loss(q_all[-nd:], demo["act"], demo["cmask"], dcfg.margin)
    loss = td + dcfg.lam * jm
    agent.opt.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(agent.q.parameters(), agent.cfg.grad_clip)
    agent.opt.step()
    return {"td": float(td.item()), "margin": float(jm.item())}


def collect_demos(env: CyberDefenseEnv, teacher_name: str, n_episodes: int, rng) -> tuple:
    buf = DemoBuffer(n_episodes * env.cfg.horizon, env.obs_dim, env.n_actions)
    rets, breaches = [], []
    for _ in range(n_episodes):
        teacher = make_baseline(teacher_name)
        obs, _ = env.reset(seed=int(rng.integers(TRAIN_SEED_MAX)))
        teacher.reset(env)
        ret = 0.0
        while True:
            cmask = env.action_mask()
            a = int(teacher.act(env, obs, cmask))
            nobs, r, term, trunc, _ = env.step(a)
            buf.add_demo(obs, a, r, nobs, float(term), cmask, env.action_mask())
            ret += r
            obs = nobs
            if term or trunc:
                break
        rets.append(ret)
        breaches.append(bool(env.breached))
    return buf, {"episodes": n_episodes, "transitions": buf.n,
                 "mean_return": float(np.mean(rets)), "breach_rate": float(np.mean(breaches))}


def teacher_validation(env: CyberDefenseEnv, teacher_name: str, seeds) -> dict:
    eps = []
    for s in seeds:
        t = make_baseline(teacher_name)
        holder = {}

        def choose(obs, mask, t=t):
            if "reset" not in holder:
                t.reset(env)
                holder["reset"] = True
            return t.act(env, obs, mask)
        eps.append(run_episode(env, choose, s))
    return {"mean_return": float(np.mean([e["return"] for e in eps])),
            "breach_rate": float(np.mean([e["breach"] for e in eps])),
            "invalid_actions": int(sum(e["invalid_actions"] for e in eps))}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--features", default="full", choices=C.FEATURE_MODES)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--run-name", default=None)
    p.add_argument("--teacher", default="greedy_coverage")
    p.add_argument("--finetune-steps", type=int, default=None)
    p.add_argument("--threads", type=int, default=4)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    dcfg = DQfDConfig()
    if a.finetune_steps is not None:
        dcfg.finetune_steps = a.finetune_steps
    run = a.run_name or f"dqfd_{a.features}"
    out = os.path.join(C.RUNS_DIR, run, f"seed{a.seed}")
    os.makedirs(out, exist_ok=True)

    cat = load_catalog()
    env_cfg = C.EnvConfig(features=a.features)
    tcfg = C.TrainConfig()
    env = CyberDefenseEnv(cat, env_cfg, actor_pool=cat.train_actors, known_actors=cat.train_actors)
    val_env = CyberDefenseEnv(cat, env_cfg, actor_pool=cat.train_actors, known_actors=cat.train_actors)
    val_seeds = [VAL_SEED_BASE + a.seed * 10_000 + i for i in range(dcfg.val_episodes)]
    agent = DDQNAgent(env.obs_dim, env.n_actions, tcfg, a.seed)
    agent.opt = torch.optim.Adam(agent.q.parameters(), lr=tcfg.lr, weight_decay=dcfg.weight_decay)
    rng_ep = np.random.default_rng([a.seed, 1])
    rng_explore = np.random.default_rng([a.seed, 2])
    rng_replay = np.random.default_rng([a.seed, 3])
    rng_demo = np.random.default_rng([a.seed, 4])
    t0 = time.time()

    def log(msg):
        print(f"[{time.time() - t0:7.1f}s] {msg}", flush=True)

    # reference: the teacher on the SAME validation episodes
    teacher_val = teacher_validation(val_env, a.teacher, val_seeds)
    log(f"teacher {a.teacher} on validation: return {teacher_val['mean_return']:.2f} "
        f"breach {teacher_val['breach_rate']:.2f}")

    # 1. demonstrations
    demo, demo_stats = collect_demos(env, a.teacher, dcfg.demo_episodes, rng_demo)
    log(f"demos: {demo_stats}")

    # 2. pre-training
    curve, pre_losses = [], []
    for u in range(1, dcfg.pretrain_updates + 1):
        pre_losses.append(dqfd_update(agent, None, demo.sample(tcfg.batch_size, rng_replay), dcfg))
        if u % tcfg.target_sync_every == 0:
            agent.sync_target()
        if u % 5000 == 0:
            log(f"pretrain {u}: td {np.mean([l['td'] for l in pre_losses[-1000:]]):.4f} "
                f"margin {np.mean([l['margin'] for l in pre_losses[-1000:]]):.4f}")
    agent.sync_target()
    v = validate(agent, val_env, val_seeds)
    curve.append({"phase": "pretrained", "step": 0, **v, "elapsed_s": round(time.time() - t0, 1)})
    log(f"after pre-training: val return {v['mean_return']:.2f} breach {v['breach_rate']:.2f} "
        f"invalid {v['invalid_actions']}")
    best = {"mean_return": v["mean_return"], "breach_rate": v["breach_rate"], "step": 0}
    best_sd = agent.state_dict()

    # 3. fine-tuning
    replay = Replay(tcfg.replay_size, env.obs_dim, env.n_actions)
    n_demo = max(1, int(round(dcfg.demo_fraction * tcfg.batch_size)))
    n_own = tcfg.batch_size - n_demo
    obs, _ = env.reset(seed=int(rng_ep.integers(TRAIN_SEED_MAX)))
    ep_ret, ep_returns, ft_losses = 0.0, [], []
    for step in range(1, dcfg.finetune_steps + 1):
        eps = dcfg.eps_start + (dcfg.eps_end - dcfg.eps_start) * step / dcfg.finetune_steps
        mask = env.action_mask()
        act = agent.act(obs, mask, eps, rng_explore)
        nobs, r, term, trunc, _ = env.step(act)
        replay.add(obs, act, r, nobs, float(term), env.action_mask())
        ep_ret += r
        obs = nobs
        if term or trunc:
            ep_returns.append(ep_ret)
            ep_ret = 0.0
            obs, _ = env.reset(seed=int(rng_ep.integers(TRAIN_SEED_MAX)))
        if replay.n >= n_own and step % tcfg.train_every == 0:
            ft_losses.append(dqfd_update(agent, replay.sample(n_own, rng_replay),
                                         demo.sample(n_demo, rng_replay), dcfg))
        if step % tcfg.target_sync_every == 0:
            agent.sync_target()
        if step % dcfg.eval_every == 0 or step == dcfg.finetune_steps:
            v = validate(agent, val_env, val_seeds)
            point = {"phase": "finetune", "step": step, "eps": eps, **v,
                     "train_return_last20": float(np.mean(ep_returns[-20:])) if ep_returns else None,
                     "td_last1000": float(np.mean([l["td"] for l in ft_losses[-1000:]])) if ft_losses else None,
                     "margin_last1000": float(np.mean([l["margin"] for l in ft_losses[-1000:]])) if ft_losses else None,
                     "elapsed_s": round(time.time() - t0, 1)}
            curve.append(point)
            if v["mean_return"] > best["mean_return"]:
                best = {"mean_return": v["mean_return"], "breach_rate": v["breach_rate"], "step": step}
                best_sd = agent.state_dict()
            log(f"finetune {step:>7}: val return {v['mean_return']:.2f} breach {v['breach_rate']:.2f} "
                f"invalid {v['invalid_actions']} train(last20) {point['train_return_last20']}")

    agent.load_state_dict(best_sd)
    result = {"seed": a.seed, "features": a.features, "teacher": a.teacher,
              "teacher_validation": teacher_val, "demos": demo_stats, "best": best, "curve": curve,
              "val_seeds": [val_seeds[0], val_seeds[-1]], "dqfd_config": asdict(dcfg),
              "env_config": env_cfg.to_dict(), "train_config": tcfg.to_dict(),
              "catalog_inputs": {k: cat.meta.get(k) for k in ("snapshot_sha256", "attack_sha256", "embeddings")},
              "env": {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__},
              "minutes": round((time.time() - t0) / 60, 1)}
    save_policy(os.path.join(out, "policy.pt"), agent,
                {"env_config": env_cfg.to_dict(), "seed": a.seed, "best": best,
                 "snapshot_sha256": cat.meta.get("snapshot_sha256")})
    with open(os.path.join(out, "train_log.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    log(f"best: {best} (teacher {teacher_val['mean_return']:.2f}); wrote {out}")


if __name__ == "__main__":
    main()
