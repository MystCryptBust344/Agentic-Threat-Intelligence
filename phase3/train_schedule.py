"""
train_schedule.py - learn the deployment SCHEDULE (schedule_env.py, 9 macro actions) with a
masked Double DQN, either from scratch or started from demonstrations (DQfD, as train_dqfd.py).

Setting: 'scarce' (analysis_actor_value.SETTINGS). Training uses TRAINING actors and training
seeds; checkpoints are chosen on validation episodes (training actors, validation seeds), never
on the test seeds or held-out actors.

Demonstrations come from the best attribution-free rule, harden_2u1c, for BOTH the kg and the
no_kg variant, so the ablation is clean: if the kg variant ends up better, RL found a way to
use attribution that it was never shown.

Usage:
    python train_schedule.py --method dqfd --kg --seed 0 --run-name sched_dqfd_kg
    python train_schedule.py --method scratch --no-kg --seed 0 --run-name sched_scratch_nokg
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

import config as C
from analysis_actor_value import SETTINGS
from ddqn import DDQNAgent, Replay, save_policy
from kg_adapter import load_catalog
from schedule_env import TEACHERS, make_schedule_env
from train import TRAIN_SEED_MAX, VAL_SEED_BASE, run_episode, validate
from train_dqfd import DemoBuffer, dqfd_update


@dataclass
class ScheduleConfig:
    total_steps: int = 100_000
    lr: float = 5e-4
    finetune_lr: float = 1e-4
    eps_start: float = 1.0          # scratch
    eps_end: float = 0.05
    eps_decay_fraction: float = 0.5
    ft_eps_start: float = 0.10      # dqfd fine-tuning
    ft_eps_end: float = 0.02
    teacher: str = "harden_2u1c"
    demo_episodes: int = 400
    pretrain_updates: int = 10_000
    margin: float = 0.8
    lam: float = 1.0
    demo_fraction: float = 0.25
    val_episodes: int = 60
    eval_every: int = 10_000


def teacher_val(env, name, seeds):
    t = TEACHERS[name]()
    eps = [run_episode(env, lambda o, m: t.act(env, m), s) for s in seeds]
    return {"mean_return": float(np.mean([e["return"] for e in eps])),
            "breach_rate": float(np.mean([e["breach"] for e in eps]))}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--method", choices=("scratch", "dqfd"), required=True)
    kg = p.add_mutually_exclusive_group(required=True)
    kg.add_argument("--kg", dest="kg", action="store_true")
    kg.add_argument("--no-kg", dest="kg", action="store_false")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--run-name", required=True)
    p.add_argument("--total-steps", type=int, default=None)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--setting", choices=tuple(SETTINGS), default="scarce")
    p.add_argument("--teacher", default=None, help="demonstrator (default: harden_2u1c)")
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    scfg = ScheduleConfig()
    if a.teacher:
        scfg.teacher = a.teacher
    if a.total_steps:
        scfg.total_steps = a.total_steps
        scfg.eval_every = max(1, min(scfg.eval_every, a.total_steps // 5))
        scfg.pretrain_updates = min(scfg.pretrain_updates, a.total_steps)
        scfg.demo_episodes = min(scfg.demo_episodes, max(5, a.total_steps // 200))
    out = os.path.join(C.RUNS_DIR, a.run_name, f"seed{a.seed}")
    os.makedirs(out, exist_ok=True)

    cat = load_catalog()
    cfg = SETTINGS[a.setting]
    env = make_schedule_env(cat, cfg, cat.train_actors, use_kg=a.kg)
    val_env = make_schedule_env(cat, cfg, cat.train_actors, use_kg=a.kg)
    val_seeds = [VAL_SEED_BASE + a.seed * 10_000 + i for i in range(scfg.val_episodes)]
    tcfg = C.TrainConfig(lr=scfg.lr)
    agent = DDQNAgent(env.obs_dim, env.n_actions, tcfg, a.seed)
    rng_ep = np.random.default_rng([a.seed, 1])
    rng_explore = np.random.default_rng([a.seed, 2])
    rng_replay = np.random.default_rng([a.seed, 3])
    rng_demo = np.random.default_rng([a.seed, 4])
    t0 = time.time()

    def log(msg):
        print(f"[{time.time() - t0:7.1f}s] {msg}", flush=True)

    refs = {n: teacher_val(val_env, n, val_seeds) for n in TEACHERS if a.kg or n != "harden_ahead_belief"}
    log("validation references: " + ", ".join(f"{n} {r['mean_return']:.2f}/{r['breach_rate']:.2f}" for n, r in refs.items()))

    curve, best = [], {"mean_return": -float("inf"), "step": -1}
    best_sd = agent.state_dict()
    demo, n_demo = None, 0
    if a.method == "dqfd":
        demo = DemoBuffer(scfg.demo_episodes * cfg.horizon, env.obs_dim, env.n_actions)
        teacher = TEACHERS[scfg.teacher]()
        for _ in range(scfg.demo_episodes):
            obs, _ = env.reset(seed=int(rng_demo.integers(TRAIN_SEED_MAX)))
            while True:
                cm = env.action_mask()
                act = teacher.act(env, cm)
                nobs, r, term, trunc, _ = env.step(act)
                demo.add_demo(obs, act, r, nobs, float(term), cm, env.action_mask())
                obs = nobs
                if term or trunc:
                    break
        log(f"demos: {demo.n} transitions from {scfg.teacher}")

        class _D:                       # the DQfD loss settings expected by dqfd_update
            margin, lam = scfg.margin, scfg.lam
        for u in range(1, scfg.pretrain_updates + 1):
            dqfd_update(agent, None, demo.sample(tcfg.batch_size, rng_replay), _D)
            if u % tcfg.target_sync_every == 0:
                agent.sync_target()
        agent.sync_target()
        v = validate(agent, val_env, val_seeds)
        curve.append({"step": 0, "phase": "pretrained", **v})
        best, best_sd = {"mean_return": v["mean_return"], "breach_rate": v["breach_rate"], "step": 0}, agent.state_dict()
        log(f"after pre-training: val {v['mean_return']:.2f} breach {v['breach_rate']:.2f} invalid {v['invalid_actions']}")
        for g in agent.opt.param_groups:
            g["lr"] = scfg.finetune_lr
        n_demo = max(1, int(round(scfg.demo_fraction * tcfg.batch_size)))

    replay = Replay(tcfg.replay_size, env.obs_dim, env.n_actions)
    n_own = tcfg.batch_size - n_demo
    obs, _ = env.reset(seed=int(rng_ep.integers(TRAIN_SEED_MAX)))
    ep_ret, ep_returns = 0.0, []
    decay = max(1, int(scfg.eps_decay_fraction * scfg.total_steps))
    learn_start = tcfg.learning_starts if a.method == "scratch" else n_own
    for step in range(1, scfg.total_steps + 1):
        if a.method == "scratch":
            eps = max(scfg.eps_end, scfg.eps_start - (scfg.eps_start - scfg.eps_end) * step / decay)
        else:
            eps = scfg.ft_eps_start + (scfg.ft_eps_end - scfg.ft_eps_start) * step / scfg.total_steps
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
        if replay.n >= learn_start:
            if demo is None:
                agent.update(replay.sample(tcfg.batch_size, rng_replay))
            else:
                dqfd_update(agent, replay.sample(n_own, rng_replay), demo.sample(n_demo, rng_replay), _D)
        if step % tcfg.target_sync_every == 0:
            agent.sync_target()
        if step % scfg.eval_every == 0 or step == scfg.total_steps:
            v = validate(agent, val_env, val_seeds)
            curve.append({"step": step, "eps": eps, **v,
                          "train_return_last20": float(np.mean(ep_returns[-20:])) if ep_returns else None,
                          "elapsed_s": round(time.time() - t0, 1)})
            if v["mean_return"] > best["mean_return"]:
                best = {"mean_return": v["mean_return"], "breach_rate": v["breach_rate"], "step": step}
                best_sd = agent.state_dict()
            log(f"step {step:>7}: val {v['mean_return']:.2f} breach {v['breach_rate']:.2f} invalid {v['invalid_actions']}")

    agent.load_state_dict(best_sd)
    save_policy(os.path.join(out, "policy.pt"), agent,
                {"env_config": cfg.to_dict(), "seed": a.seed, "best": best, "kg": a.kg, "method": a.method,
                 "setting": a.setting, "teacher": scfg.teacher,
                 "snapshot_sha256": cat.meta.get("snapshot_sha256")})
    with open(os.path.join(out, "train_log.json"), "w", encoding="utf-8") as f:
        json.dump({"seed": a.seed, "method": a.method, "kg": a.kg, "setting": a.setting, "best": best, "curve": curve,
                   "validation_references": refs, "schedule_config": asdict(scfg),
                   "train_config": tcfg.to_dict(), "env_config": cfg.to_dict(),
                   "episodes": len(ep_returns), "minutes": round((time.time() - t0) / 60, 1),
                   "env": {"python": platform.python_version(), "torch": torch.__version__}}, f, indent=2)
    log(f"best {best}; wrote {out}")


if __name__ == "__main__":
    main()
