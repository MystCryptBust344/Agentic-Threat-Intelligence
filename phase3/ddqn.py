"""
ddqn.py - masked Double DQN.

Masking is applied in the THREE places where an action is picked:
  1. acting greedily:        argmax over valid actions of Q_online(s)
  2. exploring:              uniform over valid actions (never over all actions)
  3. the learning target:    a* = argmax over VALID actions in s' of Q_online(s')
                             y  = r + gamma * (1 - terminated) * Q_target(s', a*)
Without (3) the target would bootstrap from actions the agent can never take,
which overestimates Q. Truncation at the horizon is not termination, so it
bootstraps (the time feature in the observation makes this well-defined).
"""

from __future__ import annotations

from typing import Dict, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import config as C

NEG_INF = -1e9


def masked_argmax(q: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """q, mask: [B, A] -> [B] index of the best VALID action (mask must have >= 1 True per row)."""
    return q.masked_fill(~mask, NEG_INF).argmax(-1)


class QNet(nn.Module):
    def __init__(self, obs_dim: int, n_actions: int, hidden: Sequence[int] = (256, 256)):
        super().__init__()
        layers, d = [], obs_dim
        for h in hidden:
            layers += [nn.Linear(d, h), nn.LayerNorm(h), nn.ReLU()]
            d = h
        layers.append(nn.Linear(d, n_actions))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Replay:
    def __init__(self, capacity: int, obs_dim: int, n_actions: int):
        self.cap, self.n, self.i = capacity, 0, 0
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.nobs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.act = np.zeros(capacity, dtype=np.int64)
        self.rew = np.zeros(capacity, dtype=np.float32)
        self.term = np.zeros(capacity, dtype=np.float32)
        self.nmask = np.zeros((capacity, n_actions), dtype=bool)

    def add(self, o, a, r, no, term, nmask) -> None:
        i = self.i
        self.obs[i], self.act[i], self.rew[i], self.nobs[i], self.term[i], self.nmask[i] = o, a, r, no, term, nmask
        self.i = (i + 1) % self.cap
        self.n = min(self.n + 1, self.cap)

    def sample(self, batch: int, rng: np.random.Generator) -> Dict[str, torch.Tensor]:
        idx = rng.integers(0, self.n, size=batch)
        return {"obs": torch.from_numpy(self.obs[idx]), "act": torch.from_numpy(self.act[idx]),
                "rew": torch.from_numpy(self.rew[idx]), "nobs": torch.from_numpy(self.nobs[idx]),
                "term": torch.from_numpy(self.term[idx]), "nmask": torch.from_numpy(self.nmask[idx])}


class DDQNAgent:
    def __init__(self, obs_dim: int, n_actions: int, cfg: C.TrainConfig, seed: int):
        torch.manual_seed(seed)                       # parameter init only
        self.cfg = cfg
        self.obs_dim, self.n_actions = obs_dim, n_actions
        self.q = QNet(obs_dim, n_actions, cfg.hidden)
        self.q_target = QNet(obs_dim, n_actions, cfg.hidden)
        self.q_target.load_state_dict(self.q.state_dict())
        self.q_target.eval()
        self.opt = torch.optim.Adam(self.q.parameters(), lr=cfg.lr)

    @torch.no_grad()
    def q_values(self, obs: np.ndarray) -> np.ndarray:
        return self.q(torch.from_numpy(np.asarray(obs, dtype=np.float32))[None])[0].numpy()

    def greedy(self, obs: np.ndarray, mask: np.ndarray) -> int:
        q = self.q_values(obs)
        q[~mask] = NEG_INF
        return int(np.argmax(q))

    def act(self, obs: np.ndarray, mask: np.ndarray, eps: float, rng: np.random.Generator) -> int:
        if rng.random() < eps:
            return int(rng.choice(np.nonzero(mask)[0]))
        return self.greedy(obs, mask)

    def td_target(self, b: Dict[str, torch.Tensor]) -> torch.Tensor:
        with torch.no_grad():
            a_star = masked_argmax(self.q(b["nobs"]), b["nmask"])
            q_next = self.q_target(b["nobs"]).gather(1, a_star[:, None])[:, 0]
            return b["rew"] + self.cfg.gamma * (1.0 - b["term"]) * q_next

    def update(self, b: Dict[str, torch.Tensor]) -> float:
        y = self.td_target(b)
        q = self.q(b["obs"]).gather(1, b["act"][:, None])[:, 0]
        loss = F.smooth_l1_loss(q, y)
        self.opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q.parameters(), self.cfg.grad_clip)
        self.opt.step()
        return float(loss.item())

    def sync_target(self) -> None:
        self.q_target.load_state_dict(self.q.state_dict())

    def state_dict(self) -> Dict:
        return {k: v.detach().clone() for k, v in self.q.state_dict().items()}

    def load_state_dict(self, sd: Dict) -> None:
        self.q.load_state_dict(sd)
        self.q_target.load_state_dict(sd)


def save_policy(path: str, agent: DDQNAgent, meta: Dict) -> None:
    torch.save({"state_dict": agent.state_dict(), "obs_dim": agent.obs_dim, "n_actions": agent.n_actions,
                "train_config": agent.cfg.to_dict(), **meta}, path)


def load_policy(path: str) -> Tuple[DDQNAgent, Dict]:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    tc = C.TrainConfig(**{**ck["train_config"], "hidden": tuple(ck["train_config"]["hidden"])})
    agent = DDQNAgent(ck["obs_dim"], ck["n_actions"], tc, seed=0)
    agent.load_state_dict(ck["state_dict"])
    agent.q.eval()
    return agent, ck
