"""
analysis_killchain.py - pre-registered confirmation of kill-chain attribution (results/README.md 6g)
on a FRESH test set (seeds 4*10**12 + i, never used before).

Part A  attribution accuracy (main environment, greedy playbook):
        A1  KillChainBelief vs the environment belief: top-1 / top-5 of the true group among the 121 known
            groups, after 10 and 20 alerts and at the end of the episode (training actors);
            exact McNemar test on end-of-episode top-1
        A2  open-set: P(unknown) for held-out vs training actors -> AUROC; detection rate at a threshold
            fixed on TUNING data (pseudo-split of training actors, 5% false positives)
Part B  defence (scarce setting), training and held-out actors, paired:
        G1  harden_2u1s_killchain vs harden_2u1s_greedy
        G2  harden_2u1s_killchain vs harden_2u1c
        G3  harden_ahead_killchain vs harden_ahead_belief      (+ Holm correction over G1-G3)

Writes results/killchain.json and results/fig8_killchain.png.
Usage:  python analysis_killchain.py [--episodes 300]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np

import config as C
from analysis_actor_value import SETTINGS
from attribution import KillChainBelief
from baselines import GreedyCoverage, HardenAhead, make_baseline
from env import CyberDefenseEnv
from evaluate import paired_test
from kg_adapter import load_catalog
from train import run_episode

FRESH = 4 * 10 ** 12
TUNE = 10 ** 12 + 90_000
CHECK = (10, 20)


def plan(pool, n, base=FRESH):
    return [{"seed": base + i, "actor": pool[i % len(pool)]} for i in range(n)]


def auroc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    return float((pos[:, None] > neg[None]).mean() + 0.5 * (pos[:, None] == neg[None]).mean())


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return float(min(1.0, 2 * p))


def holm(ps: dict) -> dict:
    items = sorted(ps.items(), key=lambda kv: kv[1])
    m, out, running = len(items), {}, 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = running
    return out


def play_greedy(env, ep):
    obs, info = env.reset(seed=ep["seed"], options={"actor": ep["actor"]})
    pol = GreedyCoverage()
    snaps = {}
    while True:
        obs, r, term, trunc, _ = env.step(pol.act(env, obs, env.action_mask()))
        n = int(env.seen_tech_count.sum())
        for c in CHECK:
            if c not in snaps and n >= c:
                snaps[c] = (env.seen_tp_count.copy(), env.belief.log_post.copy())
        if term or trunc:
            break
    snaps["end"] = (env.seen_tp_count.copy(), env.belief.log_post.copy())
    return snaps


def tuning_threshold(cat) -> float:
    """5%-false-positive threshold on P(unknown), from a pseudo-split of TRAINING actors on tuning seeds."""
    rng = np.random.default_rng(7)
    train = list(cat.train_actors)
    pseudo = set(rng.choice(train, 24, replace=False).tolist())
    known = [a for a in train if a not in pseudo]
    env = CyberDefenseEnv(cat, C.EnvConfig(), actor_pool=known, known_actors=known)
    kcb = KillChainBelief(cat, known, env.tech_masks)
    pu = [kcb.posterior(play_greedy(env, ep)["end"][0])[-1] for ep in plan(known, 300, TUNE)]
    return float(np.quantile(pu, 0.95))


def part_a(cat, n):
    out = {}
    env = CyberDefenseEnv(cat, C.EnvConfig(), actor_pool=cat.train_actors, known_actors=cat.train_actors)
    kcb = KillChainBelief(cat, cat.train_actors, env.tech_masks)
    kidx = {a: i for i, a in enumerate(cat.train_actors)}
    thr = tuning_threshold(cat)
    ranks = {"env_belief": {k: [] for k in (*CHECK, "end")}, "killchain": {k: [] for k in (*CHECK, "end")}}
    pu = {"train_actors": [], "heldout_actors": []}
    for set_name, pool in (("train_actors", cat.train_actors), ("heldout_actors", cat.heldout_actors)):
        env.actor_pool = list(pool)
        for ep in plan(pool, n):
            snaps = play_greedy(env, ep)
            pu[set_name].append(float(kcb.posterior(snaps["end"][0])[-1]))
            if set_name == "train_actors":
                i = kidx[ep["actor"]]
                for k, (tp, lp_env) in snaps.items():
                    ranks["killchain"][k].append(kcb.rank_of(tp, i))
                    lpk = lp_env[:-1]
                    ranks["env_belief"][k].append(int((lpk > lpk[i]).sum()) + 1)
    acc = {m: {str(k): {"top1": float(np.mean(np.array(v) == 1)), "top5": float(np.mean(np.array(v) <= 5)),
                        "n": len(v)} for k, v in d.items()} for m, d in ranks.items()}
    kc1 = np.array(ranks["killchain"]["end"]) == 1
    en1 = np.array(ranks["env_belief"]["end"]) == 1
    b, c = int((kc1 & ~en1).sum()), int((~kc1 & en1).sum())
    out["accuracy_train_actors"] = acc
    out["A1"] = {"killchain_top1_end": float(kc1.mean()), "env_top1_end": float(en1.mean()),
                 "mcnemar_b_kc_only": b, "mcnemar_c_env_only": c, "p": mcnemar_exact(b, c),
                 "met": bool(kc1.mean() >= 0.90 and kc1.mean() > en1.mean() and mcnemar_exact(b, c) < 0.05)}
    out["A2"] = {"auroc": auroc(pu["heldout_actors"], pu["train_actors"]), "threshold_from_tuning": thr,
                 "detected_heldout": float(np.mean(np.array(pu["heldout_actors"]) > thr)),
                 "false_positive_train": float(np.mean(np.array(pu["train_actors"]) > thr))}
    print(f"[A] top1/top5 end: killchain {acc['killchain']['end']['top1']:.3f}/{acc['killchain']['end']['top5']:.3f}"
          f"  env {acc['env_belief']['end']['top1']:.3f}/{acc['env_belief']['end']['top5']:.3f}"
          f"  McNemar p={out['A1']['p']:.3g}  A1 met={out['A1']['met']}", flush=True)
    print(f"[A] open-set AUROC {out['A2']['auroc']:.3f}; at threshold {thr:.3f}: detected "
          f"{out['A2']['detected_heldout']:.2f} of held-out, false positives {out['A2']['false_positive_train']:.2f}",
          flush=True)
    return out


class _Oracle2u1s(HardenAhead):
    def __init__(self):
        super().__init__("greedy", k0=2, late_subnets=(1,), name="harden_2u1s_oracle")

    def predicted(self, env):
        q = env.cat.profiles[env.actor].astype(np.float64)
        return q / q.sum()


DEFENDERS = ("greedy_coverage", "harden_2u1c", "harden_2u1s_greedy", "harden_2u1s_killchain",
             "harden_2u1s_oracle", "harden_ahead_belief", "harden_ahead_killchain")
TESTS = {"G1": ("harden_2u1s_killchain", "harden_2u1s_greedy"),
         "G2": ("harden_2u1s_killchain", "harden_2u1c"),
         "G3": ("harden_ahead_killchain", "harden_ahead_belief")}


def part_b(cat, n):
    out = {}
    for set_name, pool in (("train_actors", cat.train_actors), ("heldout_actors", cat.heldout_actors)):
        env = CyberDefenseEnv(cat, SETTINGS["scarce"], actor_pool=pool, known_actors=cat.train_actors)
        ret, br, stats = {}, {}, {}
        for name in DEFENDERS:
            pol = _Oracle2u1s() if name == "harden_2u1s_oracle" else make_baseline(name)
            eps = [run_episode(env, lambda o, m, q=pol: q.act(env, o, m), e["seed"], e["actor"]) for e in plan(pool, n)]
            ret[name] = np.array([e["return"] for e in eps])
            br[name] = np.array([float(e["breach"]) for e in eps])
            nr = ret[name] / SETTINGS["scarce"].horizon
            stats[name] = {"normalized_return": {"mean": float(nr.mean()), "se": float(nr.std(ddof=1) / np.sqrt(n))},
                           "breach_rate": {"mean": float(br[name].mean()), "se": float(br[name].std(ddof=1) / np.sqrt(n))},
                           "invalid_actions": int(sum(e["invalid_actions"] for e in eps))}
        tests = {k: {"comparison": f"{a} vs {b}", "paired": paired_test(ret[a], ret[b]),
                     "breach_rate_diff": float(br[a].mean() - br[b].mean())} for k, (a, b) in TESTS.items()}
        adj = holm({k: t["paired"]["p"] for k, t in tests.items()})
        for k, t in tests.items():
            t["p_holm"] = adj[k]
            t["met"] = bool(t["paired"]["mean_diff"] > 0 and t["paired"]["p"] < 0.05)
        out[set_name] = {"defenders": stats, "tests": tests}
        print(f"[B/{set_name}] " + "  ".join(f"{d}: {stats[d]['normalized_return']['mean']:.3f}/"
                                              f"{stats[d]['breach_rate']['mean']:.3f}" for d in DEFENDERS), flush=True)
        for k, t in tests.items():
            print(f"   {k} {t['comparison']}: {t['paired']['mean_diff']:+.2f} p={t['paired']['p']:.3g} "
                  f"holm={t['p_holm']:.3g} breach {t['breach_rate_diff']:+.3f} met={t['met']}", flush=True)
    return out


def figure(res, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.titlecolor": INK, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 3.6), gridspec_kw={"width_ratios": [1, 1.35]})
    acc = res["A"]["accuracy_train_actors"]
    xs = ["10", "20", "end"]
    for m, col, lab in (("env_belief", "#8a8a8a", "environment belief"), ("killchain", "#257de0", "kill-chain belief")):
        ax1.plot(range(3), [acc[m][x]["top1"] for x in xs], color=col, linewidth=2, marker="o", markersize=8,
                 label=f"{lab}, top-1")
        ax1.plot(range(3), [acc[m][x]["top5"] for x in xs], color=col, linewidth=2, linestyle="--", marker="s",
                 markersize=7, label=f"{lab}, top-5")
    for x in range(3):
        ax1.annotate(f"{acc['killchain'][xs[x]]['top1']:.0%}", (x, acc["killchain"][xs[x]]["top1"]),
                     textcoords="offset points", xytext=(0, -14), ha="center", fontsize=8, color=INK)
    ax1.set_xticks(range(3))
    ax1.set_xticklabels(["after 10 alerts", "after 20 alerts", "end of episode"])
    ax1.set_ylim(0, 1.05)
    ax1.set_ylabel("share of episodes")
    ax1.set_title("A. Identifying the attacker (121 known groups)", loc="left", fontsize=10)
    ax1.legend(frameon=False, fontsize=8, loc="lower right")
    st = res["B"]["heldout_actors"]["defenders"]
    names = ["greedy_coverage", "harden_2u1c", "harden_2u1s_greedy", "harden_2u1s_killchain", "harden_2u1s_oracle"]
    lab = {"greedy_coverage": "Greedy playbook", "harden_2u1c": "2 user + 1 critical (no attribution)",
           "harden_2u1s_greedy": "2 user + 1 server (no attribution)",
           "harden_2u1s_killchain": "2 user + 1 server, kill-chain attribution",
           "harden_2u1s_oracle": "2 user + 1 server, true actor profile"}
    col = {"greedy_coverage": "#8a8a8a", "harden_2u1c": "#f47230", "harden_2u1s_greedy": "#7a5cc8",
           "harden_2u1s_killchain": "#257de0", "harden_2u1s_oracle": "#f2a600"}
    y = np.arange(len(names))[::-1]
    v = [st[x]["breach_rate"]["mean"] for x in names]
    e = [st[x]["breach_rate"]["se"] for x in names]
    ax2.barh(y, v, height=0.62, color=[col[x] for x in names], edgecolor="white", linewidth=2)
    ax2.errorbar(v, y, xerr=e, fmt="none", ecolor=INK2, elinewidth=1, capsize=2)
    ax2.set_axisbelow(True)
    ax2.grid(axis="y", visible=False)
    for yi, vi in zip(y, v):
        ax2.text(1.02, yi, f"{vi:.1%}", va="center", ha="left", color=INK, fontsize=8)
    ax2.set_xlim(0, 1.15)
    ax2.set_yticks(y)
    ax2.set_yticklabels([lab[x] for x in names])
    ax2.set_xlabel("breach rate, held-out actors (lower is better)")
    ax2.set_title("B. Defence, scarce setting", loc="left", fontsize=10)
    fig.suptitle("Fig. 8  Kill-chain attribution on a fresh test set (300 episodes per set; error bar: SE)",
                 x=0.01, ha="left", color=INK, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--episodes", type=int, default=300)
    a = p.parse_args()
    t0 = time.time()
    cat = load_catalog()
    res = {"seeds": f"fresh test seeds {FRESH} + i", "A": part_a(cat, a.episodes), "B": part_b(cat, a.episodes),
           "catalog_inputs": {k: cat.meta.get(k) for k in ("snapshot_sha256", "attack_sha256")}}
    res["minutes"] = round((time.time() - t0) / 60, 1)
    os.makedirs(C.RESULTS_DIR, exist_ok=True)
    with open(os.path.join(C.RESULTS_DIR, "killchain.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    figure(res, os.path.join(C.RESULTS_DIR, "fig8_killchain.png"))
    print(f"wrote results/killchain.json and results/fig8_killchain.png in {res['minutes']} min")


if __name__ == "__main__":
    main()
