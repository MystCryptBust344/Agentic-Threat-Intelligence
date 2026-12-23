"""
analysis_adaptive.py - pre-registered robustness test against an adaptive attacker (results/README.md 6i).

Main environment ('current'), fresh test seeds 5*10**12 + i, 300 paired episodes per actor set.
The attacker's `attacker_evade` is 0 (scripted, as in all other results), 0.5 and 1.0 (primary), on the SAME
seeds. No defender is retrained.
    R1  evade 1.0: learned schedule (kg) non-inferior to greedy_coverage:
        95% CI lower bound of the paired difference > -1.0 return/episode AND
        breach rate <= greedy_coverage's breach rate + 0.01
    R2  evade 1.0: learned schedule (kg) beats the flat DDQN (paired p < 0.05)
    R3  reported: paired change scripted -> adaptive for every defender

Writes results/adaptive.json and results/fig9_adaptive.png.

Usage:  python analysis_adaptive.py [--episodes 300]
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import time
from dataclasses import replace

import numpy as np

import config as C
from analysis_actor_value import SETTINGS
from baselines import make_baseline
from ddqn import load_policy
from env import CyberDefenseEnv
from evaluate import paired_test
from evaluate_schedule import ci95, make_plan, summarize
from kg_adapter import load_catalog
from schedule_env import make_schedule_env
from train import run_episode

FRESH = 5 * 10**12
EVADES = (0.0, 0.5, 1.0)
PRIMARY = 1.0
RULES = ("greedy_coverage", "belief_greedy", "harden_4u1s")
LEARNED = (("rl_kg", "main_kg", True), ("rl_nokg", "main_nokg", False))
FLAT = "full"


def _policies(run):
    paths = sorted(glob.glob(os.path.join(C.RUNS_DIR, run, "seed*", "policy.pt")))
    if not paths:
        raise FileNotFoundError(f"no policies under runs/{run}/seed*/policy.pt")
    return paths


def run_condition(cat, cfg, pool, plan):
    """All defenders on one attacker condition. Returns name -> list over seeds of episode lists."""
    out = {}
    base = CyberDefenseEnv(cat, cfg, actor_pool=pool, known_actors=cat.train_actors)
    for name in RULES:
        pol = make_baseline(name)
        out[name] = [[run_episode(base, lambda o, m, q=pol: q.act(base, o, m), e["seed"], e["actor"]) for e in plan]]
    for key, run, kg in LEARNED:
        env = make_schedule_env(cat, cfg, pool, use_kg=kg)
        seeds = []
        for pth in _policies(run):
            agent, ck = load_policy(pth)
            if bool(ck.get("kg")) != kg or ck.get("setting") != "current":
                raise ValueError(f"{pth}: kg={ck.get('kg')} setting={ck.get('setting')}")
            seeds.append([run_episode(env, agent.greedy, e["seed"], e["actor"]) for e in plan])
        out[key] = seeds
    env = CyberDefenseEnv(cat, replace(cfg, features="full"), actor_pool=pool, known_actors=cat.train_actors)
    out["ddqn_flat"] = []
    for pth in _policies(FLAT):
        agent, _ = load_policy(pth)
        out["ddqn_flat"].append([run_episode(env, agent.greedy, e["seed"], e["actor"]) for e in plan])
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--episodes", type=int, default=300)
    a = p.parse_args()
    t0 = time.time()
    cat = load_catalog()
    res = {"seeds": f"fresh test seeds {FRESH} + i", "setting": "current", "evades": list(EVADES),
           "primary_evade": PRIMARY, "sets": {}}
    for set_name, pool in (("train_actors", cat.train_actors), ("heldout_actors", cat.heldout_actors)):
        plan = make_plan(pool, a.episodes, FRESH)
        conds, ep_ret, ep_br = {}, {}, {}
        for ev in EVADES:
            cfg = replace(SETTINGS["current"], attacker_evade=ev)
            raw = run_condition(cat, cfg, pool, plan)
            st = {}
            for name, eps in raw.items():
                st[name], r, b, _ = summarize(eps)
                ep_ret[(ev, name)], ep_br[(ev, name)] = r, b
            conds[str(ev)] = st
            print(f"[{set_name}] evade {ev}: " + "  ".join(
                f"{k}: {v['normalized_return']['mean']:.3f}/{v['breach_rate']['mean']:.3f}" for k, v in st.items()),
                flush=True)
        P = PRIMARY
        d = ep_ret[(P, "rl_kg")] - ep_ret[(P, "greedy_coverage")]
        br_kg, br_g = float(ep_br[(P, "rl_kg")].mean()), float(ep_br[(P, "greedy_coverage")].mean())
        r2 = paired_test(ep_ret[(P, "rl_kg")], ep_ret[(P, "ddqn_flat")])
        tests = {
            "R1": {"comparison": "evade 1.0: rl_kg non-inferior to greedy_coverage (margin -1.0 return/episode, "
                                 "breach rate <= greedy + 0.01)",
                   "paired_episodes": paired_test(ep_ret[(P, "rl_kg")], ep_ret[(P, "greedy_coverage")]),
                   "diff_ci95": ci95(d), "breach_rate": br_kg, "breach_rate_greedy": br_g,
                   "met": bool(ci95(d)[0] > -1.0 and br_kg <= br_g + 0.01)},
            "R2": {"comparison": "evade 1.0: rl_kg vs flat DDQN", "paired_episodes": r2,
                   "breach_rate_diff": float(ep_br[(P, "rl_kg")].mean() - ep_br[(P, "ddqn_flat")].mean()),
                   "met": bool(r2["mean_diff"] > 0 and r2["p"] < 0.05)},
            "R3": {name: {"return_change": paired_test(ep_ret[(P, name)], ep_ret[(0.0, name)]),
                          "breach_change": float(ep_br[(P, name)].mean() - ep_br[(0.0, name)].mean())}
                   for name in conds[str(P)]},
        }
        res["sets"][set_name] = {"episodes": a.episodes, "conditions": conds, "tests": tests}
        for k in ("R1", "R2"):
            t = tests[k]
            print(f"   {k}: diff {t['paired_episodes']['mean_diff']:+.2f} p={t['paired_episodes']['p']:.3g} "
                  f"met={t['met']}", flush=True)
    res["minutes"] = round((time.time() - t0) / 60, 1)
    with open(os.path.join(C.RESULTS_DIR, "adaptive.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    figure(res, os.path.join(C.RESULTS_DIR, "fig9_adaptive.png"))
    print(f"wrote results/adaptive.json and fig9_adaptive.png in {res['minutes']} min")


def figure(res, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
    COLS = {"0.0": "#257de0", "0.5": "#f47230", "1.0": "#00b894"}
    LEG = {"0.0": "scripted attacker", "0.5": "adaptive, evade 0.5", "1.0": "adaptive, evade 1.0 (primary)"}
    names = ("ddqn_flat", "greedy_coverage", "belief_greedy", "harden_4u1s", "rl_nokg", "rl_kg")
    LAB = {"ddqn_flat": "Flat DDQN (section 4)", "greedy_coverage": "Greedy playbook (rule)",
           "belief_greedy": "Belief-greedy (rule)", "harden_4u1s": "4 user + server (rule)",
           "rl_nokg": "Learned schedule, no TKG", "rl_kg": "Learned schedule, with TKG"}
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.titlecolor": INK, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8})
    conds = res["sets"]["heldout_actors"]["conditions"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    y = np.arange(len(names))[::-1]
    h = 0.26
    for ax, metric, xl in ((axes[0], "normalized_return", "return per step (0 = no harm; higher is better)"),
                           (axes[1], "breach_rate", "breach rate (lower is better)")):
        for j, ev in enumerate(("0.0", "0.5", "1.0")):
            v = [conds[ev][n][metric]["mean"] for n in names]
            ax.barh(y + (1 - j) * h, v, height=h, color=COLS[ev], edgecolor="white", linewidth=1.5, label=LEG[ev])
        ax.set_axisbelow(True)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel(xl)
        if metric == "breach_rate":
            ax.set_xlim(0, 1.45)
            ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
            ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
            for yi, n in zip(y, names):
                ax.text(1.03, yi, " / ".join(f"{conds[ev][n]['breach_rate']['mean']:.1%}" for ev in ("0.0", "0.5", "1.0")),
                        va="center", ha="left", color=INK, fontsize=7.5)
        else:
            ax.axvline(0, color=INK2, linewidth=0.8)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([LAB[n] for n in names])
    axes[0].set_title("return per step", loc="left", fontsize=10)
    axes[1].set_title("breach rate (labels: scripted / 0.5 / 1.0)", loc="left", fontsize=10)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False)
    fig.suptitle("Fig. 9  Adaptive attacker, held-out actors, main environment\n"
                 "300 paired fresh test episodes per condition; learned and flat DDQN: mean of 5 seeds",
                 x=0.01, ha="left", color=INK, fontsize=10)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
