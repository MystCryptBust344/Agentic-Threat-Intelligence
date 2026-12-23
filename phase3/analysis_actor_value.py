"""
analysis_actor_value.py - how much is knowing the threat actor worth, at most?

The project's claim is that knowledge of the attacker, taken from the temporal knowledge graph
(actor -> technique profiles, technique -> mitigation links), helps a defender. The DDQN run did
not show this (results/README.md). This script measures the UPPER BOUND of that benefit, so the
negative result can be explained and the claim scoped correctly.

Part 1 - static (no simulation): for each actor, how much of its technique distribution do k
mitigations block when they are chosen
    greedy:  for all known groups together (frequency-weighted; what greedy_coverage does)
    oracle:  for that actor's own profile (perfect attribution)
per kill-chain stage (k = 1, 2) and over the whole profile (k = 3, 6, 10).

Part 2 - simulation: rule-based defenders in two settings, on the TEST seeds (2*10**12 + i),
training actors and held-out actors, 300 paired episodes each:
    current  the environment of the main results (config.EnvConfig defaults)
    scarce   3 mitigations, 3 restores, mitigation effect 0.85, attacker on-profile 90%.
             Chosen on tuning seeds (10**12 + 90_000 + i) on 2026-12-14 as the only setting tried
             where the true-actor playbook beat greedy; not tuned on the test seeds.
Defenders:
    restore_only      the playbook without mitigations (shows how much restoring alone does)
    greedy_coverage   mitigations ranked for all known groups (no attribution)
    belief_greedy     mitigations ranked by the defender's belief over actors (realistic attribution
                      from alerts, uses the knowledge graph)
    oracle_playbook   mitigations ranked by the TRUE actor's profile (perfect attribution; leaks the
                      hidden actor on purpose - an upper bound, never a usable defender)
oracle - greedy   = the most that attribution can add to mitigation choice
belief - greedy   = what realistic attribution adds now

Writes results/actor_value.json and results/fig4_actor_value.png.

Usage:  python analysis_actor_value.py [--episodes 300]
"""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import replace

import numpy as np

import config as C
from attacker import ALL_GROUPS, build_technique_masks
from baselines import GreedyCoverage, NoOp, _Playbook, make_baseline
from env import CyberDefenseEnv
from evaluate import episode_plan, paired_test
from kg_adapter import load_catalog
from train import run_episode

SETTINGS = {
    "current": C.EnvConfig(),
    "scarce": replace(C.EnvConfig(), mitigation_budget=3, restore_budget=3,
                      mitigation_efficacy=0.85, p_off_profile=0.10),
}
POLICIES = ("noop", "restore_only", "greedy_coverage", "belief_greedy", "oracle_playbook")
LABELS = {"noop": "No-op", "restore_only": "Restore only (no mitigations)",
          "greedy_coverage": "Greedy coverage (no attribution)",
          "belief_greedy": "Belief-greedy (attribution from alerts, KG)",
          "oracle_playbook": "Oracle playbook (true actor, upper bound)"}


class OraclePlaybook(_Playbook):
    """UPPER BOUND ONLY: reads the hidden true actor (env.actor) to rank mitigations."""
    name = "oracle_playbook"

    def mitigation_scores(self, env):
        q = env.cat.profiles[env.actor].astype(np.float64)
        return env.cat.mitigates.astype(np.float64) @ (q / q.sum())


class RestoreOnly(GreedyCoverage):
    name = "restore_only"

    def mitigation_scores(self, env):
        return np.zeros(env.M)


def make_policy(name):
    return {"oracle_playbook": OraclePlaybook, "restore_only": RestoreOnly}.get(name, lambda: make_baseline(name))()


# ── part 1: static upper bound ─────────────────────────────────────────────────
def static_analysis(cat) -> dict:
    masks = build_technique_masks(cat)
    world = cat.technique_frequency() + 1.0
    Mt = cat.mitigates.astype(np.float64)
    known = cat.train_actors

    def top(scores, k):
        return list(np.argsort(-scores)[:k])

    def blocked(d, ms):
        return float(d[Mt[ms].any(0)].sum())

    out = {"per_stage": [], "whole_profile": []}
    for p_off in (0.25, 0.10):
        for g in ALL_GROUPS:
            m = masks[(g, None)].astype(np.float64)
            w = world * m
            w /= w.sum()

            def dist(a):
                prof = cat.profiles[a] * m
                return w if prof.sum() == 0 else (1 - p_off) * prof / prof.sum() + p_off * w
            greedy_d = np.mean([dist(a) for a in known], axis=0)       # what the defender can know
            uncovered = ~cat.mitigates.any(0)
            for k in (1, 2):
                gs = top(Mt @ greedy_d, k)
                for set_name, pool in (("train", cat.train_actors), ("heldout", cat.heldout_actors)):
                    D = [dist(a) for a in pool]
                    gb = np.array([blocked(d, gs) for d in D])
                    ob = np.array([blocked(d, top(Mt @ d, k)) for d in D])
                    out["per_stage"].append({
                        "p_off_profile": p_off, "stage_group": g, "tactics": list(_tactics(g)), "k": k,
                        "actors": set_name, "n": len(pool), "greedy_blocked": float(gb.mean()),
                        "oracle_blocked": float(ob.mean()), "gain": float((ob - gb).mean()),
                        "share_actors_gain_over_0.2": float((ob - gb > 0.2).mean()),
                        "mass_without_any_mitigation": float(np.mean([d[uncovered].sum() for d in D]))})
    freq = cat.technique_frequency(known)
    for k in (3, 6, 10):
        gset = top(Mt @ freq, k)
        for set_name, pool in (("train", cat.train_actors), ("heldout", cat.heldout_actors)):
            cg, co, ov = [], [], []
            for a in pool:
                prof = cat.profiles[a].astype(bool)
                oset = top(Mt @ prof.astype(np.float64), k)
                cg.append(cat.mitigates[gset][:, prof].any(0).mean())
                co.append(cat.mitigates[oset][:, prof].any(0).mean())
                ov.append(len(set(gset) & set(oset)) / k)
            out["whole_profile"].append({
                "k": k, "actors": set_name, "n": len(pool), "greedy_covered": float(np.mean(cg)),
                "oracle_covered": float(np.mean(co)), "gain": float(np.mean(co) - np.mean(cg)),
                "mean_overlap_of_sets": float(np.mean(ov)),
                "greedy_set": [cat.mit_names[i] for i in gset]})
    out["techniques_without_any_mitigation"] = float((~cat.mitigates.any(0)).mean())
    return out


def _tactics(g):
    from attacker import group_tactics
    return group_tactics(g)


# ── part 2: simulation ─────────────────────────────────────────────────────────
def simulate(cat, n_episodes: int) -> dict:
    out = {}
    for sname, cfg in SETTINGS.items():
        out[sname] = {"env_config": cfg.to_dict(), "sets": {}}
        for set_name, pool in (("train_actors", cat.train_actors), ("heldout_actors", cat.heldout_actors)):
            env = CyberDefenseEnv(cat, cfg, actor_pool=pool, known_actors=cat.train_actors)
            plan = episode_plan(pool, n_episodes)
            eps = {}
            for pname in POLICIES:
                res = []
                for ep in plan:
                    pol, st = make_policy(pname), {}

                    def choose(obs, mask, pol=pol, st=st):
                        if not st:
                            pol.reset(env)
                            st["r"] = 1
                        return pol.act(env, obs, mask)
                    res.append(run_episode(env, choose, ep["seed"], ep["actor"]))
                eps[pname] = res
            pol_stats = {}
            for pname, res in eps.items():
                r = np.array([e["normalized_return"] for e in res])
                b = np.array([float(e["breach"]) for e in res])
                pol_stats[pname] = {
                    "normalized_return": {"mean": float(r.mean()), "se": float(r.std(ddof=1) / np.sqrt(len(r)))},
                    "breach_rate": {"mean": float(b.mean()), "se": float(b.std(ddof=1) / np.sqrt(len(b)))},
                    "mean_compromise": float(np.mean([e["mean_compromise"] for e in res])),
                    "mean_disruption": float(np.mean([e["mean_disruption"] for e in res])),
                    "invalid_actions": int(sum(e["invalid_actions"] for e in res))}
            ret = {p: np.array([e["return"] for e in eps[p]]) for p in POLICIES}
            brc = {p: np.array([float(e["breach"]) for e in eps[p]]) for p in POLICIES}
            tests = {}
            for a, b in (("oracle_playbook", "greedy_coverage"), ("belief_greedy", "greedy_coverage"),
                         ("oracle_playbook", "belief_greedy"), ("greedy_coverage", "restore_only")):
                tests[f"{a}_vs_{b}"] = {"return": paired_test(ret[a], ret[b]),
                                        "breach_rate_diff": float(brc[a].mean() - brc[b].mean())}
            out[sname]["sets"][set_name] = {"n_actors": len(pool), "episodes": n_episodes,
                                            "policies": pol_stats, "paired_tests": tests}
            print(f"[{sname}/{set_name}] " + "  ".join(
                f"{p}: {pol_stats[p]['normalized_return']['mean']:.3f}/{pol_stats[p]['breach_rate']['mean']:.2f}"
                for p in POLICIES), flush=True)
    return out


def figure(sim: dict, path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
    COLORS = {"restore_only": "#257de0", "greedy_coverage": "#f47230",
              "belief_greedy": "#00b894", "oracle_playbook": "#f2a600"}
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.titlecolor": INK, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8})
    pols = list(COLORS)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    for ax, sname in zip(axes, ("current", "scarce")):
        st = sim[sname]["sets"]["heldout_actors"]["policies"]
        vals = [st[p]["normalized_return"]["mean"] for p in pols]
        errs = [st[p]["normalized_return"]["se"] for p in pols]
        brs = [st[p]["breach_rate"]["mean"] for p in pols]
        y = np.arange(len(pols))[::-1]
        ax.barh(y, vals, height=0.62, color=[COLORS[p] for p in pols], edgecolor="white", linewidth=2)
        ax.errorbar(vals, y, xerr=errs, fmt="none", ecolor=INK2, elinewidth=1, capsize=2)
        ax.set_axisbelow(True)
        ax.grid(axis="y", visible=False)
        ax.axvline(0, color=INK2, linewidth=0.8)
        ax.set_xlim(-0.75, 0.3)
        for yi, v, b in zip(y, vals, brs):
            ax.text(0.03, yi, f"{v:.3f}  ({b:.0%} breach)", va="center", ha="left", color=INK, fontsize=8)
        ax.set_yticks(y)
        ax.set_yticklabels([LABELS[p] for p in pols])
        ax.set_title("current environment" if sname == "current" else
                     "scarce: 3 mitigations, 3 restores", loc="left", fontsize=10)
        ax.set_xlabel("return per step on held-out actors (higher is better)")
    fig.suptitle("Fig. 4  What attacker knowledge is worth to a rule-based defender (300 paired test episodes; "
                 "error bar: SE)", x=0.01, ha="left", color=INK, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--episodes", type=int, default=300)
    a = p.parse_args()
    t0 = time.time()
    cat = load_catalog()
    os.makedirs(C.RESULTS_DIR, exist_ok=True)
    static = static_analysis(cat)
    sim = simulate(cat, a.episodes)
    out = {"static_upper_bound": static, "simulation": sim,
           "seeds": "test seeds 2*10**12 + i (evaluate.episode_plan)",
           "catalog_inputs": {k: cat.meta.get(k) for k in ("snapshot_sha256", "attack_sha256")},
           "minutes": round((time.time() - t0) / 60, 1)}
    with open(os.path.join(C.RESULTS_DIR, "actor_value.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    figure(sim, os.path.join(C.RESULTS_DIR, "fig4_actor_value.png"))
    print(f"wrote results/actor_value.json and results/fig4_actor_value.png in {out['minutes']} min")


if __name__ == "__main__":
    main()
