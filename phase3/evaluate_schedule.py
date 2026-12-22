"""
evaluate_schedule.py - the pre-registered final test of the learned schedule (results/README.md 6e).

Test seeds 2*10**12 + i (evaluate.episode_plan), 300 paired episodes per actor set, scarce setting.
    S1  learned schedule (kg) vs harden_2u1c:  paired t-test on per-episode return (mean of seeds)
        p < 0.05 AND >= 4 of 5 seeds individually better
    S2  kg vs no_kg: paired episode test p < 0.05 AND Welch t-test on the seed means p < 0.05
    S3  learned schedule (kg) vs harden_ahead_belief (reported)

Writes results/schedule_rl.json and results/fig6_schedule_rl.png.

Usage:  python evaluate_schedule.py --kg-run sched_kg --nokg-run sched_nokg [--episodes 300]
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import time

import numpy as np

import config as C
from analysis_actor_value import SETTINGS
from baselines import make_baseline
from ddqn import load_policy
from env import CyberDefenseEnv
from evaluate import episode_plan, paired_test
from kg_adapter import load_catalog
from schedule_env import make_schedule_env
from train import run_episode

RULES = ("greedy_coverage", "harden_ahead_greedy", "harden_ahead_belief", "harden_2u1c")
RULES_CURRENT = ("greedy_coverage", "belief_greedy", "harden_4u1s")


def make_plan(pool, n, seed_base=None):
    if seed_base is None:
        return episode_plan(pool, n)
    return [{"seed": seed_base + i, "actor": pool[i % len(pool)]} for i in range(n)]


def ci95(d):
    d = np.asarray(d, dtype=float)
    se = d.std(ddof=1) / np.sqrt(len(d))
    return [float(d.mean() - 1.96 * se), float(d.mean() + 1.96 * se)]


def welch(a, b) -> dict:
    from scipy import stats
    r = stats.ttest_ind(a, b, equal_var=False)
    return {"mean_diff": float(np.mean(a) - np.mean(b)), "t": float(r.statistic), "p": float(r.pvalue),
            "n": [len(a), len(b)]}


def run_policies(cat, run: str, use_kg: bool, pool, plan, setting: str = "scarce"):
    paths = sorted(glob.glob(os.path.join(C.RUNS_DIR, run, "seed*", "policy.pt")))
    if not paths:
        raise FileNotFoundError(f"no policies under runs/{run}/seed*/policy.pt")
    env = make_schedule_env(cat, SETTINGS[setting], pool, use_kg=use_kg)
    per_seed = []
    for pth in paths:
        agent, ck = load_policy(pth)
        if bool(ck.get("kg")) != use_kg:
            raise ValueError(f"{pth}: trained with kg={ck.get('kg')}, evaluated with kg={use_kg}")
        if ck.get("setting", "scarce") != setting:
            raise ValueError(f"{pth}: trained in setting {ck.get('setting', 'scarce')}, evaluated in {setting}")
        per_seed.append([run_episode(env, agent.greedy, e["seed"], e["actor"]) for e in plan])
    return [os.path.basename(os.path.dirname(p)) for p in paths], per_seed


def run_flat(cat, run: str, pool, plan):
    """The original flat 172-action DDQN policies (main environment only)."""
    paths = sorted(glob.glob(os.path.join(C.RUNS_DIR, run, "seed*", "policy.pt")))
    if not paths:
        raise FileNotFoundError(f"no policies under runs/{run}/seed*/policy.pt")
    env = CyberDefenseEnv(cat, C.EnvConfig(features="full"), actor_pool=pool, known_actors=cat.train_actors)
    out = []
    for pth in paths:
        agent, _ = load_policy(pth)
        out.append([run_episode(env, agent.greedy, e["seed"], e["actor"]) for e in plan])
    return out


def summarize(eps_lists):
    """eps_lists: list over seeds of episode lists -> stats over seed means + per-episode seed-mean arrays."""
    R = np.array([[e["return"] for e in eps] for eps in eps_lists])           # [S, N]
    B = np.array([[float(e["breach"]) for e in eps] for eps in eps_lists])
    nr = R / C.EnvConfig().horizon
    kinds = {}
    for eps in eps_lists:
        for e in eps:
            for k, c in e["action_counts"].items():
                kinds[k] = kinds.get(k, 0) + c
    tot = max(1, sum(kinds.values()))
    return {"normalized_return": {"mean": float(nr.mean()), "sd_over_seeds": float(nr.mean(1).std())},
            "breach_rate": {"mean": float(B.mean()), "sd_over_seeds": float(B.mean(1).std())},
            "seed_mean_return": [float(x) for x in R.mean(1)],
            "invalid_actions": int(sum(e["invalid_actions"] for eps in eps_lists for e in eps)),
            "action_share": {k: v / tot for k, v in sorted(kinds.items())}}, R.mean(0), B.mean(0), R.mean(1)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--kg-run", required=True)
    p.add_argument("--nokg-run", required=True)
    p.add_argument("--episodes", type=int, default=300)
    p.add_argument("--setting", choices=tuple(SETTINGS), default="scarce")
    p.add_argument("--best-rule", default="harden_2u1c")
    p.add_argument("--seed-base", type=int, default=None, help="default: the test seeds 2*10**12 + i")
    p.add_argument("--flat-run", default=None, help="also evaluate the flat DDQN run (main setting only)")
    p.add_argument("--tag", default="", help="output files schedule_rl<tag>.json / fig6_schedule_rl<tag>.png")
    a = p.parse_args()
    t0 = time.time()
    cat = load_catalog()
    cfg = SETTINGS[a.setting]
    rules = RULES if a.setting == "scarce" else RULES_CURRENT
    out = {"kg_run": a.kg_run, "nokg_run": a.nokg_run, "setting": a.setting, "best_rule": a.best_rule,
           "env_config": cfg.to_dict(),
           "seeds": ("test seeds 2*10**12 + i (evaluate.episode_plan)" if a.seed_base is None
                     else f"fresh test seeds {a.seed_base} + i"), "sets": {}}
    for set_name, pool in (("train_actors", cat.train_actors), ("heldout_actors", cat.heldout_actors)):
        plan = make_plan(pool, a.episodes, a.seed_base)
        base = CyberDefenseEnv(cat, cfg, actor_pool=pool, known_actors=cat.train_actors)
        stats, ep_ret, ep_br, seed_means = {}, {}, {}, {}
        for name in rules:
            pol = make_baseline(name)
            eps = [run_episode(base, lambda o, m, q=pol: q.act(base, o, m), e["seed"], e["actor"]) for e in plan]
            stats[name], ep_ret[name], ep_br[name], seed_means[name] = summarize([eps])
        for key, run, kg in (("rl_kg", a.kg_run, True), ("rl_nokg", a.nokg_run, False)):
            seeds, per_seed = run_policies(cat, run, kg, pool, plan, a.setting)
            stats[key], ep_ret[key], ep_br[key], seed_means[key] = summarize(per_seed)
            stats[key]["seeds"] = seeds
        if a.flat_run:
            stats["ddqn_flat"], ep_ret["ddqn_flat"], ep_br["ddqn_flat"], seed_means["ddqn_flat"] = \
                summarize(run_flat(cat, a.flat_run, pool, plan))
        br_name = a.best_rule
        rule = stats[br_name]["seed_mean_return"][0]
        n_better = int(sum(m > rule for m in seed_means["rl_kg"]))
        s1 = paired_test(ep_ret["rl_kg"], ep_ret[br_name])
        s2p = paired_test(ep_ret["rl_kg"], ep_ret["rl_nokg"])
        s2w = welch(seed_means["rl_kg"], seed_means["rl_nokg"])
        tests = {
            "S1": {"comparison": f"rl_kg vs {br_name}", "paired_episodes": s1, "seeds_better": n_better,
                   "diff_ci95": ci95(ep_ret["rl_kg"] - ep_ret[br_name]),
                   "breach_rate_diff": float(ep_br["rl_kg"].mean() - ep_br[br_name].mean()),
                   "met": bool(s1["mean_diff"] > 0 and s1["p"] < 0.05 and n_better >= 4)},
            "S2": {"comparison": "rl_kg vs rl_nokg", "paired_episodes": s2p, "welch_seed_means": s2w,
                   "breach_rate_diff": float(ep_br["rl_kg"].mean() - ep_br["rl_nokg"].mean()),
                   "met": bool(s2p["mean_diff"] > 0 and s2p["p"] < 0.05 and s2w["p"] < 0.05)},
            f"extra_rl_nokg_vs_{br_name}": {"paired_episodes": paired_test(ep_ret["rl_nokg"], ep_ret[br_name])},
        }
        if "harden_ahead_belief" in ep_ret:
            tests["S3"] = {"comparison": "rl_kg vs harden_ahead_belief",
                           "paired_episodes": paired_test(ep_ret["rl_kg"], ep_ret["harden_ahead_belief"]),
                           "breach_rate_diff": float(ep_br["rl_kg"].mean() - ep_br["harden_ahead_belief"].mean())}
        if a.setting == "current":
            d = ep_ret["rl_kg"] - ep_ret["greedy_coverage"]
            tests["M1"] = {"comparison": "rl_kg non-inferior to greedy_coverage (margin -1.0 return/episode) "
                                         "and breach rate <= 1%",
                           "paired_episodes": paired_test(ep_ret["rl_kg"], ep_ret["greedy_coverage"]),
                           "diff_ci95": ci95(d), "breach_rate": float(ep_br["rl_kg"].mean()),
                           "met": bool(ci95(d)[0] > -1.0 and ep_br["rl_kg"].mean() <= 0.01)}
            if "ddqn_flat" in ep_ret:
                t = paired_test(ep_ret["rl_kg"], ep_ret["ddqn_flat"])
                tests["M2"] = {"comparison": "rl_kg vs flat DDQN (section 4)", "paired_episodes": t,
                               "welch_seed_means": welch(seed_means["rl_kg"], seed_means["ddqn_flat"]),
                               "breach_rate_diff": float(ep_br["rl_kg"].mean() - ep_br["ddqn_flat"].mean()),
                               "met": bool(t["mean_diff"] > 0 and t["p"] < 0.05)}
        out["sets"][set_name] = {"episodes": a.episodes, "defenders": stats, "tests": tests}
        print(f"[{set_name}] " + "  ".join(f"{k}: {v['normalized_return']['mean']:.3f}/{v['breach_rate']['mean']:.3f}"
                                          for k, v in stats.items()), flush=True)
        for k, t in tests.items():
            pe = t["paired_episodes"]
            extra = f" seeds_better={t['seeds_better']}" if "seeds_better" in t else ""
            extra += f" welch_p={t['welch_seed_means']['p']:.3g}" if "welch_seed_means" in t else ""
            print(f"   {k}: diff {pe['mean_diff']:+.2f} p={pe['p']:.3g}{extra} met={t.get('met')}", flush=True)
    out["minutes"] = round((time.time() - t0) / 60, 1)
    os.makedirs(C.RESULTS_DIR, exist_ok=True)
    with open(os.path.join(C.RESULTS_DIR, f"schedule_rl{a.tag}.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    if a.setting == "scarce":
        figure(out, os.path.join(C.RESULTS_DIR, f"fig6_schedule_rl{a.tag}.png"))
    else:
        figure_current(out, os.path.join(C.RESULTS_DIR, f"fig7_learned_main{a.tag}.png"))
    print(f"wrote results/schedule_rl{a.tag}.json and its figure in {out['minutes']} min")


def figure_current(res, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
    names = [n for n in ("ddqn_flat", "greedy_coverage", "belief_greedy", "harden_4u1s", "rl_nokg", "rl_kg")
             if n in res["sets"]["heldout_actors"]["defenders"]]
    LAB = {"ddqn_flat": "Flat DDQN, 172 actions (section 4)", "greedy_coverage": "Greedy playbook (rule)",
           "belief_greedy": "Belief-greedy (rule)", "harden_4u1s": "4 user + server (rule, teacher)",
           "rl_nokg": "Learned schedule, no TKG", "rl_kg": "Learned schedule, with TKG"}
    COL = {"ddqn_flat": "#8a8a8a", "greedy_coverage": "#257de0", "belief_greedy": "#00b894",
           "harden_4u1s": "#f47230", "rl_nokg": "#7a5cc8", "rl_kg": "#f2a600"}
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.titlecolor": INK, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8})
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), sharey=True)
    for ax, set_name in zip(axes, ("train_actors", "heldout_actors")):
        st = res["sets"][set_name]["defenders"]
        v = [st[n]["breach_rate"]["mean"] for n in names]
        e = [st[n]["breach_rate"]["sd_over_seeds"] for n in names]
        y = np.arange(len(names))[::-1]
        ax.barh(y, v, height=0.62, color=[COL[n] for n in names], edgecolor="white", linewidth=2)
        ax.errorbar(v, y, xerr=e, fmt="none", ecolor=INK2, elinewidth=1, capsize=2)
        ax.set_axisbelow(True)
        ax.grid(axis="y", visible=False)
        for yi, n in zip(y, names):
            ax.text(1.02, yi, f"{st[n]['breach_rate']['mean']:.1%} | {st[n]['normalized_return']['mean']:.3f}",
                    va="center", ha="left", color=INK, fontsize=8)
        ax.set_xlim(0, 1.32)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
        ax.set_yticks(y)
        ax.set_yticklabels([LAB[n] for n in names])
        ax.set_title("training actors" if set_name == "train_actors" else "held-out actors", loc="left", fontsize=10)
        ax.set_xlabel("breach rate (lower is better)")
    fig.suptitle("Fig. 7  Main environment: learned schedule vs. rules and the flat DDQN\n"
                 "300 paired fresh test episodes; error bar: SD over 5 seeds; labels: breach | return per step",
                 x=0.01, ha="left", color=INK, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def figure(res, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
    names = ("greedy_coverage", "harden_ahead_belief", "harden_2u1c", "rl_nokg", "rl_kg")
    LAB = {"greedy_coverage": "Greedy playbook", "harden_ahead_belief": "Harden ahead, attribution (rule)",
           "harden_2u1c": "2 user + 1 critical (best rule)", "rl_nokg": "Learned schedule, no TKG",
           "rl_kg": "Learned schedule, with TKG"}
    COL = {"greedy_coverage": "#8a8a8a", "harden_ahead_belief": "#00b894", "harden_2u1c": "#f47230",
           "rl_nokg": "#257de0", "rl_kg": "#f2a600"}
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.titlecolor": INK, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8})
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4), sharey=True)
    for ax, set_name in zip(axes, ("train_actors", "heldout_actors")):
        st = res["sets"][set_name]["defenders"]
        v = [st[n]["breach_rate"]["mean"] for n in names]
        e = [st[n]["breach_rate"]["sd_over_seeds"] for n in names]
        y = np.arange(len(names))[::-1]
        ax.barh(y, v, height=0.62, color=[COL[n] for n in names], edgecolor="white", linewidth=2)
        ax.errorbar(v, y, xerr=e, fmt="none", ecolor=INK2, elinewidth=1, capsize=2)
        ax.set_axisbelow(True)
        ax.grid(axis="y", visible=False)
        for yi, vi in zip(y, v):
            ax.text(1.02, yi, f"{vi:.1%}", va="center", ha="left", color=INK, fontsize=8)
        ax.set_xlim(0, 1.15)
        ax.set_yticks(y)
        ax.set_yticklabels([LAB[n] for n in names])
        ax.set_title("training actors" if set_name == "train_actors" else "held-out actors", loc="left", fontsize=10)
        ax.set_xlabel("share of episodes ending in a breach (lower is better)")
    fig.suptitle("Fig. 6  Learned schedule vs. rules, scarce setting (300 paired test episodes; "
                 "error bar: SD over 5 seeds, rules have none)", x=0.01, ha="left", color=INK, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
