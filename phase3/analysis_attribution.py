"""
analysis_attribution.py - can the defender work out WHO is attacking from alerts, and does
acting on it help? (results/README.md section 6d)

Part A - attribution diagnostics (current environment, greedy_coverage defender, test seeds):
  who   rank of the true group in the belief (known groups only, so training actors only),
        after n alerts, with the real noisy alerts and with a perfect sensor (every attack
        attempt seen, no false alerts) as a ceiling
  what  how well the next attack attempt is predicted (log-likelihood gain over a
        frequency guess, nats per attempt) by: the environment's belief, HardenAhead's matched
        belief, and the true group's profile (ceiling); training AND held-out actors

Part B - the pre-registered confirmation of "harden ahead" (scarce setting, test seeds, 300
  paired episodes per actor set; hypotheses H1-H3 are written in results/README.md 6d).

Writes results/attribution.json, results/harden_ahead.json, results/fig5_harden_ahead.png.

Usage:  python analysis_attribution.py [--episodes 300]
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

import config as C
from analysis_actor_value import SETTINGS
from baselines import HardenAhead, make_baseline
from env import CyberDefenseEnv
from evaluate import episode_plan, paired_test
from kg_adapter import load_catalog
from train import run_episode

CHECKPOINTS = (1, 3, 5, 10, 20, 40)


class HardenAheadOracle(HardenAhead):
    """UPPER BOUND ONLY: same schedule, ranked by the TRUE group's profile (reads the hidden actor)."""

    def __init__(self):
        super().__init__("greedy", name="harden_ahead_oracle")

    def predicted(self, env):
        q = env.cat.profiles[env.actor].astype(np.float64)
        return q / q.sum()


def make_policy(name):
    return HardenAheadOracle() if name == "harden_ahead_oracle" else make_baseline(name)


# ── part A ─────────────────────────────────────────────────────────────────────
def attribution(cat, n_episodes: int) -> dict:
    out = {}
    ha = HardenAhead("belief")
    for set_name, pool in (("train_actors", cat.train_actors), ("heldout_actors", cat.heldout_actors)):
        env = CyberDefenseEnv(cat, C.EnvConfig(), actor_pool=pool, known_actors=cat.train_actors)
        tb = ha._tables(env)
        kidx = {a: i for i, a in enumerate(env.known_actors)}
        freq = tb["freq"] + 1.0
        freq /= freq.sum()
        bel = env.belief
        q_env = np.exp(bel.loglik[:-1])                       # [K, T] the env belief's per-actor likelihoods
        ranks_noisy = {c: [] for c in CHECKPOINTS}
        ranks_perfect = {c: [] for c in CHECKPOINTS}
        end_noisy, end_perfect = [], []
        gain = {"belief_env": 0.0, "belief_matched": 0.0, "true_group": 0.0}
        n_att, n_real, n_false = 0, [], []
        for ep in episode_plan(pool, n_episodes):
            obs, info = env.reset(seed=ep["seed"], options={"actor": ep["actor"]})
            pol = make_baseline("greedy_coverage")
            true_q = tb["Q"][kidx[ep["actor"]]] if ep["actor"] in kidx else None
            prof = cat.profiles[ep["actor"]].astype(np.float64)
            true_m = (1 - ha.eps) * prof / prof.sum() + ha.eps * freq       # ceiling for held-out too
            attempts, nr, nf, seen = [], 0, 0, 0
            while True:
                p_env = bel.next_technique()
                p_mat = ha.predicted(env)
                obs, r, term, trunc, step = env.step(pol.act(env, obs, env.action_mask()))
                for ev in step["events"]:
                    t = ev["technique"]
                    if t < 0:
                        continue
                    attempts.append(t)
                    gain["belief_env"] += np.log(p_env[t]) - np.log(freq[t])
                    gain["belief_matched"] += np.log(p_mat[t]) - np.log(freq[t])
                    gain["true_group"] += np.log(true_m[t]) - np.log(freq[t])
                    n_att += 1
                for al in step["alerts"]:
                    nf += al["false_alert"]
                    nr += not al["false_alert"]
                if ep["actor"] in kidx:
                    post = bel.posterior[:-1]
                    rank = int((post > post[kidx[ep["actor"]]]).sum()) + 1
                    for c in CHECKPOINTS:
                        if seen < c <= bel.n_alerts:
                            ranks_noisy[c].append(rank)
                    seen = bel.n_alerts
                if term or trunc:
                    break
            n_real.append(nr)
            n_false.append(nf)
            if ep["actor"] in kidx:
                post = bel.posterior[:-1]
                end_noisy.append(int((post > post[kidx[ep["actor"]]]).sum()) + 1)
                lp = np.log(np.full(len(kidx), 1.0 / len(kidx)))
                for i, t in enumerate(attempts, 1):                    # perfect sensor ceiling
                    lp = lp + np.log(q_env[:, t])
                    if i in ranks_perfect:
                        ranks_perfect[i].append(int((lp > lp[kidx[ep["actor"]]]).sum()) + 1)
                end_perfect.append(int((lp > lp[kidx[ep["actor"]]]).sum()) + 1)

        def acc(d):
            return {str(c): {"top1": float(np.mean(np.array(v) == 1)), "top5": float(np.mean(np.array(v) <= 5)),
                             "n": len(v)} for c, v in d.items() if v}
        res = {"episodes": n_episodes, "alerts_per_episode": {"real": float(np.mean(n_real)),
                                                              "false": float(np.mean(n_false))},
               "next_attempt_loglik_gain_nats": {k: v / max(1, n_att) for k, v in gain.items()},
               "attempts": n_att}
        if end_noisy:
            res["who_noisy_alerts"] = acc(ranks_noisy)
            res["who_noisy_alerts"]["end"] = {"top1": float(np.mean(np.array(end_noisy) == 1)),
                                              "top5": float(np.mean(np.array(end_noisy) <= 5)), "n": len(end_noisy)}
            res["who_perfect_sensor"] = acc(ranks_perfect)
            res["who_perfect_sensor"]["end"] = {"top1": float(np.mean(np.array(end_perfect) == 1)),
                                                "top5": float(np.mean(np.array(end_perfect) <= 5)),
                                                "n": len(end_perfect)}
        else:
            res["who"] = "not applicable: held-out groups are not belief hypotheses by design"
        out[set_name] = res
        print(f"[A/{set_name}] what (nats/attempt): " +
              ", ".join(f"{k} {v:+.3f}" for k, v in res["next_attempt_loglik_gain_nats"].items()), flush=True)
        if "who_noisy_alerts" in res:
            print("   who (noisy, top1/top5): " + ", ".join(
                f"n={c}: {v['top1']:.2f}/{v['top5']:.2f}" for c, v in res["who_noisy_alerts"].items()), flush=True)
    return out


# ── part B ─────────────────────────────────────────────────────────────────────
DEFENDERS = ("greedy_coverage", "harden_ahead_greedy", "harden_ahead_belief", "harden_ahead_oracle", "harden_2u1c")
HYPOTHESES = {"H1": ("harden_ahead_belief", "harden_ahead_greedy"),
              "H2": ("harden_ahead_oracle", "harden_ahead_belief"),
              "H3": ("harden_2u1c", "harden_ahead_belief")}


def confirm(cat, n_episodes: int) -> dict:
    cfg = SETTINGS["scarce"]
    out = {"env_config": cfg.to_dict(), "hypotheses": {k: f"{a} vs {b}" for k, (a, b) in HYPOTHESES.items()},
           "sets": {}}
    for set_name, pool in (("train_actors", cat.train_actors), ("heldout_actors", cat.heldout_actors)):
        env = CyberDefenseEnv(cat, cfg, actor_pool=pool, known_actors=cat.train_actors)
        plan = episode_plan(pool, n_episodes)
        ret, brc, stats = {}, {}, {}
        for name in DEFENDERS:
            pol = make_policy(name)
            eps = [run_episode(env, lambda o, m, p=pol: p.act(env, o, m), e["seed"], e["actor"]) for e in plan]
            ret[name] = np.array([e["return"] for e in eps])
            brc[name] = np.array([float(e["breach"]) for e in eps])
            nr = np.array([e["normalized_return"] for e in eps])
            stats[name] = {"normalized_return": {"mean": float(nr.mean()), "se": float(nr.std(ddof=1) / np.sqrt(len(nr)))},
                           "breach_rate": {"mean": float(brc[name].mean()),
                                           "se": float(brc[name].std(ddof=1) / np.sqrt(len(nr)))},
                           "mean_compromise": float(np.mean([e["mean_compromise"] for e in eps])),
                           "invalid_actions": int(sum(e["invalid_actions"] for e in eps))}
        tests = {h: {"comparison": f"{a} vs {b}", "return": paired_test(ret[a], ret[b]),
                     "breach_rate_diff": float(brc[a].mean() - brc[b].mean())} for h, (a, b) in HYPOTHESES.items()}
        tests["ref_belief_vs_greedy_coverage"] = {"comparison": "harden_ahead_belief vs greedy_coverage",
                                                  "return": paired_test(ret["harden_ahead_belief"], ret["greedy_coverage"]),
                                                  "breach_rate_diff": float(brc["harden_ahead_belief"].mean()
                                                                            - brc["greedy_coverage"].mean())}
        out["sets"][set_name] = {"episodes": n_episodes, "n_actors": len(pool), "defenders": stats, "tests": tests}
        print(f"[B/{set_name}] " + "  ".join(f"{n}: {stats[n]['normalized_return']['mean']:.3f}/"
                                              f"{stats[n]['breach_rate']['mean']:.3f}" for n in DEFENDERS), flush=True)
        for h, t in tests.items():
            print(f"   {h}: {t['comparison']}: diff {t['return']['mean_diff']:+.2f}  p={t['return']['p']:.3g}  "
                  f"breach diff {t['breach_rate_diff']:+.3f}", flush=True)
    return out


def figure(res: dict, path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
    COL = {"greedy_coverage": "#8a8a8a", "harden_ahead_greedy": "#257de0", "harden_ahead_belief": "#00b894",
           "harden_ahead_oracle": "#f2a600", "harden_2u1c": "#f47230"}
    LAB = {"greedy_coverage": "Greedy playbook (reference)", "harden_ahead_greedy": "Harden ahead, no attribution",
           "harden_ahead_belief": "Harden ahead, attribution from alerts",
           "harden_ahead_oracle": "Harden ahead, true actor (upper bound)",
           "harden_2u1c": "2 user + 1 critical, no attribution"}
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.titlecolor": INK, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8})
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4), sharey=True)
    for ax, set_name in zip(axes, ("train_actors", "heldout_actors")):
        st = res["sets"][set_name]["defenders"]
        names = list(DEFENDERS)
        v = [st[n]["breach_rate"]["mean"] for n in names]
        e = [st[n]["breach_rate"]["se"] for n in names]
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
    fig.suptitle("Fig. 5  Harden ahead: pre-registered test, scarce setting (300 paired test episodes; error bar: SE)",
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
    os.makedirs(C.RESULTS_DIR, exist_ok=True)
    meta = {"seeds": "test seeds 2*10**12 + i (evaluate.episode_plan)",
            "catalog_inputs": {k: cat.meta.get(k) for k in ("snapshot_sha256", "attack_sha256")}}
    att = attribution(cat, a.episodes)
    with open(os.path.join(C.RESULTS_DIR, "attribution.json"), "w", encoding="utf-8") as f:
        json.dump({**meta, **att}, f, indent=2)
    conf = confirm(cat, a.episodes)
    conf.update(meta)
    conf["minutes"] = round((time.time() - t0) / 60, 1)
    with open(os.path.join(C.RESULTS_DIR, "harden_ahead.json"), "w", encoding="utf-8") as f:
        json.dump(conf, f, indent=2)
    figure(conf, os.path.join(C.RESULTS_DIR, "fig5_harden_ahead.png"))
    print(f"wrote results/attribution.json, results/harden_ahead.json, results/fig5_harden_ahead.png "
          f"in {conf['minutes']} min")


if __name__ == "__main__":
    main()
