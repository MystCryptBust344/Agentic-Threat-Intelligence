"""
analysis_calibration.py - simulator calibrated to real attacker behaviour (E8, PREREGISTRATION.md section 12).

The attacker's per-attempt off-profile probability p_off_profile is set to 0.25 (default; 63% distinct
off-profile techniques), 0.15 (57% distinct, as in the 21 ATT&CK campaigns) and 1.0 (84.5% distinct, the closest
reachable to the 89% of the 19 dated AnnoCTR reports); rates matched on tuning seeds (section 8, 2026-12-23). Main environment, fresh seeds
8*10**12 + i, 300 paired episodes per actor set, same seeds in every condition. No defender is retrained;
the defenders' beliefs keep their own assumptions.

Part A  attribution (training actors, greedy playbook): end-of-episode rank of the true group among the 121
        training groups under KillChainBelief, from campaign-like evidence (distinct alerted techniques,
        counts split over platforms; primary) and from full alerts (as in 6g). Calibration criteria:
          K1  campaign-like top-5 at 0.15 inside the Wilson 95% interval of the real E5 top-5 (5/21)
          K2  campaign-like top-5 at 1.0 inside the Wilson 95% interval of the dated AnnoCTR top-5 (0/19)
Part B  defence (training and held-out actors): the defenders of 6i.
          D1  held-out, 1.0 (primary; 0.15 reported): learned schedule (kg) non-inferior to greedy_coverage (CI lower > -1.0 and
              breach <= greedy + 0.01)
          D2  learned schedule (kg) beats the flat DDQN at 0.15 and 1.0 (Holm over the two)
          D3  breach rates and paired change from 0.25, every defender

Writes results/calibration.json.
Usage:  python analysis_calibration.py [--episodes 300]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from dataclasses import replace

import numpy as np

import config as C
from analysis_actor_value import SETTINGS
from analysis_adaptive import run_condition
from analysis_campaigns import conservative_rank, platform_counts
from attribution import KillChainBelief
from baselines import GreedyCoverage
from env import CyberDefenseEnv
from evaluate import paired_test
from evaluate_schedule import ci95, make_plan, summarize
from kg_adapter import load_catalog

FRESH = 8 * 10**12
SMOKE = 10**12 + 90_000            # tuning seeds, for a code check only
RATES = (0.25, 0.15, 1.0)          # default; matches 57% distinct (campaigns); closest to 89% (AnnoCTR)
PRIMARY = 1.0                      # D1 primary (section 8, 2026-12-23 correction)
REAL = {"K1": {"rate": 0.15, "hits": 5, "n": 21, "source": "E5, 21 ATT&CK campaigns (results/campaigns.json)"},
        "K2": {"rate": 1.0, "hits": 0, "n": 19, "source": "E5 model on 19 dated AnnoCTR reports "
                                                          "(results/campaigns_v2_fresh.json, model e5)"}}


def wilson(k: int, n: int, z: float = 1.959964) -> list:
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [max(0.0, c - h), min(1.0, c + h)]


def holm(ps: dict) -> dict:
    items = sorted(ps.items(), key=lambda kv: kv[1])
    m, out, run = len(items), {}, 0.0
    for i, (k, p) in enumerate(items):
        run = max(run, min(1.0, (m - i) * p))
        out[k] = run
    return out


def play_greedy_recording(env, ep):
    """One greedy-playbook episode; records every technique the attacker chose (not only detected ones)."""
    obs, _ = env.reset(seed=ep["seed"], options={"actor": ep["actor"]})
    chosen = []
    orig = env.attacker.step

    def rec(net, rng):
        ev = orig(net, rng)
        if getattr(ev, "technique", -1) is not None and getattr(ev, "technique", -1) >= 0:
            chosen.append(int(ev.technique))
        return ev

    env.attacker.step = rec
    pol = GreedyCoverage()
    while True:
        obs, r, term, trunc, _ = env.step(pol.act(env, obs, env.action_mask()))
        if term or trunc:
            break
    env.attacker.step = orig
    return env.seen_tech_count.copy(), env.seen_tp_count.copy(), chosen


def summ_ranks(r: list) -> dict:
    r = np.array(r)
    return {"top1": float(np.mean(r == 1)), "top5": float(np.mean(r <= 5)), "top10": float(np.mean(r <= 10)),
            "mrr": float(np.mean(1.0 / r)), "median_rank": float(np.median(r)), "top5_hits": int((r <= 5).sum()),
            "n": int(len(r))}


def part_a(cat, n, base):
    pool = cat.train_actors
    kidx = {a: i for i, a in enumerate(pool)}
    out = {}
    for rate in RATES:
        env = CyberDefenseEnv(cat, replace(C.EnvConfig(), p_off_profile=rate), actor_pool=pool, known_actors=pool)
        kcb = KillChainBelief(cat, pool, env.tech_masks)
        ranks_c, ranks_f, off_att, off_dist, n_tech = [], [], [], [], []
        for ep in make_plan(pool, n, base):
            seen, tp_full, chosen = play_greedy_recording(env, ep)
            i = kidx[ep["actor"]]
            techs = [int(t) for t in np.nonzero(seen > 0)[0]]
            n_tech.append(len(techs))
            lp_c = kcb.log_posterior(platform_counts(cat, techs))[:-1] if techs else np.zeros(len(pool))
            ranks_c.append(conservative_rank(lp_c, [i]))
            ranks_f.append(conservative_rank(kcb.log_posterior(tp_full)[:-1], [i]))
            prof = cat.profiles[ep["actor"]] > 0
            if chosen:
                off_att.append(float(np.mean([not prof[t] for t in chosen])))
                d = sorted(set(chosen))
                off_dist.append(float(np.mean([not prof[t] for t in d])))
        out[str(rate)] = {"campaign_like": summ_ranks(ranks_c), "full_alerts": summ_ranks(ranks_f),
                          "realised_off_profile_per_attempt": float(np.mean(off_att)),
                          "realised_off_profile_distinct": float(np.mean(off_dist)),
                          "mean_distinct_alerted_techniques": float(np.mean(n_tech))}
        s = out[str(rate)]
        print(f"[A] p_off {rate}: campaign-like top1/top5 {s['campaign_like']['top1']:.3f}/{s['campaign_like']['top5']:.3f}"
              f"  full {s['full_alerts']['top1']:.3f}/{s['full_alerts']['top5']:.3f}"
              f"  realised off-profile (distinct) {s['realised_off_profile_distinct']:.3f}", flush=True)
    k = {}
    for name, ref in REAL.items():
        ci = wilson(ref["hits"], ref["n"])
        sim = out[str(ref["rate"])]["campaign_like"]["top5"]
        k[name] = {"p_off": ref["rate"], "sim_campaign_like_top5": sim, "real_top5": ref["hits"] / ref["n"],
                   "real_wilson95": ci, "real_source": ref["source"], "met": bool(ci[0] <= sim <= ci[1])}
    out["criteria"] = k
    out["reproduces_real"] = bool(all(v["met"] for v in k.values()))
    return out


def part_b(cat, n, base):
    res = {}
    for set_name, pool in (("train_actors", cat.train_actors), ("heldout_actors", cat.heldout_actors)):
        plan = make_plan(pool, n, base)
        conds, ep_ret, ep_br = {}, {}, {}
        for rate in RATES:
            raw = run_condition(cat, replace(SETTINGS["current"], p_off_profile=rate), pool, plan)
            st = {}
            for name, eps in raw.items():
                st[name], r, b, _ = summarize(eps)
                ep_ret[(rate, name)], ep_br[(rate, name)] = r, b
            conds[str(rate)] = st
            print(f"[B {set_name}] p_off {rate}: " + "  ".join(
                f"{k}: {v['normalized_return']['mean']:.3f}/{v['breach_rate']['mean']:.3f}" for k, v in st.items()),
                flush=True)
        tests = {}
        for rate in (0.15, 1.0):
            d = ep_ret[(rate, "rl_kg")] - ep_ret[(rate, "greedy_coverage")]
            br_kg, br_g = float(ep_br[(rate, "rl_kg")].mean()), float(ep_br[(rate, "greedy_coverage")].mean())
            d2 = paired_test(ep_ret[(rate, "rl_kg")], ep_ret[(rate, "ddqn_flat")])
            tests[str(rate)] = {
                "D1": {"paired_episodes": paired_test(ep_ret[(rate, "rl_kg")], ep_ret[(rate, "greedy_coverage")]),
                       "diff_ci95": ci95(d), "breach_rate": br_kg, "breach_rate_greedy": br_g,
                       "met": bool(ci95(d)[0] > -1.0 and br_kg <= br_g + 0.01)},
                "D2": {"paired_episodes": d2,
                       "breach_rate_diff": float(ep_br[(rate, "rl_kg")].mean() - ep_br[(rate, "ddqn_flat")].mean())},
                "D3": {name: {"return_change": paired_test(ep_ret[(rate, name)], ep_ret[(0.25, name)]),
                              "breach_change": float(ep_br[(rate, name)].mean() - ep_br[(0.25, name)].mean())}
                       for name in conds[str(rate)]}}
        raw_p = {r: tests[r]["D2"]["paired_episodes"]["p"] for r in tests}
        adj = holm(raw_p)
        for r in tests:
            tests[r]["D2"]["p_holm"] = adj[r]
            tests[r]["D2"]["met"] = bool(tests[r]["D2"]["paired_episodes"]["mean_diff"] > 0 and adj[r] < 0.05)
        res[set_name] = {"episodes": n, "conditions": conds, "tests": tests}
        for r in tests:
            t = tests[r]
            print(f"   p_off {r}: D1 met={t['D1']['met']} (CI {t['D1']['diff_ci95']}, breach {t['D1']['breach_rate']:.3f} "
                  f"vs {t['D1']['breach_rate_greedy']:.3f})  D2 Holm p={t['D2']['p_holm']:.3g} met={t['D2']['met']}",
                  flush=True)
    return res


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--episodes", type=int, default=300)
    p.add_argument("--smoke", action="store_true", help="code check on tuning seeds; writes nothing")
    a = p.parse_args()
    base = SMOKE if a.smoke else FRESH
    out_path = os.path.join(C.RESULTS_DIR, "calibration.json")
    if os.path.exists(out_path) and not a.smoke:
        raise SystemExit("results/calibration.json exists: the fresh seeds 8*10**12 are used once (section 12)")
    t0 = time.time()
    cat = load_catalog()
    res = {"preregistration": "PREREGISTRATION.md section 12 (E8), fixed 2026-12-23",
           "seeds": f"fresh {FRESH} + i", "rates": list(RATES), "primary_rate": PRIMARY,
           "A_attribution": part_a(cat, a.episodes, base)}
    res["B_defence"] = part_b(cat, a.episodes, base)
    res["minutes"] = round((time.time() - t0) / 60, 1)
    if not a.smoke:
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
        print(f"wrote results/calibration.json in {res['minutes']} min")
    else:
        print(f"smoke run on tuning seeds ({a.episodes} episodes): nothing written")


if __name__ == "__main__":
    main()
