"""
analysis_forecast.py - step D of PREREGISTRATION.md: does the Phase 2 forecast help a defender?

The attacker is one of the 31 test-window groups (ATT&CK groups that MITRE gave new technique links
from 2023 on) and draws techniques from its FULL ATT&CK 19.1 profile. The defender is `belief_greedy`,
code unchanged; only the actor -> technique knowledge its belief is built from is swapped:
    STALE      each group's links created before 2023-01-01
    BASELINE   STALE + top-k links of the best non-learned forecaster (group-kNN k=20, step C)
    FORECAST   STALE + top-k links of the Phase 2 temporal forecaster (step C, trained before 2023)
    ORACLE     the full 19.1 profile (upper bound; reads the future)
The environment, the attacker and the false alerts always use the full 19.1 catalog. Hypotheses: catalog
groups with >= 1 link before 2023-01-01 (same set for all four). Setting: `scarce` (primary).

Modes
  --phase dev    development seeds 6*10**12 + i: headroom check (ORACLE vs STALE) and choice of k in
                 {5, 10, 20}; FORECAST vs BASELINE reported as exploratory. Writes
                 results/forecast_defence_dev.json.
  --phase test   seeds 7*10**12 + i, ONCE: E3 (FORECAST vs BASELINE) and E4. Only if the headroom check
                 passed. Writes results/forecast_defence.json.

Inputs: ../phase2/runs/dated_attack (dated graph) and ../phase2/runs/forecast/scores_test.pt.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import replace

import numpy as np
import torch

import config as C
from analysis_actor_value import SETTINGS
from baselines import make_baseline
from belief import ActorBelief
from env import CyberDefenseEnv
from kg_adapter import load_catalog
from train import run_episode

sys.path.insert(0, C.PHASE2_DIR)
import dated_attack as DA  # noqa: E402

DEV_BASE, TEST_BASE = 6 * 10 ** 12, 7 * 10 ** 12
KS = (5, 10, 20)
SOURCES = ("STALE", "BASELINE", "FORECAST", "ORACLE")
SCORES_PATH = os.path.join(C.PHASE2_DIR, "runs", "forecast", "scores_test.pt")


def build_knowledge(cat, k: int):
    """Knowledge matrices [A, T] for the four sources, the test-window attacker pool and hypotheses."""
    g, wins = DA.load()
    w = wins["test"]
    sc = torch.load(SCORES_PATH, map_location="cpu", weights_only=False)
    assert sc["node_ids"] == g.node_ids, "forecast scores were made on a different dated graph"
    dpos = {n: i for i, n in enumerate(g.node_ids)}
    t_d = np.array([dpos.get(t, -1) for t in cat.tech_ids])          # catalog technique -> dated node
    a_d = np.array([dpos.get(a, -1) for a in cat.actor_ids])
    assert (t_d >= 0).all() and (a_d >= 0).all(), "catalog ids missing from the dated graph"
    d2t = {int(d): i for i, d in enumerate(t_d)}
    stale = np.zeros_like(cat.profiles)
    for ai, d in enumerate(a_d):
        for tech in sc["old"].get(int(d), ()):
            if tech in d2t:
                stale[ai, d2t[tech]] = 1.0
    known = [a for a in range(cat.A) if stale[a].sum() > 0]
    cand = set(int(x) for x in sc["candidates"].tolist())
    gpos = {int(d): i for i, d in enumerate(sc["groups"])}

    def add_top(scores):
        K = stale.copy()
        for ai, d in enumerate(a_d):
            if int(d) not in gpos:
                continue
            s = scores[gpos[int(d)]].double()
            order = torch.argsort(s, descending=True).tolist()
            added = 0
            for node in order:
                if node in cand and node in d2t and K[ai, d2t[node]] == 0:
                    K[ai, d2t[node]] = 1.0
                    added += 1
                    if added == k:
                        break
        return K

    know = {"STALE": stale, "BASELINE": add_top(sc["baseline"]), "FORECAST": add_top(sc["tgn"]),
            "ORACLE": (cat.profiles > 0).astype(np.float32)}
    pool_d = sorted({int(a) for a, _ in w.targets.tolist()})
    a_by_d = {int(d): ai for ai, d in enumerate(a_d)}
    pool = [a_by_d[d] for d in pool_d if d in a_by_d]
    assert len(pool) == len(pool_d) == 31, f"expected the 31 test-window groups, got {len(pool)}"
    # how many of each source's added links are correct (in the 19.1 profile)?
    full = cat.profiles > 0
    added = {s: {"added": int(((know[s] > 0) & (stale == 0))[pool].sum()),
                 "correct": int(((know[s] > 0) & (stale == 0) & full)[pool].sum())} for s in SOURCES}
    return know, pool, known, added, sc["baseline_name"]


def play(cat, cfg, know, pool, known, base: int, n: int):
    """Returns {source: {"return": [...], "breach": [...]}} on paired episodes."""
    out = {}
    env = CyberDefenseEnv(cat, cfg, actor_pool=pool, known_actors=known)
    plan = [{"seed": base + i, "actor": pool[i % len(pool)]} for i in range(n)]
    for s, K in know.items():
        env.belief = ActorBelief(replace(cat, profiles=K.astype(np.float32)), known,
                                 cfg.belief_epsilon, cfg.belief_prior_unknown)
        pol = make_baseline("belief_greedy")
        res = [run_episode(env, lambda o, m: pol.act(env, o, m), ep["seed"], ep["actor"]) for ep in plan]
        assert sum(r["invalid_actions"] for r in res) == 0
        out[s] = {"return": [float(r["return"]) for r in res], "breach": [float(r["breach"]) for r in res],
                  "normalized_return": [float(r["normalized_return"]) for r in res]}
    return out


def ttest(a, b):
    from scipy.stats import ttest_rel
    a, b = np.asarray(a), np.asarray(b)
    d = a - b
    return {"mean_diff": float(d.mean()), "se": float(d.std(ddof=1) / np.sqrt(len(d))),
            "p_one_sided": float(ttest_rel(a, b, alternative="greater").pvalue) if d.std() > 0 else 1.0,
            "n": int(len(d))}


def summary(res):
    return {s: {"return": float(np.mean(v["return"])), "breach_rate": float(np.mean(v["breach"])),
                "normalized_return": float(np.mean(v["normalized_return"]))} for s, v in res.items()}


def run_dev(cat, n):
    cfg = SETTINGS["scarce"]
    t0 = time.time()
    per_k, headroom = {}, None
    for k in KS:
        know, pool, known, added, bname = build_knowledge(cat, k)
        res = play(cat, cfg, know, pool, known, DEV_BASE, n)
        per_k[k] = {"summary": summary(res), "added_links": added,
                    "forecast_vs_baseline_exploratory": ttest(res["FORECAST"]["return"], res["BASELINE"]["return"]),
                    "mean_return_baseline_and_forecast": float(np.mean(res["BASELINE"]["return"] + res["FORECAST"]["return"]))}
        if headroom is None:          # STALE and ORACLE do not depend on k
            headroom = ttest(res["ORACLE"]["return"], res["STALE"]["return"])
            headroom["oracle_minus_stale_breach"] = float(np.mean(res["ORACLE"]["breach"]) - np.mean(res["STALE"]["breach"]))
        s = per_k[k]["summary"]
        print(f"[dev k={k}] " + "  ".join(f"{x}: {s[x]['return']:.2f}/{s[x]['breach_rate']:.1%}" for x in SOURCES)
              + f"  | added correct: B {added['BASELINE']['correct']}/{added['BASELINE']['added']}, "
                f"F {added['FORECAST']['correct']}/{added['FORECAST']['added']}", flush=True)
    k_star = max(KS, key=lambda k: per_k[k]["mean_return_baseline_and_forecast"])
    passed = headroom["p_one_sided"] < 0.05 and headroom["mean_diff"] > 0
    out = {"preregistration": "PREREGISTRATION.md step D, development seeds 6*10**12 + i",
           "setting": "scarce", "env_config": cfg.to_dict(), "episodes": n,
           "attacker_pool": [cat.actor_names[a] for a in pool], "hypotheses": len(known),
           "baseline_forecaster": bname, "headroom_oracle_vs_stale": headroom, "headroom_passed": passed,
           "k_chosen": k_star, "per_k": {str(k): v for k, v in per_k.items()},
           "minutes": round((time.time() - t0) / 60, 1)}
    with open(os.path.join(C.RESULTS_DIR, "forecast_defence_dev.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"headroom ORACLE - STALE: {headroom['mean_diff']:+.3f} return/episode, p = {headroom['p_one_sided']:.2g}"
          f" -> {'PASSED' if passed else 'NOT passed (E3 would be uninformative)'}; k chosen = {k_star}")


def run_test(cat, n):
    path = os.path.join(C.RESULTS_DIR, "forecast_defence.json")
    if os.path.exists(path):
        raise SystemExit("forecast_defence.json exists: the E3 test seeds have been used already.")
    with open(os.path.join(C.RESULTS_DIR, "forecast_defence_dev.json"), encoding="utf-8") as f:
        dev = json.load(f)
    if not dev["headroom_passed"]:
        raise SystemExit("headroom check did not pass: E3 is reported as 'no headroom' (stop rule 1).")
    k = dev["k_chosen"]
    cfg = SETTINGS["scarce"]
    t0 = time.time()
    know, pool, known, added, bname = build_knowledge(cat, k)
    res = play(cat, cfg, know, pool, known, TEST_BASE, n)
    r = {s: np.asarray(v["return"]) for s, v in res.items()}
    e3 = ttest(r["FORECAST"], r["BASELINE"])
    gap = r["ORACLE"] - r["STALE"]
    rng = np.random.default_rng(0)
    boots = []
    for _ in range(2000):
        i = rng.integers(0, n, n)
        den = gap[i].mean()
        boots.append((r["FORECAST"][i] - r["STALE"][i]).mean() / den if den != 0 else np.nan)
    e4 = {"gap_closed": float((r["FORECAST"] - r["STALE"]).mean() / gap.mean()) if gap.mean() != 0 else None,
          "ci95": [float(np.nanpercentile(boots, 2.5)), float(np.nanpercentile(boots, 97.5))]}
    out = {"preregistration": "PREREGISTRATION.md step D, test seeds 7*10**12 + i (used once)",
           "setting": "scarce", "k": k, "episodes": n, "baseline_forecaster": bname,
           "summary": summary(res), "added_links": added,
           "E3": {**e3, "met_raw": e3["p_one_sided"] < 0.05,
                  "note": "Holm over E1, E3, E5 is applied in the final report"},
           "E4": e4, "oracle_vs_stale": ttest(r["ORACLE"], r["STALE"]),
           "forecast_vs_stale": ttest(r["FORECAST"], r["STALE"]),
           "minutes": round((time.time() - t0) / 60, 1)}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(json.dumps({k_: out[k_] for k_ in ("summary", "E3", "E4", "oracle_vs_stale")}, indent=1))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--phase", choices=("dev", "test"), required=True)
    p.add_argument("--episodes", type=int, default=300)
    a = p.parse_args()
    cat = load_catalog()
    os.makedirs(C.RESULTS_DIR, exist_ok=True)
    (run_dev if a.phase == "dev" else run_test)(cat, a.episodes)


if __name__ == "__main__":
    main()
