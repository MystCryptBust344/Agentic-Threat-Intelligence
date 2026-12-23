"""
analysis_campaigns.py - E5 of PREREGISTRATION.md: attribution on REAL ATT&CK campaigns.

Every earlier attribution number (results/README.md 6g, 93.3% top-1) was measured on attacks the
simulator generated from the same group profiles the belief reads. Here the evidence is the technique
list of a real ATT&CK campaign (a `campaign` object with `uses` links), and the answer is the group
the campaign is `attributed-to` in ATT&CK 19.1. More than half of the campaigns' techniques are not
in the group's profile, so the test is not circular by construction.

Belief: attribution.KillChainBelief, code unchanged, default parameters, with ALL catalog groups as
hypotheses (a defender knows every ATT&CK group). A campaign has no host platforms and no order, so
its techniques are a bag: each technique adds a count of 1, split evenly over the catalog platforms it
runs on (all platforms if it lists none of them). Rank of the true group = 1 + number of other groups
whose log-posterior is >= its own (ties count against it).

Confirmatory (E5): top-5 hits vs chance 5 / A, exact one-sided binomial test. The Holm correction
over E1, E3 and E5 is applied when all three exist (PREREGISTRATION.md section 6).
Secondary: top-1 / top-10 / MRR; two simple baselines (Jaccard overlap with the profile; largest
profile first); only the campaign techniques NOT in the group's profile; and profiles rebuilt from the
group -> technique links created BEFORE the campaign object was created ("dated profiles").

Writes results/campaigns.json.

Usage:  python analysis_campaigns.py
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import replace
from typing import Dict, List

import numpy as np

import config as C
from attacker import build_technique_masks
from attribution import KillChainBelief
from kg_adapter import load_catalog, sha256_file

MIN_TECHNIQUES = 3          # PREREGISTRATION.md section 3: campaigns with 3 or more techniques
TOPK = 5                    # confirmatory cut-off (E5)


def _live(o: Dict) -> bool:
    return not o.get("revoked", False) and not o.get("x_mitre_deprecated", False)


def _stix(node_id: str) -> str:
    return node_id.split("::", 1)[1] if "::" in node_id else node_id


def binom_sf(k: int, n: int, p: float) -> float:
    """P(X >= k) for X ~ Binomial(n, p), exact."""
    return float(min(1.0, sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k, n + 1))))


def platform_counts(cat, techniques: List[int]) -> np.ndarray:
    """Bag of techniques -> [P, T] counts; each technique's count of 1 is split over its platforms."""
    P = len(C.PLATFORMS)
    tp = np.zeros((P, cat.T))
    for t in techniques:
        plats = [i for i, p in enumerate(C.PLATFORMS) if p in cat.tech_platforms[t]] or list(range(P))
        tp[plats, t] += 1.0 / len(plats)
    return tp


def conservative_rank(scores: np.ndarray, true_pos: List[int]) -> int:
    """Best rank among the true groups; ties with other groups count against the true group."""
    best = None
    for a in true_pos:
        others = np.delete(scores, a)
        r = int((others >= scores[a]).sum()) + 1
        best = r if best is None else min(best, r)
    return best


def load_campaigns(cat) -> Dict:
    with open(C.ATTACK_JSON_PATH, "r", encoding="utf-8") as f:
        objs = json.load(f)["objects"]
    actor_pos = {_stix(a): i for i, a in enumerate(cat.actor_ids)}
    tech_pos = {_stix(t): i for i, t in enumerate(cat.tech_ids)}
    camps = {o["id"]: o for o in objs if o.get("type") == "campaign" and _live(o)}
    rels = [o for o in objs if o.get("type") == "relationship" and _live(o)]
    c_tech: Dict[str, set] = {}
    c_group: Dict[str, set] = {}
    c_group_any: Dict[str, set] = {}
    link_created: Dict[tuple, str] = {}            # (actor_pos, tech_pos) -> created of the group link
    for r in rels:
        s, t, rt = r["source_ref"], r["target_ref"], r["relationship_type"]
        if s in camps and rt == "uses" and t.startswith("attack-pattern--") and t in tech_pos:
            c_tech.setdefault(s, set()).add(tech_pos[t])
        elif s in camps and rt == "attributed-to" and t.startswith("intrusion-set--"):
            c_group_any.setdefault(s, set()).add(t)
            if t in actor_pos:
                c_group.setdefault(s, set()).add(actor_pos[t])
        elif rt == "uses" and s in actor_pos and t in tech_pos:
            key = (actor_pos[s], tech_pos[t])
            link_created[key] = min(link_created.get(key, r["created"]), r["created"])
    out, excluded = [], {"not_attributed": 0, "group_not_in_catalog": 0, "too_few_techniques": 0}
    for cid in sorted(camps, key=lambda c: camps[c].get("external_references", [{}])[0].get("external_id", c)):
        o = camps[cid]
        if cid not in c_group_any:
            excluded["not_attributed"] += 1
            continue
        if cid not in c_group:
            excluded["group_not_in_catalog"] += 1
            continue
        techs = sorted(c_tech.get(cid, set()))
        if len(techs) < MIN_TECHNIQUES:
            excluded["too_few_techniques"] += 1
            continue
        ext = next((e.get("external_id") for e in o.get("external_references", [])
                    if e.get("source_name") == "mitre-attack"), cid)
        out.append({"id": ext, "name": o.get("name"), "created": o["created"],
                    "first_seen": o.get("first_seen"), "groups": sorted(c_group[cid]), "techniques": techs})
    return {"campaigns": out, "excluded": excluded, "link_created": link_created,
            "n_campaigns_live": len(camps)}


def evaluate(cat, masks, campaigns: List[Dict], subset: str, dated: Dict = None) -> Dict:
    """Ranks of the true group under KillChainBelief and two baselines, for one evidence subset."""
    A = cat.A
    known = list(range(A))
    base_kcb = None if dated else KillChainBelief(cat, known, masks)
    prof = cat.profiles > 0
    sizes = prof.sum(1)
    rows = []
    for c in campaigns:
        if dated:
            dprof = np.zeros_like(cat.profiles)
            for (a, t), created in dated.items():
                if created < c["created"]:
                    dprof[a, t] = cat.profiles[a, t]
            dcat = replace(cat, profiles=dprof)
            kcb = KillChainBelief(dcat, known, masks)
            p_use = dprof > 0
        else:
            kcb, p_use = base_kcb, prof
        techs = list(c["techniques"])
        if subset == "not_in_profile":
            inprof = p_use[c["groups"]].any(0)
            techs = [t for t in techs if not inprof[t]]
            if len(techs) < MIN_TECHNIQUES:
                continue
        tp = platform_counts(cat, techs)
        lp = kcb.log_posterior(tp)[:-1]                       # known groups only, 'unknown' dropped
        bag = np.zeros(cat.T, dtype=bool)
        bag[techs] = True
        inter = (p_use & bag[None]).sum(1)
        union = (p_use | bag[None]).sum(1)
        jac = np.where(union > 0, inter / np.maximum(union, 1), 0.0)
        rows.append({
            "campaign": c["id"], "name": c["name"], "true_groups": [cat.actor_names[a] for a in c["groups"]],
            "n_techniques": len(techs),
            "in_profile": int(p_use[c["groups"]].any(0)[techs].sum()),
            "rank_killchain": conservative_rank(lp, c["groups"]),
            "rank_jaccard": conservative_rank(jac, c["groups"]),
            "rank_largest_profile": conservative_rank(p_use.sum(1).astype(float), c["groups"]),
            "top3_killchain": [cat.actor_names[a] for a in np.argsort(-lp)[:3]],
        })
    n = len(rows)
    p0 = TOPK / A

    def summ(key):
        r = np.array([row[key] for row in rows]) if rows else np.array([])
        if n == 0:
            return {"n": 0}
        return {"n": n, "top1": float(np.mean(r == 1)), "top5": float(np.mean(r <= 5)),
                "top10": float(np.mean(r <= 10)), "mrr": float(np.mean(1.0 / r)),
                "median_rank": float(np.median(r)), "top5_hits": int((r <= 5).sum())}

    res = {"n": n, "chance_top5": p0, "killchain": summ("rank_killchain"), "jaccard": summ("rank_jaccard"),
           "largest_profile": summ("rank_largest_profile"), "rows": rows}
    if n:
        k = res["killchain"]["top5_hits"]
        res["binomial_p_top5_vs_chance"] = binom_sf(k, n, p0)
    return res


def main():
    cat = load_catalog()
    masks = build_technique_masks(cat)
    data = load_campaigns(cat)
    camps = data["campaigns"]
    print(f"[campaigns] live {data['n_campaigns_live']}, usable {len(camps)}, excluded {data['excluded']}")
    results = {
        "preregistration": "PREREGISTRATION.md (E5), fixed 2026-12-22",
        "hypotheses_known_groups": cat.A,
        "attack_version": cat.meta.get("attack_version"),
        "attack_sha256": sha256_file(C.ATTACK_JSON_PATH),
        "n_campaigns_live": data["n_campaigns_live"],
        "excluded": data["excluded"],
        "campaigns": [{k: c[k] for k in ("id", "name", "created", "first_seen")} |
                      {"groups": [cat.actor_names[a] for a in c["groups"]], "n_techniques": len(c["techniques"])}
                      for c in camps],
        "primary_all_techniques": evaluate(cat, masks, camps, "all"),
        "secondary_not_in_profile": evaluate(cat, masks, camps, "not_in_profile"),
        "secondary_dated_profiles": evaluate(cat, masks, camps, "all", dated=data["link_created"]),
        "secondary_dated_not_in_profile": evaluate(cat, masks, camps, "not_in_profile", dated=data["link_created"]),
    }
    pr = results["primary_all_techniques"]
    results["E5"] = {"top5_hits": pr["killchain"]["top5_hits"], "n": pr["n"], "chance": pr["chance_top5"],
                     "p_raw": pr.get("binomial_p_top5_vs_chance"),
                     "note": "Holm over E1, E3, E5 is applied when all three are available"}
    os.makedirs(C.RESULTS_DIR, exist_ok=True)
    path = os.path.join(C.RESULTS_DIR, "campaigns.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    for key in ("primary_all_techniques", "secondary_not_in_profile", "secondary_dated_profiles",
                "secondary_dated_not_in_profile"):
        r = results[key]
        print(f"\n{key}: n={r['n']}  chance top-5={r['chance_top5']:.3f}  p(top5>chance)={r.get('binomial_p_top5_vs_chance')}")
        for m in ("killchain", "jaccard", "largest_profile"):
            s = r[m]
            if s.get("n"):
                print(f"  {m:16s} top1 {s['top1']:.3f}  top5 {s['top5']:.3f}  top10 {s['top10']:.3f}  "
                      f"MRR {s['mrr']:.3f}  median rank {s['median_rank']:.0f}")
    print(f"\nwrote {os.path.relpath(path, C.HERE)}")


if __name__ == "__main__":
    main()
