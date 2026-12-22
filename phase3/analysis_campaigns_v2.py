"""
analysis_campaigns_v2.py - improved attribution on real ATT&CK campaigns (E6, PREREGISTRATION.md section 10).

E5 (analysis_campaigns.py) scores a campaign's bag of techniques with the Phase 3 KillChainBelief, which was
built for the simulator. Section 10 fixes four changes in advance, with no tuning on any data:

  C1  the off-profile rate p_off is averaged over {0.05, 0.15, ..., 0.95} instead of fixed at 0.25
  C2  group prior proportional to the number of techniques in the group's profile
  C3  malware/tool evidence: (1-q)*[s in group's software]/|software| + q*background(s), q averaged as C1
  C4  a technique whose parent or sub-technique is in the profile counts as half in the profile (0.5)

The KillChainBelief likelihood is affine in p_off, so it is computed once at p_off = 0 and once at 1 and
interpolated; at p_off = 0.25 with the E5 settings this reproduces E5 exactly (checked in tests).

Phases (run separately):
  --phase dev    pseudo-campaigns from 2022 links, knowledge from links created before 2022-01-01
                 (bug finding only, no setting may change)          -> results/campaigns_v2_dev.json
  --phase seen   the 21 E5 campaigns, ALREADY SEEN, not evidence     -> results/campaigns_v2_seen.json
  --phase fresh  AnnoCTR reports naming exactly one group (PREREGISTRATION.md section 8, 2026-12-22 entry);
                 knowledge = 19.1 links created before each report's date; at least 10 reports; run once
                                                                     -> results/campaigns_v2_fresh.json
                 (--attack-file NEWER.json: the original source, campaigns from releases after 19.1;
                  releases 19.2-20.1 have none usable)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from dataclasses import replace
from typing import Dict, List, Optional

import numpy as np

import config as C
from analysis_campaigns import (MIN_TECHNIQUES, TOPK, _live, _stix, binom_sf, conservative_rank,
                                load_campaigns, platform_counts)
from attacker import ALL_GROUPS, build_technique_masks
from kg_adapter import load_catalog, sha256_file

GRID = np.round(np.arange(0.05, 1.0, 0.10), 2)   # C1 / C3: {0.05, 0.15, ..., 0.95}, equal weight
P_FALSE = 0.20                                   # KillChainBelief default, unchanged
E5_P_OFF = 0.25
HALF = 0.5                                       # C4 weight
DEV_CUTOFF = "2022-01-01"
DEV_END = "2023-01-01"
FRESH_MIN = 10
BASE_VERSION = (19, 1)

VARIANTS = {                                     # name -> (C1, C2, C3, C4)
    "e5": (False, False, False, False),
    "e5+C1": (True, False, False, False),
    "e5+C2": (False, True, False, False),
    "e5+C3": (False, False, True, False),
    "e5+C4": (False, False, False, True),
    "new": (True, True, True, True),
}


# ── knowledge ────────────────────────────────────────────────────────────────
def load_attack_extras(cat, path: str = None) -> Dict:
    """Software links (group and campaign) with created dates, and technique external ids, from one ATT&CK file."""
    with open(path or C.ATTACK_JSON_PATH, "r", encoding="utf-8") as f:
        objs = json.load(f)["objects"]
    actor_pos = {_stix(a): i for i, a in enumerate(cat.actor_ids)}
    software = {o["id"] for o in objs if o.get("type") in ("malware", "tool") and _live(o)}
    camps = {o["id"] for o in objs if o.get("type") == "campaign" and _live(o)}
    ext, group_ext, software_ext = {}, {}, {}
    for o in objs:
        e = next((r.get("external_id") for r in o.get("external_references", [])
                  if r.get("source_name") == "mitre-attack"), None)
        if not e:
            continue
        if o.get("type") == "attack-pattern":
            ext[o["id"]] = e
        elif o.get("type") == "intrusion-set" and o["id"] in actor_pos:
            group_ext[e] = actor_pos[o["id"]]
        elif o["id"] in software:
            software_ext[e] = o["id"]
    group_sw: Dict[tuple, str] = {}                # (actor_pos, software id) -> earliest created
    camp_sw: Dict[str, set] = {}
    for r in objs:
        if r.get("type") != "relationship" or not _live(r) or r["relationship_type"] != "uses":
            continue
        s, t = r["source_ref"], r["target_ref"]
        if t not in software:
            continue
        if s in actor_pos:
            k = (actor_pos[s], t)
            group_sw[k] = min(group_sw.get(k, r["created"]), r["created"])
        elif s in camps:
            camp_sw.setdefault(s, set()).add(t)
    return {"software": sorted(software), "group_sw": group_sw, "camp_sw": camp_sw,
            "tech_ext": [ext.get(_stix(t), "") for t in cat.tech_ids],
            "group_ext": group_ext, "software_ext": software_ext}


def half_matches(tech_ext: List[str]) -> List[List[int]]:
    """For each technique: catalog positions of its parent and its sub-techniques (siblings excluded)."""
    pos = {e: i for i, e in enumerate(tech_ext) if e}
    rel: List[List[int]] = [[] for _ in tech_ext]
    for i, e in enumerate(tech_ext):
        if "." in e and e.split(".")[0] in pos:
            p = pos[e.split(".")[0]]
            rel[i].append(p)
            rel[p].append(i)
    return rel


def c4_profiles(profiles: np.ndarray, rel: List[List[int]]) -> np.ndarray:
    """C4: technique not in the profile but its parent or a sub-technique is -> weight 0.5."""
    out = profiles.copy()
    has = profiles > 0
    for t, nb in enumerate(rel):
        if nb:
            near = has[:, nb].any(1) & ~has[:, t]
            out[near, t] = HALF
    return out


class Knowledge:
    """Everything the model may read: a profile matrix, group software lists and the catalog structure."""

    def __init__(self, cat, masks, profiles: np.ndarray, group_sw: Dict[int, set], software: List[str],
                 rel: List[List[int]], label: str):
        self.cat, self.masks, self.label = cat, masks, label
        self.prof = profiles.astype(np.float64)
        self.size = (self.prof > 0).sum(1)
        self.sw = group_sw
        users = {s: 0 for s in software}
        for sset in group_sw.values():
            for s in sset:
                users[s] = users.get(s, 0) + 1
        self.users = users
        self.bg_z = float(sum(u + 1 for u in users.values()))
        self.parts = {False: self._lik_parts(self.prof), True: self._lik_parts(c4_profiles(self.prof, rel))}

    def _lik_parts(self, prof: np.ndarray):
        """KillChainBelief likelihood at p_off = 0 and 1 (all groups known, 'unknown' dropped); it is affine in p_off."""
        cat = self.cat
        A, T, P = prof.shape[0], cat.T, len(C.PLATFORMS)
        freq = (self.prof > 0).sum(0).astype(np.float64) + 1.0       # frequency from the plain profiles (as E5)
        w_all = freq / freq.sum()
        gp = 1.0 / len(ALL_GROUPS)
        lik0, lik1 = np.zeros((P, A, T)), np.zeros((P, A, T))
        for pi, pname in enumerate(C.PLATFORMS):
            a0, a1 = np.zeros((A, T)), np.zeros((A, T))
            for g in ALL_GROUPS:
                m = self.masks[(g, pname)].astype(np.float64)
                if m.sum() == 0:
                    m = self.masks[(g, None)].astype(np.float64)
                if m.sum() == 0:
                    continue
                w = freq * m
                w /= w.sum()
                pm = prof * m[None]
                n = pm.sum(1, keepdims=True)
                on = np.where(n > 0, pm / np.maximum(n, 1.0), 0.0)        # as KillChainBelief: a lone half match keeps half mass
                a0 += gp * np.where(n > 0, on, w[None])                  # p_off = 0 (1 if the group has nothing here)
                a1 += gp * np.broadcast_to(w[None], (A, T))               # p_off = 1
            lik0[pi] = (1 - P_FALSE) * a0 + P_FALSE * w_all[None]
            lik1[pi] = (1 - P_FALSE) * a1 + P_FALSE * w_all[None]
        return lik0, lik1

    def tech_loglik(self, tp: np.ndarray, p_off: float, c4: bool) -> np.ndarray:
        lik0, lik1 = self.parts[c4]
        lik = (1 - p_off) * lik0 + p_off * lik1
        return np.einsum("pat,pt->a", np.log(lik), tp)

    def sw_loglik(self, sw: List[str], q: float) -> np.ndarray:
        A = self.prof.shape[0]
        out = np.zeros(A)
        for s in sw:
            bg = (self.users.get(s, 0) + 1) / self.bg_z
            for a in range(A):
                own = self.sw.get(a)
                if own:
                    out[a] += math.log((1 - q) * (s in own) / len(own) + q * bg)
                else:
                    out[a] += math.log(bg)
        return out


def _logmeanexp(x: np.ndarray) -> np.ndarray:
    """x [G, A] -> log of the mean over G (equal-weight grid)."""
    m = x.max(0)
    return m + np.log(np.exp(x - m).mean(0))


def score(kn: Knowledge, techs: List[int], sw: List[str], flags) -> np.ndarray:
    c1, c2, c3, c4 = flags
    tp = platform_counts(kn.cat, techs)
    if c1:
        s = _logmeanexp(np.stack([kn.tech_loglik(tp, p, c4) for p in GRID]))
    else:
        s = kn.tech_loglik(tp, E5_P_OFF, c4)
    if c2:
        with np.errstate(divide="ignore"):
            s = s + np.log(kn.size.astype(np.float64))                # empty profile -> prior 0
    if c3 and sw:
        s = s + _logmeanexp(np.stack([kn.sw_loglik(sw, q) for q in GRID]))
    return np.where(kn.size > 0, s, -np.inf)          # a group with no known technique is not a hypothesis


# ── evaluation ───────────────────────────────────────────────────────────────
def mcnemar_one_sided(hit_a: np.ndarray, hit_b: np.ndarray) -> Dict:
    """Exact one-sided sign test that A has more top-k hits than B, on discordant campaigns only."""
    b = int((hit_a & ~hit_b).sum())
    c = int((~hit_a & hit_b).sum())
    return {"a_only": b, "b_only": c, "p": binom_sf(b, b + c, 0.5) if b + c else 1.0}


def poisson_binom_sf(k: int, ps: List[float]) -> float:
    """P(X >= k) for X = sum of independent Bernoulli(p_i), exact (chance level differs per case)."""
    dist = np.zeros(len(ps) + 1)
    dist[0] = 1.0
    for p in ps:
        dist[1:] = dist[1:] * (1 - p) + dist[:-1] * p
        dist[0] *= (1 - p)
    return float(min(1.0, dist[k:].sum()))


def holm(ps: Dict[str, float]) -> Dict[str, float]:
    order = sorted(ps, key=ps.get)
    m, out, run = len(order), {}, 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (m - i) * ps[k]))
        out[k] = run
    return out


def evaluate(cases: List[Dict], kn_for) -> Dict:
    """cases: {id, name, groups, techniques, software, kn_key}; kn_for(case) -> Knowledge."""
    rows = []
    for c in cases:
        kn = kn_for(c)
        row = {"campaign": c["id"], "name": c.get("name"), "true_groups": [kn.cat.actor_names[a] for a in c["groups"]],
               "n_techniques": len(c["techniques"]), "n_software": len(c["software"]),
               "in_profile": int((kn.prof[c["groups"]] > 0).any(0)[c["techniques"]].sum()),
               "software_in_group_list": int(sum(any(s in kn.sw.get(a, ()) for a in c["groups"]) for s in c["software"]))}
        for name, flags in VARIANTS.items():
            row[f"rank_{name}"] = conservative_rank(score(kn, c["techniques"], c["software"], flags), c["groups"])
        bag = np.zeros(kn.cat.T, dtype=bool)
        bag[c["techniques"]] = True
        p_use = kn.prof > 0
        inter, union = (p_use & bag[None]).sum(1), (p_use | bag[None]).sum(1)
        jac = np.where(union > 0, inter / np.maximum(union, 1), 0.0)
        row["rank_jaccard"] = conservative_rank(np.where(kn.size > 0, jac, -np.inf), c["groups"])
        row["rank_largest_profile"] = conservative_rank(np.where(kn.size > 0, kn.size, -1).astype(float), c["groups"])
        row["hypotheses"] = int((kn.size > 0).sum())                # groups with a known technique
        if c.get("date"):
            row["date"] = c["date"]
        rows.append(row)
    n = len(rows)
    chance = [TOPK / row["hypotheses"] for row in rows]
    res = {"n": n, "hypotheses": sorted({row["hypotheses"] for row in rows}),
           "chance_top5": float(np.mean(chance)) if n else None, "rows": rows, "models": {}}
    for name in list(VARIANTS) + ["jaccard", "largest_profile"]:
        r = np.array([row[f"rank_{name}"] for row in rows])
        res["models"][name] = {} if not n else {
            "top1": float(np.mean(r == 1)), "top5": float(np.mean(r <= TOPK)), "top10": float(np.mean(r <= 10)),
            "mrr": float(np.mean(1.0 / r)), "median_rank": float(np.median(r)), "top5_hits": int((r <= TOPK).sum())}
    if n:
        hit = {k: np.array([row[f"rank_{k}"] <= TOPK for row in rows]) for k in ("new", "e5", "largest_profile")}
        raw = {"E6a": poisson_binom_sf(int(hit["new"].sum()), chance)}      # = binomial when chance is constant
        res["E6b_vs_largest_profile"] = mcnemar_one_sided(hit["new"], hit["largest_profile"])
        res["E6c_vs_e5"] = mcnemar_one_sided(hit["new"], hit["e5"])
        raw["E6b"] = res["E6b_vs_largest_profile"]["p"]
        raw["E6c"] = res["E6c_vs_e5"]["p"]
        res["p_raw"] = raw
        res["p_holm"] = holm(raw)
        tot_t = sum(row["n_techniques"] for row in rows)
        res["off_profile_rate"] = 1 - sum(row["in_profile"] for row in rows) / tot_t if tot_t else None
    return res


def full_knowledge(cat, masks, extras, rel, cutoff: Optional[str] = None, link_created: Dict = None) -> Knowledge:
    """Knowledge from 19.1; with a cutoff, only links created before it (profiles and software)."""
    if cutoff:
        prof = np.zeros_like(cat.profiles)
        for (a, t), created in link_created.items():
            if created < cutoff:
                prof[a, t] = cat.profiles[a, t]
    else:
        prof = cat.profiles
    gsw: Dict[int, set] = {}
    for (a, s), created in extras["group_sw"].items():
        if cutoff is None or created < cutoff:
            gsw.setdefault(a, set()).add(s)
    return Knowledge(cat, masks, prof, gsw, extras["software"], rel, f"19.1 before {cutoff}" if cutoff else "19.1")


# ── phases ───────────────────────────────────────────────────────────────────
def dev_cases(cat, extras, link_created) -> List[Dict]:
    """Pseudo-campaigns: a group's technique and software links created in 2022 (section 10.3)."""
    techs: Dict[int, set] = {}
    for (a, t), created in link_created.items():
        if DEV_CUTOFF <= created < DEV_END:
            techs.setdefault(a, set()).add(t)
    old = {a for (a, t), created in link_created.items() if created < DEV_CUTOFF}
    out = []
    for a in sorted(techs):
        if len(techs[a]) < MIN_TECHNIQUES or a not in old:      # a group with no earlier link cannot be attributed
            continue
        sw = sorted(s for (g, s), created in extras["group_sw"].items() if g == a and DEV_CUTOFF <= created < DEV_END)
        out.append({"id": f"pseudo-2022-{a}", "name": cat.actor_names[a], "groups": [a],
                    "techniques": sorted(techs[a]), "software": sw})
    return out


def campaign_cases(camps: List[Dict], camp_sw: Dict[str, set], stix_of: Dict[str, str]) -> List[Dict]:
    return [{"id": c["id"], "name": c["name"], "created": c["created"], "groups": c["groups"],
             "techniques": c["techniques"], "software": sorted(camp_sw.get(stix_of[c["id"]], set()))} for c in camps]


def _campaign_stix_ids(path: str) -> Dict[str, str]:
    with open(path, "r", encoding="utf-8") as f:
        objs = json.load(f)["objects"]
    out = {}
    for o in objs:
        if o.get("type") == "campaign":
            e = next((r.get("external_id") for r in o.get("external_references", [])
                      if r.get("source_name") == "mitre-attack"), o["id"])
            out[e] = o["id"]
    return out


def attack_version(path: str) -> tuple:
    with open(path, "r", encoding="utf-8") as f:
        objs = json.load(f)["objects"]
    v = next((o.get("x_mitre_version") for o in objs if o.get("type") == "x-mitre-collection"), None)
    if not v or not re.fullmatch(r"\d+(\.\d+)*", v):
        raise SystemExit(f"{path}: no ATT&CK collection version found")
    return tuple(int(x) for x in v.split("."))


def fresh_cases(cat, paths: List[str]) -> (List[Dict], Dict):
    """Campaigns in releases after 19.1 that are not in 19.1; techniques mapped to the 19.1 catalog."""
    base_ids = set(_campaign_stix_ids(C.ATTACK_JSON_PATH).values())
    seen, out, info = set(), [], []
    for path in paths:
        v = attack_version(path)
        if v <= BASE_VERSION:
            raise SystemExit(f"{path}: ATT&CK {'.'.join(map(str, v))} is not newer than 19.1 (section 10.4)")
        saved = C.ATTACK_JSON_PATH
        try:
            C.ATTACK_JSON_PATH = path                                # read the campaigns of the newer release
            data = load_campaigns(cat)
            ex = load_attack_extras(cat, path)
        finally:
            C.ATTACK_JSON_PATH = saved
        stix_of = _campaign_stix_ids(path)
        new = [c for c in data["campaigns"] if stix_of[c["id"]] not in base_ids and stix_of[c["id"]] not in seen]
        seen.update(stix_of[c["id"]] for c in new)
        out += campaign_cases(new, ex["camp_sw"], stix_of)
        info.append({"file": os.path.basename(path), "version": ".".join(map(str, v)),
                     "sha256": sha256_file(path), "new_usable_campaigns": len(new)})
    return out, info


ANNOCTR_DIR = os.path.join(C.ROOT, "phase1", "research", "data", "annoctr", "AnnoCTR", "linking_mitre_only")
_LINK = re.compile(r"attack\.mitre\.org/(groups|software|techniques)/([A-Z]\d+)(?:/(\d+))?")


def annoctr_cases(cat, extras) -> (List[Dict], Dict):
    """Fresh set (section 8, AnnoCTR entry): one report = one case; group, techniques, software from expert links."""
    tech_pos = {e: i for i, e in enumerate(extras["tech_ext"]) if e}
    docs: Dict[str, Dict] = {}
    for split in ("train", "dev", "test"):
        with open(os.path.join(ANNOCTR_DIR, f"{split}.jsonl"), "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                m = _LINK.search(r.get("label_link") or "")
                if not m:
                    continue
                kind, i, sub = m.groups()
                d = docs.setdefault(r["document"], {"split": split, "G": set(), "T": set(), "S": set(), "G_any": set()})
                if kind == "groups":
                    d["G_any"].add(i)
                    if i in extras["group_ext"]:
                        d["G"].add(extras["group_ext"][i])
                elif kind == "techniques":
                    t = f"{i}.{sub}" if sub else i
                    if t in tech_pos:
                        d["T"].add(tech_pos[t])
                elif i in extras["software_ext"]:
                    d["S"].add(extras["software_ext"][i])
    out, excl = [], {"no_group": 0, "several_groups": 0, "group_not_in_catalog": 0, "too_few_techniques": 0, "no_date": 0}
    for doc in sorted(docs):
        d = docs[doc]
        m = re.search(r"\d{4}-\d{2}-\d{2}", doc)
        if not d["G_any"]:
            excl["no_group"] += 1
        elif len(d["G_any"]) > 1:
            excl["several_groups"] += 1
        elif not d["G"]:
            excl["group_not_in_catalog"] += 1
        elif len(d["T"]) < MIN_TECHNIQUES:
            excl["too_few_techniques"] += 1
        elif not m:
            excl["no_date"] += 1
        else:
            out.append({"id": doc, "name": doc, "date": m.group(0), "split": d["split"], "groups": sorted(d["G"]),
                        "techniques": sorted(d["T"]), "software": sorted(d["S"])})
    return out, {"documents_with_links": len(docs), "excluded": excl}


def _print(res: Dict, title: str):
    print(f"\n{title}: n={res['n']}  mean chance top-5={res['chance_top5']:.3f}")
    for name, s in res["models"].items():
        if s:
            print(f"  {name:16s} top1 {s['top1']:.3f}  top5 {s['top5']:.3f}  top10 {s['top10']:.3f}  "
                  f"MRR {s['mrr']:.3f}  median rank {s['median_rank']:.0f}")
    if res["n"]:
        print(f"  E6 raw p {res['p_raw']}  Holm {res['p_holm']}")
        print(f"  new vs largest_profile {res['E6b_vs_largest_profile']}  new vs e5 {res['E6c_vs_e5']}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--phase", choices=["dev", "seen", "fresh"], required=True)
    ap.add_argument("--attack-file", nargs="+", help="newer ATT&CK Enterprise JSON file(s), for --phase fresh")
    args = ap.parse_args(argv)

    cat = load_catalog()
    masks = build_technique_masks(cat)
    extras = load_attack_extras(cat)
    rel = half_matches(extras["tech_ext"])
    data = load_campaigns(cat)
    header = {"preregistration": "PREREGISTRATION.md section 10 (E6), fixed 2026-12-22",
              "attack_version": cat.meta.get("attack_version"), "attack_sha256": sha256_file(C.ATTACK_JSON_PATH),
              "grid": GRID.tolist(), "variants": {k: dict(zip(("C1", "C2", "C3", "C4"), v)) for k, v in VARIANTS.items()},
              "n_half_match_pairs": sum(len(r) for r in rel) // 2}
    os.makedirs(C.RESULTS_DIR, exist_ok=True)

    if args.phase == "dev":
        kn = full_knowledge(cat, masks, extras, rel, DEV_CUTOFF, data["link_created"])
        cases = dev_cases(cat, extras, data["link_created"])
        res = evaluate(cases, lambda c: kn)
        res["note"] = "development check only (section 10.3): used to find bugs, no setting may change because of it"
        out, title = "campaigns_v2_dev.json", "dev (2022 pseudo-campaigns)"
    elif args.phase == "seen":
        kn = full_knowledge(cat, masks, extras, rel)
        cases = campaign_cases(data["campaigns"], extras["camp_sw"], _campaign_stix_ids(C.ATTACK_JSON_PATH))
        res = evaluate(cases, lambda c: kn)
        res["note"] = "ALREADY SEEN (E5 test set): reported for completeness, not evidence for the new model"
        out, title = "campaigns_v2_seen.json", "seen (21 E5 campaigns, NOT evidence)"
    else:
        path = os.path.join(C.RESULTS_DIR, "campaigns_v2_fresh.json")
        if os.path.exists(path):
            raise SystemExit(f"{os.path.relpath(path, C.HERE)} exists: the fresh test is run once (section 10.4)")
        if args.attack_file:                                          # original 10.4 source (no usable campaign)
            cases, info = fresh_cases(cat, args.attack_file)
            header["fresh_sources"] = info
            kn = full_knowledge(cat, masks, extras, rel)             # knowledge frozen at 19.1
            kn_for = lambda c: kn
            note = "fresh test (section 10.4), run once; knowledge frozen at 19.1"
        else:                                                         # section 8: AnnoCTR fresh set
            cases, info = annoctr_cases(cat, extras)
            cache: Dict[str, Knowledge] = {}
            for c in cases:
                if c["date"] not in cache:
                    cache[c["date"]] = full_knowledge(cat, masks, extras, rel, c["date"], data["link_created"])
            no_prior = [c["id"] for c in cases if not (cache[c["date"]].size[c["groups"]] > 0).any()]
            cases = [c for c in cases if c["id"] not in no_prior]
            info["excluded"]["group_has_no_technique_before_report"] = len(no_prior)
            header["fresh_source"] = {"annoctr": os.path.relpath(ANNOCTR_DIR, C.ROOT).replace(os.sep, "/")} | info
            kn_for = lambda c: cache[c["date"]]
            note = ("fresh test (AnnoCTR reports, section 8 entry), run once; knowledge = 19.1 links created "
                    "before each report's date")
        print(f"[fresh] {len(cases)} usable cases; {info}")
        if len(cases) < FRESH_MIN:
            print(f"only {len(cases)} fresh cases (< {FRESH_MIN}): E6 is not run (section 10.4)")
            return 1
        res = evaluate(cases, kn_for)
        res["note"] = note
        out, title = "campaigns_v2_fresh.json", "FRESH TEST"

    res = header | res
    path = os.path.join(C.RESULTS_DIR, out)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    _print(res, title)
    print(f"\nwrote {os.path.relpath(path, C.HERE)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
