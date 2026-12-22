"""
analysis_campaigns_v3.py - tuned attribution on report-level cases (E7, PREREGISTRATION.md section 11).

One case = (catalog group g, report R): g's technique and software links in ATT&CK 19.1 that cite R.
Knowledge for the case leaves R out: g keeps only links that cite at least one other report.
Cases are split dev/test by sha256(R) (first hex digit 0-7 = dev). On dev, an 18-configuration grid
over neighbour smoothing (beta) and evidence weights (w_sw, w_prior) is searched on top of the E6
model (C1-C4); the best is frozen, then the test split is scored once.

  --phase dev    grid on dev, writes results/campaigns_v3_dev.json and results/campaigns_v3_frozen.json
  --phase test   frozen configuration on the test split, run once -> results/campaigns_v3_test.json
  --phase seen   frozen configuration on the 21 E5 campaigns and the 19 E6 AnnoCTR reports
                 (ALREADY SEEN, descriptive)                        -> results/campaigns_v3_seen.json
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import sys
from typing import Dict, List

import numpy as np

import config as C
from analysis_campaigns import MIN_TECHNIQUES, TOPK, _live, conservative_rank, load_campaigns, platform_counts
from analysis_campaigns_v2 import (GRID, P_FALSE, _campaign_stix_ids, annoctr_cases, c4_profiles, campaign_cases,
                                   half_matches, holm, load_attack_extras, mcnemar_one_sided, poisson_binom_sf)
from attacker import ALL_GROUPS, build_technique_masks
from kg_adapter import load_catalog, sha256_file

K_NEIGH = 20
BETAS = (0.0, 0.1, 0.3)
W_SW = (1.0, 2.0, 3.0)
W_PRIOR = (0.0, 1.0)
CONFIGS = [{"beta": b, "w_sw": s, "w_prior": p} for b, s, p in itertools.product(BETAS, W_SW, W_PRIOR)]
E6_CONFIG = {"beta": 0.0, "w_sw": 1.0, "w_prior": 1.0}


# ── report-level cases ───────────────────────────────────────────────────────
def citation_data(cat, extras) -> Dict:
    """Citations per (group, technique) and (group, software) link, for catalog groups and techniques."""
    with open(C.ATTACK_JSON_PATH, "r", encoding="utf-8") as f:
        objs = json.load(f)["objects"]
    actor_pos = {a.split("::", 1)[-1]: i for i, a in enumerate(cat.actor_ids)}
    tech_pos = {t.split("::", 1)[-1]: i for i, t in enumerate(cat.tech_ids)}
    sw_pos = {s: i for i, s in enumerate(extras["software"])}
    camps = {o["id"] for o in objs if o.get("type") == "campaign" and _live(o)}
    groups = {o["id"] for o in objs if o.get("type") == "intrusion-set" and _live(o)}
    gt: Dict[tuple, set] = {}
    gs: Dict[tuple, set] = {}
    camp_cites, report_groups = set(), {}
    for r in objs:
        if r.get("type") != "relationship" or not _live(r) or r["relationship_type"] != "uses":
            continue
        s, t = r["source_ref"], r["target_ref"]
        cites = {e["source_name"] for e in r.get("external_references", [])
                 if e.get("source_name") and e["source_name"] != "mitre-attack"}
        if s in camps:
            camp_cites |= cites
            continue
        if s not in groups:
            continue
        for c in cites:
            report_groups.setdefault(c, set()).add(s)
        if s not in actor_pos:
            continue
        if t in tech_pos:
            gt.setdefault((actor_pos[s], tech_pos[t]), set()).update(cites)
        elif t in sw_pos:
            gs.setdefault((actor_pos[s], sw_pos[t]), set()).update(cites)
    return {"gt": gt, "gs": gs, "camp_cites": camp_cites, "report_groups": report_groups}


def split_of(report: str) -> str:
    return "dev" if hashlib.sha256(report.encode("utf-8")).hexdigest()[0] in "01234567" else "test"


def report_cases(cat, cd) -> (List[Dict], Dict):
    by: Dict[tuple, Dict] = {}
    for (a, t), cites in cd["gt"].items():
        for c in cites:
            by.setdefault((a, c), {"T": set(), "S": set()})["T"].add(t)
    for (a, s), cites in cd["gs"].items():
        for c in cites:
            if (a, c) in by:
                by[(a, c)]["S"].add(s)
    out, excl = [], {"too_few_techniques": 0, "cited_by_campaign": 0, "several_groups": 0}
    for (a, rep) in sorted(by, key=lambda k: (k[1], k[0])):
        v = by[(a, rep)]
        if len(v["T"]) < MIN_TECHNIQUES:
            excl["too_few_techniques"] += 1
        elif rep in cd["camp_cites"]:
            excl["cited_by_campaign"] += 1
        elif len(cd["report_groups"].get(rep, ())) > 1:
            excl["several_groups"] += 1
        else:
            out.append({"id": rep, "group": a, "groups": [a], "techniques": sorted(v["T"]),
                        "software_idx": sorted(v["S"]), "split": split_of(rep)})
    return out, excl


# ── model ────────────────────────────────────────────────────────────────────
def lik_parts(cat, masks, prof: np.ndarray, freq_prof: np.ndarray):
    """KillChainBelief likelihood at p_off 0 and 1 for a (possibly weighted) profile matrix."""
    A, T, P = prof.shape[0], cat.T, len(C.PLATFORMS)
    freq = (freq_prof > 0).sum(0).astype(np.float64) + 1.0
    w_all = freq / freq.sum()
    gp = 1.0 / len(ALL_GROUPS)
    lik0, lik1 = np.zeros((P, A, T)), np.zeros((P, A, T))
    for pi, pname in enumerate(C.PLATFORMS):
        a0, a1 = np.zeros((A, T)), np.zeros((A, T))
        for g in ALL_GROUPS:
            m = masks[(g, pname)].astype(np.float64)
            if m.sum() == 0:
                m = masks[(g, None)].astype(np.float64)
            if m.sum() == 0:
                continue
            w = freq * m
            w /= w.sum()
            pm = prof * m[None]
            n = pm.sum(1, keepdims=True)
            on = np.where(n > 0, pm / np.maximum(n, 1.0), 0.0)
            a0 += gp * np.where(n > 0, on, w[None])
            a1 += gp * w[None]
        lik0[pi] = (1 - P_FALSE) * a0 + P_FALSE * w_all[None]
        lik1[pi] = (1 - P_FALSE) * a1 + P_FALSE * w_all[None]
    return lik0, lik1


def neighbour_mean(binary: np.ndarray, sim_from: np.ndarray, k: int = K_NEIGH) -> np.ndarray:
    """Mean use over each group's k most cosine-similar groups (similarity from sim_from)."""
    x = sim_from.astype(np.float64)
    nrm = np.linalg.norm(x, axis=1, keepdims=True)
    xn = np.where(nrm > 0, x / np.maximum(nrm, 1e-12), 0.0)
    sim = xn @ xn.T
    np.fill_diagonal(sim, -np.inf)
    sim[:, nrm[:, 0] == 0] = -np.inf                      # groups with no known technique are not neighbours
    idx = np.argsort(-sim, axis=1)[:, :k]
    return binary[idx].astype(np.float64).mean(1)


class KnowledgeV3:
    """Binary technique profiles [A, T] and software use [A, S] for one case; models for every beta."""

    def __init__(self, cat, masks, rel, prof_bin: np.ndarray, sw_bin: np.ndarray):
        self.cat = cat
        self.prof = prof_bin.astype(np.float64)
        self.size = (self.prof > 0).sum(1)
        self.sw_bin = sw_bin.astype(np.float64)
        users = self.sw_bin.sum(0)
        self.bg = (users + 1.0) / (users + 1.0).sum()
        base = c4_profiles(self.prof, rel)
        nt = neighbour_mean(self.prof > 0, self.prof)
        ns = neighbour_mean(self.sw_bin > 0, self.prof)
        self.parts, self.swt = {}, {}
        for b in BETAS:
            p = np.where(base > 0, base, b * nt) if b else base
            self.parts[b] = lik_parts(cat, masks, p, self.prof)
            self.swt[b] = np.where(self.sw_bin > 0, 1.0, b * ns) if b else self.sw_bin

    def terms(self, techs: List[int], sw_idx: List[int], beta: float) -> Dict[str, np.ndarray]:
        tp = platform_counts(self.cat, techs)
        lik0, lik1 = self.parts[beta]
        tl = np.stack([np.einsum("pat,pt->a", np.log((1 - p) * lik0 + p * lik1), tp) for p in GRID])
        m = tl.max(0)
        tech = m + np.log(np.exp(tl - m).mean(0))
        sw = np.zeros(self.prof.shape[0])
        if sw_idx:
            wt = self.swt[beta]
            tot = wt.sum(1)
            own = np.where(tot[:, None] > 0, wt[:, sw_idx] / np.maximum(tot[:, None], 1e-12), 0.0)   # [A, n]
            bg = self.bg[sw_idx][None]
            sl = []
            for q in GRID:
                qa = np.where(tot > 0, q, 1.0)[:, None]
                sl.append(np.log((1 - qa) * own + qa * bg).sum(1))
            sl = np.stack(sl)
            m = sl.max(0)
            sw = m + np.log(np.exp(sl - m).mean(0))
        with np.errstate(divide="ignore"):
            prior = np.log(self.size.astype(np.float64))
        return {"tech": tech, "sw": sw, "prior": prior}


def combine(terms: Dict[str, np.ndarray], size: np.ndarray, cfg: Dict) -> np.ndarray:
    s = terms["tech"] + cfg["w_sw"] * terms["sw"]
    if cfg["w_prior"]:
        s = s + cfg["w_prior"] * terms["prior"]
    return np.where(size > 0, s, -np.inf)


def case_knowledge(cat, masks, rel, cd, base_sw: np.ndarray, case: Dict) -> KnowledgeV3:
    """Leave report R out of group g's knowledge (section 11.2)."""
    a, rep = case["group"], case["id"]
    prof = (cat.profiles > 0).astype(np.float64)
    sw = base_sw.copy()
    for t in np.nonzero(prof[a])[0]:
        cites = cd["gt"].get((a, t))
        if cites is not None and not (cites - {rep}):
            prof[a, t] = 0.0
    for s in np.nonzero(sw[a])[0]:
        cites = cd["gs"].get((a, s))
        if cites is not None and not (cites - {rep}):
            sw[a, s] = 0.0
    return KnowledgeV3(cat, masks, rel, prof, sw)


def rank_rows(cases, kn_for, sw_key="software_idx") -> List[Dict]:
    rows = []
    for c in cases:
        kn = kn_for(c)
        row = {"case": c["id"], "true_groups": [kn.cat.actor_names[a] for a in c["groups"]],
               "n_techniques": len(c["techniques"]), "n_software": len(c[sw_key]),
               "in_profile": int((kn.prof[c["groups"]] > 0).any(0)[c["techniques"]].sum()),
               "hypotheses": int((kn.size > 0).sum()), "ranks": {}}
        for b in BETAS:
            terms = kn.terms(c["techniques"], c[sw_key], b)
            for cfg in CONFIGS:
                if cfg["beta"] == b:
                    row["ranks"][cfg_key(cfg)] = conservative_rank(combine(terms, kn.size, cfg), c["groups"])
        row["ranks"]["largest_profile"] = conservative_rank(np.where(kn.size > 0, kn.size, -1).astype(float),
                                                            c["groups"])
        rows.append(row)
    return rows


def cfg_key(cfg: Dict) -> str:
    return f"beta{cfg['beta']}_wsw{cfg['w_sw']}_wprior{cfg['w_prior']}"


def summarise(rows: List[Dict], key: str) -> Dict:
    r = np.array([row["ranks"][key] for row in rows])
    return {"top1": float(np.mean(r == 1)), "top5": float(np.mean(r <= TOPK)), "top10": float(np.mean(r <= 10)),
            "mrr": float(np.mean(1.0 / r)), "median_rank": float(np.median(r)), "top5_hits": int((r <= TOPK).sum())}


def base_software(cat, extras) -> np.ndarray:
    sw_pos = {s: i for i, s in enumerate(extras["software"])}
    m = np.zeros((cat.A, len(sw_pos)))
    for (a, s) in extras["group_sw"]:
        m[a, sw_pos[s]] = 1.0
    return m


def _write(name: str, obj: Dict) -> str:
    os.makedirs(C.RESULTS_DIR, exist_ok=True)
    path = os.path.join(C.RESULTS_DIR, name)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--phase", choices=["dev", "test", "seen"], required=True)
    args = ap.parse_args(argv)
    cat = load_catalog()
    masks = build_technique_masks(cat)
    extras = load_attack_extras(cat)
    rel = half_matches(extras["tech_ext"])
    cd = citation_data(cat, extras)
    bsw = base_software(cat, extras)
    cases, excl = report_cases(cat, cd)
    header = {"preregistration": "PREREGISTRATION.md section 11 (E7), fixed 2026-12-22",
              "attack_version": cat.meta.get("attack_version"), "attack_sha256": sha256_file(C.ATTACK_JSON_PATH),
              "excluded": excl, "n_cases": {s: sum(c["split"] == s for c in cases) for s in ("dev", "test")}}
    frozen_path = os.path.join(C.RESULTS_DIR, "campaigns_v3_frozen.json")

    def usable(split):
        out = []
        for c in cases:
            if c["split"] != split:
                continue
            kn = case_knowledge(cat, masks, rel, cd, bsw, c)
            if kn.size[c["group"]] > 0:
                out.append((c, kn))
        return out

    if args.phase == "dev":
        pairs = usable("dev")
        print(f"[dev] {len(pairs)} usable cases (of {header['n_cases']['dev']})")
        kmap = {c["id"] + str(c["group"]): kn for c, kn in pairs}
        rows = rank_rows([c for c, _ in pairs], lambda c: kmap[c["id"] + str(c["group"])])
        table = {cfg_key(cfg): summarise(rows, cfg_key(cfg)) for cfg in CONFIGS}
        table["largest_profile"] = summarise(rows, "largest_profile")
        best = sorted(CONFIGS, key=lambda g: (-table[cfg_key(g)]["top5"], -table[cfg_key(g)]["mrr"],
                                              g["beta"], g["w_sw"], g["w_prior"]))[0]
        if os.path.exists(os.path.join(C.RESULTS_DIR, "campaigns_v3_test.json")):
            raise SystemExit("test split already scored: the frozen configuration cannot change")
        _write("campaigns_v3_frozen.json", {"frozen": best, "key": cfg_key(best), "selected_on": "dev top-5, then MRR"})
        path = _write("campaigns_v3_dev.json", header | {"n": len(rows), "grid": table, "frozen": best, "rows": rows})
        for k, s in sorted(table.items(), key=lambda kv: -kv[1]["top5"]):
            print(f"  {k:32s} top1 {s['top1']:.3f}  top5 {s['top5']:.3f}  top10 {s['top10']:.3f}  MRR {s['mrr']:.3f}")
        print(f"frozen: {best}\nwrote {os.path.relpath(path, C.HERE)}")
        return 0

    if not os.path.exists(frozen_path):
        raise SystemExit("run --phase dev first (configuration not frozen)")
    with open(frozen_path, "r", encoding="utf-8") as f:
        fz = json.load(f)
    tuned, e6 = fz["key"], cfg_key(E6_CONFIG)

    if args.phase == "test":
        out_path = os.path.join(C.RESULTS_DIR, "campaigns_v3_test.json")
        if os.path.exists(out_path):
            raise SystemExit("campaigns_v3_test.json exists: the test split is scored once (section 11.2)")
        pairs = usable("test")
        kmap = {c["id"] + str(c["group"]): kn for c, kn in pairs}
        rows = rank_rows([c for c, _ in pairs], lambda c: kmap[c["id"] + str(c["group"])])
        n = len(rows)
        hit = {k: np.array([row["ranks"][k] <= TOPK for row in rows]) for k in (tuned, e6, "largest_profile")}
        tests = {"E7a_tuned_vs_largest_profile": mcnemar_one_sided(hit[tuned], hit["largest_profile"]),
                 "E7b_tuned_vs_e6": mcnemar_one_sided(hit[tuned], hit[e6]),
                 "E7c_e6_vs_largest_profile": mcnemar_one_sided(hit[e6], hit["largest_profile"])}
        raw = {k.split("_")[0]: v["p"] for k, v in tests.items()}
        chance = [TOPK / row["hypotheses"] for row in rows]
        with_sw = [i for i, row in enumerate(rows) if row["n_software"]]
        no_sw = [i for i, row in enumerate(rows) if not row["n_software"]]
        res = header | {"n": n, "frozen": fz["frozen"], "tests": tests, "p_raw": raw, "p_holm": holm(raw),
                        "chance_top5": float(np.mean(chance)),
                        "p_tuned_vs_chance": poisson_binom_sf(int(hit[tuned].sum()), chance),
                        "models": {"tuned": summarise(rows, tuned), "e6": summarise(rows, e6),
                                   "largest_profile": summarise(rows, "largest_profile")},
                        "by_software": {
                            "with_software": {"n": len(with_sw), **{m: summarise([rows[i] for i in with_sw], k)
                                              for m, k in (("tuned", tuned), ("e6", e6), ("largest_profile", "largest_profile"))}} if with_sw else {},
                            "no_software": {"n": len(no_sw), **{m: summarise([rows[i] for i in no_sw], k)
                                            for m, k in (("tuned", tuned), ("e6", e6), ("largest_profile", "largest_profile"))}} if no_sw else {}},
                        "off_profile_rate": 1 - sum(r["in_profile"] for r in rows) / sum(r["n_techniques"] for r in rows),
                        "rows": rows}
        path = _write("campaigns_v3_test.json", res)
        print(f"TEST n={n} (frozen {fz['frozen']})  mean chance top-5 {res['chance_top5']:.3f}")
        for m, s in res["models"].items():
            print(f"  {m:16s} top1 {s['top1']:.3f}  top5 {s['top5']:.3f}  top10 {s['top10']:.3f}  MRR {s['mrr']:.3f}")
        print(f"  tests {tests}\n  Holm {res['p_holm']}\n  by software: "
              f"{ {k: (v.get('n'), v.get('tuned', {}).get('top5')) for k, v in res['by_software'].items()} }")
        print(f"wrote {os.path.relpath(path, C.HERE)}")
        return 0

    # seen: 21 E5 campaigns (19.1 knowledge) and 19 E6 AnnoCTR reports (dated knowledge), descriptive only
    sw_pos = {s: i for i, s in enumerate(extras["software"])}
    full = KnowledgeV3(cat, masks, rel, (cat.profiles > 0).astype(np.float64), bsw)
    data = load_campaigns(cat)
    camps = campaign_cases(data["campaigns"], extras["camp_sw"], _campaign_stix_ids(C.ATTACK_JSON_PATH))
    for c in camps:
        c["software_idx"] = [sw_pos[s] for s in c["software"] if s in sw_pos]
    out = {"note": "ALREADY SEEN (E5 campaigns, E6 AnnoCTR reports): descriptive only", "frozen": fz["frozen"]}
    rows = rank_rows(camps, lambda c: full)
    out["campaigns_21"] = {"n": len(rows), "tuned": summarise(rows, tuned), "e6": summarise(rows, e6),
                           "largest_profile": summarise(rows, "largest_profile")}
    ann, _ = annoctr_cases(cat, extras)
    cache = {}
    for c in ann:
        c["software_idx"] = [sw_pos[s] for s in c["software"] if s in sw_pos]
        if c["date"] not in cache:
            prof = np.zeros((cat.A, cat.T))
            for (a, t), created in data["link_created"].items():
                if created < c["date"]:
                    prof[a, t] = 1.0
            sw = np.zeros_like(bsw)
            for (a, s), created in extras["group_sw"].items():
                if created < c["date"]:
                    sw[a, sw_pos[s]] = 1.0
            cache[c["date"]] = KnowledgeV3(cat, masks, rel, prof, sw)
    ann = [c for c in ann if (cache[c["date"]].size[c["groups"]] > 0).any()]
    rows = rank_rows(ann, lambda c: cache[c["date"]])
    out["annoctr_19"] = {"n": len(rows), "tuned": summarise(rows, tuned), "e6": summarise(rows, e6),
                         "largest_profile": summarise(rows, "largest_profile")}
    path = _write("campaigns_v3_seen.json", header | out)
    for k in ("campaigns_21", "annoctr_19"):
        print(k, {m: round(out[k][m]["top5"], 3) for m in ("tuned", "e6", "largest_profile")}, "n =", out[k]["n"])
    print(f"wrote {os.path.relpath(path, C.HERE)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
