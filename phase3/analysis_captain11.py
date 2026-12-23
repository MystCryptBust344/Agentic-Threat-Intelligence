"""
analysis_captain11.py - our frozen E7 attribution model restricted to the CAPTAIN group set (POST HOC, descriptive).

CAPTAIN (Rani et al., arXiv 2409.16400, Table 3) attributes real reports to 11 APT groups:
G0049 OilRig, G0025 APT17, G0032 Lazarus Group, G0010 Turla, G0096 APT41, G0130 RocketKitten,
G0046 FIN7, G0016 APT29, G0022 APT3, G0007 APT28, G0045 APT10. It reports 55.17% accuracy and
61.36% top-1 macro precision on 145 held-out samples.

Here the E7 leave-one-report-out cases (PREREGISTRATION.md section 11) whose true group is in that set
are re-scored with only those groups as candidates. The model and its configuration are the frozen E7 ones
(campaigns_v3_frozen.json); nothing is tuned. APT17 has 2 techniques in ATT&CK 19.1, below the catalog
minimum of 5, so 10 of the 11 groups are available. This is NOT a pre-registered test: it is a
like-for-like reference point for the related-work table. Data, labels and splits still differ from CAPTAIN.

  python analysis_captain11.py     -> results/captain11.json
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np

import config as C
from analysis_campaigns import conservative_rank
from analysis_campaigns_v2 import half_matches, load_attack_extras
from analysis_campaigns_v3 import (BETAS, _write, base_software, case_knowledge, citation_data, combine,
                                   report_cases)
from attacker import build_technique_masks
from kg_adapter import load_catalog, sha256_file

CAPTAIN = ("G0049", "G0025", "G0032", "G0010", "G0096", "G0130", "G0046", "G0016", "G0022", "G0007", "G0045")


def mitre_ids(cat) -> dict:
    """catalog index -> ATT&CK group id (Gxxxx)."""
    with open(C.ATTACK_JSON_PATH, "r", encoding="utf-8") as f:
        objs = json.load(f)["objects"]
    out = {}
    pos = {aid: i for i, aid in enumerate(cat.actor_ids)}
    for o in objs:
        if o.get("type") != "intrusion-set":
            continue
        key = "Threat-Actor::" + o["id"]
        ext = [r["external_id"] for r in o.get("external_references", []) if r.get("source_name") == "mitre-attack"]
        if key in pos and ext:
            out[pos[key]] = ext[0]
    return out


def restricted_rank(scores: np.ndarray, allowed: np.ndarray, true: int) -> (int, int):
    """Conservative rank of `true` among `allowed`, and the top-scoring allowed group (ties: not the true one)."""
    s = np.where(allowed, scores, -np.inf)
    r = conservative_rank(s, [true])
    if r == 1:
        return 1, true
    s2 = s.copy()
    s2[true] = -np.inf
    return r, int(np.argmax(s2))


def metrics(rows, groups) -> dict:
    r = np.array([x["rank"] for x in rows])
    out = {"n": len(rows), "top1_accuracy": float(np.mean(r == 1)), "top2_accuracy": float(np.mean(r <= 2)),
           "top3_accuracy": float(np.mean(r <= 3)), "mrr": float(np.mean(1.0 / r))}
    prec, rec, f1 = [], [], []
    for g in groups:
        tp = sum(1 for x in rows if x["true"] == g and x["pred"] == g)
        npred = sum(1 for x in rows if x["pred"] == g)
        ntrue = sum(1 for x in rows if x["true"] == g)
        if ntrue == 0:
            continue
        p = tp / npred if npred else 0.0
        q = tp / ntrue
        prec.append(p)
        rec.append(q)
        f1.append(2 * p * q / (p + q) if p + q else 0.0)
    out.update({"macro_precision": float(np.mean(prec)), "macro_recall": float(np.mean(rec)),
                "macro_f1": float(np.mean(f1)), "groups_with_cases": len(prec)})
    return out


def main() -> int:
    cat = load_catalog()
    masks = build_technique_masks(cat)
    extras = load_attack_extras(cat)
    rel = half_matches(extras["tech_ext"])
    cd = citation_data(cat, extras)
    bsw = base_software(cat, extras)
    with open(os.path.join(C.RESULTS_DIR, "campaigns_v3_frozen.json"), "r", encoding="utf-8") as f:
        fz = json.load(f)["frozen"]
    assert fz["beta"] in BETAS

    gid = mitre_ids(cat)
    idx = sorted(i for i, g in gid.items() if g in CAPTAIN)
    missing = sorted(set(CAPTAIN) - {gid[i] for i in idx})
    allowed = np.zeros(cat.A, dtype=bool)
    allowed[idx] = True

    cases, _ = report_cases(cat, cd)
    rows = {"dev": [], "test": []}
    for c in cases:
        if c["group"] not in idx:
            continue
        kn = case_knowledge(cat, masks, rel, cd, bsw, c)
        if kn.size[c["group"]] <= 0:
            continue
        ok = allowed & (kn.size > 0)
        terms = kn.terms(c["techniques"], c["software_idx"], fz["beta"])
        scores = combine(terms, kn.size, fz)
        r, pred = restricted_rank(scores, ok, c["group"])
        lp_r, lp_pred = restricted_rank(np.where(kn.size > 0, kn.size, -1).astype(float), ok, c["group"])
        rows[c["split"]].append({"case": c["id"], "true": c["group"], "pred": pred, "rank": r,
                                 "lp_rank": lp_r, "lp_pred": lp_pred, "candidates": int(ok.sum()),
                                 "n_software": len(c["software_idx"])})

    def block(rs):
        lp = [{"true": x["true"], "pred": x["lp_pred"], "rank": x["lp_rank"]} for x in rs]
        return {"model": metrics(rs, idx), "largest_profile": metrics(lp, idx),
                "chance_top1": float(np.mean([1.0 / x["candidates"] for x in rs])),
                "cases_per_group": {cat.actor_names[g]: sum(1 for x in rs if x["true"] == g) for g in idx}}

    res = {"note": "POST HOC, descriptive: frozen E7 model restricted to the CAPTAIN (arXiv 2409.16400) group set",
           "attack_version": cat.meta.get("attack_version"), "attack_sha256": sha256_file(C.ATTACK_JSON_PATH),
           "frozen": fz, "groups": {gid[i]: cat.actor_names[i] for i in idx}, "missing": missing,
           "missing_reason": "fewer than 5 techniques in ATT&CK 19.1 (catalog minimum)",
           "captain_reported": {"n_eval": 145, "groups": 11, "accuracy": 0.5517, "macro_precision_top1": 0.6136,
                                "macro_recall": 0.6474, "macro_f1": 0.5272, "precision_top2": 0.6998,
                                "precision_top3": 0.7424},
           "test": block(rows["test"]), "dev": block(rows["dev"]), "all": block(rows["dev"] + rows["test"]),
           "rows": rows}
    path = _write("captain11.json", res)
    for k in ("test", "dev", "all"):
        m, b = res[k]["model"], res[k]["largest_profile"]
        print(f"{k:5s} n={m['n']:3d}  top1 {m['top1_accuracy']:.3f}  top2 {m['top2_accuracy']:.3f}  "
              f"top3 {m['top3_accuracy']:.3f}  macroP {m['macro_precision']:.3f}  macroR {m['macro_recall']:.3f}  "
              f"macroF1 {m['macro_f1']:.3f} | largest-profile top1 {b['top1_accuracy']:.3f} | "
              f"chance {res[k]['chance_top1']:.3f}")
    print("cases per group (test):", res["test"]["cases_per_group"])
    print(f"missing: {missing}\nwrote {os.path.relpath(path, C.HERE)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
