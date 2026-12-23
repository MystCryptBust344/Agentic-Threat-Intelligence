"""
diagnostics.py  —  Phase 1 UQ diagnostics
==========================================
1. Confidence distribution on the REAL held-out test split (issue 11).
2. Calibration (issue 13): features built with features.instance_feature,
   exactly as in training ([E1]/[E2] markers, correct direction), on the
   held-out test split saved by the training run. Reports a 10-bin
   reliability table, Expected Calibration Error (ECE) and the policy-bucket
   table, and states plainly whether accuracy is monotonic in confidence.
3. NER sanity check (known bad tokens must not be tagged).

Usage:
    python -X utf8 diagnostics.py
"""

import argparse
import os
import pickle
import sys
from typing import Dict, List, Optional, Sequence

import numpy as np

from features import (instance_feature, instances_in_split, load_split_membership, load_tire,
                      SPLIT_MEMBERSHIP_JSON, TIRE_JSON)
from triplet_extractor import TripletExtractor, extract_entities_heuristic

_HERE = os.path.dirname(os.path.abspath(__file__))
FAST_MODEL_PATH = os.path.join(_HERE, "models", "fast_extractor.pkl")

POLICY_BUCKETS = [
    (0.0, 0.50, "< 0.50 (REJECTED)"),
    (0.50, 0.70, "0.50-0.70 (FLAGGED)"),
    (0.70, 0.90, "0.70-0.90 (ACCEPT-partial)"),
    (0.90, 1.0000001, ">= 0.90 (ACCEPT-full)"),
]


# ── NER sanity sentences ───────────────────────────────────────────────────────
_NER_TEST_CASES = [
    {"text": "APT29 used Cobalt Strike against the US Government.",
     "must_not_contain": ["used", "against", "Government"]},
    {"text": "The Lazarus Group deployed WannaCry ransomware targeting financial sector organizations.",
     "must_not_contain": ["ransomware", "targeting"]},
    {"text": "admin@338 targeted organizations using spear phishing emails.",
     "must_not_contain": ["using", "organizations"]},
    {"text": "The actor exploited CVE-2021-44228 to gain remote code execution.",
     "must_not_contain": ["actor", "gain", "remote"]},
    {"text": "The campaign was attributed to BlackBear, a previously unknown group.",
     "must_not_contain": ["campaign", "unknown", "previously"]},
]


def run_ner_sanity_check() -> bool:
    """Returns True if no known-bad token is tagged in any test sentence."""
    ok = True
    for tc in _NER_TEST_CASES:
        names = {e[0].lower() for e in extract_entities_heuristic(tc["text"])}
        bad = [b for b in tc["must_not_contain"] if b.lower() in names]
        print(f"  {'FAIL' if bad else 'PASS'}  {tc['text'][:60]}  {bad or ''}")
        ok = ok and not bad
    return ok


# ── Held-out data ──────────────────────────────────────────────────────────────
def load_model(path: str = FAST_MODEL_PATH):
    with open(path, "rb") as f:
        saved = pickle.load(f)
    return saved["pipeline"]


def held_out_instances(split: str = "test", raw: Optional[list] = None,
                       include_no_relation: bool = True):
    """Instances whose sentence is in the split the training run actually used."""
    raw = raw if raw is not None else load_tire(TIRE_JSON)
    return instances_in_split(raw, load_split_membership(SPLIT_MEMBERSHIP_JSON)[split],
                              include_no_relation)


# ── Calibration (issue 13) ─────────────────────────────────────────────────────
def reliability_table(conf: Sequence[float], correct: Sequence[float], n_bins: int = 10) -> Dict:
    """Equal-width bins on [0,1]. ECE = sum_b (n_b/N) * |acc_b - conf_b|."""
    conf = np.asarray(conf, dtype=float)
    correct = np.asarray(correct, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    rows, ece, n = [], 0.0, len(conf)
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        mask = (conf >= lo) & ((conf < hi) if b < n_bins - 1 else (conf <= hi))
        k = int(mask.sum())
        if k == 0:
            rows.append({"lo": lo, "hi": hi, "n": 0, "conf": None, "acc": None})
            continue
        acc_b, conf_b = float(correct[mask].mean()), float(conf[mask].mean())
        ece += (k / n) * abs(acc_b - conf_b)
        rows.append({"lo": lo, "hi": hi, "n": k, "conf": conf_b, "acc": acc_b})
    return {"rows": rows, "ece": float(ece), "n": n}


def is_monotonic(accs: List[Optional[float]]) -> bool:
    filled = [a for a in accs if a is not None]
    return all(a <= b for a, b in zip(filled, filled[1:]))


def calibration_report(pipeline, instances, n_bins: int = 10, verbose: bool = True) -> Dict:
    """Top-label calibration of the relation classifier on the given instances."""
    feats = [instance_feature(i) for i in instances]       # same function as training
    gold = [i.label for i in instances]
    proba = pipeline.predict_proba(feats)
    classes = list(pipeline.classes_)
    pred = [classes[j] for j in proba.argmax(axis=1)]
    conf = proba.max(axis=1)
    correct = np.array([p == g for p, g in zip(pred, gold)], dtype=float)

    rel = reliability_table(conf, correct, n_bins)
    policy = []
    for lo, hi, label in POLICY_BUCKETS:
        mask = (conf >= lo) & (conf < hi)
        k = int(mask.sum())
        policy.append({"bucket": label, "n": k, "acc": float(correct[mask].mean()) if k else None})
    rel_mono = is_monotonic([r["acc"] for r in rel["rows"]])
    pol_mono = is_monotonic([p["acc"] for p in policy])
    report = {"n": len(gold), "accuracy": float(correct.mean()), "ece": rel["ece"],
              "reliability": rel["rows"], "policy_buckets": policy,
              "monotonic_reliability_bins": rel_mono, "monotonic_policy_buckets": pol_mono}
    if verbose:
        print(f"\n  Calibration on {len(gold):,} held-out relation instances "
              f"(accuracy {report['accuracy']:.4f})")
        print(f"  {'bin':<13} {'N':>6} {'mean conf':>10} {'accuracy':>9} {'gap':>7}")
        for r in rel["rows"]:
            if r["n"] == 0:
                print(f"  [{r['lo']:.1f}, {r['hi']:.1f})  {0:>6} {'-':>10} {'-':>9}")
            else:
                print(f"  [{r['lo']:.1f}, {r['hi']:.1f})  {r['n']:>6} {r['conf']:>10.3f} "
                      f"{r['acc']:>9.3f} {r['acc'] - r['conf']:>+7.3f}")
        print(f"  ECE = {rel['ece']:.4f}")
        print("\n  Policy buckets:")
        for p in policy:
            acc = "-" if p["acc"] is None else f"{p['acc']:.3f}"
            print(f"    {p['bucket']:<28} N={p['n']:>6}  acc={acc}")
        print(f"\n  Accuracy monotonic over the 10 reliability bins : {'YES' if rel_mono else 'NO'}")
        print(f"  Accuracy monotonic over the 4 policy buckets    : {'YES' if pol_mono else 'NO'}")
        if not (rel_mono and pol_mono):
            print("  CALIBRATION IS NOT MONOTONIC: higher confidence does not always mean "
                  "higher accuracy on this held-out set.")
    return report


def confidence_distribution(pipeline, instances) -> Dict:
    """Issue 11: c_NLP = P(gold) distribution on the real held-out set."""
    from features import gold_probability
    feats = [instance_feature(i) for i in instances]
    proba = pipeline.predict_proba(feats)
    classes = list(pipeline.classes_)
    c = []
    for row, inst in zip(proba, instances):
        p = gold_probability(row, classes, inst.label)
        c.append(0.0 if p is None else p)
    c = np.asarray(c)
    buckets = {"ACCEPTED": int((c >= 0.70).sum()), "FLAGGED": int(((c >= 0.5) & (c < 0.7)).sum()),
               "REJECTED": int((c < 0.5).sum())}
    return {"n": len(c), "std": float(c.std()) if len(c) else 0.0,
            "unique": len(set(c.round(3))), "mean": float(c.mean()) if len(c) else 0.0,
            "buckets": buckets, "values": c}


def run_diagnostics(args) -> int:
    if not os.path.exists(FAST_MODEL_PATH) or not os.path.exists(SPLIT_MEMBERSHIP_JSON):
        print("[ERROR] Model or split membership missing. Run: python -X utf8 train_relation_extractor.py")
        return 1
    TripletExtractor()   # prints model summary
    pipeline = load_model()
    raw = load_tire(TIRE_JSON)

    print("\n[1/3] c_NLP = P(gold) on the held-out TEST split (positive relations)")
    dist = confidence_distribution(pipeline, held_out_instances("test", raw, include_no_relation=False))
    print(f"  n={dist['n']:,}  mean={dist['mean']:.4f}  std={dist['std']:.4f}  "
          f"unique(3dp)={dist['unique']}  buckets={dist['buckets']}")

    print("\n[2/3] Calibration on the held-out TEST split (all relation instances)")
    calibration_report(pipeline, held_out_instances("test", raw))

    print("\n[3/3] NER sanity check")
    ner_ok = run_ner_sanity_check()
    print(f"\n  NER sanity: {'PASS' if ner_ok else 'FAIL'}")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Phase 1 Diagnostic Tool")
    sys.exit(run_diagnostics(parser.parse_args()))
