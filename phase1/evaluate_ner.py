"""
evaluate_ner.py — precision / recall / F1 of the tiered rule-based NER (issue 6)
===============================================================================
The tiered NER (triplet_extractor.extract_entities_heuristic) is what Phase 1
uses for raw-text ingestion. Training still uses TIRE gold entities. This
script measures the NER on two gold-annotated corpora that are already in the
repository:

  1. TIRE held-out TEST sentences (models/split_membership.json), gold entity
     types mapped from TIRE codes to the NER's STIX-style labels.
  2. CyberNER (../CyberNER/dataset/cyberner_combined_stix.csv), STIX 2.1 tags
     (issue 9: this is how CyberNER is used in Phase 1).

Matching is exact on the normalised entity string within a sentence:
  - "typed":   string AND label must match
  - "untyped": string only
Gold entity types the NER has no label for are kept in the gold set (they
count against recall), so the numbers are not inflated. Candidate-Entity
(Tier 2) predictions match any gold type in "typed" mode only if the gold
label is Threat-Actor or Malware (the two types its context patterns target).

Usage:
    python -X utf8 evaluate_ner.py              # writes models/ner_eval.json
    python -X utf8 evaluate_ner.py --max-cyberner-sentences 0   # all sentences
"""

import argparse
import json
import os
import re
from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Set, Tuple

from features import TIRE_JSON, load_split_membership, load_tire, text_key
from triplet_extractor import extract_entities_heuristic

_HERE = os.path.dirname(os.path.abspath(__file__))
CYBERNER_CSV = os.path.join(_HERE, "..", "CyberNER", "dataset", "cyberner_combined_stix.csv")
OUT_JSON = os.path.join(_HERE, "models", "ner_eval.json")

# TIRE entity code -> NER label (None = the NER has no such label)
TIRE_TO_NER = {
    "APT": "Threat-Actor", "MAL": "Malware", "TOOL": "Malware", "ACT": "Attack-Pattern",
    "VULID": "Vulnerability", "VULNAME": "Vulnerability", "DOM": "Domain", "URL": "Domain",
    "IDTY": "Identity", "SECTEAM": "Security-Team",
}
# CyberNER STIX tag -> NER label
STIX_TO_NER = {
    "Threat-Actor": "Threat-Actor", "Intrusion-Set": "Threat-Actor", "Malware": "Malware",
    "Tool": "Malware", "Attack-Pattern": "Attack-Pattern", "Vulnerability": "Vulnerability",
    "Domain-Name": "Domain", "URL": "Domain", "Identity": "Identity",
}
CANDIDATE_OK = {"Threat-Actor", "Malware"}


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


def _predict(text: str) -> List[Tuple[str, str, float]]:
    return [(norm(n), lbl, c) for n, lbl, c in extract_entities_heuristic(text)]


def score(gold_sents: Iterable[Tuple[str, Set[Tuple[str, str]]]]) -> Dict:
    """gold_sents: (sentence, {(normalised entity, NER label or 'OTHER:<type>')})."""
    tp = {"typed": 0, "untyped": 0}
    n_pred = n_gold = 0
    per_type = defaultdict(lambda: Counter())
    per_tier = defaultdict(lambda: Counter())
    for text, gold in gold_sents:
        preds = _predict(text)
        n_pred += len(preds)
        n_gold += len(gold)
        gold_strings = {g for g, _ in gold}
        for g, t in gold:
            per_type[t]["gold"] += 1
        matched_typed: Set[Tuple[str, str]] = set()
        for name, lbl, conf in preds:
            tier = "tier1" if conf >= 1.0 else "tier2"
            per_tier[tier]["pred"] += 1
            per_type[lbl]["pred"] += 1
            if name in gold_strings:
                tp["untyped"] += 1
                per_tier[tier]["tp_untyped"] += 1
            hit = None
            for g, t in gold:
                if g == name and (t == lbl or (lbl == "Candidate-Entity" and t in CANDIDATE_OK)):
                    hit = (g, t)
                    break
            if hit and hit not in matched_typed:
                matched_typed.add(hit)
                tp["typed"] += 1
                per_tier[tier]["tp_typed"] += 1
                per_type[hit[1]]["tp"] += 1

    def prf(t):
        p = t / n_pred if n_pred else 0.0
        r = t / n_gold if n_gold else 0.0
        return {"precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0}

    types = {}
    for t, c in sorted(per_type.items()):
        types[t] = {"gold": c["gold"], "pred": c["pred"], "tp_typed": c["tp"],
                    "recall": c["tp"] / c["gold"] if c["gold"] else None}
    return {"n_pred": n_pred, "n_gold": n_gold,
            "typed": {"tp": tp["typed"], **prf(tp["typed"])},
            "untyped": {"tp": tp["untyped"], **prf(tp["untyped"])},
            "per_type": types, "per_tier": {k: dict(v) for k, v in per_tier.items()}}


def tire_gold(split: str = "test") -> List[Tuple[str, Set[Tuple[str, str]]]]:
    raw = load_tire(TIRE_JSON)
    keys = load_split_membership()[split]
    out, seen = [], set()
    for s in raw:
        t = s.get("text", "")
        if text_key(t) not in keys or t in seen:
            continue
        seen.add(t)
        gold = {(norm(e[2]), TIRE_TO_NER.get(e[3], f"OTHER:{e[3]}")) for e in s.get("entities", [])}
        out.append((t, gold))
    return out


def cyberner_gold(max_sentences: int = 0) -> List[Tuple[str, Set[Tuple[str, str]]]]:
    import pandas as pd
    df = pd.read_csv(CYBERNER_CSV, keep_default_na=False)
    out = []
    for (_src, _sid), g in df.groupby(["Source", "Sentence_ID"], sort=True):
        words, tags = g["Word"].astype(str).tolist(), g["STIX_Tag"].tolist()
        ents, cur, cur_t = set(), [], None
        for w, tag in zip(words + [""], tags + ["O"]):
            if tag.startswith("B-") or tag == "O" or (tag.startswith("I-") and tag[2:] != cur_t):
                if cur:
                    ents.add((norm(" ".join(cur)), STIX_TO_NER.get(cur_t, f"OTHER:{cur_t}")))
                cur, cur_t = ([w], tag[2:]) if tag != "O" else ([], None)
            else:
                cur.append(w)
        out.append((" ".join(words), ents))
        if max_sentences and len(out) >= max_sentences:
            break
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-cyberner-sentences", type=int, default=0,
                    help="0 = all sentences (default)")
    args = ap.parse_args()
    report = {"matching": "exact normalised string per sentence; typed and untyped"}
    report["tire_test"] = score(tire_gold("test"))
    if os.path.exists(CYBERNER_CSV):
        report["cyberner"] = score(cyberner_gold(args.max_cyberner_sentences))
    else:
        report["cyberner"] = "CyberNER CSV not found"
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, sort_keys=True)
    for name in ("tire_test", "cyberner"):
        r = report[name]
        if isinstance(r, str):
            print(f"{name}: {r}")
            continue
        print(f"\n{name}: gold={r['n_gold']:,} predicted={r['n_pred']:,}")
        for mode in ("typed", "untyped"):
            m = r[mode]
            print(f"  {mode:8s} P={m['precision']:.3f} R={m['recall']:.3f} F1={m['f1']:.3f} (tp={m['tp']:,})")
    print(f"\nSaved {OUT_JSON}")


if __name__ == "__main__":
    main()
