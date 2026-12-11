"""
check_near_duplicates.py: augmented-variant (near-duplicate) leakage check for TIRE
====================================================================================
The TIRE file is `dnrti_aug_stix2_je.json`, the augmented DNRTI set. Many sentences
occur again with an entity swapped, e.g.
    "The APT41 will also use a compromised account ..."
    "The group will also use a compromised account ..."
A split by exact sentence text can put such variants in train and in test.

This script measures, on the split saved by training (models/split_membership.json):
  * masked-exact pairs: identical after entity spans are replaced by [TYPE]
  * raw-token Jaccard >= 0.8
  * the full grouping rule of features.variant_groups (the rule training now uses)
and how many of those pairs cross train/val/test. Writes models/near_duplicate_report.json.

Usage:
    python -X utf8 check_near_duplicates.py
    python -X utf8 check_near_duplicates.py --split-file OLD_split_membership.json
"""
import argparse
import json
import os
from collections import Counter, defaultdict

from features import (TIRE_JSON, SPLIT_MEMBERSHIP_JSON, iter_tire_instances, jaccard_pairs,
                      load_split_membership, load_tire, masked_tokens, text_key,
                      unique_texts_in_order, variant_pairs)

_HERE = os.path.dirname(os.path.abspath(__file__))
OUT_JSON = os.path.join(_HERE, "models", "near_duplicate_report.json")


def cross_split(texts, split_of, pairs):
    c, held = Counter(), set()
    for i, j in pairs:
        a, b = split_of[texts[i]], split_of[texts[j]]
        if a != b:
            c["-".join(sorted((a, b)))] += 1
            for x, sx, so in ((i, a, b), (j, b, a)):
                if sx in ("val", "test") and so == "train":
                    held.add(texts[x])
    return {"pairs": len(pairs), "cross_split_pairs": dict(sorted(c.items())),
            "heldout_sentences_with_a_train_variant":
                dict(sorted(Counter(split_of[t] for t in held).items()))}


def analyse(raw, split_keys):
    texts = unique_texts_in_order(iter_tire_instances(raw))
    key_split = {k: s for s, ks in split_keys.items() for k in ks}
    split_of = {t: key_split[text_key(t)] for t in texts}
    masked = {}
    for s in raw:
        masked.setdefault(s.get("text", ""), masked_tokens(s))
    by_mask = defaultdict(list)
    for i, t in enumerate(texts):
        by_mask[" ".join(masked[t])].append(i)
    exact = [(g[0], j) for g in by_mask.values() for j in g[1:]]
    raw_jac = [(i, j) for i, j, _ in jaccard_pairs([t.split() for t in texts])]
    rule = variant_pairs(texts, masked)
    examples = []
    for i, j in rule:
        a, b = split_of[texts[i]], split_of[texts[j]]
        if a != b and len(texts[i].split()) >= 10 and len(examples) < 8:
            examples.append({"a": [a, texts[i]], "b": [b, texts[j]]})
    return {"sentences": len(texts),
            "masked_exact": cross_split(texts, split_of, exact),
            "raw_token_jaccard_ge_0.8": cross_split(texts, split_of, raw_jac),
            "variant_rule": cross_split(texts, split_of, rule),
            "examples_crossing_splits": examples}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split-file", default=SPLIT_MEMBERSHIP_JSON)
    ap.add_argument("--out", default=OUT_JSON)
    args = ap.parse_args()
    report = analyse(load_tire(TIRE_JSON), load_split_membership(args.split_file))
    report["split_file"] = os.path.basename(args.split_file)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, sort_keys=True)
    print(json.dumps({k: v for k, v in report.items() if k != "examples_crossing_splits"}, indent=2))
    for ex in report["examples_crossing_splits"][:4]:
        print(f"\n  [{ex['a'][0]}] {ex['a'][1][:120]}\n  [{ex['b'][0]}] {ex['b'][1][:120]}")
    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
