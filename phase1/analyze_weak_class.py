"""
analyze_weak_class.py: why one relation class scores badly (default: "contains").

Read-only analysis. It does not train or tune anything: it loads the saved production
model (models/fast_extractor.pkl), the saved split (models/split_membership.json) and the
saved out-of-fold scores (models/tire_oof_scores.json), and reports for the class:

  - instance and sentence counts in train / val / test
  - the (head type, tail type) pairs it occurs with, and what every relation with the
    same type pair looks like in train
  - what the production model predicts for it on val and test (and its P(class))
  - what the out-of-fold models predicted for it (all splits)
  - what the type-pair lookup baseline predicts for it
  - how often anything is predicted as the class

Usage:  python -X utf8 analyze_weak_class.py [--label contains]
Writes: models/weak_class_<label>.json
"""
import argparse
import json
import os
import pickle
from collections import Counter, defaultdict

import numpy as np

from features import (iter_tire_instances, instance_feature, load_split_membership, load_tire,
                      text_key, type_pair, type_pair_baseline)

_HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(_HERE, "models")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="contains")
    ap.add_argument("--examples", type=int, default=5)
    args = ap.parse_args()
    label = args.label

    raw = load_tire()
    split_keys = load_split_membership()
    which = {k: name for name, keys in split_keys.items() for k in keys}
    instances = list(iter_tire_instances(raw))
    parts = defaultdict(list)
    for inst in instances:
        parts[which[text_key(inst.text)]].append(inst)

    with open(os.path.join(MODEL_DIR, "fast_extractor.pkl"), "rb") as f:
        bundle = pickle.load(f)
    pipe = bundle["pipeline"]
    classes = list(pipe.classes_)
    with open(os.path.join(MODEL_DIR, "tire_oof_scores.json"), encoding="utf-8") as f:
        oof = json.load(f)["scores"]

    out = {"label": label, "model_has_class": label in classes}
    print(f"Class: {label}   (in the model's classes: {label in classes})")

    # 1. Counts
    counts = {}
    for name in ("train", "val", "test"):
        hits = [i for i in parts[name] if i.label == label]
        counts[name] = {"instances": len(hits), "sentences": len({i.text for i in hits}),
                        "share_of_split": round(len(hits) / len(parts[name]), 5)}
    out["counts"] = counts
    print("\n1. Counts")
    for name, c in counts.items():
        print(f"   {name:5s}: {c['instances']:4d} instances in {c['sentences']:3d} sentences "
              f"({100 * c['share_of_split']:.2f}% of the split)")

    # 2. Type pairs, and what train says for the same pairs
    pairs = Counter(type_pair(i) for i in instances if i.label == label)
    train_by_pair = defaultdict(Counter)
    for i in parts["train"]:
        train_by_pair[type_pair(i)][i.label] += 1
    out["type_pairs"] = []
    print("\n2. Type pairs (head -> tail) and the train labels for the same pair")
    for (h, t), n in pairs.most_common():
        dist = train_by_pair[(h, t)]
        out["type_pairs"].append({"head_type": h, "tail_type": t, "instances_all_splits": n,
                                  "train_labels_for_pair": dict(dist.most_common())})
        print(f"   {h} -> {t}: {n} '{label}' instances; train labels for this pair: "
              f"{dict(dist.most_common())}")

    # 3. Production model on val and test
    print("\n3. Production model predictions for gold '%s'" % label)
    out["production_model"] = {}
    for name in ("val", "test"):
        hits = [i for i in parts[name] if i.label == label]
        if not hits:
            print(f"   {name}: no instances")
            continue
        X = [instance_feature(i) for i in hits]
        proba = pipe.predict_proba(X)
        preds = [classes[j] for j in proba.argmax(1)]
        p_label = proba[:, classes.index(label)] if label in classes else np.zeros(len(hits))
        rank = [int((row > row[classes.index(label)]).sum()) + 1 for row in proba] if label in classes else []
        all_pred = pipe.predict([instance_feature(i) for i in parts[name]])
        n_pred_as = int((all_pred == label).sum())
        res = {"predicted_as": dict(Counter(preds).most_common()),
               "p_label_mean": float(p_label.mean()), "p_label_max": float(p_label.max()),
               "rank_of_label_median": float(np.median(rank)) if rank else None,
               "instances_predicted_as_label_in_split": n_pred_as}
        out["production_model"][name] = res
        print(f"   {name}: predicted as {res['predicted_as']}")
        print(f"         P({label}) mean {res['p_label_mean']:.4f}, max {res['p_label_max']:.4f}; "
              f"median rank of '{label}' among {len(classes)} classes: {res['rank_of_label_median']}")
        print(f"         instances of any gold label predicted as '{label}' in {name}: {n_pred_as}")

    # 4. Out-of-fold predictions (every positive instance, scored by a model that never saw it)
    oof_preds = defaultdict(Counter)
    oof_p = defaultdict(list)
    for inst in instances:
        if inst.label != label:
            continue
        rec = oof.get(f"{inst.sample_idx}:{inst.rel_idx}")
        if rec is None:
            continue
        name = which[text_key(inst.text)]
        oof_preds[name][rec["pred"]] += 1
        oof_p[name].append(rec["p_gold"])
    out["out_of_fold"] = {n: {"predicted_as": dict(c.most_common()),
                              "p_gold_mean": float(np.mean(oof_p[n]))} for n, c in oof_preds.items()}
    print("\n4. Out-of-fold predictions for gold '%s'" % label)
    for n in ("train", "val", "test"):
        if n in out["out_of_fold"]:
            r = out["out_of_fold"][n]
            print(f"   {n}: {r['predicted_as']}  (mean P(gold) {r['p_gold_mean']:.4f})")

    # 5. Type-pair lookup baseline
    print("\n5. Type-pair baseline (most frequent train label for the type pair)")
    out["type_pair_baseline"] = {}
    for name in ("val", "test"):
        hits = [i for i in parts[name] if i.label == label]
        if not hits:
            continue
        _acc, preds = type_pair_baseline(parts["train"], hits)
        out["type_pair_baseline"][name] = dict(Counter(preds).most_common())
        print(f"   {name}: predicted as {out['type_pair_baseline'][name]}")

    # 6. Examples
    print("\n6. Examples (val)")
    ex = [i for i in parts["val"] if i.label == label][:args.examples]
    out["examples_val"] = []
    for i in ex:
        p = pipe.predict([instance_feature(i)])[0]
        out["examples_val"].append({"head": i.head, "head_type": i.head_type, "tail": i.tail,
                                    "tail_type": i.tail_type, "predicted": p, "text": i.text})
        print(f"   [{i.head_type}] {i.head} -> [{i.tail_type}] {i.tail}: predicted {p}")
        print(f"      {i.text[:160]}")

    path = os.path.join(MODEL_DIR, f"weak_class_{label}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, sort_keys=True)
    print(f"\nWrote {path}")


if __name__ == "__main__":
    main()
