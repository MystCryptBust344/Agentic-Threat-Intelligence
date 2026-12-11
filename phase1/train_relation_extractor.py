"""
train_relation_extractor.py  —  Phase 1 relation extractor (TF-IDF + LR)
========================================================================
1. Reads TIRE with the correct relation direction (features.py, issue 2):
   TIRE stores [label, tail, head]; E1 = head (subject), E2 = tail (object).
2. Sentence-grouped train/val/test split (seed 42): no sentence in two splits.
3. Majority baseline on the same split + collapse guard (model not saved if collapsed).
4. Out-of-fold scoring of EVERY TIRE relation (issue 3): K-fold grouped by
   sentence; each instance is scored by a model that never saw its sentence.
   These scores, not in-sample predictions, are what ingestion uses as c_nlp.

Usage:
    python -X utf8 train_relation_extractor.py            # full training + OOF
    python -X utf8 train_relation_extractor.py --folds 5
Outputs (models/): fast_extractor.pkl, label_map.json, confusion_matrix.txt,
                   tire_oof_scores.json, training_metrics.json
"""

import argparse
import json
import logging
import os
import pickle
import time
from collections import Counter
from typing import Callable, Dict, List, Optional

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.pipeline import Pipeline

from joblib import Parallel, delayed

from features import (
    SEED, SPLIT_MEMBERSHIP_JSON, TIRE_JSON, TireInstance, assign_folds, gold_probability,
    instance_feature, iter_tire_instances, load_tire, sha256_file, split_texts, text_key,
    type_pair_baseline, unique_texts_in_order, variant_groups, relation_scores,
)

logger = logging.getLogger("train_relation_extractor")

# ── Config ─────────────────────────────────────────────────────────────────────
_HERE            = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR        = os.path.join(_HERE, "models")
FAST_MODEL_PATH  = os.path.join(MODEL_DIR, "fast_extractor.pkl")
LABEL_MAP_FILE   = os.path.join(MODEL_DIR, "label_map.json")
CM_PATH          = os.path.join(MODEL_DIR, "confusion_matrix.txt")
OOF_PATH         = os.path.join(MODEL_DIR, "tire_oof_scores.json")
METRICS_PATH     = os.path.join(MODEL_DIR, "training_metrics.json")
N_FOLDS          = 5

# Hard collapse-guard thresholds (fail the build if not met)
MIN_UNIQUE_CONFS = 20     # distinct confidence values (rounded to 3dp) required
MIN_CONF_STD     = 0.03   # minimum confidence std-dev across validation set
MIN_VIABLE_DELTA = 0.05   # model must beat majority by at least 5pp or build fails


def make_pipeline() -> Pipeline:
    """The one model definition used for the production model and every OOF fold."""
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 3),
            min_df=2,
            max_features=60_000,
            sublinear_tf=True,
            strip_accents="unicode",
        )),
        # liblinear, C=20: chosen on the VALIDATION split of this grouped split
        # (research/stage2_tfidf.py solver selection, research/stage2_tfidf_tuned.py C x weight grid;
        # val macro-F1 0.977 vs 0.874 for the old saga/1000 setting, which never converged).
        ("clf", LogisticRegression(
            C=20.0,
            max_iter=1000,
            class_weight="balanced",
            solver="liblinear",
            random_state=SEED,
        )),
    ])


# ── Sentence-grouped split ────────────────────────────────────────────────────
def build_split(raw: list, seed: int = SEED) -> Dict:
    """Split by augmented-variant GROUP (features.variant_groups), so no variant of
    a held-out sentence is in training."""
    instances = list(iter_tire_instances(raw))
    texts = unique_texts_in_order(instances)
    groups = variant_groups(raw, texts)
    split = split_texts(texts, seed=seed, groups=groups)
    which = {t: name for name, ts in split.items() for t in ts}
    parts = {name: [i for i in instances if which[i.text] == name] for name in split}
    return {"instances": instances, "texts": texts, "split": split, "parts": parts,
            "groups": groups}


# ── Collapse Guard ─────────────────────────────────────────────────────────────
def _collapse_guard(pipeline: Pipeline, X_val: List[str]) -> Dict:
    """Hard assertion before saving: the model must not output near-constant confidences."""
    proba     = pipeline.predict_proba(X_val)
    max_confs = proba.max(axis=1)
    unique    = len(set(max_confs.round(3)))
    std       = float(max_confs.std())
    mean_conf = float(max_confs.mean())
    print(f"\n  [Collapse Guard] unique(3dp)={unique} (> {MIN_UNIQUE_CONFS})  "
          f"std={std:.4f} (> {MIN_CONF_STD})  mean={mean_conf:.4f}")
    if unique <= MIN_UNIQUE_CONFS or std <= MIN_CONF_STD:
        raise AssertionError(f"COLLAPSE DETECTED — MODEL NOT SAVED (unique={unique}, std={std:.4f})")
    print("  Guard PASSED — model is discriminating (not collapsed)")
    return {"unique": unique, "std": std, "mean": mean_conf,
            "min": float(max_confs.min()), "max": float(max_confs.max())}


# ── Out-of-fold scoring (issue 3) ─────────────────────────────────────────────
def compute_oof_scores(instances: List[TireInstance], k: int = N_FOLDS, seed: int = SEED,
                       pipeline_factory: Callable[[], Pipeline] = make_pipeline,
                       on_fold: Callable = None, n_jobs: int = 1,
                       groups: Optional[Dict[str, int]] = None) -> Dict:
    """
    Score every non-noRelation instance with a model trained on the OTHER folds.
    Folds are assigned per SENTENCE (all instances of a sentence share a fold),
    so no sentence is ever scored by a model trained on it.

    on_fold(fold, train_texts, scored_texts) is called for every fold before
    fitting; tests use it to verify zero overlap on the indices actually used.

    Returns {"k", "seed", "folds": {text_sha1: fold}, "scores": {key: {...}},
             "unseen_gold": {label: count}}
    """
    texts = unique_texts_in_order(instances)
    # groups: augmented variants of a sentence share one fold (see features.variant_groups)
    fold_of = assign_folds(texts, k=k, seed=seed, groups=groups)
    scores: Dict[str, Dict] = {}
    unseen: Counter = Counter()
    jobs = []
    for fold in range(k):
        train = [i for i in instances if fold_of[i.text] != fold]
        held  = [i for i in instances if fold_of[i.text] == fold and i.label != "noRelation"]
        train_texts = {i.text for i in train}
        held_texts = {i.text for i in held}
        if on_fold is not None:
            on_fold(fold, train_texts, held_texts)
        if train_texts & held_texts:
            raise AssertionError(f"fold {fold}: {len(train_texts & held_texts)} sentences in both")
        if held:
            jobs.append((fold, train, held, len(train_texts), len(held_texts)))

    def _fit_score(train, held):
        pipe = pipeline_factory()
        pipe.fit([instance_feature(i) for i in train], [i.label for i in train])
        return list(pipe.classes_), pipe.predict_proba([instance_feature(i) for i in held])

    # Folds are independent and every fit is seeded, so running them in
    # parallel gives the same numbers as running them one after another.
    results = Parallel(n_jobs=n_jobs)(delayed(_fit_score)(tr, hd) for _f, tr, hd, _a, _b in jobs)
    for (fold, train, held, n_tr, n_held), (classes, proba) in zip(jobs, results):
        for inst, row in zip(held, proba):
            p_gold = gold_probability(row, classes, inst.label)
            if p_gold is None:
                unseen[inst.label] += 1
                logger.warning("fold %d: gold label %r unseen in training -> c_nlp=0.0",
                               fold, inst.label)
            pred_idx = int(np.argmax(row))
            scores[inst.key] = {
                "p_gold": 0.0 if p_gold is None else p_gold,
                "gold_seen_in_training": p_gold is not None,
                "pred": classes[pred_idx],
                "p_pred": float(row[pred_idx]),
                "fold": fold,
            }
        print(f"  fold {fold}: trained on {n_tr:,} sentences, "
              f"scored {len(held):,} relations from {n_held:,} held-out sentences")
    return {"k": k, "seed": seed,
            "folds": {text_key(t): f for t, f in fold_of.items()},
            "scores": scores, "unseen_gold": dict(unseen)}


def _hist(values: np.ndarray) -> Dict[str, int]:
    edges = [(0.0, 0.50, "<0.50"), (0.50, 0.70, "0.50-0.70"),
             (0.70, 0.90, "0.70-0.90"), (0.90, 1.01, ">=0.90")]
    return {lbl: int(((values >= lo) & (values < hi)).sum()) for lo, hi, lbl in edges}


# ── Training ───────────────────────────────────────────────────────────────────
def train_fast_model(n_folds: int = N_FOLDS) -> Dict:
    os.makedirs(MODEL_DIR, exist_ok=True)
    print("\n" + "=" * 60)
    print("  Phase 1 — Relation Extractor (TF-IDF + LR), seed", SEED)
    print("=" * 60)

    raw = load_tire(TIRE_JSON)
    data = build_split(raw)
    parts = data["parts"]
    X = {k: [instance_feature(i) for i in v] for k, v in parts.items()}
    y = {k: [i.label for i in v] for k, v in parts.items()}
    sp = data["split"]
    print(f"\n[1/6] {len(data['texts']):,} unique sentences, {len(data['instances']):,} relation instances")
    for name in ("train", "val", "test"):
        print(f"  {name:5s}: {len(sp[name]):,} sentences -> {len(X[name]):,} instances")
    overlap = (set(sp["train"]) & set(sp["val"])) | (set(sp["train"]) & set(sp["test"])) \
        | (set(sp["val"]) & set(sp["test"]))
    assert not overlap, f"SPLIT OVERLAP BUG: {len(overlap)} sentences in two splits"

    all_labels = sorted(set(y["train"] + y["val"] + y["test"]))
    label_map = {lbl: i for i, lbl in enumerate(all_labels)}
    with open(LABEL_MAP_FILE, "w", encoding="utf-8") as f:
        json.dump(label_map, f, indent=2)

    print("\n[2/6] Per-class counts (train / val):")
    tr_c, va_c = Counter(y["train"]), Counter(y["val"])
    for lbl in all_labels:
        note = "  [LOW-N]" if va_c.get(lbl, 0) < 15 else ""
        print(f"  {lbl:<20} {tr_c.get(lbl, 0):>7,} {va_c.get(lbl, 0):>7,}{note}")

    print("\n[3/6] Majority-class baseline (val, same split)")
    majority_label, majority_n = va_c.most_common(1)[0]
    majority_acc = majority_n / len(y["val"])
    min_viable = majority_acc + MIN_VIABLE_DELTA
    print(f"  '{majority_label}' {majority_acc:.4f}; build floor {min_viable:.4f}")

    # Issue 14: entity-type-pair-only and majority baselines on the same split.
    baselines = {}
    for name in ("val", "test"):
        cnt = Counter(y[name])
        baselines[name] = {
            "majority": cnt.most_common(1)[0][1] / len(y[name]),
            "type_pair_only": type_pair_baseline(parts["train"], parts[name])[0],
        }
    print(f"  type-pair-only baseline: val={baselines['val']['type_pair_only']:.4f} "
          f"test={baselines['test']['type_pair_only']:.4f}")

    # Issue 10: persist the split that is ACTUALLY used, so tests check it
    # instead of re-deriving one.
    with open(SPLIT_MEMBERSHIP_JSON, "w", encoding="utf-8") as f:
        json.dump({"seed": SEED, "dataset_sha256": sha256_file(TIRE_JSON),
                   "grouping": "augmented-variant groups (features.variant_groups)",
                   "groups": {text_key(t): g for t, g in data["groups"].items()},
                   "splits": {k: sorted(text_key(t) for t in v) for k, v in sp.items()}},
                  f, sort_keys=True)

    print("\n[4/6] Training on the train split ...")
    t0 = time.time()
    pipeline = make_pipeline()
    import warnings
    from sklearn.exceptions import ConvergenceWarning
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        pipeline.fit(X["train"], y["train"])
    converged = not any(issubclass(w.category, ConvergenceWarning) for w in caught)
    print(f"  optimiser converged: {converged}")
    if not converged:
        raise AssertionError("BUILD FAIL: the relation classifier did not converge")
    print(f"  done in {time.time() - t0:.1f}s; classes_ = {list(pipeline.classes_) == all_labels and 'all labels' or list(pipeline.classes_)}")

    y_pred = pipeline.predict(X["val"])
    val_acc = float((np.array(y_pred) == np.array(y["val"])).mean())
    test_acc = float((pipeline.predict(X["test"]) == np.array(y["test"])).mean())
    # Accuracy on positive relations only and macro-F1, model vs type-pair baseline
    detailed = {}
    for name in ("val", "test"):
        detailed[name] = {
            "model": relation_scores(y[name], list(pipeline.predict(X[name]))),
            "type_pair_only": relation_scores(y[name], type_pair_baseline(parts["train"], parts[name])[1]),
        }
        for who in ("model", "type_pair_only"):
            r = detailed[name][who]
            print(f"  {name} {who:15s} acc={r['acc']:.4f} acc_pos={r['acc_positive_only']:.4f} "
                  f"macroF1={r['macro_f1']:.4f} macroF1_pos={r['macro_f1_positive_labels']:.4f}")
    print(f"\n[5/6] val_acc={val_acc:.4f}  test_acc={test_acc:.4f}  majority={majority_acc:.4f}")
    if val_acc < min_viable:
        raise AssertionError(f"BUILD FAIL: val_acc={val_acc:.4f} < {min_viable:.4f}")
    print(classification_report(y["val"], y_pred, labels=all_labels, zero_division=0))
    cm = confusion_matrix(y["val"], y_pred, labels=all_labels)
    np.savetxt(CM_PATH, cm, fmt="%4d", delimiter=",", header=",".join(all_labels), comments="")

    guard = _collapse_guard(pipeline, X["val"])

    print(f"\n[6/6] Out-of-fold scoring of all TIRE relations ({n_folds} folds, grouped by sentence)")
    t0 = time.time()
    oof = compute_oof_scores(data["instances"], k=n_folds,
                             n_jobs=min(n_folds, os.cpu_count() or 1), groups=data["groups"])
    oof["dataset_sha256"] = sha256_file(TIRE_JSON)
    with open(OOF_PATH, "w", encoding="utf-8") as f:
        json.dump(oof, f, sort_keys=True)
    p_gold = np.array([v["p_gold"] for v in oof["scores"].values()])
    print(f"  {len(p_gold):,} relations scored out-of-fold in {time.time() - t0:.1f}s; "
          f"unseen gold labels: {oof['unseen_gold'] or 'none'}")
    print(f"  OOF p_gold histogram: {_hist(p_gold)}  mean={p_gold.mean():.4f}")

    metrics = {
        "seed": SEED, "n_folds": n_folds,
        "classifier": {k: v for k, v in pipeline.named_steps["clf"].get_params().items()
                       if k in ("C", "solver", "max_iter", "class_weight")},
        "converged": converged,
        "per_class_val": {l: {"f1": float(f)} for l, f in zip(all_labels, f1_score(
            y["val"], y_pred, labels=all_labels, average=None, zero_division=0))},
        "dataset_sha256": oof["dataset_sha256"],
        "n_sentences": {k: len(v) for k, v in sp.items()},
        "n_instances": {k: len(v) for k, v in X.items()},
        "val_acc": val_acc, "test_acc": test_acc,
        "majority_label": majority_label, "majority_acc": majority_acc,
        "baselines": baselines,
        "detailed_scores": detailed,
        "baseline_note": ("STIX2 entity-type pairs largely determine the relation in TIRE: "
                          "compare val_acc with the type-pair-only baseline, not only with "
                          "the majority baseline."),
        "guard": guard,
        "oof_p_gold_hist": _hist(p_gold),
        "oof_p_gold_mean": float(p_gold.mean()),
        "oof_unseen_gold": oof["unseen_gold"],
    }
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, sort_keys=True)

    payload = {
        "pipeline": pipeline,
        "label_map": label_map,
        "classes": list(pipeline.classes_),     # the model's own class order
        "val_acc": val_acc,
        "test_acc": test_acc,
        "majority_acc": majority_acc,
        "baselines"     : baselines,
        "min_viable_acc": min_viable,
        "guard": guard,
        "split_info": {"n_unique_texts": len(data["texts"]),
                       **{f"n_{k}_texts": len(v) for k, v in sp.items()}},
        "relation_direction": "E1=head=entities[rel[2]], E2=tail=entities[rel[1]]",
    }
    with open(FAST_MODEL_PATH, "wb") as f:
        pickle.dump(payload, f)
    print(f"\n  Accuracy vs baselines (val): model={val_acc:.4f}  "
          f"type-pair-only={baselines['val']['type_pair_only']:.4f}  "
          f"majority={baselines['val']['majority']:.4f}")
    print("  Note: STIX2 entity-type pairs largely determine the relation in TIRE.")
    print(f"\n  Saved {FAST_MODEL_PATH}, {OOF_PATH}, {METRICS_PATH}, {SPLIT_MEMBERSHIP_JSON}")
    return metrics


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
    ap = argparse.ArgumentParser(description="Train the Phase 1 relation extractor")
    ap.add_argument("--folds", type=int, default=N_FOLDS,
                    help=f"folds for out-of-fold scoring (default {N_FOLDS})")
    train_fast_model(ap.parse_args().folds)
