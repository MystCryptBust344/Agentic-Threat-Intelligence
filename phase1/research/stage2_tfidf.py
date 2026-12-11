"""
research/stage2_tfidf.py: Stage 2, TF-IDF + logistic regression relation classifier.

1. Optimiser selection on VALIDATION only (types+text input, the phase1 production input):
   saga max_iter=1000 (phase1 setting, does not converge), lbfgs max_iter=5000,
   liblinear (one-vs-rest). C=5.0, class_weight='balanced' and the TF-IDF settings stay as in
   phase1 (not tuned). The best *converged* candidate by validation macro-F1 is kept per setup.
2. Final runs: every ablation variant (research/re_inputs.py) x setup x 5 seeds; validation
   and test scored once per configuration. Baselines (majority, type pair) in every table.
Usage: python -X utf8 research/stage2_tfidf.py [SETUP ...]   (default: all three setups)
Naming setups (e.g. AZERG/published) reruns only those and merges them into the existing JSON.
Writes research/results/stage2_tfidf.json, research/results/preds/tfidf_*.json
"""
import json
import os
import sys
import time
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import metrics as M  # noqa: E402
import re_common as C  # noqa: E402
import re_inputs as R  # noqa: E402

OUT = os.path.join(HERE, "results")
CANDIDATES = [("saga", 1000), ("lbfgs", 5000), ("liblinear", 1000)]


def make(solver, max_iter, seed):
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 3), min_df=2, max_features=60_000,
                                  sublinear_tf=True, strip_accents="unicode")),
        ("clf", LogisticRegression(C=5.0, max_iter=max_iter, class_weight="balanced",
                                   solver=solver, random_state=seed)),
    ])


def fit(pipe, X, y):
    t = time.time()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always", ConvergenceWarning)
        pipe.fit(X, y)
    conv = not any(issubclass(x.category, ConvergenceWarning) for x in w)
    return conv, time.time() - t


def main(names=None):
    os.makedirs(os.path.join(OUT, "preds"), exist_ok=True)
    S = C.setups(names) if names else C.setups()
    path = os.path.join(OUT, "stage2_tfidf.json")
    res = {"selection": {}, "runs": {}, "baselines": {}}
    if names and os.path.exists(path):
        res = json.load(open(path, encoding="utf-8"))
    for name, parts in S.items():
        inst = {k: [i for _, i in v] for k, v in parts.items()}
        y = {k: [i.label for i in v] for k, v in inst.items()}
        # baselines
        res["baselines"][name] = {}
        for k in ("val", "test"):
            tp = M.type_pair_baseline(inst["train"], inst[k])
            mj = M.majority_baseline(y["train"], len(y[k]))
            hard = M.hard_subset(inst["train"], inst[k])
            res["baselines"][name][k] = {
                "majority": M.scores(y[k], mj), "type_pair": M.scores(y[k], tp),
                "hard_subset_n": len(hard),
                "type_pair_hard": M.scores([y[k][j] for j in hard], [tp[j] for j in hard]),
                "majority_hard": M.scores([y[k][j] for j in hard], [mj[j] for j in hard])}
        # 1. optimiser selection on validation (types+text)
        X = {k: [R.render(d, i, "types+text") for d, i in v] for k, v in parts.items()}
        sel = []
        for solver, it in CANDIDATES:
            pipe = make(solver, it, 0)
            conv, sec = fit(pipe, X["train"], y["train"])
            s = M.scores(y["val"], pipe.predict(X["val"]))
            sel.append({"solver": solver, "max_iter": it, "converged": conv, "seconds": round(sec, 1),
                        "n_iter": [int(v) for v in np.ravel(pipe["clf"].n_iter_)][:3], "val": s})
            print(name, solver, conv, round(sec), s["macro_f1"], flush=True)
        ok = [c for c in sel if c["converged"]] or sel
        best = max(ok, key=lambda c: c["val"]["macro_f1"])
        res["selection"][name] = {"candidates": sel, "chosen": (best["solver"], best["max_iter"])}
        solver, it = best["solver"], best["max_iter"]
        # 2. final runs
        res["runs"][name] = {}
        for variant in R.VARIANTS:
            Xv = {k: [R.render(d, i, variant) for d, i in v] for k, v in parts.items()}
            per_seed = []
            for seed in C.SEEDS:
                pipe = make(solver, it, seed)
                conv, sec = fit(pipe, Xv["train"], y["train"])
                pv, pt = pipe.predict(Xv["val"]).tolist(), pipe.predict(Xv["test"]).tolist()
                proba = pipe.predict_proba(Xv["test"])
                per_seed.append({"seed": seed, "converged": conv, "seconds": round(sec, 1),
                                 "val": M.scores(y["val"], pv), "test": M.scores(y["test"], pt)})
                if seed == C.SEEDS[0]:
                    classes = list(pipe.classes_)
                    with open(os.path.join(OUT, "preds", f"tfidf_{name.replace('/', '_')}_{variant}.json"), "w") as f:
                        json.dump({"pred": pt, "gold": y["test"], "classes": classes,
                                   "proba_max": proba.max(1).tolist(),
                                   "p_pred": [float(proba[r, classes.index(p)]) for r, p in enumerate(pt)],
                                   "keys": [i.key for i in inst["test"]]}, f)
                    hard = M.hard_subset(inst["train"], inst["test"])
                    tp = M.type_pair_baseline(inst["train"], inst["test"])
                    seed0 = {"per_class_test": M.per_class(y["test"], pt, y["train"]),
                             "hard_test": M.scores([y["test"][j] for j in hard], [pt[j] for j in hard]),
                             "mcnemar_vs_type_pair_test": M.mcnemar(y["test"], pt, tp),
                             "test_acc_ci95_doc_bootstrap": M.bootstrap_ci(
                                 y["test"], pt, "acc", groups=[d["doc_id"] for d, _ in parts["test"]])}
            agg = {}
            for split in ("val", "test"):
                for m in ("acc", "acc_positive_only", "macro_f1", "macro_f1_positive_labels"):
                    v = [r[split][m] for r in per_seed if r[split][m] is not None]
                    agg[f"{split}_{m}_mean"] = float(np.mean(v)) if v else None
                    agg[f"{split}_{m}_std"] = float(np.std(v, ddof=1)) if len(v) > 1 else None
            res["runs"][name][variant] = {"solver": solver, "max_iter": it, "seeds": per_seed,
                                          "aggregate": agg, **seed0}
            print(name, variant, round(agg["test_acc_mean"], 4), round(agg["test_macro_f1_mean"], 4), flush=True)
        with open(os.path.join(OUT, "stage2_tfidf.json"), "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
    print("wrote", os.path.join(OUT, "stage2_tfidf.json"))


if __name__ == "__main__":
    main(sys.argv[1:] or None)
