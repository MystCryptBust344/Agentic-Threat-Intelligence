"""
research/stage2_tfidf_tuned.py: Stage 2, TF-IDF + LR with C and class weighting tuned on validation.

Why: stage2_tfidf.py keeps phase1's C=5 and class_weight='balanced' (only the solver was chosen).
On AZERG that model is far below the type-pair lookup, so this run asks whether the gap is a
tuning artefact. Added AFTER the stage2_tfidf.py test scores were seen; it is reported as a
separate, second configuration, and its choice uses validation only.
Grid (per setup, types+text input, solver = the one chosen in stage2_tfidf.py):
  C in {0.5, 1, 5, 20} x class_weight in {balanced, None}. Best validation macro-F1 wins
  (ties: higher validation accuracy). Then all variants x 5 seeds, test scored once each.
Usage: python -X utf8 research/stage2_tfidf_tuned.py   Writes research/results/stage2_tfidf_tuned.json
"""
import json
import os
import sys

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import metrics as M  # noqa: E402
import re_common as C  # noqa: E402
import re_inputs as R  # noqa: E402
from stage2_tfidf import fit  # noqa: E402

OUT = os.path.join(HERE, "results")
GRID = [(c, w) for c in (0.5, 1.0, 5.0, 20.0) for w in ("balanced", None)]


def make(solver, max_iter, seed, c, w):
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 3), min_df=2, max_features=60_000,
                                  sublinear_tf=True, strip_accents="unicode")),
        ("clf", LogisticRegression(C=c, max_iter=max_iter, class_weight=w, solver=solver, random_state=seed)),
    ])


def main():
    sel = json.load(open(os.path.join(OUT, "stage2_tfidf.json"), encoding="utf-8"))["selection"]
    S = C.setups()
    res = {"protocol": __doc__, "selection": {}, "runs": {}}
    for name, parts in S.items():
        solver, it = sel[name]["chosen"]
        inst = {k: [i for _, i in v] for k, v in parts.items()}
        y = {k: [i.label for i in v] for k, v in inst.items()}
        X = {k: [R.render(d, i, "types+text") for d, i in v] for k, v in parts.items()}
        cands = []
        for c, w in GRID:
            pipe = make(solver, it, 0, c, w)
            conv, sec = fit(pipe, X["train"], y["train"])
            s = M.scores(y["val"], pipe.predict(X["val"]))
            cands.append({"C": c, "class_weight": w, "converged": conv, "val": s})
            print(name, c, w, conv, round(s["macro_f1"], 4), round(s["acc"], 4), flush=True)
        ok = [x for x in cands if x["converged"]] or cands
        best = max(ok, key=lambda x: (x["val"]["macro_f1"], x["val"]["acc"]))
        res["selection"][name] = {"solver": [solver, it], "candidates": cands,
                                  "chosen": [best["C"], best["class_weight"]]}
        c, w = best["C"], best["class_weight"]
        res["runs"][name] = {}
        tp = M.type_pair_baseline(inst["train"], inst["test"])
        hard = M.hard_subset(inst["train"], inst["test"])
        for variant in R.VARIANTS:
            Xv = {k: [R.render(d, i, variant) for d, i in v] for k, v in parts.items()}
            per_seed = []
            for seed in C.SEEDS:
                pipe = make(solver, it, seed, c, w)
                conv, _ = fit(pipe, Xv["train"], y["train"])
                pv_, pt = pipe.predict(Xv["val"]).tolist(), pipe.predict(Xv["test"]).tolist()
                per_seed.append({"seed": seed, "converged": conv, "val": M.scores(y["val"], pv_),
                                 "test": M.scores(y["test"], pt)})
                if seed == C.SEEDS[0]:
                    proba = pipe.predict_proba(Xv["test"])
                    classes = list(pipe.classes_)
                    with open(os.path.join(OUT, "preds", f"tfidftuned_{name.replace('/', '_')}_{variant}.json"), "w") as f:
                        json.dump({"pred": pt, "gold": y["test"], "classes": classes,
                                   "p_pred": [float(proba[r, classes.index(p)]) for r, p in enumerate(pt)],
                                   "keys": [i.key for i in inst["test"]]}, f)
                    seed0 = {"per_class_test": M.per_class(y["test"], pt, y["train"]),
                             "hard_test": M.scores([y["test"][j] for j in hard], [pt[j] for j in hard]),
                             "mcnemar_vs_type_pair_test": M.mcnemar(y["test"], pt, tp)}
            agg = {}
            for split in ("val", "test"):
                for m in ("acc", "acc_positive_only", "macro_f1", "macro_f1_positive_labels"):
                    v = [r[split][m] for r in per_seed if r[split][m] is not None]
                    agg[f"{split}_{m}_mean"] = float(np.mean(v)) if v else None
                    agg[f"{split}_{m}_std"] = float(np.std(v, ddof=1)) if len(v) > 1 else None
            res["runs"][name][variant] = {"C": c, "class_weight": w, "seeds": per_seed, "aggregate": agg, **seed0}
            print(name, variant, round(agg["test_acc_mean"], 4), round(agg["test_macro_f1_mean"], 4), flush=True)
        with open(os.path.join(OUT, "stage2_tfidf_tuned.json"), "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
