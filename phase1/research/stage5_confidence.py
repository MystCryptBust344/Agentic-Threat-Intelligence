"""
research/stage5_confidence.py: Stage 5, confidence of the relation model.

Model: TF-IDF + LR with the solver chosen on validation (research/results/stage2_tfidf.json),
inputs types+text (phase1 production input) and text (types hidden); every setup; 5 seeds.
1. Calibration, fitted on VALIDATION only, scored on test before and after:
   - temperature scaling of log-probabilities (one T, NLL minimised on val);
   - isotonic regression of top-label confidence against correctness on val.
   ECE (10 equal-width bins, top label), top-label Brier, multi-class Brier (raw and temperature;
   isotonic changes only the top-label confidence), reliability tables (seed 0).
   Neither method changes the predicted label, so accuracy is unchanged.
2. Separating correct from incorrect edges on test: model confidence (raw top-label probability)
   vs the type-pair frequency score P(predicted label | type pair) estimated on train.
   AUROC, risk-coverage (error rate when keeping the top x% by score) and AURC; the AUROC
   difference gets a 95% document-bootstrap interval (1,000 resamples, seed 0).
Usage: python -X utf8 research/stage5_confidence.py     Writes research/results/stage5_confidence.json
"""
import json
import os
import sys

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.isotonic import IsotonicRegression

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import metrics as M  # noqa: E402
import re_common as C  # noqa: E402
import re_inputs as R  # noqa: E402
from stage2_tfidf import fit, make  # noqa: E402

OUT = os.path.join(HERE, "results")
VARIANTS = ["types+text", "text"]
EPS = 1e-12


def softmax_t(logp, t):
    z = logp / t
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def fit_temperature(logp, y_idx):
    def nll(t):
        p = softmax_t(logp, t)
        return -np.mean(np.log(p[np.arange(len(y_idx)), y_idx] + EPS))
    r = minimize_scalar(nll, bounds=(0.05, 20.0), method="bounded")
    return float(r.x)


def calib_block(conf, correct, proba=None, classes=None, y=None):
    out = {"ece": M.ece(conf, correct), "brier_top": M.brier_top(conf, correct)}
    if proba is not None:
        out["brier_multiclass"] = M.brier_multiclass(proba, classes, y)
    return out


def boot_auroc_diff(a, b, correct, groups, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    g = {}
    for k, gid in enumerate(groups):
        g.setdefault(gid, []).append(k)
    sets = [np.array(v) for v in g.values()]
    a, b, c = map(np.asarray, (a, b, correct))
    diffs = []
    for _ in range(n):
        idx = np.concatenate([sets[j] for j in rng.integers(0, len(sets), len(sets))])
        da, db = M.auroc(a[idx], c[idx]), M.auroc(b[idx], c[idx])
        if da is not None and db is not None:
            diffs.append(da - db)
    return [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))] if diffs else None


def main():
    sel = json.load(open(os.path.join(OUT, "stage2_tfidf.json"), encoding="utf-8"))["selection"]
    S = C.setups()
    res = {"protocol": __doc__, "runs": {}}
    for name, parts in S.items():
        solver, it = sel[name]["chosen"]
        inst = {k: [i for _, i in v] for k, v in parts.items()}
        y = {k: [i.label for i in v] for k, v in inst.items()}
        groups = [d["doc_id"] for d, _ in parts["test"]]
        res["runs"][name] = {}
        for variant in VARIANTS:
            X = {k: [R.render(d, i, variant) for d, i in v] for k, v in parts.items()}
            per_seed = []
            for seed in C.SEEDS:
                pipe = make(solver, it, seed)
                fit(pipe, X["train"], y["train"])
                classes = list(pipe.classes_)
                cidx = {c: k for k, c in enumerate(classes)}
                pv, pt = pipe.predict_proba(X["val"]), pipe.predict_proba(X["test"])
                predv = [classes[k] for k in pv.argmax(1)]
                predt = [classes[k] for k in pt.argmax(1)]
                corr_v = np.array([a == b for a, b in zip(predv, y["val"])], float)
                corr_t = np.array([a == b for a, b in zip(predt, y["test"])], float)
                # temperature: gold labels unseen in train cannot be scored by NLL -> excluded from fit
                keep = [k for k, l in enumerate(y["val"]) if l in cidx]
                T = fit_temperature(np.log(pv[keep] + EPS), np.array([cidx[y["val"][k]] for k in keep]))
                pt_T = softmax_t(np.log(pt + EPS), T)
                iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(pv.max(1), corr_v)
                conf_raw, conf_T, conf_iso = pt.max(1), pt_T.max(1), iso.predict(pt.max(1))
                tpf = M.type_pair_frequency_score(inst["train"], inst["test"], predt)
                r = {"seed": seed, "temperature": T, "test_acc": float(corr_t.mean()),
                     "test_n_errors": int((1 - corr_t).sum()),
                     "uncalibrated": calib_block(conf_raw, corr_t, pt, classes, y["test"]),
                     "temperature_scaled": calib_block(conf_T, corr_t, pt_T, classes, y["test"]),
                     "isotonic": calib_block(conf_iso, corr_t),
                     "auroc_model_conf": M.auroc(conf_raw, corr_t),
                     "auroc_type_pair_freq": M.auroc(tpf, corr_t),
                     "risk_coverage_model_conf": M.risk_coverage(conf_raw, corr_t),
                     "risk_coverage_type_pair_freq": M.risk_coverage(tpf, corr_t)}
                if seed == C.SEEDS[0]:
                    r["reliability_test"] = {"uncalibrated": M.reliability_table(conf_raw, corr_t),
                                             "temperature_scaled": M.reliability_table(conf_T, corr_t),
                                             "isotonic": M.reliability_table(conf_iso, corr_t)}
                    r["auroc_diff_ci95_doc_bootstrap"] = boot_auroc_diff(conf_raw, tpf, corr_t, groups)
                per_seed.append(r)
                print(name, variant, seed, "T=%.2f" % T, "ECE %.4f->%.4f/%.4f" % (
                    r["uncalibrated"]["ece"], r["temperature_scaled"]["ece"], r["isotonic"]["ece"]),
                    "AUROC conf %s tp %s" % (r["auroc_model_conf"], r["auroc_type_pair_freq"]), flush=True)
            agg = {}
            for key in ("test_acc", "temperature", "auroc_model_conf", "auroc_type_pair_freq"):
                v = [p[key] for p in per_seed if p[key] is not None]
                agg[key] = [float(np.mean(v)), float(np.std(v, ddof=1))] if len(v) > 1 else None
            for blk in ("uncalibrated", "temperature_scaled", "isotonic"):
                for m in ("ece", "brier_top", "brier_multiclass"):
                    v = [p[blk][m] for p in per_seed if m in p[blk]]
                    if v:
                        agg[f"{blk}_{m}"] = [float(np.mean(v)), float(np.std(v, ddof=1))]
            for sc in ("model_conf", "type_pair_freq"):
                v = [p[f"risk_coverage_{sc}"]["aurc"] for p in per_seed]
                agg[f"aurc_{sc}"] = [float(np.mean(v)), float(np.std(v, ddof=1))]
            a = [p["auroc_model_conf"] for p in per_seed]
            b = [p["auroc_type_pair_freq"] for p in per_seed]
            if None not in a and None not in b:
                agg["auroc_paired_over_seeds"] = M.paired_t(a, b)
            res["runs"][name][variant] = {"solver": [solver, it], "seeds": per_seed, "aggregate": agg}
        with open(os.path.join(OUT, "stage5_confidence.json"), "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
    print("wrote", os.path.join(OUT, "stage5_confidence.json"))


if __name__ == "__main__":
    main()
