"""
research/stage2_cross.py: Stage 2 cross-dataset test (train on one dataset, test on the other).

Directions: TIRE/grouped train -> AZERG test, and AZERG train -> TIRE/grouped test.
Labels and entity types are mapped with research/label_mapping.json, which was written before any
cross-dataset result was seen. Shared label space: uses, targets, located-at, noRelation, other.

Direction. TIRE has inverse labels (usedBy, targetedBy) and always puts the earlier entity first;
AZERG puts the actor first. Swapping a TEST pair according to its gold label would leak the label,
so test pairs are never swapped. Instead scoring is direction-agnostic:
  * training pairs with an inverse TIRE label are swapped (gold is known in training);
  * every test pair is predicted in both orders; if the original order gives a positive shared
    label (uses / targets / located-at) that is the prediction, else if the reversed order gives
    one that is the prediction, else the original-order prediction (noRelation or other);
  * gold is the mapped label without its direction.
The same protocol is applied to an in-domain reference model (trained on the target's own train
split with mapped labels), so the cross-dataset drop is measured like for like.
Models: majority, type-pair lookup (mapped types), TF-IDF + LR (types+text and text), 5 seeds.
The solver is the one chosen on the SOURCE validation set in research/results/stage2_tfidf.json.
Usage: python -X utf8 research/stage2_cross.py     Writes research/results/stage2_cross.json
"""
import copy
import json
import os
import sys
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import metrics as M  # noqa: E402
import re_common as C  # noqa: E402
import re_inputs as R  # noqa: E402
from stage2_tfidf import fit, make  # noqa: E402

OUT = os.path.join(HERE, "results")
MAP = json.load(open(os.path.join(HERE, "label_mapping.json"), encoding="utf-8"))
POS = {"uses", "targets", "located-at"}
VARIANTS = ["types+text", "text"]
SETUP = {"TIRE": "TIRE/grouped", "AZERG": "AZERG/published"}


def swap(inst):
    s = copy.deepcopy(inst)
    s.head, s.tail = inst.tail, inst.head
    s.head_type, s.tail_type = inst.tail_type, inst.head_type
    if "head_span" in inst.extra:
        s.extra["head_span"], s.extra["tail_span"] = inst.extra["tail_span"], inst.extra["head_span"]
    return s


def mapped(ds, inst):
    """(instance with mapped types and label, reverse flag)."""
    m = copy.deepcopy(inst)
    if ds == "TIRE":
        lab, rev = MAP["tire_label"].get(inst.label, ["other", False])
        m.head_type = MAP["tire_type"][inst.head_type]
        m.tail_type = MAP["tire_type"][inst.tail_type]
    else:
        lab, rev = MAP["azerg_label"].get(inst.label, "other"), False
    m.label = lab
    return m, rev


def train_pairs(ds, pairs):
    out = []
    for d, i in pairs:
        m, rev = mapped(ds, i)
        out.append((d, swap(m) if rev else m))
    return out


def test_pairs(ds, pairs):
    return [(d, mapped(ds, i)[0]) for d, i in pairs]


def combine(fwd, rev):
    return [f if f in POS else (r if r in POS else f) for f, r in zip(fwd, rev)]


def type_pair_predict(train, test):
    fwd = M.type_pair_baseline(train, test)
    rev = M.type_pair_baseline(train, [swap(i) for i in test])
    return combine(fwd, rev)


def chosen_solver(setup):
    sel = json.load(open(os.path.join(OUT, "stage2_tfidf.json"), encoding="utf-8"))["selection"]
    if setup not in sel:
        raise SystemExit(f"no validation-selected solver for {setup}: run stage2_tfidf.py first")
    return sel[setup]["chosen"]


def run(src, tgt, S):
    tr = train_pairs(src, S[SETUP[src]]["train"])
    va = test_pairs(src, S[SETUP[src]]["val"])
    te = test_pairs(tgt, S[SETUP[tgt]]["test"])
    ref_tr = train_pairs(tgt, S[SETUP[tgt]]["train"])
    y_te = [i.label for _, i in te]
    groups = [d["doc_id"] for d, _ in te]
    res = {"source": SETUP[src], "target": SETUP[tgt], "n_train": len(tr), "n_test": len(te),
           "train_label_counts": dict(Counter(i.label for _, i in tr)),
           "test_label_counts": dict(Counter(y_te)),
           "unseen_test_type_pairs": sum(1 for _, i in te
                                         if i.type_pair not in {j.type_pair for _, j in tr}
                                         and swap(i).type_pair not in {j.type_pair for _, j in tr}),
           "models": {}}
    maj = M.majority_baseline([i.label for _, i in tr], len(te))
    tp = type_pair_predict([i for _, i in tr], [i for _, i in te])
    tp_ref = type_pair_predict([i for _, i in ref_tr], [i for _, i in te])
    res["models"]["majority"] = {"test": M.scores(y_te, maj)}
    res["models"]["type_pair"] = {"test": M.scores(y_te, tp), "per_class": M.per_class(y_te, tp)}
    res["models"]["type_pair_in_domain_reference"] = {"test": M.scores(y_te, tp_ref)}
    for variant in VARIANTS:
        for tag, train, solver_setup in (("cross", tr, SETUP[src]), ("in_domain_reference", ref_tr, SETUP[tgt])):
            solver, it = chosen_solver(solver_setup)
            X = [R.render(d, i, variant) for d, i in train]
            y = [i.label for _, i in train]
            Xf = [R.render(d, i, variant) for d, i in te]
            Xr = [R.render(d, swap(i), variant) for d, i in te]
            Xv = [R.render(d, i, variant) for d, i in va]
            Xvr = [R.render(d, swap(i), variant) for d, i in va]
            per_seed = []
            for seed in C.SEEDS:
                pipe = make(solver, it, seed)
                conv, sec = fit(pipe, X, y)
                pred = combine(pipe.predict(Xf).tolist(), pipe.predict(Xr).tolist())
                r = {"seed": seed, "converged": conv, "test": M.scores(y_te, pred)}
                if tag == "cross":     # source validation (selection data), for reference
                    r["source_val"] = M.scores([i.label for _, i in va],
                                               combine(pipe.predict(Xv).tolist(), pipe.predict(Xvr).tolist()))
                per_seed.append(r)
                if seed == C.SEEDS[0]:
                    first = {"per_class": M.per_class(y_te, pred, y),
                             "mcnemar_vs_type_pair": M.mcnemar(y_te, pred, tp if tag == "cross" else tp_ref),
                             "acc_ci95_doc_bootstrap": M.bootstrap_ci(y_te, pred, "acc", groups=groups),
                             "pred_counts": dict(Counter(pred))}
                    if tag == "cross":
                        seed0_pred = pred
                    else:
                        first["mcnemar_vs_cross"] = M.mcnemar(y_te, pred, seed0_pred)
            agg = {}
            for m in ("acc", "acc_positive_only", "macro_f1", "macro_f1_positive_labels"):
                v = [r["test"][m] for r in per_seed if r["test"][m] is not None]
                agg[f"test_{m}_mean"] = float(np.mean(v)) if v else None
                agg[f"test_{m}_std"] = float(np.std(v, ddof=1)) if len(v) > 1 else None
            res["models"][f"tfidf_{variant}_{tag}"] = {"solver": [solver, it], "seeds": per_seed,
                                                       "aggregate": agg, **first}
            print(src, "->", tgt, variant, tag, round(agg["test_acc_mean"], 4),
                  round(agg["test_macro_f1_positive_labels_mean"] or 0, 4), flush=True)
    return res


def main():
    S = C.setups(("TIRE/grouped", "AZERG/published"))
    out = {"protocol": __doc__, "label_mapping_sha256": M_hash(), "runs": {}}
    for src, tgt in (("TIRE", "AZERG"), ("AZERG", "TIRE")):
        out["runs"][f"{src}->{tgt}"] = run(src, tgt, S)
    with open(os.path.join(OUT, "stage2_cross.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("wrote", os.path.join(OUT, "stage2_cross.json"))


def M_hash():
    import hashlib
    return hashlib.sha256(open(os.path.join(HERE, "label_mapping.json"), "rb").read()).hexdigest()


if __name__ == "__main__":
    main()
