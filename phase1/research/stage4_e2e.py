"""
research/stage4_e2e.py: Stage 4, end to end on the TIRE variant-grouped test split.

Pipeline: predicted entities (fine-tuned CySecBERT token classifier, Stage 3, one prediction file
per seed) -> every ordered pair with the earlier entity as head (TIRE's own construction) ->
TF-IDF + LR relation classifier (types+text, solver chosen on validation in Stage 2, trained on
the grouped train split, same seed) -> triples (head span, head type, relation, tail span,
tail type) for every pair not predicted noRelation.
Gold: the positive (non-noRelation) relations of the same test sentences. Texts that occur more than
once in the split are scored once (first document), as in Stage 3.
Strict F1: a triple is correct only if both spans, both types and the relation all match.
Reported next to the same metric with GOLD entities (relation errors only) and a relaxed variant
(spans and relation must match, entity types ignored).
Usage: python -X utf8 research/stage4_e2e.py     (needs stage3_ner.py and stage2_tfidf.py results)
Writes research/results/stage4_e2e.json
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import datasets as D  # noqa: E402
import re_common as C  # noqa: E402
import re_inputs as R  # noqa: E402
from stage2_tfidf import fit, make  # noqa: E402

OUT = os.path.join(HERE, "results")
NO = "noRelation"


def prf(gold, pred):
    tp = len(gold & pred)
    p = tp / len(pred) if pred else 0.0
    r = tp / len(gold) if gold else 0.0
    return {"precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0,
            "tp": tp, "n_gold": len(gold), "n_pred": len(pred)}


def pairs_from_entities(doc, ents):
    """ents: [(start, end, type)] -> Instances for every pair, earlier entity as head."""
    toks = doc["text"].split()
    ents = sorted(ents)
    out = []
    for a in range(len(ents)):
        for b in range(a + 1, len(ents)):
            (s1, e1, t1), (s2, e2, t2) = ents[a], ents[b]
            out.append(D.Instance(head=" ".join(toks[s1:e1]), head_type=t1, tail=" ".join(toks[s2:e2]),
                                  tail_type=t2, label="?", key=f"{a}:{b}",
                                  extra={"head_span": (s1, e1), "tail_span": (s2, e2)}))
    return out


def triples(insts, labels, typed=True):
    return {(i.extra["head_span"], i.head_type if typed else "", lab,
             i.extra["tail_span"], i.tail_type if typed else "")
            for i, lab in zip(insts, labels) if lab != NO}


def main():
    sel = json.load(open(os.path.join(OUT, "stage2_tfidf.json"), encoding="utf-8"))["selection"]
    solver, it = sel["TIRE/grouped"]["chosen"]
    parts = C.setups(("TIRE/grouped",))["TIRE/grouped"]
    first = {}
    n_variant_docs = 0
    for d, _ in parts["test"]:
        if d["text"] not in first:
            first[d["text"]] = d
        elif first[d["text"]] is not d:
            n_variant_docs += 1
    test_docs = list(first.values())
    gold_insts = {d["doc_id"]: d["instances"] for d in test_docs}
    X_tr = [R.render(d, i, "types+text") for d, i in parts["train"]]
    y_tr = [i.label for _, i in parts["train"]]
    res = {"protocol": __doc__, "relation_model": ["tfidf types+text", solver, it],
           "test_sentences": len(test_docs), "seeds": []}
    for seed in C.SEEDS:
        path = os.path.join(OUT, "preds", f"ner_tire_test_s{seed}.json")
        if not os.path.exists(path):
            print("missing NER predictions for seed", seed, "- skipped")
            res.setdefault("missing_ner_seeds", []).append(seed)
            continue
        ner = {x["text"]: [tuple(p) for p in x["pred"]] for x in json.load(open(path, encoding="utf-8"))}
        pipe = make(solver, it, seed)
        fit(pipe, X_tr, y_tr)
        G, Pg, Pe, Gu, Pgu, Peu = set(), set(), set(), set(), set(), set()
        n_missing_text = 0
        for d in test_docs:
            gi = gold_insts[d["doc_id"]]
            gold_lab = [i.label for i in gi]
            pred_gold_ent = pipe.predict([R.render(d, i, "types+text") for i in gi]).tolist() if gi else []
            if d["text"] not in ner:
                n_missing_text += 1
            pe = pairs_from_entities(d, ner.get(d["text"], []))
            pred_e2e = pipe.predict([R.render(d, i, "types+text") for i in pe]).tolist() if pe else []
            tag = d["doc_id"]
            for S_, insts, labs, typed in ((G, gi, gold_lab, True), (Pg, gi, pred_gold_ent, True),
                                           (Pe, pe, pred_e2e, True), (Gu, gi, gold_lab, False),
                                           (Pgu, gi, pred_gold_ent, False), (Peu, pe, pred_e2e, False)):
                S_ |= {(tag,) + t for t in triples(insts, labs, typed)}
        r = {"seed": seed, "gold_entities_strict": prf(G, Pg), "predicted_entities_strict": prf(G, Pe),
             "gold_entities_untyped": prf(Gu, Pgu), "predicted_entities_untyped": prf(Gu, Peu),
             "test_texts_without_ner_prediction": n_missing_text}
        res["seeds"].append(r)
        print(seed, {k: round(v["f1"], 4) for k, v in r.items() if isinstance(v, dict)}, flush=True)
    res["texts_scored_once_extra_variant_docs"] = n_variant_docs
    agg = {}
    for k in ("gold_entities_strict", "predicted_entities_strict", "gold_entities_untyped", "predicted_entities_untyped"):
        for m in ("precision", "recall", "f1"):
            v = [r[k][m] for r in res["seeds"]]
            if v:
                agg[f"{k}_{m}"] = [float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else None]
    res["aggregate"] = agg
    with open(os.path.join(OUT, "stage4_e2e.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print("wrote", os.path.join(OUT, "stage4_e2e.json"))


if __name__ == "__main__":
    main()
