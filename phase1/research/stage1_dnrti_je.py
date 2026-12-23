"""
research/stage1_dnrti_je.py: Stage 1 audit of DNRTI-JE, the file the authors' notebook actually
loads (TIJERE repository). Checks whether the TIRE findings hold on it and on its real split.

1. Split sizes vs the notebook's printed sizes (4,934 / 822 / 823).
2. Majority and type-pair baselines on that split; ambiguity (H(label | type pair)).
3. Label construction tests (same as TIRE: completeness, mixed type pairs, distance).
4. Exact and near-duplicate overlap of test/val with train.
5. TF-IDF + LR (phase1 settings, liblinear) on types+text, text and types, seed 0 (deterministic).
Usage: python -X utf8 research/stage1_dnrti_je.py   Writes research/results/stage1_dnrti_je.json
"""
import json
import os
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import datasets as D  # noqa: E402
import metrics as M  # noqa: E402
import re_inputs as R  # noqa: E402
from stage1_audit import baseline_block, overlap_block, split_parts, tire_construction, dup_vs_clean_baseline  # noqa: E402
from stage2_tfidf import fit, make  # noqa: E402


def main():
    docs, meta = D.load_dnrti_je()
    parts = split_parts(docs)
    inst = [i for d in docs for i in d["instances"]]
    res = {"meta": meta, "n_samples": len(docs), "unique_texts": len({d["text"] for d in docs}),
           "unique_texts_normalised": len({M.norm_text(d["text"]) for d in docs}),
           "split_sizes": {k: len(v) for k, v in parts.items()},
           "notebook_printed_sizes": {"train": 4934, "val": 822, "test": 823},
           "entity_types": dict(Counter(e[1] for d in docs for e in d["entities"])),
           "labels": dict(Counter(i.label for i in inst).most_common()),
           "ambiguity_all": M.ambiguity(inst),
           "baselines_test": baseline_block(parts["train"], parts["test"]),
           "baselines_val": baseline_block(parts["train"], parts["val"]),
           "construction": tire_construction(docs),
           "overlap_test": overlap_block(parts["train"], parts["test"]),
           "overlap_val": overlap_block(parts["train"], parts["val"]),
           "type_pair_by_duplicate_status_test": dup_vs_clean_baseline(parts["train"], parts["test"]),
           "tfidf": {}}
    pairs = {k: [(d, i) for d in v for i in d["instances"]] for k, v in parts.items()}
    y = {k: [i.label for _, i in v] for k, v in pairs.items()}
    tp = M.type_pair_baseline([i for _, i in pairs["train"]], [i for _, i in pairs["test"]])
    for variant in ("types+text", "text", "types"):
        X = {k: [R.render(d, i, variant) for d, i in v] for k, v in pairs.items()}
        pipe = make("liblinear", 1000, 0)
        conv, _ = fit(pipe, X["train"], y["train"])
        pt = pipe.predict(X["test"]).tolist()
        res["tfidf"][variant] = {"converged": conv, "val": M.scores(y["val"], pipe.predict(X["val"]).tolist()),
                                 "test": M.scores(y["test"], pt), "mcnemar_vs_type_pair": M.mcnemar(y["test"], pt, tp)}
        print(variant, res["tfidf"][variant]["test"]["acc"], flush=True)
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    with open(os.path.join(HERE, "results", "stage1_dnrti_je.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, default=str)
    b = res["baselines_test"]
    print("sizes", res["split_sizes"], "type pair acc", b["type_pair"]["acc"], "majority", b["majority"]["acc"],
          "H(y|tp)", res["ambiguity_all"]["H_label_given_type_pair_bits"],
          "dup share", res["overlap_test"]["share_test_docs_with_duplicate"])


if __name__ == "__main__":
    main()
