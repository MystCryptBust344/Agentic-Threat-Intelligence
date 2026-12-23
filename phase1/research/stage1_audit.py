"""
research/stage1_audit.py: Stage 1 (go / no-go). Is the TIRE finding general?

For every dataset (research/datasets.py):
  - per-class counts, majority and type-pair baselines on the published split
    (train -> test), McNemar test type-pair vs majority, document-bootstrap 95% CI
  - how much the ordered type pair decides the label (ambiguous pairs, entropy, ceiling)
  - exact and near-duplicate overlap between published test and train documents
Across datasets: exact and near-duplicate sentence overlap (incl. CyberNER sources).
TIRE only: tests of how the relation and noRelation labels were constructed.

Deterministic (no model, no randomness). Usage: python -X utf8 research/stage1_audit.py
Writes research/results/stage1.json and research/results/stage1_tables.md
"""
import json
import os
import sys
from collections import Counter, defaultdict
from itertools import combinations

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import datasets as D  # noqa: E402
import metrics as M  # noqa: E402

OUT = os.path.join(HERE, "results")
NEAR = 0.8          # token-set Jaccard threshold, as in phase1/features.py
MIN_TOKENS = 8      # shorter texts are not counted as near-duplicates (boilerplate)


def split_parts(docs, key="published_split"):
    parts = defaultdict(list)
    for d in docs:
        sp = d[key] if key == "published_split" else d["extra"].get(key)
        parts[sp].append(d)
    return parts


def baseline_block(train_docs, test_docs):
    tr = [i for d in train_docs for i in d["instances"]]
    te = [i for d in test_docs for i in d["instances"]]
    groups = [d["doc_id"] for d in test_docs for _ in d["instances"]]
    y = [i.label for i in te]
    maj = M.majority_baseline([i.label for i in tr], len(te))
    tp = M.type_pair_baseline(tr, te)
    hard = M.hard_subset(tr, te)
    unseen = sum(1 for i in te if i.type_pair not in {j.type_pair for j in tr})
    block = {
        "n_train_docs": len(train_docs), "n_test_docs": len(test_docs),
        "n_train": len(tr), "n_test": len(te),
        "train_label_counts": dict(Counter(i.label for i in tr).most_common()),
        "test_label_counts": dict(Counter(y).most_common()),
        "majority": M.scores(y, maj),
        "type_pair": M.scores(y, tp),
        "type_pair_acc_ci95_doc_bootstrap": M.bootstrap_ci(y, tp, "acc", groups=groups),
        "type_pair_macro_f1_ci95_doc_bootstrap": M.bootstrap_ci(y, tp, "macro_f1", groups=groups),
        "mcnemar_type_pair_vs_majority": M.mcnemar(y, tp, maj),
        "type_pair_per_class": M.per_class(y, tp, [i.label for i in tr]),
        "test_type_pairs_unseen_in_train": unseen,
        "hard_subset_size": len(hard),
        "type_pair_on_hard_subset": M.scores([y[k] for k in hard], [tp[k] for k in hard]),
    }
    return block


def overlap_block(train_docs, test_docs):
    """Exact and near-duplicate overlap of test documents with train documents."""
    tr_norm = {M.norm_text(d["text"]) for d in train_docs}
    exact = [M.norm_text(d["text"]) in tr_norm for d in test_docs]
    raw_q = [M.tokens(d["text"]) for d in test_docs]
    raw_r = [M.tokens(d["text"]) for d in train_docs]
    msk_q = [M.tokens(M.mask_entities(d["text"], d["entities"])) for d in test_docs]
    msk_r = [M.tokens(M.mask_entities(d["text"], d["entities"])) for d in train_docs]
    jr = M.max_jaccard(raw_q, raw_r)
    jm = M.max_jaccard(msk_q, msk_r)
    long_enough = np.array([len(t) >= MIN_TOKENS for t in raw_q])
    near = (jr >= NEAR) & long_enough
    near_masked = (jm >= NEAR) & long_enough
    any_dup = np.array(exact) | near | near_masked
    n_inst = np.array([len(d["instances"]) for d in test_docs])
    return {
        "test_docs": len(test_docs),
        "exact_text_in_train": int(sum(exact)),
        "near_dup_raw_jaccard_ge_0.8": int(near.sum()),
        "near_dup_masked_jaccard_ge_0.8": int(near_masked.sum()),
        "any_duplicate_docs": int(any_dup.sum()),
        "share_test_docs_with_duplicate": float(any_dup.mean()) if len(any_dup) else None,
        "share_test_instances_in_duplicate_docs": float(n_inst[any_dup].sum() / n_inst.sum()) if n_inst.sum() else None,
        "median_max_raw_jaccard": float(np.median(jr)) if len(jr) else None,
    }


def dup_vs_clean_baseline(train_docs, test_docs):
    """Type-pair baseline separately on test docs with and without a train duplicate."""
    tr_norm = {M.norm_text(d["text"]) for d in train_docs}
    jr = M.max_jaccard([M.tokens(d["text"]) for d in test_docs], [M.tokens(d["text"]) for d in train_docs])
    jm = M.max_jaccard([M.tokens(M.mask_entities(d["text"], d["entities"])) for d in test_docs],
                       [M.tokens(M.mask_entities(d["text"], d["entities"])) for d in train_docs])
    tr = [i for d in train_docs for i in d["instances"]]
    out = {}
    for name, sel in (("with_duplicate", True), ("without_duplicate", False)):
        docs = [d for d, a, b in zip(test_docs, jr, jm)
                if ((M.norm_text(d["text"]) in tr_norm or ((a >= NEAR or b >= NEAR) and len(M.tokens(d["text"])) >= MIN_TOKENS)) == sel)]
        te = [i for d in docs for i in d["instances"]]
        out[name] = {"docs": len(docs), "type_pair": M.scores([i.label for i in te], M.type_pair_baseline(tr, te))}
    return out


# ── TIRE: how were the labels built? ──────────────────────────────────────────
def tire_construction(docs):
    res = {}
    # 1. completeness: every unordered entity pair annotated exactly once?
    complete, n_ent_hist, extra_pairs, dup_pairs = 0, Counter(), 0, 0
    earlier_first = total = 0
    for d in docs:
        ents = d["extra"]["raw_entities"]
        n = len(ents)
        pairs = [(r[2], r[1]) for r in d["extra"]["relations"]]   # (head idx, tail idx)
        total += len(pairs)
        earlier_first += sum(1 for h, t in pairs if h < t)
        uniq = {tuple(sorted(p)) for p in pairs}
        dup_pairs += len(pairs) - len(uniq)
        expected = {(a, b) for a, b in combinations(range(n), 2)}
        if uniq == expected:
            complete += 1
        extra_pairs += len(uniq - expected)
        n_ent_hist[min(n, 10)] += 1
    res["completeness"] = {"samples": len(docs), "samples_with_every_entity_pair_annotated_once": complete,
                           "relation_tuples": total, "tuples_with_head_before_tail": earlier_first,
                           "duplicate_pair_annotations": dup_pairs}
    # 2. label = f(ordered type pair)?
    inst = [i for d in docs for i in d["instances"]]
    by_pair = defaultdict(Counter)
    for i in inst:
        by_pair[i.type_pair][i.label] += 1
    pos_only = [p for p, c in by_pair.items() if set(c) != {D.NO_REL} and D.NO_REL not in c]
    neg_only = [p for p, c in by_pair.items() if set(c) == {D.NO_REL}]
    mixed = [p for p, c in by_pair.items() if len(c) > 1]
    res["type_pair_partition"] = {"type_pairs": len(by_pair), "positive_only": len(pos_only),
                                  "noRelation_only": len(neg_only), "mixed": len(mixed),
                                  "noRelation_only_examples": sorted(
                                      [(f"{a}->{b}", sum(by_pair[(a, b)].values())) for a, b in neg_only],
                                      key=lambda x: -x[1])[:15]}
    # 3. reversed type pairs: is the label the inverse relation?
    rev = []
    for (a, b), c in by_pair.items():
        if a < b and (b, a) in by_pair:
            rev.append({"pair": f"{a}->{b}", "label": c.most_common(1)[0][0],
                        "reverse_label": by_pair[(b, a)].most_common(1)[0][0]})
    res["reverse_type_pairs"] = {"n": len(rev), "label_pairs": dict(Counter(
        f"{r['label']} / {r['reverse_label']}" for r in rev).most_common())}
    # 4. does the label depend on how far apart the entities are?
    dist = defaultdict(list)
    for i in inst:
        hs, ts = i.extra["head_span"], i.extra["tail_span"]
        gap = max(0, ts[0] - hs[1]) if hs[1] <= ts[0] else max(0, hs[0] - ts[1])
        dist["positive" if i.label != D.NO_REL else D.NO_REL].append(gap)
    bins = [(0, 2), (3, 5), (6, 10), (11, 20), (21, 40), (41, 10 ** 6)]
    by_bin = {}
    for lo, hi in bins:
        sel = [i for i in inst if lo <= _gap(i) <= hi]
        pos_pairs = [i for i in sel if any(l != D.NO_REL for l in by_pair[i.type_pair])]
        by_bin[f"{lo}-{hi if hi < 10**6 else 'max'}"] = {
            "instances": len(sel),
            "positive_rate": float(np.mean([i.label != D.NO_REL for i in sel])) if sel else None,
            "positive_rate_within_positive_type_pairs": float(np.mean([i.label != D.NO_REL for i in pos_pairs])) if pos_pairs else None}
    res["label_vs_token_distance"] = {"median_gap_positive": float(np.median(dist["positive"])),
                                      "median_gap_noRelation": float(np.median(dist[D.NO_REL])),
                                      "by_gap": by_bin}
    # 5. same entity pair, different sentence: always the same label?
    by_names = defaultdict(set)
    for i in inst:
        by_names[(i.head.lower(), i.tail.lower())].add(i.label)
    res["same_entity_strings_conflicting_labels"] = sum(1 for v in by_names.values() if len(v) > 1)
    res["entity_string_pairs"] = len(by_names)
    return res


def _gap(i):
    hs, ts = i.extra["head_span"], i.extra["tail_span"]
    return max(0, ts[0] - hs[1]) if hs[1] <= ts[0] else max(0, hs[0] - ts[1])


# ── Cross-dataset overlap ─────────────────────────────────────────────────────
def cross_dataset(sent_sets):
    names = list(sent_sets)
    toks = {n: [M.tokens(s) for s in sent_sets[n]] for n in names}
    norm = {n: {M.norm_text(s) for s in sent_sets[n]} for n in names}
    out = []
    for a in names:
        for b in names:
            if a == b or (a.startswith("CyberNER") and b.startswith("CyberNER")):
                continue
            qa = [t for t in toks[a] if len(t) >= MIN_TOKENS]
            if not qa:
                continue
            exact = sum(1 for t in qa if " ".join(t) in norm[b])
            j = M.max_jaccard(qa, [t for t in toks[b] if len(t) >= MIN_TOKENS])
            out.append({"query": a, "reference": b, "query_sentences_ge_8_tokens": len(qa),
                        "exact_in_reference": exact, "near_dup_jaccard_ge_0.8": int((j >= NEAR).sum()),
                        "share_near_or_exact": float(((j >= NEAR).sum()) / len(qa))})
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    result = {"datasets": {}, "cross_dataset": None}
    loaded = {}
    for name, loader in D.LOADERS.items():
        docs, meta = loader()
        loaded[name] = docs
        parts = split_parts(docs)
        allinst = [i for d in docs for i in d["instances"]]
        pos = [i for i in allinst if i.label != D.NO_REL]
        r = {"meta": {k: v for k, v in meta.items() if k != "files"},
             "n_docs": len(docs), "n_instances": len(allinst),
             "label_counts": dict(Counter(i.label for i in allinst).most_common()),
             "entity_types": sorted({t for d in docs for _, t in d["entities"]}),
             "ambiguity_all_labels": M.ambiguity(allinst),
             "ambiguity_positive_labels": M.ambiguity(pos)}
        if meta["has_negatives"]:
            binary = [D.Instance(i.head, i.head_type, i.tail, i.tail_type,
                                 "related" if i.label != D.NO_REL else D.NO_REL) for i in allinst]
            r["ambiguity_binary_related_vs_none"] = M.ambiguity(binary)
        r["published_split"] = baseline_block(parts["train"], parts["test"])
        r["published_split_overlap"] = overlap_block(parts["train"], parts["test"])
        r["published_split_type_pair_by_duplicate"] = dup_vs_clean_baseline(parts["train"], parts["test"])
        if name == "TIRE":
            g = split_parts(docs, "grouped_split")
            r["grouped_split"] = baseline_block(g["train"], g["test"])
            r["grouped_split_overlap"] = overlap_block(g["train"], g["test"])
            r["published_split_val_overlap"] = overlap_block(parts["train"], parts["val"])
            r["construction"] = tire_construction(docs)
        if name == "AZERG":
            # how often the task's own candidate list leaves a single relation label
            te = [i for d in parts["test"] for i in d["instances"] if i.label != D.NO_REL]
            single = 0
            sizes = []
            for i in te:
                c = i.extra.get("candidates")
                if c:
                    labs = [x for x in json.loads(c.replace("'", '"')) if x not in ("is not related to", "not sure")]
                    sizes.append(len(labs))
                    single += len(labs) == 1
            r["t4_candidate_labels_test"] = {"positives_with_candidates": len(sizes),
                                             "single_candidate": single,
                                             "median_candidates": float(np.median(sizes)) if sizes else None}
            src = Counter(d["extra"]["source_dataset"] for d in parts["train"])
            r["train_sources"] = dict(src)
        if name == "CTINexus":
            import glob
            demo = {os.path.basename(p) for p in glob.glob(os.path.join(D.CTINEXUS_DIR, "demo", "*.json"))}
            test = {os.path.basename(p) for p in glob.glob(os.path.join(D.CTINEXUS_DIR, "test", "*.json"))}
            r["demo_test_folder_overlap"] = {"demo": len(demo), "test": len(test), "in_both": len(demo & test)}
        result["datasets"][name] = r
        print(f"{name}: done", flush=True)

    # sentences per corpus for cross-dataset overlap
    sent_sets = {
        "TIRE": sorted({d["text"] for d in loaded["TIRE"]}),
        "AZERG-train": [s for d in loaded["AZERG"] if d["published_split"] == "train" for s in M.sentences(d["text"])],
        "AZERG-test": [s for d in loaded["AZERG"] if d["published_split"] == "test" for s in M.sentences(d["text"])],
        "CTINexus": [s for d in loaded["CTINexus"] for s in M.sentences(d["text"])],
    }
    for src, sents in D.load_cyberner_sentences().items():
        sent_sets[f"CyberNER-{src}"] = sents
    result["cross_dataset"] = cross_dataset(sent_sets)
    result["sentence_counts"] = {k: len(v) for k, v in sent_sets.items()}

    with open(os.path.join(OUT, "stage1.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, default=str)
    write_tables(result)
    print("wrote", os.path.join(OUT, "stage1.json"))


def _f(v, pct=False):
    if v is None:
        return "n/a"
    return f"{100 * v:.1f}%" if pct else (f"{v:.3f}" if isinstance(v, float) else str(v))


def write_tables(res):
    L = ["# Stage 1 tables (generated by `python -X utf8 research/stage1_audit.py`)", ""]
    L += ["## Baselines on the published split (train -> test)", "",
          "| Dataset | Train / test inst. | Majority acc | Type-pair acc [95% CI, doc bootstrap] | Type-pair pos.-only acc | Type-pair macro-F1 | Type-pair macro-F1 pos. labels | McNemar p (type pair vs majority) | Hard-subset size |",
          "|---|---|---|---|---|---|---|---|---|"]
    rows = [(n, "published_split") for n in res["datasets"]] + [("TIRE (variant-grouped split)", "grouped_split")]
    for n, key in rows:
        r = res["datasets"][n.split(" ")[0]][key]
        ci = r["type_pair_acc_ci95_doc_bootstrap"]
        L.append(f"| {n} | {r['n_train']:,} / {r['n_test']:,} | {_f(r['majority']['acc'])} | "
                 f"{_f(r['type_pair']['acc'])} [{ci[0]:.3f}, {ci[1]:.3f}] | {_f(r['type_pair']['acc_positive_only'])} | "
                 f"{_f(r['type_pair']['macro_f1'])} | {_f(r['type_pair']['macro_f1_positive_labels'])} | "
                 f"{r['mcnemar_type_pair_vs_majority']['p_value']:.2g} | {r['hard_subset_size']} |")
    L += ["", "## How much the ordered type pair decides the label (all data)", "",
          "| Dataset | Labels | Type pairs | Ambiguous pairs | Instances in ambiguous pairs | Type-pair ceiling acc | H(label) bits | H(label given type pair) bits |",
          "|---|---|---|---|---|---|---|---|"]
    for n, r in res["datasets"].items():
        for lab, key in (("all", "ambiguity_all_labels"), ("positive only", "ambiguity_positive_labels"),
                         ("related vs none", "ambiguity_binary_related_vs_none")):
            if key in r:
                a = r[key]
                L.append(f"| {n} ({lab}) | {len(r['label_counts']) if lab == 'all' else ''} | {a['n_type_pairs']} | "
                         f"{a['n_ambiguous_type_pairs']} | {_f(a['share_instances_in_ambiguous_pairs'], True)} | "
                         f"{_f(a['type_pair_ceiling_acc'])} | {_f(a['H_label_bits'])} | {_f(a['H_label_given_type_pair_bits'])} |")
    L += ["", "## Duplicates between published test and train documents", "",
          "| Dataset / split | Test docs | Exact | Near-dup (raw Jaccard >= 0.8) | Near-dup (entities masked) | Any | Test instances in duplicate docs |",
          "|---|---|---|---|---|---|---|"]
    ov = [(n, res["datasets"][n]["published_split_overlap"]) for n in res["datasets"]]
    ov.append(("TIRE val (published)", res["datasets"]["TIRE"]["published_split_val_overlap"]))
    ov.append(("TIRE test (variant-grouped)", res["datasets"]["TIRE"]["grouped_split_overlap"]))
    for n, o in ov:
        L.append(f"| {n} | {o['test_docs']} | {o['exact_text_in_train']} | {o['near_dup_raw_jaccard_ge_0.8']} | "
                 f"{o['near_dup_masked_jaccard_ge_0.8']} | {o['any_duplicate_docs']} ({_f(o['share_test_docs_with_duplicate'], True)}) | "
                 f"{_f(o['share_test_instances_in_duplicate_docs'], True)} |")
    L += ["", "## Cross-dataset sentence overlap (sentences of 8+ tokens)", "",
          "| Query | Reference | Query sentences | Exact | Near-dup (Jaccard >= 0.8) |", "|---|---|---|---|---|"]
    for c in res["cross_dataset"]:
        if c["exact_in_reference"] or c["near_dup_jaccard_ge_0.8"]:
            L.append(f"| {c['query']} | {c['reference']} | {c['query_sentences_ge_8_tokens']:,} | "
                     f"{c['exact_in_reference']:,} | {c['near_dup_jaccard_ge_0.8']:,} ({_f(c['share_near_or_exact'], True)}) |")
    L.append("\n(Pairs with zero overlap are omitted; all pairs are in stage1.json.)")
    with open(os.path.join(OUT, "stage1_tables.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
