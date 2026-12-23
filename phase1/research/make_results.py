"""
research/make_results.py: builds research/RESULTS.md from the result JSON files.

Every table says which command produced its numbers. A stage whose results are missing is listed as
not run (with the blocker if one is recorded), never filled in.
Usage: python -X utf8 research/make_results.py
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import metrics as M  # noqa: E402

RES = os.path.join(HERE, "results")
PRED = os.path.join(RES, "preds")
SETUPS = ["TIRE/authors", "TIRE/grouped", "AZERG/published"]
VARIANTS = ["types+text", "text", "masked+types", "masked", "types"]
L = []
DISP = {"TIRE/authors": "TIRE / random split by the authors' notebook procedure (reconstructed; not confirmed as the published split)",
        "TIRE/grouped": "TIRE / variant-grouped split", "AZERG/published": "AZERG / published split"}


def load(name):
    p = os.path.join(RES, name)
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None


def f(x, d=3):
    return "-" if x is None else f"{x:.{d}f}"


def ms(agg, key):
    m, s = agg.get(f"{key}_mean"), agg.get(f"{key}_std")
    return "-" if m is None else f"{m:.3f} ± {s:.3f}" if s is not None else f"{m:.3f}"


def pv(p):
    if p is None:
        return "-"
    return "< 1e-300" if p == 0 else f"{p:.2g}"


def cmd(c):
    L.append(f"Command: `{c}`\n")


def table(head, rows):
    L.append("| " + " | ".join(head) + " |")
    L.append("|" + "---|" * len(head))
    for r in rows:
        L.append("| " + " | ".join(str(x) for x in r) + " |")
    L.append("")


def stage1():
    p = os.path.join(RES, "stage1_tables.md")
    L.append("## Stage 1. Is the finding general?\n")
    if not os.path.exists(p):
        L.append("Not run.\n")
        return
    cmd("python -X utf8 research/stage1_audit.py")
    body = open(p, encoding="utf-8").read().split("\n", 1)[1]
    k = 0
    for line in body.split(chr(10)):
        if line.startswith("## "):
            k += 1
            line = f"### Table 1.{k} {line[3:]}"
        L.append(line)
    L.append("Note: a McNemar p printed as 0 in Table 1.1 is below the float range (< 1e-300)." + chr(10))


def stage1_dnrti_je():
    r = load("stage1_dnrti_je.json")
    if not r:
        return
    L.append("### Table 1.5 DNRTI-JE (TIJERE repository) on the authors' actual notebook split" + chr(10))
    cmd("python -X utf8 research/stage1_dnrti_je.py")
    b, a, o = r["baselines_test"], r["ambiguity_all"], r["overlap_test"]
    table(["item", "value"], [
        ["samples / distinct texts", f"{r['n_samples']} / {r['unique_texts']}"],
        ["split sizes (notebook printed 4,934 / 822 / 823)", r["split_sizes"]],
        ["type pairs / mixed / noRelation-only", f"{a['n_type_pairs']} / {r['construction']['type_pair_partition']['mixed']} / {r['construction']['type_pair_partition']['noRelation_only']}"],
        ["H(label given type pair) bits", f(a["H_label_given_type_pair_bits"])],
        ["test majority acc", f(b["majority"]["acc"])],
        ["test type-pair acc / macro-F1", f"{f(b['type_pair']['acc'])} / {f(b['type_pair']['macro_f1'])}"],
        ["test docs with exact or near-duplicate in train", f"{o['any_duplicate_docs']} of {o['test_docs']} ({o['share_test_docs_with_duplicate']:.1%}); instances {o['share_test_instances_in_duplicate_docs']:.1%}"],
        ["test docs verbatim in train", o["exact_text_in_train"]],
    ] + [[f"TF-IDF {v} test acc / macro-F1 (McNemar vs lookup: right/wrong, p)",
          f"{f(x['test']['acc'])} / {f(x['test']['macro_f1'])} ({x['mcnemar_vs_type_pair']['a_right_b_wrong']}/{x['mcnemar_vs_type_pair']['a_wrong_b_right']}, p {pv(x['mcnemar_vs_type_pair']['p_value'])})"]
         for v, x in r["tfidf"].items()])


def stage2():
    t = load("stage2_tfidf.json")
    pr = load("stage2_probe.json")
    L.append("## Stage 2. Relation extraction\n")
    if t:
        L.append("### Table 2.1 TF-IDF + LR optimiser selection (validation only, types+text input)\n")
        cmd("python -X utf8 research/stage2_tfidf.py")
        rows = []
        for s, v in t["selection"].items():
            for c in v["candidates"]:
                rows.append([s, c["solver"], c["max_iter"], c["converged"], f(c["val"]["macro_f1"], 4),
                             f(c["val"]["acc"], 4), "chosen" if [c["solver"], c["max_iter"]] == list(v["chosen"]) else ""])
        table(["setup", "solver", "max_iter", "converged", "val macro-F1", "val acc", ""], rows)
    for s in SETUPS:
        L.append(f"### Table 2.2 {DISP[s]}: ablations, test set (5 seeds, mean ± sd)\n")
        cmd("python -X utf8 research/stage2_tfidf.py ; python -X utf8 research/stage2_encoder.py probe"
            + (" ; python -X utf8 research/stage2_encoder.py finetune --variants ..." if s.startswith("AZERG") else ""))
        rows = []
        b = (t or {}).get("baselines", {}).get(s)
        if b:
            for k in ("majority", "type_pair"):
                x = b["test"][k]
                h = b["test"][f"{k}_hard"]
                rows.append([k, "-", f(x["acc"]), f(x["acc_positive_only"]), f(x["macro_f1"]),
                             f(x["macro_f1_positive_labels"]), f"{f(h['acc'])} / {f(h['macro_f1'])} (n={h['n']})", "-"])
        families = [("TF-IDF", (t or {}).get("runs", {}).get(s, {}))]
        tt = load("stage2_tfidf_tuned.json")
        if tt and s in tt["runs"]:
            c_, w_ = tt["selection"][s]["chosen"]
            families.append((f"TF-IDF tuned (C={c_}, weight={w_})", tt["runs"][s]))
        if pr:
            families.append(("CySecBERT probe", pr["runs"].get(s, {})))
        ft = load(f"stage2_finetune_{s.replace('/', '_')}.json")
        if ft:
            families.append(("CySecBERT fine-tuned", ft["runs"]))
        for fam, runs in families:
            for v in VARIANTS:
                if v not in runs:
                    continue
                r = runs[v]
                a = r["aggregate"]
                if "hard_test" in r:
                    h = r["hard_test"]
                    hard = f"{f(h['acc'])} / {f(h['macro_f1'])} (seed 0)"
                else:
                    hs = [x["hard_test"] for x in r["seeds"] if "hard_test" in x]
                    hard = (f"{sum(x['acc'] for x in hs) / len(hs):.3f} / "
                            f"{sum(x['macro_f1'] for x in hs) / len(hs):.3f} (mean)") if hs else "-"
                mc = r.get("mcnemar_vs_type_pair_test") or (r["seeds"][0].get("mcnemar_vs_type_pair_test") if r["seeds"] else None)
                rows.append([f"{fam} {v}", ms(a, "val_macro_f1"), ms(a, "test_acc"), ms(a, "test_acc_positive_only"),
                             ms(a, "test_macro_f1"), ms(a, "test_macro_f1_positive_labels"), hard,
                             pv(mc["p_value"]) if mc else "-"])
        if rows:
            table(["model / input", "val macro-F1", "test acc", "acc (positive only)", "macro-F1",
                   "macro-F1 (positive labels)", "hard subset acc / macro-F1", "McNemar p vs type pair (seed 0)"], rows)
        else:
            L.append("Not run yet.\n")
    # pairwise input comparisons, McNemar on the seed-0 predictions
    L.append("### Table 2.3 Does the text add anything? McNemar tests between inputs (seed 0, test)\n")
    cmd("python -X utf8 research/make_results.py   (reads results/preds/*)")
    rows = []
    pairs = [("types+text", "types"), ("types+text", "text"), ("text", "masked"), ("masked+types", "types"),
             ("types+text", "masked+types")]
    for fam, prefix in (("TF-IDF", "tfidf"), ("TF-IDF tuned", "tfidftuned"), ("probe", "probe")):
        for s in SETUPS:
            for a, b in pairs:
                pa = os.path.join(PRED, f"{prefix}_{s.replace('/', '_')}_{a}.json")
                pb = os.path.join(PRED, f"{prefix}_{s.replace('/', '_')}_{b}.json")
                if not (os.path.exists(pa) and os.path.exists(pb)):
                    continue
                A, B = json.load(open(pa)), json.load(open(pb))
                if A["keys"] != B["keys"]:
                    continue
                m = M.mcnemar(A["gold"], A["pred"], B["pred"])
                acc_a = sum(x == y for x, y in zip(A["pred"], A["gold"])) / len(A["gold"])
                acc_b = sum(x == y for x, y in zip(B["pred"], B["gold"])) / len(B["gold"])
                rows.append([fam, s, f"{a} vs {b}", f(acc_a), f(acc_b), m["a_right_b_wrong"], m["a_wrong_b_right"], pv(m["p_value"])])
    table(["model", "setup", "comparison", "acc A", "acc B", "A right B wrong", "A wrong B right", "p"], rows) if rows else L.append("Not run yet.\n")
    # per class
    if t:
        L.append("### Table 2.4 Per-class test scores, TF-IDF types+text (seed 0), with train and test counts\n")
        cmd("python -X utf8 research/stage2_tfidf.py")
        for s in SETUPS:
            r = t.get("runs", {}).get(s, {}).get("types+text")
            if not r:
                continue
            L.append(f"**{s}**\n")
            table(["label", "train n", "test n", "precision", "recall", "F1"],
                  [[k, v["train_count"], v["support"], f(v["precision"]), f(v["recall"]), f(v["f1"])]
                   for k, v in sorted(r["per_class_test"].items(), key=lambda kv: -kv[1]["support"])])
    c = load("stage2_cross.json")
    L.append("### Table 2.5 Cross-dataset (direction-agnostic scoring, shared labels; see stage2_cross.py)\n")
    if c:
        cmd("python -X utf8 research/stage2_cross.py")
        rows = []
        for d, r in c["runs"].items():
            for k, m in r["models"].items():
                if "aggregate" in m:
                    a = m["aggregate"]
                    rows.append([d, k, ms(a, "test_acc"), ms(a, "test_acc_positive_only"), ms(a, "test_macro_f1"),
                                 ms(a, "test_macro_f1_positive_labels"), pv(m["mcnemar_vs_type_pair"]["p_value"])])
                else:
                    x = m["test"]
                    rows.append([d, k, f(x["acc"]), f(x["acc_positive_only"]), f(x["macro_f1"]),
                                 f(x["macro_f1_positive_labels"]), "-"])
        table(["direction", "model", "acc", "acc (positive only)", "macro-F1", "macro-F1 (positive labels)",
               "McNemar p vs type pair"], rows)
        for d, r in c["runs"].items():
            L.append(f"{d}: train {r['n_train']} pairs, test {r['n_test']}; test labels {r['test_label_counts']}; "
                     f"test pairs whose (mapped) type pair never occurs in training in either order: {r['unseen_test_type_pairs']}.\n")
    else:
        L.append("Not run yet.\n")


def azerg_hard():
    """Table 2.6: every model vs the type lookup on AZERG's hard subset (McNemar per run)."""
    import re_common as C
    import numpy as np
    L.append("### Table 2.6 AZERG hard subset: models vs the type-pair lookup (test pairs whose type pair has 2+ training labels)" + chr(10))
    cmd("python -X utf8 research/make_results.py   (reads results/preds/*; AZERG setup from re_common)")
    parts = C.setups(("AZERG/published",))["AZERG/published"]
    tr = [i for _, i in parts["train"]]
    te = [i for _, i in parts["test"]]
    keys = [i.key for i in te]
    y = [i.label for i in te]
    tp = M.type_pair_baseline(tr, te)
    hard = M.hard_subset(tr, te)
    yh, tph = [y[k] for k in hard], [tp[k] for k in hard]
    lk = M.scores(yh, tph)
    rows = [["type-pair lookup", "-", f(lk["acc"]), f(lk["macro_f1"]), "-", "-", "-"]]
    files = []
    for prefix, fam in (("tfidf", "TF-IDF"), ("tfidftuned", "TF-IDF tuned"), ("probe", "CySecBERT probe")):
        for v in VARIANTS:
            files.append((f"{fam} {v}", [os.path.join(PRED, f"{prefix}_AZERG_published_{v}.json")]))
    for v in VARIANTS:
        files.append((f"CySecBERT fine-tuned {v}", [os.path.join(PRED, f"ft_AZERG_published_{v}_s{s}.json") for s in range(5)]))
    for name, paths in files:
        paths = [p for p in paths if os.path.exists(p)]
        if not paths:
            continue
        accs, f1s, wins = [], [], []
        for p in paths:
            P = json.load(open(p))
            if P["keys"] != keys:
                continue
            ph = [P["pred"][k] for k in hard]
            sc = M.scores(yh, ph)
            m = M.mcnemar(yh, ph, tph)
            accs.append(sc["acc"]); f1s.append(sc["macro_f1"]); wins.append(m)
        if not accs:
            continue
        sd = lambda v: f" ± {np.std(v, ddof=1):.3f}" if len(v) > 1 else ""
        rows.append([name, len(accs), f"{np.mean(accs):.3f}{sd(accs)}", f"{np.mean(f1s):.3f}{sd(f1s)}",
                     "; ".join(f"{m['a_right_b_wrong']}/{m['a_wrong_b_right']}" for m in wins),
                     "; ".join(pv(m["p_value"]) for m in wins),
                     sum(1 for a, m in zip(accs, wins) if a > lk["acc"] and m["p_value"] < 0.05)])
    L.append(f"Hard subset: {len(hard)} of {len(te)} test pairs." + chr(10))
    table(["model", "runs", "acc", "macro-F1", "model right, lookup wrong / reverse (per run)", "McNemar p (per run)",
           "runs significantly above lookup (p < 0.05)"], rows)


def azerg_f1_views():
    """Table 2.7: AZERG test, other F1 views (weighted, macro over frequent labels) and per-label F1."""
    import numpy as np
    from collections import Counter
    from sklearn.metrics import f1_score
    import re_common as C
    parts = C.setups(("AZERG/published",))["AZERG/published"]
    tr = [i for _, i in parts["train"]]
    te = [i for _, i in parts["test"]]
    keys = [i.key for i in te]
    y = [i.label for i in te]
    sup = Counter(y)
    freq = sorted(l for l, n in sup.items() if n >= 10)
    L.append("### Table 2.7 AZERG test: weighted F1, macro-F1 over frequent labels, per-label F1" + chr(10))
    cmd("python -X utf8 research/make_results.py   (reads results/preds/*)")
    L.append(f"Test labels: {len(sup)}; with support >= 10: {len(freq)} ({', '.join(f'{l} {sup[l]}' for l in freq)}); "
             f"labels with support < 10 cover {sum(n for l, n in sup.items() if n < 10)} of {len(y)} pairs." + chr(10))
    models = [("type-pair lookup", [M.type_pair_baseline(tr, te)]), ("majority", [M.majority_baseline([i.label for i in tr], len(te))])]
    for prefix, fam in (("tfidf", "TF-IDF"), ("probe", "CySecBERT probe")):
        for v in ("types+text", "text", "types"):
            p = os.path.join(PRED, f"{prefix}_AZERG_published_{v}.json")
            if os.path.exists(p):
                P = json.load(open(p))
                if P["keys"] == keys:
                    models.append((f"{fam} {v}", [P["pred"]]))
    for v in ("types+text", "text"):
        ps = [json.load(open(p)) for p in (os.path.join(PRED, f"ft_AZERG_published_{v}_s{s}.json") for s in range(5)) if os.path.exists(p)]
        ps = [P["pred"] for P in ps if P["keys"] == keys]
        if ps:
            models.append((f"CySecBERT fine-tuned {v} ({len(ps)} seeds)", ps))
    rows = []
    for name, preds in models:
        vals = {k: [] for k in ("acc", "w", "m", "mf")}
        per = {l: [] for l in freq}
        for pr in preds:
            vals["acc"].append(np.mean([a == b for a, b in zip(pr, y)]))
            vals["w"].append(f1_score(y, pr, labels=sorted(sup), average="weighted", zero_division=0))
            vals["m"].append(f1_score(y, pr, labels=sorted(sup), average="macro", zero_division=0))
            fl = f1_score(y, pr, labels=freq, average=None, zero_division=0)
            vals["mf"].append(float(np.mean(fl)))
            for l, x in zip(freq, fl):
                per[l].append(x)
        g = lambda v: f"{np.mean(v):.3f}" + (f" ± {np.std(v, ddof=1):.3f}" if len(v) > 1 else "")
        rows.append([name, g(vals["acc"]), g(vals["w"]), g(vals["m"]), g(vals["mf"])] + [f"{np.mean(per[l]):.2f}" for l in freq])
    table(["model", "acc (= micro F1)", "weighted F1", "macro-F1 (all test labels)", f"macro-F1 (support >= 10)"] + freq, rows)


def azerg_hybrid():
    """Table 2.8: lookup on pairs whose type pair has one training label, model on the hard subset."""
    import numpy as np
    from sklearn.metrics import f1_score
    import re_common as C
    parts = C.setups(("AZERG/published",))["AZERG/published"]
    tr = [i for _, i in parts["train"]]
    te = [i for _, i in parts["test"]]
    keys, y = [i.key for i in te], [i.label for i in te]
    tp = M.type_pair_baseline(tr, te)
    hard = set(M.hard_subset(tr, te))
    L.append("### Table 2.8 AZERG hybrid: type lookup on unambiguous pairs, model on the hard subset (test)" + chr(10))
    cmd("python -X utf8 research/make_results.py   (reads results/preds/ft_*)")
    rows = [["type-pair lookup alone", 1, f(np.mean([a == b for a, b in zip(tp, y)])),
             f(f1_score(y, tp, average="macro", labels=sorted(set(y)), zero_division=0)), "-", "-"]]
    for v in ("types+text", "text"):
        acc, mf, mc = [], [], []
        for s in range(5):
            p = os.path.join(PRED, f"ft_AZERG_published_{v}_s{s}.json")
            if not os.path.exists(p):
                continue
            P = json.load(open(p))
            if P["keys"] != keys:
                continue
            hy = [P["pred"][k] if k in hard else tp[k] for k in range(len(y))]
            acc.append(np.mean([a == b for a, b in zip(hy, y)]))
            mf.append(f1_score(y, hy, average="macro", labels=sorted(set(y)), zero_division=0))
            mc.append(M.mcnemar(y, hy, tp))
        if acc:
            sd = lambda v_: f" ± {np.std(v_, ddof=1):.3f}" if len(v_) > 1 else ""
            rows.append([f"hybrid: lookup + fine-tuned {v}", len(acc), f"{np.mean(acc):.3f}{sd(acc)}", f"{np.mean(mf):.3f}{sd(mf)}",
                         "; ".join(f"{m['a_right_b_wrong']}/{m['a_wrong_b_right']}" for m in mc), "; ".join(pv(m["p_value"]) for m in mc)])
    table(["system", "runs", "acc", "macro-F1 (all test labels)", "hybrid right, lookup wrong / reverse", "McNemar p vs lookup"], rows)


def stage3():
    n = load("stage3_ner.json")
    L.append("## Stage 3. NER (TIRE variant-grouped split)\n")
    if not n or not n.get("seeds"):
        L.append("Not run yet.\n")
        return
    cmd("python -X utf8 research/stage3_ner.py")
    a = n.get("aggregate", {})
    rb = n["rule_based"]
    L.append(f"Data: {n['data']}; out-of-dataset sentences {n['ood']}. Seeds run: {[s['seed'] for s in n['seeds']]}.\n")
    L.append("### Table 3.1 Typed entity extraction, test\n")
    rows = [["rule-based tagger (phase1), string level, phase1 label space", f(rb["string_level_typed"]["precision"]),
             f(rb["string_level_typed"]["recall"]), f(rb["string_level_typed"]["f1"]), "-"]]
    for k, lab in (("test_string_level_typed_rule_space", "CySecBERT tagger, string level, same label space"),
                   ("test_span_typed", "CySecBERT tagger, strict span + type"),
                   ("test_span_untyped", "CySecBERT tagger, strict span, type ignored")):
        vals = {m: [s[k][m] for s in n["seeds"]] for m in ("precision", "recall", "f1")}
        import numpy as np
        rows.append([lab] + [f"{np.mean(v):.3f} ± {np.std(v, ddof=1):.3f}" if len(v) > 1 else f(v[0]) for v in vals.values()]
                    + [len(n["seeds"])])
    table(["system", "precision", "recall", "F1", "seeds"], rows)
    s0 = n["seeds"][0]["test_span_typed"].get("per_type")
    if s0:
        L.append("### Table 3.2 Per type, strict span + type (seed 0)\n")
        table(["type", "gold n (support)", "precision", "recall", "F1"],
              [[k, v.get("support", "-"), f(v["precision"]), f(v["recall"]), f(v["f1"])] for k, v in sorted(s0.items())])
    L.append("### Table 3.3 Out-of-dataset test (types shared with STIX-style labels; near-duplicates of TIRE removed)\n")
    rows = []
    for s in n["seeds"]:
        for src, v in s["ood"].items():
            rows.append([s["seed"], src] + [f(v.get(m)) for m in ("precision", "recall", "f1")] + [v.get("n_gold", "-")])
    table(["seed", "source", "precision", "recall", "F1", "gold n"], rows)


def stage4():
    L.append("## Stage 4. End to end and entity linking\n")
    e = load("stage4_e2e.json")
    if e and e.get("seeds"):
        L.append("### Table 4.1 Triples on the TIRE grouped test split: gold vs predicted entities\n")
        cmd("python -X utf8 research/stage4_e2e.py")
        a = e["aggregate"]
        rows = []
        for k, lab in (("gold_entities_strict", "gold entities, strict"), ("predicted_entities_strict", "predicted entities, strict"),
                       ("gold_entities_untyped", "gold entities, types ignored"), ("predicted_entities_untyped", "predicted entities, types ignored")):
            rows.append([lab] + [f"{a[f'{k}_{m}'][0]:.3f} ± {a[f'{k}_{m}'][1]:.3f}" if a[f"{k}_{m}"][1] is not None
                                 else f(a[f"{k}_{m}"][0]) for m in ("precision", "recall", "f1")])
        table(["entities", "precision", "recall", "F1"], rows)
    else:
        L.append("Table 4.1 (end to end): not run yet (needs Stage 3 predictions).\n")
    k = load("stage4_linking.json")
    if k:
        L.append("### Table 4.2 Entity linking vs AnnoCTR MITRE links\n")
        cmd("python -X utf8 research/stage4_linking.py")
        cfgs = k.get("configs") or {"exact": k["splits"]}
        if "fuzzy_threshold_chosen_on_dev" in k:
            L.append(f"Mention dictionary built from AnnoCTR train only (`build_link_dictionary.py`); fuzzy "
                     f"threshold {k['fuzzy_threshold_chosen_on_dev']} chosen on dev F1; test scored once.\n")
        rows = []
        for cname, splits in cfgs.items():
            for sp, v in splits.items():
                o = v["overall"]
                rows.append([cname, sp, o["mentions"], o["gold_attack"], o["linked"], f(o["precision"]), f(o["recall"]),
                             f(o["f1"]), f(o["precision_links_inside_annoctr_kb"]), f(o["precision_parent_level"]),
                             f(o["recall_parent_level"]), f(o["nil_accuracy"])])
        table(["linker", "split", "mentions", "gold ATT&CK", "linked", "precision", "recall", "F1",
               "precision (IDs in AnnoCTR KB)", "precision (parent)", "recall (parent)", "NIL accuracy"], rows)
        last = list(cfgs)[-1]
        L.append(f"By type (test, {last}):\n")
        table(["type", "mentions", "gold ATT&CK", "linked", "precision", "recall"],
              [[t, v["mentions"], v.get("gold_attack", 0), v.get("linked", 0), f(v["precision"]), f(v["recall"])]
               for t, v in cfgs[last]["test"]["by_type"].items()])


def stage5():
    c = load("stage5_confidence.json")
    L.append("## Stage 5. Confidence\n")
    if not c:
        L.append("Not run yet.\n")
        return
    cmd("python -X utf8 research/stage5_confidence.py")
    L.append("### Table 5.1 Calibration on test (fitted on validation), TF-IDF, 5 seeds\n")
    rows, rows2 = [], []
    for s, vs in c["runs"].items():
        for v, r in vs.items():
            a = r["aggregate"]
            g = lambda k: "-" if a.get(k) is None else f"{a[k][0]:.4f} ± {a[k][1]:.4f}"
            rows.append([s, v, g("test_acc"), g("temperature"), g("uncalibrated_ece"), g("temperature_scaled_ece"),
                         g("isotonic_ece"), g("uncalibrated_brier_top"), g("temperature_scaled_brier_top"),
                         g("isotonic_brier_top"), g("uncalibrated_brier_multiclass"), g("temperature_scaled_brier_multiclass")])
            s0 = r["seeds"][0]
            rows2.append([s, v, g("auroc_model_conf"), g("auroc_type_pair_freq"),
                          str([round(x, 3) for x in s0["auroc_diff_ci95_doc_bootstrap"]]) if s0.get("auroc_diff_ci95_doc_bootstrap") else "-",
                          g("aurc_model_conf"), g("aurc_type_pair_freq"),
                          f(s0["risk_coverage_model_conf"]["risk_at"]["0.5"], 4),
                          f(s0["risk_coverage_type_pair_freq"]["risk_at"]["0.5"], 4), s0["test_n_errors"]])
    table(["setup", "input", "test acc", "T", "ECE raw", "ECE temp", "ECE iso", "Brier(top) raw", "Brier(top) temp",
           "Brier(top) iso", "Brier(multi) raw", "Brier(multi) temp"], rows)
    L.append("### Table 5.2 Separating correct from wrong edges on test: model confidence vs type-pair frequency\n")
    table(["setup", "input", "AUROC model conf", "AUROC type-pair freq", "AUROC diff 95% CI (seed 0, doc bootstrap)",
           "AURC model", "AURC type pair", "risk @50% coverage, model (seed 0)", "risk @50%, type pair (seed 0)",
           "test errors (seed 0)"], rows2)
    L.append("### Table 5.3 Reliability tables (seed 0, types+text)\n")
    for s, vs in c["runs"].items():
        r = vs.get("types+text")
        if not r:
            continue
        rel = r["seeds"][0]["reliability_test"]
        L.append(f"**{s}**\n")
        table(["bin", "n", "raw conf / acc", "temp conf / acc", "iso conf / acc"],
              [[a["bin"], a["n"], f"{f(a['mean_conf'])} / {f(a['acc'])}", f"{f(b['mean_conf'])} / {f(b['acc'])} (n={b['n']})",
                f"{f(cc['mean_conf'])} / {f(cc['acc'])} (n={cc['n']})"]
               for a, b, cc in zip(rel["uncalibrated"], rel["temperature_scaled"], rel["isotonic"])])


def main():
    L.append("# Results\n")
    L.append("Generated by `python -X utf8 research/make_results.py` from `research/results/*.json`. "
             "Each table names the command that produced its numbers. Models were selected on validation "
             "data; each test set was scored once per final configuration. '±' is the standard deviation over "
             "5 seeds; a deterministic model gives sd 0. Hard subset = test instances whose type pair has two or "
             "more labels in train (noRelation counts).\n")
    stage1(); stage1_dnrti_je(); stage2(); azerg_hard(); azerg_f1_views(); azerg_hybrid(); stage3(); stage4(); stage5()
    with open(os.path.join(HERE, "RESULTS.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print("wrote", os.path.join(HERE, "RESULTS.md"))


if __name__ == "__main__":
    main()
