"""
research/stage3_ner.py: Stage 3, a fine-tuned NER model in place of the rule-based tagger.

Data: TIRE sentences on the variant-grouped split (models/split_membership.json). A sentence
that occurs in several samples is used once (its first annotation; 0 overlapping spans in TIRE).
Tokens are whitespace tokens (TIRE spans are whitespace-token spans); labels are BIO over the 19
TIRE entity types. No extra training data is used, so no cross-corpus deduplication of training
data is needed; the out-of-dataset test sentences are deduplicated against all TIRE sentences.

Model: CySecBERT token classifier (first word piece of each word carries the label).
Fixed in advance: lr 5e-5, batch 16, linear decay, max 3 epochs; the epoch with the best
validation span-F1 is scored on test once. 5 seeds.

Metrics: strict span P/R/F1 (exact token span AND type), micro and per type; untyped span F1;
and, to compare with the rule-based tagger (phase1 triplet_extractor), the string-level typed
F1 of phase1/evaluate_ner.py in the rule-based tagger's label space.
Out-of-dataset: CyberNER "Attacker" and "CyNER" parts (no TIRE overlap after dedup), on the
types both schemas share (other gold and predicted types removed, as stated in the table).

Usage: python -X utf8 research/stage3_ner.py [--seeds 0 1 2 3 4] [--epochs 3]
Writes research/results/stage3_ner.json and results/preds/ner_tire_test_s<seed>.json
"""
import argparse
import csv
import json
import os
import random
import sys
import time
from collections import Counter, defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PHASE1 = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, PHASE1)
import datasets as D  # noqa: E402
import metrics as M  # noqa: E402

MODEL_DIR = os.path.join(HERE, "data", "models", "CySecBERT")
OUT = os.path.join(HERE, "results")
MAX_LEN = 256
# TIRE type -> CyberNER STIX tag(s), for the out-of-dataset test (shared types only)
TIRE_TO_STIX = {"APT": {"Threat-Actor", "Intrusion-Set"}, "MAL": {"Malware"}, "TOOL": {"Tool"},
                "IDTY": {"Identity"}, "LOC": {"Location"}, "ACT": {"Attack-Pattern"},
                "VULID": {"Vulnerability"}, "VULNAME": {"Vulnerability"}}
OOD_SOURCES = ("Attacker", "CyNER")


def tire_sentences():
    docs, _ = D.load_tire()
    seen, parts = set(), defaultdict(list)
    for d in docs:
        if d["text"] in seen:
            continue
        seen.add(d["text"])
        toks = d["text"].split()
        tags = ["O"] * len(toks)
        spans = []
        for s, e, _n, t in d["extra"]["raw_entities"]:
            if 0 <= s < e <= len(toks):
                tags[s] = f"B-{t}"
                for k in range(s + 1, e):
                    tags[k] = f"I-{t}"
                spans.append((s, e, t))
        parts[d["extra"]["grouped_split"]].append({"text": d["text"], "tokens": toks, "tags": tags,
                                                   "spans": sorted(spans)})
    return parts


def spans_from_tags(tags):
    out, start, typ = [], None, None
    for k, t in enumerate(list(tags) + ["O"]):
        if t.startswith("B-") or t == "O" or (t.startswith("I-") and t[2:] != typ):
            if start is not None:
                out.append((start, k, typ))
            start, typ = (k, t[2:]) if t != "O" else (None, None)
            if t.startswith("I-"):          # I- without B-: start a new span
                start, typ = k, t[2:]
    return out


def span_prf(gold, pred, typed=True):
    """gold, pred: list (per sentence) of [(s, e, type)]. Micro P/R/F1 and per-type."""
    tp = fp = fn = 0
    per = defaultdict(Counter)
    for g, p in zip(gold, pred):
        gs = {(s, e, t if typed else "") for s, e, t in g}
        ps = {(s, e, t if typed else "") for s, e, t in p}
        tp += len(gs & ps); fp += len(ps - gs); fn += len(gs - ps)
        if typed:
            for x in gs & ps: per[x[2]]["tp"] += 1
            for x in ps - gs: per[x[2]]["fp"] += 1
            for x in gs - ps: per[x[2]]["fn"] += 1
    def f(tp, fp, fn):
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        return {"precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0,
                "tp": tp, "fp": fp, "fn": fn}
    out = f(tp, fp, fn)
    if typed:
        out["per_type"] = {t: {**f(c["tp"], c["fp"], c["fn"]), "support": c["tp"] + c["fn"]}
                           for t, c in sorted(per.items())}
    return out


def ood_sentences(tire_texts_tokens):
    """CyberNER Attacker / CyNER sentences, minus near-duplicates of any TIRE sentence."""
    rows = defaultdict(list)
    with open(D.CYBERNER_CSV, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["Source"] in OOD_SOURCES:
                rows[(r["Source"], r["Sentence_ID"])].append((r["Word"], r["STIX_Tag"]))
    sents = []
    for (src, _sid), wt in rows.items():
        toks = [w for w, _ in wt]
        sp = spans_from_tags([t for _, t in wt])
        sents.append({"source": src, "tokens": toks, "text": " ".join(toks), "spans": sp})
    j = M.max_jaccard([M.tokens(s["text"]) for s in sents], tire_texts_tokens)
    keep = [s for s, v in zip(sents, j) if not (v >= 0.8 and len(M.tokens(s["text"])) >= 8)]
    return keep, len(sents) - len(keep)


def _torch():
    import torch
    torch.set_num_threads(int(os.environ.get("N_THREADS", "12")))
    return torch


def encode(tok, batch_tokens, batch_tags=None, lab2id=None):
    torch = _torch()
    enc = tok(batch_tokens, is_split_into_words=True, truncation=True, max_length=MAX_LEN,
              padding=True, return_tensors="pt")
    word_ids = [enc.word_ids(b) for b in range(len(batch_tokens))]
    labels = None
    if batch_tags is not None:
        labels = torch.full(enc["input_ids"].shape, -100, dtype=torch.long)
        for b, wids in enumerate(word_ids):
            prev = None
            for k, w in enumerate(wids):
                if w is not None and w != prev:
                    labels[b, k] = lab2id[batch_tags[b][w]]
                prev = w
    return enc, word_ids, labels


def predict(tok, model, sents, id2lab, batch=32):
    torch = _torch()
    model.eval()
    out = []
    with torch.no_grad():
        for s in range(0, len(sents), batch):
            chunk = sents[s:s + batch]
            enc, wids, _ = encode(tok, [x["tokens"] for x in chunk])
            logits = model(**enc).logits.argmax(-1)
            for b, x in enumerate(chunk):
                tags = ["O"] * len(x["tokens"])
                prev = None
                for k, w in enumerate(wids[b]):
                    if w is not None and w != prev:
                        tags[w] = id2lab[int(logits[b, k])]
                    prev = w
                out.append(spans_from_tags(tags))
    return out


def string_level_typed(sents, pred_spans):
    """phase1/evaluate_ner.py matching (normalised string + label in the rule-based tagger's label
    space), so the fine-tuned model is compared with the rule-based tagger on equal terms."""
    from evaluate_ner import TIRE_TO_NER, norm
    tp = n_pred = n_gold = 0
    for x, ps in zip(sents, pred_spans):
        gold = {(norm(" ".join(x["tokens"][s:e])), TIRE_TO_NER.get(t, f"OTHER:{t}")) for s, e, t in x["spans"]}
        pred = {(norm(" ".join(x["tokens"][s:e])), TIRE_TO_NER.get(t, f"OTHER:{t}")) for s, e, t in ps}
        n_gold += len(gold); n_pred += len(pred); tp += len(gold & pred)
    p = tp / n_pred if n_pred else 0.0
    r = tp / n_gold if n_gold else 0.0
    return {"precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0}


def ood_score(sents, pred_spans):
    gold, pred = [], []
    for x, ps in zip(sents, pred_spans):
        g = [(s, e, t) for s, e, t in x["spans"] if any(t in v for v in TIRE_TO_STIX.values())]
        g = [(s, e, "Threat-Actor" if t == "Intrusion-Set" else t) for s, e, t in g]
        p = [(s, e, sorted(TIRE_TO_STIX[t] - {"Intrusion-Set"})[0]) for s, e, t in ps if t in TIRE_TO_STIX]
        gold.append(g); pred.append(p)
    return span_prf(gold, pred, typed=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--epochs", type=int, default=3)
    a = ap.parse_args()
    torch = _torch()
    from transformers import AutoModelForTokenClassification, AutoTokenizer
    parts = tire_sentences()
    labels = ["O"] + sorted({t for x in parts["train"] for t in x["tags"] if t != "O"})
    lab2id = {l: k for k, l in enumerate(labels)}
    id2lab = {k: l for l, k in lab2id.items()}
    all_tire_tokens = [M.tokens(x["text"]) for p in parts.values() for x in p]
    ood, n_ood_dropped = ood_sentences(all_tire_tokens)
    path = os.path.join(OUT, "stage3_ner.json")
    res = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else {}
    res.update({"data": {k: len(v) for k, v in parts.items() if k},
                "ood": {"sentences": len(ood), "dropped_as_tire_near_duplicates": n_ood_dropped,
                        "by_source": dict(Counter(x["source"] for x in ood))},
                "labels": labels, "hyper": {"lr": 5e-5, "batch": 16, "max_epochs": a.epochs}})
    res.setdefault("seeds", [])
    # rule-based tagger on the same TIRE test sentences (phase1 evaluate_ner matching)
    if "rule_based" not in res:
        from evaluate_ner import score
        from evaluate_ner import TIRE_TO_NER, norm
        gs = [(x["text"], {(norm(" ".join(x["tokens"][s:e])), TIRE_TO_NER.get(t, f"OTHER:{t}"))
                           for s, e, t in x["spans"]}) for x in parts["test"]]
        rb = score(gs)
        res["rule_based"] = {"string_level_typed": rb["typed"], "string_level_untyped": rb["untyped"],
                             "n_gold": rb["n_gold"], "n_pred": rb["n_pred"]}
    done = {r["seed"] for r in res["seeds"]}
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    for seed in a.seeds:
        if seed in done:
            continue
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        model = AutoModelForTokenClassification.from_pretrained(MODEL_DIR, num_labels=len(labels),
                                                                id2label=id2lab, label2id=lab2id)
        tr = parts["train"]
        n_steps = a.epochs * ((len(tr) + 15) // 16)
        opt = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=0.01)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: max(0.0, 1 - s / n_steps))
        g = torch.Generator().manual_seed(seed)
        best = None
        for ep in range(1, a.epochs + 1):
            model.train()
            t0 = time.time()
            order = torch.randperm(len(tr), generator=g).tolist()
            for s in range(0, len(order), 16):
                b = [tr[j] for j in order[s:s + 16]]
                enc, _, lab = encode(tok, [x["tokens"] for x in b], [x["tags"] for x in b], lab2id)
                loss = model(**enc, labels=lab).loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sched.step(); opt.zero_grad()
            pv = predict(tok, model, parts["val"], id2lab)
            sv = span_prf([x["spans"] for x in parts["val"]], pv)
            print(f"seed {seed} epoch {ep}: val span F1 {sv['f1']:.4f} ({time.time() - t0:.0f}s)", flush=True)
            if best is None or sv["f1"] > best[1]["f1"]:
                pt = predict(tok, model, parts["test"], id2lab)
                po = predict(tok, model, ood, id2lab)
                best = (ep, sv, pt, po)
        ep, sv, pt, po = best
        gold_t = [x["spans"] for x in parts["test"]]
        r = {"seed": seed, "best_epoch": ep, "val_span": {k: v for k, v in sv.items() if k != "per_type"},
             "test_span_typed": span_prf(gold_t, pt, True),
             "test_span_untyped": span_prf(gold_t, pt, False),
             "test_string_level_typed_rule_space": string_level_typed(parts["test"], pt),
             "ood": {src: ood_score([x for x in ood if x["source"] == src],
                                    [p for x, p in zip(ood, po) if x["source"] == src]) for src in OOD_SOURCES}}
        res["seeds"].append(r)
        os.makedirs(os.path.join(OUT, "preds"), exist_ok=True)
        with open(os.path.join(OUT, "preds", f"ner_tire_test_s{seed}.json"), "w") as f:
            json.dump([{"text": x["text"], "pred": [list(p) for p in ps]} for x, ps in zip(parts["test"], pt)], f)
        print(f"seed {seed}: test span F1 {r['test_span_typed']['f1']:.4f}", flush=True)
        _aggregate(res)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)


def _aggregate(res):
    def ms(vals):
        return {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else None,
                "n_seeds": len(vals)}
    S = res["seeds"]
    res["aggregate"] = {
        "test_span_typed_f1": ms([s["test_span_typed"]["f1"] for s in S]),
        "test_span_typed_precision": ms([s["test_span_typed"]["precision"] for s in S]),
        "test_span_typed_recall": ms([s["test_span_typed"]["recall"] for s in S]),
        "test_span_untyped_f1": ms([s["test_span_untyped"]["f1"] for s in S]),
        "test_string_level_typed_rule_space_f1": ms([s["test_string_level_typed_rule_space"]["f1"] for s in S]),
        **{f"ood_{src}_f1": ms([s["ood"][src]["f1"] for s in S]) for src in OOD_SOURCES},
    }


if __name__ == "__main__":
    main()
