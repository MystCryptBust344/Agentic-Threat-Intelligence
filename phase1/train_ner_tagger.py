"""
Train the fine-tuned CySecBERT NER tagger used by raw-text ingestion (--ner cysecbert).

Same recipe as the research study (research/stage3_ner.py): TIRE sentences on the
variant-grouped split, BIO over the TIRE entity types (labels are TIRE type codes, the
codes the relation classifier was trained on), lr 5e-5, batch 16, linear decay, 3 epochs;
the epoch with the best VALIDATION span F1 is saved. One seed (default 0); the study
reports 5 seeds (research/RESULTS.md, Table 3.x). Test is scored once on the saved model.

Writes models/ner_cysecbert/ (weights git-ignored) and models/ner_cysecbert/ner_metrics.json.

    python -X utf8 train_ner_tagger.py [--seed 0] [--epochs 3]
"""
import argparse
import hashlib
import json
import os
import random
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "research"))
import stage3_ner as S  # noqa: E402

OUT_DIR = os.path.join(_HERE, "models", "ner_cysecbert")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--out", default=OUT_DIR)
    a = ap.parse_args()
    torch = S._torch()
    from transformers import AutoModelForTokenClassification, AutoTokenizer
    parts = S.tire_sentences()
    labels = ["O"] + sorted({t for x in parts["train"] for t in x["tags"] if t != "O"})
    lab2id = {l: k for k, l in enumerate(labels)}
    id2lab = {k: l for l, k in lab2id.items()}
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    tok = AutoTokenizer.from_pretrained(S.MODEL_DIR)
    model = AutoModelForTokenClassification.from_pretrained(S.MODEL_DIR, num_labels=len(labels),
                                                            id2label=id2lab, label2id=lab2id)
    tr = parts["train"]
    n_steps = a.epochs * ((len(tr) + 15) // 16)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: max(0.0, 1 - s / n_steps))
    g = torch.Generator().manual_seed(a.seed)
    best_f1, best_ep, history = -1.0, None, []
    os.makedirs(a.out, exist_ok=True)
    for ep in range(1, a.epochs + 1):
        model.train()
        t0 = time.time()
        order = torch.randperm(len(tr), generator=g).tolist()
        for s in range(0, len(order), 16):
            b = [tr[j] for j in order[s:s + 16]]
            enc, _, lab = S.encode(tok, [x["tokens"] for x in b], [x["tags"] for x in b], lab2id)
            model(**enc, labels=lab).loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad()
        sv = S.span_prf([x["spans"] for x in parts["val"]], S.predict(tok, model, parts["val"], id2lab))
        history.append({"epoch": ep, "val_span_f1": sv["f1"], "seconds": round(time.time() - t0)})
        print(f"epoch {ep}: val span F1 {sv['f1']:.4f}", flush=True)
        if sv["f1"] > best_f1:
            best_f1, best_ep = sv["f1"], ep
            model.save_pretrained(a.out)
            tok.save_pretrained(a.out)
    best = AutoModelForTokenClassification.from_pretrained(a.out)
    st = S.span_prf([x["spans"] for x in parts["test"]], S.predict(tok, best, parts["test"], id2lab))
    with open(os.path.join(a.out, "model.safetensors"), "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()
    metrics = {"seed": a.seed, "best_epoch": best_ep, "val_span_f1": best_f1, "history": history,
               "test_span_typed": {k: v for k, v in st.items() if k != "per_type"},
               "labels": labels, "split": "TIRE variant-grouped (models/split_membership.json)",
               "base_model": "CySecBERT (research/data/models/CySecBERT)",
               "weights_sha256": sha}
    with open(os.path.join(a.out, "ner_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"saved epoch {best_ep} to {a.out}; test span F1 {st['f1']:.4f}")


if __name__ == "__main__":
    main()
