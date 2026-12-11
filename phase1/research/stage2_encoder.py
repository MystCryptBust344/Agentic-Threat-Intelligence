"""
research/stage2_encoder.py: Stage 2, cybersecurity encoder with entity markers.

Encoder: CySecBERT (markusbayer/CySecBERT, revision c9e04e35, Apache-2.0, BERT-base, safetensors).
SecureBERT (ehsanaghaei/SecureBERT) ships only a pickled pytorch_model.bin, which this project does
not load; SecureBERT_Plus is CC-BY-NC. Input = research/re_inputs.render(...) (same text as the
TF-IDF model, with [E1] .. [/E1], [E2] .. [/E2] markers). Pair representation = hidden states
of [CLS] and of the first word piece of the [E1] and [E2] opening markers (entity-start pooling).

Mode `probe` (all setups x text variants): encoder frozen, embeddings computed once and
cached; multinomial logistic regression on [CLS; E1; E2] (lbfgs, C=1, balanced; converged).
Deterministic, so the 5 seeds give identical numbers (reported as such).
Mode `finetune` (AZERG): full fine-tuning, 5 seeds, epochs chosen on validation macro-F1.
No GPU is available here (CPU only); fine-tuning on TIRE (43,617 training pairs, about 2 h per
epoch on this CPU) is recorded as blocked in RESULTS.md.

Usage: python -X utf8 research/stage2_encoder.py probe
       python -X utf8 research/stage2_encoder.py finetune [--variants types+text text] [--epochs 4]
"""
import argparse
import hashlib
import json
import os
import random
import sys
import time
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import metrics as M  # noqa: E402
import re_common as C  # noqa: E402
import re_inputs as R  # noqa: E402

MODEL_DIR = os.path.join(HERE, "data", "models", "CySecBERT")
CACHE = os.path.join(HERE, "data", "cache")
OUT = os.path.join(HERE, "results")
MAX_LEN = 256
TEXT_VARIANTS = ["types+text", "text", "masked+types", "masked"]


def _torch():
    import torch
    torch.set_num_threads(int(os.environ.get("N_THREADS", "12")))
    return torch


def load_encoder():
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModel.from_pretrained(MODEL_DIR)
    return tok, model


def marker_positions(tok, enc_ids):
    """Index of the first word piece of '[E1]' and '[E2]' (the opening markers)."""
    pieces = tok.convert_ids_to_tokens(enc_ids)
    out = {}
    for k in range(len(pieces) - 3):
        if pieces[k] == "[" and pieces[k + 1] == "e" and pieces[k + 3] == "]":
            tag = pieces[k + 2]
            if tag in ("##1", "##2") and tag not in out:
                out[tag] = k
    return out.get("##1", 0), out.get("##2", 0)   # 0 = [CLS] if a marker was truncated away


def _fit_pieces(tok, ids):
    """Cut a too-long piece sequence so that both opening markers stay inside MAX_LEN
    (long IOC hashes explode into many word pieces)."""
    if len(ids) <= MAX_LEN:
        return ids
    cls, body, sep = ids[0], ids[1:-1], ids[-1]
    p1, p2 = marker_positions(tok, ids)
    p1, p2 = sorted(k - 1 for k in (p1, p2) if k > 0) + [None] * (2 - len([k for k in (p1, p2) if k > 0]))
    room = MAX_LEN - 2
    if p1 is None:
        return [cls] + body[:room] + [sep]
    if p2 is None or p2 - p1 + 8 <= room:
        end = p2 if p2 is not None else p1
        start = max(0, min(p1 - (room - (end - p1)) // 2, len(body) - room))
        return [cls] + body[start:start + room] + [sep]
    half = room // 2
    a = body[max(0, p1 - half // 2): max(0, p1 - half // 2) + half]
    b = body[max(0, p2 - half // 2): max(0, p2 - half // 2) + (room - len(a))]
    return [cls] + a + b + [sep]


def encode_batch(tok, texts):
    torch = _torch()
    seqs = [_fit_pieces(tok, tok(t, truncation=False)["input_ids"]) for t in texts]
    n = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), n), tok.pad_token_id, dtype=torch.long)
    att = torch.zeros((len(seqs), n), dtype=torch.long)
    for r, s in enumerate(seqs):
        ids[r, :len(s)] = torch.tensor(s)
        att[r, :len(s)] = 1
    enc = {"input_ids": ids, "attention_mask": att}
    pos = [marker_positions(tok, s) for s in seqs]
    return enc, pos


def pool(hidden, pos):
    torch = _torch()
    idx = torch.arange(hidden.shape[0])
    e1 = hidden[idx, torch.tensor([p[0] for p in pos])]
    e2 = hidden[idx, torch.tensor([p[1] for p in pos])]
    return torch.cat([hidden[:, 0], e1, e2], dim=-1)


# ── frozen probe ──────────────────────────────────────────────────────────────
def embed_all(texts, tok, model, batch=32):
    """Embeddings for unique texts (sorted by length for speed); returns {text: vector}."""
    torch = _torch()
    uniq = sorted(set(texts), key=len)
    out = {}
    model.eval()
    t0 = time.time()
    with torch.no_grad():
        for s in range(0, len(uniq), batch):
            chunk = uniq[s:s + batch]
            enc, pos = encode_batch(tok, chunk)
            h = model(**enc).last_hidden_state
            v = pool(h, pos).numpy().astype(np.float32)
            for t, row in zip(chunk, v):
                out[t] = row
            if (s // batch) % 50 == 0:
                print(f"    embedded {s + len(chunk):,}/{len(uniq):,} ({time.time() - t0:.0f}s)", flush=True)
    return out


def cached_embeddings(name, variant, texts, tok, model):
    os.makedirs(CACHE, exist_ok=True)
    key = hashlib.sha1(("\n".join(sorted(set(texts)))).encode()).hexdigest()[:12]
    path = os.path.join(CACHE, f"emb_{name.replace('/', '_')}_{variant}_{key}.npz")
    if os.path.exists(path):
        z = np.load(path, allow_pickle=False)
        return dict(zip(z["texts"].tolist(), z["vecs"]))
    emb = embed_all(texts, tok, model)
    ts = list(emb)
    np.savez(path, texts=np.array(ts), vecs=np.stack([emb[t] for t in ts]))
    return emb


def run_probe():
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    tok, model = load_encoder()
    S = C.setups()
    res = {"encoder": "markusbayer/CySecBERT@c9e04e35", "mode": "frozen probe", "runs": {}}
    path = os.path.join(OUT, "stage2_probe.json")
    if os.path.exists(path):
        res = json.load(open(path, encoding="utf-8"))
    for name, parts in S.items():
        res["runs"].setdefault(name, {})
        y = {k: [i.label for _, i in v] for k, v in parts.items()}
        inst = {k: [i for _, i in v] for k, v in parts.items()}
        for variant in TEXT_VARIANTS:
            if variant in res["runs"][name]:
                continue
            X = {k: [R.render(d, i, variant) for d, i in v] for k, v in parts.items()}
            # TIRE setups share texts: cache by dataset, not by split
            emb = cached_embeddings(name.split("/")[0], variant,
                                    X["train"] + X["val"] + X["test"], tok, model)
            F = {k: np.stack([emb[t] for t in v]) for k, v in X.items()}
            sc = StandardScaler().fit(F["train"])
            per_seed = []
            for seed in C.SEEDS:
                clf = LogisticRegression(C=1.0, max_iter=3000, class_weight="balanced", random_state=seed)
                with warnings.catch_warnings(record=True) as w:
                    warnings.simplefilter("always", ConvergenceWarning)
                    clf.fit(sc.transform(F["train"]), y["train"])
                conv = not any(issubclass(x.category, ConvergenceWarning) for x in w)
                pv = clf.predict(sc.transform(F["val"])).tolist()
                pt = clf.predict(sc.transform(F["test"])).tolist()
                per_seed.append({"seed": seed, "converged": conv,
                                 "val": M.scores(y["val"], pv), "test": M.scores(y["test"], pt)})
                if seed == C.SEEDS[0]:
                    proba = clf.predict_proba(sc.transform(F["test"]))
                    classes = list(clf.classes_)
                    os.makedirs(os.path.join(OUT, "preds"), exist_ok=True)
                    with open(os.path.join(OUT, "preds", f"probe_{name.replace('/', '_')}_{variant}.json"), "w") as f:
                        json.dump({"pred": pt, "gold": y["test"], "classes": classes,
                                   "p_pred": [float(proba[r, classes.index(p)]) for r, p in enumerate(pt)],
                                   "keys": [i.key for i in inst["test"]]}, f)
                    hard = M.hard_subset(inst["train"], inst["test"])
                    tp = M.type_pair_baseline(inst["train"], inst["test"])
                    extra = {"per_class_test": M.per_class(y["test"], pt, y["train"]),
                             "hard_test": M.scores([y["test"][j] for j in hard], [pt[j] for j in hard]),
                             "mcnemar_vs_type_pair_test": M.mcnemar(y["test"], pt, tp),
                             "test_acc_ci95_doc_bootstrap": M.bootstrap_ci(
                                 y["test"], pt, "acc", groups=[d["doc_id"] for d, _ in parts["test"]])}
            agg = _aggregate(per_seed)
            res["runs"][name][variant] = {"seeds": per_seed, "aggregate": agg, **extra}
            print(name, variant, round(agg["test_acc_mean"], 4), round(agg["test_macro_f1_mean"], 4), flush=True)
            with open(path, "w", encoding="utf-8") as f:
                json.dump(res, f, indent=2)


def _aggregate(per_seed):
    agg = {}
    for split in ("val", "test"):
        for m in ("acc", "acc_positive_only", "macro_f1", "macro_f1_positive_labels"):
            v = [r[split][m] for r in per_seed if r[split][m] is not None]
            agg[f"{split}_{m}_mean"] = float(np.mean(v)) if v else None
            agg[f"{split}_{m}_std"] = float(np.std(v, ddof=1)) if len(v) > 1 else None
    return agg


# ── fine-tuning (AZERG) ───────────────────────────────────────────────────────
def run_finetune(variants, epochs, setup="AZERG/published", lr=2e-5, batch=16):
    """Full fine-tuning. The checkpoint (epoch) with the best validation macro-F1 is the one
    scored on test, once. Hyperparameters fixed in advance (lr 2e-5, batch 16, linear head)."""
    torch = _torch()
    S = C.setups((setup,))
    parts = S[setup]
    labels = sorted({i.label for _, i in parts["train"]})
    lab2id = {l: k for k, l in enumerate(labels)}
    y = {k: [i.label for _, i in v] for k, v in parts.items()}
    inst = {k: [i for _, i in v] for k, v in parts.items()}
    path = os.path.join(OUT, f"stage2_finetune_{setup.replace('/', '_')}.json")
    res = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else {
        "encoder": "markusbayer/CySecBERT@c9e04e35", "setup": setup, "lr": lr, "batch": batch,
        "max_epochs": epochs, "runs": {}}
    for variant in variants:
        X = {k: [R.render(d, i, variant) for d, i in v] for k, v in parts.items()}
        per_seed = res["runs"].get(variant, {}).get("seeds", [])
        done = {r["seed"] for r in per_seed}
        for seed in C.SEEDS:
            if seed in done:
                continue
            random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
            tok, enc_model = load_encoder()
            head = torch.nn.Linear(3 * enc_model.config.hidden_size, len(labels))
            params = list(enc_model.parameters()) + list(head.parameters())
            opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
            n_steps = epochs * ((len(X["train"]) + batch - 1) // batch)
            sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: max(0.0, 1 - s / n_steps))
            # class weights = balanced, as in the linear models
            cnt = np.bincount([lab2id[l] for l in y["train"]], minlength=len(labels))
            w = torch.tensor(len(y["train"]) / (len(labels) * np.maximum(cnt, 1)), dtype=torch.float32)
            loss_fn = torch.nn.CrossEntropyLoss(weight=w)
            best = None
            g = torch.Generator().manual_seed(seed)
            for ep in range(1, epochs + 1):
                enc_model.train(); head.train()
                order = torch.randperm(len(X["train"]), generator=g).tolist()
                t0 = time.time()
                for s in range(0, len(order), batch):
                    idx = order[s:s + batch]
                    enc, pos = encode_batch(tok, [X["train"][j] for j in idx])
                    logits = head(pool(enc_model(**enc).last_hidden_state, pos))
                    loss = loss_fn(logits, torch.tensor([lab2id[y["train"][j]] for j in idx]))
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(params, 1.0)
                    opt.step(); sched.step(); opt.zero_grad()
                pv, _ = _predict(tok, enc_model, head, X["val"], labels)
                sv = M.scores(y["val"], pv)
                print(f"  {variant} seed {seed} epoch {ep}: val macro-F1 {sv['macro_f1']:.4f} "
                      f"acc {sv['acc']:.4f} ({time.time() - t0:.0f}s)", flush=True)
                if best is None or sv["macro_f1"] > best[1]["macro_f1"]:
                    pt, pp = _predict(tok, enc_model, head, X["test"], labels)
                    best = (ep, sv, pt, pp)
            ep, sv, pt, pp = best
            hard = M.hard_subset(inst["train"], inst["test"])
            tp = M.type_pair_baseline(inst["train"], inst["test"])
            per_seed.append({"seed": seed, "best_epoch": ep, "val": sv, "test": M.scores(y["test"], pt),
                             "hard_test": M.scores([y["test"][j] for j in hard], [pt[j] for j in hard]),
                             "mcnemar_vs_type_pair_test": M.mcnemar(y["test"], pt, tp),
                             "per_class_test": M.per_class(y["test"], pt, y["train"])})
            os.makedirs(os.path.join(OUT, "preds"), exist_ok=True)
            with open(os.path.join(OUT, "preds", f"ft_{setup.replace('/', '_')}_{variant}_s{seed}.json"), "w") as f:
                json.dump({"pred": pt, "gold": y["test"], "p_pred": pp, "keys": [i.key for i in inst["test"]]}, f)
            res["runs"][variant] = {"seeds": per_seed, "aggregate": _aggregate(per_seed)}
            with open(path, "w", encoding="utf-8") as f:
                json.dump(res, f, indent=2)


def _predict(tok, enc_model, head, texts, labels, batch=32):
    torch = _torch()
    enc_model.eval(); head.eval()
    preds, probs = [], []
    with torch.no_grad():
        for s in range(0, len(texts), batch):
            enc, pos = encode_batch(tok, texts[s:s + batch])
            p = torch.softmax(head(pool(enc_model(**enc).last_hidden_state, pos)), -1)
            k = p.argmax(-1)
            preds += [labels[j] for j in k.tolist()]
            probs += p.max(-1).values.tolist()
    return preds, probs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["probe", "finetune"])
    ap.add_argument("--variants", nargs="+", default=["types+text", "text"])
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--setup", default="AZERG/published")
    a = ap.parse_args()
    warnings.filterwarnings("ignore", category=FutureWarning)
    if a.mode == "probe":
        run_probe()
    else:
        run_finetune(a.variants, a.epochs, a.setup)
