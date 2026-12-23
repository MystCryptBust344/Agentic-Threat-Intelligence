"""
research/metrics.py: scores, baselines, significance tests and overlap measures shared by
every research script (so all tables use the same definitions).
"""
import math
import re
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import sparse, stats

NO_REL = "noRelation"


# ── Scores ────────────────────────────────────────────────────────────────────
def scores(y_true: Sequence[str], y_pred: Sequence[str]) -> Dict:
    """acc, positive-only acc (gold != noRelation), macro-F1 over the gold labels present,
    macro-F1 over positive gold labels, and n. Same definitions as phase1/features.py."""
    from sklearn.metrics import f1_score
    yt, yp = np.asarray(y_true, dtype=object), np.asarray(y_pred, dtype=object)
    if len(yt) == 0:
        return {"acc": None, "acc_positive_only": None, "macro_f1": None,
                "macro_f1_positive_labels": None, "n": 0, "n_positive": 0}
    pos = yt != NO_REL
    labels = sorted(set(yt))
    pos_labels = [l for l in labels if l != NO_REL]
    return {
        "acc": float((yt == yp).mean()),
        "acc_positive_only": float((yt[pos] == yp[pos]).mean()) if pos.any() else None,
        "macro_f1": float(f1_score(yt, yp, labels=labels, average="macro", zero_division=0)),
        "macro_f1_positive_labels": (float(f1_score(yt, yp, labels=pos_labels, average="macro",
                                                    zero_division=0)) if pos_labels else None),
        "n": int(len(yt)), "n_positive": int(pos.sum()),
    }


def per_class(y_true, y_pred, train_labels=None) -> Dict[str, Dict]:
    from sklearn.metrics import precision_recall_fscore_support
    labels = sorted(set(y_true) | set(y_pred))
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    tc = Counter(train_labels or [])
    return {l: {"precision": float(pi), "recall": float(ri), "f1": float(fi), "support": int(si),
                "train_count": int(tc.get(l, 0))} for l, pi, ri, fi, si in zip(labels, p, r, f, s)}


# ── Baselines ─────────────────────────────────────────────────────────────────
def majority_baseline(train_labels: Sequence[str], n: int) -> List[str]:
    lab = Counter(train_labels).most_common(1)[0][0]
    return [lab] * n


def type_pair_table(train) -> Tuple[Dict, str]:
    by_pair = defaultdict(Counter)
    for i in train:
        by_pair[i.type_pair][i.label] += 1
    return by_pair, Counter(i.label for i in train).most_common(1)[0][0]


def type_pair_baseline(train, evaluate) -> List[str]:
    """Most frequent TRAIN label of the (head type, tail type) pair; unseen pair -> train
    majority. Ties: most_common order (first seen in train)."""
    by_pair, maj = type_pair_table(train)
    return [by_pair[i.type_pair].most_common(1)[0][0] if i.type_pair in by_pair else maj
            for i in evaluate]


def type_pair_frequency_score(train, evaluate, labels: Sequence[str]) -> List[float]:
    """P(label | type pair) estimated on train (add-one smoothing over the label set);
    the type-pair 'confidence' used in Stage 5."""
    by_pair, _ = type_pair_table(train)
    k = len(set(i.label for i in train))
    out = []
    for i, lab in zip(evaluate, labels):
        c = by_pair.get(i.type_pair, Counter())
        out.append((c.get(lab, 0) + 1) / (sum(c.values()) + k))
    return out


# ── Ambiguity of the type pair ────────────────────────────────────────────────
def ambiguity(instances) -> Dict:
    """How much of the label the ordered type pair already decides, over a set of instances."""
    by_pair = defaultdict(Counter)
    for i in instances:
        by_pair[i.type_pair][i.label] += 1
    n = sum(sum(c.values()) for c in by_pair.values())
    amb_pairs = {p: c for p, c in by_pair.items() if len(c) > 1}
    n_amb = sum(sum(c.values()) for c in amb_pairs.values())
    ceiling = sum(c.most_common(1)[0][1] for c in by_pair.values()) / n if n else None
    y = Counter(i.label for i in instances)
    h_y = -sum(v / n * math.log2(v / n) for v in y.values()) if n else None
    h_y_t = 0.0
    for c in by_pair.values():
        m = sum(c.values())
        h_y_t += m / n * -sum(v / m * math.log2(v / m) for v in c.values())
    return {"n_instances": n, "n_type_pairs": len(by_pair), "n_ambiguous_type_pairs": len(amb_pairs),
            "share_instances_in_ambiguous_pairs": n_amb / n if n else None,
            "type_pair_ceiling_acc": ceiling, "H_label_bits": h_y, "H_label_given_type_pair_bits": h_y_t,
            "share_of_label_entropy_left": (h_y_t / h_y) if h_y else None}


def hard_subset(train, evaluate) -> List[int]:
    """Indices of `evaluate` instances whose type pair has two or more labels in TRAIN
    (noRelation counts as a label)."""
    by_pair, _ = type_pair_table(train)
    return [k for k, i in enumerate(evaluate) if len(by_pair.get(i.type_pair, {})) >= 2]


# ── Significance ──────────────────────────────────────────────────────────────
def mcnemar(y_true, pred_a, pred_b) -> Dict:
    """Exact McNemar test (two-sided binomial on the discordant pairs)."""
    yt, a, b = map(lambda v: np.asarray(v, dtype=object), (y_true, pred_a, pred_b))
    ca, cb = a == yt, b == yt
    n01 = int((ca & ~cb).sum())   # A right, B wrong
    n10 = int((~ca & cb).sum())   # A wrong, B right
    n = n01 + n10
    p = float(stats.binomtest(n01, n, 0.5).pvalue) if n else 1.0
    return {"a_right_b_wrong": n01, "a_wrong_b_right": n10, "p_value": p}


def paired_t(values_a: Sequence[float], values_b: Sequence[float]) -> Dict:
    """Paired t-test over seeds (and Wilcoxon signed-rank when n >= 5)."""
    a, b = np.asarray(values_a, float), np.asarray(values_b, float)
    d = a - b
    out = {"mean_diff": float(d.mean()), "n": int(len(a))}
    if len(a) >= 2 and np.ptp(d) == 0:
        # every seed gives the same difference (deterministic models): no seed variance to test
        out["note"] = "identical difference on every seed; seed-level test undefined, use McNemar / bootstrap"
        return out
    if len(a) >= 2:
        out["t_p_value"] = float(stats.ttest_rel(a, b).pvalue)
    if len(a) >= 5:
        out["wilcoxon_p_value"] = float(stats.wilcoxon(a, b).pvalue)
    return out


def bootstrap_ci(y_true, y_pred, metric="acc", n_boot=1000, seed=0, groups=None) -> Tuple[float, float]:
    """95% bootstrap interval; resamples whole groups (documents) when given."""
    rng = np.random.default_rng(seed)
    yt, yp = np.asarray(y_true, dtype=object), np.asarray(y_pred, dtype=object)
    if groups is None:
        idx_sets = [np.array([k]) for k in range(len(yt))]
    else:
        g = defaultdict(list)
        for k, gid in enumerate(groups):
            g[gid].append(k)
        idx_sets = [np.array(v) for v in g.values()]
    vals = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(idx_sets), len(idx_sets))
        ix = np.concatenate([idx_sets[p] for p in pick])
        vals.append(scores(yt[ix], yp[ix])[metric])
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


# ── Text overlap ──────────────────────────────────────────────────────────────
_TOK = re.compile(r"\w+", re.U)


def tokens(text: str) -> List[str]:
    return _TOK.findall(text.lower())


def norm_text(text: str) -> str:
    return " ".join(tokens(text))


def mask_entities(text: str, entities: Sequence[Tuple[str, str]]) -> str:
    """Replace every occurrence of each entity name (longest first) with its type tag."""
    out = text
    for name, etype in sorted(set(entities), key=lambda e: -len(e[0])):
        if name and len(name) > 1:
            out = re.sub(re.escape(name), f" ENT{re.sub(r'[^A-Za-z]', '', etype).upper()} ", out)
    return out


def _binary(token_lists, vocab):
    rows, cols = [], []
    for r, toks in enumerate(token_lists):
        for t in set(toks):
            if t in vocab:
                rows.append(r)
                cols.append(vocab[t])
    return sparse.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)),
                             shape=(len(token_lists), len(vocab)))


def max_jaccard(query: List[List[str]], ref: List[List[str]], chunk: int = 500) -> np.ndarray:
    """For each query token list, the highest token-set Jaccard with any ref token list."""
    vocab = {}
    for toks in list(query) + list(ref):
        for t in toks:
            vocab.setdefault(t, len(vocab))
    if not vocab or not ref:
        return np.zeros(len(query))
    Q, R = _binary(query, vocab), _binary(ref, vocab)
    qs, rs = np.asarray(Q.sum(1)).ravel(), np.asarray(R.sum(1)).ravel()
    out = np.zeros(len(query))
    RT = R.T.tocsc()
    for s in range(0, len(query), chunk):
        inter = (Q[s:s + chunk] @ RT).toarray()
        union = qs[s:s + chunk, None] + rs[None, :] - inter
        with np.errstate(divide="ignore", invalid="ignore"):
            jac = np.where(union > 0, inter / union, 0.0)
        out[s:s + chunk] = jac.max(1)
    return out


_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")


def sentences(text: str) -> List[str]:
    return [s.strip() for s in _SENT.split(text.replace("\n", " ")) if s.strip()]


# ── Confidence (Stage 5) ──────────────────────────────────────────────────────
def reliability_table(conf, correct, n_bins: int = 10) -> List[Dict]:
    """Equal-width bins over top-label confidence: count, mean confidence, accuracy."""
    conf, correct = np.asarray(conf, float), np.asarray(correct, float)
    edges = np.linspace(0, 1, n_bins + 1)
    rows = []
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        m = (conf > lo) & (conf <= hi) if b else (conf >= lo) & (conf <= hi)
        rows.append({"bin": f"{lo:.1f}-{hi:.1f}", "n": int(m.sum()),
                     "mean_conf": float(conf[m].mean()) if m.any() else None,
                     "acc": float(correct[m].mean()) if m.any() else None})
    return rows


def ece(conf, correct, n_bins: int = 10) -> float:
    """Expected calibration error (top label, equal-width bins)."""
    n = len(conf)
    return float(sum(r["n"] / n * abs(r["acc"] - r["mean_conf"])
                     for r in reliability_table(conf, correct, n_bins) if r["n"]))


def brier_top(conf, correct) -> float:
    """Top-label Brier score: mean (confidence - correct)^2."""
    conf, correct = np.asarray(conf, float), np.asarray(correct, float)
    return float(np.mean((conf - correct) ** 2))


def brier_multiclass(proba, classes, y_true) -> float:
    """Multi-class Brier score: mean squared distance between the probability vector and one-hot gold."""
    proba = np.asarray(proba, float)
    onehot = np.zeros_like(proba)
    idx = {c: k for k, c in enumerate(classes)}
    for r, y in enumerate(y_true):
        if y in idx:
            onehot[r, idx[y]] = 1.0
    return float(np.mean(np.sum((proba - onehot) ** 2, axis=1)))


def auroc(score, correct) -> float:
    """Probability that a correct prediction scores higher than an incorrect one (ties count 1/2)."""
    from scipy.stats import rankdata
    s, c = np.asarray(score, float), np.asarray(correct, bool)
    n1, n0 = int(c.sum()), int((~c).sum())
    if not n1 or not n0:
        return None
    r = rankdata(s)
    return float((r[c].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def risk_coverage(score, correct, points=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)) -> Dict:
    """Keep the highest-scoring fraction of predictions: error rate at each coverage, and the
    area under the risk-coverage curve (AURC, lower is better). Ties broken by index (stable)."""
    s, c = np.asarray(score, float), np.asarray(correct, float)
    order = np.argsort(-s, kind="stable")
    err = 1 - c[order]
    cum = np.cumsum(err) / np.arange(1, len(err) + 1)
    n = len(err)
    return {"risk_at": {f"{p:.1f}": float(cum[max(1, int(round(p * n))) - 1]) for p in points},
            "aurc": float(cum.mean())}
