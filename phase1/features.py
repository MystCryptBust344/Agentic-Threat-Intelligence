"""
features.py — single source of truth for reading TIRE and building features
===========================================================================
Every module that reads TIRE relations or builds classifier input goes
through this file (training, out-of-fold scoring, ingestion, diagnostics,
calibration, tests), so train and inference features can never diverge
(issue 13) and relation direction is read the same way everywhere (issue 2).

TIRE relation tuples are stored as  [label, tail_index, head_index]
(confirmed by TIRE/JE_BERT_CRF.ipynb:
 `for relation_type, end_entity_idx, start_entity_idx in relations`
 and by the data, e.g. ['targets', 1, 0] = admin@338(0) targets organizations(1)).
The SUBJECT (head, E1) is entities[rel[2]], the OBJECT (tail, E2) is entities[rel[1]].
"""

import hashlib
import json
import os
from dataclasses import dataclass
from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import numpy as np
from scipy import sparse

_HERE = os.path.dirname(os.path.abspath(__file__))
TIRE_JSON = os.path.join(_HERE, "..", "TIRE", "dnrti_aug_stix2_je.json")
SEED = 42
NO_RELATION = "noRelation"


def load_tire(path: str = TIRE_JSON) -> list:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def text_key(text: str) -> str:
    """Stable short key for a sentence (used to save split/fold membership)."""
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


# ── Relation direction (issue 2) ───────────────────────────────────────────────
def tire_relation_endpoints(rel: Sequence, entities: Sequence) -> Optional[Tuple[list, list]]:
    """Return (head_entity, tail_entity) for a TIRE relation, or None if out of range.
    rel = [label, tail_index, head_index]."""
    tail_idx, head_idx = rel[1], rel[2]
    if head_idx >= len(entities) or tail_idx >= len(entities):
        return None
    return entities[head_idx], entities[tail_idx]


@dataclass(frozen=True)
class TireInstance:
    sample_idx: int
    rel_idx: int
    text: str
    label: str
    head: str
    head_type: str
    head_span: Tuple[int, int]     # token span [start, end)
    tail: str
    tail_type: str
    tail_span: Tuple[int, int]

    @property
    def key(self) -> str:
        return f"{self.sample_idx}:{self.rel_idx}"


def _ent_fields(e) -> Tuple[str, str, Tuple[int, int]]:
    name = e[2] if len(e) > 2 else ""
    etype = e[3] if len(e) > 3 else "UNK"
    return name, etype, (int(e[0]), int(e[1]))


def iter_tire_instances(raw: list, include_no_relation: bool = True) -> Iterator[TireInstance]:
    """Yield every in-range relation instance with correct head/tail direction."""
    for s_idx, sample in enumerate(raw):
        text = sample.get("text", "")
        ents = sample.get("entities", [])
        for r_idx, rel in enumerate(sample.get("relations", [])):
            ends = tire_relation_endpoints(rel, ents)
            if ends is None:
                continue
            if not include_no_relation and rel[0] == NO_RELATION:
                continue
            h_name, h_type, h_span = _ent_fields(ends[0])
            t_name, t_type, t_span = _ent_fields(ends[1])
            yield TireInstance(s_idx, r_idx, text, rel[0],
                               h_name, h_type, h_span, t_name, t_type, t_span)


# ── Feature string (issue 13: one shared function) ────────────────────────────
def _token_to_char_span(text: str, span: Tuple[int, int]) -> Optional[Tuple[int, int]]:
    toks = text.split(" ")
    s, e = span
    if not (0 <= s < e <= len(toks)):
        return None
    start = sum(len(t) + 1 for t in toks[:s])
    end = start + len(" ".join(toks[s:e]))
    return start, end


def _find_char_span(text: str, needle: str, avoid: Optional[Tuple[int, int]] = None
                    ) -> Optional[Tuple[int, int]]:
    if not needle:
        return None
    pos = text.find(needle)
    while pos != -1:
        span = (pos, pos + len(needle))
        if avoid is None or span[1] <= avoid[0] or span[0] >= avoid[1]:
            return span
        pos = text.find(needle, pos + 1)
    return None


def build_feature_str(text: str, e1: str, e1_type: str, e2: str, e2_type: str,
                      e1_span: Optional[Tuple[int, int]] = None,
                      e2_span: Optional[Tuple[int, int]] = None,
                      spans_are_tokens: bool = True) -> str:
    """
    "<E1 type> REL <E2 type> | sentence with [E1] e1 [/E1] ... [E2] e2 [/E2]"

    E1 is the SUBJECT (head), E2 the OBJECT (tail).
    With spans (TIRE gold, token offsets) the markers go on the exact mention;
    without spans (raw text) on the first occurrence of e1 and the first
    occurrence of e2 that does not overlap e1.
    """
    c1 = c2 = None
    if e1_span is not None:
        c1 = _token_to_char_span(text, e1_span) if spans_are_tokens else e1_span
    if e2_span is not None:
        c2 = _token_to_char_span(text, e2_span) if spans_are_tokens else e2_span
    if c1 is None:
        c1 = _find_char_span(text, e1)
    if c2 is None:
        c2 = _find_char_span(text, e2, avoid=c1)

    inserts = []
    if c1 is not None:
        inserts += [(c1[0], 1, "[E1] "), (c1[1], 0, " [/E1]")]
    if c2 is not None and c2 != c1:
        inserts += [(c2[0], 1, "[E2] "), (c2[1], 0, " [/E2]")]
    marked = text
    # right-to-left so earlier offsets stay valid; closing tags before opening at same pos
    for pos, _order, tag in sorted(inserts, key=lambda x: (x[0], x[1]), reverse=True):
        marked = marked[:pos] + tag + marked[pos:]
    return f"{e1_type} REL {e2_type} | {marked}"


def instance_feature(inst: TireInstance) -> str:
    return build_feature_str(inst.text, inst.head, inst.head_type, inst.tail, inst.tail_type,
                             inst.head_span, inst.tail_span, spans_are_tokens=True)


# ── Sentence-grouped split and folds ──────────────────────────────────────────
def unique_texts_in_order(instances: Iterable[TireInstance]) -> List[str]:
    seen, out = set(), []
    for inst in instances:
        if inst.text not in seen:
            seen.add(inst.text)
            out.append(inst.text)
    return out


# ── Augmented-variant grouping (near-duplicate leakage) ────────────────────────
# The TIRE file is the AUGMENTED DNRTI set: many sentences occur again with an
# entity swapped ("The APT41 will also use ..." / "The group will also use ...").
# Splitting by exact text put such variants in train and test. Variants are
# grouped and every group goes to one split and one out-of-fold fold.
# Rule (an edge between two distinct sentences if ANY holds):
#   * identical after masking entity spans with their type ("[APT] : [HASH] ."),
#   * token-set Jaccard >= 0.8 on the raw tokens,
#   * token-set Jaccard >= 0.8 on the masked tokens, both masked sentences >= 8 tokens.
# Groups are the connected components.
VARIANT_JACCARD = 0.8
VARIANT_MIN_MASKED_LEN = 8


def masked_tokens(sample: dict) -> List[str]:
    """Tokens of the sentence with every entity span replaced by [TYPE]."""
    toks = sample.get("text", "").split()
    out, i = [], 0
    for start, end, _name, etype in sorted(sample.get("entities", []), key=lambda e: e[0]):
        if start < i:          # overlapping span: keep the first
            continue
        out.extend(toks[i:start])
        out.append(f"[{etype}]")
        i = end
    out.extend(toks[i:])
    return out


def jaccard_pairs(token_lists: List[List[str]], threshold: float = VARIANT_JACCARD
                  ) -> List[Tuple[int, int, float]]:
    """All pairs (i < j) whose token SETS have Jaccard >= threshold."""
    vocab: Dict[str, int] = {}
    rows, cols = [], []
    for r, toks in enumerate(token_lists):
        for t in sorted(set(toks)):
            rows.append(r)
            cols.append(vocab.setdefault(t, len(vocab)))
    m = sparse.csr_matrix((np.ones(len(rows), dtype=np.float64), (rows, cols)),
                          shape=(len(token_lists), max(len(vocab), 1)))
    sizes = np.asarray(m.sum(axis=1)).ravel()
    inter = (m @ m.T).tocoo()
    out = []
    for i, j, v in zip(inter.row, inter.col, inter.data):
        if i < j:
            jac = v / (sizes[i] + sizes[j] - v)
            if jac >= threshold:
                out.append((int(i), int(j), float(jac)))
    return sorted(out)


def _components(n: int, pairs) -> List[int]:
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for i, j, *_ in pairs:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[max(ri, rj)] = min(ri, rj)
    return [find(i) for i in range(n)]


def variant_pairs(texts: List[str], masked: Dict[str, List[str]]) -> List[Tuple[int, int]]:
    """Index pairs of texts that are augmented variants of each other (rule above)."""
    by_mask: Dict[str, List[int]] = {}
    for i, t in enumerate(texts):
        by_mask.setdefault(" ".join(masked[t]), []).append(i)
    pairs = [(g[0], j) for g in by_mask.values() for j in g[1:]]
    pairs += [(i, j) for i, j, _ in jaccard_pairs([t.split() for t in texts])]
    pairs += [(i, j) for i, j, _ in jaccard_pairs([masked[t] for t in texts])
              if min(len(masked[texts[i]]), len(masked[texts[j]])) >= VARIANT_MIN_MASKED_LEN]
    return sorted(set(pairs))


def variant_groups(raw: list, texts: List[str]) -> Dict[str, int]:
    """text -> group id (id = index in `texts` of the group's first member)."""
    masked: Dict[str, List[str]] = {}
    for s in raw:
        t = s.get("text", "")
        if t not in masked:
            masked[t] = masked_tokens(s)
    comp = _components(len(texts), variant_pairs(texts, masked))
    return {t: comp[i] for i, t in enumerate(texts)}


def _ordered_groups(texts: List[str], groups: Optional[Dict[str, int]]) -> List[List[str]]:
    """Groups as lists of texts, ordered by first appearance (each text alone if None)."""
    if groups is None:
        return [[t] for t in texts]
    out: Dict[int, List[str]] = {}
    for t in texts:
        out.setdefault(groups[t], []).append(t)
    return list(out.values())


def split_texts(texts: List[str], seed: int = SEED, val_frac: float = 0.15,
                test_frac: float = 0.15, groups: Optional[Dict[str, int]] = None
                ) -> Dict[str, List[str]]:
    """Deterministic train/val/test split. With `groups`, whole variant groups are
    assigned to one split (no group in two splits); without, each sentence is its own group."""
    rng = np.random.default_rng(seed)
    gl = _ordered_groups(texts, groups)
    n = len(texts)
    n_val, n_test = int(n * val_frac), int(n * test_frac)
    n_train = n - n_val - n_test
    out = {"train": [], "val": [], "test": []}
    placed = 0
    for gi in rng.permutation(len(gl)):
        name = "train" if placed < n_train else ("val" if placed < n_train + n_val else "test")
        out[name].extend(gl[gi])
        placed += len(gl[gi])
    return out


def assign_folds(texts: List[str], k: int = 5, seed: int = SEED,
                 groups: Optional[Dict[str, int]] = None) -> Dict[str, int]:
    """Deterministic sentence -> fold id in [0, k). With `groups`, a whole variant
    group shares one fold (groups in shuffled order go to the currently smallest fold)."""
    rng = np.random.default_rng(seed)
    if groups is None:
        order = rng.permutation(len(texts))
        return {texts[i]: rank % k for rank, i in enumerate(order)}
    gl = _ordered_groups(texts, groups)
    sizes = [0] * k
    fold_of: Dict[str, int] = {}
    for gi in rng.permutation(len(gl)):
        f = int(np.argmin(sizes))
        for t in gl[gi]:
            fold_of[t] = f
        sizes[f] += len(gl[gi])
    return fold_of


def relation_scores(y_true: Sequence[str], y_pred: Sequence[str]) -> Dict[str, float]:
    """Accuracy on all instances and on positive relations only (gold != noRelation),
    macro-F1 over all labels and over positive labels only."""
    from sklearn.metrics import f1_score
    yt, yp = np.array(y_true), np.array(y_pred)
    pos = yt != NO_RELATION
    labels = sorted(set(yt))
    pos_labels = [l for l in labels if l != NO_RELATION]
    return {
        "acc": float((yt == yp).mean()),
        "acc_positive_only": float((yt[pos] == yp[pos]).mean()),
        "macro_f1": float(f1_score(yt, yp, labels=labels, average="macro", zero_division=0)),
        "macro_f1_positive_labels": float(f1_score(yt, yp, labels=pos_labels, average="macro",
                                                    zero_division=0)),
        "n": int(len(yt)), "n_positive": int(pos.sum()),
    }


# ── Baselines (issue 14) ──────────────────────────────────────────────────────
def type_pair(inst: TireInstance) -> Tuple[str, str]:
    return inst.head_type, inst.tail_type


# ── Gold-class probability (issue 1) ──────────────────────────────────────────
def gold_probability(proba_row, classes: Sequence[str], gold: str) -> Optional[float]:
    """
    Probability the model assigns to the GOLD relation, looked up through the
    model's own class list (pipeline.classes_), not the argmax class.
    Returns None when the gold label was never seen in training; callers must
    decide (and log) what that means. Policy used in Phase 1: c_nlp = 0.0,
    i.e. the triple is rejected, and the event is counted and logged.
    """
    classes = list(classes)
    if gold not in classes:
        return None
    return float(proba_row[classes.index(gold)])


# ── Saved split membership (issue 10: tests check the split actually used) ───
SPLIT_MEMBERSHIP_JSON = os.path.join(_HERE, "models", "split_membership.json")


def load_split_membership(path: str = SPLIT_MEMBERSHIP_JSON) -> Dict[str, set]:
    """{"train"|"val"|"test": set(text_sha1)} exactly as written by the training run."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return {k: set(v) for k, v in data["splits"].items()}


def instances_in_split(raw: list, split_keys: set, include_no_relation: bool = True
                       ) -> List[TireInstance]:
    return [i for i in iter_tire_instances(raw, include_no_relation)
            if text_key(i.text) in split_keys]


def type_pair_baseline(train: List[TireInstance], evaluate: List[TireInstance]):
    """Issue 14: predict the most frequent TRAIN relation for each (head type,
    tail type) pair; an unseen pair gets the overall train majority.
    Returns (accuracy, predictions)."""
    from collections import Counter
    by_pair: Dict[Tuple[str, str], Counter] = {}
    for i in train:
        by_pair.setdefault(type_pair(i), Counter())[i.label] += 1
    majority = Counter(i.label for i in train).most_common(1)[0][0]
    preds = [by_pair[type_pair(i)].most_common(1)[0][0] if type_pair(i) in by_pair else majority
             for i in evaluate]
    acc = float(np.mean([p == i.label for p, i in zip(preds, evaluate)])) if evaluate else float("nan")
    return acc, preds
