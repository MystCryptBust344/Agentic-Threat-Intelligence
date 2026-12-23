"""Near-duplicate leakage: augmented variants of a sentence stay in one split and one fold."""
import json
from collections import defaultdict

import pytest

from conftest import TIRE_JSON, PHASE1_DIR
from features import (assign_folds, iter_tire_instances, load_split_membership, load_tire,
                      masked_tokens, relation_scores, split_texts, text_key,
                      unique_texts_in_order, variant_groups, variant_pairs)

needs_data = pytest.mark.skipif(not TIRE_JSON.exists(), reason="TIRE missing")
SPLIT_JSON = PHASE1_DIR / "models" / "split_membership.json"
OOF_JSON = PHASE1_DIR / "models" / "tire_oof_scores.json"


def _s(text, ents):
    return {"text": text, "entities": ents, "relations": []}


def test_entity_swap_variants_are_paired():
    a = _s("The APT41 will also use a compromised account to create scheduled tasks on systems .",
           [[1, 2, "APT41", "APT"]])
    b = _s("The group will also use a compromised account to create scheduled tasks on systems .", [])
    c = _s("Lazarus deployed WannaCry against hospitals in several countries last year .",
           [[0, 1, "Lazarus", "APT"], [2, 3, "WannaCry", "MAL"]])
    texts = [x["text"] for x in (a, b, c)]
    masked = {x["text"]: masked_tokens(x) for x in (a, b, c)}
    assert variant_pairs(texts, masked) == [(0, 1)]
    g = variant_groups([a, b, c], texts)
    assert g[texts[0]] == g[texts[1]] != g[texts[2]]


def test_grouped_split_and_folds_keep_groups_whole():
    texts = [f"t{i}" for i in range(40)]
    groups = {t: i // 4 for i, t in enumerate(texts)}        # 10 groups of 4
    sp = split_texts(texts, groups=groups)
    which = {t: n for n, ts in sp.items() for t in ts}
    folds = assign_folds(texts, k=5, groups=groups)
    for g in range(10):
        members = texts[g * 4:(g + 1) * 4]
        assert len({which[t] for t in members}) == 1
        assert len({folds[t] for t in members}) == 1
    assert sorted(t for ts in sp.values() for t in ts) == sorted(texts)


def _rule_pairs(raw):
    texts = unique_texts_in_order(iter_tire_instances(raw))
    masked = {}
    for s in raw:
        masked.setdefault(s["text"], masked_tokens(s))
    return texts, variant_pairs(texts, masked)


@needs_data
def test_no_variant_pair_crosses_the_trained_split():
    raw = load_tire(str(TIRE_JSON))
    texts, pairs = _rule_pairs(raw)
    sm = load_split_membership(str(SPLIT_JSON))
    which = {k: n for n, ks in sm.items() for k in ks}
    crossing = [(i, j) for i, j in pairs if which[text_key(texts[i])] != which[text_key(texts[j])]]
    assert pairs and crossing == []


@needs_data
def test_ungrouped_split_would_leak():
    """Negative control: the old exact-text split puts variants in different splits."""
    raw = load_tire(str(TIRE_JSON))
    texts, pairs = _rule_pairs(raw)
    sp = split_texts(texts)                                  # no groups (old behaviour)
    which = {t: n for n, ts in sp.items() for t in ts}
    assert sum(which[texts[i]] != which[texts[j]] for i, j in pairs) > 100


@needs_data
def test_no_variant_pair_crosses_oof_folds():
    raw = load_tire(str(TIRE_JSON))
    texts, pairs = _rule_pairs(raw)
    folds = json.loads(OOF_JSON.read_text(encoding="utf-8"))["folds"]
    assert all(folds[text_key(texts[i])] == folds[text_key(texts[j])] for i, j in pairs)


def test_relation_scores_positive_only_and_macro_f1():
    y = ["noRelation", "noRelation", "uses", "targets"]
    p = ["noRelation", "uses", "uses", "uses"]
    r = relation_scores(y, p)
    assert r["acc"] == 0.5 and r["acc_positive_only"] == 0.5
    # per-class F1: noRelation 2/3, uses 0.5, targets 0
    assert r["macro_f1"] == pytest.approx((2 / 3 + 0.5 + 0) / 3)
    assert r["macro_f1_positive_labels"] == pytest.approx(0.25)
