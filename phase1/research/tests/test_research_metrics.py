"""Tests for the research splits and metrics (python -X utf8 -m pytest research/tests)."""
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import datasets as D  # noqa: E402
import metrics as M  # noqa: E402


def I(h, t, lab):
    return D.Instance("h", h, "t", t, lab)


def test_scores_positive_only_and_macro():
    s = M.scores(["a", "noRelation", "b", "b"], ["a", "a", "b", "noRelation"])
    assert s["acc"] == 0.5
    assert s["acc_positive_only"] == pytest.approx(2 / 3)
    assert s["n_positive"] == 3
    # macro-F1 over gold labels {a, b, noRelation}: a: P .5 R 1 -> .667; b: P 1 R .5 -> .667; none: 0
    assert s["macro_f1"] == pytest.approx((2 / 3 + 2 / 3 + 0) / 3)
    assert s["macro_f1_positive_labels"] == pytest.approx(2 / 3)


def test_type_pair_baseline_and_unseen_pair_falls_back_to_majority():
    train = [I("A", "B", "x"), I("A", "B", "x"), I("A", "B", "y"), I("C", "D", "z"), I("C", "D", "z")]
    test = [I("A", "B", "y"), I("C", "D", "z"), I("E", "F", "q")]
    assert M.type_pair_baseline(train, test) == ["x", "z", "x"]   # E->F unseen -> majority x (first of ties)


def test_ambiguity_counts():
    a = M.ambiguity([I("A", "B", "x"), I("A", "B", "y"), I("C", "D", "z")])
    assert a["n_type_pairs"] == 2 and a["n_ambiguous_type_pairs"] == 1
    assert a["share_instances_in_ambiguous_pairs"] == pytest.approx(2 / 3)
    assert a["type_pair_ceiling_acc"] == pytest.approx(2 / 3)
    det = M.ambiguity([I("A", "B", "x"), I("C", "D", "z")])
    assert det["H_label_given_type_pair_bits"] == 0.0


def test_hard_subset_uses_train_labels_only():
    train = [I("A", "B", "x"), I("A", "B", "noRelation"), I("C", "D", "z")]
    test = [I("A", "B", "x"), I("C", "D", "q")]
    assert M.hard_subset(train, test) == [0]


def test_mcnemar_exact():
    y = ["a"] * 10
    a = ["a"] * 10
    b = ["a"] * 4 + ["b"] * 6
    r = M.mcnemar(y, a, b)
    assert (r["a_right_b_wrong"], r["a_wrong_b_right"]) == (6, 0)
    assert r["p_value"] == pytest.approx(2 * 0.5 ** 6)
    assert M.mcnemar(y, a, a)["p_value"] == 1.0          # negative control: identical systems


def test_max_jaccard():
    q = [["a", "b", "c", "d"], ["x", "y"]]
    r = [["a", "b", "c", "e"], ["z"]]
    j = M.max_jaccard(q, r)
    assert j[0] == pytest.approx(3 / 5) and j[1] == 0.0


def test_mask_entities_longest_first():
    s = M.mask_entities("APT28 used APT28-tool", [("APT28", "APT"), ("APT28-tool", "TOOL")])
    assert "ENTTOOL" in s and s.count("ENTAPT") == 1


def test_tire_published_split_is_deterministic_and_disjoint():
    a = D.tire_published_split(1000)
    b = D.tire_published_split(1000)
    assert a == b
    assert sorted(set(a)) == ["test", "train", "val"]
    assert a.count("train") == 750 and a.count("val") + a.count("test") == 250


@pytest.mark.skipif(not os.path.exists(os.path.join(D.AZERG_DIR, "consolidated", "train.json")),
                    reason="AZERG not downloaded (research/data/azerg)")
def test_azerg_loader_counts():
    docs, meta = D.load_azerg()
    tr = [d for d in docs if d["published_split"] == "train"]
    te = [d for d in docs if d["published_split"] == "test"]
    assert (len(tr), len(te)) == (806, 108)
    neg = sum(1 for d in docs for i in d["instances"] if i.label == D.NO_REL)
    assert neg == 277 and meta["notes"]["t3_negatives_not_matched_to_a_passage"] == 0


def test_confidence_metrics():
    # perfectly calibrated bins -> ECE 0; overconfident -> ECE = gap
    conf = [0.75] * 4 + [0.25] * 4
    correct = [1, 1, 1, 0, 1, 0, 0, 0]
    assert abs(M.ece(conf, correct)) < 1e-12
    assert abs(M.ece([1.0] * 4, [1, 0, 1, 0]) - 0.5) < 1e-12
    assert abs(M.brier_top([1.0, 0.0], [1, 1]) - 0.5) < 1e-12
    assert abs(M.brier_multiclass([[1, 0], [0.5, 0.5]], ["a", "b"], ["a", "a"]) - 0.25) < 1e-12
    assert M.auroc([0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0]) == 1.0
    assert M.auroc([0.1, 0.2, 0.8, 0.9], [1, 1, 0, 0]) == 0.0
    assert M.auroc([0.5] * 4, [1, 0, 1, 0]) == 0.5
    rc = M.risk_coverage([0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0], points=(0.5, 1.0))
    assert rc["risk_at"]["0.5"] == 0.0 and rc["risk_at"]["1.0"] == 0.5


def test_paired_t_constant_difference_has_no_p_value():
    r = M.paired_t([0.8] * 5, [0.7] * 5)
    assert "t_p_value" not in r and "note" in r
    r = M.paired_t([0.8, 0.82, 0.79, 0.81, 0.85], [0.7, 0.71, 0.72, 0.69, 0.7])
    assert r["t_p_value"] < 0.01
