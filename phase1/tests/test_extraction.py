"""Issues 2, 1, 3: relation direction, gold-class confidence, out-of-fold scoring."""
import json

import numpy as np
import pytest

from conftest import TIRE_JSON, MODEL_PKL, PHASE1_DIR

needs_tire = pytest.mark.skipif(not TIRE_JSON.exists(), reason="TIRE dataset missing")
OOF_JSON = PHASE1_DIR / "models" / "tire_oof_scores.json"

# TIRE sample 0 (verbatim structure): relation ['targets', 1, 0]
SAMPLE = {
    "text": "The admin@338 has largely targeted organizations involved in financial , "
            "economic and trade policy , typically using publicly available RATs such as Poison Ivy .",
    "entities": [[1, 2, "admin@338", "APT"], [5, 6, "organizations", "IDTY"],
                 [17, 20, "publicly available RATs", "MAL"], [22, 24, "Poison Ivy", "MAL"]],
    "relations": [["targets", 1, 0], ["uses", 3, 0], ["noRelation", 3, 2]],
}


# ── Issue 2 ───────────────────────────────────────────────────────────────────
def test_direction_known_sample():
    from features import iter_tire_instances
    inst = {i.label: i for i in iter_tire_instances([SAMPLE])}
    assert (inst["targets"].head, inst["targets"].tail) == ("admin@338", "organizations")
    assert (inst["uses"].head, inst["uses"].tail) == ("admin@338", "Poison Ivy")
    assert (inst["targets"].head_type, inst["targets"].tail_type) == ("APT", "IDTY")


def test_markers_follow_direction_and_spans():
    from features import iter_tire_instances, instance_feature
    inst = next(i for i in iter_tire_instances([SAMPLE]) if i.label == "targets")
    f = instance_feature(inst)
    assert f.startswith("APT REL IDTY | ")
    assert "[E1] admin@338 [/E1]" in f and "[E2] organizations [/E2]" in f
    assert f.index("[E1]") < f.index("[E2]")


def test_extractor_triples_have_subject_head(monkeypatch):
    from triplet_extractor import TripletExtractor
    ex = TripletExtractor.__new__(TripletExtractor)
    ex._model_loaded, ex.unseen_gold = False, {}
    oof = {"0:0": {"p_gold": 0.95}, "0:1": {"p_gold": 0.6}}
    tris = ex.extract_from_tire_sample(SAMPLE, sample_idx=0, oof_scores=oof)
    got = {(t.subject, t.relation, t.object_) for t in tris}
    assert got == {("admin@338", "targets", "organizations"), ("admin@338", "uses", "Poison Ivy")}


@needs_tire
def test_direction_type_pairs_on_full_dataset():
    """'targets' must point from APT/ACT/MAL to IDTY, never IDTY -> APT."""
    from features import iter_tire_instances, load_tire
    from collections import Counter
    c = Counter((i.head_type, i.tail_type) for i in iter_tire_instances(load_tire())
                if i.label == "targets")
    assert c[("APT", "IDTY")] > 1000 and c[("IDTY", "APT")] == 0


# ── Issue 1 ───────────────────────────────────────────────────────────────────
def test_gold_probability_uses_gold_not_argmax():
    from features import gold_probability
    classes = ["noRelation", "targets", "uses"]
    row = np.array([0.1, 0.2, 0.7])            # predicted = uses, gold = targets
    assert gold_probability(row, classes, "targets") == pytest.approx(0.2)
    assert gold_probability(row, classes, "hasLocation") is None


def test_score_gold_with_trained_model_when_prediction_differs():
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from triplet_extractor import TripletExtractor
    X = ["alpha alpha", "alpha", "beta beta", "beta", "gamma gamma", "gamma"]
    y = ["uses", "uses", "targets", "targets", "noRelation", "noRelation"]
    pipe = Pipeline([("v", CountVectorizer()), ("c", LogisticRegression(random_state=0))]).fit(X, y)
    ex = TripletExtractor.__new__(TripletExtractor)
    ex._pipeline, ex._classes, ex._model_loaded, ex.unseen_gold = pipe, list(pipe.classes_), True, {}
    proba = pipe.predict_proba(["alpha"])[0]
    pred = pipe.classes_[int(np.argmax(proba))]
    assert pred == "uses"
    got = ex.score_gold("alpha", "targets")
    assert got == pytest.approx(proba[list(pipe.classes_).index("targets")])
    assert got < proba.max()
    # unseen label -> 0.0, counted
    assert ex.score_gold("alpha", "hasLocation") == 0.0 and ex.unseen_gold == {"hasLocation": 1}


# ── Issue 3 ───────────────────────────────────────────────────────────────────
class _SpyPipeline:
    """Fast stand-in that records exactly which sentences each fold trained on."""
    fitted_texts = []

    def __init__(self):
        self.classes_ = None

    def fit(self, X, y):
        _SpyPipeline.fitted_texts.append({x.split(" | ", 1)[1] for x in X})
        self.classes_ = np.array(sorted(set(y)))
        return self

    def predict_proba(self, X):
        return np.full((len(X), len(self.classes_)), 1.0 / len(self.classes_))


def _strip_markers(s):
    for tag in ("[E1] ", " [/E1]", "[E2] ", " [/E2]"):
        s = s.replace(tag, "")
    return s


def assert_no_scored_sentence_in_training(fit_texts, scored_texts):
    overlap = {_strip_markers(t) for t in fit_texts} & set(scored_texts)
    assert not overlap, f"{len(overlap)} scored sentences were in the fold's training data"


def test_overlap_checker_detects_leak():
    """Negative control: a leaky fold must be caught."""
    with pytest.raises(AssertionError):
        assert_no_scored_sentence_in_training({"[E1] a [/E1] b"}, {"a b"})


@needs_tire
def test_oof_zero_overlap_per_fold_on_actual_fit_data():
    from features import iter_tire_instances, load_tire
    from train_relation_extractor import compute_oof_scores
    raw = load_tire()[:600]
    inst = list(iter_tire_instances(raw))
    _SpyPipeline.fitted_texts = []
    scored_by_fold = {}
    res = compute_oof_scores(inst, k=5, pipeline_factory=_SpyPipeline,
                             on_fold=lambda f, tr, held: scored_by_fold.__setitem__(f, held))
    assert len(_SpyPipeline.fitted_texts) == 5
    for fold, fit_texts in enumerate(_SpyPipeline.fitted_texts):
        assert_no_scored_sentence_in_training(fit_texts, scored_by_fold[fold])
    positives = [i for i in inst if i.label != "noRelation"]
    assert set(res["scores"]) == {i.key for i in positives}, "every relation scored exactly once"


@needs_tire
@pytest.mark.skipif(not OOF_JSON.exists(), reason="OOF scores not generated (run training)")
def test_saved_oof_scores_match_dataset_and_cover_all_relations():
    from features import iter_tire_instances, load_tire, sha256_file, text_key
    oof = json.loads(OOF_JSON.read_text(encoding="utf-8"))
    assert oof["dataset_sha256"] == sha256_file(str(TIRE_JSON))
    inst = [i for i in iter_tire_instances(load_tire()) if i.label != "noRelation"]
    assert set(oof["scores"]) == {i.key for i in inst}
    # each instance's recorded fold equals its sentence's fold
    for i in inst[:2000]:
        assert oof["scores"][i.key]["fold"] == oof["folds"][text_key(i.text)]
