"""Gap: fine-tuned NER tagger wired into raw-text ingestion (--ner cysecbert)."""
import os

import pytest

from triplet_extractor import NER_MODEL_DIR, TripletExtractor, _WORD_RE

has_tagger = os.path.exists(os.path.join(NER_MODEL_DIR, "config.json"))


class _Spy:
    classes_ = ["noRelation", "uses"]

    def __init__(self):
        self.seen = []

    def predict_proba(self, X):
        self.seen.extend(X)
        return [[0.02, 0.98] for _ in X]


class _StubNER:
    def __init__(self, ents):
        self.ents = ents

    def entities(self, text):
        return self.ents


def _extractor(ents):
    x = TripletExtractor.__new__(TripletExtractor)
    x._pipeline = _Spy()
    x._classes = list(x._pipeline.classes_)
    x._model_loaded = True
    x.unseen_gold = {}
    x._ner_model = _StubNER(ents)
    return x


def test_tagger_entities_feed_tire_codes_and_cap_confidence():
    text = "APT28 used Mimikatz ."
    x = _extractor([(0, "APT28", "APT", 0.99), (11, "Mimikatz", "TOOL", 0.60)])
    trips = x.extract(text)
    assert len(trips) == 1
    t = trips[0]
    assert (t.subject, t.subject_label, t.object_, t.object_label) == ("APT28", "APT", "Mimikatz", "TOOL")
    assert x._pipeline.seen[0].split(" | ")[0] == "APT REL TOOL"
    assert t.c_nlp == pytest.approx(0.60)          # capped at the weaker entity's confidence


def test_unknown_ner_mode_rejected():
    with pytest.raises(ValueError):
        TripletExtractor(ner="spacy")


def test_word_tokens_keep_cti_names_whole():
    assert _WORD_RE.findall("APT28 used X-Agent, CVE-2017-0199 and evil.example.com.") == \
        ["APT28", "used", "X-Agent", ",", "CVE-2017-0199", "and", "evil.example.com", "."]


@pytest.mark.skipif(not has_tagger, reason="tagger not trained (train_ner_tagger.py)")
def test_real_tagger_finds_typed_entities():
    from triplet_extractor import TransformerNER
    ner = TransformerNER()
    text = "APT28 used Mimikatz to steal credentials from government networks ."
    ents = ner.entities(text)
    assert ents, "tagger found no entities"
    for start, surface, typ, conf in ents:
        assert text[start:start + len(surface)] == surface
        assert 0.0 < conf <= 1.0 and typ.isupper()
