"""Issue 6: tiered NER + entity cap integrated into raw-text ingestion."""
import json
import subprocess
import sys

import pytest

from conftest import PHASE1_DIR, MODEL_PKL, MITRE_JSON
from triplet_extractor import NER_TO_TIRE, TripletExtractor

needs_model = pytest.mark.skipif(not MODEL_PKL.exists(), reason="model missing")


class _SpyPipeline:
    """Records feature strings; returns a fixed distribution."""
    classes_ = ["noRelation", "uses"]

    def __init__(self, p_uses=0.95):
        self.seen, self.p = [], p_uses

    def predict_proba(self, X):
        self.seen.extend(X)
        return [[1 - self.p, self.p] for _ in X]


def _spy_extractor(p_uses=0.95):
    x = TripletExtractor.__new__(TripletExtractor)
    x._pipeline = _SpyPipeline(p_uses)
    x._classes = list(x._pipeline.classes_)
    x._model_loaded = True
    x.unseen_gold = {}
    return x


def test_features_use_tire_type_codes():
    x = _spy_extractor()
    trips = x.extract("APT28 used Mimikatz to steal credentials.")
    assert trips
    for f in x._pipeline.seen:
        assert f.split(" | ")[0] in {"APT REL MAL", "MAL REL APT"}, f
    assert {t.subject_label for t in trips} <= set(NER_TO_TIRE.values())


def test_feature_with_ner_labels_is_detected():
    """Negative control: a feature string built from NER labels fails the check above."""
    bad = TripletExtractor._build_feature_str("APT28 used Mimikatz.", "APT28", "Threat-Actor",
                                              "Mimikatz", "Malware")
    assert bad.split(" | ")[0] not in {"APT REL MAL", "MAL REL APT"}


def test_candidate_entity_cap():
    x = _spy_extractor(p_uses=0.99)
    trips = x.extract("Mimikatz was deployed by Kronos Team against banks.")
    cand = [t for t in trips if "UNK" in (t.subject_label, t.object_label)]
    assert cand, "expected a Tier-2 candidate entity"
    assert all(t.c_nlp <= 0.65 and t.status == "FLAGGED" for t in cand)
    tier1 = [t for t in trips if "UNK" not in (t.subject_label, t.object_label)]
    assert all(t.c_nlp == pytest.approx(0.99) for t in tier1)


@needs_model
def test_raw_text_pipeline(tmp_path):
    out = tmp_path / "out"
    args = [sys.executable, "-X", "utf8", "ingestion_pipeline.py", "--raw-text",
            "examples/sample_reports.txt", "--output-dir", str(out)]
    if MITRE_JSON.exists():
        args.append("--seed-mitre")
    r = subprocess.run(args, cwd=str(PHASE1_DIR), capture_output=True, text=True, encoding="utf-8")
    assert r.returncode == 0, r.stderr[-3000:]
    m = json.loads((out / "run_manifest.json").read_text(encoding="utf-8"))
    assert m["stream_source"] == "extracted" and m["counts"]["tire_samples"] == 3
    assert m["inputs"]["raw_text"]["sha256"]
    edges = [json.loads(l) for l in (out / "tkg_mutations.jsonl").read_text(encoding="utf-8").splitlines()]
    raw = [e for e in edges if e["type"] == "EDGE" and e["edge_id"].startswith("raw:")]
    assert raw, "expected at least one extracted edge"
    assert all(e["source_name"] == "extracted" and e["time_simulated"] for e in raw)


def test_tire_gold_pairs_are_annotated_once_earlier_entity_first():
    """The data fact the raw-text direction rule relies on."""
    from conftest import TIRE_JSON
    if not TIRE_JSON.exists():
        pytest.skip("TIRE missing")
    from features import load_tire
    raw = load_tire(str(TIRE_JSON))
    n = 0
    for s in raw:
        starts = [e[0] for e in s["entities"]]
        assert starts == sorted(starts)
        seen = set()
        for _lab, tail, head in s["relations"]:
            assert head < tail
            assert frozenset((head, tail)) not in seen
            seen.add(frozenset((head, tail)))
            n += 1
    assert n == 61783


def test_each_pair_scored_once_earlier_entity_first():
    x = _spy_extractor(p_uses=0.99)
    text = "Mimikatz was used by APT28 ; later TrickBot appeared ."
    trips = x.extract(text)
    pairs = [(t.subject, t.object_) for t in trips]
    assert len(pairs) == len({frozenset(p) for p in pairs}), "a pair was emitted in both directions"
    for subj, obj in pairs:
        assert text.find(subj) < text.find(obj)
    assert len(x._pipeline.seen) == 3          # 3 entities -> 3 unordered pairs


def _old_all_ordered_pairs(entities):
    """Negative control: the previous behaviour (every ordered pair i != j)."""
    return [(a, b) for i, a in enumerate(entities) for j, b in enumerate(entities) if i != j]


def test_both_direction_checker_catches_old_behaviour():
    pairs = _old_all_ordered_pairs(["APT28", "Mimikatz"])
    assert len(pairs) != len({frozenset(p) for p in pairs})


# ── Real document timestamps (gap: simulated edge times) ────────────────────
def test_parse_raw_blocks_reads_date_header():
    from ingestion_pipeline import parse_raw_blocks
    docs = parse_raw_blocks("DATE: 2016-06-17\nAPT28 used X-Agent.\r\n\r\n"
                            "No date here.\n\nDATE: 2020-01-02T03:04:05Z\nLazarus hit banks.")
    assert [d[0] for d in docs] == ["APT28 used X-Agent.", "No date here.", "Lazarus hit banks."]
    assert docs[0][1] == 1466121600.0            # 2016-06-17T00:00:00Z
    assert docs[1][1] is None                    # undated -> simulated later
    assert docs[2][1] == 1577934245.0


def test_parse_raw_blocks_bad_date_fails_loudly():
    from ingestion_pipeline import parse_raw_blocks
    with pytest.raises(ValueError):
        parse_raw_blocks("DATE: yesterday\nAPT28 used X-Agent.")


@needs_model
def test_dated_raw_text_edges_carry_real_time(tmp_path):
    src = tmp_path / "dated.txt"
    src.write_text("DATE: 2019-03-01\nAPT28 used Mimikatz to steal credentials.\n\n"
                   "Lazarus Group used WannaCry against banks.\n", encoding="utf-8")
    out = tmp_path / "out"
    r = subprocess.run([sys.executable, "-X", "utf8", "ingestion_pipeline.py", "--raw-text", str(src),
                        "--output-dir", str(out)],
                       cwd=str(PHASE1_DIR), capture_output=True, text=True, encoding="utf-8")
    assert r.returncode == 0, r.stderr[-3000:]
    m = json.loads((out / "run_manifest.json").read_text(encoding="utf-8"))
    assert m["simulated_time"]["documents_with_real_time"] == 1
    assert m["simulated_time"]["documents_with_simulated_time"] == 1
    edges = [json.loads(l) for l in (out / "tkg_mutations.jsonl").read_text(encoding="utf-8").splitlines()]
    raw = [e for e in edges if e["type"] == "EDGE" and e["edge_id"].startswith("raw:")]
    dated = [e for e in raw if e["edge_id"].startswith("raw:0:")]
    undated = [e for e in raw if e["edge_id"].startswith("raw:1:")]
    assert dated and undated
    assert all(not e["time_simulated"] and e["timestamp"] == 1551398400.0 for e in dated)
    assert all(e["time_simulated"] for e in undated)
