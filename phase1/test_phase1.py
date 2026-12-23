"""
test_phase1.py — Phase 1 test suite (pytest)
============================================
Every check is a real pytest test: a test that cannot run is reported as
SKIPPED and never counted as passed (issue 12). Results are printed as three
separate counts: passed / failed / skipped.

Usage:
    python -X utf8 test_phase1.py                  # everything in this file + tests/
    python -X utf8 test_phase1.py --test-db        # store layer only
    python -X utf8 test_phase1.py --test-model     # extractor
    python -X utf8 test_phase1.py --test-ingestion # end-to-end ingestion (subprocess)
    python -X utf8 test_phase1.py --test-uq        # UQ distribution on held-out set
    python -X utf8 test_phase1.py --test-ner       # NER stopword guard
    python -X utf8 test_phase1.py --test-leakage   # split leakage
    python -X utf8 test_phase1.py --test-calibration
    python -X utf8 test_phase1.py --seed-mitre     # include the slow MITRE seeding test
    python -m pytest test_phase1.py tests          # same tests, plain pytest
"""

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
TIRE_JSON = HERE.parent / "TIRE" / "dnrti_aug_stix2_je.json"
MITRE_JSON = HERE.parent / "enterprise-attack.json"
MODEL_PKL = HERE / "models" / "fast_extractor.pkl"
SPLIT_JSON = HERE / "models" / "split_membership.json"
OOF_JSON = HERE / "models" / "tire_oof_scores.json"
METRICS_JSON = HERE / "models" / "training_metrics.json"

needs_tire = pytest.mark.skipif(not TIRE_JSON.exists(), reason="TIRE dataset missing")
needs_model = pytest.mark.skipif(not (MODEL_PKL.exists() and SPLIT_JSON.exists()),
                                 reason="trained model / split membership missing "
                                        "(run train_relation_extractor.py)")


# ══════════════════════════════════════════════════════════════════════════════
#  1. Store layer
# ══════════════════════════════════════════════════════════════════════════════
@pytest.mark.db
def test_jsonl_store_writes_and_indexes_node(tmp_path):
    from tkg_store import JSONLGraphStore, TKGNode
    store = JSONLGraphStore(output_dir=str(tmp_path))
    store.add_node(TKGNode("n001", "Malware", "EvilRAT", timestamp=0.0))
    assert store.get_node("n001") is not None


@pytest.mark.db
def test_jsonl_store_has_no_topology_queries(tmp_path):
    from tkg_store import JSONLGraphStore
    with pytest.raises(NotImplementedError):
        JSONLGraphStore(output_dir=str(tmp_path)).get_influence_subgraph(["n001"])


@pytest.mark.db
def test_edge_metrics_bounded_and_correct():
    from tkg_store import TKGEdge, LAMBDA_DECAY
    edge = TKGEdge("e001", "n001", "n002", "uses", c_nlp=0.92, source_name="tire",
                   timestamp=1000.0, source_reputation=0.85)
    edge.compute_metrics(1000.0 + 3600)              # 1 hour later
    ec = 0.92 * math.exp(-LAMBDA_DECAY * 1.0)
    assert edge.effective_confidence == pytest.approx(ec)
    assert edge.threat_reliability == pytest.approx((ec + 0.85) / 2)
    assert 0 <= edge.effective_confidence <= 1 and 0 <= edge.threat_reliability <= 1


@pytest.mark.db
def test_inmemory_subgraph_query():
    from tkg_store import InMemoryGraphStore, TKGNode, TKGEdge
    mem = InMemoryGraphStore()
    for nid, lbl in (("n1", "Malware"), ("n2", "Threat-Actor"), ("n3", "Attack-Pattern")):
        mem.add_node(TKGNode(nid, lbl, nid, timestamp=0.0))
    for eid, v in (("e1", "n1"), ("e2", "n3")):
        e = TKGEdge(eid, "n2", v, "uses", c_nlp=0.9, source_name="mitre-attack", timestamp=0.0)
        e.compute_metrics(0.0)
        mem.add_edge(e)
    assert set(mem.get_influence_subgraph(["n2"], hops=1).nodes()) == {"n1", "n2", "n3"}


@pytest.mark.db
def test_threshold_policy_routes_all_four_branches(tmp_path):
    from tkg_store import DualLayerTKG, JSONLGraphStore, TKGNode
    tkg = DualLayerTKG(JSONLGraphStore(output_dir=str(tmp_path)), flush_interval=999,
                       reference_time=0.0)
    tkg.ingest_node(TKGNode("src", "Threat-Actor", "APT1", timestamp=0.0))
    tkg.ingest_node(TKGNode("tgt", "Malware", "BlackEnergy", timestamp=0.0))
    w = [tkg.ingest_triplet("src", "uses", "tgt", c, "tire", timestamp=0.0)
         for c in (0.95, 0.75, 0.60, 0.40)]
    tkg.shutdown()
    assert w[0].threshold_weight == 1.0
    assert w[1].threshold_weight == pytest.approx(0.75)
    assert w[2].threshold_weight == 0.3
    assert w[3] is None


@pytest.mark.db
def test_jsonl_replay_recovers_graph(tmp_path):
    from tkg_store import DualLayerTKG, JSONLGraphStore, InMemoryGraphStore, TKGNode
    tkg = DualLayerTKG(JSONLGraphStore(output_dir=str(tmp_path)), flush_interval=999,
                       reference_time=10.0)
    tkg.ingest_node(TKGNode("a", "Malware", "a", timestamp=0.0))
    tkg.ingest_node(TKGNode("b", "Malware", "b", timestamp=0.0))
    tkg.ingest_triplet("a", "uses", "b", 0.95, "tire", timestamp=0.0)
    tkg.shutdown()
    mem = InMemoryGraphStore()
    n = JSONLGraphStore(output_dir=str(tmp_path), resume=True).replay_into(mem)
    assert n == 3 and mem.stats["nodes"] == 2 and mem.stats["edges"] == 1


@pytest.mark.mitre
@pytest.mark.skipif(not MITRE_JSON.exists(), reason="enterprise-attack.json missing")
def test_mitre_seeding_matches_bundle(tmp_path):
    from tkg_store import JSONLGraphStore, parse_mitre_bundle
    bundle = parse_mitre_bundle(str(MITRE_JSON))
    n = JSONLGraphStore(output_dir=str(tmp_path)).seed_from_mitre(str(MITRE_JSON))
    assert n == len(bundle["nodes"]) + len(bundle["edges"]) and len(bundle["nodes"]) > 1000
    assert all("::" in nd.node_id for nd in bundle["nodes"])


# ══════════════════════════════════════════════════════════════════════════════
#  2. Extractor
# ══════════════════════════════════════════════════════════════════════════════
@pytest.mark.model
def test_ner_finds_known_entities_without_garbage():
    from triplet_extractor import extract_entities_heuristic
    ents = extract_entities_heuristic("APT29 used Cobalt Strike against the US Government.")
    names = {e[0].lower() for e in ents}
    assert any(e[0] == "APT29" and e[1] == "Threat-Actor" for e in ents)
    assert any(e[0] == "Cobalt Strike" and e[1] == "Malware" for e in ents)
    assert not ({"used", "against", "government", "the"} & names)


@pytest.mark.model
def test_extractor_threshold_policy():
    from triplet_extractor import TripletExtractor
    assert TripletExtractor._apply_threshold(0.95) == (1.0, "ACCEPTED")
    assert TripletExtractor._apply_threshold(0.75) == (0.75, "ACCEPTED")
    assert TripletExtractor._apply_threshold(0.60) == (0.3, "FLAGGED")
    assert TripletExtractor._apply_threshold(0.40) == (None, "REJECTED")


@pytest.mark.model
@needs_tire
@needs_model
def test_tire_sample_extraction_uses_oof_scores_and_direction():
    from triplet_extractor import TripletExtractor
    if not OOF_JSON.exists():
        pytest.skip("OOF scores missing")
    sample = json.loads(TIRE_JSON.read_text(encoding="utf-8"))[0]
    oof = json.loads(OOF_JSON.read_text(encoding="utf-8"))["scores"]
    tris = TripletExtractor().extract_from_tire_sample(sample, sample_idx=0, oof_scores=oof)
    assert tris, "sample 0 has positive relations"
    t = next(t for t in tris if t.relation == "targets")
    assert (t.subject, t.object_) == ("admin@338", "organizations")
    assert t.c_nlp == pytest.approx(oof["0:0"]["p_gold"])


# ══════════════════════════════════════════════════════════════════════════════
#  3. End-to-end ingestion
# ══════════════════════════════════════════════════════════════════════════════
@pytest.mark.ingestion
@needs_tire
@needs_model
def test_ingestion_pipeline_runs_and_writes_artifacts(tmp_path):
    r = subprocess.run([sys.executable, "-X", "utf8", "ingestion_pipeline.py", "--samples", "10",
                        "--export-pyg", "--output-dir", str(tmp_path / "out")],
                       cwd=str(HERE), capture_output=True, text=True, encoding="utf-8")
    assert r.returncode == 0, r.stderr[-3000:]
    for f in ("tkg_mutations.jsonl", "tkg_node_index.json", "run_manifest.json",
              "tkg_pyg_snapshot.pt"):
        assert (tmp_path / "out" / f).exists(), f


# ══════════════════════════════════════════════════════════════════════════════
#  4. UQ distribution on the REAL held-out set (issue 11)
# ══════════════════════════════════════════════════════════════════════════════
def uq_problems(confs: np.ndarray) -> list:
    """Return the list of UQ checks that fail (empty list = discriminating)."""
    probs = []
    if confs.std() <= 0.03:
        probs.append(f"std {confs.std():.4f} <= 0.03")
    if len(set(confs.round(3))) <= 20:
        probs.append("<= 20 unique values")
    for name, mask in (("ACCEPTED", confs >= 0.70), ("FLAGGED", (confs >= 0.5) & (confs < 0.7)),
                       ("REJECTED", confs < 0.5)):
        if not mask.any():
            probs.append(f"{name} bucket empty")
    return probs


def test_uq_checker_rejects_collapsed_scores():
    """Negative control: constant or narrow confidences must fail."""
    assert uq_problems(np.full(500, 0.87))
    assert uq_problems(np.linspace(0.71, 0.73, 500))


@pytest.mark.uq
@needs_tire
@needs_model
def test_uq_on_actual_held_out_test_split():
    from diagnostics import confidence_distribution, held_out_instances, load_model
    inst = held_out_instances("test", include_no_relation=False)
    from features import load_split_membership, text_key
    test_keys = load_split_membership()["test"]
    assert inst and all(text_key(i.text) in test_keys for i in inst)
    dist = confidence_distribution(load_model(), inst)
    assert not uq_problems(dist["values"]), uq_problems(dist["values"])


# ══════════════════════════════════════════════════════════════════════════════
#  5. NER stopword guard
# ══════════════════════════════════════════════════════════════════════════════
@pytest.mark.ner
@pytest.mark.parametrize("sentence", [
    "APT29 used Cobalt Strike against the US Government.",
    "The Lazarus Group deployed WannaCry ransomware targeting organizations.",
    "admin@338 targeted organizations using spear phishing emails.",
    "The actor exploited CVE-2021-44228 to gain remote code execution.",
    "A previously unknown campaign was attributed to BlackBear.",
])
def test_ner_never_tags_stopwords(sentence):
    from triplet_extractor import extract_entities_heuristic
    garbage = {"used", "against", "government", "actor", "access", "remote", "targeting",
               "ransomware", "campaign", "previously", "unknown", "the", "a", "an", "and"}
    names = {e[0].lower() for e in extract_entities_heuristic(sentence)}
    assert not (garbage & names), garbage & names


# ══════════════════════════════════════════════════════════════════════════════
#  6. Leakage: check the split ACTUALLY used in training (issue 10)
# ══════════════════════════════════════════════════════════════════════════════
def split_overlaps(splits: dict) -> dict:
    names = sorted(splits)
    return {f"{a}&{b}": len(splits[a] & splits[b])
            for i, a in enumerate(names) for b in names[i + 1:]
            if splits[a] & splits[b]}


def test_leakage_checker_detects_overlap():
    """Negative control: an overlapping split must be reported."""
    assert split_overlaps({"train": {"x", "y"}, "test": {"y"}, "val": {"z"}}) == {"test&train": 1}


@pytest.mark.leakage
@needs_tire
@needs_model
def test_no_sentence_in_two_splits_of_the_trained_model():
    from features import load_split_membership, sha256_file, iter_tire_instances, text_key
    splits = load_split_membership()
    saved = json.loads(SPLIT_JSON.read_text(encoding="utf-8"))
    assert saved["dataset_sha256"] == sha256_file(str(TIRE_JSON)), "split file is for another dataset"
    assert not split_overlaps(splits), split_overlaps(splits)
    # the membership covers every sentence that produced an instance, once
    raw = json.loads(TIRE_JSON.read_text(encoding="utf-8"))
    keys = {text_key(i.text) for i in iter_tire_instances(raw)}
    assert keys == splits["train"] | splits["val"] | splits["test"]
    assert len(splits["test"]) > 500 and len(splits["train"]) > 3000


@pytest.mark.leakage
@needs_model
def test_split_membership_matches_trained_model_counts():
    import pickle
    with open(MODEL_PKL, "rb") as f:
        info = pickle.load(f)["split_info"]
    from features import load_split_membership
    s = load_split_membership()
    assert (len(s["train"]), len(s["val"]), len(s["test"])) == \
        (info["n_train_texts"], info["n_val_texts"], info["n_test_texts"])


# ══════════════════════════════════════════════════════════════════════════════
#  7. Calibration with training features (issue 13) and baselines (issue 14)
# ══════════════════════════════════════════════════════════════════════════════
def test_ece_math_on_known_values():
    from diagnostics import reliability_table
    # bin [0.9,1.0]: conf 0.95 x4, 2 correct -> |0.5-0.95| ; bin [0.5,0.6): conf 0.55 x4, all correct
    r = reliability_table([0.95] * 4 + [0.55] * 4, [1, 1, 0, 0, 1, 1, 1, 1])
    assert r["ece"] == pytest.approx(0.5 * 0.45 + 0.5 * 0.45)
    assert sum(row["n"] for row in r["rows"]) == 8


def test_monotonicity_checker():
    from diagnostics import is_monotonic
    assert is_monotonic([0.2, None, 0.5, 0.9])
    assert not is_monotonic([0.2, 0.6, 0.5])


@pytest.mark.calibration
@needs_tire
@needs_model
@pytest.mark.skipif(not METRICS_JSON.exists(), reason="training_metrics.json missing")
def test_calibration_uses_training_features():
    """Accuracy reported by the calibration code on the test split must equal the
    test accuracy recorded by the training run, which is only true if the
    features are built exactly as in training. Marker-less features (the old
    calibration bug) must NOT reproduce it."""
    from diagnostics import calibration_report, held_out_instances, load_model
    pipe = load_model()
    inst = held_out_instances("test")
    rep = calibration_report(pipe, inst, verbose=False)
    recorded = json.loads(METRICS_JSON.read_text(encoding="utf-8"))["test_acc"]
    assert rep["accuracy"] == pytest.approx(recorded, abs=1e-12)
    assert 0.0 <= rep["ece"] <= 1.0
    # negative control: features without [E1]/[E2] markers give a different result
    bad = [f"{i.head_type} REL {i.tail_type} | {i.text}" for i in inst]
    proba = pipe.predict_proba(bad)
    bad_acc = float(np.mean(np.array(pipe.classes_)[proba.argmax(1)] == np.array([i.label for i in inst])))
    assert bad_acc != pytest.approx(recorded, abs=1e-12)


@pytest.mark.calibration
@needs_tire
@needs_model
def test_calibration_monotonic_over_policy_buckets():
    """Accuracy must not fall as confidence rises across the 4 policy buckets.
    If this fails, the threshold weights are not supported by the data."""
    from diagnostics import calibration_report, held_out_instances, load_model
    rep = calibration_report(load_model(), held_out_instances("test"), verbose=False)
    assert rep["monotonic_policy_buckets"], rep["policy_buckets"]


def test_type_pair_baseline_on_known_example():
    from features import TireInstance, type_pair_baseline

    def mk(h, t, lbl):
        return TireInstance(0, 0, "s", lbl, "h", h, (0, 1), "t", t, (1, 2))
    train = [mk("APT", "MAL", "uses")] * 3 + [mk("APT", "MAL", "usedBy"), mk("APT", "IDTY", "targets")]
    test = [mk("APT", "MAL", "uses"), mk("APT", "IDTY", "targets"), mk("LOC", "LOC", "uses")]
    acc, pred = type_pair_baseline(train, test)
    assert pred == ["uses", "targets", "uses"]     # unseen pair -> train majority
    assert acc == pytest.approx(1.0)


@needs_model
@pytest.mark.skipif(not METRICS_JSON.exists(), reason="training_metrics.json missing")
def test_metrics_report_baselines_next_to_accuracy():
    m = json.loads(METRICS_JSON.read_text(encoding="utf-8"))
    for split in ("val", "test"):
        assert 0 < m["baselines"][split]["majority"] < 1
        assert 0 < m["baselines"][split]["type_pair_only"] < 1
    assert "type pairs" in m["baseline_note"]


# ══════════════════════════════════════════════════════════════════════════════
#  Runner: passed / failed / skipped as three separate counts (issue 12)
# ══════════════════════════════════════════════════════════════════════════════
class _Counter:
    def __init__(self):
        self.passed, self.failed, self.skipped = [], [], []

    def pytest_runtest_logreport(self, report):
        if report.when == "call":
            (self.passed if report.passed else self.failed if report.failed
             else self.skipped).append(report.nodeid)
        elif report.when == "setup" and report.skipped:
            self.skipped.append(report.nodeid)
        elif report.failed:                       # setup/teardown error
            self.failed.append(report.nodeid)


def summarize(passed: int, failed: int, skipped: int) -> str:
    return f"passed={passed}  failed={failed}  skipped={skipped}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Phase 1 test suite")
    groups = ["db", "model", "ingestion", "uq", "ner", "leakage", "calibration"]
    for g in groups:
        ap.add_argument(f"--test-{g}", action="store_true")
    ap.add_argument("--seed-mitre", action="store_true", help="include slow MITRE seeding test")
    args = ap.parse_args(argv)
    chosen = [g for g in groups if getattr(args, f"test_{g}")]
    targets = [str(Path(__file__).resolve())]
    if not chosen:
        targets.append(str(HERE / "tests"))
    marker = " or ".join(chosen)
    if not args.seed_mitre:
        marker = f"({marker}) and not mitre" if marker else "not mitre"
    counter = _Counter()
    code = pytest.main(targets + ["-m", marker, "-p", "no:cacheprovider", "-q", "-rs"],
                       plugins=[counter])
    print("\n" + "=" * 50)
    print("TOTAL: " + summarize(len(counter.passed), len(counter.failed), len(counter.skipped)))
    for nid in counter.skipped:
        print(f"  SKIPPED (not counted as passed): {nid}")
    print("=" * 50)
    if counter.failed:
        return 1
    return 0 if code in (0, 5) else int(code)


if __name__ == "__main__":
    sys.exit(main())
