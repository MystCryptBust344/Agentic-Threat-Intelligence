"""MITRE precedence: a TIRE / raw-text repeat of a MITRE edge never overwrites MITRE's values."""
import json
import math

import pytest

from tkg_store import DualLayerTKG, JSONLGraphStore, LAMBDA_DECAY, TKGNode, InMemoryGraphStore

REF = 1_800_000_000.0


def _tkg(tmp_path):
    tkg = DualLayerTKG(JSONLGraphStore(output_dir=str(tmp_path)), flush_interval=999,
                       reference_time=REF)
    for n in ("apt", "mal"):
        tkg.ingest_node(TKGNode(n, "X", n, timestamp=0.0))
    return tkg


def test_tire_repeat_keeps_mitre_values(tmp_path):
    tkg = _tkg(tmp_path)
    tkg.ingest_triplet("apt", "uses", "mal", 1.0, "mitre-attack", timestamp=REF - 100 * 3600,
                       edge_id="relationship--1")
    tkg.ingest_triplet("apt", "uses", "mal", 0.75, "tire", timestamp=REF - 3600,
                       edge_id="tire:0:0", time_simulated=True)
    tkg.ingest_triplet("apt", "uses", "mal", 0.80, "extracted", timestamp=REF - 1800,
                       edge_id="raw:0:0", time_simulated=True)
    tkg.shutdown()
    d = tkg.memory._graph["apt"]["mal"]["uses"]
    assert d["source_name"] == "mitre-attack" and d["edge_id"] == "relationship--1"
    assert d["c_nlp"] == 1.0 and d["source_reputation"] == 1.0 and d["threshold_weight"] == 1.0
    assert d["timestamp"] == REF - 100 * 3600 and d["time_simulated"] is False
    assert d["obs_count"] == 3
    assert d["source_counts"] == {"mitre-attack": 1, "tire": 1, "extracted": 1}
    ec = math.exp(-LAMBDA_DECAY * 100)
    assert d["effective_confidence"] == pytest.approx(ec)
    assert d["threat_reliability"] == pytest.approx((ec + 1.0) / 2)
    st = tkg.memory.stats
    assert st["mitre_values_kept_on_repeat"] == 2 and st["mitre_edges_restated_by_other_sources"] == 1


def test_latest_wins_between_non_mitre_sources(tmp_path):
    """Control: the precedence rule is specific to MITRE."""
    tkg = _tkg(tmp_path)
    tkg.ingest_triplet("apt", "uses", "mal", 0.95, "tire", timestamp=REF - 7200, edge_id="tire:0:0")
    tkg.ingest_triplet("apt", "uses", "mal", 0.75, "tire", timestamp=REF - 3600, edge_id="tire:1:0")
    tkg.shutdown()
    d = tkg.memory._graph["apt"]["mal"]["uses"]
    assert d["edge_id"] == "tire:1:0" and d["c_nlp"] == 0.75 and d["obs_count"] == 2


def test_replay_reproduces_precedence(tmp_path):
    tkg = _tkg(tmp_path)
    tkg.ingest_triplet("apt", "uses", "mal", 1.0, "mitre-attack", timestamp=REF - 10, edge_id="r1")
    tkg.ingest_triplet("apt", "uses", "mal", 0.6, "tire", timestamp=REF - 5, edge_id="t1")
    tkg.shutdown()
    mem = InMemoryGraphStore()
    JSONLGraphStore(output_dir=str(tmp_path), resume=True).replay_into(mem)
    d = mem._graph["apt"]["mal"]["uses"]
    assert d["source_name"] == "mitre-attack" and d["obs_count"] == 2 and d["c_nlp"] == 1.0


def first_sources(mutations_path):
    first = {}
    with open(mutations_path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["type"] == "EDGE":
                first.setdefault((r["source_id"], r["target_id"], r["relation"]), r["source_name"])
    return first


def mitre_edges_overwritten(first, graph):
    """Edges first written by MITRE whose final values are not MITRE's."""
    return [k for k, s in first.items() if s == "mitre-attack"
            and graph[k[0]][k[1]][k[2]]["source_name"] != "mitre-attack"]


def test_overwrite_checker_detects_old_rule(tmp_path):
    """Negative control: a graph where TIRE replaced MITRE's values (old rule) is caught."""
    tkg = _tkg(tmp_path)
    tkg.ingest_triplet("apt", "uses", "mal", 1.0, "mitre-attack", timestamp=REF - 10, edge_id="r1")
    tkg.ingest_triplet("apt", "uses", "mal", 0.6, "tire", timestamp=REF - 5, edge_id="t1")
    tkg.shutdown()
    first = first_sources(tmp_path / "tkg_mutations.jsonl")
    g = tkg.memory._graph
    assert mitre_edges_overwritten(first, g) == []
    g["apt"]["mal"]["uses"]["source_name"] = "tire"          # what the old rule produced
    assert mitre_edges_overwritten(first, g) == [("apt", "mal", "uses")]


@pytest.mark.skipif(not __import__("conftest").MITRE_JSON.exists(), reason="MITRE missing")
def test_pipeline_never_overwrites_mitre_edges(tmp_path):
    import subprocess, sys
    from conftest import PHASE1_DIR
    out = tmp_path / "out"
    r = subprocess.run([sys.executable, "-X", "utf8", "ingestion_pipeline.py", "--samples", "2000",
                        "--seed-mitre", "--output-dir", str(out)], cwd=str(PHASE1_DIR),
                       capture_output=True, text=True, encoding="utf-8")
    assert r.returncode == 0, r.stderr[-3000:]
    first = first_sources(out / "tkg_mutations.jsonl")
    mem = InMemoryGraphStore()
    JSONLGraphStore(output_dir=str(out), resume=True).replay_into(mem)
    assert mitre_edges_overwritten(first, mem._graph) == []
    m = json.loads((out / "run_manifest.json").read_text(encoding="utf-8"))
    assert m["counts"]["mitre_edges_restated_by_other_sources"] > 0, "sample must exercise the rule"
