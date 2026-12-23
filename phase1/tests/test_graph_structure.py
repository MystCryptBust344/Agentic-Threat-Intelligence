"""Issues 5 and 16: gate before node creation; merge key (u, v, relation)."""
import json
import subprocess
import sys

import pytest

from conftest import PHASE1_DIR, TIRE_JSON, MODEL_PKL
from tkg_store import DualLayerTKG, JSONLGraphStore, TKGNode


def orphan_auto_nodes(graph):
    """Auto-registered (extracted) nodes with no edge at all."""
    return [n for n, d in graph.nodes(data=True)
            if d.get("auto_registered") and graph.degree(n) == 0]


def test_orphan_checker_detects_old_behaviour(tmp_path):
    """Negative control: the old order (create nodes, then gate) leaves orphans."""
    tkg = DualLayerTKG(JSONLGraphStore(output_dir=str(tmp_path)), flush_interval=999,
                       reference_time=0.0)
    for n in ("x", "y"):
        tkg.ingest_node(TKGNode(n, "MAL", n, properties={"auto_registered": True}, timestamp=0.0))
    assert tkg.ingest_triplet("x", "uses", "y", 0.2, "tire", timestamp=0.0) is None
    tkg.shutdown()
    assert set(orphan_auto_nodes(tkg.memory._graph)) == {"x", "y"}


@pytest.mark.skipif(not (TIRE_JSON.exists() and MODEL_PKL.exists()), reason="data/model missing")
def test_pipeline_rejections_create_no_nodes(tmp_path):
    out = tmp_path / "out"
    r = subprocess.run([sys.executable, "-X", "utf8", "ingestion_pipeline.py", "--samples", "400",
                        "--output-dir", str(out)], cwd=str(PHASE1_DIR),
                       capture_output=True, text=True, encoding="utf-8")
    assert r.returncode == 0, r.stderr[-3000:]
    rejected = [json.loads(l) for l in (out / "rejected_triples.jsonl").read_text(encoding="utf-8").splitlines()]
    assert rejected, "need at least one rejection in the sample for this test to mean anything"
    from tkg_store import InMemoryGraphStore, JSONLGraphStore as J
    mem = InMemoryGraphStore()
    J(output_dir=str(out), resume=True).replay_into(mem)
    assert orphan_auto_nodes(mem._graph) == []
    m = json.loads((out / "run_manifest.json").read_text(encoding="utf-8"))
    assert m["counts"]["rejected"] == len(rejected) == m["counts"]["rejected_logged"]


def test_different_relations_between_same_pair_are_kept(tmp_path):
    tkg = DualLayerTKG(JSONLGraphStore(output_dir=str(tmp_path)), flush_interval=999,
                       reference_time=100.0)
    for n in ("a", "b"):
        tkg.ingest_node(TKGNode(n, "APT", n, timestamp=0.0))
    tkg.ingest_triplet("a", "uses", "b", 0.95, "tire", timestamp=10.0)
    tkg.ingest_triplet("a", "targets", "b", 0.95, "tire", timestamp=20.0)
    tkg.ingest_triplet("a", "uses", "b", 0.80, "tire", timestamp=30.0)   # repeat of 'uses'
    tkg.shutdown()
    g = tkg.memory._graph
    assert g.number_of_edges("a", "b") == 2
    assert {d["relation"] for _, _, d in g.edges(data=True)} == {"uses", "targets"}
    uses = g["a"]["b"]["uses"]
    assert uses["obs_count"] == 2 and uses["first_seen"] == 10.0 and uses["timestamp"] == 30.0
    assert tkg.memory.stats["pairs_with_multiple_relations"] == 1
    assert tkg.memory.stats["dup_edges_merged"] == 1
