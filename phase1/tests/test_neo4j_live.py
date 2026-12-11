"""Live Neo4j backend test (gap: Neo4j backend was untested).

Runs only when a server is given:
    NEO4J_TEST_URI=bolt://localhost:7687  NEO4J_PASSWORD=<local test password>
Uses node ids with a unique prefix and deletes them afterwards; other data is untouched.
Last run: Neo4j Community 5.26.0 (Windows zip), Java 21, neo4j driver 6.x.
"""
import json
import os
import subprocess
import sys
import uuid

import pytest

from conftest import PHASE1_DIR
from tkg_store import Neo4jGraphStore, TKGEdge, TKGNode, build_persistent_store

URI = os.environ.get("NEO4J_TEST_URI")
pytestmark = pytest.mark.skipif(not URI or not os.environ.get("NEO4J_PASSWORD"),
                                reason="no live Neo4j (set NEO4J_TEST_URI and NEO4J_PASSWORD)")


@pytest.fixture
def store():
    s = build_persistent_store(neo4j_uri=URI)
    assert isinstance(s, Neo4jGraphStore) and s._healthy
    prefix = f"pytest-{uuid.uuid4().hex[:8]}:"
    yield s, prefix
    s._run("MATCH (n:TKGNode) WHERE n.node_id STARTS WITH $p DETACH DELETE n", {"p": prefix})
    s.close()


def _chain(s, p):
    # a -uses-> b -targets-> c -located-> d   (a path of 3 hops)
    ids = [p + x for x in "abcd"]
    for i, n in enumerate(ids):
        s.add_node(TKGNode(node_id=n, label="APT" if i == 0 else "MAL", name=n,
                           timestamp=1.0e9 + i, properties={"k": i}))
    for k, rel in enumerate(["uses", "targets", "locatedAt"]):
        s.add_edge(TKGEdge(edge_id=f"{p}e{k}", source_id=ids[k], target_id=ids[k + 1], relation=rel,
                           c_nlp=0.9, source_name="pytest", timestamp=1.5e9, time_simulated=(k == 1),
                           threshold_weight=0.9))
    return ids


def test_nodes_and_edges_round_trip(store):
    s, p = store
    ids = _chain(s, p)
    n = s.get_node(ids[0])
    assert n["name"] == ids[0] and n["label"] == "APT" and json.loads(n["properties"]) == {"k": 0}
    rows = s._run("MATCH ()-[r:RELATES]->() WHERE r.edge_id STARTS WITH $p "
                  "RETURN r.edge_id AS id, r.relation AS rel, r.time_simulated AS sim, "
                  "r.threshold_weight AS tw ORDER BY id", {"p": p})
    assert [(r["rel"], r["sim"], r["tw"]) for r in rows] == \
        [("uses", False, 0.9), ("targets", True, 0.9), ("locatedAt", False, 0.9)]


def test_merge_is_idempotent(store):
    s, p = store
    _chain(s, p)
    _chain(s, p)
    c = s._run("MATCH (n:TKGNode) WHERE n.node_id STARTS WITH $p "
               "OPTIONAL MATCH (n)-[r:RELATES]->() RETURN count(DISTINCT n) AS n, count(r) AS r", {"p": p})[0]
    assert c == {"n": 4, "r": 3}


@pytest.mark.parametrize("hops,reach", [(1, {"b"}), (2, {"b", "c"}), (3, {"b", "c", "d"})])
def test_influence_query_hop_bound(store, hops, reach):
    s, p = store
    ids = _chain(s, p)
    rows = s.get_influence_subgraph([ids[0]], hops=hops)
    got = {r["t"]["node_id"][len(p):] for r in rows}
    assert got == reach


def test_unreachable_server_raises_not_silent():
    with pytest.raises(ConnectionError):
        build_persistent_store(neo4j_uri="bolt://localhost:1")


def test_pipeline_writes_to_neo4j(tmp_path):
    out = tmp_path / "out"
    r = subprocess.run([sys.executable, "-X", "utf8", "ingestion_pipeline.py", "--samples", "20",
                        "--neo4j-uri", URI, "--output-dir", str(out)],
                       cwd=str(PHASE1_DIR), capture_output=True, text=True, encoding="utf-8")
    assert r.returncode == 0, r.stderr[-3000:]
    m = json.loads((out / "run_manifest.json").read_text(encoding="utf-8"))
    s = build_persistent_store(neo4j_uri=URI)
    try:
        n = s._run("MATCH ()-[r:RELATES]->() WHERE r.edge_id STARTS WITH 'tire:' "
                   "AND r.source_name = 'tire' RETURN count(r) AS c")[0]["c"]
        assert n >= m["counts"]["accepted"] + m["counts"]["flagged"] - m["counts"]["dup_edges_merged"]
        assert n > 0
    finally:
        s._run("MATCH ()-[r:RELATES]->() WHERE r.edge_id STARTS WITH 'tire:' DELETE r")
        s._run("MATCH (n:TKGNode) WHERE NOT (n)--() DELETE n")
        s.close()
