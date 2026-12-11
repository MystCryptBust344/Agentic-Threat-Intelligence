"""Issue 8: the PyG snapshot handed to Phase 2 is aligned, edge by edge, with the graph."""
import json
import subprocess
import sys

import pytest
import torch

from conftest import PHASE1_DIR, TIRE_JSON, MITRE_JSON, MODEL_PKL
from tkg_store import InMemoryGraphStore, JSONLGraphStore

pytestmark = pytest.mark.skipif(
    not (TIRE_JSON.exists() and MODEL_PKL.exists() and MITRE_JSON.exists()), reason="data/model missing")

FIELDS = [  # snapshot attribute, graph attribute
    ("threshold_weight", "threshold_weight"), ("c_eff", "effective_confidence"),
    ("threat_reliability", "threat_reliability"), ("obs_count", "obs_count"),
    ("edge_time", "timestamp"), ("edge_first_seen", "first_seen"),
]


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    out = tmp_path_factory.mktemp("handoff") / "out"
    r = subprocess.run([sys.executable, "-X", "utf8", "ingestion_pipeline.py", "--samples", "400",
                        "--seed-mitre", "--export-pyg", "--output-dir", str(out)],
                       cwd=str(PHASE1_DIR), capture_output=True, text=True, encoding="utf-8")
    assert r.returncode == 0, r.stderr[-3000:]
    data = torch.load(out / "tkg_pyg_snapshot.pt", weights_only=False)
    mem = InMemoryGraphStore()
    JSONLGraphStore(output_dir=str(out), resume=True).replay_into(mem)
    return out, data, mem._graph


def misaligned(data, graph, field="threshold_weight", values=None):
    """Indices i where the snapshot's value differs from the graph edge it names."""
    inv_rel = {i: r for r, i in data.relation_map.items()}
    vals = getattr(data, field) if values is None else values
    gattr = dict(FIELDS)[field]
    bad = []
    for i in range(data.edge_index.shape[1]):
        u = data.node_ids[int(data.edge_index[0, i])]
        v = data.node_ids[int(data.edge_index[1, i])]
        d = graph[u][v][inv_rel[int(data.edge_type[i])]]
        if abs(float(vals[i]) - float(d[gattr])) > 1e-5 * max(1.0, abs(float(d[gattr]))):
            bad.append(i)
    return bad


def test_every_snapshot_edge_matches_its_graph_edge(run):
    _, data, g = run
    E = data.edge_index.shape[1]
    assert E == g.number_of_edges()
    inv_rel = {i: r for r, i in data.relation_map.items()}
    inv_src = {i: s for s, i in data.source_map.items()}
    seen = set()
    for i in range(E):
        u = data.node_ids[int(data.edge_index[0, i])]
        v = data.node_ids[int(data.edge_index[1, i])]
        rel = inv_rel[int(data.edge_type[i])]
        d = g[u][v][rel]
        seen.add((u, v, rel))
        assert data.edge_ids[i] == d["edge_id"]
        assert inv_src[int(data.edge_source[i])] == d["source_name"]
        assert bool(data.edge_time_simulated[i]) == bool(d.get("time_simulated", False))
        assert float(data.edge_attr[i, 0]) == pytest.approx(d["c_nlp"], abs=1e-6)
        assert float(data.edge_attr[i, 1]) == pytest.approx(d["source_reputation"], abs=1e-6)
    assert len(seen) == E, "each graph edge appears exactly once"
    for f, _ in FIELDS:
        assert misaligned(data, g, f) == [], f


def test_dtypes_shapes_and_order(run):
    out, data, _ = run
    E, N = data.edge_index.shape[1], data.num_nodes
    assert data.edge_index.dtype == torch.long and data.edge_attr.shape == (E, 3)
    assert data.edge_time.dtype == torch.float64 and data.edge_type.dtype == torch.long
    for f in ("threshold_weight", "c_eff", "threat_reliability", "obs_count", "edge_type",
              "edge_time", "edge_first_seen", "edge_time_simulated", "edge_source"):
        assert getattr(data, f).shape == (E,), f
    assert len(data.edge_ids) == E and len(data.node_ids) == N == len(data.node_labels)
    assert int(data.edge_index.max()) < N
    assert bool((data.edge_time[1:] >= data.edge_time[:-1]).all()), "edges must be chronological"
    assert bool((data.edge_first_seen <= data.edge_time).all())
    assert data.dt_unit == "hours" and data.reference_time >= float(data.edge_time.max())
    m = json.loads((out / "run_manifest.json").read_text(encoding="utf-8"))
    assert data.reference_time == m["decay"]["reference_time_epoch_s"]
    # tkg_node_index.json key order == snapshot node order (Phase 2 zero_day_test relies on it)
    idx = json.loads((out / "tkg_node_index.json").read_text(encoding="utf-8"))
    assert list(idx.keys()) == data.node_ids


def test_positional_jsonl_read_is_detected_as_misaligned(run):
    """Negative control: reading threshold_weight from the JSONL EDGE lines by position
    (what phase2/train_tgn.py currently does) does not line up with the snapshot."""
    out, data, g = run
    w = [json.loads(l).get("threshold_weight", 1.0)
         for l in (out / "tkg_mutations.jsonl").read_text(encoding="utf-8").splitlines()
         if json.loads(l)["type"] == "EDGE"]
    E = data.edge_index.shape[1]
    assert len(w) > E                         # more EDGE lines than edges (repeat observations)
    assert misaligned(data, g, values=w[:E]), "the checker must catch a positional read"
