"""Issue 4: decay uses a fixed reference time, never the wall clock."""
import math
import time

import pytest

from tkg_store import TKGEdge, TKGNode, DualLayerTKG, JSONLGraphStore, LAMBDA_DECAY

REF = 1_800_000_000.0  # fixed reference time (epoch s)


def _tkg(tmp_path, ref=REF):
    tkg = DualLayerTKG(JSONLGraphStore(output_dir=str(tmp_path)), flush_interval=999,
                       reference_time=ref)
    for n in ("a", "b", "c"):
        tkg.ingest_node(TKGNode(n, "Malware", n, timestamp=0.0))
    return tkg


def test_older_edges_have_lower_c_eff(tmp_path):
    tkg = _tkg(tmp_path)
    new = tkg.ingest_triplet("a", "uses", "b", 0.95, "tire", timestamp=REF - 1 * 3600)
    old = tkg.ingest_triplet("a", "uses", "c", 0.95, "tire", timestamp=REF - 48 * 3600)
    tkg.shutdown()
    assert old.effective_confidence < new.effective_confidence
    # dt is in hours: 48 h at lambda=0.01/h
    assert old.effective_confidence == pytest.approx(0.95 * math.exp(-LAMBDA_DECAY * 48))
    assert old.threat_reliability == pytest.approx((old.effective_confidence + 0.70) / 2)


def test_result_does_not_depend_on_day_of_run(tmp_path, monkeypatch):
    vals = []
    for i, fake_now in enumerate((1_000.0, 9_999_999_999.0)):
        monkeypatch.setattr(time, "time", lambda fake_now=fake_now: fake_now)
        tkg = _tkg(tmp_path / str(i))
        e = tkg.ingest_triplet("a", "uses", "b", 0.8, "tire", timestamp=REF - 10 * 3600)
        tkg.shutdown()
        vals.append(e.effective_confidence)
    assert vals[0] == vals[1]


def test_reference_time_earlier_than_edge_is_refused(tmp_path):
    tkg = _tkg(tmp_path)
    with pytest.raises(ValueError):
        tkg.ingest_triplet("a", "uses", "b", 0.95, "tire", timestamp=REF + 60)
    tkg.shutdown()
    e = TKGEdge("e", "a", "b", "uses", c_nlp=0.9, source_name="tire", timestamp=REF)
    with pytest.raises(ValueError):
        e.compute_metrics(None)


def test_recompute_updates_flushed_edges(tmp_path):
    tkg = _tkg(tmp_path)
    tkg.ingest_triplet("a", "uses", "b", 0.9, "tire", timestamp=REF - 3600)
    tkg.flush()                                   # edge is now persisted
    n = tkg.set_reference_time(REF + 99 * 3600)   # 100 h after the edge
    tkg.shutdown()
    d = tkg.memory._graph["a"]["b"]["uses"]
    assert n == 1
    assert d["effective_confidence"] == pytest.approx(0.9 * math.exp(-LAMBDA_DECAY * 100))
