"""Triples whose two ends resolve to one node (alias merged by entity linking, or two
mentions of one entity) are logged in self_loops_skipped.jsonl, not ingested."""
import json
import subprocess
import sys

import pytest

from conftest import PHASE1_DIR, MODEL_PKL, MITRE_JSON, TIRE_JSON


@pytest.mark.skipif(not (MODEL_PKL.exists() and MITRE_JSON.exists() and TIRE_JSON.exists()),
                    reason="model, MITRE or TIRE missing")
def test_no_self_loops_and_all_logged(tmp_path):
    out = tmp_path / "out"
    r = subprocess.run([sys.executable, "-X", "utf8", "ingestion_pipeline.py", "--samples", "1500",
                        "--seed-mitre", "--output-dir", str(out)],
                       cwd=str(PHASE1_DIR), capture_output=True, text=True, encoding="utf-8")
    assert r.returncode == 0, r.stderr[-3000:]
    m = json.loads((out / "run_manifest.json").read_text(encoding="utf-8"))
    edges = [json.loads(l) for l in (out / "tkg_mutations.jsonl").read_text(encoding="utf-8").splitlines()]
    assert not [e for e in edges if e["type"] == "EDGE" and e["source_id"] == e["target_id"]]
    logged = [json.loads(l) for l in (out / "self_loops_skipped.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(logged) == m["counts"]["self_loops_skipped"]
    assert logged, "expected alias pairs merged by linking in 1,500 TIRE samples"
    assert all(x["subject"] != "" and x["node_id"] for x in logged)
