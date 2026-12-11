"""Issue 15: every run starts fresh, and two runs give identical content."""
import json
import subprocess
import sys

import pytest

from conftest import PHASE1_DIR, TIRE_JSON, MODEL_PKL


def test_jsonl_store_refuses_to_append_to_existing_log(tmp_path):
    from tkg_store import JSONLGraphStore, TKGNode
    s = JSONLGraphStore(output_dir=str(tmp_path))
    s.add_node(TKGNode("n1", "Malware", "X", timestamp=0.0))
    with pytest.raises(FileExistsError):
        JSONLGraphStore(output_dir=str(tmp_path))
    # replay mode is still allowed
    assert JSONLGraphStore(output_dir=str(tmp_path), resume=True).get_node("n1") is not None


def test_prepare_fresh_output_dir_backs_up_instead_of_deleting(tmp_path):
    from ingestion_pipeline import prepare_fresh_output_dir
    out = tmp_path / "phase1_output"
    out.mkdir()
    (out / "tkg_mutations.jsonl").write_text("old run\n", encoding="utf-8")
    backup = prepare_fresh_output_dir(str(out))
    assert out.exists() and not any(out.iterdir()), "output dir must be empty"
    assert backup, "a non-empty dir must be backed up"
    assert (tmp_path / "phase1_output_backups").exists()
    moved = list((tmp_path / "phase1_output_backups").glob("phase1_output_*/tkg_mutations.jsonl"))
    assert len(moved) == 1 and moved[0].read_text(encoding="utf-8") == "old run\n"


def _run(out_dir, n=40):
    r = subprocess.run([sys.executable, "-X", "utf8", "ingestion_pipeline.py",
                        "--samples", str(n), "--output-dir", str(out_dir)],
                       cwd=str(PHASE1_DIR), capture_output=True, text=True, encoding="utf-8")
    assert r.returncode == 0, r.stderr[-3000:]
    manifest = json.loads((out_dir / "run_manifest.json").read_text(encoding="utf-8"))
    log = (out_dir / "tkg_mutations.jsonl").read_text(encoding="utf-8").splitlines()
    index = (out_dir / "tkg_node_index.json").read_text(encoding="utf-8")
    return manifest, log, index


@pytest.mark.skipif(not (TIRE_JSON.exists() and MODEL_PKL.exists()),
                    reason="TIRE dataset or trained model missing")
def test_two_consecutive_runs_identical_and_no_accumulation(tmp_path):
    out = tmp_path / "phase1_output"
    m1, log1, idx1 = _run(out)
    m2, log2, idx2 = _run(out)          # same dir: must NOT accumulate
    assert m1["counts"] == m2["counts"]
    assert m1["graph_digest"] == m2["graph_digest"]
    assert len(log1) == len(log2), "mutation log accumulated across runs"
    assert log1 == log2, "mutation log content differs between runs"
    assert idx1 == idx2
    for key in ("seed", "inputs", "code", "counts"):
        assert key in m1
    assert m2["backup_of_previous_output"], "second run should have backed up the first"
