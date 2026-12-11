"""Issue 7: exact-name / alias entity linking to MITRE, compatible types only."""
import json
import subprocess
import sys

import pytest

from conftest import PHASE1_DIR, TIRE_JSON, MITRE_JSON, MODEL_PKL
from entity_linking import EntityLinker, normalise
from tkg_store import TKGNode


def _node(i, label, name, aliases=(), revoked=False):
    return TKGNode(f"{label}::{i}", label, name,
                   properties={"aliases": list(aliases), "revoked": revoked, "deprecated": False},
                   timestamp=0.0)


NODES = [
    _node("ia--1", "Threat-Actor", "APT28", aliases=["Sofacy", "Fancy Bear"]),
    _node("ma--1", "Malware", "Emotet"),
    _node("to--1", "Tool", "Mimikatz"),
    _node("ap--1", "Attack-Pattern", "Server"),
    _node("ap--2", "Attack-Pattern", "Server"),               # same name twice -> ambiguous
    _node("ma--old", "Malware", "OldBot", revoked=True),
]


def test_normalise_variants():
    assert normalise("APT-28") == normalise("apt 28") == normalise("APT28") == "apt28"


def test_exact_name_and_alias_link():
    lk = EntityLinker(NODES)
    assert lk.resolve("Sofacy", "APT") == "Threat-Actor::ia--1"
    assert lk.resolve("fancy-bear", "APT") == "Threat-Actor::ia--1"
    assert lk.resolve("mimikatz", "TOOL") == "Tool::to--1"
    assert lk.resolve("Mimikatz", "MAL") == "Tool::to--1"     # MAL/TOOL compatible with Malware/Tool


def test_incompatible_type_does_not_link():
    lk = EntityLinker(NODES)
    assert lk.resolve("APT28", "MAL") is None
    assert lk.resolve("Emotet", "APT") is None
    assert lk.resolve("Emotet", "IDTY") is None               # type with no MITRE counterpart


def test_near_miss_is_not_linked():
    """Negative control: no fuzzy matching."""
    lk = EntityLinker(NODES)
    assert lk.resolve("APT28x", "APT") is None
    assert lk.resolve("Emotet loader", "MAL") is None


def test_ambiguous_left_unmerged_and_logged():
    lk = EntityLinker(NODES)
    assert lk.resolve("server", "ACT") is None
    amb = [d for d in lk.decisions if d["status"] == "ambiguous"]
    assert len(amb) == 1 and len(amb[0]["candidates"]) == 2


def test_revoked_is_never_a_target():
    assert EntityLinker(NODES).resolve("OldBot", "MAL") is None


def test_decisions_written(tmp_path):
    lk = EntityLinker(NODES)
    lk.resolve("Sofacy", "APT"); lk.resolve("server", "ACT")
    lk.write(str(tmp_path / "l.jsonl"), str(tmp_path / "a.json"))
    links = [json.loads(l) for l in (tmp_path / "l.jsonl").read_text(encoding="utf-8").splitlines()]
    assert links[0]["matched_on"] == "Sofacy" and links[0]["mitre_name"] == "APT28"
    assert len(json.loads((tmp_path / "a.json").read_text(encoding="utf-8"))) == 1
    assert lk.summary() == {"linked_entities": 1, "linked_mitre_nodes": 1, "ambiguous_entities": 1,
                            "linked_by_tier": {"exact": 1, "dictionary": 0, "fuzzy": 0}}


@pytest.mark.skipif(not (TIRE_JSON.exists() and MODEL_PKL.exists() and MITRE_JSON.exists()),
                    reason="data/model missing")
def test_pipeline_links_tire_entities_to_mitre_nodes(tmp_path):
    out = tmp_path / "out"
    r = subprocess.run([sys.executable, "-X", "utf8", "ingestion_pipeline.py", "--samples", "300",
                        "--seed-mitre", "--output-dir", str(out)], cwd=str(PHASE1_DIR),
                       capture_output=True, text=True, encoding="utf-8")
    assert r.returncode == 0, r.stderr[-3000:]
    links = [json.loads(l) for l in (out / "entity_links.jsonl").read_text(encoding="utf-8").splitlines()]
    assert links, "expected some links in 300 TIRE samples"
    linked_ids = {d["mitre_id"] for d in links}
    node_ids, tire_ends = set(), set()
    for line in (out / "tkg_mutations.jsonl").read_text(encoding="utf-8").splitlines():
        rec = json.loads(line)
        if rec["type"] == "NODE":
            node_ids.add(rec["node_id"])
        elif rec["edge_id"].startswith("tire:"):
            tire_ends.update((rec["source_id"], rec["target_id"]))
    assert linked_ids & tire_ends, "TIRE edges should end on linked MITRE nodes"
    assert tire_ends <= node_ids, "every edge endpoint must be a node"
    # a linked TIRE surface form never becomes its own node
    for d in links:
        assert d["entity"] not in node_ids
    m = json.loads((out / "run_manifest.json").read_text(encoding="utf-8"))
    assert m["entity_linking"]["linked_entities"] == len(links)


_DET_SCRIPT = """
import json, sys
sys.path.insert(0, '.')
from entity_linking import EntityLinker
from tkg_store import TKGNode
n = TKGNode('Malware::m1', 'Malware', 'CHOPSTICK',
            properties={'aliases': ['X-Agent', 'Xagent', 'Sednit', 'SPLM', 'XAgent']}, timestamp=0.0)
lk = EntityLinker([n]); lk.resolve('xagent', 'MAL')
print(json.dumps(lk.decisions, sort_keys=True))
"""


def test_link_log_independent_of_hash_seed():
    """Issue 17 two-run check found 'matched_on' depended on set order (PYTHONHASHSEED)."""
    import os
    outs = set()
    for seed in ("0", "1", "2", "3", "4", "5"):
        env = dict(os.environ, PYTHONHASHSEED=seed)
        r = subprocess.run([sys.executable, "-c", _DET_SCRIPT], cwd=str(PHASE1_DIR), env=env,
                           capture_output=True, text=True, encoding="utf-8")
        assert r.returncode == 0, r.stderr
        outs.add(r.stdout)
    assert len(outs) == 1
    assert json.loads(outs.pop())[0]["matched_on"] == "X-Agent"


# ── Tier 2 (learned mention dictionary) and tier 3 (fuzzy), opt-in ────────────
def test_dictionary_tier_links_only_compatible_types():
    lk = EntityLinker(NODES, mention_dict={normalise("fancy bears group"): "Threat-Actor::ia--1"})
    assert lk.resolve("Fancy Bears group", "APT") == "Threat-Actor::ia--1"
    assert lk.decisions[-1]["tier"] == "dictionary"
    assert lk.resolve("Fancy Bears group", "MAL") is None          # incompatible type: refused


def test_dictionary_ignores_targets_not_in_graph():
    lk = EntityLinker(NODES, mention_dict={"ghost": "Malware::not-a-node"})
    assert lk.resolve("ghost", "MAL") is None


def test_exact_tier_wins_over_dictionary():
    lk = EntityLinker(NODES, mention_dict={normalise("Emotet"): "Tool::to--1"})
    assert lk.resolve("Emotet", "MAL") == "Malware::ma--1"
    assert lk.decisions[-1]["tier"] == "exact"


def test_fuzzy_tier_links_close_spelling_and_rejects_far():
    lk = EntityLinker(NODES, fuzzy_threshold=0.6)
    assert lk.resolve("Mimikatz.exe", "TOOL") == "Tool::to--1"
    assert lk.decisions[-1]["tier"] == "fuzzy"
    assert lk.resolve("Completely Different", "TOOL") is None      # negative control


def test_fuzzy_off_by_default():
    assert EntityLinker(NODES).resolve("Mimikatz.exe", "TOOL") is None


def test_fuzzy_never_links_revoked():
    lk = EntityLinker(NODES, fuzzy_threshold=0.3)
    assert lk.resolve("OldBot", "MAL") != "Malware::ma--old"
