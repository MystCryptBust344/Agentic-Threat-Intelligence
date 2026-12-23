"""Issue 17: Neo4j variable-length bound must be a validated literal, not $hops.
Query text checks (no server needed); the live backend is tested in test_neo4j_live.py."""
import pytest

from tkg_store import Neo4jGraphStore


@pytest.mark.parametrize("hops", [1, 2, 5])
def test_bound_is_literal(hops):
    q = Neo4jGraphStore.influence_query(hops)
    assert f"*1..{hops}]" in q and "$hops" not in q and "$ids" in q


@pytest.mark.parametrize("bad", [0, 6, -1, "2", 2.0, True, None, "2]-(x) DETACH DELETE x //"])
def test_bad_hops_refused(bad):
    with pytest.raises(ValueError):
        Neo4jGraphStore.influence_query(bad)


def test_subgraph_passes_only_ids():
    calls = []
    store = Neo4jGraphStore.__new__(Neo4jGraphStore)
    store._run = lambda q, p=None: calls.append((q, p)) or []
    store.get_influence_subgraph(["a", "b"], hops=3)
    q, params = calls[0]
    assert "*1..3]" in q and params == {"ids": ["a", "b"]}
