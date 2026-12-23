"""
tkg_store.py — Phase 1: Dual-Layer Temporal Knowledge Graph Store
=================================================================
Architecture (per Action Plan + Feasibility Study Refinements):

  ┌─────────────────────────────────────────────────────────┐
  │             InMemoryGraphStore  (PyG + NetworkX)        │
  │   - Sub-millisecond streaming writes                    │
  │   - Maintains live PyG HeteroData graph object (z_t)   │
  │   - Flushed every 30s to PersistentGraphStore           │
  └─────────────────┬───────────────────────────────────────┘
                    │  batch flush
  ┌─────────────────▼───────────────────────────────────────┐
  │           PersistentGraphStore (Abstract Interface)     │
  │   ├── Neo4jGraphStore   : Cypher-native live DB         │
  │   └── JSONLGraphStore   : Append-only structural log    │
  │         (fallback — preserves graph rebuild semantics)  │
  └─────────────────────────────────────────────────────────┘

Bounded Formulas (per Feasibility Study):
  effective_confidence  = c_NLP * exp(-λ * Δt)
  threat_reliability    = (effective_confidence + source_reputation) / 2.0

All edge weights are strictly bounded in [0, 1].
"""

import hashlib
import json
import math
import time
import logging
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock, Timer
from typing import Dict, List, Optional, Tuple, Any

import networkx as nx
import torch

logging.basicConfig(level=logging.INFO, format="[%(levelname)s %(asctime)s] %(message)s")
logger = logging.getLogger("TKGStore")

# ──────────────────────────────────────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────────────────────────────────────
LAMBDA_DECAY: float = 0.01           # Exponential decay coefficient (λ)
BATCH_FLUSH_INTERVAL_S: int = 30     # Seconds between flush cycles

# Source reputation presets (STIX baseline)
MITRE_SOURCE = "mitre-attack"

SOURCE_REPUTATION: Dict[str, float] = {
    "mitre-attack": 1.0,
    "tire": 0.70,
    "extracted": 0.70,
    "unknown": 0.50,
}


# ──────────────────────────────────────────────────────────────────────────────
# Data Models
# ──────────────────────────────────────────────────────────────────────────────
@dataclass
class TKGNode:
    node_id:   str
    label:     str          # STIX type: Malware, Threat-Actor, Attack-Pattern …
    name:      str
    properties: Dict[str, Any] = field(default_factory=dict)
    timestamp:  float       = field(default_factory=time.time)


@dataclass
class TKGEdge:
    edge_id:              str
    source_id:            str
    target_id:            str
    relation:             str          # e.g. "uses", "targets"
    c_nlp:                float        # RAW NLP confidence ∈ [0,1] — NOT weighted
    source_name:          str          # Which dataset / agent produced this
    timestamp:            float        = field(default_factory=time.time)
    # True when timestamp is simulated (TIRE has no real observation times)
    time_simulated:       bool         = False
    # Policy weight — SEPARATE from c_nlp (fixes double-penalty bug)
    # 1.0 → full weight (c≥0.90); c → partial (0.70≤c<0.90); 0.3 → flagged; 0.0 → rejected
    threshold_weight:     float        = 1.0
    # Derived fields (computed in DualLayerTKG)
    effective_confidence: float        = 0.0
    threat_reliability:   float        = 0.0
    source_reputation:    float        = 0.70

    def compute_metrics(self, reference_time: float) -> None:
        """
        Recompute bounded confidence metrics using RAW c_nlp (not weighted).
        effective_confidence = c_NLP * exp(-λ * Δt)          [0, 1]
        threat_reliability   = (effective_confidence + reputation) / 2.0  [0, 1]

        Δt = (reference_time - timestamp) in HOURS; λ = 0.01 per hour.
        reference_time is an explicit, fixed epoch-seconds value (issue 4):
        never the wall clock, so results do not depend on the day of the run.
        It must be no earlier than the edge timestamp.
        """
        if reference_time is None:
            raise ValueError("compute_metrics needs an explicit reference_time (epoch seconds)")
        if reference_time < self.timestamp:
            raise ValueError(
                f"reference_time {reference_time} is earlier than edge timestamp "
                f"{self.timestamp} ({self.edge_id}); choose a reference time >= latest timestamp")
        delta_t = reference_time - self.timestamp
        delta_t_hours = delta_t / 3600.0  # lambda is applied per-hour
        decay = math.exp(-LAMBDA_DECAY * delta_t_hours)
        self.effective_confidence = max(0.0, min(1.0, self.c_nlp * decay))
        self.threat_reliability   = (self.effective_confidence + self.source_reputation) / 2.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ──────────────────────────────────────────────────────────────────────────────
# Abstract Persistent Store Interface
# ──────────────────────────────────────────────────────────────────────────────
class BasePersistentGraphStore(ABC):
    """Abstract contract for persistent storage backends (Neo4j, JSONL)."""

    @abstractmethod
    def add_node(self, node: TKGNode) -> None: ...

    @abstractmethod
    def add_edge(self, edge: TKGEdge) -> None: ...

    @abstractmethod
    def get_node(self, node_id: str) -> Optional[Dict]: ...

    @abstractmethod
    def get_influence_subgraph(self, node_ids: List[str], hops: int = 2) -> Any: ...

    @abstractmethod
    def bulk_write(self, nodes: List[TKGNode], edges: List[TKGEdge]) -> None: ...

    @abstractmethod
    def seed_from_mitre(self, mitre_path: str) -> int: ...

    def write_ordered(self, mutations: List[Any]) -> None:
        """Persist nodes/edges in the exact order given (arrival order)."""
        for m in mutations:
            if isinstance(m, TKGNode):
                self.add_node(m)
            else:
                self.add_edge(m)


# ──────────────────────────────────────────────────────────────────────────────
# Backend 1: Neo4j Live DB
# ──────────────────────────────────────────────────────────────────────────────
class Neo4jGraphStore(BasePersistentGraphStore):
    """
    Cypher-native persistent store.
    Phase 4's GraphQueryTool will use native multi-hop path queries via MATCH.
    """

    def __init__(self, uri: str, user: str, password: str):
        from neo4j import GraphDatabase
        self._driver = GraphDatabase.driver(uri, auth=(user, password))
        self._healthy = False
        try:
            self._driver.verify_connectivity()
            self._healthy = True
            logger.info("Neo4j connection established: %s", uri)
            self._init_schema()
        except Exception as e:
            logger.warning("Neo4j connection failed: %s", e)

    def _run(self, query: str, params: Dict = None):
        with self._driver.session() as s:
            return s.run(query, params or {}).data()

    def _init_schema(self):
        self._run("CREATE CONSTRAINT IF NOT EXISTS FOR (n:TKGNode) REQUIRE n.node_id IS UNIQUE")

    def add_node(self, node: TKGNode):
        self._run(
            "MERGE (n:TKGNode {node_id: $id}) "
            "SET n.label=$label, n.name=$name, n.timestamp=$ts, n.properties=$props",
            {"id": node.node_id, "label": node.label, "name": node.name,
             "ts": node.timestamp, "props": json.dumps(node.properties)}
        )

    def add_edge(self, edge: TKGEdge):
        self._run(
            "MATCH (s:TKGNode {node_id:$src}), (t:TKGNode {node_id:$tgt}) "
            "MERGE (s)-[r:RELATES {edge_id:$eid}]->(t) "
            "SET r.relation=$rel, r.c_nlp=$c, r.effective_confidence=$ec, "
            "    r.threat_reliability=$tr, r.source_name=$src_name, r.timestamp=$ts, "
            "    r.time_simulated=$sim, r.threshold_weight=$tw, r.source_reputation=$rep",
            {"src": edge.source_id, "tgt": edge.target_id, "eid": edge.edge_id,
             "rel": edge.relation, "c": edge.c_nlp,
             "ec": edge.effective_confidence, "tr": edge.threat_reliability,
             "src_name": edge.source_name, "ts": edge.timestamp,
             "sim": bool(edge.time_simulated), "tw": edge.threshold_weight,
             "rep": edge.source_reputation}
        )

    def get_node(self, node_id: str) -> Optional[Dict]:
        res = self._run("MATCH (n:TKGNode {node_id:$id}) RETURN n", {"id": node_id})
        return res[0]["n"] if res else None

    def get_influence_subgraph(self, node_ids: List[str], hops: int = 2) -> List[Dict]:
        """Variable-length multi-hop path retrieval using native Cypher MATCH.

        Cypher does not accept a parameter as a variable-length bound
        ("*1..$hops" is a syntax error), so hops is validated as a bounded int
        and written into the query text. Tested against a live Neo4j 5.26 server
        in tests/test_neo4j_live.py (runs when NEO4J_TEST_URI is set).
        """
        query = self.influence_query(hops)
        return self._run(query, {"ids": list(node_ids)})

    MAX_HOPS = 5

    @classmethod
    def influence_query(cls, hops: int) -> str:
        if isinstance(hops, bool) or not isinstance(hops, int) or not 1 <= hops <= cls.MAX_HOPS:
            raise ValueError(f"hops must be an int in 1..{cls.MAX_HOPS}, got {hops!r}")
        return (
            f"MATCH path = (s:TKGNode)-[r:RELATES*1..{hops}]-(t:TKGNode) "
            "WHERE s.node_id IN $ids "
            "RETURN s, r, t LIMIT 500"
        )

    def close(self):
        self._driver.close()

    def bulk_write(self, nodes: List[TKGNode], edges: List[TKGEdge]):
        for node in nodes:
            self.add_node(node)
        for edge in edges:
            self.add_edge(edge)

    def seed_from_mitre(self, mitre_path: str) -> int:
        return _seed_mitre_to_store(self, mitre_path)


# ──────────────────────────────────────────────────────────────────────────────
# Backend 2: JSONL Append-Only Fallback Store
# ──────────────────────────────────────────────────────────────────────────────
class JSONLGraphStore(BasePersistentGraphStore):
    """
    Append-only structural log using newline-delimited JSON.

    Design decisions (per critical analysis):
    - Does NOT emulate graph topology queries — it is strictly a persistence log.
    - All graph topology queries are served by the in-memory PyG/NetworkX layer.
    - Supports identical structural rebuilding: replay the JSONL log into any
      fresh InMemoryGraphStore to fully recover node index & NetworkX graph.
    """

    def __init__(self, output_dir: str = "phase1_output", resume: bool = False):
        """
        resume=False (default): start a NEW log. Refuses to run if a mutation
          log or node index already exists in output_dir, so a run can never
          silently append to an earlier run (issue 15).
        resume=True: open an existing log (crash recovery / replay only).
        """
        self._output_dir = Path(output_dir)
        self._output_dir.mkdir(parents=True, exist_ok=True)

        self._mutations_path  = self._output_dir / "tkg_mutations.jsonl"
        self._node_index_path = self._output_dir / "tkg_node_index.json"
        self._lock = Lock()

        if not resume and (self._mutations_path.exists() or self._node_index_path.exists()):
            raise FileExistsError(
                f"{self._output_dir} already holds a mutation log/node index. "
                f"Use a fresh output directory (ingestion_pipeline.py backs the old one up) "
                f"or pass resume=True to replay it."
            )

        self._node_index: Dict[str, Dict] = {}
        if resume:
            self._load_index()
        logger.info("JSONLGraphStore ready: %s", self._output_dir.resolve())

    def _load_index(self):
        if self._node_index_path.exists():
            with open(self._node_index_path, "r", encoding="utf-8") as f:
                self._node_index = json.load(f)

    def _save_index(self):
        with open(self._node_index_path, "w", encoding="utf-8") as f:
            json.dump(self._node_index, f, indent=2)

    def _append(self, record: Dict):
        with self._lock:
            with open(self._mutations_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")

    def add_node(self, node: TKGNode):
        record = {"type": "NODE", **asdict(node)}
        with self._lock:
            with open(self._mutations_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")
            self._node_index[node.node_id] = record
            self._save_index()

    def add_edge(self, edge: TKGEdge):
        self._append({"type": "EDGE", **edge.to_dict()})

    def get_node(self, node_id: str) -> Optional[Dict]:
        return self._node_index.get(node_id)

    def get_influence_subgraph(self, node_ids: List[str], hops: int = 2) -> List[Dict]:
        raise NotImplementedError("Use InMemoryGraphStore for topology queries.")

    def bulk_write(self, nodes: List[TKGNode], edges: List[TKGEdge]) -> None:
        with self._lock:
            with open(self._mutations_path, "a", encoding="utf-8") as f:
                for node in nodes:
                    record = {"type": "NODE", **asdict(node)}
                    f.write(json.dumps(record) + "\n")
                    self._node_index[node.node_id] = record
                for edge in edges:
                    f.write(json.dumps({"type": "EDGE", **edge.to_dict()}) + "\n")
            if nodes:
                self._save_index()

    def write_ordered(self, mutations: List[Any]) -> None:
        with self._lock:
            any_node = False
            with open(self._mutations_path, "a", encoding="utf-8") as f:
                for m in mutations:
                    if isinstance(m, TKGNode):
                        record = {"type": "NODE", **asdict(m)}
                        self._node_index[m.node_id] = record
                        any_node = True
                    else:
                        record = {"type": "EDGE", **m.to_dict()}
                    f.write(json.dumps(record) + "\n")
            if any_node:
                self._save_index()

    def replay_into(self, memory_store: "InMemoryGraphStore") -> int:
        """Rebuild an InMemoryGraphStore from the mutation log (for crash recovery)."""
        count = 0
        if not self._mutations_path.exists():
            return 0
        with open(self._mutations_path, "r", encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                if rec["type"] == "NODE":
                    n = TKGNode(**{k: v for k, v in rec.items() if k != "type"})
                    memory_store.add_node(n)
                elif rec["type"] == "EDGE":
                    e = TKGEdge(**{k: v for k, v in rec.items() if k != "type"})
                    memory_store.add_edge(e)
                count += 1
        logger.info("Replayed %d mutations from JSONL log into InMemoryGraphStore", count)
        return count

    def seed_from_mitre(self, mitre_path: str) -> int:
        return _seed_mitre_to_store(self, mitre_path)


# ──────────────────────────────────────────────────────────────────────────────
# In-Memory Graph Store  (PyG primary, NetworkX secondary)
# ──────────────────────────────────────────────────────────────────────────────
class InMemoryGraphStore:
    """
    High-frequency write buffer with sub-millisecond latency.
    Maintains a live NetworkX DiGraph that mirrors the streaming state z_t.
    PyG HeteroData is built on-demand for Phase 2 TGN training batches.
    """

    def __init__(self):
        # MultiDiGraph keyed by relation: (u, v, relation) is the merge key (issue 16)
        self._graph = nx.MultiDiGraph()
        self._lock  = Lock()
        self._pending_nodes: List[TKGNode] = []
        self._pending_edges: List[TKGEdge] = []
        # Arrival-ordered mutation list, so the persisted log has the same
        # record order on every run regardless of when timed flushes fire.
        self._pending_ordered: List[Any] = []
        self._dup_count: int = 0   # duplicate (src, tgt, relation) observations merged
        self._mitre_kept: int = 0  # repeats of a MITRE edge by another source (MITRE values kept)

    def add_node(self, node: TKGNode):
        with self._lock:
            self._graph.add_node(
                node.node_id,
                label=node.label, name=node.name,
                timestamp=node.timestamp, **node.properties
            )
            self._pending_nodes.append(node)
            self._pending_ordered.append(node)

    def add_edge(self, edge: TKGEdge):
        with self._lock:
            u, v = edge.source_id, edge.target_id
            
            # MERGE KEY (issue 16): (u, v, relation). Repeated observations of the
            # same relation between the same nodes are merged (obs_count += 1,
            # latest observation's values kept, first_seen preserved; except that
            # MITRE values always win, see MITRE PRECEDENCE below); a
            # DIFFERENT relation between the same pair is kept as its own edge.
            key = edge.relation
            is_dup = self._graph.has_edge(u, v, key=key)
            if is_dup:
                self._dup_count += 1
                prev = self._graph[u][v][key]
                obs_count = prev.get("obs_count", 1) + 1
                first_seen = min(prev.get("first_seen", prev["timestamp"]), edge.timestamp)
                source_counts = dict(prev.get("source_counts", {prev["source_name"]: 1}))
            else:
                obs_count = 1
                first_seen = edge.timestamp
                source_counts = {}
            source_counts[edge.source_name] = source_counts.get(edge.source_name, 0) + 1

            # MITRE PRECEDENCE: MITRE ATT&CK is curated ground truth (c_NLP 1.0,
            # reputation 1.0). When another source (TIRE, raw text) repeats a MITRE
            # edge, the MITRE values are kept (edge id, source, c_NLP, reputation,
            # timestamp, threshold weight, c_eff, R); the repeat only raises
            # obs_count (hence corroboration) and is recorded in source_counts.
            if is_dup and prev["source_name"] == MITRE_SOURCE and edge.source_name != MITRE_SOURCE:
                self._mitre_kept += 1
                prev["obs_count"] = obs_count
                prev["source_counts"] = source_counts
                self._pending_edges.append(edge)
                self._pending_ordered.append(edge)
                return

            self._graph.add_edge(
                u, v, key=key,
                edge_id=edge.edge_id, relation=edge.relation,
                first_seen=first_seen,
                c_nlp=edge.c_nlp,
                threshold_weight=edge.threshold_weight,
                effective_confidence=edge.effective_confidence,
                threat_reliability=edge.threat_reliability,
                source_name=edge.source_name,
                source_reputation=edge.source_reputation,
                obs_count=obs_count,
                source_counts=source_counts,
                timestamp=edge.timestamp,
                time_simulated=edge.time_simulated,
            )
            self._pending_edges.append(edge)
            self._pending_ordered.append(edge)

    def multi_relation_pairs(self) -> int:
        """Number of directed (u, v) pairs that carry more than one relation."""
        return sum(1 for u, v in set(self._graph.edges()) if self._graph.number_of_edges(u, v) > 1)

    def get_influence_subgraph(self, node_ids: List[str], hops: int = 2) -> nx.MultiDiGraph:
        """Multi-hop ego-graph retrieval using NetworkX — no recursive SQL needed."""
        subgraph_nodes = set()
        for nid in node_ids:
            if nid in self._graph:
                ego = nx.ego_graph(self._graph, nid, radius=hops, undirected=True)
                subgraph_nodes.update(ego.nodes())
        return self._graph.subgraph(subgraph_nodes).copy()

    def recompute_all_metrics(self, reference_time: float) -> int:
        """
        Recompute c_eff and R for EVERY edge in the graph (already-flushed
        edges included) against one fixed reference_time. Returns edge count.
        """
        n = 0
        with self._lock:
            for _u, _v, d in self._graph.edges(data=True):
                dt_h = (reference_time - d["timestamp"]) / 3600.0
                if dt_h < 0:
                    raise ValueError(f"reference_time earlier than edge {d.get('edge_id')}")
                ec = max(0.0, min(1.0, d["c_nlp"] * math.exp(-LAMBDA_DECAY * dt_h)))
                d["effective_confidence"] = ec
                d["threat_reliability"] = (ec + d["source_reputation"]) / 2.0
                n += 1
        return n

    def to_pyg_data(self, reference_time: Optional[float] = None):
        """
        Convert the graph to a PyG Data object for Phase 2 (issue 8).

        Edge order: chronological by edge_time (last observation), ties broken
        by insertion order, so Phase 2's positional chronological split is valid.
        Node order: graph insertion order, listed in data.node_ids.

        Original fields (unchanged meaning):
          edge_index [2, E] long
          edge_attr  [E, 3] float32: c_nlp, source_reputation,
                     normalized_corroboration = ln(1+N)/ln(1+max N)
        Added fields, same edge order:
          edge_type [E] long (index into data.relation_map), edge_time [E] float64
          (UTC epoch s), edge_first_seen [E] float64, edge_time_simulated [E] bool,
          threshold_weight [E] float32, c_eff [E] float32, threat_reliability [E]
          float32, obs_count [E] long, edge_source [E] long (data.source_map),
          edge_n_sources [E] long (distinct sources that observed the edge),
          edge_ids (list[str]), node_ids (list[str]), node_labels (list[str]),
          relation_map (dict), source_map (dict), reference_time (float),
          lambda_decay (float), dt_unit ("hours").
        """
        from torch_geometric.data import Data
        if reference_time is not None:
            self.recompute_all_metrics(reference_time)
        node_list = list(self._graph.nodes())
        node_to_idx = {n: i for i, n in enumerate(node_list)}
        rows = [(d["timestamp"], seq, u, v, d) for seq, (u, v, d)
                in enumerate(self._graph.edges(data=True))]
        if not rows:
            return None
        rows.sort(key=lambda r: (r[0], r[1]))

        max_obs = max(d.get("obs_count", 1) for *_, d in rows)
        max_log = math.log1p(max_obs)
        relations = sorted({d["relation"] for *_, d in rows})
        relation_map = {r: i for i, r in enumerate(relations)}
        sources = sorted({d["source_name"] for *_, d in rows})
        source_map = {s: i for i, s in enumerate(sources)}

        def col(key, default=None):
            return [d.get(key, default) for *_, d in rows]

        obs = col("obs_count", 1)
        edge_attr = torch.tensor(
            [[d["c_nlp"], d["source_reputation"], math.log1p(o) / max_log if max_log > 0 else 1.0]
             for (*_, d), o in zip(rows, obs)], dtype=torch.float)
        data = Data(
            edge_index=torch.tensor([[node_to_idx[u] for _, _, u, _, _ in rows],
                                     [node_to_idx[v] for _, _, _, v, _ in rows]],
                                    dtype=torch.long),
            edge_attr=edge_attr,
            num_nodes=len(node_list),
        )
        data.edge_type = torch.tensor([relation_map[r] for r in col("relation")], dtype=torch.long)
        data.edge_time = torch.tensor(col("timestamp"), dtype=torch.float64)
        data.edge_first_seen = torch.tensor(
            [d.get("first_seen", d["timestamp"]) for *_, d in rows], dtype=torch.float64)
        data.edge_time_simulated = torch.tensor(
            [bool(x) for x in col("time_simulated", False)], dtype=torch.bool)
        data.threshold_weight = torch.tensor(col("threshold_weight"), dtype=torch.float)
        data.c_eff = torch.tensor(col("effective_confidence"), dtype=torch.float)
        data.threat_reliability = torch.tensor(col("threat_reliability"), dtype=torch.float)
        data.obs_count = torch.tensor(obs, dtype=torch.long)
        data.edge_source = torch.tensor([source_map[s] for s in col("source_name")], dtype=torch.long)
        # number of distinct sources that observed this edge (MITRE + TIRE = 2)
        data.edge_n_sources = torch.tensor(
            [len(d.get("source_counts", {d["source_name"]: 1})) for *_, d in rows], dtype=torch.long)
        data.edge_ids = col("edge_id")
        data.node_ids = node_list
        data.node_labels = [self._graph.nodes[n].get("label", "") for n in node_list]
        data.relation_map = relation_map
        data.source_map = source_map
        data.reference_time = reference_time
        data.lambda_decay = LAMBDA_DECAY
        data.dt_unit = "hours"
        return data

    def drain_pending(self) -> Tuple[List[TKGNode], List[TKGEdge], List[Any]]:
        """Return and clear all pending mutations (for flush to persistent store).
        Third element is the same mutations in arrival order."""
        with self._lock:
            nodes = list(self._pending_nodes)
            edges = list(self._pending_edges)
            ordered = list(self._pending_ordered)
            self._pending_nodes.clear()
            self._pending_edges.clear()
            self._pending_ordered.clear()
        return nodes, edges, ordered

    @property
    def stats(self) -> Dict:
        return {
            "nodes": self._graph.number_of_nodes(),
            "edges": self._graph.number_of_edges(),
            "dup_edges_merged": self._dup_count,
            "mitre_values_kept_on_repeat": self._mitre_kept,
            "mitre_edges_restated_by_other_sources": sum(
                1 for *_, d in self._graph.edges(data=True)
                if d["source_name"] == MITRE_SOURCE and len(d.get("source_counts", {})) > 1),
            "pairs_with_multiple_relations": self.multi_relation_pairs(),
        }


# ──────────────────────────────────────────────────────────────────────────────
# Orchestrator: DualLayerTKG
# ──────────────────────────────────────────────────────────────────────────────
class DualLayerTKG:
    """
    Orchestrates streaming writes to the in-memory layer and
    batch flushes to the persistent backend every 30 seconds.

    Confidence filter policy (from Action Plan §Thresholding):
      c ≥ 0.90 → w = 1.0    (full weight)
      0.70–0.90 → w = c     (partial weight)
      0.50–0.70 → w = 0.3   (flagged for review)
      c < 0.50  → REJECTED  (logged, excluded)
    """

    def __init__(self, persistent_store: BasePersistentGraphStore,
                 flush_interval: int = BATCH_FLUSH_INTERVAL_S,
                 reference_time: Optional[float] = None):
        """
        reference_time: fixed 'now' (UTC epoch seconds) used for ALL decay
          computations (issue 4). Must be >= the latest edge timestamp; an edge
          newer than it is refused. If None, every edge timestamp must be given
          explicitly and c_eff is computed only when set_reference_time() is
          called (ingest uses dt=0 until then, and logs that once).
        """
        self.reference_time = reference_time
        self._warned_no_ref = False
        self.memory       = InMemoryGraphStore()
        self.persistent   = persistent_store
        self._interval    = flush_interval
        self._flush_timer: Optional[Timer] = None
        self._flagged_queue: List[TKGEdge] = []
        self._rejected_log: List[Dict] = []
        self._obs_seq: int = 0
        self._flush_lock = Lock()
        self._start_flush_timer()

    # ── Public API ────────────────────────────────────────────────────────────
    def ingest_node(self, node: TKGNode):
        self.memory.add_node(node)

    def ingest_triplet(self, source_id: str, relation: str, target_id: str,
                       c_nlp: float, source_name: str = "extracted",
                       timestamp: Optional[float] = None,
                       edge_id: Optional[str] = None,
                       time_simulated: bool = False) -> Optional[TKGEdge]:
        """
        Filter and route a new triplet based on confidence thresholding policy.

        FIX (v2 correction): c_nlp is stored RAW (not multiplied by weight).
        threshold_weight is stored as a separate field in TKGEdge so Phase 2's
        TGN can use it independently as an attention scaler, avoiding the
        double-penalty that occurred when raw × weight was fed back through
        the decay formula.

        Returns the created TKGEdge if accepted/flagged, None if rejected.
        """
        weight = self._apply_threshold(c_nlp)
        if weight is None:
            self._rejected_log.append({
                "src": source_id, "rel": relation, "tgt": target_id,
                "c_nlp": c_nlp, "ts": timestamp
            })
            logger.debug("REJECTED triplet (%s -[%s]-> %s) c_nlp=%.3f",
                         source_id, relation, target_id, c_nlp)
            return None

        if timestamp is None:
            raise ValueError("ingest_triplet needs an explicit timestamp (epoch seconds)")
        if edge_id is None:
            # Deterministic id (issue 15): same observation -> same id on every run.
            self._obs_seq += 1
            edge_id = "obs-" + hashlib.sha1(
                f"{source_name}|{source_id}|{relation}|{target_id}|{timestamp!r}|{self._obs_seq}"
                .encode("utf-8")).hexdigest()[:16]
        edge = TKGEdge(
            edge_id=edge_id,
            source_id=source_id,
            target_id=target_id,
            relation=relation,
            c_nlp=c_nlp,                  # Store RAW confidence — NOT c_nlp * weight
            threshold_weight=weight,       # Policy multiplier stored separately
            source_name=source_name,
            timestamp=timestamp,
            time_simulated=time_simulated,
            source_reputation=SOURCE_REPUTATION.get(source_name, 0.70)
        )
        if self.reference_time is not None:
            edge.compute_metrics(self.reference_time)   # raw c_nlp -> no double-penalty
        else:
            if not self._warned_no_ref:
                logger.warning("DualLayerTKG has no reference_time; c_eff uses dt=0 until "
                               "set_reference_time() is called")
                self._warned_no_ref = True
            edge.compute_metrics(timestamp)

        flagged = (weight == 0.3)
        if flagged:
            # FLAGGED edges go to memory with threshold_weight=0.3.
            # Phase 2 TGN reads threshold_weight and down-weights these edges
            # during attention aggregation — they are visible but discounted.
            self._flagged_queue.append(edge)   # audit log
            logger.warning("FLAGGED for review: (%s -[%s]-> %s) c_nlp=%.3f → reliability=%.3f",
                           source_id, relation, target_id, c_nlp, edge.threat_reliability)
        self.memory.add_edge(edge)  # ALL non-rejected edges enter TKG (w=1.0/c/0.3)

        return edge

    def flush(self):
        """Manually flush pending in-memory mutations to persistent store.
        Decay metrics are computed once at ingest against the fixed
        reference_time, so flushed records never depend on flush timing."""
        with self._flush_lock:
            nodes, edges, ordered = self.memory.drain_pending()
            if nodes or edges:
                logger.info("Flushing %d nodes + %d edges to persistent store", len(nodes), len(edges))
                self.persistent.write_ordered(ordered)
        self._start_flush_timer()

    def write_audit_logs(self, output_dir: str) -> Dict[str, int]:
        """Write rejected and flagged triples to JSONL audit logs (issue 5).
        Rejected triples are only here: they never create nodes or edges."""
        os.makedirs(output_dir, exist_ok=True)
        with open(os.path.join(output_dir, "rejected_triples.jsonl"), "w", encoding="utf-8") as f:
            for rec in self._rejected_log:
                f.write(json.dumps(rec, sort_keys=True) + "\n")
        with open(os.path.join(output_dir, "flagged_triples.jsonl"), "w", encoding="utf-8") as f:
            for e in self._flagged_queue:
                f.write(json.dumps(e.to_dict(), sort_keys=True) + "\n")
        return {"rejected": len(self._rejected_log), "flagged": len(self._flagged_queue)}

    def set_reference_time(self, reference_time: float) -> int:
        """Set the fixed reference time and recompute c_eff/R for ALL edges
        in memory (flushed ones included). Returns number of edges updated."""
        self.reference_time = reference_time
        return self.memory.recompute_all_metrics(reference_time)

    def get_subgraph_for_phase2(self, node_ids: List[str], hops: int = 2):
        """Serve the in-memory ego-subgraph for TGN training or LangChain queries."""
        return self.memory.get_influence_subgraph(node_ids, hops)

    def to_pyg(self):
        """Expose the full live graph as a PyG Data object for Phase 2 TGN
        (metrics recomputed at the fixed reference time; see HANDOFF.md)."""
        return self.memory.to_pyg_data(self.reference_time)

    def stats(self) -> Dict:
        return {
            "memory": self.memory.stats,
            "flagged_queue": len(self._flagged_queue),
            "rejected": len(self._rejected_log),
        }

    # ── Internal ──────────────────────────────────────────────────────────────
    @staticmethod
    def _apply_threshold(c: float) -> Optional[float]:
        if c >= 0.90:  return 1.0
        if c >= 0.70:  return c
        if c >= 0.50:  return 0.3
        return None

    def _start_flush_timer(self):
        if self._flush_timer:
            self._flush_timer.cancel()
        self._flush_timer = Timer(self._interval, self._timed_flush)
        self._flush_timer.daemon = True
        self._flush_timer.start()

    def _timed_flush(self):
        logger.info("Auto-flush triggered (every %ds)", self._interval)
        self.flush()

    def shutdown(self):
        if self._flush_timer:
            self._flush_timer.cancel()
        self.flush()
        logger.info("DualLayerTKG shutdown complete.")


# ──────────────────────────────────────────────────────────────────────────────
# MITRE ATT&CK Seeding (shared by both backends)
# ──────────────────────────────────────────────────────────────────────────────
MITRE_TYPE_MAP = {
    "attack-pattern":    "Attack-Pattern",
    "malware":           "Malware",
    "tool":              "Tool",
    "intrusion-set":     "Threat-Actor",
    "course-of-action":  "Course-of-Action",
    "campaign":          "Campaign",
    "identity":          "Identity",
    "vulnerability":     "Vulnerability",
}

MITRE_REL_MAP = {
    "uses": "uses",
    "mitigates": "mitigates",
    "attributed-to": "attributed-to",
    "subtechnique-of": "subtechnique-of",
    "detects": "detects",
}


def stix_time_to_epoch(ts: str) -> float:
    """Convert a STIX timestamp ('2026-04-29T14:23:05.902Z') to UTC epoch seconds."""
    return datetime.fromisoformat(ts.replace("Z", "+00:00")).astimezone(timezone.utc).timestamp()


def parse_mitre_bundle(mitre_path: str) -> Dict[str, Any]:
    """
    Single parser for enterprise-attack.json, shared by every seeding path.

    Node ids are 'LABEL::stix-id' (same '::' convention as TIRE nodes).
    Timestamps are the STIX object's own 'modified' time (real, not simulated),
    so seeding is deterministic and does not depend on the day of the run.

    Returns {"nodes": [TKGNode], "edges": [dict], "version": str, "modified": str}
    """
    with open(mitre_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    objects = data.get("objects", [])

    version, released = "unknown", ""
    for obj in objects:
        if obj.get("type") == "x-mitre-collection":
            version = obj.get("x_mitre_version", "unknown")
            released = obj.get("modified", "")

    id_map: Dict[str, str] = {}
    nodes: List[TKGNode] = []
    for obj in objects:
        label = MITRE_TYPE_MAP.get(obj.get("type", ""))
        if label is None:
            continue
        prefixed_id = f"{label}::{obj['id']}"
        aliases = list(obj.get("aliases", []) or []) + list(obj.get("x_mitre_aliases", []) or [])
        nodes.append(TKGNode(
            node_id=prefixed_id,
            label=label,
            name=obj.get("name", obj.get("id", "unknown")),
            properties={"description": obj.get("description", "")[:200],
                        "source": "mitre-attack",
                        "aliases": sorted(set(aliases)),
                        "revoked": bool(obj.get("revoked", False)),
                        "deprecated": bool(obj.get("x_mitre_deprecated", False))},
            timestamp=stix_time_to_epoch(obj.get("modified") or obj.get("created")),
        ))
        id_map[obj["id"]] = prefixed_id

    edges: List[Dict[str, Any]] = []
    for obj in objects:
        if obj.get("type") != "relationship":
            continue
        rel_type = MITRE_REL_MAP.get(obj.get("relationship_type", ""))
        if not rel_type:
            continue
        src, tgt = obj.get("source_ref", ""), obj.get("target_ref", "")
        if src not in id_map or tgt not in id_map:
            continue
        edges.append({
            "edge_id": obj["id"],
            "source_id": id_map[src],
            "target_id": id_map[tgt],
            "relation": rel_type,
            "timestamp": stix_time_to_epoch(obj.get("modified") or obj.get("created")),
        })
    return {"nodes": nodes, "edges": edges, "version": version, "modified": released}


def _seed_mitre_to_store(store: BasePersistentGraphStore, mitre_path: str) -> int:
    """
    Seed MITRE nodes + relationships directly into a persistent store.
    Uses parse_mitre_bundle(), the same parser as the ingestion pipeline,
    so node ids are identical ('LABEL::stix-id') on both paths.
    Returns total records written.
    """
    if not os.path.exists(mitre_path):
        logger.error("MITRE file not found: %s", mitre_path)
        return 0

    logger.info("Seeding MITRE ATT&CK from: %s", mitre_path)
    bundle = parse_mitre_bundle(mitre_path)
    for node in bundle["nodes"]:
        store.add_node(node)
    ref_t = max([e["timestamp"] for e in bundle["edges"]], default=0.0)
    for e in bundle["edges"]:
        edge = TKGEdge(c_nlp=1.0, source_name="mitre-attack", source_reputation=1.0, **e)
        edge.compute_metrics(ref_t)
        store.add_edge(edge)
    nodes_written, edges_written = len(bundle["nodes"]), len(bundle["edges"])

    logger.info(
        "MITRE seeding complete: %d nodes, %d edges written",
        nodes_written, edges_written
    )
    return nodes_written + edges_written


# ──────────────────────────────────────────────────────────────────────────────
# Factory: build the right persistent backend
# ──────────────────────────────────────────────────────────────────────────────
def build_persistent_store(output_dir: str = "phase1_output",
                            neo4j_uri: Optional[str] = None,
                            neo4j_user: Optional[str] = None,
                            neo4j_password: Optional[str] = None) -> BasePersistentGraphStore:
    """
    Neo4j when a URI is given, else the JSONL append-only store.

    Credentials come from the arguments or the NEO4J_USER / NEO4J_PASSWORD
    environment variables (never hard-coded). If a URI is given and the server
    cannot be reached, this raises instead of silently writing JSONL, so a run
    never claims a backend it did not use.
    """
    if neo4j_uri:
        user = neo4j_user or os.environ.get("NEO4J_USER", "neo4j")
        password = neo4j_password or os.environ.get("NEO4J_PASSWORD")
        if not password:
            raise ValueError("Neo4j URI given but no password: set NEO4J_PASSWORD")
        store = Neo4jGraphStore(neo4j_uri, user, password)
        if not store._healthy:
            raise ConnectionError(f"Neo4j at {neo4j_uri} is unreachable or refused the login")
        logger.info("Using Neo4jGraphStore backend.")
        return store
    logger.info("No Neo4j URI: using JSONLGraphStore (append-only).")
    return JSONLGraphStore(output_dir=output_dir)


# ──────────────────────────────────────────────────────────────────────────────
# Reproducibility: canonical content digest of the in-memory graph (issue 15)
# ──────────────────────────────────────────────────────────────────────────────
def graph_content_digest(graph, edge_fields: Tuple[str, ...] = (
        "relation", "c_nlp", "threshold_weight", "source_name",
        "source_reputation", "obs_count", "timestamp",
        "effective_confidence", "threat_reliability")) -> str:
    """
    SHA-256 over a canonical, sorted dump of nodes (id, label, name, timestamp)
    and edges (endpoints + edge_fields). Two runs with identical graph content
    give identical digests regardless of insertion order or wall-clock time.
    """
    h = hashlib.sha256()
    for nid in sorted(graph.nodes()):
        d = graph.nodes[nid]
        h.update(json.dumps([nid, d.get("label"), d.get("name"), d.get("timestamp")],
                            sort_keys=True, default=str).encode("utf-8"))
    rows = []
    if graph.is_multigraph():
        it = graph.edges(keys=True, data=True)
        for u, v, k, d in it:
            rows.append([u, v, str(k)] + [d.get(f) for f in edge_fields])
    else:
        for u, v, d in graph.edges(data=True):
            rows.append([u, v, ""] + [d.get(f) for f in edge_fields])
    for r in sorted(rows, key=lambda r: json.dumps(r, default=str)):
        h.update(json.dumps(r, default=str).encode("utf-8"))
    return h.hexdigest()
